// attention32: attention in 32 bits. MLX has kernels for 16 bits only and otherwise makes the whole table of scores, every row
// times every key: 1.5 GB for 4160 x 4160 and 24 heads. Here a block takes 64 rows through the keys, 64 at a time, and keeps
// only each row's largest score so far, the sum and the result (the online softmax of the FlashAttention paper).

#include "mlx/backend/cuda/attention32.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/gpu/copy.h"

namespace mlx::core {

namespace cu {

struct Attention32 {
  const float *q, *k, *v, *mask;
  float* o;
  int64_t qs[3], ks[3], vs[3], ms[4];
  int L, S, D, H, share; // rows, keys, numbers in one, heads, heads that share their keys
  float scale;
  bool causal;
};

constexpr int kT = 64; // rows and keys in a tile

// 128 threads: 8 groups (m) of 16 (n). A thread has the rows m + 8 r and the keys n + 16 c. In shared memory what the threads of
// a warp read at once lies side by side.
template <int QUADS> // D / 4 at most: 16 or 32
__global__ __launch_bounds__(128) void attention32_kernel(__grid_constant__ const Attention32 p) {
  extern __shared__ __align__(16) float4 memory[];
  float4* q = memory; // [quad][row]
  float4* kv = q + QUADS * kT; // keys [quad][key], then values [key][quad]
  float4* score = kv + QUADS * kT; // [key][row / 4], rows as m * 8 + r
  constexpr int R = 8, C = 4, J = QUADS / 16;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int m = threadIdx.x / 16, n = threadIdx.x % 16;
  const int quads = p.D / 4, first = blockIdx.x * kT;
  const int h = blockIdx.y, b = blockIdx.z;
  const float* Q = p.q + b * p.qs[0] + h * p.qs[1] + first * p.qs[2];
  const float* K = p.k + b * p.ks[0] + (h / p.share) * p.ks[1];
  const float* V = p.v + b * p.vs[0] + (h / p.share) * p.vs[1];

  for (int i = warp; i < kT; i += 4) {
    if (lane < quads) {
      q[lane * kT + i] = first + i < p.L
          ? reinterpret_cast<const float4*>(Q + i * p.qs[2])[lane]
          : float4{0, 0, 0, 0};
    }
  }

  float most[R], sum[R], o[R][J][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    most[r] = -INFINITY;
    sum[r] = 0;
#pragma unroll
    for (int j = 0; j < 4 * J; ++j) {
      o[r][j / 4][j % 4] = 0;
    }
  }

  // Causal: row i sees the keys up to i + S - L
  const int end = p.causal ? min(p.S, min(first + kT, p.L) + p.S - p.L) : p.S;
  for (int at = 0; at < end; at += kT) {
    __syncthreads();
    for (int i = warp; i < kT; i += 4) {
      if (lane < quads) {
        kv[lane * kT + i] = at + i < p.S
            ? reinterpret_cast<const float4*>(K + (at + i) * p.ks[2])[lane]
            : float4{0, 0, 0, 0};
      }
    }
    __syncthreads();

    float s[R][C] = {};
    for (int d = 0; d < quads; ++d) {
      float4 x[R], y[C];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        x[r] = q[d * kT + m + 8 * r];
      }
#pragma unroll
      for (int c = 0; c < C; ++c) {
        y[c] = kv[d * kT + n + 16 * c];
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
          s[r][c] = fmaf(x[r].x, y[c].x, s[r][c]);
          s[r][c] = fmaf(x[r].y, y[c].y, s[r][c]);
          s[r][c] = fmaf(x[r].z, y[c].z, s[r][c]);
          s[r][c] = fmaf(x[r].w, y[c].w, s[r][c]);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int row = first + m + 8 * r;
      float top = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const int key = at + n + 16 * c;
        s[r][c] *= p.scale;
        if (key >= p.S || (p.causal && key > row + p.S - p.L)) {
          s[r][c] = -INFINITY;
        } else if (p.mask && row < p.L) {
          s[r][c] += p.mask[b * p.ms[0] + h * p.ms[1] + row * p.ms[2] + key * p.ms[3]];
        }
        top = fmaxf(top, s[r][c]);
      }
#pragma unroll
      for (int i = 8; i > 0; i /= 2) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i));
      }
      top = fmaxf(top, most[r]);
      const bool none = top == -INFINITY; // every key so far is masked
      const float less = none ? 0.f : expf(most[r] - top);
      float more = 0;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float e = none ? 0.f : expf(s[r][c] - top);
        more += e;
        reinterpret_cast<float*>(score)[(n + 16 * c) * kT + m * 8 + r] = e;
      }
#pragma unroll
      for (int i = 8; i > 0; i /= 2) {
        more += __shfl_xor_sync(0xffffffffu, more, i);
      }
      most[r] = top;
      sum[r] = fmaf(sum[r], less, more);
#pragma unroll
      for (int j = 0; j < 4 * J; ++j) {
        o[r][j / 4][j % 4] *= less;
      }
    }

    __syncthreads();
    for (int i = warp; i < kT; i += 4) {
      if (lane < quads) {
        kv[i * QUADS + lane] = at + i < p.S
            ? reinterpret_cast<const float4*>(V + (at + i) * p.vs[2])[lane]
            : float4{0, 0, 0, 0};
      }
    }
    __syncthreads();

    const int keys = min(kT, p.S - at);
    for (int i = 0; i < keys; ++i) {
      float4 e[2] = {score[i * (kT / 4) + m * 2], score[i * (kT / 4) + m * 2 + 1]};
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const float4 y = kv[i * QUADS + j * 16 + n];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const float a = reinterpret_cast<const float*>(e)[r];
          o[r][j][0] = fmaf(a, y.x, o[r][j][0]);
          o[r][j][1] = fmaf(a, y.y, o[r][j][1]);
          o[r][j][2] = fmaf(a, y.z, o[r][j][2]);
          o[r][j][3] = fmaf(a, y.w, o[r][j][3]);
        }
      }
    }
  }

  float* O = p.o + ((static_cast<int64_t>(b) * p.H + h) * p.L + first) * p.D;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = m + 8 * r;
    if (first + row < p.L) {
#pragma unroll
      for (int j = 0; j < J; ++j) {
        const int quad = j * 16 + n;
        if (quad < quads) {
          const float a = 1.f / sum[r]; // 0 / 0 if every key is masked, as softmax gives
          reinterpret_cast<float4*>(O + static_cast<int64_t>(row) * p.D)[quad] = {
              o[r][j][0] * a, o[r][j][1] * a, o[r][j][2] * a, o[r][j][3] * a};
        }
      }
    }
  }
}

} // namespace cu

bool supports_attention32(const array& q, const array& k, const array& v, bool causal) {
  const int D = q.shape(-1);
  return q.dtype() == float32 && k.dtype() == float32 && v.dtype() == float32 &&
      D % 4 == 0 && D <= 128 && v.shape(-1) == D && q.shape(2) >= cu::kT && // for fewer the table is small and faster
      k.shape(2) > 0 && (!causal || q.shape(2) <= k.shape(2));
}

void attention32(
    array q,
    array k,
    array v,
    float scale,
    array& o,
    bool causal,
    const std::optional<array>& mask,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  for (array* a : {&q, &k, &v}) { // four numbers are read at once
    auto& t = a->strides();
    if (t[3] != 1 || t[0] % 4 || t[1] % 4 || t[2] % 4 ||
        reinterpret_cast<uintptr_t>(gpu_ptr<void>(*a)) % 16) {
      *a = contiguous_copy_gpu(*a, s);
      encoder.add_temporary(*a);
    }
  }
  o.set_data(cu::malloc_async(o.nbytes(), encoder));

  cu::Attention32 p{};
  p.q = gpu_ptr<float>(q), p.k = gpu_ptr<float>(k), p.v = gpu_ptr<float>(v);
  p.o = gpu_ptr<float>(o);
  for (int i = 0; i < 3; ++i) {
    p.qs[i] = q.strides(i), p.ks[i] = k.strides(i), p.vs[i] = v.strides(i);
  }
  if (mask) {
    p.mask = gpu_ptr<float>(*mask);
    for (int i = 0; i < 4; ++i) {
      p.ms[i] = mask->shape(i) == 1 ? 0 : mask->strides(i);
    }
    encoder.set_input_array(*mask);
  }
  p.L = q.shape(2), p.S = k.shape(2), p.D = q.shape(3), p.H = q.shape(1);
  p.share = q.shape(1) / k.shape(1);
  p.scale = scale, p.causal = causal;

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_output_array(o);
  auto launch = [&]<int QUADS>() {
    auto kernel = cu::attention32_kernel<QUADS>;
    const uint32_t bytes = (2 * QUADS + 16) * cu::kT * sizeof(float4);
    static bool set = [&]() {
      CHECK_CUDA_ERROR(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      return true;
    }();
    (void)set;
    void* args[] = {&p};
    encoder.add_kernel_node_raw(
        reinterpret_cast<void*>(kernel),
        dim3(cuda::ceil_div(p.L, cu::kT), p.H, q.shape(0)),
        dim3(128),
        {},
        bytes,
        args);
  };
  p.D <= 64 ? launch.template operator()<16>() : launch.template operator()<32>();
}

} // namespace mlx::core
