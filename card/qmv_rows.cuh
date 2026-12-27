// qmv_rows: a matrix of 4 or 8 bits times one or several rows (several chats, a short prompt). MLX's qmv gets the numbers one
// by one (the compiler isn't told that they are aligned) and reads the whole matrix again for every row. Here they come 8 at
// a time, and a piece of the matrix is read once for up to R rows. The sums are in 32 bits, and a row's result has the same
// bits however many others go with it.
// apply.py makes a .cu of this for each type: the driver compiles all kernels of a .cu when the first is used.

#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"

#include <cutlass/numeric_types.h>

namespace mlx::core {

namespace cu {

template <int R, int bits, int group_size, typename T>
__global__ void qmv_rows_kernel(
    const T* x,
    const uint8_t* w,
    const T* scales,
    const T* biases,
    T* out,
    int b,
    int n,
    int k) {
  int64_t row = blockIdx.x * 8 + threadIdx.y;
  if (row >= n) {
    return;
  }
  int first = blockIdx.y * R;
  int count = cuda::std::min(R, b - first);
  x += static_cast<int64_t>(first) * k;
  out += static_cast<int64_t>(first) * n + row;
  w += row * (k * bits / 8);
  scales += row * (k / group_size);
  biases += row * (k / group_size);

  float sums[R] = {};
  for (int i = threadIdx.x * 8; i < k; i += WARP_SIZE * 8) {
    float scale = static_cast<float>(scales[i / group_size]);
    float bias = static_cast<float>(biases[i / group_size]);
    float ws[8];
    if constexpr (bits == 8) {
      uint2 u = *reinterpret_cast<const uint2*>(w + i);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        ws[e] = static_cast<float>((u.x >> (8 * e)) & 255);
        ws[e + 4] = static_cast<float>((u.y >> (8 * e)) & 255);
      }
    } else {
      uint32_t u = *reinterpret_cast<const uint32_t*>(w + i / 2);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        ws[e] = static_cast<float>((u >> (4 * e)) & 15);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ws[e] = ws[e] * scale + bias;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < count) {
        uint4 v[sizeof(T) / 2];
#pragma unroll
        for (int j = 0; j < sizeof(T) / 2; ++j) {
          v[j] = reinterpret_cast<const uint4*>(
              x + static_cast<int64_t>(r) * k + i)[j];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sums[r] = fmaf(
              static_cast<float>(reinterpret_cast<const T*>(v)[e]),
              ws[e],
              sums[r]);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r < count) {
      float sum = sums[r];
#pragma unroll
      for (int o = WARP_SIZE / 2; o > 0; o /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
      }
      if (threadIdx.x == 0) {
        out[static_cast<int64_t>(r) * n] = static_cast<T>(sum);
      }
    }
  }
}

} // namespace cu

template <typename T>
bool qmv_rows(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder) {
  const T* px = gpu_ptr<T>(x);
  const uint8_t* pw = gpu_ptr<uint8_t>(w);
  const T* ps = gpu_ptr<T>(scales);
  const T* pb = gpu_ptr<T>(biases);
  T* po = gpu_ptr<T>(out);
  if (reinterpret_cast<uintptr_t>(px) % 16 || reinterpret_cast<uintptr_t>(pw) % 8) {
    return false;
  }
  int n = out.shape(-1), k = x.shape(-1), b = out.size() / n;

  auto launch = [&]<int R, int q, int g>() {
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_input_array(biases);
    encoder.set_output_array(out);
    void* args[] = {&px, &pw, &ps, &pb, &po, &b, &n, &k};
    encoder.add_kernel_node_raw(
        reinterpret_cast<void*>(&cu::qmv_rows_kernel<R, q, g, T>),
        dim3(cuda::ceil_div(n, 8), cuda::ceil_div(b, R)),
        dim3(WARP_SIZE, 8),
        {},
        0,
        args);
    return true;
  };
  auto rows = [&]<int q, int g>() {
    return b == 1 ? launch.template operator()<1, q, g>()
        : b == 2  ? launch.template operator()<2, q, g>()
        : b <= 4  ? launch.template operator()<4, q, g>()
                  : launch.template operator()<8, q, g>();
  };
  auto group = [&]<int q>() {
    return group_size == 32 ? rows.template operator()<q, 32>()
        : group_size == 64  ? rows.template operator()<q, 64>()
        : group_size == 128 ? rows.template operator()<q, 128>()
                            : false;
  };
  return bits == 4 ? group.template operator()<4>()
      : bits == 8  ? group.template operator()<8>()
                   : false;
}

} // namespace mlx::core
