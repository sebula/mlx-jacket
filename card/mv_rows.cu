// mv_rows: a matrix kept in 16 bits times a few rows in 32 bits. MLX first writes the whole matrix out again in 32 bits, every
// time. Here it is read as it is, once for up to R rows, and the sums are in 32 bits: the same numbers, without the copy.

#include "mlx/backend/cuda/gemms/mv_rows.h"
#include "mlx/backend/cuda/kernel_utils.cuh"

#include <cutlass/numeric_types.h>

namespace mlx::core {

namespace cu {

template <int R, typename T>
__global__ void
mv_rows_kernel(const float* x, const T* w, float* out, int b, int n, int k, int64_t ld) {
  int64_t row = blockIdx.x * 8 + threadIdx.y;
  if (row >= n) {
    return;
  }
  int first = blockIdx.y * R;
  int count = cuda::std::min(R, b - first);
  x += static_cast<int64_t>(first) * k;
  out += static_cast<int64_t>(first) * n + row;
  w += row * ld;

  float sums[R] = {};
  for (int i = threadIdx.x * 8; i < k; i += WARP_SIZE * 8) {
    uint4 u = *reinterpret_cast<const uint4*>(w + i);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < count) {
        uint4 v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          v[j] = reinterpret_cast<const uint4*>(
              x + static_cast<int64_t>(r) * k + i)[j];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sums[r] = fmaf(
              reinterpret_cast<const float*>(v)[e],
              static_cast<float>(reinterpret_cast<const T*>(&u)[e]),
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
        out[static_cast<int64_t>(r) * n] = sum;
      }
    }
  }
}

} // namespace cu

void mv_rows(
    const array& x,
    const array& w,
    int64_t ld,
    array& out,
    cu::CommandEncoder& encoder) {
  const float* px = gpu_ptr<float>(x);
  const void* pw = gpu_ptr<void>(w);
  float* po = gpu_ptr<float>(out);
  int n = out.shape(-1), k = x.shape(-1), b = out.size() / n;

  auto launch = [&]<int R, typename T>() {
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_output_array(out);
    void* args[] = {&px, &pw, &po, &b, &n, &k, &ld};
    encoder.add_kernel_node_raw(
        reinterpret_cast<void*>(&cu::mv_rows_kernel<R, T>),
        dim3(cuda::ceil_div(n, 8), cuda::ceil_div(b, R)),
        dim3(WARP_SIZE, 8),
        {},
        0,
        args);
  };
  auto rows = [&]<typename T>() {
    b == 1       ? launch.template operator()<1, T>()
        : b == 2 ? launch.template operator()<2, T>()
        : b <= 4 ? launch.template operator()<4, T>()
                 : launch.template operator()<8, T>();
  };
  w.dtype() == float16 ? rows.template operator()<cutlass::half_t>()
                       : rows.template operator()<cutlass::bfloat16_t>();
}

} // namespace mlx::core
