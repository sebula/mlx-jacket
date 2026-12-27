// A convolution is a sum over the kernel's points, and what one point adds is a matrix multiplication: rows of the input,
// some places further, times that point's channels. BLAS takes both where they are: a stride of the output's or the
// input's samples is a longer row, a dilation only another start. Exact 32 bits at the card's full speed, without
// memory of its own; cuDNN's exact convolutions are ten times slower than its ones with reduced inputs.
#include "mlx/backend/cuda/conv/conv32.h"

#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/gpu/copy.h"

#include <algorithm>

namespace mlx::core {

namespace {

constexpr int64_t MAX_CALLS = 512;

// Along one dimension, the samples that a kernel's point connects: out[o + i * o_step] += in[x + i * x_step] * w
struct Line {
  int64_t o, x, n, o_step, x_step, o_size, x_size;
};

class ShiftedGemm : public CublasMatmulBase {
 public:
  // (m, k) from |in| with rows of lda, times the transposed (n, k) with rows of ldb, added to (m, n) with rows of ldc
  ShiftedGemm(
      cu::Device& device, int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldb, int64_t ldc, int64_t batch,
      int64_t in_stride, int64_t out_stride) {
    init_base(
        device, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, false, m, k, lda, true, k, n, ldb, batch, in_stride, 0);
    CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(out_desc_));
    out_desc_ = nullptr;
    out_desc_ = cublas_utils::create_matrix_layout(CUDA_R_32F, n, m, false, ldc, batch, out_stride);
    // The library may expect 16 bytes otherwise, and a shifted start has only a number's own
    CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceCreate(&own_));
    uint64_t workspace = 32 << 20;
    CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceSetAttribute(
        own_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)));
    uint32_t bytes = sizeof(float);
    for (auto a : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                   CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
      CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceSetAttribute(own_, a, &bytes, sizeof(bytes)));
    }
    pref_ = own_;
  }

  ~ShiftedGemm() override {
    cublasLtMatmulPreferenceDestroy(own_);
  }

  void add(cu::CommandEncoder& encoder, float* out, const float* in, const float* wt) {
    const float one = 1;
    execute_matmul(encoder, out, in, wt, nullptr, &one, &one);
  }

 private:
  cublasLtMatmulPreference_t own_{nullptr};
};

} // namespace

bool conv32(
    const array& in, const array& wt, array& out, const std::vector<int>& strides, const std::vector<int>& padding_lo,
    const std::vector<int>& dilation, const std::vector<int>& input_dilation, int groups, bool flip, Stream s) {
  int nd = strides.size();
  int64_t points = 1, calls = groups;
  for (int i = 0; i < nd; ++i) {
    if (strides[i] != 1 && input_dilation[i] != 1) {
      return false;
    }
    points *= wt.shape(i + 1);
  }
  // One of the outer dimensions is the batch of one call, the others are loops
  int64_t loops = 1, most = 1;
  for (int i = 0; i < nd; ++i) {
    loops *= out.shape(i);
    most = std::max<int64_t>(most, out.shape(i));
  }
  calls *= points * (loops / most);
  if (calls > MAX_CALLS) {
    return false;
  }

  auto& encoder = cu::get_command_encoder(s);
  array x = in, w = wt;
  if (!x.flags().row_contiguous) {
    x = contiguous_copy_gpu(x, s);
    encoder.add_temporary(x);
  }
  if (!w.flags().row_contiguous) {
    w = contiguous_copy_gpu(w, s);
    encoder.add_temporary(w);
  }
  // Told before every step: MLX lets steps overlap otherwise, and all of these add to the same output
  auto uses = [&] {
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(out);
    encoder.set_output_array(out);
  };
  {
    encoder.set_output_array(out);
    auto capture = encoder.capture_context();
    CHECK_CUDA_ERROR(cudaMemsetAsync(gpu_ptr<void>(out), 0, out.nbytes(), encoder.stream()));
  }

  const int64_t c_in = x.shape(-1), c_out = out.shape(-1), k = c_in / groups, n = c_out / groups, ldb = points * k;
  for (int64_t p = 0; p < points; ++p) {
    std::vector<Line> lines = {{0, 0, x.shape(0), 1, 1, x.shape(0), x.shape(0)}};
    int64_t rest = p, inner = points;
    bool any = true;
    for (int i = 0; i < nd && any; ++i) {
      inner /= wt.shape(i + 1);
      int64_t at = rest / inner;
      rest %= inner;
      if (flip) {
        at = wt.shape(i + 1) - 1 - at;
      }
      // out[o] takes in[(o * stride + shift) / input_dilation], where that is a whole number
      int64_t shift = at * dilation[i] - padding_lo[i], xs = x.shape(i + 1), os = out.shape(i + 1);
      Line l{0, 0, 0, 1, 1, os, xs};
      if (int64_t e = input_dilation[i]; e != 1) {
        l.o_step = e;
        l.x = shift > 0 ? (shift + e - 1) / e : 0;
        l.o = l.x * e - shift;
        l.n = l.o < os ? std::min((os - 1 - l.o) / e + 1, xs - l.x) : 0;
      } else {
        int64_t t = strides[i];
        l.x_step = t;
        l.o = shift < 0 ? (-shift + t - 1) / t : 0;
        l.x = l.o * t + shift;
        l.n = l.x < xs ? std::min((xs - 1 - l.x) / t + 1, os - l.o) : 0;
      }
      any = l.n > 0;
      // Whole rows after each other are one long one
      Line& b = lines.back();
      if (l.n == os && l.n == xs && l.o_step == 1 && l.x_step == 1 && b.o_step == 1 && b.x_step == 1) {
        b = {b.o * os, b.x * xs, b.n * os, 1, 1, b.o_size * os, b.x_size * xs};
      } else {
        lines.push_back(l);
      }
    }
    if (!any) {
      continue;
    }
    // How far apart two samples are, in numbers
    std::vector<int64_t> o_far(lines.size(), c_out), x_far(lines.size(), c_in);
    for (int i = lines.size() - 2; i >= 0; --i) {
      o_far[i] = o_far[i + 1] * lines[i + 1].o_size;
      x_far[i] = x_far[i + 1] * lines[i + 1].x_size;
    }
    int64_t o0 = 0, x0 = 0;
    for (int i = 0; i < lines.size(); ++i) {
      o0 += lines[i].o * o_far[i];
      x0 += lines[i].x * x_far[i];
    }
    int last = lines.size() - 1, together = -1;
    for (int i = 0; i < last; ++i) {
      if (together < 0 || lines[i].n > lines[together].n) {
        together = i;
      }
    }
    auto& l = lines[last];
    int64_t batch = 1, o_batch = 0, x_batch = 0;
    if (together >= 0) {
      batch = lines[together].n;
      o_batch = lines[together].o_step * o_far[together];
      x_batch = lines[together].x_step * x_far[together];
    }
    ShiftedGemm gemm(
        encoder.device(), l.n, n, k, l.x_step * c_in, ldb, l.o_step * c_out, batch, x_batch, o_batch);
    std::vector<int64_t> at(lines.size(), 0);
    while (true) {
      int64_t o1 = o0, x1 = x0;
      for (int i = 0; i < last; ++i) {
        o1 += at[i] * lines[i].o_step * o_far[i];
        x1 += at[i] * lines[i].x_step * x_far[i];
      }
      for (int g = 0; g < groups; ++g) {
        uses();
        gemm.add(
            encoder,
            gpu_ptr<float>(out) + o1 + g * n,
            gpu_ptr<float>(x) + x1 + g * k,
            gpu_ptr<float>(w) + g * n * ldb + p * k);
      }
      int i = last - 1;
      for (; i >= 0; --i) {
        if (i != together) {
          if (++at[i] < lines[i].n) {
            break;
          }
          at[i] = 0;
        }
      }
      if (i < 0) {
        break;
      }
    }
  }
  return true;
}

} // namespace mlx::core
