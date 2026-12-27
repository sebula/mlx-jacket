// MLX's CUDA side as a second library beside the Mac's MLX (card.h): the table it gives, and arrays coming to the card.
#include "mlx/card.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string_view>
#include <typeinfo>

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/distributed/primitives.h"
#include "mlx/primitives.h"

namespace mlx::core {
namespace cu {
// allocator.cpp, device.cpp, eval.cpp
extern const CardHost* card_host;
void drop_host_copy(const CudaBuffer*);
void* host_copy(CudaBuffer&, cudaStream_t);
extern int first_card;
extern void (*run_primitive)(
    Primitive&,
    const std::vector<array>&,
    std::vector<array>&);
} // namespace cu

namespace {

using Run = void (*)(Primitive&, const std::vector<array>&, std::vector<array>&);
using Table = std::unordered_map<std::string_view, Run>;

// Operations are made by the Mac's MLX, so a virtual call would reach Metal's function. Naming the class calls the one
// in this library.
template <typename P>
void op(Table& t) {
  t[typeid(P).name()] =
      [](Primitive& p, const std::vector<array>& in, std::vector<array>& out) {
        if constexpr (std::is_base_of_v<UnaryPrimitive, P>) {
          static_cast<P&>(p).P::eval_gpu(in, out[0]);
        } else {
          static_cast<P&>(p).P::eval_gpu(in, out);
        }
      };
}

void run(Primitive& p, const std::vector<array>& in, std::vector<array>& out) {
  static const Table table = []() {
    Table t;
    op<Abs>(t);
    op<Add>(t);
    op<AddMM>(t);
    op<Arange>(t);
    op<ArcCos>(t);
    op<ArcCosh>(t);
    op<ArcSin>(t);
    op<ArcSinh>(t);
    op<ArcTan>(t);
    op<ArcTan2>(t);
    op<ArcTanh>(t);
    op<ArgPartition>(t);
    op<ArgReduce>(t);
    op<ArgSort>(t);
    op<AsStrided>(t);
    op<AsType>(t);
    op<BitwiseBinary>(t);
    op<BitwiseInvert>(t);
    op<BlockMaskedMM>(t);
    op<Broadcast>(t);
    op<BroadcastAxes>(t);
    op<Ceil>(t);
    op<Cholesky>(t);
    op<Compiled>(t);
    op<Concatenate>(t);
    op<Conjugate>(t);
    op<Contiguous>(t);
    op<Convolution>(t);
    op<Copy>(t);
    op<Cos>(t);
    op<Cosh>(t);
    op<CustomTransforms>(t);
    op<Depends>(t);
    op<DivMod>(t);
    op<Divide>(t);
    op<DynamicSlice>(t);
    op<DynamicSliceUpdate>(t);
    op<Eig>(t);
    op<Eigh>(t);
    op<Equal>(t);
    op<Erf>(t);
    op<ErfInv>(t);
    op<Exp>(t);
    op<ExpandDims>(t);
    op<Expm1>(t);
    op<FFT>(t);
    op<Flatten>(t);
    op<Floor>(t);
    op<FloorDivide>(t);
    op<Full>(t);
    op<Gather>(t);
    op<GatherAxis>(t);
    op<GatherMM>(t);
    op<GatherQMM>(t);
    op<GatherQQMM>(t);
    op<Greater>(t);
    op<GreaterEqual>(t);
    op<GroupedMM>(t);
    op<Hadamard>(t);
    op<Imag>(t);
    op<Inverse>(t);
    op<LUF>(t);
    op<Less>(t);
    op<LessEqual>(t);
    op<Load>(t);
    op<Log>(t);
    op<Log1p>(t);
    op<LogAddExp>(t);
    op<LogSumExp>(t);
    op<LogicalAnd>(t);
    op<LogicalNot>(t);
    op<LogicalOr>(t);
    op<MaskedScatter>(t);
    op<Matmul>(t);
    op<Maximum>(t);
    op<Minimum>(t);
    op<Multiply>(t);
    op<Negative>(t);
    op<NotEqual>(t);
    op<NumberOfElements>(t);
    op<Pad>(t);
    op<Partition>(t);
    op<Power>(t);
    op<QQMatmul>(t);
    op<QRF>(t);
    op<QuantizedMatmul>(t);
    op<RandomBits>(t);
    op<Real>(t);
    op<Reduce>(t);
    op<Remainder>(t);
    op<Reshape>(t);
    op<Round>(t);
    op<SVD>(t);
    op<Scan>(t);
    op<Scatter>(t);
    op<ScatterAxis>(t);
    op<SearchSorted>(t);
    op<SegmentedMM>(t);
    op<Select>(t);
    op<Sigmoid>(t);
    op<Sign>(t);
    op<SignBit>(t);
    op<Sin>(t);
    op<Sinh>(t);
    op<Slice>(t);
    op<SliceUpdate>(t);
    op<Softmax>(t);
    op<Sort>(t);
    op<Split>(t);
    op<Sqrt>(t);
    op<Square>(t);
    op<Squeeze>(t);
    op<StopGradient>(t);
    op<Subtract>(t);
    op<Tan>(t);
    op<Tanh>(t);
    op<Transpose>(t);
    op<Unflatten>(t);
    op<View>(t);
    op<distributed::AllGather>(t);
    op<distributed::AllReduce>(t);
    op<distributed::Recv>(t);
    op<distributed::ReduceScatter>(t);
    op<distributed::Send>(t);
    op<fast::ConvertFP8>(t);
    op<fast::CrossEntropy>(t);
    op<fast::CrossEntropyVJP>(t);
    op<fast::CustomKernel>(t);
    op<fast::GatedDeltaUpdate>(t);
    op<fast::GatedDeltaUpdateVJP>(t);
    op<fast::LayerNorm>(t);
    op<fast::LayerNormVJP>(t);
    op<fast::Quantize>(t);
    op<fast::RMSNorm>(t);
    op<fast::RMSNormVJP>(t);
    op<fast::RoPE>(t);
    op<fast::ScaledDotProductAttention>(t);
    op<fast::ScaledDotProductAttentionVJP>(t);
    return t;
  }();
  if (auto it = table.find(typeid(p).name()); it != table.end()) {
    it->second(p, in, out);
  } else if (std::string_view(p.name()) != "Synchronize") {
    throw std::runtime_error(
        std::string("[mlx] ") + p.name() + " can't run on an NVIDIA card.");
  }
}

// A program that only has work for the Mac's GPU starts nothing on the card (its memory may be full): until the first
// stream there, questions about the card's memory are answered here and limits are kept.
std::atomic<bool> used{false};
std::mutex limits;
size_t cache_limit = SIZE_MAX, memory_limit = SIZE_MAX;

void apply_limits() {
  static const size_t own_cache = [] {
    auto own = cu::allocator().set_cache_limit(0);
    cu::allocator().set_cache_limit(own);
    return own;
  }();
  static const size_t own_memory = [] {
    auto own = cu::allocator().set_memory_limit(0);
    cu::allocator().set_memory_limit(own);
    return own;
  }();
  cu::allocator().set_cache_limit(std::min(cache_limit, own_cache));
  cu::allocator().set_memory_limit(std::min(memory_limit, own_memory));
  if (cu::allocator().get_cache_memory() > cache_limit) { // the card may free nothing for a long time
    cu::allocator().clear_cache();
  }
}

void use() {
  if (!used) {
    std::lock_guard lock(limits);
    if (!used) {
      gpu::init();
      apply_limits();
      used = true;
    }
  }
}

cu::CudaBuffer& cbuf(allocator::Buffer b) {
  return *static_cast<cu::CudaBuffer*>(b.ptr());
}

void eval(array& arr, bool needs_fence) {
  auto& encoder = cu::get_command_encoder(arr.primitive().stream());
  encoder.device().make_current();
  std::vector<array> kept; // a trace keeps its own inputs
  if (arr.is_tracer()) {
    kept = arr.inputs();
  }
  move_inputs(
      arr,
      // also Metal's null buffer of an empty array: the card's has an address
      [](allocator::Buffer b) { return !b.is_card(); },
      [&](const array& in) {
        return moved(in, [&](size_t offset, size_t n) {
          auto data = cu::malloc_async(n, encoder);
          if (n) {
            auto& to = cbuf(data.buffer());
            auto* from =
                static_cast<char*>(cu::card_host->raw_ptr(in.buffer())) +
                offset;
            if (to.device == -1) {
              std::memcpy(to.data, from, n);
            } else {
              // returns when `from` has been read
              CHECK_CUDA_ERROR(cudaMemcpyAsync(
                  to.data,
                  from,
                  n,
                  cudaMemcpyHostToDevice,
                  encoder.stream()));
            }
          }
          return data;
        });
      });
  for (auto& in : arr.inputs()) { // its memory may be the result's: the CPU's copy of it is old then
    if (in.is_donatable() && in.buffer().ptr()) {
      cu::drop_host_copy(&cbuf(in.buffer()));
    }
  }
  gpu::eval(arr, needs_fence);
  if (!kept.empty()) {
    arr.inputs() = std::move(kept);
  }
}

void read(allocator::Buffer b, size_t offset, size_t n, void* to) {
  auto& buf = cbuf(b);
  if (buf.device == -1) {
    std::memcpy(to, static_cast<char*>(buf.data) + offset, n);
  } else {
    cu::device(buf.device).make_current();
    CHECK_CUDA_ERROR(cudaMemcpy(
        to,
        static_cast<char*>(buf.data) + offset,
        n,
        cudaMemcpyDeviceToHost));
  }
}

} // namespace

extern "C" __attribute__((visibility("default"))) const Card* mlx_card_open(
    const CardHost* host) {
  int count = gpu::device_count();
  if (count < 1) {
    return nullptr;
  }
  cu::card_host = host;
  cu::first_card = 1;
  cu::run_primitive = run;
  static const Card c = {
      count,
      gpu::device_info,
      [](Stream s) {
        use();
        gpu::new_stream(s);
      },
      [](Stream s) {
        use();
        gpu::new_thread_unsafe_stream(s);
      },
      eval,
      gpu::finalize,
      gpu::synchronize,
      []() {
        if (used) {
          gpu::clear_streams();
        }
      },
      [](Stream s, std::function<void(const std::string*)> f) {
        auto& encoder = cu::get_command_encoder(s);
        encoder.add_completed_handler(
            [f = std::move(f)]() { f(failure()); });
        encoder.commit();
      },
      &untold_failure,
      [](allocator::Buffer b) { return b.raw_ptr(); },
      [](allocator::Buffer b) { return cu::allocator().size(b); },
      [](allocator::Buffer b) { cu::allocator().free(b); },
      read,
      [](allocator::Buffer b, Stream s) { // CPU steps take the address before they run: the copy must be right by then
        if (b.ptr() && cbuf(b).device != -1) {
          auto& encoder = cu::get_command_encoder(s);
          encoder.commit();
          cu::host_copy(cbuf(b), encoder.stream());
        }
      },
      []() { return used && cu::allocator().over_memory_limit(); },
      []() {
        if (used) {
          cu::allocator().clear_cache();
        }
      },
      []() { return used ? cu::allocator().get_active_memory() : 0; },
      []() { return used ? cu::allocator().get_peak_memory() : 0; },
      []() {
        if (used) {
          cu::allocator().reset_peak_memory();
        }
      },
      []() { return used ? cu::allocator().get_cache_memory() : 0; },
      [](size_t limit) {
        std::lock_guard lock(limits);
        cache_limit = limit;
        if (used) {
          apply_limits();
        }
      },
      [](size_t limit) {
        std::lock_guard lock(limits);
        memory_limit = limit;
        if (used) {
          apply_limits();
        }
      },
#define X(NAME) &fast::NAME::use_fallback,
      MLX_CARD_FAST(X)
#undef X
      &fast::ScaledDotProductAttention::supports_bool_mask,
      &fast::cuda_kernel,
      &fast::precompiled_cuda_kernel,
      &cu::get_arch_list};
  return &c;
}

} // namespace mlx::core
