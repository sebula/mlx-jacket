// The NVIDIA card beside the Mac's GPU. MLX itself (this library) runs the Mac's GPU, gpu 0. MLX's CUDA side is a
// second library, libmlx_cuda.dylib, found next to this one; its cards are gpu 1, 2, ... Both have functions of the
// same names (Add::eval_gpu, ...); the Mac's linker keeps them apart, and this table is the only way across.
#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <variant>

#include "mlx/array.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"

namespace mlx::core {

using GpuInfo =
    std::unordered_map<std::string, std::variant<std::string, size_t>>;

// What the CUDA library asks of this one: memory that isn't the card's
struct CardHost {
  void* (*raw_ptr)(allocator::Buffer);
  size_t (*size)(allocator::Buffer);
  void (*free)(allocator::Buffer);
};

struct Card {
  int count; // how many cards
  const GpuInfo& (*info)(int);
  // streams (backend/gpu/eval.h)
  void (*new_stream)(Stream);
  void (*new_thread_unsafe_stream)(Stream);
  void (*eval)(array&, bool);
  void (*finalize)(Stream);
  void (*synchronize)(Stream);
  void (*clear_streams)();
  // runs when all work given to the stream so far is done, or won't be: then with what the card reported
  void (*when_done)(Stream, std::function<void(const std::string*)>);
  // what the card reported when it takes no more work, once, if no error has told the program yet
  const std::string* (*untold_failure)();
  // memory
  void* (*raw_ptr)(allocator::Buffer);
  size_t (*size)(allocator::Buffer);
  void (*free)(allocator::Buffer);
  // part of a buffer into the Mac's memory; its work must be done
  void (*read)(allocator::Buffer, size_t offset, size_t n, void* to);
  // the whole buffer into memory the CPU reads, after the stream's work so far
  void (*to_host)(allocator::Buffer, Stream);
  bool (*over_memory_limit)();
  void (*clear_cache)();
  size_t (*active_memory)();
  size_t (*peak_memory)();
  void (*reset_peak_memory)();
  size_t (*cache_memory)();
  // the Mac's new limits, for the card too as far as they are under its own
  void (*set_cache_limit)(size_t);
  void (*set_memory_limit)(size_t);
  // which fast operations it has
#define MLX_CARD_FAST(X)                                       \
  X(RMSNorm)                                                   \
  X(CrossEntropy)                                              \
  X(LayerNorm)                                                 \
  X(RoPE)                                                      \
  X(ScaledDotProductAttention)                                 \
  X(ScaledDotProductAttentionVJP)                              \
  X(GatedDeltaUpdate)                                          \
  X(GatedDeltaUpdateVJP)
#define X(NAME) decltype(&fast::NAME::use_fallback) NAME;
  MLX_CARD_FAST(X)
#undef X
  bool (*supports_bool_mask)();
  // kernels a program brings itself (fast.h)
  decltype(&fast::cuda_kernel) cuda_kernel;
  decltype(&fast::precompiled_cuda_kernel) precompiled_cuda_kernel;
  std::vector<std::string> (*arch_list)();
};

// The card, or null: no CUDA library, no Jacket, no card, or MLX_CARD=0
const Card* card();

inline bool on_card(const Device& d) {
  return d.type == Device::gpu && d.index > 0 && card();
}

// Whether the device's operations are CUDA's: always in MLX's own CUDA build, for the card in the joint one
inline bool runs_cuda(const Device& d) {
#ifdef MLX_USE_CUDA
  return d.type == Device::gpu;
#else
  return on_card(d);
#endif
}

// The synchronizer of an eval has all its outputs as inputs, and reads none
inline bool reads_inputs(const array& a) {
  return a.has_primitive() &&
      std::string_view(a.primitive().name()) != "Synchronize";
}

// An array over the part of `in`'s buffer it covers, copied: fill(offset, n) gives the memory with those n bytes
template <typename F>
array moved(const array& in, F&& fill) {
  int64_t lo = 0, hi = 0;
  for (int i = 0; i < in.ndim(); i++) {
    auto d = (in.shape(i) - 1) * in.strides(i);
    (d < 0 ? lo : hi) += d;
  }
  if (in.flags().contiguous) { // kernels go over data_size elements then
    hi = std::max<int64_t>(hi, lo + static_cast<int64_t>(in.data_size()) - 1);
  }
  int64_t item = in.itemsize();
  size_t n = in.size() ? (hi - lo + 1) * item : 0;
  array out(in.shape(), in.dtype(), nullptr, {});
  out.set_data(
      fill(static_cast<size_t>(in.offset() + lo * item), n),
      in.data_size(),
      in.strides(),
      in.flags(),
      -lo * item);
  out.set_status(array::Status::available);
  return out;
}

// Copies made for the evaluation this thread is in, by the array and the stream they are for: what several operations
// read (what one layer hands to the next, a mask) goes over once. The array is kept too, so its id stays its own.
using Moved = std::map<std::pair<std::uintptr_t, int>, std::pair<array, array>>;
MLX_API Moved& moved_arrays();

// Each input for which `other(buffer)` holds, replaced by its copy
template <typename P, typename F>
void move_inputs(array& arr, P&& other, F&& move) {
  if (!reads_inputs(arr)) {
    return;
  }
  auto& done = moved_arrays();
  int stream = arr.primitive().stream().index;
  for (auto& in : arr.inputs()) {
    if (!in.data_shared_ptr() || !other(in.buffer())) {
      continue;
    }
    std::pair key{in.id(), stream};
    auto it = done.find(key);
    if (it == done.end()) {
      size_t held = in.nbytes(); // not for weights that are always on the wrong side
      for (auto& [_, a] : done) {
        held += a.second.nbytes();
      }
      if (held > (256 << 20)) {
        done.clear();
      }
      it = done.emplace(key, std::pair{in, move(in)}).first;
    }
    in = it->second.second;
  }
}

} // namespace mlx::core
