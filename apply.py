#!/usr/bin/env python3
"""apply.py SRC DEPS: what MLX needs to build its CUDA side on the Mac with the Jacket SDK. Each change must find its
place, or the script stops: then MLX changed there and the change wants another look. Safe to run twice.
SRC: MLX's source. DEPS: the open-source parts its build downloads (cccl-src, cutlass-src, fmt-src, ...)."""
import pathlib, re, shutil, sys
src, deps = map(pathlib.Path, sys.argv[1:3]); here = pathlib.Path(__file__).parent

def sub(path, old, new, count=1):
    s = path.read_text()
    if new in s: return
    assert s.count(old) == count, f"{path}: found {s.count(old)} times, not {count}: {old[:70]!r}"
    path.write_text(s.replace(old, new)); print("changed", path)

# cuDNN's version is given, not read from NVIDIA's header
shutil.copyfile(here / "FindCUDNN.cmake", src / "cmake/FindCUDNN.cmake")

# 1. The Mac's own half types (__fp16) can't be parameters in device code. In the device pass only, MLX's struct types
#    of the same size stand in; the host pass keeps the native ones, so all host objects agree.
half = src / "mlx/types/half_types.h"
sub(half, "#ifdef __ARM_FEATURE_FP16_SCALAR_ARITHMETIC", "#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) && !defined(__CUDA_ARCH__)")
sub(half, "#ifdef __ARM_FEATURE_BF16", "#if defined(__ARM_FEATURE_BF16) && !defined(__CUDA_ARCH__)")

# 2. On the Mac long double is double, so fmt takes this path for it, and the device pass has no isnan(long double)
sub(deps / "fmt-src/include/fmt/format.h", "write_nonfinite<Char>(out, std::isnan(value), {}, s);\n\n  auto dec",
    "write_nonfinite<Char>(out, value != value, {}, s);\n\n  auto dec")

# 3. clang allows no constructors in __shared__ memory (nvcc skips them): raw bytes, seen as the array
cuda = src / "mlx/backend/cuda"
macro = """
// An array in shared memory whose type may have a constructor, which clang refuses there and nvcc never runs.
#define MLX_SHARED_ARRAY(NAME, T, ...)                                       \\
  __shared__ alignas(T) char NAME##_raw[sizeof(T __VA_ARGS__)];              \\
  auto& NAME = *reinterpret_cast<T(*) __VA_ARGS__>(NAME##_raw)
"""
utils = cuda / "device/utils.cuh"
s = utils.read_text()
if "MLX_SHARED_ARRAY" not in s:
    assert s.count("#pragma once\n") == 1; utils.write_text(s.replace("#pragma once\n", "#pragma once\n" + macro, 1))
def shared(name, count):
    p = cuda / name; s = p.read_text()
    new, n = re.subn(r"__shared__ (U|A|T|Out|ValT|IdxT|AccT)\s+(\w+)((?:\[[^\]]+\])+);", r"MLX_SHARED_ARRAY(\2, \1, \3);", s)
    if not n and s.count("MLX_SHARED_ARRAY(") == count: return
    assert n == count, f"{name}: {n} shared arrays, not {count}"
    p.write_text(new); print("changed", p)
for name, count in (("reduce/all_reduce.cu", 1), ("reduce/row_reduce.cu", 2), ("reduce/col_reduce.cu", 1),
                    ("copy/copy_general_input.cu", 1), ("sort.cu", 10), ("scan.cu", 2), ("device/hadamard.cuh", 1),
                    ("scaled_dot_product_attention.cu", 7), ("softmax.cu", 2), ("logsumexp.cu", 2)): shared(name, count)

# 4. macOS has no sem_timedwait, which CCCL's pthread code names: the SDK's shim, for plain C++ files too
sub(cuda / "CMakeLists.txt", "target_compile_definitions(mlx PRIVATE MLX_USE_CUDA)\n",
    "target_compile_definitions(mlx PRIVATE MLX_USE_CUDA)\n"
    "if(APPLE)\n  target_compile_options(mlx PRIVATE \"$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${JACKET_SDK}/clang/mac_shim.h>\")\n"
    "  # linked by the SDK's nvcc, which adds the stubs for the CUDA calls\n  set_target_properties(mlx PROPERTIES LINKER_LANGUAGE CUDA)\nendif()\n")

# 5. CUTLASS: the type the call takes (uint64_t and size_t differ on macOS)
sub(deps / "cutlass-src/include/cutlass/gemm/kernel/tile_scheduler_params.h",
    "      uint64_t barrier_workspace_size = 0;\n      uint64_t reduction_workspace_size = 0;",
    "      size_t barrier_workspace_size = 0;\n      size_t reduction_workspace_size = 0;")

# 6. A #pragma made by a macro: standard C++ spells it _Pragma (nvcc takes the other form too)
for p in cuda.rglob("*.cu*"):
    s = p.read_text()
    if "#define PRAGMA_LOOP_UNROLL #pragma unroll" in s:
        p.write_text(s.replace("#define PRAGMA_LOOP_UNROLL #pragma unroll", '#define PRAGMA_LOOP_UNROLL _Pragma("unroll")')); print("changed", p)

# 7. CCCL 3.1.3: clang wants deduction guides for both sides or none
p = deps / "cccl-src/include/cuda/std/string_view"; s = p.read_text()
new, n = re.subn(r"^_CCCL_HOST basic_string_view\(", "_CCCL_HOST_DEVICE basic_string_view(", s, flags=re.M)
if n: assert n == 4, n; p.write_text(new); print("changed", p)

# 8. MLX's C++ tests call CUDA themselves: the same linker for them
p = src / "tests/CMakeLists.txt"; s = p.read_text()
if "LINKER_LANGUAGE" not in s:
    p.write_text(s.rstrip("\n") + "\n\nif(APPLE AND MLX_BUILD_CUDA)\n  set_target_properties(tests PROPERTIES LINKER_LANGUAGE CUDA)\nendif()\n"); print("changed", p)

# 9. No managed memory through Jacket (cudaMallocManaged): MLX's own path for systems without it (Windows, Jetson),
#    page-locked memory and copies, whatever the driver reports
sub(cuda / "device.cpp", "      &memory_pools_, cudaDevAttrMemoryPoolsSupported, device_));\n",
    "      &memory_pools_, cudaDevAttrMemoryPoolsSupported, device_));\n"
    "#ifdef __APPLE__\n  concurrent_managed_access_ = 0;\n  managed_memory_ = 0;\n#endif\n")

# 10. A Mac may have no card: available means there is one
p = cuda / "device_info.cpp"; s = p.read_text()
if "device_count() > 0" not in s:
    assert s.count("bool is_available() {\n  return true;\n}") == 2
    a, b, c = s.split("bool is_available() {\n  return true;\n}")
    p.write_text(a + "bool is_available() {\n  static bool any = device_count() > 0;\n  return any;\n}" + b +
                 "bool is_available() {\n  return gpu::is_available();\n}" + c)
    q = p.read_text(); i = q.index("namespace gpu {\n"); p.write_text(q[:i] + "namespace gpu {\n\nint device_count();\n" + q[i+16:]); print("changed", p)

# 11. Kernel arguments are passed by address, and the kernel takes its own types' sizes: each is converted first.
#     On arm64 half minus half is a float (4 bytes) where the kernel takes a half (2): arange in float16 gave zeros.
sub(cuda / "device.h", """    constexpr size_t num = sizeof...(Params);
    void* ptrs[num];
    size_t i = 0;
    ([&](auto&& p) { ptrs[i++] = static_cast<void*>(&p); }(
         std::forward<Params>(params)),
     ...);
    if constexpr (std::is_same_v<F, CUfunction>) {
      add_kernel_node_raw(
          func, grid_dim, block_dim, cluster_dim, smem_bytes, ptrs);
    } else {
      add_kernel_node_raw(
          reinterpret_cast<void*>(func),
          grid_dim,
          block_dim,
          cluster_dim,
          smem_bytes,
          ptrs);
    }
""", """    constexpr size_t num = sizeof...(Params);
    void* ptrs[num];
    size_t i = 0;
    if constexpr (std::is_same_v<F, CUfunction>) {
      ([&](auto&& p) { ptrs[i++] = static_cast<void*>(&p); }(
           std::forward<Params>(params)),
       ...);
      add_kernel_node_raw(
          func, grid_dim, block_dim, cluster_dim, smem_bytes, ptrs);
    } else {
      [&]<typename... Ts>(void (*)(Ts...)) {
        std::tuple<std::remove_cv_t<Ts>...> args{
            (std::remove_cv_t<Ts>)(params)...};
        std::apply(
            [&](auto&... p) { ((ptrs[i++] = static_cast<void*>(&p)), ...); },
            args);
        add_kernel_node_raw(
            reinterpret_cast<void*>(func),
            grid_dim,
            block_dim,
            cluster_dim,
            smem_bytes,
            ptrs);
      }(func);
    }
""")

# ---- One MLX for the Mac's GPU and the card (card/card.h). The changes do nothing in a build with one of the two. ----
m, c, metal = src / "mlx", cuda, src / "mlx/backend/metal"
for f, to in (("card.h", m), ("card.cpp", m), ("card_cuda.cpp", c)):
    a, b = (here / "card" / f).read_text(), to / f
    if not b.exists() or b.read_text() != a: b.write_text(a); print("wrote", b)
sub(m / "CMakeLists.txt", "          ${CMAKE_CURRENT_SOURCE_DIR}/array.cpp\n", "          ${CMAKE_CURRENT_SOURCE_DIR}/array.cpp\n          ${CMAKE_CURRENT_SOURCE_DIR}/card.cpp\n")
sub(c / "CMakeLists.txt", "${CMAKE_CURRENT_SOURCE_DIR}/allocator.cpp\n", "${CMAKE_CURRENT_SOURCE_DIR}/allocator.cpp\n          ${CMAKE_CURRENT_SOURCE_DIR}/card_cuda.cpp\n")
# Metal's kernels as a file made elsewhere (MLX's own release has it): no Metal compiler needed
sub(metal / "CMakeLists.txt", "add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/kernels)", "if(NOT MLX_METALLIB_READY)\n  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/kernels)\nendif()")

# and the order of the kernels' headers from clang, with empty ones in place of Metal's own (left out of the text anyway)
sub(metal / "make_compiled_preamble.sh", 'CCC="xcrun -sdk macosx metal -x metal"\n', """CCC="xcrun -sdk macosx metal -x metal"
if ! $CCC --version >/dev/null 2>&1; then
  OWN=$(mktemp -d)/Xcode.app; mkdir -p "$OWN"; trap 'rm -rf "${OWN%/*}"' EXIT
  for h in $(grep -rhoE '#include <[^>]+>' "${SRC_DIR}/mlx/backend/metal/kernels" | sed 's/.*<//;s/>//' | sort -u); do
    mkdir -p "$OWN/$(dirname $h)"; echo > "$OWN/$h"
  done
  CCC="clang -x c++ -nostdinc -nostdinc++ -isystem $OWN -D__METAL_VERSION__=400"
fi
""")

# a buffer knows whose it is
sub(m / "allocator.h", """  void* ptr_;

 public:
  explicit Buffer(void* ptr) : ptr_(ptr) {};
""", """  void* ptr_;
  bool card_;

 public:
  explicit Buffer(void* ptr, bool card = false) : ptr_(ptr), card_(card) {};

  // An NVIDIA card's (backend/cuda), not the Mac GPU's
  bool is_card() const {
    return card_;
  }
""")
sub(c / "allocator.cpp", "return Buffer{new CudaBuffer{nullptr, 0, -1}};", "return Buffer{new CudaBuffer{nullptr, 0, -1}, true};")
sub(c / "allocator.cpp", "  return Buffer{buf};", "  return Buffer{buf, true};")
# The CPU reads a card's array in a copy, which stays until the array changes or goes. MLX moves the whole array out
# of the card instead: it then lies in page-locked memory, of which the card reaches under 2 GB on a Mac (a kernel
# given more of it fails, and the program waited for ever), and later work on it goes over the cable.
host_copies = """
static std::mutex host_mutex;
static std::unordered_map<const CudaBuffer*, void*> host_copies;

// Copied when the work given to `stream` so far is done; without one, when all launched work is.
void* host_copy(CudaBuffer& buf, cudaStream_t stream) {
  std::lock_guard lock(host_mutex);
  auto& to = host_copies[&buf];
  if (!to) {
    void* data = std::malloc(buf.size);
    if (!data) {
      host_copies.erase(&buf);
      throw std::runtime_error("[malloc] No memory to read the card's array.");
    }
    device(buf.device).make_current();
    auto err = stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    if (err == cudaSuccess) {
      err = cudaMemcpy(data, buf.data, buf.size, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
      std::free(data);
      host_copies.erase(&buf);
      CHECK_CUDA_ERROR(err);
    }
    to = data;
  }
  return to;
}

void drop_host_copy(const CudaBuffer* buf) {
  std::lock_guard lock(host_mutex);
  if (auto it = host_copies.find(buf); it != host_copies.end()) {
    std::free(it->second);
    host_copies.erase(it);
  }
}
"""
sub(c / "allocator.cpp", "// Any allocations smaller than this will try", "const CardHost* card_host = nullptr;\n" + host_copies + "\n// Any allocations smaller than this will try")
sub(c / "allocator.cpp", "void CudaAllocator::free(Buffer buffer) {\n", "void CudaAllocator::free(Buffer buffer) {\n  if (buffer.ptr() && !buffer.is_card()) {\n    return card_host->free(buffer);\n  }\n")
sub(c / "allocator.cpp", "size_t CudaAllocator::size(Buffer buffer) const {\n", "size_t CudaAllocator::size(Buffer buffer) const {\n  if (buffer.ptr() && !buffer.is_card()) {\n    return card_host->size(buffer);\n  }\n")
sub(c / "allocator.cpp", "    return nullptr;\n  }\n  auto& cbuf = *static_cast<cu::CudaBuffer*>(ptr_);", "    return nullptr;\n  }\n  if (!card_) {\n    return cu::card_host->raw_ptr(*this);\n  }\n  auto& cbuf = *static_cast<cu::CudaBuffer*>(ptr_);")
# 8 GB cards. MLX keeps freed memory up to 95 % of the whole card: here of what is free when it starts, with room for what
# the driver needs to prepare kernels. And where the card says it is full, MLX fails at once: here its cache goes back
# to the card first, once running work has ended.
sub(c / "allocator.cpp", "  memory_limit_ = total_memory_ * 0.95;\n", "  memory_limit_ = std::min<size_t>(total_memory_ * 0.95, free * 0.9);\n")
sub(c / "allocator.cpp", "      void* data = cuda_malloc_async(size, device, stream);\n      buf = new", """      void* data = nullptr;
      try {
        data = cuda_malloc_async(size, device, stream);
      } catch (const std::runtime_error&) {
        // What finished work held is given back by the worker thread, a moment after the work
        cudaDeviceSynchronize();
        Worker::settle();
        clear_cache();
        cudaDeviceSynchronize();
        data = cuda_malloc_async(size, device, stream);
      }
      buf = new""")
sub(c / "utils.cpp", '#include "mlx/backend/cuda/utils.h"\n', '#include "mlx/backend/cuda/utils.h"\n#include "mlx/backend/cuda/allocator.h"\n#include "mlx/backend/cuda/worker.h"\n')
sub(c / "utils.cpp", "  CHECK_CUDA_ERROR(cudaGraphInstantiate(&handle_, graph, nullptr, nullptr, 0));", """  auto err = cudaGraphInstantiate(&handle_, graph, nullptr, nullptr, 0);
  if (err == cudaErrorMemoryAllocation) {
    cudaDeviceSynchronize();
    cu::Worker::settle();
    cu::allocator().clear_cache();
    err = cudaGraphInstantiate(&handle_, graph, nullptr, nullptr, 0);
  }
  CHECK_CUDA_ERROR(err);""")
sub(c / "cudnn_utils.cpp", '#include "mlx/backend/cuda/cudnn_utils.h"\n', '#include "mlx/backend/cuda/cudnn_utils.h"\n#include "mlx/backend/cuda/allocator.h"\n')
sub(c / "cudnn_utils.cpp", """    RETURN_IF_ERROR(populate_cuda_graph(
        handle_, variant_pack, workspace_ptr, *cached_cuda_graph_));
""", """    if (populate_cuda_graph(
            handle_, variant_pack, workspace_ptr, *cached_cuda_graph_)
            .is_bad()) {
      cudaDeviceSynchronize();
      cu::allocator().clear_cache();
      cached_cuda_graph_.emplace(encoder.device());
      RETURN_IF_ERROR(populate_cuda_graph(
          handle_, variant_pack, workspace_ptr, *cached_cuda_graph_));
    }
""")
sub(c / "allocator.cpp", '#include "mlx/backend/cuda/allocator.h"\n', '#include "mlx/backend/cuda/allocator.h"\n#include "mlx/backend/cuda/worker.h"\n#include "mlx/card.h"\n#include <cstdlib>\n#include <unordered_map>\n')
sub(c / "allocator.cpp", "  cu::allocator().move_to_unified_memory(cbuf);\n  return cbuf.data;", "  return cbuf.device == -1 ? cbuf.data : cu::host_copy(cbuf, nullptr);")
sub(c / "allocator.cpp", "  if (!buf) {\n    return;\n  }\n  if (buf->size == 0) {", "  if (!buf) {\n    return;\n  }\n  drop_host_copy(buf);\n  if (buf->size == 0) {")
sub(c / "utils.h", "inline T* gpu_ptr(array& arr) {\n", "inline T* gpu_ptr(array& arr) {\n  if (arr.buffer().ptr() && !arr.buffer().is_card()) {\n    throw std::runtime_error(\"[cuda] An array in the Mac GPU's memory.\");\n  }\n")
sub(c / "device.cpp", "Device& device(mlx::core::Device d) {\n  return device(d.index);", "// 1 when the Mac's GPU is gpu 0 (card.h)\nint first_card = 0;\n\nDevice& device(mlx::core::Device d) {\n  return device(std::max(0, d.index - first_card));")
sub(c / "eval.cpp", "namespace mlx::core::gpu {\n\nvoid init() {", """namespace mlx::core::cu {
void (*run_primitive)(
    Primitive&,
    const std::vector<array>&,
    std::vector<array>&) =
    [](Primitive& p, const std::vector<array>& in, std::vector<array>& out) {
      p.eval_gpu(in, out);
    };
} // namespace mlx::core::cu

namespace mlx::core::gpu {

void init() {""")
sub(c / "eval.cpp", "    arr.primitive().eval_gpu(arr.inputs(), outputs);", "    cu::run_primitive(arr.primitive(), arr.inputs(), outputs);")

# Metal's side hands on what is the card's
inc = '#include "mlx/card.h"\n'
al = metal / "allocator.cpp"
sub(al, '#include "mlx/backend/metal/allocator.h"\n', '#include "mlx/backend/metal/allocator.h"\n' + inc)
sub(al, "  auto* buf = static_cast<MTL::Buffer*>(ptr_);\n  assert(", "  if (card_) {\n    return card()->raw_ptr(*this);\n  }\n  auto* buf = static_cast<MTL::Buffer*>(ptr_);\n  assert(")
sub(al, "void MetalAllocator::free(Buffer buffer) {\n", "void MetalAllocator::free(Buffer buffer) {\n  if (buffer.is_card()) {\n    return card()->free(buffer);\n  }\n")
sub(al, "size_t MetalAllocator::size(Buffer buffer) const {\n", "size_t MetalAllocator::size(Buffer buffer) const {\n  if (buffer.is_card()) {\n    return card()->size(buffer);\n  }\n")
sub(al, "  return metal::allocator().over_memory_limit();", "  return metal::allocator().over_memory_limit() ||\n      (card() && card()->over_memory_limit());")
sub(al, "void clear_cache() {\n  return metal::allocator().clear_cache();", "void clear_cache() {\n  if (card()) {\n    card()->clear_cache();\n  }\n  return metal::allocator().clear_cache();")
# memory in use: both GPUs' (the peak: their own peaks added, so at most that)
for f, g in (("get_active_memory", "active_memory"), ("get_peak_memory", "peak_memory"), ("get_cache_memory", "cache_memory")):
    sub(al, f"  return metal::allocator().{f}();", f"  return metal::allocator().{f}() +\n      (card() ? card()->{g}() : 0);")
for f in ("set_cache_limit", "set_memory_limit"):
    sub(al, f"size_t {f}(size_t limit) {{\n  return", f"size_t {f}(size_t limit) {{\n  if (card()) {{\n    card()->{f}(limit);\n  }}\n  return")
sub(al, "void reset_peak_memory() {\n", "void reset_peak_memory() {\n  if (card()) {\n    card()->reset_peak_memory();\n  }\n")
di = metal / "device_info.cpp"
sub(di, '#include "mlx/backend/gpu/device_info.h"\n', '#include "mlx/backend/gpu/device_info.h"\n' + inc)
sub(di, "    metal::device(Device::gpu);\n    return 1;", "    metal::device(Device::gpu);\n    return 1 + (card() ? card()->count : 0);")
sub(di, "device_info(int device_index) {\n", "device_info(int device_index) {\n  if (device_index > 0 && card() && device_index <= card()->count) {\n    return card()->info(device_index - 1);\n  }\n")
ev = metal / "eval.cpp"
sub(ev, '#include "mlx/backend/gpu/eval.h"\n', '#include "mlx/backend/gpu/eval.h"\n' + inc)
for f in ("new_stream", "new_thread_unsafe_stream", "finalize", "synchronize"):
    sub(ev, f"void {f}(Stream s) {{\n", f"void {f}(Stream s) {{\n  if (on_card(s.device)) {{\n    return card()->{f}(s);\n  }}\n")
sub(ev, "void clear_streams() {\n", "void clear_streams() {\n  if (card()) {\n    card()->clear_streams();\n  }\n")
sub(ev, "void eval(array& arr, bool needs_fence) {\n  auto pool = metal::new_scoped_memory_pool();\n  auto s = arr.primitive().stream();\n", """void eval(array& arr, bool needs_fence) {
  auto s = arr.primitive().stream();
  if (on_card(s.device)) {
    return card()->eval(arr, needs_fence);
  }
  auto pool = metal::new_scoped_memory_pool();
  // What is in the card's memory comes over first
  std::vector<array> kept;
  if (card()) {
    if (arr.is_tracer()) {
      kept = arr.inputs();
    }
    move_inputs(
        arr,
        [](allocator::Buffer b) { return b.is_card(); },
        [](const array& in) {
          return moved(in, [&](size_t offset, size_t n) {
            auto data = allocator::malloc(n);
            if (n) {
              card()->read(in.buffer(), offset, n, data.buffer().raw_ptr());
            }
            return data;
          });
        });
  }
""")
sub(ev, "        [buffers = std::move(buffers),\n         buf = std::move(buf)](MTL::CommandBuffer* cbuf) {});\n  }\n", "        [buffers = std::move(buffers),\n         buf = std::move(buf)](MTL::CommandBuffer* cbuf) {});\n  }\n  if (!kept.empty()) {\n    arr.inputs() = std::move(kept);\n  }\n")
sub(ev, "    if (auto* ptr = arr.buffer().ptr(); ptr) {", "    if (auto* ptr = arr.buffer().ptr(); ptr && !arr.buffer().is_card()) {")
# Events are Metal's shared events for all: the card signals one when its work is done, and is given work only when
# what that needs is ready (the CPU waits)
et = metal / "event.cpp"
sub(et, '#include "mlx/backend/metal/event.h"\n', '#include "mlx/backend/metal/event.h"\n' + inc)
sub(et, '#include "mlx/scheduler.h"\n', '#include "mlx/scheduler.h"\n\n#include <chrono>\n#include <thread>\n')
sub(et, """      self.cast<metal::EventImpl>().wait(value);
    });
  } else {""", """      self.cast<metal::EventImpl>().wait(value);
    });
  } else if (on_card(stream.device)) {
    wait();
  } else {""")
sub(et, """      self.cast<metal::EventImpl>().signal(value);
    });
  } else {""", """      self.cast<metal::EventImpl>().signal(value);
    });
  } else if (on_card(stream.device)) {
    card()->when_done(
        stream,
        [self = *this, value = value()](const std::string* failure) mutable {
          if (failure) { // whoever waits gets it; kept, as events only point to it
            auto* error = new Error;
            error->set_message(std::make_shared<std::string>(*failure));
            self.set_error(*error);
          }
          self.cast<metal::EventImpl>().signal(value);
        });
  } else {""")
sub(et, """  check_error();
  cast<metal::EventImpl>().wait(value());
  check_error();
""", """  if (!failed()) {
    // The card's work: looked at for a while first, as waking up takes up to some ms
    if (on_card(stream_.device)) {
      using namespace std::chrono;
      auto start = steady_clock::now();
      for (auto t = start; !is_signaled() && t - start < milliseconds(100);
           t = steady_clock::now()) {
        if (t - start > milliseconds(3)) {
          std::this_thread::sleep_for(microseconds(50));
        }
      }
    }
    cast<metal::EventImpl>().wait(value());
  }
  auto* failure = card() ? card()->untold_failure() : nullptr;
  // The Mac's GPU signals before its handler passes on the error of what it waited for: that one, not both
  for (int i = 0; failure && i < 100 && !failed(); i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  check_error();
  if (failure) {
    throw std::runtime_error(*failure);
  }
""")
# An array whose work failed isn't there, though its event has been signaled
sub(m / "event.h", "  // Throw and clear the associated error\n", """  bool failed() const {
    auto* p = load_error();
    return p && p->valid();
  }

  // Throw and clear the associated error
""")
sub(m / "array.cpp", "(!event().valid() || event().is_signaled())) {", "(!event().valid() || (event().is_signaled() && !event().failed()))) {")
fe = metal / "fence.cpp"
sub(fe, '#include "mlx/backend/metal/device.h"\n', '#include "mlx/backend/metal/device.h"\n' + inc)
sub(fe, '      use_fast = config::get("MLX_METAL_FAST_SYNCH", 0);', '      use_fast = !card() && config::get("MLX_METAL_FAST_SYNCH", 0);')
sub(fe, "uint32_t Fence::update(Stream stream, const array& x, bool cross_device) {\n", """void Fence::wait(uint32_t value) {
  auto event = *static_cast<FenceImpl*>(fence_.get())->event;
  event.set_value(value);
  event.wait();
}

uint32_t Fence::update(Stream stream, const array& x, bool cross_device) {
  if (cross_device && on_card(stream.device) && x.buffer().is_card()) {
    card()->to_host(x.buffer(), stream); // the CPU reads it
  }
""")
sub(m / "fence.h", "  void wait(Stream stream, const array& x, uint32_t value);\n", "  void wait(Stream stream, const array& x, uint32_t value);\n  // Wait here for that value\n  void wait(uint32_t value);\n")
sub(c / "fence.cpp", "uint32_t Fence::update(", "void Fence::wait(uint32_t value) {\n  auto event = cast<FenceImpl>().cpu_event;\n  event.set_value(value);\n  event.wait();\n}\n\nuint32_t Fence::update(")
tr = m / "transforms.cpp"
sub(tr, '#include "mlx/backend/gpu/eval.h"\n', '#include "mlx/backend/gpu/eval.h"\n' + inc)
sub(tr, "            bool device_switch =\n                a.primitive().stream().device != in.primitive().stream().device;", """            // The Mac's GPU copies what it needs from the card itself
            bool device_switch =
                a.primitive().stream().device !=
                    in.primitive().stream().device &&
                (!on_card(in.primitive().stream().device) ||
                 a.primitive().stream().device == Device::cpu);""")
sub(tr, "      for (auto& in : arr.inputs()) {\n        if (auto it = needs_fence.find(in.id()); it != needs_fence.end()) {", """      // Between the two GPUs the CPU waits: all work given so far has to run
      auto wait_here = [&, sent = false](const array& in) mutable {
        bool here = on_card(stream.device) ||
            (stream.device == Device::gpu && card() && reads_inputs(arr) &&
             in.data_shared_ptr() && in.buffer().is_card());
        if (here && !sent) {
          for (auto& s : open_streams) {
            if (s.device == Device::gpu) {
              gpu::finalize(s);
            }
          }
          sent = true;
        }
        return here;
      };

      for (auto& in : arr.inputs()) {
        if (auto it = needs_fence.find(in.id()); it != needs_fence.end()) {""")
sub(tr, "          fences.at(info.stream_index).wait(stream, in, info.value);", "          if (wait_here(in)) {\n            fences.at(info.stream_index).wait(info.value);\n          } else {\n            fences.at(info.stream_index).wait(stream, in, info.value);\n          }")
sub(tr, "          if (in.event().is_signaled()) {\n", "          if (in.event().is_signaled()) {\n            if (in.event().failed()) {\n              in.event().wait(); // throws\n            }\n")
sub(tr, "            // Use event to wait across async eval\n            in.event().wait(stream);", "            // Use event to wait across async eval\n            if (wait_here(in)) {\n              in.event().wait();\n            } else {\n              in.event().wait(stream);\n            }")
# a device's own first stream, not gpu 0's
sub(m / "stream.cpp", "    s = new_stream(d.type);", "    s = new_stream(d);")
fp = m / "fast_primitives.h"; t = fp.read_text()
if "#pragma once" not in t: fp.write_text("#pragma once\n" + t); print("changed", fp)
# which fast operations: the card's answer for the card
fa = m / "fast.cpp"; t = fa.read_text()
if "MLX_FAST(" not in t:
    t, n = re.subn(r"\b(\w+)::use_fallback\(", r"MLX_FAST(\1, ", t); assert n == 9, n
    for a, b in ((r"MLX_FAST\((\w+), s\)", r"MLX_FAST(\1, s, s)"), (r"MLX_FAST\(RoPE, stream\)", "MLX_FAST(RoPE, stream, stream)"),
                 (r"MLX_FAST\(ScaledDotProductAttentionVJP, q, stream\)", "MLX_FAST(ScaledDotProductAttentionVJP, stream, q, stream)"),
                 (r"MLX_FAST\(ScaledDotProductAttention, \n", "MLX_FAST(\n          ScaledDotProductAttention,\n          stream,\n"),
                 (r"MLX_FAST\(ScaledDotProductAttentionVJP, primals\[0\], s\)", "MLX_FAST(ScaledDotProductAttentionVJP, s, primals[0], s)"),
                 (r"MLX_FAST\(GatedDeltaUpdate, Hk", "MLX_FAST(GatedDeltaUpdate, s, Hk"), (r"MLX_FAST\(GatedDeltaUpdateVJP, Hk", "MLX_FAST(GatedDeltaUpdateVJP, stream(), Hk"),
                 (r"!ScaledDotProductAttention::supports_bool_mask\(\)", "!(on_card(stream.device)\n              ? card()->supports_bool_mask()\n              : ScaledDotProductAttention::supports_bool_mask())")):
        t, n = re.subn(a, b, t); assert n, a
    a = "namespace mlx::core::fast {\n"; assert t.count(a) == 1
    t = t.replace(a, inc + """
// Whether an operation falls back to plain ones, asked of the GPU it is for
#define MLX_FAST(OP, STREAM, ...)                           \\
  (on_card((STREAM).device) ? card()->OP(__VA_ARGS__) \\
                            : OP::use_fallback(__VA_ARGS__))

""" + a); fa.write_text(t); print("changed", fa)
# Is there CUDA: yes with a card. What asks for the sake of one operation asks about its device.
for f in ("linalg.cpp", "io/load.cpp", "io/safetensors.cpp"): sub(m / f, '#include "mlx/backend/cuda/cuda.h"\n', inc)
sub(m / "linalg.cpp", "to_stream(s).device == Device::gpu && !cu::is_available()", "to_stream(s).device == Device::gpu &&\n      !runs_cuda(to_stream(s).device)")
for f in ("io/load.cpp", "io/safetensors.cpp"):
    sub(m / f, "cu::is_available() ? to_stream(s) : to_stream(s, Device::cpu);", "runs_cuda(to_stream(s).device) ? to_stream(s)\n                                                : to_stream(s, Device::cpu);")
no = c / "no_cuda.cpp"
sub(no, '#include "mlx/fast.h"\n', '#include "mlx/fast.h"\n' + inc)
sub(no, "bool is_available() {\n  return false;", "bool is_available() {\n  return card() != nullptr;")
sub(no, "get_arch_list() {\n  return {};", "get_arch_list() {\n  if (card()) {\n    return card()->arch_list();\n  }\n  return {};")
sub(no, """    const std::string&,
    const std::vector<std::string>&,
    const std::vector<std::string>&,
    const std::string&,
    const std::string&,
    bool,
    int) {
""", """    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header,
    bool ensure_row_contiguous,
    int shared_memory) {
  if (card()) {
    return [kernel = card()->cuda_kernel(
                name, input_names, output_names, source, header, ensure_row_contiguous, shared_memory)](
               const std::vector<array>& inputs,
               const std::vector<Shape>& shapes,
               const std::vector<Dtype>& dtypes,
               std::tuple<int, int, int> grid,
               std::tuple<int, int, int> threadgroup,
               std::vector<std::pair<std::string, TemplateArg>> args,
               std::optional<float> init_value,
               bool verbose,
               StreamOrDevice s) {
      if (std::holds_alternative<std::monostate>(s)) { // as metal_kernel does: its GPU, not the default one
        s = default_stream(Device(Device::gpu, 1));
      }
      if (!on_card(to_stream(s).device)) {
        throw std::invalid_argument(
            "[cuda_kernel] Runs on the NVIDIA card only: give it stream=mx.Device(mx.gpu, 1).");
      }
      return kernel(inputs, shapes, dtypes, grid, threadgroup, std::move(args), init_value, verbose, s);
    };
  }
""")
sub(no, """    const std::string&,
    const std::string&,
    const std::vector<array>&,
    const std::vector<Shape>&,
    const std::vector<Dtype>&,
    const std::vector<ScalarArg>&,
    std::tuple<int, int, int>,
    std::tuple<int, int, int>,
    int shared_memory,
    std::optional<float> init_value,
    bool ensure_row_contiguous,
    StreamOrDevice) {
""", """    const std::string& name,
    const std::string& compiled,
    const std::vector<array>& inputs,
    const std::vector<Shape>& shapes,
    const std::vector<Dtype>& dtypes,
    const std::vector<ScalarArg>& scalars,
    std::tuple<int, int, int> grid,
    std::tuple<int, int, int> threadgroup,
    int shared_memory,
    std::optional<float> init_value,
    bool ensure_row_contiguous,
    StreamOrDevice s) {
  if (on_card(to_stream(s).device)) {
    return card()->precompiled_cuda_kernel(
        name, compiled, inputs, shapes, dtypes, scalars, grid, threadgroup, shared_memory, init_value, ensure_row_contiguous, s);
  }
""")
mk = m / "backend/common/custom_kernel.cpp"; t = mk.read_text()
if inc not in t:
    t = t.replace('#include "mlx/fast.h"\n', '#include "mlx/fast.h"\n' + inc, 1)
    a = "        : to_stream(s);\n"; assert t.count(a) == 1
    t = t.replace(a, a + """    if (on_card(stream.device)) {
      throw std::invalid_argument(
          "[metal_kernel] Runs on the Mac's GPU only: give it stream=mx.gpu.");
    }
"""); mk.write_text(t); print("changed", mk)
sub(m / "stream.cpp", "  return default_streams[static_cast<size_t>(d.type)].at(d.index);", """  auto& streams = default_streams[static_cast<size_t>(d.type)];
  if (d.index < 0 || d.index >= streams.size()) {
    throw std::invalid_argument(
        "[mlx] There is no gpu " + std::to_string(d.index) + ".");
  }
  return streams[d.index];""")
# Python: programs ask these to know what mx.gpu's work runs on, so they answer for the default GPU
for f, ns in (("cuda", "cu"), ("metal", "metal")):
    sub(src / f"python/src/{f}.cpp", f"      &mx::{ns}::is_available,", f"""      []() {{
        // with both: Metal, or CUDA when the card is the default device
        auto d = mx::default_device();
        bool card = d.type == mx::Device::gpu && d.index > 0;
        return mx::{ns}::is_available() &&
            (!mx::metal::is_available() || {"card" if f == "cuda" else "!card"});
      }},""")
sub(src / "python/src/cuda.cpp", '#include "mlx/backend/cuda/cuda.h"\n', '#include "mlx/backend/cuda/cuda.h"\n#include "mlx/backend/metal/metal.h"\n#include "mlx/device.h"\n')
# Python: an array handed to others as Metal's is in the Mac GPU's memory; NCCL isn't on the Mac
sub(src / "python/src/convert.cpp", "    arr.eval();\n  }\n  data =", """    arr.eval();
    if (device_type == nb::device::metal::value && arr.buffer().ptr() &&
        arr.buffer().is_card()) {
      arr = mx::astype(arr, arr.dtype(), true, mx::Device(mx::Device::gpu, 0));
      arr.eval();
    }
  }
  data =""")
sub(src / "python/mlx/_distributed_utils/launch.py", '"nccl" if mx.cuda.is_available() else "ring"', '"nccl" if mx.cuda.is_available() and not mx.metal.is_available() else "ring"')
# Copies between the GPUs last for one evaluation (card.h)
sub(m / "transforms.cpp", "array eval_impl(std::vector<array> outputs, bool async) {\n", """array eval_impl(std::vector<array> outputs, bool async) {
  struct Forget {
    ~Forget() {
      moved_arrays().clear();
    }
  } forget;
""")
# A model on both GPUs (card/place.py). A module on the card makes the card its thread's default device while it runs.
# 4 and 8 bit matrices times a few rows (card/qmv_rows.cuh). MLX_QMV_ROWS: up to how many, 0 for MLX's own way
q = c / "quantized/qmm"
shutil.copyfile(here / "card/qmv_rows.cuh", q / "qmv_rows.cuh")
for name, t in dict(f16="cutlass::half_t", bf16="cutlass::bfloat16_t", f32="float").items():
    text = f"""#include "mlx/backend/cuda/quantized/qmm/qmv_rows.cuh"

namespace mlx::core {{
bool qmv_rows_{name}(const array& x, const array& w, const array& scales, const array& biases, array& out, int bits, int group_size, cu::CommandEncoder& encoder) {{
  return qmv_rows<{t}>(x, w, scales, biases, out, bits, group_size, encoder);
}}
}} // namespace mlx::core
"""
    f = q / f"qmv_rows_{name}.cu"
    if not f.exists() or f.read_text() != text: f.write_text(text)
    if f"qmv_rows_{name}" in (q / "qmm.h").read_text(): continue
    sub(q / "qmm.h", "bool supports_qmv(\n", f"bool qmv_rows_{name}(const array&, const array&, const array&, const array&, array&, int, int, cu::CommandEncoder&);\n\nbool supports_qmv(\n")
    sub(c / "CMakeLists.txt", "          ${CMAKE_CURRENT_SOURCE_DIR}/quantized/qmm/qmv.cu\n", f"          ${{CMAKE_CURRENT_SOURCE_DIR}}/quantized/qmm/qmv.cu\n          ${{CMAKE_CURRENT_SOURCE_DIR}}/quantized/qmm/qmv_rows_{name}.cu\n")
# MLX's kernels load several numbers at once: a slice that starts at an odd place ends in "Misaligned Address" on the card
sub(c / "quantized/quantized.cpp", "  array x = ensure_row_contiguous(inputs[0], encoder, s);\n  const array& w = inputs[1];\n  const array& scales = inputs[2];\n  std::optional<array> biases;\n  std::optional<array> global_scale;\n  if (mode_ == QuantizationMode::Affine) {\n    biases = inputs[3];\n  } else if (inputs.size() == 4)", """  array x = ensure_row_contiguous(inputs[0], encoder, s);
  if (reinterpret_cast<uintptr_t>(gpu_ptr<char>(x)) % 16) {
    x = contiguous_copy_gpu(x, s);
    encoder.add_temporary(x);
  }
  const array& w = inputs[1];
  const array& scales = inputs[2];
  std::optional<array> biases;
  std::optional<array> global_scale;
  if (mode_ == QuantizationMode::Affine) {
    biases = inputs[3];
  } else if (inputs.size() == 4)""")
sub(c / "quantized/quantized.cpp", "  if (can_use_qmm_sm90) {\n    if (can_use_qmv && (M == 1", """  static const int most_rows = []() {
    auto e = std::getenv("MLX_QMV_ROWS");
    return e ? std::atoi(e) : 64;
  }();
  if (can_use_qmv && mode_ == QuantizationMode::Affine &&
      (bits_ == 4 || bits_ == 8) &&
      (w.ndim() <= 2 || w.size() != w.data_size()) && M * B <= most_rows) {
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    auto f = x.dtype() == float32 ? qmv_rows_f32
        : x.dtype() == float16    ? qmv_rows_f16
                                  : qmv_rows_bf16;
    if (f(x, w, scales, *biases, out, bits_, group_size_, encoder)) {
      return;
    }
  }

  if (can_use_qmm_sm90) {
    if (can_use_qmv && (M == 1""")
# Rows sorted by their matrix, as every mixture of experts has them in a long prompt (card/qmm_runs.*): MLX gives each row
# a block of its own unless the numbers are nvfp4 or mxfp. from 4 rows for each matrix on, as
# on the Mac. Its own kernel for sorted nvfp4 is a little faster where it can be used. MLX_GATHER_RUNS: 0 for MLX's own way, naive for only ours
for f, end in (("cuh", " // namespace mlx::core::cu\n"), ("cpp", " // namespace mlx::core\n")):
    t = c / "device/qmm_naive.cuh" if f == "cuh" else q / "qmm_naive.cu"
    s = t.read_text(); at = s.find("\n// Rows sorted by their matrix")
    old = s if at < 0 else s[:at] + "}" + end
    assert old.endswith("}" + end)
    text = old[:-len("}" + end)].rstrip("\n") + "\n" + (here / f"card/qmm_runs.{f}").read_text()
    if s != text: t.write_text(text)
# 32 bits, groups of 128 and 64 rows: more shared memory than a kernel gets without asking ("invalid argument")
sub(q / "qmm_naive.cu", "  auto kernel = mod.get_kernel(kernel_name);\n", """  auto kernel = mod.get_kernel(kernel_name, [&](CUfunction kernel) {
    if (smem_bytes > 48000) { // 32 bits, groups of 128
      cuFuncSetAttribute(
          kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
  });
""")
sub(q / "qmm.h", "bool supports_fp_qmv(\n", """void qmm_naive_runs(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    const array& rhs_indices,
    array& out,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder);

bool supports_fp_qmv(
""")
sub(c / "quantized/quantized.cpp", "  if (can_use_gather_qmm_rhs_sm80) {\n", """  static const std::string runs = []() {
    auto e = std::getenv("MLX_GATHER_RUNS");
    return std::string(e ? e : "");
  }();
  if (mode_ == QuantizationMode::Affine && right_sorted_ && transpose_ &&
      M == 1 && B >= 16 && x.size() / K == B && runs != "0" &&
      B >= 4 * (w.size() / (int64_t(w.shape(-1)) * w.shape(-2))) &&
      w.flags().row_contiguous && scales.flags().row_contiguous &&
      biases->flags().row_contiguous && can_use_qmm_naive) {
    if (reinterpret_cast<uintptr_t>(gpu_ptr<char>(x)) % 16) {
      x = contiguous_copy_gpu(x, s);
      encoder.add_temporary(x);
    }
    if (runs != "naive" && supports(supports_gather_qmm_rhs_sm80)) {
      can_use_gather_qmm_rhs_sm80 = true;
    } else {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
      qmm_naive_runs(
          x,
          w,
          scales,
          *biases,
          rhs_indices,
          out,
          bits_,
          group_size_,
          encoder);
      return;
    }
  }

  if (can_use_gather_qmm_rhs_sm80) {
""")
# CUTLASS switches the card's own copy unit off for clang on RTX 50 cards, and the kernel that quantizes a turned matrix to
# 8-bit floats was then empty: zeros, without an error. MLX's code for it is its own; the card's generation decides.
for f, count in (("ptx.cuh", 1), ("quantized/fp_quantize.cuh", 2)):
    sub(c / f, "#if defined(CUTE_ARCH_TMA_SM90_ENABLED)\n", "#if defined(CUTE_ARCH_TMA_SM90_ENABLED) || \\\n    (defined(__clang__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)\n", count)
# MLX's 4 and 8 bit quantizing reads a turned matrix as if it were laid out row by row: lay it out so first
sub(c / "quantized/quantized.cpp", "    auto w = ensure_contiguous(inputs[0], enc, s);\n    auto& wq = outputs[0];\n", "    auto w = mode_ == QuantizationMode::Affine\n        ? ensure_row_contiguous(inputs[0], enc, s)\n        : ensure_contiguous(inputs[0], enc, s);\n    auto& wq = outputs[0];\n")
# A matrix kept in 16 bits times a few rows in 32 (card/mv_rows.cu), without writing it out again in 32 bits for each step
for f in ("mv_rows.cu", "mv_rows.h"):
    if not (t := c / "gemms" / f).exists() or t.read_text() != (here / "card" / f).read_text(): shutil.copyfile(here / "card" / f, t)
sub(c / "CMakeLists.txt", "          ${CMAKE_CURRENT_SOURCE_DIR}/matmul.cpp\n", "          ${CMAKE_CURRENT_SOURCE_DIR}/matmul.cpp\n          ${CMAKE_CURRENT_SOURCE_DIR}/gemms/mv_rows.cu\n")
sub(m / "ops.cpp", "  if (b.dtype() != out_type) {\n    b = astype(b, out_type, s);\n  }\n\n  // We can batch the multiplication by reshaping a\n", """  // The card reads a 16-bit matrix as it is (Matmul::eval_gpu)
  bool as_it_is = on_card(to_stream(s).device) && !detail::in_tracing() &&
      out_type == float32 && (b.dtype() == float16 || b.dtype() == bfloat16) &&
      in_b.ndim() == 2 && a.size() <= 64 * int64_t(a.shape(-1));
  if (b.dtype() != out_type && !as_it_is) {
    b = astype(b, out_type, s);
  }

  // We can batch the multiplication by reshaping a
""")
if '#include "mlx/card.h"' not in (m / "ops.cpp").read_text(): sub(m / "ops.cpp", '#include "mlx/ops.h"\n', '#include "mlx/ops.h"\n#include "mlx/card.h"\n')
sub(c / "matmul.cpp", '#include "mlx/backend/cuda/gemms/grouped_gemm.h"\n', '#include "mlx/backend/cuda/gemms/grouped_gemm.h"\n#include "mlx/backend/cuda/gemms/mv_rows.h"\n')
sub(c / "matmul.cpp", """  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  // Return 0s if either input is empty.
""", """  auto& a_pre = inputs[0];
  array b_pre = inputs[1];
  // Return 0s if either input is empty.
""")
sub(c / "matmul.cpp", """  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  auto [a_transposed, lda, a] = check_transpose(encoder, s, a_pre);
""", """  out.set_data(cu::malloc_async(out.nbytes(), encoder));

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  if (a_pre.dtype() != b_pre.dtype()) { // 32-bit rows, 16-bit matrix (ops.cpp)
    auto aligned = [](const array& x) {
      return reinterpret_cast<uintptr_t>(gpu_ptr<char>(x)) % 16 == 0;
    };
    int64_t ld = b_pre.strides(-1);
    if (b_pre.strides(-2) == 1 && ld >= K && K % 8 == 0 && ld % 8 == 0 &&
        aligned(b_pre)) {
      array x = a_pre;
      if (!x.flags().row_contiguous || !aligned(x)) {
        x = contiguous_copy_gpu(x, s);
        encoder.add_temporary(x);
      }
      mv_rows(x, b_pre, ld, out, encoder);
      return;
    }
    array wide(b_pre.shape(), a_pre.dtype(), nullptr, {});
    copy_gpu(b_pre, wide, CopyType::General, s);
    encoder.add_temporary(wide);
    b_pre = wide;
  }

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  auto [a_transposed, lda, a] = check_transpose(encoder, s, a_pre);
""")
# Attention for one to three words with a mask of its own (every batch of chats has one): MLX's fast kernels don't take
# one, and it goes through six steps instead. Without a mask nothing changes.
a = c / "scaled_dot_product_attention.cu"
sub(a, "  int64_t O_strides[3];\n};\n", """  int64_t O_strides[3];

  int mask_kind = 0; // 1: yes or no, 2: numbers to add
  const void* M = nullptr;
  int64_t M_strides[4] = {};
};

// What the mask says about a key: whether it counts, and what comes on top of its score.
template <typename T>
__device__ __forceinline__ bool
masked(const AttnParams& p, int b, int h, int q, int i, float& extra) {
  int64_t at = b * p.M_strides[0] + h * p.M_strides[1] + q * p.M_strides[2] +
      i * p.M_strides[3];
  if (p.mask_kind == 1) {
    return static_cast<const bool*>(p.M)[at];
  }
  extra = 1.44269504089f * static_cast<float>(static_cast<const T*>(p.M)[at]);
  return true;
}
""")
sub(a, """      use_key = i <= (params.kL - params.qL + q_seq_idx);
    }
""", """      use_key = i <= (params.kL - params.qL + q_seq_idx);
    }
    U extra = 0.f;
    if (params.mask_kind) {
      use_key = use_key &&
          masked<T>(params, batch_idx, head_idx, q_seq_idx, i, extra);
    }
""", 2)
sub(a, """      score = cg::reduce(warp, score, cg::plus<U>());
""", """      score = cg::reduce(warp, score, cg::plus<U>());
      if (params.mask_kind == 2) {
        score += extra;
      }
""", 2)
sub(a, "    const std::optional<array>& sinks) {\n", "    const std::optional<array>& sinks,\n    const std::optional<array>& mask) {\n", 3)
sub(a, "s, encoder, q, k, v, scale, o, do_causal, sinks);", "s, encoder, q, k, v, scale, o, do_causal, sinks, mask);", 3)
sub(a, "    const std::optional<array>& sinks_pre,\n    Stream s) {\n", "    const std::optional<array>& sinks_pre,\n    const std::optional<array>& mask,\n    Stream s) {\n")
sub(a, "{o.strides(0), o.strides(1), o.strides(2)}};\n", "{o.strides(0), o.strides(1), o.strides(2)}};\n  set_mask(params, mask, encoder);\n", 2)
sub(a, "void sdpa_vector_1pass_fallback(\n", """void set_mask(
    cu::AttnParams& params,
    const std::optional<array>& mask,
    cu::CommandEncoder& encoder) {
  if (mask) {
    encoder.set_input_array(*mask);
    params.mask_kind = mask->dtype() == bool_ ? 1 : 2;
    params.M = gpu_ptr<void>(*mask);
    for (int i = 0; i < 4; ++i) {
      params.M_strides[i] = mask->strides(i);
    }
  }
}

void sdpa_vector_1pass_fallback(
""")
sub(a, "  return supported_vector_config && !has_arr_mask;\n", "  return supported_vector_config;\n")
a = c / "scaled_dot_product_attention.cpp"
sub(a, "    const std::optional<array>& sinks,\n    Stream s);\n\nnamespace fast {", "    const std::optional<array>& sinks,\n    const std::optional<array>& mask,\n    Stream s);\n\nnamespace fast {")
sub(a, "      (window_size <= 0 || q.shape(2) == 1);\n", "      (window_size <= 0 || (q.shape(2) == 1 && !has_arr_mask)) &&\n      !(has_arr_mask && do_causal);\n")
sub(a, "  std::optional<array> mask_arr;\n  if (has_arr_mask) {\n    mask_arr = prepare_sdpa_input(inputs[3], s);\n  }\n  std::optional<array> sinks;\n  if (has_sinks_) {\n    sinks = inputs.back();", """  int window_size = clip_window(q, k, window_size_);
  // A yes/no mask comes only here (fast.cpp makes numbers of it otherwise)
  bool vector_mask = has_arr_mask && window_size <= 0 &&
      supports_sdpa_vector(q, k, v, has_arr_mask, output_logsumexp_);

  std::optional<array> mask_arr;
  if (has_arr_mask) {
    mask_arr = vector_mask ? inputs[3] : prepare_sdpa_input(inputs[3], s);
  }
  std::optional<array> sinks;
  if (has_sinks_) {
    sinks = inputs.back();""")
sub(a, "    stats = outputs[1];\n  }\n  int window_size = clip_window(q, k, window_size_);\n\n  if (supports_sdpa_cudnn(", "    stats = outputs[1];\n  }\n\n  if (!vector_mask && supports_sdpa_cudnn(")
sub(a, "    sdpa_vector(q, k, v, scale_, out, do_causal_, sinks, s);", "    sdpa_vector(q, k, v, scale_, out, do_causal_, sinks, mask_arr, s);")
sub(m / "fast.cpp", "    if (has_bool_mask && !(on_card(stream.device)", """    // The card's kernels for one to three words take it as it is (supports_sdpa_vector)
    int dim = q.shape(-1);
    bool as_it_is = on_card(stream.device) && q.shape(2) < 4 &&
        dim == v.shape(-1) &&
        (dim == 64 || dim == 96 || dim == 128 || dim == 256) && !do_causal &&
        window_size <= 0 && !output_logsumexp;
    if (has_bool_mask && !as_it_is && !(on_card(stream.device)""")
shutil.copyfile(here / "card/place.py", src / "python/mlx/nn/place.py")
sub(src / "python/mlx/nn/__init__.py", "from mlx.nn.layers import *\n", "from mlx.nn.layers import *\nfrom mlx.nn.place import place\n")
sub(src / "python/mlx/nn/layers/base.py", "            self.update(tree_unflatten(weights), strict=False)\n        return self\n",
    "            self.update(tree_unflatten(weights), strict=False)\n            from mlx.nn.place import place\n\n            place(self)\n        return self\n")
dc = m / "device.cpp"
sub(dc, "Device& mutable_default_device() {\n", "std::optional<Device>& device_here() {\n  static thread_local std::optional<Device> here;\n  return here;\n}\n\nDevice& mutable_default_device() {\n  if (auto& here = device_here()) {\n    return *here;\n  }\n")
sub(dc, "#include <stdexcept>\n", "#include <optional>\n#include <stdexcept>\n")
sub(m / "device.h", "MLX_API void set_default_device(const Device& d);\n", "MLX_API void set_default_device(const Device& d);\n\n// This thread's own default device, if it has one (a module on the NVIDIA card)\nMLX_API std::optional<Device>& device_here();\n")
sub(m / "device.h", "#include <string>\n", "#include <optional>\n#include <string>\n")
sub(src / "python/src/device.cpp", """  m.def(
      "is_available",
      &mx::is_available,""", """  m.def("_enter_card", []() {
    auto& here = mx::device_here();
    auto before = here;
    if (mx::default_device() == mx::Device::gpu) { // not when the CPU was asked for
      here = mx::Device(mx::Device::gpu, 1);
    }
    return before;
  });
  m.def(
      "_leave_card",
      [](std::optional<mx::Device> before) { mx::device_here() = before; },
      "before"_a.none());
  m.def(
      "is_available",
      &mx::is_available,""")
# MLX's own tests with the card as the default GPU: DEVICE=card
sub(src / "tests/tests.cpp", "  } else if (is_available(Device::gpu)) {", """  } else if (device != nullptr && std::string(device) == "card") {
    set_default_device(Device(Device::gpu, 1));
  } else if (is_available(Device::gpu)) {""")

# After an error on the card (a bad address in a kernel) CUDA takes no more work from the process, and the function that
# says "done" never runs: MLX's worker thread asks the card while it waits, and lets go of all that waits, with the error.
sub(cuda / "cuda_utils.h", "#include <cuda_runtime.h>\n", "#include <cuda_runtime.h>\n#include <string>\n")
sub(cuda / "cuda_utils.h", "void check_cuda_error(const char* name, cudaError_t err);\n", """void check_cuda_error(const char* name, cudaError_t err);

// What the card reported when it no longer takes work from this process, or null
const std::string* failure();
// The same, asking the card
const std::string* find_failure();
// The same, once, and only if no error has been thrown for it
const std::string* untold_failure();
""")
sub(cuda / "utils.cpp", "#include <vector>\n", "#include <atomic>\n#include <string>\n#include <vector>\n")
sub(cuda / "utils.cpp", "void check_cuda_error(const char* name, cudaError_t err) {\n  if (err != cudaSuccess) {\n", """static std::atomic<const std::string*> card_failure{nullptr};
static std::atomic<bool> failure_told{false};

const std::string* failure() {
  return card_failure.load(std::memory_order_acquire);
}

const std::string* find_failure() {
  if (auto* known = failure()) {
    return known;
  }
  auto err = cudaStreamQuery(nullptr);
  if (err == cudaSuccess || err == cudaErrorNotReady) {
    return nullptr;
  }
  auto* found = new std::string(
      fmt::format(
          "[mlx] The NVIDIA card stopped this program's work: {}. "
          "It takes no more work until the program is started again.",
          cudaGetErrorString(err)));
  const std::string* none = nullptr;
  if (!card_failure.compare_exchange_strong(none, found)) {
    delete found;
  }
  return failure();
}

const std::string* untold_failure() {
  auto* f = failure();
  return f && !failure_told.exchange(true) ? f : nullptr;
}

// Before an error is thrown: if it is the card's last one, the program is told that
static void tell() {
  if (auto* f = find_failure()) {
    failure_told = true;
    throw std::runtime_error(*f);
  }
}

void check_cuda_error(const char* name, cudaError_t err) {
  if (err != cudaSuccess) {
    tell();
""")
sub(cuda / "utils.cpp", "  if (err != CUDA_SUCCESS) {\n    const char* err_str", "  if (err != CUDA_SUCCESS) {\n    tell();\n    const char* err_str")
# Waiting for the card: asleep until its interrupt, 1-4 ms passed between the end of a small piece of work and this program
# going on. Asking costs 2 us: so first ask at once, then every 50 us, and sleep only when it takes really long.
ev = cuda / "event.cu"
sub(ev, """  event_.device.make_current();
  cudaEventSynchronize(event_);
""", """  event_.device.make_current();
  auto start = std::chrono::steady_clock::now();
  while (cudaEventQuery(event_) == cudaErrorNotReady) {
    auto waited = std::chrono::steady_clock::now() - start;
    if (waited > std::chrono::seconds(1)) {
      cudaEventSynchronize(event_);
      break;
    }
    if (waited > std::chrono::milliseconds(3)) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
""")
sub(ev, "#include <map>\n", "#include <chrono>\n#include <map>\n#include <thread>\n")

# When work is done: MLX lets CUDA call it back, then wakes its worker thread, which wakes the program. Each of these wakes
# takes up to some ms on the Mac. Here each batch has its event, and the worker thread asks for it: 2 us a time.
wo = cuda / "worker.cpp"
sub(wo, '#include "mlx/backend/cuda/device.h"\n', '#include "mlx/backend/cuda/device.h"\n#include "mlx/backend/cuda/utils.h"\n\n#include <chrono>\n')
sub(wo, """    : signal_stream_(d),
      signal_event_(d, cudaEventDisableTiming | cudaEventBlockingSync) {}
""", "    : device_(d) {}\n")
sub(wo, """void Worker::signal(void* data) {
  auto w = static_cast<Worker*>(data);
  {
    std::lock_guard lock(w->mtx_);
    w->signaled_batch_++;
  }
  w->cond_.notify_one();
}

void Worker::commit(""", "std::atomic<int> Worker::open_{0};\n\n// The worker thread asks for the batch's event itself\nvoid Worker::commit(")
sub(wo, """  {
    std::lock_guard lock(mtx_);
    // Move pending tasks into ready tasks
    worker_tasks_[++committed_batch_] = std::move(pending_tasks_);
  }
  signal_event_.record(stream);
  signal_event_.wait(signal_stream_);
  CHECK_CUDA_ERROR(cudaLaunchHostFunc(signal_stream_, signal, this));
}
""", """  std::unique_ptr<CudaEvent> event;
  if (stream) {
    {
      std::lock_guard lock(mtx_);
      if (!free_events_.empty()) {
        event = std::move(free_events_.back());
        free_events_.pop_back();
      }
    }
    if (!event) {
      event = std::make_unique<CudaEvent>(device_, cudaEventDisableTiming);
    }
    event->record(stream);
  }
  {
    std::lock_guard lock(mtx_);
    open_++;
    batches_.push_back({std::move(pending_tasks_), std::move(event)});
    pending_tasks_.clear();
  }
  cond_.notify_one();
}

// Until the batch's work is done, or the card has failed: false when the worker was stopped
bool Worker::wait(const CudaEvent* event) {
  using namespace std::chrono;
  auto start = steady_clock::now(), asked = start;
  while (!failure() && !(event && event->completed())) {
    auto now = steady_clock::now();
    if (now - asked > milliseconds(100)) {
      find_failure();
      asked = now;
    }
    if (now - start > milliseconds(3)) {
      std::this_thread::sleep_for(
          microseconds(now - start > milliseconds(200) ? 500 : 50));
      std::lock_guard lock(mtx_);
      if (stop_) {
        return false;
      }
    }
  }
  return true;
}
""")
i0, i1 = "void Worker::thread_fn() {\n", "} // namespace mlx::core::cu"
t = wo.read_text(); old = t[t.index(i0):t.index(i1)]
body = i0 + """  while (true) {
    Batch batch;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cond_.wait(lk, [this] { return stop_ || !batches_.empty(); });
      if (stop_) {
        return;
      }
      batch = std::move(batches_.front());
      batches_.pop_front();
    }
    if (!wait(batch.event.get())) {
      return;
    }
    if (batch.event) {
      std::lock_guard lock(mtx_);
      free_events_.push_back(std::move(batch.event));
    }
    // Each task is let go before the next one, all before the next wait
    for (auto& t : batch.tasks) {
      auto task = std::move(t);
      task();
    }
    open_--;
  }
}

// Until all workers have run what they can; the card's work must be done
void Worker::settle() {
  for (int i = 0; open_ > 0 && i < 20000; i++) { // one that was stopped never does
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

"""
if old != body:
    assert "worker_tasks_.upper_bound(current_batch)" in old
    wo.write_text(t.replace(old, body)); print("changed", wo)
wh = cuda / "worker.h"
sub(wh, "  // Inform worker thread to run current batches after kernels in |stream|\n  // finish running.\n",
    "  // Inform worker thread to run current batches after kernels in |stream|\n  // finish running. Without a stream: when the card has failed.\n")
sub(wh, " private:\n  static void signal(void*);\n\n  void thread_fn();\n", "  static void settle();\n\n private:\n  static std::atomic<int> open_; // batches of all workers that aren't through\n  bool wait(const CudaEvent* event);\n  void thread_fn();\n")
sub(wh, """  uint64_t committed_batch_{0};
  uint64_t signaled_batch_{0};

  // Cuda stream and event for signaling kernel completion.
  CudaStream signal_stream_;
  CudaEvent signal_event_;

""", "  Device& device_;\n")
sub(wh, "  // |worker_tasks_| when end_batch() is called.\n", "  // |batches_| when commit() is called.\n")
sub(wh, "  std::map<uint64_t, Tasks> worker_tasks_;\n", """  struct Batch {
    Tasks tasks;
    std::unique_ptr<CudaEvent> event; // recorded after the batch's work
  };
  std::deque<Batch> batches_;
  std::vector<std::unique_ptr<CudaEvent>> free_events_;
""")
sub(wh, "#include <condition_variable>\n", "#include <atomic>\n#include <condition_variable>\n#include <deque>\n")
dv = cuda / "device.cpp"
sub(dv, "    // Clear pending CUDA error first.\n    cudaGetLastError();\n", "    // Clear pending CUDA error first.\n    cudaGetLastError();\n    if (find_failure()) { // what waits for this work is let go\n      worker_->commit(nullptr);\n    }\n")
sub(dv, "  try {\n    commit_impl();\n", "  try {\n    if (auto* f = failure()) {\n      throw std::runtime_error(*f);\n    }\n    commit_impl();\n")
sub(dv, "  commit();\n  f.wait();\n", "  commit();\n  f.wait();\n  if (auto* e = failure()) {\n    throw std::runtime_error(*e);\n  }\n")
# Attention in 32 bits without the table of all scores (card/attention32.cu): cuDNN's takes 16 bits only
for f in ("attention32.cu", "attention32.h"):
    if not (t := c / f).exists() or t.read_text() != (here / "card" / f).read_text(): shutil.copyfile(here / "card" / f, t)
sub(c / "CMakeLists.txt", "          ${CMAKE_CURRENT_SOURCE_DIR}/scaled_dot_product_attention.cu\n", "          ${CMAKE_CURRENT_SOURCE_DIR}/scaled_dot_product_attention.cu\n          ${CMAKE_CURRENT_SOURCE_DIR}/attention32.cu\n")
at = c / "scaled_dot_product_attention.cpp"
sub(at, '#include "mlx/backend/cuda/cudnn_utils.h"\n', '#include "mlx/backend/cuda/attention32.h"\n#include "mlx/backend/cuda/cudnn_utils.h"\n')
sub(at, "  auto [has_fused, reason] = has_fused_kernel(\n", """  // Its gradient has no kernel of its own
  if (s.device == Device::gpu && !is_training && !has_sinks && !output_logsumexp &&
      clip_window(q, k, window_size) <= 0 &&
      supports_attention32(q, k, v, do_causal)) {
    return false;
  }
  auto [has_fused, reason] = has_fused_kernel(
""")
sub(at, "  std::optional<array> stats;\n  if (output_logsumexp_) {\n", """  if (!has_sinks_ && !output_logsumexp_ && window_size <= 0 &&
      supports_attention32(q, k, v, do_causal_)) {
    attention32(q, k, v, scale_, out, do_causal_, mask_arr, s);
    return;
  }
  std::optional<array> stats;
  if (output_logsumexp_) {
""")
# Exact 32 bits (MLX_ENABLE_TF32=0): cuDNN has no such convolution with a dilated kernel, and said so with an error. One with
# dilation d is d ordinary ones, over every d-th sample; what else cuDNN doesn't take goes to MLX's own kernel
cv = cuda / "conv.cpp"
sub(cv, "  CHECK_CUDNN_ERROR(graph.build());\n  return graph;\n", "  if (graph.build().is_bad()) {\n    return std::nullopt;\n  }\n  return graph;\n")
sub(cv, "  CONV_BACKWARD_WEIGHT,\n};\n", "  CONV_BACKWARD_WEIGHT,\n  CONV_INTERLEAVED,\n};\n")
sub(cv, "} // namespace\n\nvoid init_cudnn_conv_cache() {\n", """bool can_interleave(
    const std::vector<int>& strides,
    const std::vector<int>& dilation,
    const std::vector<int>& input_dilation,
    const std::vector<int>& padding_lo,
    const std::vector<int>& padding_hi,
    bool flip) {
  bool dilated = false;
  for (int i = 0; i < dilation.size(); ++i) {
    dilated |= dilation[i] > 1;
    if (input_dilation[i] != 1 || (dilation[i] > 1 && strides[i] != 1) ||
        padding_lo[i] < 0 || padding_hi[i] < 0) {
      return false;
    }
  }
  return dilated && !flip && 2 * dilation.size() + 2 <= MAX_NDIM;
}

// (N, L, C) with a kernel of dilation d -> (N * d, L / d, C) with an ordinary
// one, for every dimension.
void interleaved_conv(
    cu::CommandEncoder& encoder,
    const array& in,
    const array& wt,
    array& out,
    const std::vector<int>& strides,
    const std::vector<int>& padding_lo,
    const std::vector<int>& padding_hi,
    const std::vector<int>& dilation,
    int groups,
    Stream s) {
  int n = dilation.size();
  int batch = in.shape(0);

  // The input with its padding, each dimension a multiple of its dilation.
  Shape padded = in.shape();
  int64_t offset = 0;
  int phases = 1;
  for (int i = 0; i < n; ++i) {
    int d = dilation[i];
    padded[i + 1] =
        (in.shape(i + 1) + padding_lo[i] + padding_hi[i] + d - 1) / d * d;
    phases *= d;
  }
  Strides strides_in(padded.size(), 1);
  for (int i = padded.size() - 2; i >= 0; --i) {
    strides_in[i] = strides_in[i + 1] * padded[i + 1];
  }
  for (int i = 0; i < n; ++i) {
    offset += padding_lo[i] * strides_in[i + 1];
  }
  array x = in;
  if (padded != in.shape()) {
    x = array(padded, in.dtype(), nullptr, {});
    array zero(0, in.dtype());
    fill_gpu(zero, x, s);
    encoder.add_temporary(std::move(zero));
    copy_gpu_inplace(
        in,
        x,
        in.shape(),
        in.strides(),
        strides_in,
        0,
        offset,
        CopyType::GeneralGeneral,
        s);
    encoder.add_temporary(x);
  }

  // (N, L1, L2, C) -> (N, d1, d2, L1 / d1, L2 / d2, C)
  Shape split = {batch};
  std::vector<int> axes = {0};
  Shape joined = {batch * phases};
  for (int i = 0; i < n; ++i) {
    split.push_back(padded[i + 1] / dilation[i]);
    split.push_back(dilation[i]);
    axes.push_back(2 * i + 2);
    joined.push_back(padded[i + 1] / dilation[i]);
  }
  for (int i = 0; i < n; ++i) {
    axes.push_back(2 * i + 1);
  }
  axes.push_back(2 * n + 1);
  split.push_back(in.shape(-1));
  joined.push_back(in.shape(-1));
  x = contiguous_copy_gpu(
      transpose_in_eval(reshape_in_eval(x, split, s), axes), s);
  encoder.add_temporary(x);
  x = reshape_in_eval(x, joined, s);

  Shape each = {batch * phases};
  Shape apart = {batch};
  for (int i = 0; i < n; ++i) {
    apart.push_back(dilation[i]);
  }
  for (int i = 0; i < n; ++i) {
    each.push_back((joined[i + 1] - wt.shape(i + 1)) / strides[i] + 1);
    apart.push_back(each.back());
  }
  each.push_back(out.shape(-1));
  apart.push_back(out.shape(-1));
  array y(each, out.dtype(), nullptr, {});
  std::vector<int> none(n, 0), one(n, 1);
  Convolution conv(s, strides, none, none, one, one, groups);
  conv.eval_gpu({x, wt}, y);
  encoder.add_temporary(y);

  // And back, without what the padding added at the end.
  axes = {0};
  Shape whole = {batch};
  for (int i = 0; i < n; ++i) {
    axes.push_back(n + 1 + i);
    axes.push_back(1 + i);
    whole.push_back(each[i + 1] * dilation[i]);
  }
  axes.push_back(2 * n + 1);
  whole.push_back(out.shape(-1));
  y = contiguous_copy_gpu(
      transpose_in_eval(reshape_in_eval(y, apart, s), axes), s);
  encoder.add_temporary(y);
  y = reshape_in_eval(y, whole, s);
  copy_gpu_inplace(
      y,
      out,
      out.shape(),
      y.strides(),
      out.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
}

} // namespace

void init_cudnn_conv_cache() {
""")
sub(cv, "    auto& [backend_type, graph] = it->second;\n", """    auto& [backend_type, graph] = it->second;
    if (backend_type == CONV_INTERLEAVED) {
      interleaved_conv(
          encoder,
          in,
          wt,
          out,
          kernel_strides_,
          padding_lo_,
          padding_hi_,
          kernel_dilation_,
          groups_,
          s);
      return;
    }
""")
sub(cv, "  // Use fallback kernel for settings not supported by cuDNN.\n", """  if (can_interleave(
          kernel_strides_,
          kernel_dilation_,
          input_dilation_,
          padding_lo_,
          padding_hi_,
          flip_)) {
    interleaved_conv(
        encoder,
        in,
        wt,
        out,
        kernel_strides_,
        padding_lo_,
        padding_hi_,
        kernel_dilation_,
        groups_,
        s);
    conv_cache().emplace(
        cache_key, std::make_pair(CONV_INTERLEAVED, std::nullopt));
    return;
  }

  // Use fallback kernel for settings not supported by cuDNN.
""")
# Exact convolutions as matrix multiplications (card/conv32.cpp)
for f in ("conv32.cpp", "conv32.h"):
    if not (t := cuda / "conv" / f).exists() or t.read_text() != (here / "card" / f).read_text(): shutil.copyfile(here / "card" / f, t)
sub(cuda / "CMakeLists.txt", "          ${CMAKE_CURRENT_SOURCE_DIR}/conv/gemm_conv.cu\n", "          ${CMAKE_CURRENT_SOURCE_DIR}/conv/conv32.cpp\n          ${CMAKE_CURRENT_SOURCE_DIR}/conv/gemm_conv.cu\n")
sub(cv, '#include "mlx/backend/cuda/conv/conv.h"\n', '#include "mlx/backend/cuda/conv/conv.h"\n#include "mlx/backend/cuda/conv/conv32.h"\n')
sub(cv, "  Dtype dtype = out.dtype();\n\n  // Search cache.\n", """  Dtype dtype = out.dtype();

  if (dtype == float32 && !env::enable_tf32() &&
      conv32(
          in,
          wt,
          out,
          kernel_strides_,
          padding_lo_,
          kernel_dilation_,
          input_dilation_,
          groups_,
          flip_,
          s)) {
    return;
  }

  // Search cache.
""")
# Headers for kernels compiled at run time: without a toolkit, those that NVIDIA's compiler library carries itself (CUDA 13.3+)
# and unpacks into MLX_CUDA_HEADERS_DIR. cuda_runtime_api.h isn't among them; CUTLASS only names it: card/standin has an empty one
jm = cuda / "jit_module.cpp"
sub(jm, """      path = home ? std::filesystem::path(home) : default_cuda_toolkit_path();
""", """      if (const char* own = std::getenv("MLX_CUDA_HEADERS_DIR"); own && !home) {
        args.push_back(fmt::format(
            "--include-path={}", (root_dir / "include" / "standin").string()));
        args.push_back(fmt::format("--use-bundled-headers={}", own));
        return args;
      }
      path = home ? std::filesystem::path(home) : default_cuda_toolkit_path();
""")
# Run-time kernels: ready-made ones, one parsed header for the small ones, and only the variant that is needed (card/jit_kernels.h)
if not (t := cuda / "jit_kernels.h").exists() or t.read_text() != (here / "card/jit_kernels.h").read_text(): shutil.copyfile(here / "card/jit_kernels.h", t)
sub(jm, "#include <fstream>\n#include <shared_mutex>\n", "#include <fstream>\n#include <regex>\n#include <shared_mutex>\n#include <sstream>\n\n#include <compression.h>\n#include <signal.h>\n#include <unistd.h>\n")
sub(jm, """void compile(
    Device& device,
    const std::string& module_name,
""", """#include "mlx/backend/cuda/jit_kernels.h"

void compile_once(
    int cc_major,
    int cc_minor,
    const std::string& header_dir,
    const std::string& module_name,
""")
sub(jm, """  bool use_sass = compiler_supports_device_sass(device);
  auto cc = device.compute_capability_major();
""", """  bool use_sass = compiler_supports_device_sass(cc_major, cc_minor);
  auto cc = cc_major;
""")
sub(jm, """      cc,
      device.compute_capability_minor(),
      arch_tag);
  args.push_back(compute.c_str());
""", """      cc,
      cc_minor,
      arch_tag);
  args.push_back(compute.c_str());
  std::string pch_dir = "--pch-dir=" + header_dir;
  if (!header_dir.empty()) {
    args.push_back("--pch");
    args.push_back(pch_dir.c_str());
  }
""")
sub(jm, """inline bool version_lower_equal(Device& device, int major, int minor) {
  if (device.compute_capability_major() < major) {
    return true;
  } else if (device.compute_capability_major() == major) {
    return device.compute_capability_minor() <= minor;
""", """inline bool version_lower_equal(int cc_major, int cc_minor, int major, int minor) {
  if (cc_major < major) {
    return true;
  } else if (cc_major == major) {
    return cc_minor <= minor;
""")
sub(jm, "bool compiler_supports_device_sass(Device& device) {", "bool compiler_supports_device_sass(int cc_major, int cc_minor) {")
sub(jm, "return version_lower_equal(device, ", "return version_lower_equal(cc_major, cc_minor, ", 4)
if "mlx_make_ready_kernel" not in jm.read_text(): sub(jm, """    CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, ptx.data()));
  }
}

} // namespace
""", """    CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, ptx.data()));
  }
}

void compile(
    int cc_major,
    int cc_minor,
    const std::string& module_name,
    const std::string& source,
    const std::vector<std::string>& kernel_names,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  if (can_share_header(source) && !shared_header_dir().empty()) {
    try {
      compile_once(
          cc_major,
          cc_minor,
          shared_header_dir(),
          "mlx",
          with_shared_header(source),
          kernel_names,
          ptx,
          ptx_kernels);
      return;
    } catch (const std::runtime_error&) { // then as it always was
      ptx_kernels.clear();
    }
  }
  compile_once(
      cc_major, cc_minor, "", module_name, source, kernel_names, ptx, ptx_kernels);
}

} // namespace

// For ready.py: compiles one kernel for a card that needn't be there, into a file as jit_kernels.h describes
extern "C" __attribute__((visibility("default"))) int mlx_make_ready_kernel(
    const char* kind, const char* name, int cc_major, int cc_minor, const char* out) {
  try {
    std::string source = std::string(kind) == "qmm_sm80" ? jit_source_qmm_sm80 : jit_source_qmm_naive;
    std::string program;
    std::vector<std::pair<std::string, std::string>> kernels;
    compile(cc_major, cc_minor, "ready", source, {name}, program, kernels);
    std::string packed(program.size() + 65536, '\\0');
    packed.resize(compression_encode_buffer(
        reinterpret_cast<uint8_t*>(packed.data()), packed.size(),
        reinterpret_cast<const uint8_t*>(program.data()), program.size(), nullptr, COMPRESSION_LZMA));
    if (packed.empty()) {
      throw std::runtime_error("not packed");
    }
    std::ofstream file(out, std::ios::binary);
    file << sources_checksum(source) << '\\t' << program.size() << '\\t' << name << '\\t' << kernels[0].second << '\\n' << packed;
    file.close();
    return file ? 0 : 1;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s: %.2000s\\n", name, e.what());
    return 1;
  }
}
""")
sub(jm, """  module_.reset(module);

""", """  modules_.emplace_back(module);

""")
sub(jm, """      kernels_.clear();
      module_.reset();
      return false;
""", """      modules_.pop_back();
      return false;
""")
s = jm.read_text()
if "::load_variant(" not in s:
    a = s.index("JitModule::JitModule(\n"); b = s.index("std::pair<CUfunction, uint32_t> JitModule::get_kernel_and_dims(")
    jm.write_text(s[:a] + """JitModule::JitModule(
    Device& device,
    const std::string& module_name,
    const KernelBuilder& builder,
    bool use_disk_cache)
    : device_(device), name_(module_name), use_disk_cache_(use_disk_cache) {
  bool precompiled;
  std::tie(precompiled, source_, names_) = builder();
  if (precompiled) {
    std::vector<std::pair<std::string, std::string>> kernels;
    for (auto& name : names_) {
      kernels.emplace_back(name, name);
    }
    load(name_, source_, kernels, false);
  }
}

// The kernel |names_[index]|: ready-made, from an earlier run, or compiled now
void JitModule::load_variant(size_t index) {
  const auto& name = names_[index];
  auto key = names_.size() == 1 ? name_ : fmt::format("{}~{}", name_, index);
  int major = device_.compute_capability_major();
  int minor = device_.compute_capability_minor();
  std::string ptx;
  std::vector<std::pair<std::string, std::string>> ptx_kernels;
  if (read_ready_kernel(major, minor, key, name, source_, ptx, ptx_kernels) &&
      load(key, ptx, ptx_kernels, true)) {
    return;
  }
  ptx_kernels.clear();
  if (use_disk_cache_ &&
      read_cached_ptx(ptx_cache_dir(), key, ptx, ptx_kernels) &&
      ptx_kernels.size() == 1 && ptx_kernels[0].first == name &&
      load(key, ptx, ptx_kernels, true)) {
    return;
  }
  ptx_kernels.clear();
  compile(major, minor, name_, source_, {name}, ptx, ptx_kernels);
  load(key, ptx, ptx_kernels, false);
  if (use_disk_cache_) {
    write_cached_ptx(ptx_cache_dir(), key, ptx, ptx_kernels, source_);
  }
}

""" + s[b:]); print("changed", jm)
sub(jm, """  auto it = kernels_.find(kernel_name);
  if (it == kernels_.end()) {
    throw std::runtime_error(
        fmt::format("There is no kernel named {}.", kernel_name));
  }
""", """  std::lock_guard lock(mutex_);
  auto it = kernels_.find(kernel_name);
  if (it == kernels_.end()) {
    auto n = std::find(names_.begin(), names_.end(), kernel_name);
    if (n == names_.end()) {
      throw std::runtime_error(
          fmt::format("There is no kernel named {}.", kernel_name));
    }
    load_variant(n - names_.begin());
    it = kernels_.find(kernel_name);
  }
""")
jh = cuda / "jit_module.h"
sub(jh, "  CudaHandle<CUmodule, cuModuleUnload> module_;\n", """  void load_variant(size_t index);
  Device& device_;
  std::string name_, source_;
  std::vector<std::string> names_;
  bool use_disk_cache_;
  std::mutex mutex_;
  std::vector<CudaHandle<CUmodule, cuModuleUnload>> modules_;
""")
sub(jh, "#include <memory>\n", "#include <memory>\n#include <mutex>\n")
sub(cuda / "CMakeLists.txt", "target_link_libraries(mlx PRIVATE CUDA::nvrtc CUDA::cuda_driver)\n",
    "target_link_libraries(mlx PRIVATE CUDA::nvrtc CUDA::cuda_driver compression)\n")
sub(jm, "// For ready.py: compiles one kernel", """// For ready.py: the checksum that a kernel of these sources has
extern "C" __attribute__((visibility("default"))) const char* mlx_kernel_checksum(const char* kind) {
  static thread_local std::string sum;
  sum = sources_checksum(std::string(kind) == "qmm_sm80" ? jit_source_qmm_sm80 : jit_source_qmm_naive);
  return sum.c_str();
}

// For ready.py: compiles one kernel""")
# The Mac's kernels from another MLX's file (the add-on's package leaves out its own copy, 218 MB)
sub(metal / "metal.cpp", 'std::string g_metallib_path;\n', 'std::string g_metallib_path = [] {\n  const char* p = std::getenv("MLX_METALLIB");\n  return std::string(p ? p : "");\n}();\n')
sub(metal / "metal.cpp", "#include <memory>\n", "#include <cstdlib>\n#include <memory>\n")
