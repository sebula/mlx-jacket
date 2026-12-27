// Finds the CUDA library (card.h). In a build whose own GPU side is CUDA there is no second one.
#include "mlx/card.h"

#include <dlfcn.h>
#include <cstdlib>

namespace mlx::core {

Moved& moved_arrays() {
  static thread_local Moved moved;
  return moved;
}

#ifdef MLX_USE_CUDA
const Card* card() {
  return nullptr;
}
#else
static const Card* open_card() {
  if (const char* e = std::getenv("MLX_CARD"); e && *e == '0') {
    return nullptr;
  }
  Dl_info me;
  if (!dladdr(reinterpret_cast<void*>(&open_card), &me)) {
    return nullptr;
  }
  std::string path = me.dli_fname;
  path = path.substr(0, path.rfind('/') + 1) + "libmlx_cuda.dylib";
  void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    if (std::getenv("MLX_CARD")) {
      fprintf(stderr, "[mlx] %s\n", dlerror());
    }
    return nullptr;
  }
  auto open = reinterpret_cast<const Card* (*)(const CardHost*)>(
      dlsym(lib, "mlx_card_open"));
  static const CardHost host = {
      [](allocator::Buffer b) { return b.raw_ptr(); },
      [](allocator::Buffer b) { return allocator::allocator().size(b); },
      [](allocator::Buffer b) { allocator::allocator().free(b); }};
  return open ? open(&host) : nullptr;
}

const Card* card() {
  static const Card* c = open_card();
  return c;
}
#endif

} // namespace mlx::core
