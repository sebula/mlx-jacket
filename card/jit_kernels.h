// Run-time kernels without the long wait at a model's first use. jit_module.cpp includes this in its own namespace, after
// g_headers. Three things, none of them about a model:
// - Ready-made kernels: a matrix with 4 or 8 bits takes 10 to 30 s to compile, and there are few of them. The package has them for each
//   card generation, in kernels/<generation>/<key>: a line (checksum of the sources, size, name, name in the program), then the program, xz.
// - One header for all small kernels, which the compiler parses once per process and keeps ("precompiled headers", CUDA 12.8+).
// - JitModule compiles the one variant that is asked for, not every one of a step (42 for each group of joined operations).
#pragma once

// FNV-1a over a kernel's source and the headers that come with MLX: a ready-made kernel of other sources is not used
inline std::string sources_checksum(const std::string& source) {
  auto add = [](uint64_t h, std::string_view s) {
    for (unsigned char c : s) {
      h = (h ^ c) * 0x100000001b3ull;
    }
    return h;
  };
  static const uint64_t headers = [&] {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const char* s : g_headers) {
      h = add(h, s);
    }
    return h;
  }();
  return fmt::format("{:016x}", add(headers, source));
}

inline bool read_ready_kernel(
    int major,
    int minor,
    const std::string& key,
    const std::string& name,
    const std::string& source,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  static const std::filesystem::path root = [] {
    const char* own = std::getenv("MLX_READY_KERNELS"); // another folder; empty: none
    return own ? std::filesystem::path(own)
               : current_binary_dir().parent_path() / "kernels";
  }();
  if (root.empty() || key.find('/') != std::string::npos) {
    return false;
  }
  std::ifstream file(
      root / fmt::format("{}{}", major, minor) / key, std::ios::binary);
  std::string line;
  if (!file || !std::getline(file, line)) {
    return false;
  }
  std::vector<std::string> parts;
  std::stringstream words(line);
  for (std::string w; std::getline(words, w, '\t');) {
    parts.push_back(w);
  }
  if (parts.size() != 4 || parts[2] != name ||
      parts[0] != sources_checksum(source)) {
    return false;
  }
  size_t size = std::strtoull(parts[1].c_str(), nullptr, 10);
  if (size == 0 || size > (size_t(256) << 20)) {
    return false;
  }
  std::string packed(std::istreambuf_iterator<char>(file), {});
  ptx.assign(size, '\0');
  if (compression_decode_buffer(
          reinterpret_cast<uint8_t*>(ptx.data()),
          size,
          reinterpret_cast<const uint8_t*>(packed.data()),
          packed.size(),
          nullptr,
          COMPRESSION_LZMA) != size) {
    return false;
  }
  ptx_kernels = {{name, parts[3]}};
  return true;
}

constexpr const char* g_shared_header = R"(
#include "mlx/backend/cuda/device/binary_ops.cuh"
#include "mlx/backend/cuda/device/ternary_ops.cuh"
#include "mlx/backend/cuda/device/indexing.cuh"
#include "mlx/backend/cuda/device/scatter_ops.cuh"
#include "mlx/backend/cuda/device/utils.cuh"

#include <cooperative_groups.h>
#pragma nv_hdrstop
)";

// MLX's own small kernels only: a kernel that a user wrote may have names of its own that are also in the shared header
inline bool can_share_header(const std::string& source) {
  auto has = [&](const char* s) { return source.find(s) != std::string::npos; };
  return (has("device/binary_ops.cuh\"") || has("device/indexing.cuh\"")) &&
      !has("cute") && !has("cutlass");
}

inline std::string with_shared_header(const std::string& source) {
  static const std::regex own(
      "#include (\"mlx/backend/cuda/device/(binary_ops|ternary_ops|unary_ops|"
      "indexing|scatter_ops|utils)\\.cuh\"|<cooperative_groups\\.h>)");
  return g_shared_header + std::regex_replace(source, own, "");
}

// The folder for the parsed header (300 MB, for this process alone: the compiler takes it from no other), empty if there can't be one
inline const std::string& shared_header_dir() {
  static const std::string dir = []() -> std::string {
    if (const char* e = std::getenv("MLX_SHARED_HEADER"); e && *e == '0') {
      return "";
    }
    const std::string start = "mlx-headers-";
    std::error_code e;
    auto base = std::filesystem::temp_directory_path(e);
    if (e || (base = std::filesystem::canonical(base, e), e)) {
      return "";
    }
    // those of processes that were stopped before they could clean up
    for (std::filesystem::directory_iterator it(base, e), end; !e && it != end;
         it.increment(e)) {
      auto name = it->path().filename().string();
      if (name.starts_with(start)) {
        int pid = std::atoi(name.c_str() + start.size());
        if (pid > 0 && kill(pid, 0) != 0 && errno == ESRCH) {
          std::error_code ignored;
          std::filesystem::remove_all(it->path(), ignored);
        }
      }
    }
    static std::filesystem::path own;
    own = base / (start + std::to_string(getpid()));
    std::error_code failed;
    std::filesystem::remove_all(own, failed); // an old process had the same number
    if (!std::filesystem::create_directory(own, failed) ||
        std::filesystem::space(own, failed).available < (uint64_t(2) << 30) ||
        // 256 MB by default, and the header needs 303
        nvrtcSetPCHHeapSize(size_t(512) << 20) != NVRTC_SUCCESS) {
      std::filesystem::remove_all(own, failed);
      return "";
    }
    std::atexit([] {
      std::error_code ignored;
      std::filesystem::remove_all(own, ignored);
    });
    return own.string();
  }();
  return dir;
}
