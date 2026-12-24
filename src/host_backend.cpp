#include "gpu_memory_service/host_backend.hpp"

#include <cstdlib>
#include <limits>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace gpu_memory_service {

bool HostBackend::allocate_arena(std::uint64_t bytes, std::uint64_t alignment, void** base, std::string* err) {
  void* p = nullptr;
  if (bytes != 0 && bytes <= (std::numeric_limits<std::size_t>::max)() - alignment) {
#ifdef _WIN32
    p = _aligned_malloc(static_cast<std::size_t>(bytes), static_cast<std::size_t>(alignment));
#else
    p = std::aligned_alloc(static_cast<std::size_t>(alignment), static_cast<std::size_t>((bytes + alignment - 1) & ~(alignment - 1)));
#endif
  }
  if (!p) { if (err) *err = "host arena allocation failed"; return false; }
  *base = p;
  return true;
}

void HostBackend::free_arena(void* base) noexcept {
#ifdef _WIN32
  _aligned_free(base);
#else
  std::free(base);
#endif
}

}  // namespace gpu_memory_service
