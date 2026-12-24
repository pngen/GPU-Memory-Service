// Reference worker: owns real CUDA allocations on behalf of the coordinator.
#include "src/arguments.hpp"
#include "src/net.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>

using namespace gpu_memory_service;
using namespace gpu_memory_service::mp;
using namespace gpu_memory_service::net;

namespace {

// Fresh WorkerBootId per process: milliseconds first, so a later process has a
// larger one, then the process id.  A stale boot must never publish an
// allocation completion.
std::uint64_t fresh_boot() {
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  return (static_cast<std::uint64_t>(ms) << 22) | (GetCurrentProcessId() & 0x3FFFFFu);
}

bool good(cudaError_t e, std::string& error) {
  if (e == cudaSuccess) return true;
  error = cudaGetErrorString(e);
  return false;
}

struct Alloc { std::uint64_t gen; void* ptr; };

int serve(SOCKET s, std::uint64_t boot) {
  std::map<std::uint64_t, Alloc> allocs;
  Frame f;
  int code = 0;
  while (recv_frame(s, f)) {
    std::size_t p = 0;
    std::uint64_t id = 0, gen = 0, bytes = 0, authority = 0;
    int status = -1;
    std::string e;
    const bool allocate = f.type == Msg::ALLOCATE;
    if (!allocate && f.type != Msg::RELEASE) { if (f.type != Msg::SHUTDOWN) code = 1; break; }
    if (!take_u64(f.payload, p, id) || !take_u64(f.payload, p, gen) || (allocate && !take_u64(f.payload, p, bytes)) ||
        !take_u64(f.payload, p, authority) || p != f.payload.size()) { code = 1; break; }
    const auto it = allocs.find(id);
    if (authority != boot) {
      e = "stale worker boot";
    } else if (allocate) {
      void* ptr = nullptr;
      if (it != allocs.end()) e = "allocation id is live";
      else if (bytes == 0) e = "zero bytes";
      else if (good(cudaMalloc(&ptr, static_cast<std::size_t>(bytes)), e)) { allocs[id] = Alloc{gen, ptr}; status = 0; }
    } else if (it == allocs.end() || it->second.gen != gen) {
      e = "stale or unknown";
    } else if (good(cudaFree(it->second.ptr), e)) {  // memory that was not freed is still held
      allocs.erase(it);
      status = 0;
    }
    std::vector<std::uint8_t> o;
    append_u64(o, id); append_u64(o, gen); append_u32(o, static_cast<std::uint32_t>(status)); append_str(o, e);
    if (!send_frame(s, allocate ? Msg::ALLOCATE_RESULT : Msg::RELEASE_RESULT, o)) break;
  }
  std::string e;
  for (auto& kv : allocs) if (!good(cudaFree(kv.second.ptr), e)) { std::printf("worker: free failed: %s\n", e.c_str()); code = 1; }
  std::printf("WORKER_DISCONNECT\n");
  return code;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::uint16_t port = 0;
  const std::string host = argc > 1 ? argv[1] : "";
  if (argc < 3 || argc > 4 || (host != "127.0.0.1" && host != "localhost") || !parseNumber(argv[2], port) || port == 0) {
    std::printf("usage: worker 127.0.0.1 <port> [name]\n");
    return 2;
  }
  const std::string name = argc > 3 ? argv[3] : "worker";
  const std::uint64_t boot = fresh_boot();

  // The first allocation creates the context; the capacity is measured after it.
  std::string e;
  void* warm = nullptr;
  std::size_t free_bytes = 0, total = 0;
  cudaDeviceProp prop{};
  if (!good(cudaMalloc(&warm, 1024), e) || !good(cudaFree(warm), e) || !good(cudaMemGetInfo(&free_bytes, &total), e) ||
      !good(cudaGetDeviceProperties(&prop, 0), e)) {
    std::printf("worker: no usable CUDA device: %s\n", e.c_str());
    return 1;
  }
  if (!init()) { std::printf("worker: no socket library\n"); return 1; }
  const SOCKET s = connect_loopback(port, nullptr);
  if (s == INVALID_SOCKET) { std::printf("worker: connect failed\n"); return 1; }

  std::vector<std::uint8_t> reg, cap;
  append_str(reg, name); append_u64(reg, boot); append_u64(reg, GetCurrentProcessId());
  append_u64(cap, free_bytes); append_u64(cap, total); append_str(cap, prop.name);
  int code = 1;
  if (send_frame(s, Msg::HELLO, pack_u8(2)) && send_frame(s, Msg::REGISTER, reg) && send_frame(s, Msg::PUBLISH_CAPACITY, cap)) {
    std::printf("WORKER_PUBLISH boot=%llu free=%zu total=%zu dev=%s\n", static_cast<unsigned long long>(boot), free_bytes, total, prop.name);
    code = serve(s, boot);
  }
  shutdown_sock(s);
  WSACleanup();
  return code;
}
