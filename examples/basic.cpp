#include "gpu_memory_service/governed_memory.hpp"
#include "gpu_memory_service/host_backend.hpp"
#include <cstdio>
using namespace gpu_memory_service;
int main() {
  MemoryDomain d; d.domain_id = GpuMemoryDomainId(7); d.domain_generation = GpuMemoryDomainGeneration(1);
  d.device_id = DeviceId(0); d.device_generation = DeviceGeneration(1); d.managed_capacity = 8u << 20;
  d.provenance = Provenance::SYNTHETIC;
  MemoryGovernor gov(d, std::make_unique<HostBackend>());
  if (!gov.initialize().ok()) { std::printf("init failed\n"); return 1; }
  AllocationRequest r; r.bytes = 2u << 20; r.alignment = 4096; r.mem_class = MemoryClass::USER_BUFFER;
  r.reclaimability = Reclaimability::RECLAIM_IF_COLD; r.owner = "example";
  auto h = gov.request(r);
  if (!h.ok()) { std::printf("alloc failed: %s\n", to_string(h.error().reason)); return 1; }
  std::printf("alloc ok=1 size=%u\n", static_cast<unsigned>(h->size));
  auto s = gov.summary();
  std::printf("committed=%u free=%u pressure=%s\n", static_cast<unsigned>(s.committed),
              static_cast<unsigned>(s.free), to_string(s.pressure));
  const bool released = gov.release(h->id, h->generation).ok() && gov.summary().committed == 0;
  std::printf("release ok=%d\n", released ? 1 : 0);
  return released && s.committed == h->size ? 0 : 1;
}