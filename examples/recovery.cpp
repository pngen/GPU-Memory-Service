#include "gpu_memory_service/governed_memory.hpp"
#include "gpu_memory_service/host_backend.hpp"
#include <cstdio>
using namespace gpu_memory_service;
int main() {
  const char* path = "gms_recovery_example.bin";
  { MemoryDomain d; d.domain_id = GpuMemoryDomainId(9); d.domain_generation = GpuMemoryDomainGeneration(1);
    d.device_id = DeviceId(0); d.device_generation = DeviceGeneration(1); d.managed_capacity = 4u << 20;
    d.provenance = Provenance::SYNTHETIC;
    MemoryGovernor gov(d, std::make_unique<HostBackend>());
    if (!gov.initialize().ok()) { std::printf("init failed\n"); return 1; }
    AllocationRequest r; r.bytes = 1u << 20; r.alignment = 4096; r.mem_class = MemoryClass::USER_BUFFER;
    r.reclaimability = Reclaimability::RECLAIM_IF_COLD; r.owner = "recovery";
    if (!gov.request(r).ok()) { std::printf("alloc failed\n"); return 1; }
    std::printf("saved, committed=%u\n", static_cast<unsigned>(gov.summary().committed));
    if (!gov.save(path).ok()) { std::printf("save failed\n"); return 1; }
  }
  { MemoryDomain d; d.domain_id = GpuMemoryDomainId(9); d.domain_generation = GpuMemoryDomainGeneration(1);
    d.device_id = DeviceId(0); d.device_generation = DeviceGeneration(1); d.managed_capacity = 4u << 20;
    d.provenance = Provenance::SYNTHETIC;
    MemoryGovernor gov(d, std::make_unique<HostBackend>());
    const bool loaded = gov.load(path).ok();
    std::remove(path);
    if (!loaded || gov.summary().committed != 0) { std::printf("recovery failed\n"); return 1; }
    std::printf("recovered committed=%u (conservative, physical bytes are not silently current)\n",
                static_cast<unsigned>(gov.summary().committed));
  }
  return 0;
}