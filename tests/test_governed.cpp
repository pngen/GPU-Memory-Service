#include "gpu_memory_service/governed_memory.hpp"
#include "gpu_memory_service/host_backend.hpp"
#include <cstdio>
#include <new>
#include <string>

using namespace gpu_memory_service;

static int failures = 0;
static void check(bool c, const char* m) { if (!c) { std::printf("FAIL: %s\n", m); ++failures; } }

static MemoryDomain make_domain(std::uint64_t cap) {
  MemoryDomain d;
  d.domain_id = GpuMemoryDomainId(7);
  d.domain_generation = GpuMemoryDomainGeneration(3);
  d.device_id = DeviceId(0);
  d.device_generation = DeviceGeneration(2);
  d.managed_capacity = cap;
  d.provenance = Provenance::MEASURED;
  d.watermarks.low = 0.5; d.watermarks.high = 0.8; d.watermarks.critical = 0.95;
  return d;
}

int main() {
  MemoryGovernor gov(make_domain(1u << 20), std::make_unique<HostBackend>());
  check(gov.initialize().ok(), "initialize ok");

  AllocationRequest r;
  r.bytes = 256 * 1024;
  r.alignment = 1024;
  r.mem_class = MemoryClass::USER_BUFFER;
  r.reclaimability = Reclaimability::RECLAIM_IF_COLD;
  r.movability = Movability::MOVABLE;
  r.owner = "client-a";

  auto h = gov.request(r);
  check(h.ok(), "request ok");
  check(h->size == 256 * 1024, "size exact");
  check(h->offset % 1024 == 0, "aligned");
  check(h->generation == AllocationGeneration::first(), "gen first");

  // stale query rejects
  auto stale = gov.get(h->id, AllocationGeneration(999));
  check(!stale.ok(), "stale get rejects");
  auto cur = gov.get(h->id, h->generation);
  check(cur.ok(), "current get ok");

  // release then duplicate free rejects
  auto rel = gov.release(h->id, h->generation);
  check(rel.ok(), "release ok");
  auto dup = gov.release(h->id, h->generation);
  check(!dup.ok(), "duplicate release rejects");
  check(dup.error().reason == RejectReason::DOUBLE_FREE, "duplicate is double free");
  auto staleRel = gov.release(h->id, AllocationGeneration(5));
  check(!staleRel.ok(), "stale release rejects");

  auto s = gov.summary();
  check(s.committed == 0, "committed back to zero");
  check(s.free == s.managed_capacity, "free back to managed");

  // OOM by request > capacity
  AllocationRequest big;
  big.bytes = (1u << 20) + 1;
  big.alignment = 64;
  auto b = gov.request(big);
  check(!b.ok(), "over-capacity request rejects");

  // zero bytes rejects
  AllocationRequest z; z.bytes = 0; z.alignment = 64;
  check(!gov.request(z).ok(), "zero-byte rejects");

  // ---- Regression: a requires_pin allocation holds one real pin ----
  {
    MemoryGovernor g(make_domain(1u << 20), std::make_unique<HostBackend>());
    check(g.initialize().ok(), "rp init");
    AllocationRequest p; p.bytes = 64 * 1024; p.alignment = 4096; p.mem_class = MemoryClass::USER_BUFFER;
    p.reclaimability = Reclaimability::RECLAIM_IF_COLD; p.movability = Movability::MOVABLE; p.requires_pin = true;
    auto hp = g.request(p);
    check(hp.ok(), "requires_pin request ok");
    check(!g.release(hp->id, hp->generation).ok(), "pinned at commit: release rejected");
    check(g.domain().current_pinned == 64 * 1024 && g.domain().current_movable == 0, "requires_pin counted as pinned");
    check(g.unpin(hp->id, hp->generation).ok(), "requires_pin allocation can be unpinned");
    auto unpinned = g.get(hp->id, hp->generation);
    check(unpinned.ok() && unpinned->pin_count == 0 && unpinned->movability == Movability::MOVABLE, "unpinned back to the requested class");
    check(g.domain().current_pinned == 0 && g.domain().current_movable == 64 * 1024, "unpin moves the bytes back to movable");
    check(g.release(hp->id, hp->generation).ok(), "unpinned allocation can be released");
  }

  // ---- Regression: pin / unpin accounting, movability classes, relocation ----
  {
    MemoryGovernor g(make_domain(1u << 20), std::make_unique<HostBackend>());
    check(g.initialize().ok(), "acct init");
    const std::uint64_t sz = 128 * 1024;
    auto mk = [&](Movability mov) {
      AllocationRequest q; q.bytes = sz; q.alignment = 4096; q.mem_class = MemoryClass::USER_BUFFER;
      q.reclaimability = Reclaimability::RECLAIM_IF_COLD; q.movability = mov;
      return g.request(q);
    };
    auto pinned_class = mk(Movability::PINNED);
    auto movable = mk(Movability::MOVABLE);
    auto nonmovable = mk(Movability::NONMOVABLE);
    check(pinned_class.ok() && movable.ok() && nonmovable.ok(), "acct requests");
    check(g.domain().current_pinned == sz && g.domain().current_movable == sz, "initial counters");

    // Pinning an allocation of the PINNED class moves no bytes between counters.
    check(g.pin(pinned_class->id, pinned_class->generation).ok(), "pin pinned-class");
    check(g.domain().current_pinned == sz && g.domain().current_movable == sz, "pin of the pinned class keeps the counters");

    // Two pins and two unpins of a movable allocation return to the start.
    check(g.pin(movable->id, movable->generation).ok(), "pin movable 1");
    check(g.pin(movable->id, movable->generation).ok(), "pin movable 2");
    check(g.domain().current_pinned == 2 * sz && g.domain().current_movable == 0, "a double pin is counted once");
    check(g.unpin(movable->id, movable->generation).ok(), "unpin movable 1");
    check(g.domain().current_pinned == 2 * sz && g.domain().current_movable == 0, "still pinned after one unpin");
    check(g.unpin(movable->id, movable->generation).ok(), "unpin movable 2");
    check(g.domain().current_pinned == sz && g.domain().current_movable == sz, "counters restored by the last unpin");
    const auto sum = g.summary();
    check(sum.pinned == g.domain().current_pinned && sum.movable == g.domain().current_movable, "domain counters match the layout");

    // NONMOVABLE and PINNED-class allocations keep their class through pin + unpin.
    check(g.pin(nonmovable->id, nonmovable->generation).ok(), "pin nonmovable");
    check(g.summary().pinned == 2 * sz, "a pinned nonmovable allocation counts as pinned");
    check(g.unpin(nonmovable->id, nonmovable->generation).ok(), "unpin nonmovable");
    auto nm = g.get(nonmovable->id, nonmovable->generation);
    check(nm.ok() && nm->movability == Movability::NONMOVABLE, "nonmovable stays nonmovable after unpin");
    check(g.unpin(pinned_class->id, pinned_class->generation).ok(), "unpin pinned-class");
    auto pc = g.get(pinned_class->id, pinned_class->generation);
    check(pc.ok() && pc->movability == Movability::PINNED, "the pinned class stays pinned after unpin");
    check(g.domain().current_pinned == sz && g.domain().current_movable == sz, "counters exact after all unpins");

    // Neither may be relocated, and a movable allocation may not shrink below its bytes.
    // Each attempt has its own target inside the free tail (4096-aligned), so
    // no attempt depends on the outcome of another.
    auto r1 = g.apply_relocation(nonmovable->id, nonmovable->generation, 512 * 1024, sz);
    check(!r1.ok() && r1.error().reason == RejectReason::BLOCKED_BY_NONMOVABLE, "nonmovable relocation rejected");
    auto r2 = g.apply_relocation(pinned_class->id, pinned_class->generation, 640 * 1024, sz);
    check(!r2.ok() && r2.error().reason == RejectReason::BLOCKED_BY_PINNED, "pinned-class relocation rejected");
    auto r3 = g.apply_relocation(movable->id, movable->generation, 768 * 1024, sz / 2);
    check(!r3.ok() && r3.error().reason == RejectReason::INVALID_REQUEST, "relocation below the allocation size rejected");
    check(g.get(movable->id, movable->generation).ok(), "rejected relocations leave the handle current");

    // A relocation that changes the region size keeps the domain counters exact.
    auto r4 = g.apply_relocation(movable->id, movable->generation, 768 * 1024, 2 * sz);
    check(r4.ok(), "growing relocation ok");
    const auto s4 = g.summary();
    check(g.domain().current_committed == s4.committed, "committed follows the relocation");
    check(g.domain().current_movable == s4.movable, "movable follows the relocation");
  }

  // ---- Regression: restore() and the state it leaves ----
  {
    struct CountingBackend final : IBackend {
      int* allocs; int* frees;
      CountingBackend(int* a, int* f) : allocs(a), frees(f) {}
      bool allocate_arena(std::uint64_t bytes, std::uint64_t, void** base, std::string*) override {
        *base = ::operator new(static_cast<std::size_t>(bytes)); ++*allocs; return true;
      }
      void free_arena(void* base) noexcept override { ::operator delete(base); ++*frees; }
      bool is_cuda() const noexcept override { return false; }
    };
    int allocs = 0, frees = 0;
    {
      MemoryGovernor g(make_domain(1u << 20), std::make_unique<CountingBackend>(&allocs, &frees));
      check(g.pressure() == PressureState::UNKNOWN, "no arena: pressure stays UNKNOWN");
      check(g.initialize().ok(), "rec init");
      AllocationRequest q; q.bytes = 4096; q.alignment = 4096; q.mem_class = MemoryClass::USER_BUFFER;
      q.reclaimability = Reclaimability::RECLAIM_IF_COLD;
      auto live = g.request(q);
      check(live.ok(), "rec request");

      persist::PersistSnapshot snap = g.snapshot();
      snap.next_alloc_id = 1;   // an id counter behind the ids it has issued
      check(g.restore(snap).ok(), "restore ok");
      check(allocs == 1 && frees == 1, "restore gives back the arena it held");
      check(g.arena_base() == nullptr, "no arena after restore");
      check(g.summary().pressure == PressureState::REVALIDATION_REQUIRED, "a recovered domain stays REVALIDATION_REQUIRED");

      auto old = g.release(live->id, live->generation);
      check(!old.ok() && old.error().reason == RejectReason::REVALIDATION_REQUIRED, "a recovered handle needs revalidation, it is not a double free");

      check(g.initialize().ok(), "re-initialize after restore");
      check(allocs == 2 && frees == 1, "exactly one arena held after re-initialize");
      auto fresh = g.request(q);
      check(fresh.ok() && fresh->id.value() > live->id.value(), "allocation ids are never reissued after restore");
      check(!g.release(live->id, live->generation).ok(), "the old handle cannot release the new allocation");
      check(g.summary().committed == 4096, "the new allocation is untouched by the old handle");
    }
    check(allocs == 2 && frees == 2, "every arena is freed exactly once");
  }

  if (failures == 0) { std::printf("governed test: PASS\n"); return 0; }
  std::printf("governed test: %d FAILURES\n", failures);
  return 1;
}
