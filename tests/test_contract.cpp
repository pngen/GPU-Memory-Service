// Contract tests: what the allocator, the governor, its store and the coordinator
// promise.  Usage: test_contract [--only CASE]
#include "child_process.hpp"
#include "coordinator_client.hpp"

#include "gpu_memory_service/governed_memory.hpp"
#include "gpu_memory_service/host_backend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace gpu_memory_service;
using gms_test::Child;
using gms_test::Connection;
using gms_test::Controller;
using gms_test::StateFile;
using gms_test::pack;

namespace {

int failures = 0;
void check(bool ok, const char* what, int line) {
  if (!ok) { std::printf("FAIL line %d: %s\n", line, what); ++failures; }
}
#define CHECK(x) check((x), #x, __LINE__)
#define REQUIRE(x) do { if (!(x)) { check(false, #x, __LINE__); return; } } while (0)

struct Case { const char* name; void (*run)(); };
std::vector<Case>& cases() { static std::vector<Case> c; return c; }
struct Register { Register(const char* n, void (*f)()) { cases().push_back({n, f}); } };
#define CASE(name) void name(); const Register reg_##name(#name, name); void name()

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;
constexpr std::uint64_t kSlot = 128 * KiB;

MemoryDomain domain(std::uint64_t capacity = MiB, std::uint64_t id = 1) {
  MemoryDomain d;
  d.domain_id = GpuMemoryDomainId(id);
  d.managed_capacity = capacity;
  d.provenance = Provenance::MEASURED;
  return d;
}
AllocationRequest want(std::uint64_t bytes, Movability m = Movability::MOVABLE) {
  AllocationRequest r;
  r.bytes = bytes; r.alignment = 4096; r.mem_class = MemoryClass::USER_BUFFER;
  r.reclaimability = Reclaimability::RECLAIM_IF_COLD; r.movability = m;
  return r;
}
struct Stand {
  explicit Stand(const MemoryDomain& d = domain()) : g(d, std::make_unique<HostBackend>()), up(g.initialize().ok()) {}
  MemoryGovernor::AllocationHandle take(std::uint64_t bytes, Movability m = Movability::MOVABLE) {
    auto h = g.request(want(bytes, m));
    if (!h.ok()) throw std::runtime_error("request refused");
    return *h;
  }
  void drop(const MemoryGovernor::AllocationHandle& h) { if (!g.release(h.id, h.generation).ok()) throw std::runtime_error("release refused"); }
  MemoryGovernor g;
  bool up;
};
AllocRequest region(std::uint64_t id, std::uint64_t bytes) {
  AllocRequest r;
  r.bytes = bytes; r.alignment = 1; r.alloc_id = AllocationId(id); r.alloc_generation = AllocationGeneration(1);
  return r;
}
AllocationRecord record(LifecycleState state, std::uint32_t pins = 0) {
  AllocationRecord r;
  r.id = AllocationId(3); r.generation = AllocationGeneration(1);
  r.requested_bytes = 4096; r.region_size = 4096; r.alignment = 4096;
  r.lifecycle = state; r.pin_count = pins;
  return r;
}
persist::PersistSnapshot snapshot_with(const AllocationRecord& r, bool live) {
  persist::PersistSnapshot s;
  s.domain = domain();
  (live ? s.records : s.retired).push_back(r);
  s.next_alloc_id = 4;
  return s;
}
bool loads(const persist::PersistSnapshot& s) { return persist::decode(persist::encode(s)).ok(); }

}  // namespace

// ----------------------------------------------------------- layout and requests
CASE(a_live_allocation_id_is_not_taken_twice) {
  RegionAllocator a(MiB);
  CHECK(a.allocate(region(1, KiB)).ok());
  CHECK(!a.allocate(region(1, KiB)).ok());
  CHECK(!a.allocate(region(0, KiB)).ok());
  CHECK(a.live_bytes() == KiB);
}
CASE(first_fit_takes_the_lowest_offset) {
  RegionAllocator a(MiB);
  a.set_strategy(AllocationStrategy::FIRST_FIT);
  CHECK(a.allocate(region(1, 64 * KiB)).ok() && a.allocate(region(2, KiB)).ok() && a.allocate(region(3, 16 * KiB)).ok() && a.allocate(region(4, KiB)).ok());
  CHECK(a.free(AllocationId(1), AllocationGeneration(1)).ok() && a.free(AllocationId(3), AllocationGeneration(1)).ok());
  const auto r = a.allocate(region(5, 16 * KiB));  // the hole of 3 fits exactly, the hole of 1 is lower
  CHECK(r.ok() && r->offset == 0 && a.verify().empty());
}
CASE(an_elastic_request_gets_what_fits) {
  Stand s;
  s.take(768 * KiB);
  auto r = want(512 * KiB);
  CHECK(!s.g.request(r).ok());
  r.min_bytes = 128 * KiB;
  const auto h = s.g.request(r);
  CHECK(h.ok() && h->size == 256 * KiB);
  CHECK(!s.g.request(r).ok());
}
CASE(memory_is_aligned_as_requested) {
  Stand s;
  s.take(4096);
  auto r = want(4096);
  r.alignment = 64 * KiB;
  const auto h = s.g.request(r);
  REQUIRE(h.ok());
  CHECK((reinterpret_cast<std::uintptr_t>(s.g.arena_base()) + h->offset) % (64 * KiB) == 0);
}
CASE(an_unknown_class_is_refused) {
  Stand s;
  auto r = want(4096);
  r.mem_class = static_cast<MemoryClass>(99);
  CHECK(!s.g.request(r).ok());
}
CASE(what_is_accepted_can_be_loaded_again) {
  Stand s;
  auto r = want(4096);
  r.owner.assign(2 * MiB, 'x');
  if (s.g.request(r).ok()) CHECK(loads(s.g.snapshot()));
  CHECK(loads(s.g.snapshot()));
}
CASE(an_unusable_domain_is_refused) {
  auto d = domain();
  d.watermarks.high = std::numeric_limits<double>::quiet_NaN();
  CHECK(!Stand(d).up);
  d = domain();
  d.total_capacity = MiB / 2;
  CHECK(!Stand(d).up);
}

// ----------------------------------------------------------- reclaim and compaction
CASE(only_reclaimable_bytes_are_counted) {
  Stand s;
  auto r = want(4096);
  r.reclaimability = Reclaimability::RECLAIM_IF_RELOADABLE;  // from nothing
  CHECK(s.g.request(r).ok());
  CHECK(s.g.reclaim_candidates(10).empty());
  CHECK(s.g.summary().reclaimable == 0);
}
CASE(memory_of_an_unfinished_execution_is_no_candidate) {
  Stand s;
  auto r = want(4096);
  r.reclaimability = Reclaimability::RECLAIM_AFTER_COMPLETION;
  r.execution = ExecutionId(7);
  CHECK(s.g.request(r).ok());
  CHECK(s.g.reclaim_candidates(10).empty());
}
CASE(a_move_that_enlarges_nothing_is_not_planned) {
  Stand s;
  s.take(64 * KiB);
  const auto beside = s.take(64 * KiB, Movability::PINNED);
  s.take(128 * KiB, Movability::PINNED);
  const auto large = s.take(256 * KiB, Movability::PINNED);
  s.take(512 * KiB, Movability::PINNED);
  s.drop(beside);
  s.drop(large);
  const auto plan = s.g.plan_compaction();  // the only target is the largest free region
  CHECK(plan.steps.empty());
  CHECK(plan.largest_free_after == plan.largest_free_before);
}
CASE(a_planned_move_has_the_planned_effect) {
  // Holes of 320, 64 and 128 KiB with a movable allocation between each two:
  // moving the first one into the last hole joins the other two.
  Stand s;
  const auto h3 = s.take(3 * kSlot - 64 * KiB, Movability::PINNED);
  s.take(kSlot, Movability::MOVABLE);
  const auto h1 = s.take(64 * KiB, Movability::PINNED);
  s.take(kSlot, Movability::MOVABLE);
  const auto h2 = s.take(kSlot, Movability::PINNED);
  s.take(2 * kSlot, Movability::PINNED);
  s.drop(h3);
  s.drop(h1);
  s.drop(h2);
  const auto plan = s.g.plan_compaction();
  REQUIRE(plan.steps.size() == 1);
  CHECK(plan.largest_free_after == 512 * KiB);
  const auto& st = plan.steps[0];
  CHECK(s.g.apply_relocation(st.id, st.generation, st.new_offset, st.new_size).ok());
  CHECK(s.g.summary().largest_free == plan.largest_free_after);
  CHECK(plan.largest_free_after > plan.largest_free_before);
}

// ----------------------------------------------------------- authority and evidence
CASE(an_unset_boot_releases_nothing_of_a_worker) {
  Stand s;
  auto r = want(4096);
  r.worker_boot = WorkerBootId(5);
  const auto h = s.g.request(r);
  REQUIRE(h.ok());
  CHECK(!s.g.release_for_worker(h->id, h->generation, WorkerBootId(), SourceBootId()).ok());
  CHECK(s.g.release_for_worker(h->id, h->generation, WorkerBootId(5), SourceBootId()).ok());
}
CASE(bookkeeping_is_not_a_measurement) {
  Stand s;
  CHECK(s.g.summary().provenance == Provenance::DERIVED);
}
CASE(the_domain_reports_what_the_layout_holds) {
  Stand s;
  s.take(4096);
  const MemoryDomain d = s.g.domain();
  CHECK(d.current_reclaimable == 4096);
  CHECK(d.current_physically_allocated == MiB);
}
CASE(the_release_history_is_bounded) {
  Stand s;
  for (int i = 0; i < 70000; ++i) s.drop(s.take(4096));
  CHECK(s.g.snapshot().retired.size() <= 65536);
  CHECK(loads(s.g.snapshot()));
}

// ----------------------------------------------------------- store and recovery
CASE(a_store_of_another_domain_is_refused) {
  Stand s(domain(MiB, 1)), other(domain(MiB, 2));
  CHECK(!other.g.restore(s.g.snapshot()).ok());
}
CASE(recovery_keeps_the_current_capacity) {
  Stand s(domain(MiB)), now(domain(2 * MiB));
  CHECK(now.g.restore(s.g.snapshot()).ok());
  CHECK(now.g.summary().managed_capacity == 2 * MiB);
}
CASE(recovery_starts_a_new_domain_generation) {
  auto d = domain();
  d.domain_generation = GpuMemoryDomainGeneration(9);
  Stand s, now(d);
  CHECK(now.g.restore(s.g.snapshot()).ok());
  CHECK(now.g.summary().domain_generation.value() > 9);
}
CASE(ids_issued_after_the_save_do_not_return) {
  Stand s;
  const auto saved = s.g.snapshot();
  const auto lost = s.take(4096);  // the process ends before it saves again
  Stand now;
  CHECK(now.g.restore(saved).ok() && now.g.initialize().ok());
  now.take(4096);
  CHECK(!now.g.release(lost.id, lost.generation).ok());
}
CASE(a_restore_does_not_reissue_own_ids) {
  Stand s;
  const auto saved = s.g.snapshot();
  const auto old = s.take(4096);
  CHECK(s.g.restore(saved).ok() && s.g.initialize().ok());
  CHECK(s.take(4096).id.value() > old.id.value());
}
CASE(an_impossible_lifecycle_is_refused) {
  CHECK(loads(snapshot_with(record(LifecycleState::RESIDENT), true)));
  CHECK(loads(snapshot_with(record(LifecycleState::RELEASED), false)));
  CHECK(!loads(snapshot_with(record(LifecycleState::RELEASED), true)));
  CHECK(!loads(snapshot_with(record(LifecycleState::RESIDENT), false)));
  CHECK(!loads(snapshot_with(record(LifecycleState::PINNED, 0), true)));
}
CASE(a_file_is_replaced_by_a_loadable_one_only) {
  const StateFile f("contract_replace");
  auto s = snapshot_with(record(LifecycleState::RESIDENT), true);
  CHECK(persist::write_file(f.path(), s).ok());
  s.records.push_back(s.records[0]);  // the same id twice
  CHECK(!persist::write_file(f.path(), s).ok());
  CHECK(persist::read_file(f.path()).ok());
}
CASE(a_version_1_store_is_read) {
  const StateFile f("contract_v1");
  Stand s;
  const auto h = s.take(4096);
  s.drop(s.take(8192));
  CHECK(s.g.save(f.path()).ok());
  Stand now;
  CHECK(now.g.load(f.path()).ok());
  const auto r = now.g.release(h.id, h.generation);
  CHECK(!r.ok() && r.error().reason == RejectReason::REVALIDATION_REQUIRED);
}

// ----------------------------------------------------------- frames
CASE(an_oversized_payload_is_not_encoded) {
  CHECK(mp::encode(mp::Msg::QUERY, std::vector<std::uint8_t>(mp::kMaxFrame + 1)).empty());
}
CASE(an_unknown_message_is_refused) {
  mp::Frame f;
  std::size_t used = 0;
  CHECK(!mp::decode(mp::encode(static_cast<mp::Msg>(99), {}), used, f));
}

// ----------------------------------------------------------- coordinator
namespace {

const std::string kCoordinator = GMS_COORDINATOR_EXE;

struct Service {
  Service() : port(process.start_coordinator(kCoordinator)) {}
  Child process;
  int port;
};
// A worker without a device; the test answers for it.
struct FakeWorker : Connection {
  FakeWorker(int port, std::uint64_t boot) : Connection(port, 2) {
    std::vector<std::uint8_t> reg, cap;
    mp::append_str(reg, "fake"); mp::append_u64(reg, boot); mp::append_u64(reg, 1);
    mp::append_u64(cap, MiB); mp::append_u64(cap, MiB); mp::append_str(cap, "none");
    send(mp::Msg::REGISTER, reg);
    send(mp::Msg::PUBLISH_CAPACITY, cap);
  }
  // Answers one request with success, for the id and generation asked.
  bool answer() {
    mp::Frame f;
    if (!receive(f)) return false;
    std::vector<std::uint8_t> out(f.payload.begin(), f.payload.begin() + 16);
    mp::append_u32(out, 0);
    mp::append_str(out, "");
    return send(f.type == mp::Msg::ALLOCATE ? mp::Msg::ALLOCATE_RESULT : mp::Msg::RELEASE_RESULT, out);
  }
};
// The answer to a request that the worker sees meanwhile.
template <typename Ask>
int during(FakeWorker& w, Ask ask, const std::function<bool(FakeWorker&)>& reply = &FakeWorker::answer) {
  auto status = std::async(std::launch::async, ask);
  reply(w);
  return status.get();
}
struct Pair {
  explicit Pair(std::uint64_t boot = 7) : ctl(s.port), worker(s.port, boot), up(s.process.wait_line("WORKER_REGISTERED")) {}
  int allocate(std::uint64_t id, std::uint64_t gen) { return during(worker, [&] { return ctl.allocate(id, gen, KiB); }); }
  int release(std::uint64_t id, std::uint64_t gen) { return during(worker, [&] { return ctl.release(id, gen); }); }
  Service s;
  Controller ctl;
  FakeWorker worker;
  bool up;
};

}  // namespace

CASE(a_silent_connection_holds_up_nobody) {
  Service s;
  REQUIRE(s.port != 0);
  Connection silent(s.port, 0);
  Controller ctl(s.port);
  CHECK(ctl.current() == 0);
}
CASE(controllers_do_not_displace_each_other) {
  Service s;
  REQUIRE(s.port != 0);
  Controller a(s.port), b(s.port);
  CHECK(b.current() == 0);
  CHECK(a.current() == 0);
}
CASE(a_worker_that_is_gone_is_fenced_at_once) {
  Pair p;
  CHECK(p.up && p.allocate(1, 1) == 0 && p.ctl.current() == 1);
  p.worker.close();
  while (p.ctl.current() != 0) ::Sleep(1);  // nobody asks the worker for anything
  CHECK(p.ctl.release(1, 1) != 0);
}
CASE(a_released_generation_is_not_allocated_again) {
  Pair p;
  CHECK(p.up && p.allocate(1, 1) == 0 && p.release(1, 1) == 0);
  CHECK(p.ctl.allocate(1, 1, KiB) != 0);
  CHECK(p.allocate(1, 2) == 0);
}
CASE(a_malformed_answer_is_no_success) {
  Pair p;
  const int status = during(p.worker, [&] { return p.ctl.allocate(1, 1, KiB); }, [](FakeWorker& w) {
    mp::Frame f;
    return w.receive(f) && w.send(mp::Msg::ALLOCATE_RESULT, pack({1}));
  });
  CHECK(status != 0);
  CHECK(p.ctl.current() == 0);
}
CASE(an_answer_for_another_allocation_is_no_success) {
  Pair p;
  const int status = during(p.worker, [&] { return p.ctl.allocate(1, 1, KiB); }, [](FakeWorker& w) {
    mp::Frame f;
    auto out = pack({2, 1});
    mp::append_u32(out, 0);
    mp::append_str(out, "");
    return w.receive(f) && w.send(mp::Msg::ALLOCATE_RESULT, out);
  });
  CHECK(status != 0);
}
CASE(a_malformed_request_reaches_no_worker) {
  Pair p;
  CHECK(p.up && p.ctl.status(mp::Msg::ALLOCATE, {1, 2, 3}) != 0);
  CHECK(p.ctl.allocate(1, 1, 0) != 0);
  CHECK(p.ctl.allocate(1, 0, KiB) != 0);
}
CASE(a_release_with_another_boot_is_refused) {
  Pair p;
  CHECK(p.up && p.allocate(1, 1) == 0);
  CHECK(p.ctl.release(1, 1, 8) != 0);
  CHECK(p.ctl.current() == 1);
}
CASE(a_fenced_boot_does_not_register_again) {
  Pair p;
  CHECK(p.up && p.allocate(1, 1) == 0);
  CHECK(p.ctl.fence(7) == 0);
  CHECK(p.ctl.current() == 0);
  FakeWorker again(p.s.port, 7);
  CHECK(again.ended());
  FakeWorker next(p.s.port, 9);
  CHECK(p.s.process.wait_line("WORKER_REGISTERED name=fake boot=9"));
}
CASE(shutdown_ends_the_coordinator) {
  Pair p;
  Connection silent(p.s.port, 0);
  CHECK(p.up && p.ctl.call(mp::Msg::SHUTDOWN, {}).type == mp::Msg::SHUTDOWN);
  CHECK(p.s.process.wait() == 0);
}
CASE(a_port_serves_one_coordinator) {
  Service s;
  REQUIRE(s.port != 0);
  Child second;
  CHECK(second.start(kCoordinator, std::to_string(s.port)) && !second.wait_line("COORDINATOR_READY"));
  CHECK(second.wait() == 1);
}
CASE(a_port_must_be_a_number) {
  Child c;
  CHECK(c.start(kCoordinator, "12x") && !c.wait_line("COORDINATOR_READY"));
  CHECK(c.wait() == 2);
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string only = argc == 3 && std::strcmp(argv[1], "--only") == 0 ? argv[2] : "";
  if (argc != 1 && only.empty()) return 2;
  int ran = 0;
  for (const Case& c : cases()) {
    if (!only.empty() && only != c.name) continue;
    const int before = failures;
    try { c.run(); } catch (const std::exception& e) { check(false, e.what(), 0); }
    if (failures != before) std::printf("FAIL %s\n", c.name);
    ++ran;
  }
  std::printf("contract test: cases=%d failures=%d\n", ran, failures);
  return ran > 0 && failures == 0 ? 0 : 1;
}
