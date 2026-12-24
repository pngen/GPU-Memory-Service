// Real worker processes with real CUDA allocations: death, replacement and
// release under a coordinator.  The test waits for answers and for what the
// processes say, never for a time.
#include "child_process.hpp"
#include "coordinator_client.hpp"

#include <cstdio>
#include <exception>
#include <string>

using gms_test::Child;
using gms_test::Controller;

static int failures = 0;
static void check(bool c, const char* m) { if (!c) { std::printf("FAIL: %s\n", m); ++failures; } }

static void run(const std::string& coord_exe, const std::string& worker_exe) {
  constexpr std::uint64_t MiB = 1u << 20;
  Child coord, a, b, c, d;
  const int port = coord.start_coordinator(coord_exe);
  check(port != 0, "coordinator serves");
  if (port == 0) return;
  const auto start = [&](Child& w, const std::string& name) {
    return w.start(worker_exe, "127.0.0.1 " + std::to_string(port) + " " + name) && coord.wait_line("WORKER_REGISTERED name=" + name + " ");
  };
  Controller ctl(port);
  check(ctl.allocate(1, 1, MiB) == -2, "no worker yet");

  check(start(a, "A"), "worker A registered");
  check(ctl.allocate(1, 1, MiB) == 0, "allocate1 under worker A");
  check(ctl.committed() == MiB, "committed reflects worker A allocation");

  // Kill worker A as a real OS process; the coordinator fences it by itself.
  a.kill();
  check(coord.wait_line("WORKER_DEAD "), "the coordinator notices the death");
  check(ctl.current() == 0 && ctl.committed() == 0, "worker-death fenced all allocations");
  check(ctl.allocate(2, 1, MiB) == -10, "allocate after worker death rejects (fenced)");
  check(ctl.release(1, 1) == -10, "release after worker death reports worker dead");

  // Worker B starts with a fresh boot and republishes.
  check(start(b, "B"), "worker B registered");
  check(ctl.allocate(3, 1, MiB) == 0, "allocate3 succeeds under worker B");
  check(ctl.release(1, 1) == -10, "the allocation of worker A stays lost");
  check(ctl.release(3, 1) == 0, "release under worker B succeeds");
  check(ctl.current() == 0 && ctl.committed() == 0, "released allocation is no longer committed");
  check(ctl.release(3, 1) != 0, "a second release rejects");
  check(ctl.allocate(3, 1, MiB) != 0, "a released generation is not allocated again");
  check(ctl.allocate(3, 2, MiB) == 0 && ctl.release(3, 1) != 0 && ctl.release(3, 2) == 0, "an old handle does not release the next generation");

  check(ctl.allocate(4, 1, MiB) == 0, "allocate4 under worker B");
  check(ctl.allocate(4, 1, MiB) != 0, "duplicate allocation id rejected");
  check(ctl.current() == 1 && ctl.committed() == MiB, "duplicate did not change the accounting");
  check(ctl.allocate(5, 1, std::uint64_t{1} << 50) != 0 && ctl.current() == 1, "a physical out-of-memory is no allocation");

  // A registering worker replaces the current one; the replaced worker's
  // allocations are stale and no longer counted.
  check(start(c, "C"), "worker C registered");
  check(ctl.current() == 0, "a replaced worker's allocations are fenced");
  check(b.wait() == 0, "the replaced worker ends");
  check(ctl.allocate(6, 1, MiB) == 0, "allocate6 under worker C");
  check(start(d, "D"), "worker D registered");
  check(ctl.current() == 0 && c.wait() == 0, "worker C is replaced and ends");

  ctl.send(gpu_memory_service::mp::Msg::SHUTDOWN, {});
  check(coord.wait() == 0, "the coordinator ends by itself");
  check(d.wait() == 0, "the worker ends with its coordinator");
}

int main(int argc, char** argv) {
  if (argc != 3) { std::printf("usage: test_worker_death <coordinator_exe> <worker_exe>\n"); return 2; }
  try { run(argv[1], argv[2]); } catch (const std::exception& e) { check(false, e.what()); }
  if (failures == 0) { std::printf("worker_death test: PASS\n"); return 0; }
  std::printf("worker_death test: %d FAILURES\n", failures);
  return 1;
}
