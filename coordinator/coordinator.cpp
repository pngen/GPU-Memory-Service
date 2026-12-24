// Reference coordinator: one worker owns the device memory, any number of
// controllers ask for it.  Every connection has its own thread, so a client that
// is silent, slow or gone holds up nobody else.
#include "src/arguments.hpp"
#include "src/net.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>

#include "gpu_memory_service/pressure.hpp"

using namespace gpu_memory_service;
using namespace gpu_memory_service::mp;
using namespace gpu_memory_service::net;

namespace {

using Bytes = std::vector<std::uint8_t>;

enum Status : int {
  OK = 0,
  STALE_OR_UNKNOWN = -1,
  NO_WORKER = -2,
  DUPLICATE_ID = -3,
  MALFORMED = -4,
  STALE_GENERATION = -5,
  WORKER_DEAD = -10
};
struct Outcome { int status; std::string error; };

struct Worker {
  Worker(SOCKET socket, std::uint64_t b, std::uint64_t t) : s(socket), boot(b), total(t) {}
  const SOCKET s;
  const std::uint64_t boot;
  const std::uint64_t total;  // device capacity it reported
  std::mutex m;
  std::condition_variable changed;
  bool awaited{false};
  bool gone{false};
  std::optional<Frame> answer;
};

// The last thing known about an allocation id.  Ended entries stay: their
// generation is never allocated again, so a handle from then names nothing.
struct Allocation {
  std::uint64_t gen{0};
  std::uint64_t boot{0};
  std::uint64_t bytes{0};
  bool current{false};
  bool lost{false};  // ended with its worker, not by a release
};

struct Session {
  explicit Session(SOCKET socket) : s(socket) {}
  const SOCKET s;
  std::atomic<bool> done{false};
  std::thread thread;
};

class Coordinator {
 public:
  int run(int port);

 private:
  void serve(SOCKET s);
  void serve_worker(SOCKET s);
  void serve_controller(SOCKET s);
  Outcome allocate(const Bytes& request, std::uint64_t& id, std::uint64_t& gen);
  Outcome release(const Bytes& request, std::uint64_t& id, std::uint64_t& gen);
  Outcome ask_worker(const std::shared_ptr<Worker>& w, Msg type, Msg answer, const Bytes& payload, std::uint64_t id, std::uint64_t gen);
  Bytes query();
  void fence_locked(const char* why);

  std::atomic<bool> stopping_{false};
  std::atomic<bool> woken_{false};  // accept() was told about it
  std::mutex op_;     // one request at a time goes to the worker
  std::mutex state_;  // everything below
  std::shared_ptr<Worker> worker_;
  bool worker_lost_{false};           // the last worker is gone and no other came
  std::set<std::uint64_t> fenced_;    // boots that ended; none of them comes back
  std::map<std::uint64_t, Allocation> allocations_;
  PressureState pressure_{PressureState::UNKNOWN};
};

// The worker no longer backs its allocations: none of them is current any more.
void Coordinator::fence_locked(const char* why) {
  for (auto& kv : allocations_) {
    if (kv.second.current && kv.second.boot == worker_->boot) { kv.second.current = false; kv.second.lost = true; }
  }
  fenced_.insert(worker_->boot);
  std::printf("%s boot=%llu\n", why, static_cast<unsigned long long>(worker_->boot));
  interrupt(worker_->s);
  worker_.reset();
  worker_lost_ = true;
}

void Coordinator::serve_worker(SOCKET s) {
  Frame reg, cap;
  if (!recv_frame(s, reg) || reg.type != Msg::REGISTER || !recv_frame(s, cap) || cap.type != Msg::PUBLISH_CAPACITY) return;
  std::size_t p = 0, q = 0;
  std::string name, device;
  std::uint64_t boot = 0, pid = 0, free_bytes = 0, total = 0;
  if (!take_str(reg.payload, p, name) || !take_u64(reg.payload, p, boot) || !take_u64(reg.payload, p, pid) || p != reg.payload.size() || boot == 0) return;
  if (!take_u64(cap.payload, q, free_bytes) || !take_u64(cap.payload, q, total) || !take_str(cap.payload, q, device) || q != cap.payload.size() ||
      total == 0 || free_bytes > total) return;
  const auto w = std::make_shared<Worker>(s, boot, total);
  {
    std::lock_guard<std::mutex> lk(state_);
    if (fenced_.count(boot) != 0 || (worker_ && worker_->boot == boot)) {
      std::printf("WORKER_REFUSED boot=%llu\n", static_cast<unsigned long long>(boot));
      return;
    }
    if (worker_) fence_locked("WORKER_REPLACED");
    worker_ = w;
    worker_lost_ = false;
    pressure_ = PressureState::UNKNOWN;
    std::printf("WORKER_REGISTERED name=%s boot=%llu pid=%llu\n", name.c_str(), static_cast<unsigned long long>(boot), static_cast<unsigned long long>(pid));
  }
  for (;;) {
    Frame f;
    const bool received = recv_frame(s, f);
    std::lock_guard<std::mutex> lk(w->m);
    // A worker only answers; anything else is not a worker.
    if (!received || !w->awaited) { w->gone = true; w->changed.notify_all(); break; }
    w->awaited = false;
    w->answer = std::move(f);
    w->changed.notify_all();
  }
  std::lock_guard<std::mutex> lk(state_);
  if (worker_ == w && !stopping_) fence_locked("WORKER_DEAD");
}

Outcome Coordinator::ask_worker(const std::shared_ptr<Worker>& w, Msg type, Msg answer, const Bytes& payload, std::uint64_t id, std::uint64_t gen) {
  std::optional<Frame> got;
  {
    std::unique_lock<std::mutex> lk(w->m);
    if (!w->gone) {
      w->awaited = true;
      w->answer.reset();
      lk.unlock();
      if (!send_frame(w->s, type, payload)) interrupt(w->s);
      lk.lock();
      w->changed.wait(lk, [&] { return w->answer.has_value() || w->gone; });
      got = std::move(w->answer);
      w->answer.reset();
    }
  }
  if (got && got->type == answer) {
    std::size_t p = 0;
    std::uint64_t a = 0, b = 0;
    std::uint32_t status = 0;
    std::string error;
    if (take_u64(got->payload, p, a) && take_u64(got->payload, p, b) && take_u32(got->payload, p, status) && take_str(got->payload, p, error) &&
        p == got->payload.size() && a == id && b == gen) return {static_cast<int>(status), error};
  }
  // Dead, or answering something that was not asked: either way its memory is
  // no longer known.
  std::lock_guard<std::mutex> lk(state_);
  if (worker_ == w) fence_locked("WORKER_DEAD");
  return {WORKER_DEAD, "worker dead"};
}

Outcome Coordinator::allocate(const Bytes& request, std::uint64_t& id, std::uint64_t& gen) {
  std::size_t p = 0;
  std::uint64_t bytes = 0, boot = 0;
  const bool read = take_u64(request, p, id) && take_u64(request, p, gen) && take_u64(request, p, bytes) && (p == request.size() || take_u64(request, p, boot));
  if (!read || p != request.size() || id == 0 || gen == 0 || bytes == 0) return {MALFORMED, "malformed request"};
  std::lock_guard<std::mutex> one(op_);
  std::shared_ptr<Worker> w;
  {
    std::lock_guard<std::mutex> lk(state_);
    if (!worker_) return worker_lost_ ? Outcome{WORKER_DEAD, "worker dead"} : Outcome{NO_WORKER, "no worker"};
    if (boot != 0 && boot != worker_->boot) return {STALE_OR_UNKNOWN, "stale worker boot"};
    // An id that names a current allocation is never allocated again: the second
    // allocation would replace the first one's state and leak its memory.
    const auto known = allocations_.find(id);
    if (known != allocations_.end() && known->second.current) return {DUPLICATE_ID, "duplicate allocation id"};
    if (known != allocations_.end() && gen <= known->second.gen) return {STALE_GENERATION, "generation was used before"};
    w = worker_;
  }
  Bytes out;
  append_u64(out, id); append_u64(out, gen); append_u64(out, bytes); append_u64(out, w->boot);
  const Outcome o = ask_worker(w, Msg::ALLOCATE, Msg::ALLOCATE_RESULT, out, id, gen);
  if (o.status != OK) return o;
  std::lock_guard<std::mutex> lk(state_);
  if (worker_ != w) return {WORKER_DEAD, "worker dead"};
  allocations_[id] = Allocation{gen, w->boot, bytes, true, false};
  return o;
}

Outcome Coordinator::release(const Bytes& request, std::uint64_t& id, std::uint64_t& gen) {
  std::size_t p = 0;
  std::uint64_t boot = 0;
  if (!take_u64(request, p, id) || !take_u64(request, p, gen) || !take_u64(request, p, boot) || p != request.size()) return {MALFORMED, "malformed request"};
  std::lock_guard<std::mutex> one(op_);
  std::shared_ptr<Worker> w;
  {
    std::lock_guard<std::mutex> lk(state_);
    const auto it = allocations_.find(id);
    if (it == allocations_.end() || it->second.gen != gen || (boot != 0 && boot != it->second.boot)) return {STALE_OR_UNKNOWN, "stale or unknown"};
    if (!it->second.current) return it->second.lost ? Outcome{WORKER_DEAD, "worker dead"} : Outcome{STALE_OR_UNKNOWN, "stale or unknown"};
    w = worker_;
  }
  Bytes out;
  append_u64(out, id); append_u64(out, gen); append_u64(out, w->boot);
  const Outcome o = ask_worker(w, Msg::RELEASE, Msg::RELEASE_RESULT, out, id, gen);
  if (o.status != OK) return o;
  // A completed release ends the allocation: it is no longer committed.
  std::lock_guard<std::mutex> lk(state_);
  Allocation& a = allocations_[id];
  if (!a.current) return {WORKER_DEAD, "worker dead"};
  a.current = false;
  return o;
}

Bytes Coordinator::query() {
  std::lock_guard<std::mutex> lk(state_);
  PressureEvidence ev;
  std::uint64_t current = 0;
  for (const auto& kv : allocations_) if (kv.second.current) { ev.committed += kv.second.bytes; ++current; }
  ev.managed_capacity = worker_ ? worker_->total : 0;
  pressure_ = evaluate_pressure(ev, pressure_);
  Bytes out;
  append_u64(out, ev.committed); append_u64(out, current); append_u8(out, static_cast<std::uint8_t>(pressure_));
  return out;
}

void Coordinator::serve_controller(SOCKET s) {
  Frame f;
  while (!stopping_ && recv_frame(s, f)) {
    Msg type = Msg::QUERY_RESULT;
    Bytes out;
    if (f.type == Msg::ALLOCATE || f.type == Msg::RELEASE) {
      type = f.type == Msg::ALLOCATE ? Msg::ALLOCATE_RESULT : Msg::RELEASE_RESULT;
      std::uint64_t id = 0, gen = 0;
      const Outcome o = f.type == Msg::ALLOCATE ? allocate(f.payload, id, gen) : release(f.payload, id, gen);
      append_u64(out, id); append_u64(out, gen); append_u32(out, static_cast<std::uint32_t>(o.status)); append_str(out, o.error);
    } else if (f.type == Msg::QUERY) {
      out = query();
    } else if (f.type == Msg::FENCE_WORKER) {
      type = Msg::FENCE_WORKER;
      std::size_t p = 0;
      std::uint64_t boot = 0;
      int status = MALFORMED;
      if (take_u64(f.payload, p, boot) && p == f.payload.size() && boot != 0) {
        std::lock_guard<std::mutex> lk(state_);
        if (worker_ && worker_->boot == boot) fence_locked("WORKER_FENCED");
        fenced_.insert(boot);
        status = OK;
      }
      append_u64(out, boot); append_u32(out, static_cast<std::uint32_t>(status));
    } else if (f.type == Msg::SHUTDOWN) {
      send_frame(s, Msg::SHUTDOWN, out);
      stopping_ = true;
      return;
    } else {
      return;  // nothing a controller sends
    }
    if (!send_frame(s, type, out)) return;
  }
}

void Coordinator::serve(SOCKET s) {
  Frame hello;
  if (!recv_frame(s, hello) || hello.type != Msg::HELLO || hello.payload.size() != 1) return;
  if (hello.payload[0] == 1) serve_controller(s);
  else if (hello.payload[0] == 2) serve_worker(s);
}

int Coordinator::run(int port) {
  std::string err;
  const SOCKET listener = listen_loopback(port, &port, &err);
  if (listener == INVALID_SOCKET) { std::printf("coordinator: listen failed %s\n", err.c_str()); return 1; }
  // Later coordinators have larger epochs.
  const auto epoch = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  std::printf("COORDINATOR_READY port=%d epoch=%llu\n", port, static_cast<unsigned long long>(epoch));

  std::list<std::unique_ptr<Session>> sessions;
  const auto end = [](Session& x) { x.thread.join(); closesocket(x.s); };
  bool broken = false;
  while (!stopping_) {
    const SOCKET c = accept(listener, nullptr, nullptr);
    const int code = c == INVALID_SOCKET ? WSAGetLastError() : 0;
    for (auto it = sessions.begin(); it != sessions.end();) {
      if ((*it)->done) { end(**it); it = sessions.erase(it); } else ++it;
    }
    if (code == WSAECONNRESET) continue;
    if (c == INVALID_SOCKET) { broken = true; break; }
    sessions.push_back(std::make_unique<Session>(c));
    Session* x = sessions.back().get();
    x->thread = std::thread([this, x, port] {
      serve(x->s);
      interrupt(x->s);  // the peer sees the end now
      x->done = true;
      if (stopping_ && !woken_.exchange(true)) shutdown_sock(connect_loopback(port, nullptr));  // accept() returns once more
    });
  }
  stopping_ = true;
  woken_ = true;
  closesocket(listener);
  for (auto& x : sessions) {
    while (!x->done) { interrupt(x->s); std::this_thread::yield(); }
    end(*x);
  }
  std::printf("COORDINATOR_SHUTDOWN\n");
  return broken ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::uint16_t port = 0;
  if (argc > 2 || (argc == 2 && !parseNumber(argv[1], port))) { std::printf("usage: coordinator [port-or-0]\n"); return 2; }
  if (!init()) { std::printf("coordinator: no socket library\n"); return 1; }
  const int code = Coordinator().run(port);
  WSACleanup();
  return code;
}
