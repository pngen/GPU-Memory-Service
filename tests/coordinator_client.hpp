#pragma once
// Connections to the coordinator for tests: a controller, and a worker without a
// device whose answers the test decides.
#include "src/net.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gms_test {
using namespace gpu_memory_service;
using namespace gpu_memory_service::mp;
using Bytes = std::vector<std::uint8_t>;

inline Bytes pack(std::initializer_list<std::uint64_t> values) {
    Bytes b;
    for (const std::uint64_t v : values) append_u64(b, v);
    return b;
}

class Connection {
public:
    Connection(int port, std::uint8_t role) : ready_(net::init()), s_(net::connect_loopback(port, nullptr)) {
        if (s_ != INVALID_SOCKET && role != 0) net::send_frame(s_, Msg::HELLO, pack_u8(role));
    }
    ~Connection() { close(); if (ready_) WSACleanup(); }
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;
    void close() { net::shutdown_sock(s_); s_ = INVALID_SOCKET; }
    bool send(Msg type, const Bytes& payload) { return net::send_frame(s_, type, payload); }
    bool receive(Frame& f) { return net::recv_frame(s_, f); }
    // True once the coordinator has ended the connection.
    bool ended() { Frame f; while (receive(f)) {} return true; }

private:
    bool ready_;
    SOCKET s_;
};

class Controller : public Connection {
public:
    explicit Controller(int port) : Connection(port, 1) {}
    Frame call(Msg type, const Bytes& payload) {
        Frame f;
        if (!send(type, payload) || !receive(f)) throw std::runtime_error("the coordinator ended the connection");
        return f;
    }
    int status(Msg type, const Bytes& payload) {
        const Frame f = call(type, payload);
        std::size_t p = type == Msg::FENCE_WORKER ? 8 : 16;
        std::uint32_t st = 0;
        if (!take_u32(f.payload, p, st)) throw std::runtime_error("result without a status");
        return static_cast<int>(st);
    }
    int allocate(std::uint64_t id, std::uint64_t gen, std::uint64_t bytes) { return status(Msg::ALLOCATE, pack({id, gen, bytes})); }
    int release(std::uint64_t id, std::uint64_t gen, std::uint64_t boot = 0) { return status(Msg::RELEASE, pack({id, gen, boot})); }
    int fence(std::uint64_t boot) { return status(Msg::FENCE_WORKER, pack({boot})); }
    void query(std::uint64_t& committed, std::uint64_t& current) {
        const Frame f = call(Msg::QUERY, pack_u8(0));
        std::size_t p = 0;
        if (f.type != Msg::QUERY_RESULT || !take_u64(f.payload, p, committed) || !take_u64(f.payload, p, current)) throw std::runtime_error("bad query result");
    }
    std::uint64_t committed() { std::uint64_t c = 0, n = 0; query(c, n); return c; }
    std::uint64_t current() { std::uint64_t c = 0, n = 0; query(c, n); return n; }
};

}  // namespace gms_test
