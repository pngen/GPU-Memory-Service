#pragma once
// A child process whose output is read as it comes. Tests wait for what a child
// says or for its end, never for a time. Children end with the test process.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gms_test {

class Child {
public:
    Child() = default;
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    ~Child() {
        kill();
        if (reader_.joinable()) reader_.join();
        if (pipe_ != nullptr) CloseHandle(pipe_);
    }

    bool start(const std::string& exe, const std::string& args) {
        SECURITY_ATTRIBUTES inherit{};
        inherit.nLength = sizeof(inherit);
        inherit.bInheritHandle = TRUE;
        HANDLE write = nullptr;
        if (!CreatePipe(&pipe_, &write, &inherit, 0)) return false;
        SetHandleInformation(pipe_, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = write;
        si.hStdError = write;
        PROCESS_INFORMATION pi{};
        const std::string line = "\"" + exe + "\" " + args;
        std::vector<char> cmd(line.begin(), line.end());
        cmd.push_back('\0');
        const BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                                       nullptr, nullptr, &si, &pi);
        CloseHandle(write);
        if (!ok) return false;
        AssignProcessToJobObject(job(), pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        process_ = pi.hProcess;
        id_ = pi.dwProcessId;
        reader_ = std::thread([this] { read_output(); });
        return true;
    }
    unsigned long id() const { return id_; }

    // What follows `text` on the first complete line that begins with it. False
    // when the child ends without writing such a line.
    bool wait_line(const std::string& text, std::string* rest = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            for (std::size_t at = 0; at < output_.size();) {
                const std::size_t end = output_.find('\n', at);
                if (end == std::string::npos) break;
                if (output_.compare(at, text.size(), text) == 0) {
                    std::string found = output_.substr(at + text.size(), end - at - text.size());
                    if (!found.empty() && found.back() == '\r') found.pop_back();
                    if (rest != nullptr) *rest = found;
                    return true;
                }
                at = end + 1;
            }
            if (ended_) return false;
            changed_.wait(lock);
        }
    }
    // Starts a coordinator on a free port; 0 when it ends without serving.
    int start_coordinator(const std::string& exe) {
        std::string port;
        if (!start(exe, "0") || !wait_line("COORDINATOR_READY port=", &port)) return 0;
        return std::stoi(port);
    }

    void kill() {
        if (process_ == nullptr) return;
        TerminateProcess(process_, 1);
        wait();
    }
    // Waits for the child to end and returns its exit code.
    unsigned long wait() {
        DWORD code = 0;
        if (process_ == nullptr) return code;
        WaitForSingleObject(process_, INFINITE);
        GetExitCodeProcess(process_, &code);
        CloseHandle(process_);
        process_ = nullptr;
        return code;
    }
    std::string output() {
        std::lock_guard<std::mutex> lock(mutex_);
        return output_;
    }

private:
    void read_output() {
        char buf[512];
        DWORD n = 0;
        while (ReadFile(pipe_, buf, sizeof(buf), &n, nullptr) && n > 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            output_.append(buf, n);
            changed_.notify_all();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ended_ = true;
        changed_.notify_all();
    }
    static HANDLE job() {
        static const HANDLE j = [] {
            HANDLE h = CreateJobObjectA(nullptr, nullptr);
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
            limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(h, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
            return h;
        }();
        return j;
    }

    HANDLE process_ = nullptr;
    HANDLE pipe_ = nullptr;
    unsigned long id_ = 0;
    std::thread reader_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::string output_;
    bool ended_ = false;
};

// A state file of this test process that is gone when the test ends.
class StateFile {
public:
    explicit StateFile(const std::string& name) {
        char dir[MAX_PATH + 1];
        const DWORD n = GetTempPathA(MAX_PATH + 1, dir);
        path_ = std::string(dir, n) + "gms_" + name + "_" + std::to_string(GetCurrentProcessId()) + ".bin";
        DeleteFileA(path_.c_str());
    }
    ~StateFile() { DeleteFileA(path_.c_str()); }
    StateFile(const StateFile&) = delete;
    StateFile& operator=(const StateFile&) = delete;
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

}  // namespace gms_test
