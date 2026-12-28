#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace seppia::serve {

class AsyncServer;

// How far a start is, from the loaders' log::progress("load", "done= total= label=") reports. Thread-safe.
class LoadStatus {
  public:
    using Clock = std::chrono::steady_clock;

    explicit LoadStatus(std::string model, Clock::time_point now = Clock::now());

    void note(std::string_view word, std::string_view fields, Clock::time_point now = Clock::now());

    // One line for people. read_bytes: what this process read from disk so far.
    std::string line(std::optional<uint64_t> read_bytes, Clock::time_point now = Clock::now()) const;
    std::string line() const;

  private:
    mutable std::mutex mu_;
    const std::string model_;
    const Clock::time_point start_;
    Clock::time_point step_start_;
    Clock::time_point last_done_;
    std::string label_;
    int done_ = 0;
    int total_ = 0;
};

// Writes the line to the log every `every` until it is destroyed.
class LoadLog {
  public:
    LoadLog(std::shared_ptr<const LoadStatus> status, std::chrono::milliseconds every);
    ~LoadLog();
    LoadLog(const LoadLog&) = delete;
    LoadLog& operator=(const LoadLog&) = delete;

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread thread_;
};

// Answers on the server's port while the model loads: 503 with the line, /livez 200.
class LoadingServer {
  public:
    // show_details false: callers learn only that the model is loading.
    LoadingServer(std::shared_ptr<const LoadStatus> status, bool show_details);
    ~LoadingServer();
    LoadingServer(const LoadingServer&) = delete;
    LoadingServer& operator=(const LoadingServer&) = delete;

    bool start(const std::string& host, int port);
    int port() const noexcept;
    void stop() noexcept;  // the port is free afterwards

  private:
    std::unique_ptr<AsyncServer> server_;
};

}  // namespace seppia::serve
