#include "serve/loading.h"

#include "core/log.h"
#include "core/os.h"
#include "serve/chat.h"
#include "serve/protocol.h"
#include "serve/reactor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <utility>

namespace seppia::serve {
namespace {

using Json = nlohmann::json;

constexpr int k_min_layers = 2;
constexpr double k_min_step_s = 10.0;

double seconds(LoadStatus::Clock::duration d) { return std::chrono::duration<double>(d).count(); }

// The value of `key=`; a label is the last field and may hold spaces.
std::string_view value_of(std::string_view fields, std::string_view key, bool to_end = false) {
    for (std::size_t at = 0; at < fields.size();) {
        const std::size_t end = std::min(fields.find(' ', at), fields.size());
        const std::string_view one = fields.substr(at, end - at);
        if (one.starts_with(key)) return to_end ? fields.substr(at + key.size()) : one.substr(key.size());
        at = end + 1;
    }
    return {};
}

int int_of(std::string_view s) {
    int v = 0;
    (void)std::from_chars(s.data(), s.data() + s.size(), v);
    return v;
}

std::string human_time(double s) {
    const long total = std::max(0L, static_cast<long>(s + 0.5));
    char buf[48];
    if (total < 60) {
        std::snprintf(buf, sizeof(buf), "%ld s", total);
    } else if (total < 3600) {
        std::snprintf(buf, sizeof(buf), "%ld min %ld s", total / 60, total % 60);
    } else {
        std::snprintf(buf, sizeof(buf), "%ld h %ld min", total / 3600, total % 3600 / 60);
    }
    return buf;
}

std::string escape_html(std::string_view s) {
    std::string out;
    for (const char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            default: out += c;
        }
    }
    return out;
}

HttpResponse answer(const HttpRequest& req, const std::string& text) {
    HttpResponse res;
    if (req.path == "/livez") {
        res = make_json_response(200, Json{{"status", "ok"}, {"alive", true}});
    } else if (req.path == "/" || req.path == "/index.html") {
        res.status = 503;
        res.content_type = "text/html; charset=utf-8";
        res.body = "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
                   "content=\"width=device-width\"><meta http-equiv=\"refresh\" content=\"5\"><title>Loading</title>"
                   "</head><body style=\"font-family:sans-serif;margin:3em\"><p>" +
                   escape_html(text) + "</p></body></html>";
        res.set_header("Cache-Control", "no-store");
    } else {
        res = make_json_response(503, protocol_error_body(protocol_for_path(req.path), 503, text));
    }
    if (res.status == 503) res.set_header("Retry-After", "5");
    if (req.method == "HEAD") res.body.clear();
    res.close_connection = true;
    return res;
}

}  // namespace

LoadStatus::LoadStatus(std::string model, Clock::time_point now)
    : model_(std::move(model)), start_(now), step_start_(now), last_done_(now) {}

void LoadStatus::note(std::string_view word, std::string_view fields, Clock::time_point now) {
    if (word != "load") return;
    const int done = int_of(value_of(fields, "done="));
    const int total = int_of(value_of(fields, "total="));
    const std::string_view label = value_of(fields, "label=", true);
    std::lock_guard<std::mutex> lk(mu_);
    if (label != label_ || total != total_ || done < done_) {
        step_start_ = now;
        last_done_ = now;
    } else if (done > done_) {
        last_done_ = now;
    }
    label_ = label;
    done_ = done;
    total_ = total;
}

std::string LoadStatus::line(std::optional<uint64_t> read_bytes, Clock::time_point now) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string out = "still loading " + model_;
    if (!label_.empty()) out += ": " + label_;
    if (total_ > 0) {
        out += ", " + std::to_string(std::clamp(done_, 0, total_)) + " of " + std::to_string(total_) + " layers";
    }
    if (read_bytes) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), ", %.1f GB read from disk", static_cast<double>(*read_bytes) / 1e9);
        out += buf;
    }
    out += ", " + human_time(seconds(now - start_)) + " so far";
    const double step_s = seconds(last_done_ - step_start_);
    if (done_ >= k_min_layers && done_ < total_ && step_s >= k_min_step_s) {
        const double left = step_s / done_ * (total_ - done_) - seconds(now - last_done_);
        if (left > 0.0) out += ", about " + human_time(left) + " left for this step";
    }
    return out;
}

std::string LoadStatus::line() const { return line(os::process_disk_read_bytes()); }

LoadLog::LoadLog(std::shared_ptr<const LoadStatus> status, std::chrono::milliseconds every) {
    thread_ = std::thread([this, status = std::move(status), every] {
        std::unique_lock<std::mutex> lk(mu_);
        while (!cv_.wait_for(lk, every, [&] { return stop_; })) log::info(status->line());
    });
}

LoadLog::~LoadLog() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

LoadingServer::LoadingServer(std::shared_ptr<const LoadStatus> status, bool show_details) {
    AsyncServerOptions opts;
    // A long load must not lose its file descriptors or RAM to waiting clients: at most 0.5 GiB. The size limit of a request stays the
    // real server's, or a large picture would be refused for good instead of for now.
    opts.max_connections = 16;
    opts.parse_threads = 1;
    opts.reactor_shards = 1;
    const auto handler = [status = std::move(status), show_details](const HttpRequest& req) {
        return answer(req, show_details ? status->line() : std::string("the model is still loading"));
    };
    server_ = std::make_unique<AsyncServer>(
        std::move(opts), [](const HttpRequest&) { return true; }, handler,
        [handler](HttpRequest req, AsyncResponseHandle handle) { handle.send(handler(req)); });
}

LoadingServer::~LoadingServer() { stop(); }

bool LoadingServer::start(const std::string& host, int port) {
    if (!server_->bind(host, port)) return false;
    server_->start();
    return true;
}

int LoadingServer::port() const noexcept { return server_->port(); }

void LoadingServer::stop() noexcept { server_->stop(); }

}  // namespace seppia::serve
