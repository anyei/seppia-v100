#include "core/log.h"
#include "core/os.h"
#include "serve/loading.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <string>

namespace {

using namespace seppia;
using namespace std::chrono_literals;
using Json = nlohmann::json;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void test_line() {
    const auto t0 = serve::LoadStatus::Clock::now();
    serve::LoadStatus st("m", t0);
    SEPPIA_TEST_EQ(st.line(std::nullopt, t0 + 5s), std::string("still loading m, 5 s so far"));
    st.note("prefill", "done=3 total=9 label=x", t0);
    SEPPIA_TEST_EQ(st.line(std::nullopt, t0 + 5s), std::string("still loading m, 5 s so far"));

    st.note("load", "done=0 total=10 label=weights", t0 + 10s);
    st.note("load", "done=1 total=10 label=weights", t0 + 40s);
    SEPPIA_TEST_CHECK(!has(st.line(std::nullopt, t0 + 40s), "left"));  // one layer says too little
    st.note("load", "done=4 total=10 label=weights", t0 + 130s);
    // 120 s for 4 layers: 180 s for the other 6, and 20 of them are over.
    SEPPIA_TEST_EQ(st.line(uint64_t{12'340'000'000}, t0 + 150s),
                   std::string("still loading m: weights, 4 of 10 layers, 12.3 GB read from disk, 2 min 30 s so far, "
                               "about 2 min 40 s left for this step"));
    SEPPIA_TEST_CHECK(!has(st.line(std::nullopt, t0 + 1000s), "left"));  // later than thought: no number

    // A second try, or another step, starts the clock again.
    st.note("load", "done=0 total=10 label=weights", t0 + 200s);
    st.note("load", "done=2 total=10 label=weights", t0 + 220s);
    SEPPIA_TEST_CHECK(has(st.line(std::nullopt, t0 + 220s), "about 1 min 20 s left"));
    st.note("load", "done=3 total=4 label=experts to RAM", t0 + 221s);
    const std::string next = st.line(std::nullopt, t0 + 4000s);
    SEPPIA_TEST_EQ(next, std::string("still loading m: experts to RAM, 3 of 4 layers, 1 h 6 min so far"));
    st.note("load", "done=0 total=0 label=warmup", t0 + 4000s);
    SEPPIA_TEST_EQ(st.line(std::nullopt, t0 + 4001s), std::string("still loading m: warmup, 1 h 6 min so far"));
}

void test_answers() {
    const auto st = std::make_shared<serve::LoadStatus>("<b>m");
    st->note("load", "done=1 total=3 label=weights");
    for (const bool open : {true, false}) {
        serve::LoadingServer srv(st, open);
        SEPPIA_TEST_CHECK(srv.start("127.0.0.1", 0));
        httplib::Client cli("127.0.0.1", srv.port());
        cli.set_read_timeout(5, 0);
        const auto live = cli.Get("/livez");
        SEPPIA_TEST_CHECK(live && live->status == 200);
        for (const char* p : {"/health", "/ready", "/v1/models", "/metrics", "/v1/nothing"}) {
            const auto r = cli.Get(p);
            SEPPIA_TEST_CHECK(r && r->status == 503 && !r->get_header_value("Retry-After").empty());
            const std::string msg = Json::parse(r->body).at("error").at("message").get<std::string>();
            SEPPIA_TEST_CHECK(has(msg, "still loading"));
            SEPPIA_TEST_EQ(has(msg, "1 of 3 layers"), open);
        }
        for (const char* p : {"/v1/chat/completions", "/v1/messages", "/v1/responses"}) {
            const auto r = cli.Post(p, "{}", "application/json");
            SEPPIA_TEST_CHECK(r && r->status == 503 && Json::parse(r->body).contains("error"));
            SEPPIA_TEST_EQ(Json::parse(r->body).value("type", "") == "error", std::string(p) == "/v1/messages");
        }
        // As large as a request with pictures: "not yet", not "too large".
        const auto big = cli.Post("/v1/chat/completions", std::string(std::size_t{3} << 20, 'x'), "application/json");
        SEPPIA_TEST_CHECK(big && big->status == 503 && has(big->body, "still loading"));
        const auto head = cli.Head("/health");
        SEPPIA_TEST_CHECK(head && head->status == 503 && head->body.empty());
        const auto page = cli.Get("/");
        SEPPIA_TEST_CHECK(page && page->status == 503 && has(page->body, "still loading") && !has(page->body, "<b>m"));
        SEPPIA_TEST_EQ(has(page->body, "&lt;b&gt;m"), open);
    }
}

void test_hand_over() {
    const auto st = std::make_shared<serve::LoadStatus>("m");
    serve::LoadingServer first(st, true);
    SEPPIA_TEST_CHECK(first.start("127.0.0.1", 0));
    const int port = first.port();
    serve::LoadingServer second(st, true);
    SEPPIA_TEST_CHECK(!second.start("127.0.0.1", port));
    std::atomic<bool> stop{false};
    std::thread client([&] {
        while (!stop) {
            httplib::Client c("127.0.0.1", port);
            c.set_read_timeout(2, 0);
            (void)c.Get("/health");
        }
    });
    for (int i = 0; i < 20; ++i) {
        first.stop();
        SEPPIA_TEST_CHECK(second.start("127.0.0.1", port));
        second.stop();
        SEPPIA_TEST_CHECK(first.start("127.0.0.1", port));
    }
    stop = true;
    client.join();
}

void test_log() {
    const auto st = std::make_shared<serve::LoadStatus>("m");
    log::clear_recent();
    { serve::LoadLog quiet(st, 1h); }  // ends at once, says nothing
    SEPPIA_TEST_CHECK(log::recent().empty());
    {
        serve::LoadLog often(st, 5ms);
        for (int i = 0; i < 2000 && log::recent().empty(); ++i) std::this_thread::sleep_for(1ms);
    }
    SEPPIA_TEST_CHECK(!log::recent().empty() && has(log::recent().front().message, "still loading m"));
#ifdef __linux__
    SEPPIA_TEST_CHECK(os::process_disk_read_bytes().has_value());
#endif
}

}  // namespace

int main() {
    return seppia::test::run("serve_loading", [] {
        test_line();
        test_answers();
        test_hand_over();
        test_log();
    });
}
