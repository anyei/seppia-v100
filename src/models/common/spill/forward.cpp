#include "models/common/spill_moe.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/spill_ring.h"
#include "models/common/elastic_vmm.h"
#include "models/common/spill/span_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

constexpr int k_pinned_ring_slots = 4;
constexpr int k_promo_stage_slots = 16;
static_assert((k_promo_stage_slots & (k_promo_stage_slots - 1)) == 0);
constexpr int k_pe128_tail_tokens = 256;
constexpr std::size_t k_prefill_io_stage_bytes = std::size_t{8} << 20;
constexpr int k_prefill_io_threads = 4;
constexpr std::size_t k_probe_h2d_bytes = std::size_t{16} << 20;
constexpr double k_default_pcie_gbps = 12.0;
constexpr float k_miss_ema_alpha = 0.2f;
constexpr int k_span_copy_threads = 4;

std::size_t cache_bytes(const model::MoeCacheView& view, std::span<const int> counts) {
    std::size_t bytes = 0;
    for (const auto& plane : view.planes) {
        bytes = checked::add(bytes, model::moe_plane_target_bytes(plane, counts[plane.layer_index]));
    }
    return bytes;
}

double probe_pcie_h2d_gbps(int device_id, Stream stream) noexcept {
    constexpr int k_probe_shots = 4;
    try {
        cuda::DeviceGuard guard(device_id);
        auto pinned = cuda::try_pin(k_probe_h2d_bytes);
        if (!pinned.has_value()) {
            static std::once_flag note_once;
            std::call_once(note_once, [] {
                perf::state().note(
                    "spill_pcie_probe_default",
                    "spill_moe: PCIe H2D probe pin failed, falling back to default 12 GB/s");
            });
            return k_default_pcie_gbps;
        }
        void* const host_buf = pinned->data();
        cuda::DeviceBuffer dst(k_probe_h2d_bytes);
        std::memset(host_buf, 0x5A, k_probe_h2d_bytes);
        cuda::Event ev0 = cuda::Event::create(false);
        cuda::Event ev1 = cuda::Event::create(false);
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), host_buf, k_probe_h2d_bytes, cudaMemcpyHostToDevice,
                                   stream));
        double best_gbps = 0.0;
        for (int shot = 0; shot < k_probe_shots; ++shot) {
            ev0.record(stream);
            CUDA_CHECK(cudaMemcpyAsync(dst.data(), host_buf, k_probe_h2d_bytes,
                                       cudaMemcpyHostToDevice, stream));
            ev1.record(stream);
            cuda::sync_setup(stream);
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
            if (std::isfinite(ms) && ms > 1e-4f) {
                const double gbps = (static_cast<double>(k_probe_h2d_bytes) / 1e9) /
                                    (static_cast<double>(ms) * 1e-3);
                if (std::isfinite(gbps) && gbps > best_gbps) best_gbps = gbps;
            }
        }
        return best_gbps > 0.0 ? best_gbps : k_default_pcie_gbps;
    } catch (const std::exception&) {
        perf::state().note("spill_pcie_probe_fallback",
                           "PCIe bandwidth probe failed; using default throughput estimate");
        return k_default_pcie_gbps;
    }
}

std::size_t sum_mapped_bytes(const cuda::Heap& a, const cuda::Heap& b) noexcept {
    return a.mapped_bytes() + b.mapped_bytes();
}

double probe_host_buffer_dram_gbps(const void* ptr, std::size_t bytes, int worker_count) noexcept {
    constexpr std::size_t k_min_probe_bytes = std::size_t{32} << 20;
    constexpr std::size_t k_max_probe_bytes = std::size_t{128} << 20;
    if (ptr == nullptr || bytes < k_min_probe_bytes ||
        (reinterpret_cast<std::uintptr_t>(ptr) % alignof(uint64_t)) != 0u) {
        return 0.0;
    }
    const std::size_t scan_bytes = std::min(bytes, k_max_probe_bytes) & ~std::size_t{63};
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    try {
        const auto* u64 = static_cast<const uint64_t*>(ptr);
        const std::size_t n_u64 = scan_bytes / sizeof(uint64_t);
        std::atomic<int> ready{0};
        std::atomic<int> done{0};
        std::atomic<bool> go{false};
        std::atomic<bool> abort_probe{false};
        std::atomic<uint64_t> sink{0};
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        struct JoinGuard {
            std::atomic<bool>& abort;
            std::vector<std::thread>& ts;
            ~JoinGuard() noexcept {
                abort.store(true, std::memory_order_release);
                for (std::thread& th : ts) {
                    if (th.joinable()) th.join();
                }
            }
        } join_guard{abort_probe, threads};
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() noexcept {
                const std::size_t beg =
                    (n_u64 * static_cast<std::size_t>(w)) / static_cast<std::size_t>(n_workers);
                const std::size_t end =
                    (n_u64 * static_cast<std::size_t>(w + 1)) / static_cast<std::size_t>(n_workers);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire) &&
                       !abort_probe.load(std::memory_order_acquire)) {
                    os::cpu_relax();
                }
                if (abort_probe.load(std::memory_order_acquire)) return;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
                done.fetch_add(1, std::memory_order_release);
            });
        }
        while (ready.load(std::memory_order_acquire) < n_workers) os::cpu_relax();
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n_workers) os::cpu_relax();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
        return (static_cast<double>(scan_bytes) / 1e9) / sec;
    } catch (const std::exception&) {
        perf::state().note("spill_dram_probe_fallback",
                           "host DRAM bandwidth probe failed; skipping DRAM probe");
        return 0.0;
    }
}

double probe_pool_cpu_gflops(ExpertPool& pool, const SpillMoeLayerDesc& desc,
                             int max_decode_rows) noexcept {
    try {
        const int rows = std::clamp(std::min(k_spill_tile_nt, max_decode_rows), 1,
                                    k_spill_max_decode_rows);
        const int active_experts = std::min({4, desc.shape.top_k, desc.shape.experts});
        if (active_experts <= 0 || desc.shape.hidden <= 0 || desc.shape.inter <= 0) return 0.0;
        const std::size_t pairs =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(desc.shape.top_k);
        std::vector<int32_t> ids(pairs, -1);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < active_experts; ++k) {
                ids[static_cast<std::size_t>(r) * static_cast<std::size_t>(desc.shape.top_k) +
                    static_cast<std::size_t>(k)] = k;
            }
        }
        std::vector<float> x(
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(desc.shape.hidden), 0.125f);
        std::vector<float> out(pairs * static_cast<std::size_t>(desc.shape.hidden), 0.0f);

        for (int w = 0; w < 2; ++w) {
            pool.run_layer(desc.host_experts, desc.shape, desc.w13_stride_bytes,
                           desc.w2_stride_bytes, rows, ids, x, out);
        }
        constexpr int k_iters = 5;
        double best_sec = std::numeric_limits<double>::infinity();
        for (int it = 0; it < k_iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_layer(desc.host_experts, desc.shape, desc.w13_stride_bytes,
                           desc.w2_stride_bytes, rows, ids, x, out);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
            best_sec = std::min(best_sec, sec);
        }
        const double w13_r = static_cast<double>(
            kernels::w13_rows(desc.host_experts.gate_up, desc.shape.inter));
        const double flops_per_expert =
            2.0 * static_cast<double>(rows) * (w13_r + static_cast<double>(desc.shape.inter)) *
            static_cast<double>(desc.shape.hidden);
        const double total_flops = static_cast<double>(active_experts) * flops_per_expert;
        return (total_flops / 1e9) / best_sec;
    } catch (const std::exception&) {
        perf::state().note("spill_cpu_probe_fallback",
                           "CPU expert throughput probe failed; using default crossover");
        return 0.0;
    }
}

}  // namespace

struct SpillMoe::Impl {
    struct LayerRuntime {
        SpillMoeLayerDesc desc{};
        int max_slots = 0;
        int floor_slots = 0;
        int live_slots = 0;
        std::size_t tab_offset = 0;
        std::size_t log_offset = 0;
        cuda::Heap w13_heap;
        cuda::Heap w2_heap;
        LayerLruState lru;
        bool promo_in_flight = false;
        std::vector<PromoClaim> queued_claims;
        std::vector<PromoClaim> active_claims;
    };

    static constexpr std::array<int, k_max_prefill_banks> all_banks(int v) noexcept {
        std::array<int, k_max_prefill_banks> a{};
        a.fill(v);
        return a;
    }

    struct PrefillState {
        bool active = false;
        Stream stream = nullptr;
        std::array<cuda::DeviceBuffer, k_max_prefill_banks> w13_buf;
        std::array<cuda::DeviceBuffer, k_max_prefill_banks> w2_buf;
        std::vector<int32_t> miss_map;
        cuda::DeviceBuffer miss_map_all_dev;
        cuda::DeviceBuffer pe128_dev;
        std::array<cuda::Event, k_max_prefill_banks> ready_ev;
        std::array<cuda::Event, k_max_prefill_banks> done_ev;
        std::array<cuda::PinnedHost, 2> io_stage_pin;
        std::array<cuda::Event, 2> io_stage_ev;
        std::array<bool, 2> io_stage_in_flight{false, false};
        int io_stage_cursor = 0;
        std::array<int, k_max_prefill_banks> bank_layer = all_banks(-1);
        std::array<int, k_max_prefill_banks> bank_wave = all_banks(-1);
        std::array<bool, k_max_prefill_banks> bank_used{};
        std::array<bool, k_max_prefill_banks> bank_done_recorded{};
        int active_layer = -1;
        int pieces = 1, piece = 0;  // of the prompt, which a layer handles in this pass; the one it is at
        std::vector<std::vector<int32_t>> off_experts;
        std::vector<std::size_t> pe128_offsets;
        std::size_t pe128_total_elems = 0;
        std::vector<int> pe128_tokens;
        std::vector<int> pe128_cursor;
        std::vector<int> restore_slots;
        std::vector<void*> batch_dst;
        std::vector<const void*> batch_src;
        std::vector<std::size_t> batch_len;
        bool batch_copy_ok = true;

    };

    SpillMoeConfig cfg{};
    gpu::Facts facts{};
    cuda::VmmReservoir* reservoir = nullptr;
    std::vector<LayerRuntime> layers;

    int max_hidden = 0;
    int max_inter = 0;
    int max_top_k = 0;
    int max_experts = 0;
    int crossover_tokens = 256;
    double measured_pcie_gbps = k_default_pcie_gbps;
    std::size_t total_tab_elems = 0;
    std::size_t total_log_elems = 0;
    std::size_t initial_vmm_bytes = 0;
    std::size_t lent_bytes = 0;
    bool is_fallback_vmm = false;

    cuda::OwnedStream copy_stream;
    cuda::Event log_done_ev;
    Stream bound_compute_stream = nullptr;

    cuda::DeviceBuffer d_tab_all;
    cuda::DeviceBuffer d_log_all;
    cuda::DeviceBuffer d_seq;
    cuda::DeviceBuffer d_guess_count;
    cuda::DeviceBuffer d_merge_state;
    std::array<cuda::PinnedHost, k_pinned_ring_slots> ring_tab_host;
    std::array<cuda::Event, k_pinned_ring_slots> ring_ev;
    std::array<bool, k_pinned_ring_slots> ring_used{};
    uint64_t ring_cursor = 0;

    std::array<cuda::PinnedHost, k_promo_stage_slots> promo_stage_host;
    std::array<cuda::Event, k_promo_stage_slots> promo_stage_ev;
    std::array<bool, k_promo_stage_slots> promo_stage_used{};
    int promo_stage_count = 0;
    uint64_t promo_stage_cursor = 0;
    std::size_t promo_layer_cursor = 0;

    // Copies of popular experts to the card, on a thread of their own. In small pieces and only two under way: the card serves copies
    // from the host in order, so the few bytes that every step sends would else wait behind all experts (measured: 5.6 ms behind four),
    // and kernels that read over the bus wait with them.
    static constexpr std::size_t k_copy_piece = std::size_t{128} << 10;
    static constexpr int k_max_waiting_copies = 8;  // no new ones are chosen meanwhile: their victims have left the cache already
    struct CopyOrder {
        std::size_t layer = 0;
        std::vector<PromoClaim> claims;
    };
    std::mutex copy_mu;
    std::condition_variable copy_cv, copy_idle_cv;
    std::deque<CopyOrder> copy_orders;    // under copy_mu, as all below
    std::vector<std::size_t> copied_layers;  // on the card, not yet in the tables
    int waiting_copies = 0;                  // experts, the running one included
    bool stop_copier = false;
    std::array<cuda::PinnedHost, 2> copy_stage;
    std::array<cuda::Event, 2> copy_ev;
    std::thread copy_thread;

    cuda::PinnedHost h_log_all;
    bool log_in_flight = false;

    cuda::MappedHost bell_mapped;
    cuda::MappedHost guess_mapped;  // MoeGuess; empty: no reading ahead
    cuda::MappedHost ids_mapped;
    cuda::MappedHost x_mapped;
    cuda::MappedHost out_mapped;

    std::unique_ptr<ExpertPool> pool;

    struct SpanState {
        int max_rows = 0;
        int max_card_pairs = 0;
        int forced_copies = -1;
        double copy_s = 0.0;        // one expert to the card
        double cpu_expert_s = 0.0;  // the CPUs: per expert, and per pair on top
        double cpu_pair_s = 0.0;
        cuda::DeviceBuffer dev;
        uint16_t* x_f16 = nullptr;
        float* x_scale = nullptr;
        float* results = nullptr;
        uint16_t* act = nullptr;
        uint16_t* act_f16 = nullptr;
        float* act_scale = nullptr;
        kernels::moe::TileDesc* tiles = nullptr;
        int32_t* token = nullptr;
        int32_t* same = nullptr;  // 0, 1, 2, ...
        int32_t* where = nullptr;
        std::array<std::byte*, 2> bank{};
        std::array<cuda::Event, 2> bank_ready, bank_done;
        cuda::PinnedHost h_x, h_ids, h_tiles, h_token, h_where;
        cuda::MappedHost h_out;
        SpillSpanReport report{};
    };
    SpanState span;

    std::atomic<bool> batch_cancel{false};
    const ExpertBatch* batch_job = nullptr;  // under server_mu
    double batch_s = 0.0;

    void submit_batch(const ExpertBatch& b) {
        {
            std::lock_guard lk(server_mu);
            SEPPIA_CHECK(batch_job == nullptr && !window_active.load(std::memory_order_acquire), "SpillMoe: the CPU side is busy");
            batch_job = &b;
        }
        server_cv.notify_one();
    }
    void wait_batch() noexcept {
        std::unique_lock lk(server_mu);
        server_idle_cv.wait(lk, [&]() noexcept { return batch_job == nullptr; });
    }

    std::mutex server_mu;
    std::condition_variable server_cv;
    std::condition_variable server_idle_cv;
    bool server_in_window = false;
    std::atomic<bool> window_active{false};
    std::atomic<bool> stop_server{false};
    std::atomic<uint32_t> last_served_ticket{0};
    std::mutex err_mu;
    std::exception_ptr server_err;
    std::thread server_thread;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_cpu_misses{0};
    std::atomic<uint64_t> stat_promotions{0};
    std::atomic<float> miss_frac_ema{0.0f};

    PrefillState prefill;

    kernels::moe::MoeBell* bell_host() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.data());
    }
    kernels::moe::MoeBell* bell_dev() noexcept {
        return reinterpret_cast<kernels::moe::MoeBell*>(bell_mapped.device_ptr());
    }
    int32_t* ids_host_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.data()); }
    int32_t* ids_dev_ptr() noexcept { return reinterpret_cast<int32_t*>(ids_mapped.device_ptr()); }
    float* x_host_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.data()); }
    float* x_dev_ptr() noexcept { return reinterpret_cast<float*>(x_mapped.device_ptr()); }
    float* out_host_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.data()); }
    float* out_dev_ptr() noexcept { return reinterpret_cast<float*>(out_mapped.device_ptr()); }

    void check_server_error() {
        std::lock_guard lk(err_mu);
        if (server_err) {
            std::exception_ptr e = server_err;
            server_err = nullptr;
            std::rethrow_exception(e);
        }
    }

    void start_server_thread() {
        server_thread = std::thread([this]() noexcept { server_loop(); });
        copy_thread = std::thread([this]() noexcept { copy_loop(); });
    }

    std::vector<int> server_cpus;

    void server_loop() noexcept {
        if (!server_cpus.empty()) (void)os::pin_current_thread(server_cpus);
        auto* bell = bell_host();
        std::atomic_ref<uint32_t> ring_ticket(bell->ring_ticket);
        std::atomic_ref<uint32_t> done_ticket(bell->done_ticket);
        std::atomic_ref<uint32_t> abort_flag(bell->abort);
        uint32_t guess_seen = 0;
        int last_layer = -1;
        // Hands the card's guess to the waiting threads, unless its layer was served already.
        const auto take_guess = [&]() noexcept {
            auto* const guess = reinterpret_cast<kernels::moe::MoeGuess*>(guess_mapped.data());
            const uint32_t t = std::atomic_ref<uint32_t>(guess->ticket).load(std::memory_order_acquire);
            if (t == guess_seen) return;
            guess_seen = t;
            const int layer = static_cast<int>(t >> 8 & 0xFFu), rows = static_cast<int>(t & 0xFFu);
            if (layer == last_layer || static_cast<std::size_t>(layer) >= layers.size() || rows > kernels::moe::k_guess_rows) return;
            std::array<int32_t, kernels::moe::k_guess_rows * kernels::moe::k_guess_per_row> ids{};
            std::size_t n = 0;
            for (int k = 0; k < kernels::moe::k_guess_per_row; ++k) {
                for (int r = 0; r < rows; ++r) {
                    ids[n++] = std::atomic_ref<int32_t>(guess->ids[r * kernels::moe::k_guess_per_row + k]).load(std::memory_order_relaxed);
                }
            }
            const SpillMoeLayerDesc& d = layers[static_cast<std::size_t>(layer)].desc;
            pool->read_ahead(d.host_experts, d.shape, d.w13_stride_bytes, d.w2_stride_bytes, std::span<const int32_t>(ids.data(), n));
        };

        while (true) {
            pool->stop_reading_ahead();
            last_layer = -1;
            {
                std::unique_lock lk(server_mu);
                server_in_window = false;
                server_idle_cv.notify_all();
                server_cv.wait(lk, [&]() noexcept {
                    return stop_server.load(std::memory_order_acquire) || batch_job != nullptr ||
                           window_active.load(std::memory_order_acquire);
                });
                if (const ExpertBatch* const job = batch_job; job != nullptr) {
                    lk.unlock();
                    const auto t0 = std::chrono::steady_clock::now();
                    try {
                        pool->run_batch(*job);
                    } catch (...) {
                        std::lock_guard err_lk(err_mu);
                        if (!server_err) server_err = std::current_exception();
                    }
                    batch_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    lk.lock();
                    batch_job = nullptr;
                    continue;  // tells the waiting thread at the top
                }
                if (stop_server.load(std::memory_order_acquire)) break;
                server_in_window = true;
            }

            while (window_active.load(std::memory_order_acquire) &&
                   !stop_server.load(std::memory_order_acquire)) {
                if (abort_flag.load(std::memory_order_acquire) != 0u) {
                    os::cpu_relax();
                    continue;
                }
                const uint32_t ticket = ring_ticket.load(std::memory_order_acquire);
                const uint32_t prev = last_served_ticket.load(std::memory_order_relaxed);
                if (ticket == 0u || ticket == prev) {
                    if (guess_mapped) take_guess();
                    os::cpu_relax();
                    continue;
                }
                try {
                    const uint32_t meta = bell->meta;
                    const int layer = static_cast<int>((meta >> 8) & 0xFFu);
                    const int rows = static_cast<int>(meta >> 16);
                    SEPPIA_CHECK(layer >= 0 && static_cast<std::size_t>(layer) < layers.size(),
                                 "SpillMoe::server_loop: layer index out of range");
                    SEPPIA_CHECK(rows > 0 && rows <= cfg.max_decode_rows,
                                 "SpillMoe::server_loop: row count out of range");
                    const LayerRuntime& lr = layers[static_cast<std::size_t>(layer)];
                    last_layer = layer;
                    const std::size_t pairs =
                        static_cast<std::size_t>(rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
                    const int32_t* ids_h = ids_host_ptr();
                    uint64_t missed_pairs = 0;
                    for (std::size_t i = 0; i < pairs; ++i) {
                        if (ids_h[i] >= 0) ++missed_pairs;
                    }
                    pool->run_layer(
                        lr.desc.host_experts, lr.desc.shape, lr.desc.w13_stride_bytes,
                        lr.desc.w2_stride_bytes, rows, std::span<const int32_t>(ids_h, pairs),
                        std::span<const float>(x_host_ptr(), static_cast<std::size_t>(rows) *
                                                                 static_cast<std::size_t>(lr.desc.shape.hidden)),
                        std::span<float>(out_host_ptr(),
                                         pairs * static_cast<std::size_t>(lr.desc.shape.hidden)));
                    stat_cpu_misses.fetch_add(missed_pairs, std::memory_order_relaxed);
                    last_served_ticket.store(ticket, std::memory_order_relaxed);
                    done_ticket.store(ticket, std::memory_order_release);
                } catch (...) {
                    {
                        std::lock_guard lk(err_mu);
                        if (!server_err) server_err = std::current_exception();
                    }
                    abort_flag.store(1u, std::memory_order_release);
                    window_active.store(false, std::memory_order_release);
                    break;
                }
            }
        }
    }

    void upload_slot_tables_async(Stream stream) {
        const std::size_t slot = static_cast<std::size_t>(ring_cursor & (k_pinned_ring_slots - 1));
        if (ring_used[slot]) {
            cuda::sync_stage(ring_ev[slot]);
        }
        auto* dst = reinterpret_cast<int32_t*>(ring_tab_host[slot].data());
        for (LayerRuntime& lr : layers) {
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            std::memcpy(dst + lr.tab_offset, tab.data(), tab.size() * sizeof(int32_t));
            lr.lru.clear_dirty();
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tab_all.data(), dst, total_tab_elems * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        ring_ev[slot].record(stream);
        ring_used[slot] = true;
        ++ring_cursor;
    }

    void copy_expert_to_vram_async(const LayerRuntime& lr, int expert_id, int dst_slot,
                                   Stream stream) {
        const std::byte* src_w13 =
            static_cast<const std::byte*>(lr.desc.host_experts.w13) +
            static_cast<std::size_t>(expert_id) * lr.desc.w13_stride_bytes;
        const std::byte* src_w2 =
            static_cast<const std::byte*>(lr.desc.host_experts.w2) +
            static_cast<std::size_t>(expert_id) * lr.desc.w2_stride_bytes;
        std::byte* dst_w13 = static_cast<std::byte*>(lr.w13_heap.base()) +
                             static_cast<std::size_t>(dst_slot) * lr.desc.w13_stride_bytes;
        std::byte* dst_w2 = static_cast<std::byte*>(lr.w2_heap.base()) +
                            static_cast<std::size_t>(dst_slot) * lr.desc.w2_stride_bytes;
        if (lr.desc.is_host_unpinned && promo_stage_count > 0) {
            const std::size_t slot = static_cast<std::size_t>(
                promo_stage_cursor % static_cast<uint64_t>(promo_stage_count));
            if (promo_stage_used[slot]) {
                cuda::sync_stage(promo_stage_ev[slot]);
            }
            std::byte* stage_w13 = promo_stage_host[slot].data();
            std::byte* stage_w2 = stage_w13 + lr.desc.w13_stride_bytes;
            std::memcpy(stage_w13, src_w13, lr.desc.w13_stride_bytes);
            std::memcpy(stage_w2, src_w2, lr.desc.w2_stride_bytes);
            CUDA_CHECK(cudaMemcpyAsync(dst_w13, stage_w13, lr.desc.w13_stride_bytes,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_w2, stage_w2, lr.desc.w2_stride_bytes,
                                       cudaMemcpyHostToDevice, stream));
            promo_stage_ev[slot].record(stream);
            promo_stage_used[slot] = true;
            ++promo_stage_cursor;
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_w13, src_w13, lr.desc.w13_stride_bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dst_w2, src_w2, lr.desc.w2_stride_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }

    void copy_expert_in_pieces(const LayerRuntime& lr, const PromoClaim& c) {
        const auto copy = [&](const void* host, void* card, std::size_t stride) {
            const std::byte* const from = static_cast<const std::byte*>(host) + static_cast<std::size_t>(c.new_expert) * stride;
            std::byte* const to = static_cast<std::byte*>(card) + static_cast<std::size_t>(c.dst_slot) * stride;
            int turn = 0;
            for (std::size_t at = 0; at < stride; at += k_copy_piece, turn ^= 1) {
                const auto i = static_cast<std::size_t>(turn);
                const std::size_t n = std::min(k_copy_piece, stride - at);
                while (!copy_ev[i].is_ready()) std::this_thread::sleep_for(std::chrono::microseconds(5));
                const std::byte* src = from + at;
                if (lr.desc.is_host_unpinned) src = static_cast<const std::byte*>(std::memcpy(copy_stage[i].data(), src, n));
                CUDA_CHECK(cudaMemcpyAsync(to + at, src, n, cudaMemcpyHostToDevice, copy_stream.get()));
                copy_ev[i].record(copy_stream.get());
            }
            for (cuda::Event& ev : copy_ev) cuda::sync_stage(ev);
        };
        copy(lr.desc.host_experts.w13, lr.w13_heap.base(), lr.desc.w13_stride_bytes);
        copy(lr.desc.host_experts.w2, lr.w2_heap.base(), lr.desc.w2_stride_bytes);
    }

    void copy_loop() noexcept {
        cuda::NothrowDeviceGuard dev_guard(cfg.device_id);
        std::unique_lock lk(copy_mu);
        for (;;) {
            copy_cv.wait(lk, [&] { return stop_copier || !copy_orders.empty(); });
            if (stop_copier) return;
            const CopyOrder order = std::move(copy_orders.front());
            copy_orders.pop_front();
            lk.unlock();
            bool is_done = true;
            try {
                for (const PromoClaim& c : order.claims) copy_expert_in_pieces(layers[order.layer], c);
            } catch (...) {
                is_done = false;
                std::lock_guard err_lk(err_mu);
                if (!server_err) server_err = std::current_exception();
            }
            lk.lock();
            if (is_done) copied_layers.push_back(order.layer);
            waiting_copies -= static_cast<int>(order.claims.size());
            if (waiting_copies == 0) copy_idle_cv.notify_all();
        }
    }

    // Everybody else who uses the copy stream or changes the cache calls this first.
    void finish_copies() noexcept {
        std::unique_lock lk(copy_mu);
        copy_idle_cv.wait(lk, [&] { return waiting_copies == 0; });
    }

    // Copied experts take their places in the tables.
    void land_copies() {
        std::vector<std::size_t> done;
        {
            std::lock_guard lk(copy_mu);
            done.swap(copied_layers);
        }
        for (const std::size_t i : done) {
            LayerRuntime& lr = layers[i];
            for (const PromoClaim& c : lr.active_claims) {
                lr.lru.land_claim(c);
                stat_promotions.fetch_add(1, std::memory_order_relaxed);
            }
            lr.active_claims.clear();
            lr.promo_in_flight = false;
        }
    }

    void warm_experts_batch_async(const LayerRuntime& lr,
                                  std::span<const std::pair<int32_t, int>> list, Stream stream) {
        if (list.empty()) return;
        if (!lr.desc.is_host_unpinned || lr.desc.w13_file == nullptr ||
            lr.desc.w2_file == nullptr || promo_stage_count <= 0) {
            for (const auto& [eid, dst_slot] : list) {
                copy_expert_to_vram_async(lr, eid, dst_slot, stream);
            }
            return;
        }
        const std::size_t w13_bytes = lr.desc.w13_stride_bytes;
        const std::size_t w2_bytes = lr.desc.w2_stride_bytes;
        const std::size_t batch_cap = static_cast<std::size_t>(std::max(1, promo_stage_count / 2));
        const auto stage_n = static_cast<uint64_t>(promo_stage_count);

        struct Item {
            std::size_t w13_off = 0;
            std::size_t w2_off = 0;
            std::size_t slot = 0;
            int dst_slot = 0;
        };
        std::vector<Item> batch;
        batch.reserve(batch_cap);

        for (std::size_t base = 0; base < list.size();) {
            batch.clear();
            while (base < list.size() && batch.size() < batch_cap) {
                const auto [eid, dst_slot] = list[base++];
                const std::byte* src_w13 =
                    static_cast<const std::byte*>(lr.desc.host_experts.w13) +
                    static_cast<std::size_t>(eid) * w13_bytes;
                const std::byte* src_w2 =
                    static_cast<const std::byte*>(lr.desc.host_experts.w2) +
                    static_cast<std::size_t>(eid) * w2_bytes;
                const auto off13 = lr.desc.w13_file->offset_of(src_w13, w13_bytes);
                const auto off2 = lr.desc.w2_file->offset_of(src_w2, w2_bytes);
                if (!off13.has_value() || !off2.has_value()) {
                    copy_expert_to_vram_async(lr, eid, dst_slot, stream);
                    continue;
                }
                const std::size_t slot = static_cast<std::size_t>(promo_stage_cursor % stage_n);
                ++promo_stage_cursor;
                if (promo_stage_used[slot]) {
                    cuda::sync_stage(promo_stage_ev[slot]);
                }
                batch.push_back(Item{*off13, *off2, slot, dst_slot});
            }
            if (batch.empty()) continue;

            const int n_threads = std::min(k_prefill_io_threads, static_cast<int>(batch.size()));
            if (n_threads <= 1) {
                const Item& it = batch[0];
                std::byte* stage_w13 = promo_stage_host[it.slot].data();
                lr.desc.w13_file->read_cached(it.w13_off, stage_w13, w13_bytes);
                lr.desc.w2_file->read_cached(it.w2_off, stage_w13 + w13_bytes, w2_bytes);
            } else {
                std::mutex err_m;
                std::exception_ptr read_err = nullptr;
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(n_threads));
                struct JoinGuard {
                    std::vector<std::thread>& threads;
                    ~JoinGuard() noexcept {
                        for (std::thread& th : threads) {
                            if (th.joinable()) th.join();
                        }
                    }
                } join_guard{workers};
                for (int t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&, t]() {
                        try {
                            for (std::size_t i = static_cast<std::size_t>(t); i < batch.size();
                                 i += static_cast<std::size_t>(n_threads)) {
                                const Item& it = batch[i];
                                std::byte* stage_w13 = promo_stage_host[it.slot].data();
                                lr.desc.w13_file->read_cached(it.w13_off, stage_w13, w13_bytes);
                                lr.desc.w2_file->read_cached(it.w2_off, stage_w13 + w13_bytes,
                                                             w2_bytes);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_m);
                            if (!read_err) read_err = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (read_err) std::rethrow_exception(read_err);
            }

            for (const Item& it : batch) {
                std::byte* stage_w13 = promo_stage_host[it.slot].data();
                std::byte* dst_w13 = static_cast<std::byte*>(lr.w13_heap.base()) +
                                     static_cast<std::size_t>(it.dst_slot) * w13_bytes;
                std::byte* dst_w2 = static_cast<std::byte*>(lr.w2_heap.base()) +
                                    static_cast<std::size_t>(it.dst_slot) * w2_bytes;
                CUDA_CHECK(cudaMemcpyAsync(dst_w13, stage_w13, w13_bytes, cudaMemcpyHostToDevice,
                                           stream));
                CUDA_CHECK(cudaMemcpyAsync(dst_w2, stage_w13 + w13_bytes, w2_bytes,
                                           cudaMemcpyHostToDevice, stream));
                promo_stage_ev[it.slot].record(stream);
                promo_stage_used[it.slot] = true;
            }
        }
    }

    void wait_server_idle() noexcept {
        std::unique_lock lk(server_mu);
        server_idle_cv.wait(lk, [&]() noexcept { return !server_in_window; });
    }

    static void clear_layer_claims(LayerRuntime& lr) noexcept {
        lr.lru.cancel_in_flight();
        lr.promo_in_flight = false;
        lr.queued_claims.clear();
        lr.active_claims.clear();
    }

    std::size_t current_off_gpu_bytes() const noexcept {
        std::size_t total = 0;
        for (const LayerRuntime& lr : layers) {
            if (lr.desc.is_drafter_layer) continue;
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            std::size_t off_n = 0;
            for (int32_t s : tab) {
                if (s < 0) ++off_n;
            }
            total += off_n * (lr.desc.w13_stride_bytes + lr.desc.w2_stride_bytes);
        }
        return total;
    }

    int layer_wave_count(int layer_idx) const noexcept {
        if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= prefill.off_experts.size()) {
            return 1;
        }
        const auto off_n = prefill.off_experts[static_cast<std::size_t>(layer_idx)].size();
        if (off_n == 0u) return 1;
        return checked::narrow<int>(
            math::ceil_div(off_n, static_cast<std::size_t>(k_spill_prefill_stage_wave_slots)));
    }

    int find_first_non_drafter_layer(int start_layer) const noexcept {
        for (int l = std::max(0, start_layer); l < static_cast<int>(layers.size()); ++l) {
            if (!layers[static_cast<std::size_t>(l)].desc.is_drafter_layer) return l;
        }
        return -1;
    }

    // Where a pass over the layers is: a layer handles its pieces of the prompt one after another, every second one with the
    // waves backwards, so that the waves still in the banks come first.
    struct WaveStep {
        int layer = -1, piece = 0, step = 0;
    };

    int wave_at(const WaveStep& at) const noexcept {
        return (at.piece & 1) != 0 ? layer_wave_count(at.layer) - 1 - at.step : at.step;
    }

    WaveStep step_of(int layer_idx, int wave_idx) const noexcept {
        const int piece = layer_idx == prefill.active_layer ? prefill.piece : 0;
        return {layer_idx, piece, (piece & 1) != 0 ? layer_wave_count(layer_idx) - 1 - wave_idx : wave_idx};
    }

    WaveStep next_step(const WaveStep& at) const noexcept {
        if (at.step + 1 < layer_wave_count(at.layer)) return {at.layer, at.piece, at.step + 1};
        if (at.piece + 1 < prefill.pieces) return {at.layer, at.piece + 1, 0};
        return {find_first_non_drafter_layer(at.layer + 1), 0, 0};
    }

    bool copy_file_run_pinned(const os::MappedFile& file, const std::byte* src_ptr,
                              std::byte* dst_dev, std::size_t total_bytes) {
        if (total_bytes == 0) return true;
        const auto base_off = file.offset_of(src_ptr, total_bytes);
        if (!base_off.has_value()) return false;
        const std::size_t stage_cap =
            std::min(prefill.io_stage_pin[0].bytes(), prefill.io_stage_pin[1].bytes());
        if (stage_cap == 0) return false;
        for (std::size_t off = 0; off < total_bytes;) {
            const std::size_t chunk = std::min(stage_cap, total_bytes - off);
            const int slot = prefill.io_stage_cursor;
            prefill.io_stage_cursor ^= 1;
            if (prefill.io_stage_in_flight[slot]) {
                cuda::sync_stage(prefill.io_stage_ev[slot]);
                prefill.io_stage_in_flight[slot] = false;
            }
            auto* const host_dst = static_cast<std::byte*>(prefill.io_stage_pin[slot].data());
            const std::size_t file_off = *base_off + off;
            const int n_threads = (chunk >= (std::size_t{4} << 20)) ? k_prefill_io_threads : 1;
            if (n_threads <= 1) {
                file.read_cached(file_off, host_dst, chunk);
            } else {
                std::mutex err_m;
                std::exception_ptr read_err = nullptr;
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(n_threads));
                struct JoinGuard {
                    std::vector<std::thread>& ts;
                    ~JoinGuard() noexcept {
                        for (std::thread& th : ts) {
                            if (th.joinable()) th.join();
                        }
                    }
                } join_guard{workers};
                for (int t = 0; t < n_threads; ++t) {
                    const std::size_t beg =
                        (chunk * static_cast<std::size_t>(t)) / static_cast<std::size_t>(n_threads);
                    const std::size_t end = (chunk * static_cast<std::size_t>(t + 1)) /
                                            static_cast<std::size_t>(n_threads);
                    workers.emplace_back([&, beg, end]() noexcept {
                        try {
                            file.read_cached(file_off + beg, host_dst + beg, end - beg);
                        } catch (...) {
                            std::lock_guard lk(err_m);
                            if (!read_err) read_err = std::current_exception();
                        }
                    });
                }
                for (std::thread& th : workers) {
                    if (th.joinable()) th.join();
                }
                if (read_err) std::rethrow_exception(read_err);
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_dev + off, host_dst, chunk, cudaMemcpyHostToDevice,
                                       copy_stream.get()));
            prefill.io_stage_ev[slot].record(copy_stream.get());
            prefill.io_stage_in_flight[slot] = true;
            off += chunk;
        }
        return true;
    }

    void prefetch_prefill_bank(int bank, int layer_idx, int wave_idx) {
        const LayerRuntime& lr = layers[static_cast<std::size_t>(layer_idx)];
        const auto& off = prefill.off_experts[static_cast<std::size_t>(layer_idx)];
        const std::size_t start =
            static_cast<std::size_t>(wave_idx) * k_spill_prefill_stage_wave_slots;
        const std::size_t count =
            start < off.size()
                ? std::min<std::size_t>(k_spill_prefill_stage_wave_slots, off.size() - start)
                : std::size_t{0};
        const std::span<const int32_t> slice(off.data() + start, count);
        SEPPIA_CHECK(slice.size() * lr.desc.w13_stride_bytes <= prefill.w13_buf[bank].bytes() &&
                         slice.size() * lr.desc.w2_stride_bytes <= prefill.w2_buf[bank].bytes(),
                     "SpillMoe::prefetch_prefill_bank: stage bank overflow");
        auto* dst_w13 = static_cast<std::byte*>(prefill.w13_buf[bank].data());
        auto* dst_w2 = static_cast<std::byte*>(prefill.w2_buf[bank].data());
        const auto* src_w13 = static_cast<const std::byte*>(lr.desc.host_experts.w13);
        const auto* src_w2 = static_cast<const std::byte*>(lr.desc.host_experts.w2);
        bool used_file_stage = false;
        if (lr.desc.is_host_unpinned && lr.desc.w13_file != nullptr && lr.desc.w2_file != nullptr &&
            prefill.io_stage_pin[0] && prefill.io_stage_pin[1]) {
            used_file_stage = true;
            for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                if (!used_file_stage) return;
                if (!copy_file_run_pinned(*lr.desc.w13_file,
                                          src_w13 + run.src_offset * lr.desc.w13_stride_bytes,
                                          dst_w13 + run.dst_offset * lr.desc.w13_stride_bytes,
                                          run.count * lr.desc.w13_stride_bytes) ||
                    !copy_file_run_pinned(*lr.desc.w2_file,
                                          src_w2 + run.src_offset * lr.desc.w2_stride_bytes,
                                          dst_w2 + run.dst_offset * lr.desc.w2_stride_bytes,
                                          run.count * lr.desc.w2_stride_bytes)) {
                    used_file_stage = false;
                }
            });
        }
#if CUDART_VERSION >= 12080
        bool used_batch = used_file_stage;
        if (!used_batch && prefill.batch_copy_ok) {
            prefill.batch_dst.clear();
            prefill.batch_src.clear();
            prefill.batch_len.clear();
            for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                prefill.batch_dst.push_back(dst_w13 + run.dst_offset * lr.desc.w13_stride_bytes);
                prefill.batch_src.push_back(src_w13 + run.src_offset * lr.desc.w13_stride_bytes);
                prefill.batch_len.push_back(run.count * lr.desc.w13_stride_bytes);
                prefill.batch_dst.push_back(dst_w2 + run.dst_offset * lr.desc.w2_stride_bytes);
                prefill.batch_src.push_back(src_w2 + run.src_offset * lr.desc.w2_stride_bytes);
                prefill.batch_len.push_back(run.count * lr.desc.w2_stride_bytes);
            });
            if (!prefill.batch_dst.empty()) {
                cudaMemcpyAttributes attr{};
                attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
                std::size_t attr_idx = 0;
#if CUDART_VERSION >= 13000
                const cudaError_t berr = cudaMemcpyBatchAsync(
                    prefill.batch_dst.data(), prefill.batch_src.data(), prefill.batch_len.data(),
                    prefill.batch_dst.size(), &attr, &attr_idx, 1u, copy_stream.get());
#else
                std::size_t fail_idx = 0;
                const cudaError_t berr = cudaMemcpyBatchAsync(
                    prefill.batch_dst.data(), prefill.batch_src.data(), prefill.batch_len.data(),
                    prefill.batch_dst.size(), &attr, &attr_idx, 1u, &fail_idx, copy_stream.get());
#endif
                if (berr == cudaSuccess) {
                    used_batch = true;
                } else {
                    (void)cudaGetLastError();
                    prefill.batch_copy_ok = false;
                    perf::state().note("spill_batch_copy_fallback",
                                       "cudaMemcpyBatchAsync rejected; falling back to per-run H2D");
                }
            } else {
                used_batch = true;
            }
        }
        if (!used_batch)
#else
        if (!used_file_stage)
#endif
        {
            for_each_contiguous_run(slice, [&](const ContiguousRun& run) {
                CUDA_CHECK(cudaMemcpyAsync(dst_w13 + run.dst_offset * lr.desc.w13_stride_bytes,
                                           src_w13 + run.src_offset * lr.desc.w13_stride_bytes,
                                           run.count * lr.desc.w13_stride_bytes,
                                           cudaMemcpyHostToDevice, copy_stream.get()));
                CUDA_CHECK(cudaMemcpyAsync(dst_w2 + run.dst_offset * lr.desc.w2_stride_bytes,
                                           src_w2 + run.src_offset * lr.desc.w2_stride_bytes,
                                           run.count * lr.desc.w2_stride_bytes,
                                           cudaMemcpyHostToDevice, copy_stream.get()));
            });
        }
        prefill.ready_ev[bank].record(copy_stream.get());
        prefill.bank_layer[bank] = layer_idx;
        prefill.bank_wave[bank] = wave_idx;
        prefill.bank_used[bank] = true;
        prefill.bank_done_recorded[bank] = false;
    }

    void schedule_prefetch_into(int bank, int target_layer, int target_wave,
                                Stream compute_stream) {
        if (prefill.bank_layer[bank] == target_layer && prefill.bank_wave[bank] == target_wave) {
            return;
        }
        if (prefill.bank_used[bank]) {
            if (!prefill.bank_done_recorded[bank] && compute_stream != nullptr) {
                prefill.done_ev[bank].record(compute_stream);
            }
            if (prefill.bank_done_recorded[bank] || compute_stream != nullptr) {
                prefill.done_ev[bank].wait(copy_stream.get());
            }
            prefill.bank_done_recorded[bank] = false;
        }
        prefetch_prefill_bank(bank, target_layer, target_wave);
    }

    int bank_of(int layer_idx, int wave_idx) const noexcept {
        for (int b = 0; b < cfg.prefill_banks; ++b) {
            if (prefill.bank_layer[b] == layer_idx && prefill.bank_wave[b] == wave_idx) return b;
        }
        return -1;
    }

    // Copies the waves needed from `at` on, one per bank, in the order they are needed. A bank whose wave is not among them is
    // free: the copy waits until the card has finished with it.
    void prefetch_waves(WaveStep at, Stream compute_stream) {
        std::array<std::pair<int, int>, k_max_prefill_banks> want{};
        std::array<bool, k_max_prefill_banks> keep{};
        int n = 0;
        for (; n < cfg.prefill_banks && at.layer >= 0; at = next_step(at)) {
            const std::pair<int, int> w{at.layer, wave_at(at)};
            if (std::find(want.begin(), want.begin() + n, w) != want.begin() + n) continue;
            want[n++] = w;
            if (const int b = bank_of(w.first, w.second); b >= 0) keep[b] = true;
        }
        for (int i = 0, b = 0; i < n; ++i) {
            if (bank_of(want[i].first, want[i].second) >= 0) continue;
            while (keep[b]) ++b;
            keep[b] = true;
            schedule_prefetch_into(b, want[i].first, want[i].second, compute_stream);
        }
    }

    kernels::Expert prepare_prefill_wave(int layer_idx, int wave_idx, Stream compute_stream) {
        cuda::DeviceGuard dev_guard(cfg.device_id);
        prefill.stream = compute_stream;
        if (bank_of(layer_idx, wave_idx) < 0) prefetch_waves(step_of(layer_idx, wave_idx), compute_stream);
        const int bank = bank_of(layer_idx, wave_idx);

        prefill.ready_ev[bank].wait(compute_stream);
        const auto& lr = layers[static_cast<std::size_t>(layer_idx)];
        kernels::Expert staged = lr.desc.host_experts;
        staged.w13 = prefill.w13_buf[bank].data();
        staged.w2 = prefill.w2_buf[bank].data();
        return staged;
    }

    void finish_prefill_wave(int layer_idx, int wave_idx, Stream compute_stream) {
        cuda::DeviceGuard dev_guard(cfg.device_id);
        prefill.stream = compute_stream;
        const int bank = bank_of(layer_idx, wave_idx);
        if (bank < 0) return;
        if (compute_stream != nullptr) {
            prefill.done_ev[bank].record(compute_stream);
            prefill.bank_done_recorded[bank] = true;
        }
        prefetch_waves(next_step(step_of(layer_idx, wave_idx)), compute_stream);
    }

    std::size_t current_mapped_bytes() const noexcept {
        std::size_t total = 0;
        for (const LayerRuntime& lr : layers) {
            total += sum_mapped_bytes(lr.w13_heap, lr.w2_heap);
        }
        return total;
    }

    void end_prefill(SpillMoe* owner = nullptr) noexcept {
        if (!prefill.active) return;
        if (!owner) {
            cuda::NothrowDeviceGuard dev_guard(cfg.device_id);
            if (prefill.stream != nullptr) cuda::drain_teardown(prefill.stream);
            cuda::drain_teardown(copy_stream.get());
            prefill.pe128_tokens.assign(layers.size(), 0);
            prefill.pe128_cursor.assign(layers.size(), 0);
            prefill.off_experts.clear();
            prefill.bank_layer.fill(-1);
            prefill.bank_wave.fill(-1);
            prefill.bank_done_recorded.fill(false);
            prefill.io_stage_in_flight.fill(false);
            prefill.io_stage_pin = {};
            prefill.active_layer = -1;
            prefill.active = false;
            prefill.stream = nullptr;
            return;
        }
        try {
            cuda::DeviceGuard dev_guard(cfg.device_id);
            cuda::sync_setup(prefill.stream);
            cuda::sync_setup(copy_stream.get());

            bool has_pe128 = false;
            for (int tok : prefill.pe128_tokens) {
                if (tok > 0) {
                    has_pe128 = true;
                    break;
                }
            }
            std::vector<int32_t> pe128_all;
            if (has_pe128 && prefill.pe128_dev.data() != nullptr && prefill.pe128_total_elems > 0) {
                pe128_all.resize(prefill.pe128_total_elems);
                CUDA_CHECK(cudaMemcpyAsync(pe128_all.data(), prefill.pe128_dev.data(),
                                           prefill.pe128_total_elems * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, copy_stream.get()));
                cuda::sync_download(copy_stream.get());
            }
            if (!prefill.restore_slots.empty()) {
                owner->restore_slots(prefill.restore_slots, prefill.stream, nullptr);
            }

            bool any_sync_warm = false;
            bool any_tab_dirty = false;

            std::vector<float> scores;
            std::vector<int32_t> linear_ids;
            std::vector<int> expert_rank;

            for (std::size_t i = 0; i < layers.size(); ++i) {
                const int tok = prefill.pe128_tokens[i];
                if (tok <= 0 || pe128_all.empty()) continue;
                LayerRuntime& lr = layers[i];
                if (lr.live_slots <= 0) continue;
                const int32_t* ids_ptr = pe128_all.data() + prefill.pe128_offsets[i];
                const std::size_t top_k = static_cast<std::size_t>(lr.desc.shape.top_k);
                const std::size_t cnt = static_cast<std::size_t>(tok) * top_k;
                std::span<const int32_t> ids_span(ids_ptr, cnt);
                const int cursor =
                    i < prefill.pe128_cursor.size() ? prefill.pe128_cursor[i] : 0;
                if (tok == k_pe128_tail_tokens && cursor > 0 && cursor < k_pe128_tail_tokens) {
                    linear_ids.resize(cnt);
                    const std::size_t first_toks =
                        static_cast<std::size_t>(k_pe128_tail_tokens - cursor);
                    const std::size_t second_toks = static_cast<std::size_t>(cursor);
                    std::memcpy(linear_ids.data(),
                                ids_ptr + static_cast<std::size_t>(cursor) * top_k,
                                first_toks * top_k * sizeof(int32_t));
                    std::memcpy(linear_ids.data() + first_toks * top_k, ids_ptr,
                                second_toks * top_k * sizeof(int32_t));
                    ids_span = linear_ids;
                }
                compute_pe128_scores(lr.desc.shape.experts, tok, lr.desc.shape.top_k, ids_span,
                                     scores);
                const std::vector<int32_t> ranked = rank_experts_pe128(scores, lr.live_slots);
                if (ranked.empty()) continue;

                const int live = lr.live_slots;
                const int experts = lr.desc.shape.experts;
                expert_rank.assign(static_cast<std::size_t>(experts), experts);
                for (std::size_t r = 0; r < ranked.size(); ++r) {
                    const int32_t eid = ranked[r];
                    if (eid >= 0 && eid < experts) {
                        expert_rank[static_cast<std::size_t>(eid)] = static_cast<int>(r);
                    }
                }

                const int warm_budget = std::max(std::min(live, lr.desc.shape.top_k),
                                                 live - live / 6);
                const int sync_limit = std::min(warm_budget, static_cast<int>(ranked.size()));
                std::vector<std::pair<int32_t, int>> warm_list;
                warm_list.reserve(static_cast<std::size_t>(live));
                for (int r = 0; r < sync_limit; ++r) {
                    const int32_t eid = ranked[static_cast<std::size_t>(r)];
                    if (eid < 0 || eid >= experts) continue;
                    if (lr.lru.expert_to_slot()[static_cast<std::size_t>(eid)] >= 0) continue;
                    int target_slot = -1;
                    int worst_rank = -1;
                    for (int slot = 0; slot < live; ++slot) {
                        const int32_t cur_e = lr.lru.slot_to_expert(slot);
                        if (cur_e < 0) {
                            target_slot = slot;
                            break;
                        }
                        const int cur_rank = expert_rank[static_cast<std::size_t>(cur_e)];
                        if (cur_rank >= sync_limit && cur_rank > worst_rank) {
                            worst_rank = cur_rank;
                            target_slot = slot;
                        }
                    }
                    if (target_slot < 0) break;
                    lr.lru.warm_slot(target_slot, eid);
                    warm_list.emplace_back(eid, target_slot);
                    any_sync_warm = true;
                    any_tab_dirty = true;
                }
                std::sort(warm_list.begin(), warm_list.end(),
                          [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
                warm_experts_batch_async(lr, warm_list, copy_stream.get());
            }

            for (LayerRuntime& lr : layers) {
                const int live = lr.live_slots;
                const int experts = lr.desc.shape.experts;
                std::vector<std::pair<int32_t, int>> fill_list;
                int fallback_eid = 0;
                for (int slot = 0; slot < live; ++slot) {
                    if (lr.lru.slot_to_expert(slot) >= 0) continue;
                    while (fallback_eid < experts &&
                           lr.lru.expert_to_slot()[static_cast<std::size_t>(fallback_eid)] >= 0) {
                        ++fallback_eid;
                    }
                    if (fallback_eid >= experts) break;
                    lr.lru.warm_slot(slot, fallback_eid);
                    fill_list.emplace_back(fallback_eid, slot);
                    ++fallback_eid;
                    any_sync_warm = true;
                    any_tab_dirty = true;
                }
                warm_experts_batch_async(lr, fill_list, copy_stream.get());
            }

            if (any_sync_warm) {
                cuda::sync_setup(copy_stream.get());
            }
            if ((any_sync_warm || any_tab_dirty) && prefill.stream != nullptr) {
                upload_slot_tables_async(prefill.stream);
            }
            for (const LayerRuntime& lr : layers) {
                if (!lr.desc.is_host_unpinned) continue;
                const auto drop_expert = [&](const os::MappedFile* file, const void* base_ptr,
                                             std::size_t stride, int32_t eid) {
                    if (file == nullptr || base_ptr == nullptr || eid < 0) return;
                    file->advise_dontneed_range(
                        static_cast<const std::byte*>(base_ptr) +
                            static_cast<std::size_t>(eid) * stride,
                        stride);
                };
                for (int slot = 0; slot < lr.live_slots; ++slot) {
                    const int32_t eid = lr.lru.slot_to_expert(slot);
                    if (eid < 0) continue;
                    drop_expert(lr.desc.w13_file, lr.desc.host_experts.w13,
                                lr.desc.w13_stride_bytes, eid);
                    drop_expert(lr.desc.w2_file, lr.desc.host_experts.w2,
                                lr.desc.w2_stride_bytes, eid);
                }
                if (!lr.desc.is_drafter_layer || lr.live_slots >= lr.desc.shape.experts) {
                    continue;
                }
                const auto advise_tail = [&](const os::MappedFile* file, const void* base_ptr,
                                             std::size_t stride) {
                    if (file == nullptr || base_ptr == nullptr) return;
                    const auto* tail_ptr = static_cast<const std::byte*>(base_ptr) +
                                           static_cast<std::size_t>(lr.live_slots) * stride;
                    const std::size_t tail_bytes =
                        static_cast<std::size_t>(lr.desc.shape.experts - lr.live_slots) * stride;
                    const auto off = file->offset_of(tail_ptr, tail_bytes);
                    if (off.has_value()) file->advise_willneed(*off, tail_bytes);
                };
                advise_tail(lr.desc.w13_file, lr.desc.host_experts.w13, lr.desc.w13_stride_bytes);
                advise_tail(lr.desc.w2_file, lr.desc.host_experts.w2, lr.desc.w2_stride_bytes);
            }
        } catch (...) {
            std::lock_guard lock(err_mu);
            if (!server_err) server_err = std::current_exception();
        }
        prefill.restore_slots.clear();
        prefill.pe128_tokens.assign(layers.size(), 0);
        prefill.pe128_cursor.assign(layers.size(), 0);
        prefill.off_experts.clear();
        prefill.bank_layer.fill(-1);
        prefill.bank_wave.fill(-1);
        prefill.bank_done_recorded.fill(false);
        prefill.io_stage_in_flight.fill(false);
        prefill.io_stage_pin = {};
        prefill.active_layer = -1;
        prefill.active = false;
        prefill.stream = nullptr;
    }

    void teardown() noexcept {
        end_prefill();
        if (bell_mapped) {
            std::atomic_ref<uint32_t> abort_flag(bell_host()->abort);
            abort_flag.store(1u, std::memory_order_release);
        }
        window_active.store(false, std::memory_order_release);
        stop_server.store(true, std::memory_order_release);
        {
            std::lock_guard lk(server_mu);
        }
        server_cv.notify_all();
        if (server_thread.joinable()) server_thread.join();
        {
            std::lock_guard lk(copy_mu);
            stop_copier = true;
        }
        copy_cv.notify_all();
        if (copy_thread.joinable()) copy_thread.join();

        if (copy_stream) cuda::drain_teardown(copy_stream.get());
        if (bound_compute_stream != nullptr) cuda::drain_teardown(bound_compute_stream);
        cfg.host_owners.clear();
    }
};

SpillMoe::PrefillGuard::~PrefillGuard() noexcept {
    if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
        owner_->impl_->end_prefill(owner_);
    }
}

SpillMoe::PrefillGuard::PrefillGuard(PrefillGuard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      is_staged_(std::exchange(other.is_staged_, false)),
      span_plan_(std::exchange(other.span_plan_, PrefillSpanPlan{})) {}

SpillMoe::PrefillGuard& SpillMoe::PrefillGuard::operator=(PrefillGuard&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr && owner_->impl_ != nullptr && is_staged_) {
            owner_->impl_->end_prefill(owner_);
        }
        owner_ = std::exchange(other.owner_, nullptr);
        stream_ = std::exchange(other.stream_, nullptr);
        is_staged_ = std::exchange(other.is_staged_, false);
        span_plan_ = std::exchange(other.span_plan_, PrefillSpanPlan{});
    }
    return *this;
}

kernels::Expert SpillMoe::prepare_prefill_wave_cb(void* ctx, int wave_idx, Stream stream) {
    SEPPIA_CHECK(ctx != nullptr, "SpillMoe::prepare_prefill_wave_cb: null context");
    auto* self = static_cast<SpillMoe*>(ctx);
    SEPPIA_CHECK(self->impl_ != nullptr && self->impl_->prefill.active &&
                     self->impl_->prefill.active_layer >= 0,
                 "SpillMoe::prepare_prefill_wave_cb: prefill not active");
    return self->impl_->prepare_prefill_wave(self->impl_->prefill.active_layer, wave_idx, stream);
}

void SpillMoe::finish_prefill_wave_cb(void* ctx, int wave_idx, Stream stream) {
    SEPPIA_CHECK(ctx != nullptr, "SpillMoe::finish_prefill_wave_cb: null context");
    auto* self = static_cast<SpillMoe*>(ctx);
    SEPPIA_CHECK(self->impl_ != nullptr && self->impl_->prefill.active &&
                     self->impl_->prefill.active_layer >= 0,
                 "SpillMoe::finish_prefill_wave_cb: prefill not active");
    self->impl_->finish_prefill_wave(self->impl_->prefill.active_layer, wave_idx, stream);
}

kernels::PrefillMissStage SpillMoe::PrefillGuard::stage_layer(int layer_index,
                                                              Stream compute_stream) {
    SEPPIA_CHECK(is_staged_ && owner_ != nullptr && owner_->impl_ != nullptr,
                 "SpillMoe::PrefillGuard::stage_layer: guard is not staged");
    auto& impl = *owner_->impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::PrefillGuard::stage_layer: layer_index out of range");
    impl.prefill.piece = layer_index == impl.prefill.active_layer ? impl.prefill.piece + 1 : 0;
    impl.prefill.active_layer = layer_index;

    const auto& lr = impl.layers[static_cast<std::size_t>(layer_index)];
    const int waves = impl.layer_wave_count(layer_index);
    kernels::PrefillMissStage st{};
    if (waves == 1) {
        st.staged_experts = impl.prepare_prefill_wave(layer_index, 0, compute_stream);
    } else {
        st.staged_experts = lr.desc.host_experts;
        st.is_reversed = (impl.prefill.piece & 1) != 0;
        const int bank = std::max(0, impl.bank_of(layer_index, st.is_reversed ? waves - 1 : 0));
        st.staged_experts.w13 = impl.prefill.w13_buf[bank].data();
        st.staged_experts.w2 = impl.prefill.w2_buf[bank].data();
    }
    st.slot_table_dev =
        static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    st.miss_slot_map_dev =
        static_cast<const int32_t*>(impl.prefill.miss_map_all_dev.data()) + lr.tab_offset;
    st.wave_slots = k_spill_prefill_stage_wave_slots;
    st.wave_count = waves;
    st.wave_ctx = owner_;
    st.prepare_wave = &SpillMoe::prepare_prefill_wave_cb;
    st.finish_wave = &SpillMoe::finish_prefill_wave_cb;
    return st;
}

void SpillMoe::PrefillGuard::prefetch_pass_start(int pieces, Stream compute_stream) {
    if (!is_staged_ || owner_ == nullptr || owner_->impl_ == nullptr) return;
    auto& impl = *owner_->impl_;
    if (impl.layers.empty()) return;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    impl.prefill.stream = compute_stream;
    impl.prefill.pieces = std::max(1, pieces);
    impl.prefill.active_layer = -1;

    const int first_layer = impl.find_first_non_drafter_layer(0);
    if (first_layer < 0) return;
    impl.prefetch_waves({first_layer, 0, 0}, compute_stream);
}

void SpillMoe::PrefillGuard::record_pe128(int layer_index, int tokens, const int32_t* ids_dev,
                                          Stream compute_stream) {
    if (!is_staged_ || owner_ == nullptr || owner_->impl_ == nullptr || ids_dev == nullptr ||
        tokens <= 0) {
        return;
    }
    auto& impl = *owner_->impl_;
    if (layer_index < 0 || static_cast<std::size_t>(layer_index) >= impl.layers.size()) return;
    const auto li = static_cast<std::size_t>(layer_index);
    if (impl.prefill.pe128_dev.data() == nullptr) return;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    impl.prefill.stream = compute_stream;

    const auto& lr = impl.layers[li];
    const int take = std::min(tokens, k_pe128_tail_tokens);
    const std::size_t top_k = static_cast<std::size_t>(lr.desc.shape.top_k);
    const int32_t* src = ids_dev + static_cast<std::size_t>(tokens - take) * top_k;
    auto* dst = static_cast<int32_t*>(impl.prefill.pe128_dev.data()) + impl.prefill.pe128_offsets[li];
    if (take >= k_pe128_tail_tokens) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                   static_cast<std::size_t>(k_pe128_tail_tokens) * top_k *
                                       sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, compute_stream));
        impl.prefill.pe128_cursor[li] = 0;
        impl.prefill.pe128_tokens[li] = k_pe128_tail_tokens;
        return;
    }
    const int cur = impl.prefill.pe128_cursor[li];
    const int first = std::min(take, k_pe128_tail_tokens - cur);
    CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<std::size_t>(cur) * top_k, src,
                               static_cast<std::size_t>(first) * top_k * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, compute_stream));
    const int second = take - first;
    if (second > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src + static_cast<std::size_t>(first) * top_k,
                                   static_cast<std::size_t>(second) * top_k * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, compute_stream));
    }
    impl.prefill.pe128_cursor[li] = (cur + take) % k_pe128_tail_tokens;
    impl.prefill.pe128_tokens[li] =
        std::min(k_pe128_tail_tokens, impl.prefill.pe128_tokens[li] + take);
}

SpillMoe::SpillMoe() noexcept = default;

SpillMoe::~SpillMoe() noexcept {
    if (impl_ != nullptr) impl_->teardown();
}

namespace {

int cpu_node_of_card(int device_id) noexcept {  // -1: not known
    std::array<char, 32> bus{};
    if (cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), device_id) == cudaSuccess) return os::pci_device_numa_node(bus.data());
    (void)cudaGetLastError();
    return -1;
}

}  // namespace

std::optional<ExpertPoolPlan> split_pool_near_card(const NodeRows& split, int device_id) {
    if (split.parts() < 2) return std::nullopt;
    const auto it = std::ranges::find(split.nodes, cpu_node_of_card(device_id));
    const int part = it == split.nodes.end() ? 0 : static_cast<int>(it - split.nodes.begin());
    return plan_split_expert_pool(split.cpus, split.end, part);
}

std::unique_ptr<SpillMoe> SpillMoe::create(const SpillMoeConfig& cfg, const gpu::Facts& facts,
                                           Stream setup_stream, cuda::VmmReservoir* reservoir) {
    SEPPIA_CHECK(!cfg.layers.empty() && cfg.layers.size() <= 255u,
                 "SpillMoe::create: layer count must be in [1, 255]");
    SEPPIA_CHECK(cfg.max_decode_rows > 0 && cfg.max_decode_rows <= k_spill_max_decode_rows,
                 "SpillMoe::create: max_decode_rows must be in [1, 32]");

    auto out = std::unique_ptr<SpillMoe>(new SpillMoe());
    out->impl_ = std::make_unique<Impl>();
    Impl& impl = *out->impl_;
    impl.cfg = cfg;
    impl.facts = facts;
    impl.reservoir = reservoir;
    impl.bound_compute_stream = setup_stream;

    cuda::DeviceGuard dev_guard(cfg.device_id);
    const bool use_vmm = cfg.use_vmm && cuda::vmm_supported(cfg.device_id);
    impl.is_fallback_vmm = !use_vmm;
    impl.copy_stream = cuda::OwnedStream::create(false);
    SEPPIA_CHECK(cfg.prefill_banks >= 2 && cfg.prefill_banks <= k_max_prefill_banks, "SpillMoe::create: bad number of prefill banks");
    impl.log_done_ev = cuda::Event::create();
    for (int i = 0; i < k_pinned_ring_slots; ++i) impl.ring_ev[i] = cuda::Event::create();
    for (int i = 0; i < k_promo_stage_slots; ++i) impl.promo_stage_ev[i] = cuda::Event::create();
    for (std::size_t i = 0; i < impl.copy_ev.size(); ++i) {
        const PagesOnNode near_stage(cpu_node_of_card(cfg.device_id));
        impl.copy_ev[i] = cuda::Event::create();
        auto pin = cuda::try_pin(Impl::k_copy_piece);
        SEPPIA_CHECK(pin.has_value(), "SpillMoe::create: host pin budget exhausted for expert copies");
        impl.copy_stage[i] = std::move(*pin);
    }
    for (int b = 0; b < cfg.prefill_banks; ++b) {
        impl.prefill.ready_ev[b] = cuda::Event::create();
        impl.prefill.done_ev[b] = cuda::Event::create();
    }
    for (cuda::Event& ev : impl.prefill.io_stage_ev) ev = cuda::Event::create();

    std::size_t max_unpinned_slab = 0;
    for (const SpillMoeLayerDesc& d : cfg.layers) {
        if (d.is_host_unpinned) {
            max_unpinned_slab =
                std::max(max_unpinned_slab, checked::add(d.w13_stride_bytes, d.w2_stride_bytes));
        }
    }
    if (max_unpinned_slab > 0) {
        const PagesOnNode near_promo(cpu_node_of_card(cfg.device_id));
        for (int i = 0; i < k_promo_stage_slots; ++i) {
            auto pin = cuda::try_pin(max_unpinned_slab);
            if (!pin.has_value()) break;
            impl.promo_stage_host[i] = std::move(*pin);
            ++impl.promo_stage_count;
        }
        if (impl.promo_stage_count == 0) {
            perf::state().note("spill_promo_stage_unpinned",
                               "SpillMoe: pinned DMA staging ring unavailable; using pageable copy");
        }
    }

    impl.layers.resize(cfg.layers.size());
    std::size_t total_host_expert_bytes = 0;
    for (std::size_t i = 0; i < cfg.layers.size(); ++i) {
        const SpillMoeLayerDesc& d = cfg.layers[i];
        SEPPIA_CHECK(d.shape.experts > 0 && d.shape.top_k > 0 && d.shape.hidden > 0 &&
                         d.shape.inter > 0,
                     "SpillMoe::create: invalid MoE shape");
        SEPPIA_CHECK(d.vram_slots > 0 && d.vram_slots < d.shape.experts,
                     "SpillMoe::create: vram_slots must be in (0, experts)");
        const int minimum = std::min(d.vram_slots, d.shape.top_k);
        SEPPIA_CHECK(!d.initial_slots ||
                         (d.initial_slots >= minimum && d.initial_slots <= d.vram_slots),
                     "SpillMoe::create: invalid protected slot count");
        SEPPIA_CHECK(std::isfinite(d.slot_weight) && d.slot_weight > 0.0f,
                     "SpillMoe::create: slot_weight must be positive finite");
        SEPPIA_CHECK(d.host_experts.w13 != nullptr && d.host_experts.w2 != nullptr,
                     "SpillMoe::create: host_experts pointers must be non-null");
        SEPPIA_CHECK(can_compute_expert_rows(d.host_experts, d.shape),
                     "SpillMoe::create: the CPUs have no loop for these experts");
        SEPPIA_CHECK(kernels::is_supported_moe_act_layout(d.host_experts.gate_up, d.shape.act),
                     "SpillMoe::create: unsupported gate_up / MoeAct combination");
        SEPPIA_CHECK(d.w13_stride_bytes > 0 && d.w2_stride_bytes > 0,
                     "SpillMoe::create: expert strides must be positive");

        Impl::LayerRuntime& lr = impl.layers[i];
        lr.desc = d;
        lr.floor_slots = use_vmm ? (d.initial_slots ? d.initial_slots : minimum) : d.vram_slots;
        lr.max_slots = lr.live_slots = use_vmm && d.initial_slots ? d.initial_slots : d.vram_slots;
        lr.tab_offset = impl.total_tab_elems;
        lr.log_offset = impl.total_log_elems;
        lr.lru.reset(d.shape.experts, d.vram_slots, cfg.policy);
        lr.lru.seed_initial(lr.live_slots);

        impl.total_tab_elems += static_cast<std::size_t>(d.shape.experts);
        impl.total_log_elems +=
            static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(d.shape.top_k);
        impl.max_hidden = std::max(impl.max_hidden, d.shape.hidden);
        impl.max_inter = std::max(impl.max_inter, d.shape.inter);
        impl.max_top_k = std::max(impl.max_top_k, d.shape.top_k);
        impl.max_experts = std::max(impl.max_experts, d.shape.experts);
        total_host_expert_bytes = checked::add(
            total_host_expert_bytes,
            checked::mul(d.shape.experts, checked::add(d.w13_stride_bytes, d.w2_stride_bytes)));

        const auto w13_bytes = checked::mul(lr.live_slots, d.w13_stride_bytes);
        const auto w2_bytes = checked::mul(lr.live_slots, d.w2_stride_bytes);
        if (use_vmm) {
            lr.w13_heap.reserve(checked::mul(d.vram_slots, d.w13_stride_bytes));
            lr.w13_heap.grow(w13_bytes, d.initial_slots ? w13_bytes : 0);
            lr.w2_heap.reserve(checked::mul(d.vram_slots, d.w2_stride_bytes));
            lr.w2_heap.grow(w2_bytes, d.initial_slots ? w2_bytes : 0);
            impl.initial_vmm_bytes =
                checked::add(impl.initial_vmm_bytes, sum_mapped_bytes(lr.w13_heap, lr.w2_heap));
        } else {
            lr.w13_heap = cuda::Heap::make_fallback();
            lr.w13_heap.reserve(w13_bytes);
            lr.w13_heap.grow(w13_bytes, 0);
            lr.w2_heap = cuda::Heap::make_fallback();
            lr.w2_heap.reserve(w2_bytes);
            lr.w2_heap.grow(w2_bytes, 0);
        }
        if (d.is_host_unpinned && impl.promo_stage_count > 0) {
            for (int s = 0; s < lr.live_slots; ++s) {
                impl.copy_expert_to_vram_async(lr, s, s, setup_stream);
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(lr.w13_heap.base(), d.host_experts.w13, w13_bytes,
                                       cudaMemcpyHostToDevice, setup_stream));
            CUDA_CHECK(cudaMemcpyAsync(lr.w2_heap.base(), d.host_experts.w2, w2_bytes,
                                       cudaMemcpyHostToDevice, setup_stream));
        }
    }

    const std::size_t tab_bytes = impl.total_tab_elems * sizeof(int32_t);
    const std::size_t log_bytes = impl.total_log_elems * sizeof(int32_t);
    impl.d_tab_all = cuda::DeviceBuffer(tab_bytes);
    impl.d_log_all = cuda::DeviceBuffer(log_bytes);
    impl.d_seq = cuda::DeviceBuffer(sizeof(uint32_t));
    impl.d_merge_state = cuda::DeviceBuffer(sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF, log_bytes, setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), setup_stream));
    impl.d_guess_count = cuda::DeviceBuffer(sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(impl.d_guess_count.data(), 0, sizeof(uint32_t), setup_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), setup_stream));

    std::optional<PagesOnNode> near_card(std::in_place, cpu_node_of_card(cfg.device_id));
    for (int i = 0; i < k_pinned_ring_slots; ++i) {
        auto pin = cuda::try_pin(tab_bytes);
        SEPPIA_CHECK(pin.has_value(), "SpillMoe::create: host pin budget exhausted for d_tab ring");
        impl.ring_tab_host[i] = std::move(*pin);
    }
    {
        auto pin = cuda::try_pin(log_bytes);
        SEPPIA_CHECK(pin.has_value(), "SpillMoe::create: host pin budget exhausted for d_log");
        impl.h_log_all = std::move(*pin);
    }

    auto bell_opt = cuda::try_map(sizeof(kernels::moe::MoeBell));
    SEPPIA_CHECK(bell_opt.has_value(), "SpillMoe::create: failed to map MoeBell");
    impl.bell_mapped = std::move(*bell_opt);
    std::memset(impl.bell_mapped.data(), 0, sizeof(kernels::moe::MoeBell));

    const std::size_t ids_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        sizeof(int32_t);
    const std::size_t x_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_hidden) *
        sizeof(float);
    const std::size_t out_bytes =
        static_cast<std::size_t>(cfg.max_decode_rows) * static_cast<std::size_t>(impl.max_top_k) *
        static_cast<std::size_t>(impl.max_hidden) * sizeof(float);

    auto ids_opt = cuda::try_map(ids_bytes);
    auto x_opt = cuda::try_map(x_bytes);
    auto out_opt = cuda::try_map(out_bytes);
    SEPPIA_CHECK(ids_opt.has_value() && x_opt.has_value() && out_opt.has_value(),
                 "SpillMoe::create: host map budget exhausted for mapped activation/output buffers");
    impl.ids_mapped = std::move(*ids_opt);
    impl.x_mapped = std::move(*x_opt);
    impl.out_mapped = std::move(*out_opt);
    near_card.reset();

    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF,
                               impl.total_log_elems * sizeof(int32_t), setup_stream));
    impl.upload_slot_tables_async(setup_stream);

    const os::CpuTopology topo = os::probe_cpu_topology();
    char pci_buf[32]{};
    const bool has_pci =
        (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg.device_id) ==
         cudaSuccess);
    if (!has_pci) (void)cudaGetLastError();
    const int gpu_numa = has_pci ? os::pci_device_numa_node(pci_buf) : -1;
    const std::size_t gpu_numa_free =
        gpu_numa >= 0 ? os::numa_node_free_bytes(gpu_numa) : std::size_t{0};
    const bool gpu_numa_ok = gpu_numa >= 0 ? os::is_numa_node_allowed(gpu_numa) : false;
    const ExpertPoolPlan plan =
        cfg.pool_plan ? *cfg.pool_plan
                      : plan_expert_pool(topo, gpu_numa, total_host_expert_bytes, gpu_numa_free, gpu_numa_ok);
    impl.server_cpus = plan.caller_cpu_set;
    impl.pool = std::make_unique<ExpertPool>(plan, impl.max_hidden, impl.max_inter,
                                             cfg.max_decode_rows, impl.max_top_k);
    if (impl.pool->can_read_ahead() && env::flag("SEPPIA_READ_AHEAD").value_or(true)) {
        const PagesOnNode near_guess(cpu_node_of_card(cfg.device_id));
        if (auto guess = cuda::try_map(sizeof(kernels::moe::MoeGuess))) {
            impl.guess_mapped = std::move(*guess);
            std::memset(impl.guess_mapped.data(), 0, sizeof(kernels::moe::MoeGuess));
        }
    }

    const HostComputeProbe host_probe = probe_host_compute(impl.pool->worker_count());
    const double pcie_gbps = probe_pcie_h2d_gbps(cfg.device_id, setup_stream);
    impl.measured_pcie_gbps = pcie_gbps;
    const Impl::LayerRuntime& l0 = impl.layers[0];
    const std::size_t l0_w13_bytes =
        static_cast<std::size_t>(l0.desc.shape.experts) * l0.desc.w13_stride_bytes;
    const double buf_dram_gbps = probe_host_buffer_dram_gbps(
        l0.desc.host_experts.w13, l0_w13_bytes, impl.pool->worker_count());
    const double pool_gflops =
        probe_pool_cpu_gflops(*impl.pool, l0.desc, cfg.max_decode_rows);
    const double init_hit =
        static_cast<double>(l0.live_slots) / static_cast<double>(l0.desc.shape.experts);
    CrossoverInput cin{};
    cin.dram_gbps = std::max(host_probe.dram_gbps, buf_dram_gbps);
    cin.pcie_h2d_gbps = pcie_gbps;
    cin.hbm_gbps = facts.mem_bw_gbps > 0 ? static_cast<double>(facts.mem_bw_gbps) : 900.0;
    cin.cpu_gflops = pool_gflops > 0.0 ? pool_gflops : host_probe.cpu_gflops;
    cin.hit_rate = init_hit;
    cin.experts = l0.desc.shape.experts;
    cin.top_k = l0.desc.shape.top_k;
    cin.hidden = l0.desc.shape.hidden;
    cin.expert_slab_bytes = l0.desc.w13_stride_bytes + l0.desc.w2_stride_bytes;
    impl.crossover_tokens = compute_crossover_tokens(cin);

    impl.prefill.pe128_offsets.resize(impl.layers.size());
    impl.prefill.pe128_total_elems = 0;
    std::size_t stage_w13 = 0;
    std::size_t stage_w2 = 0;
    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        const auto& lr = impl.layers[i];
        impl.prefill.pe128_offsets[i] = impl.prefill.pe128_total_elems;
        impl.prefill.pe128_total_elems = checked::add(
            impl.prefill.pe128_total_elems, checked::mul(k_pe128_tail_tokens, lr.desc.shape.top_k));
        if (lr.desc.is_drafter_layer) continue;
        const int off = std::min(lr.desc.shape.experts - lr.floor_slots,
                                 k_spill_prefill_stage_wave_slots);
        stage_w13 = std::max(stage_w13, checked::mul(off, lr.desc.w13_stride_bytes));
        stage_w2 = std::max(stage_w2, checked::mul(off, lr.desc.w2_stride_bytes));
    }
    for (int b = 0; cfg.use_staged_prefill && b < cfg.prefill_banks; ++b) {
        impl.prefill.w13_buf[b] = cuda::DeviceBuffer(stage_w13);
        impl.prefill.w2_buf[b] = cuda::DeviceBuffer(stage_w2);
    }
    impl.prefill.miss_map.resize(impl.total_tab_elems);
    impl.prefill.miss_map_all_dev = cuda::DeviceBuffer(tab_bytes);
    impl.prefill.pe128_dev =
        cuda::DeviceBuffer(checked::mul(impl.prefill.pe128_total_elems, sizeof(int32_t)));
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
    impl.prefill.pe128_cursor.assign(impl.layers.size(), 0);

    cuda::sync_setup(setup_stream);
    impl.start_server_thread();
    return out;
}

kernels::Expert SpillMoe::layer_gpu_view(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return {};
    }
    const Impl::LayerRuntime& lr = impl_->layers[static_cast<std::size_t>(layer_index)];
    kernels::Expert view = lr.desc.host_experts;
    view.w13 = lr.w13_heap.base();
    view.w2 = lr.w2_heap.base();
    return view;
}

void SpillMoe::begin_window(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_window: null instance");
    Impl& impl = *impl_;
    impl.check_server_error();
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }

    impl.land_copies();
    bool any_dirty = false;
    for (Impl::LayerRuntime& lr : impl.layers) {
        if (lr.lru.is_dirty()) any_dirty = true;
    }

    if (any_dirty) {
        impl.upload_slot_tables_async(compute_stream);
    }

    for (Impl::LayerRuntime& lr : impl.layers) {
        lr.lru.begin_spec_window();
    }

    impl.bound_compute_stream = compute_stream;
    impl.window_active.store(true, std::memory_order_release);
    {
        std::lock_guard lk(impl.server_mu);
    }
    impl.server_cv.notify_one();
}

bool SpillMoe::reads_ahead() const noexcept { return impl_ != nullptr && static_cast<bool>(impl_->guess_mapped); }

void SpillMoe::record_layer_guess(int layer_index, int rows, const int32_t* ids_dev, Stream stream) {
    SEPPIA_CHECK(reads_ahead() && layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl_->layers.size(),
                 "SpillMoe::record_layer_guess: not set up or layer_index out of range");
    const Impl::LayerRuntime& lr = impl_->layers[static_cast<std::size_t>(layer_index)];
    kernels::moe::launch_spill_guess({.layer = layer_index,
                                      .rows = rows,
                                      .experts = lr.desc.shape.experts,
                                      .slot_table_dev = static_cast<const int32_t*>(impl_->d_tab_all.data()) + lr.tab_offset,
                                      .ids_dev = ids_dev,
                                      .count_dev = static_cast<uint32_t*>(impl_->d_guess_count.data()),
                                      .guess_dev = reinterpret_cast<kernels::moe::MoeGuess*>(impl_->guess_mapped.device_ptr())},
                                     stream);
}

void SpillMoe::record_layer_ring(int layer_index, int rows, const int32_t* ids_dev,
                                 int32_t* remapped_ids_dev, const uint16_t* x_bf16_dev,
                                 Stream moe_stream, bool enable_pdl, bool record_log) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_ring: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_ring: layer_index out of range");
    const Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    kernels::moe::SpillRingArgs args{};
    args.layer = layer_index;
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.experts = lr.desc.shape.experts;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.remapped_ids_dev = remapped_ids_dev;
    args.log_dst_dev =
        record_log ? (static_cast<int32_t*>(impl.d_log_all.data()) + lr.log_offset) : nullptr;
    args.x_bf16_dev = x_bf16_dev;
    args.seq_dev = static_cast<uint32_t*>(impl.d_seq.data());
    args.bell_dev = impl.bell_dev();
    args.ids_host_dev = impl.ids_dev_ptr();
    args.x_host_dev = impl.x_dev_ptr();
    kernels::moe::launch_spill_ring(args, moe_stream, enable_pdl);
}

void SpillMoe::record_layer_merge(int layer_index, int rows, const int32_t* ids_dev,
                                  const float* wts_dev, float* out_f32_dev, bool is_per_slot_output,
                                  const void* next_dense_weight, std::size_t next_dense_bytes,
                                  Stream moe_stream, bool enable_pdl) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::record_layer_merge: null instance");
    Impl& impl = *impl_;
    SEPPIA_CHECK(layer_index >= 0 && static_cast<std::size_t>(layer_index) < impl.layers.size(),
                 "SpillMoe::record_layer_merge: layer_index out of range");
    Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(layer_index)];

    const std::size_t l2_cap = impl.facts.l2_bytes / 2u;
    const std::size_t prefetch_bytes =
        (impl.cfg.use_l2_prefetch && next_dense_weight != nullptr && l2_cap >= 128u)
            ? std::min(next_dense_bytes, l2_cap)
            : 0u;

    kernels::moe::SpillMergeArgs args{};
    args.rows = rows;
    args.top_k = lr.desc.shape.top_k;
    args.hidden = lr.desc.shape.hidden;
    args.experts = lr.desc.shape.experts;
    args.is_per_slot_output = is_per_slot_output;
    args.slot_table_dev = static_cast<const int32_t*>(impl.d_tab_all.data()) + lr.tab_offset;
    args.ids_dev = ids_dev;
    args.wts_dev = wts_dev;
    args.seq_dev = static_cast<const uint32_t*>(impl.d_seq.data());
    args.merge_state_dev = static_cast<uint32_t*>(impl.d_merge_state.data());
    args.bell_dev = impl.bell_dev();
    args.out_host_dev = impl.out_dev_ptr();
    args.out_f32_dev = out_f32_dev;
    args.prefetch_ptr = prefetch_bytes >= 128u ? next_dense_weight : nullptr;
    args.prefetch_bytes = prefetch_bytes;
    kernels::moe::launch_spill_merge(args, moe_stream, enable_pdl);
}

void SpillMoe::after_graph_launch(Stream compute_stream, bool promote) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::after_graph_launch: null instance");
    Impl& impl = *impl_;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);

    // Flush WDDM command batching immediately so GPU doorbell rings without TDR stall.
    if (impl.cfg.is_wddm) {
        const cudaError_t q = cudaStreamQuery(compute_stream);
        if (q != cudaSuccess && q != cudaErrorNotReady) CUDA_CHECK(q);
    }

    CUDA_CHECK(cudaMemcpyAsync(impl.h_log_all.data(), impl.d_log_all.data(),
                               impl.total_log_elems * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               compute_stream));
    impl.log_done_ev.record(compute_stream);
    impl.log_in_flight = true;
    if (!promote) return;

    const std::size_t layer_count = impl.layers.size();
    bool is_behind_upload = false;
    for (std::size_t step = 0; step < layer_count; ++step) {
        const std::size_t idx = (impl.promo_layer_cursor + step) % layer_count;
        Impl::LayerRuntime& lr = impl.layers[idx];
        if (lr.promo_in_flight || lr.queued_claims.empty() || lr.lru.is_dirty()) continue;
        // The old experts left the tables with the last upload; what was launched before it may still read them, nothing after it does.
        if (!is_behind_upload) {
            impl.ring_ev[(impl.ring_cursor - 1u) & (k_pinned_ring_slots - 1)].wait(impl.copy_stream.get());
            is_behind_upload = true;
        }
        lr.active_claims = std::move(lr.queued_claims);
        lr.queued_claims.clear();
        {
            std::lock_guard lk(impl.copy_mu);
            impl.waiting_copies += static_cast<int>(lr.active_claims.size());
            impl.copy_orders.push_back({idx, lr.active_claims});
        }
        impl.copy_cv.notify_one();
        lr.promo_in_flight = true;
        impl.promo_layer_cursor = (idx + 1u) % layer_count;
    }
}

namespace {

struct SpanPiece {
    int pair = 0;
    int pairs = 0;
    int tile = 0;
    int tiles = 0;
};

}  // namespace

int SpillMoe::max_span_rows() const noexcept { return impl_ ? impl_->span.max_rows : 0; }
const SpillSpanReport& SpillMoe::span_report() const noexcept { return impl_->span.report; }
void SpillMoe::set_span_copies(int copies) noexcept { impl_->span.forced_copies = copies; }

bool SpillMoe::supports_spans(const kernels::moe::LaunchPolicy& policy) const noexcept {
    return impl_ != nullptr && !impl_->layers.empty() && std::ranges::all_of(impl_->layers, [&](const Impl::LayerRuntime& lr) {
        // Prompts do not go through the drafter's layers.
        return lr.desc.is_drafter_layer ||
               (lr.desc.is_host_unpinned && kernels::moe::wgemm_mx_sm70_supported(lr.desc.host_experts, policy, lr.desc.shape));
    });
}

void SpillMoe::prepare_spans(int max_rows, Stream stream) {
    SEPPIA_CHECK(impl_ != nullptr && max_rows > 0, "SpillMoe::prepare_spans: invalid arguments");
    Impl& impl = *impl_;
    Impl::SpanState& sp = impl.span;
    if (sp.max_rows == max_rows) return;
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    const SpillMoeLayerDesc& d = impl.layers[0].desc;
    for (const Impl::LayerRuntime& lr : impl.layers) {
        if (lr.desc.is_drafter_layer) continue;
        SEPPIA_CHECK(lr.desc.shape.hidden == d.shape.hidden && lr.desc.shape.inter == d.shape.inter &&
                         lr.desc.shape.top_k == d.shape.top_k && lr.desc.shape.experts == d.shape.experts &&
                         lr.desc.w13_stride_bytes == d.w13_stride_bytes && lr.desc.w2_stride_bytes == d.w2_stride_bytes &&
                         lr.desc.is_host_unpinned,
                     "SpillMoe::prepare_spans: layers of different shapes");
    }
    SEPPIA_CHECK(impl.promo_stage_count > k_span_copy_threads && d.shape.experts <= 4096,
                 "SpillMoe::prepare_spans: no page-locked copy buffers");
    const auto rows = static_cast<std::size_t>(max_rows), hidden = static_cast<std::size_t>(d.shape.hidden);
    const auto top_k = static_cast<std::size_t>(d.shape.top_k);
    const SpanLayout l(rows, hidden, static_cast<std::size_t>(d.shape.inter), top_k, d.w13_stride_bytes + d.w2_stride_bytes);
    sp.max_rows = 0;
    sp.dev = {};  // free the old ones first
    sp.h_out = {};
    for (cuda::PinnedHost* h : {&sp.h_x, &sp.h_ids, &sp.h_tiles, &sp.h_token, &sp.h_where}) *h = {};
    sp.dev = cuda::DeviceBuffer(l.total);
    auto* const base = static_cast<std::byte*>(sp.dev.data());
    sp.x_f16 = reinterpret_cast<uint16_t*>(base + l.x_f16);
    sp.x_scale = reinterpret_cast<float*>(base + l.x_scale);
    sp.results = reinterpret_cast<float*>(base + l.results);
    sp.act = reinterpret_cast<uint16_t*>(base + l.act);
    sp.act_f16 = reinterpret_cast<uint16_t*>(base + l.act_f16);
    sp.act_scale = reinterpret_cast<float*>(base + l.act_scale);
    sp.tiles = reinterpret_cast<kernels::moe::TileDesc*>(base + l.tiles);
    sp.token = reinterpret_cast<int32_t*>(base + l.token);
    sp.same = reinterpret_cast<int32_t*>(base + l.same);
    sp.where = reinterpret_cast<int32_t*>(base + l.where);
    for (int b = 0; b < 2; ++b) {
        sp.bank[static_cast<std::size_t>(b)] = base + l.bank[b];
        sp.bank_ready[static_cast<std::size_t>(b)] = cuda::Event::create();
        sp.bank_done[static_cast<std::size_t>(b)] = cuda::Event::create();
    }
    sp.max_card_pairs = static_cast<int>(rows * std::min<std::size_t>(top_k, k_span_card_pairs));
    const PagesOnNode near_spans(cpu_node_of_card(impl.cfg.device_id));
    const auto pin = [](cuda::PinnedHost& to, std::size_t bytes) {
        auto p = cuda::try_pin(bytes);
        SEPPIA_CHECK(p.has_value(), "SpillMoe::prepare_spans: no page-locked memory");
        to = std::move(*p);
    };
    pin(sp.h_x, rows * hidden * sizeof(uint16_t));
    pin(sp.h_ids, rows * top_k * sizeof(int32_t));
    pin(sp.h_tiles, SpanLayout::max_tiles(rows, top_k) * sizeof(kernels::moe::TileDesc));
    pin(sp.h_token, static_cast<std::size_t>(sp.max_card_pairs) * sizeof(int32_t));
    pin(sp.h_where, rows * top_k * sizeof(int32_t));
    auto out = cuda::try_map(rows * top_k * hidden * sizeof(float));
    SEPPIA_CHECK(out.has_value(), "SpillMoe::prepare_spans: no page-locked memory");
    sp.h_out = std::move(*out);
    std::vector<int32_t> same(k_span_piece_pairs);
    std::iota(same.begin(), same.end(), 0);
    CUDA_CHECK(cudaMemcpyAsync(sp.same, same.data(), same.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);

    // The CPUs with 1 and with 32 tokens per expert.
    impl.wait_server_idle();
    const auto measure = [&](int experts, int each) {
        ExpertBatch b{};
        b.host_expert = d.host_experts;
        b.shape = d.shape;
        b.w13_stride_bytes = d.w13_stride_bytes;
        b.w2_stride_bytes = d.w2_stride_bytes;
        b.rows = std::min(max_rows, 32);
        b.x_bf16 = reinterpret_cast<const uint16_t*>(sp.h_x.data());
        b.out = static_cast<float*>(sp.h_out.data());
        experts = std::min({experts, d.shape.experts, static_cast<int>(rows * top_k) / each});
        std::vector<int32_t> list(static_cast<std::size_t>(experts)), begin(1, 0), row;
        std::iota(list.begin(), list.end(), 0);
        for (int e = 0; e < experts; ++e) {
            for (int i = 0; i < each; ++i) row.push_back(i % b.rows);
            begin.push_back(static_cast<int32_t>(row.size()));
        }
        b.experts = list;
        b.pair_begin = begin;
        b.pair_row = row;
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            impl.submit_batch(b);
            impl.wait_batch();
            impl.check_server_error();
            best = std::min(best, impl.batch_s);
        }
        return best / experts;
    };
    std::memset(sp.h_x.data(), 0, rows * hidden * sizeof(uint16_t));
    const double one = measure(192, 1), many = measure(24, 32);
    sp.cpu_pair_s = std::max(1e-6, (many - one) / 31.0);
    sp.cpu_expert_s = std::max(0.0, one - sp.cpu_pair_s);
    sp.copy_s = static_cast<double>(d.w13_stride_bytes + d.w2_stride_bytes) / (impl.measured_pcie_gbps * 1e9);
    sp.max_rows = max_rows;
    char msg[200];
    std::snprintf(msg, sizeof(msg), "spill_moe: spans of %d tokens; an expert takes %.2f ms to copy, the CPUs %.0f us and %.1f us per token",
                  max_rows, sp.copy_s * 1e3, sp.cpu_expert_s * 1e6, sp.cpu_pair_s * 1e6);
    log::info(msg);
}

void SpillMoe::run_span(const SpillSpan& s, const kernels::moe::LaunchPolicy& policy, Stream stream) {
    SEPPIA_CHECK(impl_ != nullptr && s.rows > 0 && s.rows <= impl_->span.max_rows && s.layer_index >= 0 &&
                     static_cast<std::size_t>(s.layer_index) < impl_->layers.size() && s.x_bf16 != nullptr && s.ids != nullptr &&
                     s.wts != nullptr && s.out_bf16 != nullptr,
                 "SpillMoe::run_span: invalid arguments");
    Impl& impl = *impl_;
    Impl::SpanState& sp = impl.span;
    Impl::LayerRuntime& lr = impl.layers[static_cast<std::size_t>(s.layer_index)];
    const SpillMoeLayerDesc& d = lr.desc;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto since = [&](auto t) { return std::chrono::duration<double>(now() - t).count(); };
    impl.check_server_error();
    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    const auto hidden = static_cast<std::size_t>(d.shape.hidden);
    const std::size_t pairs = static_cast<std::size_t>(s.rows) * static_cast<std::size_t>(d.shape.top_k);
    CUDA_CHECK(cudaMemcpyAsync(sp.h_ids.data(), s.ids, pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(sp.h_x.data(), s.x_bf16, static_cast<std::size_t>(s.rows) * hidden * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);  // also: nothing on the card still reads the buffers of the span before
    impl.finish_copies();  // writing may have left some: they use the same stream
    cuda::sync_download(impl.copy_stream.get());
    const auto t0 = now();
    sp.report = {};

    // Who computes what. Everything here depends on the ids, the cache and the speeds measured at start only.
    const auto* const ids = reinterpret_cast<const int32_t*>(sp.h_ids.data());
    const auto n_experts = static_cast<std::size_t>(d.shape.experts);
    std::vector<int32_t> count(n_experts, 0);
    for (std::size_t p = 0; p < pairs; ++p) {
        if (ids[p] >= 0 && ids[p] < d.shape.experts) ++count[static_cast<std::size_t>(ids[p])];
    }
    const std::span<const int32_t> slot = lr.lru.expert_to_slot();
    std::vector<int32_t> card, rest;
    const auto many = [&](int32_t e) { return count[static_cast<std::size_t>(e)]; };
    const auto by_count = [&](int32_t a, int32_t b) { return many(a) > many(b); };
    for (int32_t e = 0; e < d.shape.experts; ++e) {
        if (many(e) > 0) (slot[static_cast<std::size_t>(e)] >= 0 ? card : rest).push_back(e);
    }
    std::ranges::stable_sort(card, by_count);
    int card_pairs = 0;
    std::size_t hits = 0;
    while (hits < card.size() && card_pairs + many(card[hits]) <= sp.max_card_pairs) card_pairs += many(card[hits++]);
    rest.insert(rest.end(), card.begin() + static_cast<std::ptrdiff_t>(hits), card.end());
    card.resize(hits);
    std::ranges::stable_sort(rest, by_count);
    sp.report.hit_pairs = card_pairs;
    double cpu_s = 0.0;
    const auto cost = [&](int32_t e) { return sp.cpu_expert_s + sp.cpu_pair_s * many(e); };
    for (const int32_t e : rest) cpu_s += cost(e);
    std::size_t copies = 0;
    for (; copies < rest.size() && card_pairs + many(rest[copies]) <= sp.max_card_pairs; ++copies) {
        const double left = cpu_s - cost(rest[copies]);
        if (sp.forced_copies >= 0 ? static_cast<int>(copies) >= sp.forced_copies
                                  : std::max(left, static_cast<double>(copies + 1) * sp.copy_s) >= cpu_s) {
            break;
        }
        cpu_s = left;
        card_pairs += many(rest[copies]);
    }
    card.insert(card.end(), rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(copies));
    sp.report.copied_experts = static_cast<int>(copies);
    sp.report.copied_pairs = card_pairs - sp.report.hit_pairs;

    // Pairs by expert, and where the result of each will be.
    std::vector<int32_t> cpu(rest.begin() + static_cast<std::ptrdiff_t>(copies), rest.end()), cpu_begin(1, 0), next(n_experts, 0);
    std::vector<uint8_t> on_cpu(n_experts, 0);
    int at = 0;
    for (const int32_t e : card) {
        next[static_cast<std::size_t>(e)] = at;
        at += many(e);
    }
    at = 0;
    for (const int32_t e : cpu) {
        next[static_cast<std::size_t>(e)] = at;
        on_cpu[static_cast<std::size_t>(e)] = 1;
        at += many(e);
        cpu_begin.push_back(at);
    }
    sp.report.cpu_pairs = at;
    std::vector<int32_t> cpu_row(static_cast<std::size_t>(at));
    auto* const h_token = reinterpret_cast<int32_t*>(sp.h_token.data());
    auto* const h_where = reinterpret_cast<int32_t*>(sp.h_where.data());
    for (std::size_t p = 0; p < pairs; ++p) {
        if (ids[p] < 0 || ids[p] >= d.shape.experts) {
            h_where[p] = kernels::moe::k_span_none;
            continue;
        }
        const auto e = static_cast<std::size_t>(ids[p]);
        const int32_t to = next[e]++, token = static_cast<int32_t>(p / static_cast<std::size_t>(d.shape.top_k));
        h_where[p] = on_cpu[e] != 0 ? ~to : to;
        (on_cpu[e] != 0 ? cpu_row.data() : h_token)[to] = token;
    }

    ExpertBatch batch{};
    batch.host_expert = d.host_experts;
    batch.shape = d.shape;
    batch.w13_stride_bytes = d.w13_stride_bytes;
    batch.w2_stride_bytes = d.w2_stride_bytes;
    batch.rows = s.rows;
    batch.x_bf16 = reinterpret_cast<const uint16_t*>(sp.h_x.data());
    batch.experts = cpu;
    batch.pair_begin = cpu_begin;
    batch.pair_row = cpu_row;
    batch.out = static_cast<float*>(sp.h_out.data());
    batch.cancel = &impl.batch_cancel;
    struct CpuGuard {  // the CPUs read the lists above
        Impl& impl;
        ~CpuGuard() noexcept {
            impl.batch_cancel.store(true, std::memory_order_release);
            impl.wait_batch();
        }
    };
    impl.batch_cancel.store(false, std::memory_order_release);
    impl.submit_batch(batch);
    CpuGuard cpu_guard{impl};

    // Launches: the cached experts first, then every bank of copied ones.
    auto* const h_tiles = reinterpret_cast<kernels::moe::TileDesc*>(sp.h_tiles.data());
    int n_tiles = 0, pair = 0;
    const auto cut = [&](std::size_t first, std::size_t last, auto place) {
        std::vector<SpanPiece> pieces;
        for (std::size_t i = first; i < last; ++i) {
            for (int left = many(card[i]); left > 0;) {
                if (pieces.empty() || pieces.back().pairs == k_span_piece_pairs) pieces.push_back({pair, 0, n_tiles, 0});
                SpanPiece& q = pieces.back();
                const int n = std::min({left, k_span_tile_pairs, k_span_piece_pairs - q.pairs});
                h_tiles[n_tiles++] = {place(i), q.pairs, n, 0};
                ++q.tiles;
                q.pairs += n;
                pair += n;
                left -= n;
            }
        }
        return pieces;
    };
    const std::vector<SpanPiece> hit_pieces = cut(0, hits, [&](std::size_t i) { return slot[static_cast<std::size_t>(card[i])]; });
    std::vector<std::vector<SpanPiece>> bank_pieces;
    for (std::size_t b = hits; b < card.size(); b += k_span_bank) {
        bank_pieces.push_back(cut(b, std::min(card.size(), b + k_span_bank), [&](std::size_t i) { return static_cast<int32_t>(i - b); }));
    }
    const auto up = [&](void* to, const void* from, std::size_t bytes) {
        if (bytes > 0) CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
    };
    up(sp.tiles, h_tiles, static_cast<std::size_t>(n_tiles) * sizeof(kernels::moe::TileDesc));
    up(sp.token, h_token, static_cast<std::size_t>(card_pairs) * sizeof(int32_t));
    up(sp.where, h_where, pairs * sizeof(int32_t));
    kernels::moe::quantize_f16(s.x_bf16, s.rows, d.shape.hidden, sp.x_f16, sp.x_scale, stream);
    const auto launch = [&](const std::vector<SpanPiece>& pieces, const void* w13, const void* w2) {
        kernels::Expert ex = d.host_experts;
        ex.w13 = w13;
        ex.w2 = w2;
        for (const SpanPiece& q : pieces) {
            kernels::moe::RouteWork w{};
            w.shape = d.shape;
            w.tiles = sp.tiles + q.tile;
            w.pair_token = sp.token + q.pair;
            w.pair_dst = sp.same;
            kernels::moe::wgemm_gate_up_mx_sm70(ex, sp.x_f16, sp.x_scale, w, q.tiles, sp.act, policy, stream);
            kernels::moe::quantize_f16(sp.act, q.pairs, d.shape.inter, sp.act_f16, sp.act_scale, stream);
            kernels::moe::wgemm_down_mx_sm70(ex, sp.act_f16, sp.act_scale, w, q.tiles,
                                             sp.results + static_cast<std::size_t>(q.pair) * hidden, policy, stream);
        }
    };
    launch(hit_pieces, lr.w13_heap.base(), lr.w2_heap.base());

    if (copies > 0) {
        // Threads fill the page-locked buffers in turn; this one sends them on.
        const std::size_t stages = static_cast<std::size_t>(impl.promo_stage_count);
        std::vector<std::atomic<uint8_t>> filled(copies), sent(copies);
        std::atomic<std::size_t> next_copy{0};
        std::atomic<bool> stop{false};
        std::exception_ptr copy_err;
        std::mutex copy_mu;
        const auto wait_for = [&](const std::atomic<uint8_t>& flag) {
            while (flag.load(std::memory_order_acquire) == 0 && !stop.load(std::memory_order_acquire)) std::this_thread::yield();
        };
        std::vector<std::thread> threads;
        struct Join {
            std::atomic<bool>& stop;
            std::vector<std::thread>& threads;
            ~Join() noexcept {
                stop.store(true, std::memory_order_release);
                for (std::thread& t : threads) t.join();
            }
        } join{stop, threads};
        const auto fill = [&]() noexcept {
            try {
                cuda::DeviceGuard guard(impl.cfg.device_id);
                for (std::size_t i = next_copy++; i < copies; i = next_copy++) {
                    if (i >= stages) {
                        wait_for(sent[i - stages]);
                        if (stop.load(std::memory_order_acquire)) return;
                        cuda::sync_stage(impl.promo_stage_ev[i % stages]);
                    }
                    const auto e = static_cast<std::size_t>(card[hits + i]);
                    std::byte* const to = impl.promo_stage_host[i % stages].data();
                    std::memcpy(to, static_cast<const std::byte*>(d.host_experts.w13) + e * d.w13_stride_bytes, d.w13_stride_bytes);
                    std::memcpy(to + d.w13_stride_bytes, static_cast<const std::byte*>(d.host_experts.w2) + e * d.w2_stride_bytes, d.w2_stride_bytes);
                    filled[i].store(1, std::memory_order_release);
                }
            } catch (...) {
                std::lock_guard lk(copy_mu);
                if (!copy_err) copy_err = std::current_exception();
                stop.store(true, std::memory_order_release);
            }
        };
        for (int t = 0; t < std::min(k_span_copy_threads, static_cast<int>(copies)); ++t) threads.emplace_back(fill);
        const Stream copy = impl.copy_stream.get();
        for (std::size_t k = 0; k < bank_pieces.size(); ++k) {
            const std::size_t b = k & 1u;
            if (k >= 2) sp.bank_done[b].wait(copy);
            std::byte* const w13 = sp.bank[b];
            std::byte* const w2 = w13 + k_span_bank * d.w13_stride_bytes;
            for (std::size_t j = 0; j < k_span_bank && k * k_span_bank + j < copies; ++j) {
                const std::size_t i = k * k_span_bank + j;
                wait_for(filled[i]);
                if (stop.load(std::memory_order_acquire)) {
                    std::lock_guard lk(copy_mu);
                    if (copy_err) std::rethrow_exception(copy_err);
                }
                const std::byte* const from = impl.promo_stage_host[i % stages].data();
                CUDA_CHECK(cudaMemcpyAsync(w13 + j * d.w13_stride_bytes, from, d.w13_stride_bytes, cudaMemcpyHostToDevice, copy));
                CUDA_CHECK(cudaMemcpyAsync(w2 + j * d.w2_stride_bytes, from + d.w13_stride_bytes, d.w2_stride_bytes, cudaMemcpyHostToDevice, copy));
                impl.promo_stage_ev[i % stages].record(copy);
                impl.promo_stage_used[i % stages] = true;
                sent[i].store(1, std::memory_order_release);
            }
            sp.bank_ready[b].record(copy);
            sp.bank_ready[b].wait(stream);
            launch(bank_pieces[k], w13, w2);
            sp.bank_done[b].record(stream);
        }
    }
    sp.report.card_s = since(t0);
    impl.wait_batch();
    impl.check_server_error();
    sp.report.cpu_s = cpu.empty() ? 0.0 : impl.batch_s;
    kernels::moe::SpanSumArgs sum{};
    sum.rows = s.rows;
    sum.top_k = d.shape.top_k;
    sum.hidden = d.shape.hidden;
    sum.where = sp.where;
    sum.wts = s.wts;
    sum.card = sp.results;
    sum.host = static_cast<const float*>(sp.h_out.device_ptr());
    sum.out_bf16 = s.out_bf16;
    kernels::moe::launch_span_sum(sum, stream);
    sp.report.total_s = since(t0);
    impl.stat_hits.fetch_add(static_cast<uint64_t>(sp.report.hit_pairs), std::memory_order_relaxed);
    impl.stat_misses.fetch_add(static_cast<uint64_t>(sp.report.copied_pairs + sp.report.cpu_pairs), std::memory_order_relaxed);
    impl.stat_cpu_misses.fetch_add(static_cast<uint64_t>(sp.report.cpu_pairs), std::memory_order_relaxed);
}

void SpillMoe::settle_accepted(int accepted_rows, int drafter_rows) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::settle_accepted: null instance");
    Impl& impl = *impl_;

    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }
    impl.window_active.store(false, std::memory_order_release);
    impl.check_server_error();

    const int rows = std::clamp(accepted_rows, 0, impl.cfg.max_decode_rows);
    const int draft_rows = drafter_rows < 0 ? std::min(rows, 1) : std::min(drafter_rows, impl.cfg.max_decode_rows);
    const auto* h_log = reinterpret_cast<const int32_t*>(impl.h_log_all.data());
    uint64_t win_hits = 0;
    uint64_t win_misses = 0;
    int waiting = 0;
    {
        std::lock_guard lk(impl.copy_mu);
        waiting = impl.waiting_copies;
    }
    for (const Impl::LayerRuntime& lr : impl.layers) waiting += static_cast<int>(lr.queued_claims.size());

    for (std::size_t step = 0; step < impl.layers.size(); ++step) {
        const std::size_t i = (impl.promo_layer_cursor + step) % impl.layers.size();  // every layer gets its turn at the free places
        Impl::LayerRuntime& lr = impl.layers[i];
        const int eff_rows = lr.desc.is_drafter_layer ? draft_rows : rows;
        const std::size_t pairs =
            static_cast<std::size_t>(eff_rows) * static_cast<std::size_t>(lr.desc.shape.top_k);
        const std::span<const int32_t> ids(h_log + lr.log_offset, pairs);
        if (!lr.desc.is_drafter_layer) {
            const std::span<const int32_t> tab = lr.lru.expert_to_slot();
            for (int32_t e : ids) {
                if (e < 0 || e >= lr.desc.shape.experts) continue;
                if (tab[static_cast<std::size_t>(e)] >= 0) {
                    ++win_hits;
                } else {
                    ++win_misses;
                }
            }
        }
        std::vector<PromoClaim>* const claims_dst =
            (waiting < Impl::k_max_waiting_copies && eff_rows > 0 && !lr.promo_in_flight && lr.queued_claims.empty())
                ? &lr.queued_claims
                : nullptr;
        lr.lru.settle_accepted(eff_rows, lr.desc.shape.top_k, ids, static_cast<int>(i), claims_dst);
        if (claims_dst != nullptr) waiting += static_cast<int>(claims_dst->size());
    }

    if (win_hits + win_misses > 0) {
        impl.stat_hits.fetch_add(win_hits, std::memory_order_relaxed);
        impl.stat_misses.fetch_add(win_misses, std::memory_order_relaxed);
        const float cur_miss =
            static_cast<float>(win_misses) / static_cast<float>(win_hits + win_misses);
        const float prev_ema = impl.miss_frac_ema.load(std::memory_order_relaxed);
        const float next_ema =
            prev_ema == 0.0f ? cur_miss
                             : (1.0f - k_miss_ema_alpha) * prev_ema + k_miss_ema_alpha * cur_miss;
        impl.miss_frac_ema.store(next_ema, std::memory_order_relaxed);
    }
}

SpillMoe::PrefillGuard SpillMoe::begin_prefill(int prompt_tokens, std::size_t need_scratch_bytes,
                                               Stream compute_stream, int chunk_tokens,
                                               std::size_t per_token_state_bytes) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::begin_prefill: null instance");
    Impl& impl = *impl_;
    if (!impl.cfg.use_staged_prefill) return PrefillGuard(this, compute_stream, false);
    impl.check_server_error();
    if (prompt_tokens <= impl.crossover_tokens || impl.prefill.active) {
        return PrefillGuard(this, compute_stream, false);
    }

    cuda::DeviceGuard dev_guard(impl.cfg.device_id);
    if (impl.log_in_flight) {
        cuda::sync_download(impl.log_done_ev);
        impl.log_in_flight = false;
    }
    impl.window_active.store(false, std::memory_order_release);

    impl.finish_copies();
    impl.land_copies();
    impl.check_server_error();
    cuda::sync_setup(impl.copy_stream.get());
    if (compute_stream != nullptr) cuda::sync_setup(compute_stream);

    for (Impl::LayerRuntime& lr : impl.layers) Impl::clear_layer_claims(lr);

    const auto view = cache_view();
    auto limits = view.layers;
    for (std::size_t i = 0; i < limits.size(); ++i) limits[i].max_slots = view.live[i];
    const gpu::CacheSchedule schedule(limits);
    const auto current = impl.current_mapped_bytes();
    const auto lendable = current - cache_bytes(view, schedule.prefix(0));
    const auto off_gpu = impl.current_off_gpu_bytes();
    auto& ledger = cuda::memory_ledger();
    const auto observe = [&] {
        ledger.refresh(cuda::observe_memory);
        auto s = ledger.snapshot();
        if (!s.healthy) throw std::logic_error("failed spill memory cleanup");
        return gpu::Snapshot{std::move(s.limits), s.epoch};
    };
    auto budget = observe();
    const auto fits = [&](std::size_t returned, std::size_t state) {
        const gpu::Resource device{gpu::ResourceKind::device, impl.cfg.device_id};
        const std::array<gpu::PhaseCost, 2> costs{{
            {gpu::Phase::release, 1, device, 0, returned},
            {gpu::Phase::prefill, 2, device, checked::add(need_scratch_bytes, state)},
        }};
        const auto fit = gpu::plan_memory(budget, std::span(costs).last(returned ? 2 : 1));
        if (fit.status == gpu::FitStatus::exhausted) return false;
        if (!fit) throw std::runtime_error("invalid hybrid prefill budget");
        return true;
    };
    const int tokens = chunk_tokens > 0 && per_token_state_bytes && prompt_tokens > chunk_tokens
                           ? prompt_tokens : 0;
    const auto span_budget = [&](std::size_t returned) {
        const gpu::Interval range{0, tokens, true};
        return gpu::largest_fitting(std::span(&range, 1), [&](int n) {
            return fits(returned, checked::mul(n, per_token_state_bytes));
        });
    };
    const auto available = span_budget(0);
    const auto maximum = lendable ? span_budget(lendable) : available;
    if (!maximum) {
        perf::state().note("spill_prefill_decode_fallback", "prefill scratch exceeds the budget");
        return PrefillGuard(this, compute_stream, false);
    }
    const auto extra = checked::mul(*maximum - available.value_or(0), per_token_state_bytes);
    const auto final_span = plan_prefill_span_with_vmm_borrow({
        .prompt_tokens = prompt_tokens,
        .chunk_tokens = chunk_tokens,
        .per_token_state_bytes = per_token_state_bytes,
        .free_span_bytes = checked::mul(available.value_or(0), per_token_state_bytes),
        .net_borrowable_vmm_bytes =
            std::min(extra, prefill_span_borrow_cap_bytes(lendable, current, off_gpu)),
        .off_gpu_pass_bytes = off_gpu,
        .layer_count = impl.layers.size(),
    });
    if (!fits(0, final_span.state_bytes)) {
        const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
        const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int n) {
            const auto counts = schedule.prefix(static_cast<std::size_t>(n));
            return fits(current - cache_bytes(view, counts), final_span.state_bytes);
        });
        if (!best) throw std::logic_error("unbacked hybrid prefill span");
        const auto counts = schedule.prefix(static_cast<std::size_t>(*best));
        impl.prefill.restore_slots = view.live;
        lend_slots(view, counts, compute_stream, nullptr);
        budget = observe();
        if (!fits(0, final_span.state_bytes)) {
            restore_slots(impl.prefill.restore_slots, compute_stream, nullptr);
            impl.prefill.restore_slots.clear();
            perf::state().note("spill_prefill_decode_fallback", "prefill budget changed");
            return PrefillGuard(this, compute_stream, false);
        }
    }

    impl.prefill.bank_layer.fill(-1);
    impl.prefill.bank_wave.fill(-1);
    impl.prefill.bank_used.fill(false);
    impl.prefill.bank_done_recorded.fill(false);
    impl.prefill.io_stage_in_flight.fill(false);
    impl.prefill.io_stage_cursor = 0;
    impl.prefill.io_stage_pin = {};
    const bool has_file_backed = std::ranges::any_of(impl.layers, [](const Impl::LayerRuntime& lr) {
        return !lr.desc.is_drafter_layer && lr.desc.is_host_unpinned &&
               lr.desc.w13_file != nullptr && lr.desc.w2_file != nullptr;
    });
    if (has_file_backed) {
        const PagesOnNode near_io(cpu_node_of_card(impl.cfg.device_id));
        auto p0 = cuda::try_pin(k_prefill_io_stage_bytes);
        auto p1 = p0 ? cuda::try_pin(k_prefill_io_stage_bytes) : std::nullopt;
        if (p0 && p1) {
            impl.prefill.io_stage_pin[0] = std::move(*p0);
            impl.prefill.io_stage_pin[1] = std::move(*p1);
        } else {
            perf::state().note("spill_prefill_io_stage_unpinned",
                               "host pin budget insufficient for prefill file staging; using mmap");
        }
    }
    impl.prefill.active_layer = -1;
    impl.prefill.pieces = 1;
    impl.prefill.piece = 0;
    impl.prefill.pe128_tokens.assign(impl.layers.size(), 0);
    impl.prefill.pe128_cursor.assign(impl.layers.size(), 0);
    impl.prefill.active = true;
    impl.prefill.stream = compute_stream;
    PrefillGuard guard(this, compute_stream, true, final_span);

    for (auto& lr : impl.layers) {
        if (lr.desc.is_drafter_layer) continue;
        const auto tab = lr.lru.expert_to_slot();
        int expert = 0;
        for (int slot = 0; slot < lr.floor_slots; ++slot) {
            if (lr.lru.slot_to_expert(slot) >= 0) continue;
            while (expert < lr.desc.shape.experts && tab[static_cast<std::size_t>(expert)] >= 0) {
                ++expert;
            }
            if (expert == lr.desc.shape.experts) throw std::logic_error("missing spill floor row");
            impl.copy_expert_to_vram_async(lr, expert, slot, compute_stream);
            lr.lru.warm_slot(slot, expert);
        }
    }
    impl.upload_slot_tables_async(compute_stream);
    impl.prefill.off_experts.assign(impl.layers.size(), {});
    auto* map_all_ptr = impl.prefill.miss_map.data();
    const auto map_all_bytes = impl.prefill.miss_map_all_dev.bytes();
    for (std::size_t i = 0; i < impl.layers.size(); ++i) {
        const Impl::LayerRuntime& lr = impl.layers[i];
        const std::span<const int32_t> tab = lr.lru.expert_to_slot();
        auto& off = impl.prefill.off_experts[i];
        int32_t* layer_map = map_all_ptr + lr.tab_offset;
        if (lr.desc.is_drafter_layer) {
            std::fill_n(layer_map, lr.desc.shape.experts, -1);
            continue;
        }
        for (int e = 0; e < lr.desc.shape.experts; ++e) {
            if (tab[static_cast<std::size_t>(e)] < 0) {
                layer_map[e] = static_cast<int32_t>(off.size());
                off.push_back(e);
            } else {
                layer_map[e] = -1;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(impl.prefill.miss_map_all_dev.data(), map_all_ptr, map_all_bytes,
                               cudaMemcpyHostToDevice, impl.copy_stream.get()));
    cuda::sync_setup(impl.copy_stream.get());

    const int first_layer = impl.find_first_non_drafter_layer(0);
    if (first_layer >= 0) impl.prefetch_waves({first_layer, 0, 0}, nullptr);
    return guard;
}

void SpillMoe::abort() noexcept {
    if (impl_ == nullptr) return;
    if (impl_->bell_mapped) {
        std::atomic_ref<uint32_t> abort_flag(impl_->bell_host()->abort);
        abort_flag.store(1u, std::memory_order_release);
    }
    impl_->window_active.store(false, std::memory_order_release);
}

void SpillMoe::recover(Stream compute_stream) {
    SEPPIA_CHECK(impl_ != nullptr, "SpillMoe::recover: null instance");
    Impl& impl = *impl_;
    abort();
    cuda::NothrowDeviceGuard dev_guard(impl.cfg.device_id);
    if (compute_stream != nullptr) cuda::drain_teardown(compute_stream);
    impl.finish_copies();
    cuda::drain_teardown(impl.copy_stream.get());
    impl.wait_server_idle();

    impl.log_in_flight = false;
    {
        std::lock_guard lk(impl.err_mu);
        impl.server_err = nullptr;
    }
    {
        std::lock_guard lk(impl.copy_mu);
        impl.copied_layers.clear();  // their claims go below
    }

    auto* bell = impl.bell_host();
    std::atomic_ref<uint32_t>(bell->ring_ticket).store(0u, std::memory_order_relaxed);
    bell->meta = 0u;
    std::atomic_ref<uint32_t>(bell->done_ticket).store(0u, std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(bell->abort).store(0u, std::memory_order_release);
    impl.last_served_ticket.store(0u, std::memory_order_release);

    for (Impl::LayerRuntime& lr : impl.layers) {
        Impl::clear_layer_claims(lr);
    }

    (void)cudaGetLastError();
    const cudaError_t probe = cudaStreamQuery(compute_stream);
    if (probe != cudaSuccess && probe != cudaErrorNotReady) {
        (void)cudaGetLastError();
        return;
    }

    CUDA_CHECK(cudaMemsetAsync(impl.d_seq.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_merge_state.data(), 0, sizeof(uint32_t), compute_stream));
    CUDA_CHECK(cudaMemsetAsync(impl.d_log_all.data(), 0xFF,
                               impl.total_log_elems * sizeof(int32_t), compute_stream));

    impl.upload_slot_tables_async(compute_stream);
    cuda::sync_setup(compute_stream);
}

model::MoeCacheView SpillMoe::cache_view(bool startup) {
    model::MoeCacheView view;
    const auto& layers = impl_->layers;
    float largest = 0;
    for (const auto& lr : layers) largest = std::max(largest, lr.desc.slot_weight);
    const int shift = 30 - std::ilogb(largest);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& lr = impl_->layers[i];
        const auto& d = lr.desc;
        const int slots = startup ? d.vram_slots : lr.max_slots;
        const auto weight = static_cast<uint32_t>(std::ldexp(d.slot_weight, shift));
        view.layers.push_back({d.layer, lr.floor_slots, slots, weight});
        view.live.push_back(lr.live_slots);
        const auto append = [&](cuda::Heap& heap, std::size_t stride) {
            view.planes.push_back({.mapped_bytes = heap.mapped_bytes(),
                                   .stride_bytes = stride,
                                   .granularity_bytes = heap.granularity_bytes(),
                                   .max_slots = slots,
                                   .is_fallback = heap.is_fallback(),
                                   .used_bytes = heap.used_bytes(),
                                   .chunks = heap.chunk_sizes(),
                                   .reserved_bytes = heap.reserved_bytes(),
                                   .layer_index = i});
            view.heaps.push_back(&heap);
        };
        append(lr.w13_heap, d.w13_stride_bytes);
        append(lr.w2_heap, d.w2_stride_bytes);
    }
    return view;
}

void SpillMoe::fence_lending() {
    impl_->check_server_error();
    // Its thread leaves an open window only when told to, and a drafter's step may leave one open that nobody settles.
    // The card first: it may still wait for an answer.
    if (impl_->window_active.load(std::memory_order_acquire)) {
        cuda::sync_setup(impl_->bound_compute_stream);
        impl_->window_active.store(false, std::memory_order_release);
        impl_->check_server_error();
    }
    impl_->wait_server_idle();
    impl_->finish_copies();
    impl_->land_copies();
    cuda::sync_setup(impl_->copy_stream.get());
}

void SpillMoe::commit_slots(std::span<const int> counts, Stream stream) {
    auto& impl = *impl_;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        auto& lr = impl.layers.at(i);
        if (counts[i] == lr.live_slots) continue;
        Impl::clear_layer_claims(lr);
        lr.lru.resize_live_slots(counts[i]);
        lr.live_slots = counts[i];
    }
    impl.upload_slot_tables_async(stream);
    const auto mapped = impl.current_mapped_bytes();
    if (mapped > impl.initial_vmm_bytes) throw std::logic_error("overfilled spill cache");
    impl.lent_bytes = impl.initial_vmm_bytes - mapped;
}

void SpillMoe::fill(Stream stream) {
    if (is_fallback_vmm()) return;
    auto& impl = *impl_;
    cuda::DeviceGuard guard(impl.cfg.device_id);
    impl.finish_copies();
    impl.land_copies();
    cuda::sync_setup(impl.copy_stream.get());
    cuda::sync_setup(stream);
    const auto view = cache_view(true);
    auto& ledger = cuda::memory_ledger();
    const auto verify = [&] {
        ledger.refresh(cuda::observe_memory);
        ledger.verify();
    };
    verify();
    const auto snapshot = ledger.snapshot();
    const auto counts = model::fit_cache_prefix({snapshot.limits, snapshot.epoch},
                                                impl.cfg.device_id, view.layers, view.planes);
    if (counts == view.live) return;
    try {
        for (std::size_t i = 0; i < view.planes.size(); ++i) {
            const auto& plane = view.planes[i];
            const auto target = model::moe_plane_target_bytes(plane, counts.at(plane.layer_index));
            if (target > plane.mapped_bytes) view.heaps[i]->grow(target, plane.granularity_bytes);
        }
        verify();
    } catch (const admission::Exhausted&) {
        for (std::size_t i = 0; i < view.planes.size(); ++i) {
            auto& heap = *view.heaps[i];
            const auto previous = view.planes[i].mapped_bytes;
            if (heap.mapped_bytes() > previous) heap.shrink(previous);
            if (heap.mapped_bytes() != previous) {
                throw std::logic_error("failed to restore the protected spill cache");
            }
        }
        verify();
        perf::state().note_engine("expert_fill_pressure", "retained the prepared spill cache");
        return;
    }
    for (std::size_t i = 0; i < counts.size(); ++i) {
        auto& lr = impl.layers[i];
        if (counts[i] == lr.live_slots) continue;
        Impl::clear_layer_claims(lr);
        const auto table = lr.lru.expert_to_slot();
        std::vector<std::pair<int32_t, int>> seed_list;
        seed_list.reserve(static_cast<std::size_t>(counts[i]));
        for (int s = 0; s < counts[i]; ++s) {
            if (table[static_cast<std::size_t>(s)] != s) {
                seed_list.emplace_back(s, s);
            }
        }
        impl.warm_experts_batch_async(lr, seed_list, stream);
        lr.lru.seed_initial(counts[i]);
        lr.max_slots = lr.live_slots = counts[i];
    }
    impl.upload_slot_tables_async(stream);
    cuda::sync_setup(stream);
    for (const Impl::LayerRuntime& lr : impl.layers) {
        if (!lr.desc.is_host_unpinned) continue;
        const auto drop_resident = [&](const os::MappedFile* file, const void* base_ptr,
                                       std::size_t stride) {
            if (file == nullptr || base_ptr == nullptr || lr.live_slots <= 0) return;
            file->advise_dontneed_range(
                static_cast<const std::byte*>(base_ptr),
                static_cast<std::size_t>(lr.live_slots) * stride);
        };
        drop_resident(lr.desc.w13_file, lr.desc.host_experts.w13, lr.desc.w13_stride_bytes);
        drop_resident(lr.desc.w2_file, lr.desc.host_experts.w2, lr.desc.w2_stride_bytes);
    }
    impl.initial_vmm_bytes = impl.current_mapped_bytes();
}

void SpillMoe::lend_slots(const model::MoeCacheView& view, std::span<const int> counts,
                          Stream stream, cuda::VmmReservoir* reservoir) {
    std::vector<cuda::VmmTarget> targets;
    for (const auto& plane : view.planes) {
        const auto bytes = model::moe_plane_target_bytes(plane, counts[plane.layer_index]);
        if (bytes > plane.mapped_bytes) throw std::logic_error("invalid spill loan");
        targets.push_back(cuda::VmmTarget::for_plane(plane, bytes));
    }
    std::vector<cuda::VmmChunk> pool;
    cuda::transfer_vmm(view.heaps, targets, pool);
    if (reservoir) reservoir->deposit(std::move(pool));
    commit_slots(counts, stream);
}

void SpillMoe::restore_slots(std::span<const int> counts, Stream stream,
                            cuda::VmmReservoir* reservoir) {
    auto view = cache_view();
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] > view.layers.at(i).max_slots) {
            throw std::logic_error("spill restore target exceeds the prepared prefix");
        }
        view.layers[i].max_slots = counts[i];
    }
    const model::ElasticStepInput input{.shrink = true, .device = impl_->cfg.device_id};
    const auto plan = view.apply(input, {}, view.heaps, reservoir);
    if (!plan.is_noop && plan.fit) commit_slots(plan.counts, stream);
    if (!std::ranges::equal(plan.fit ? plan.counts : view.live, counts)) {
        perf::state().note("expert_restore_pressure", "retained a partial spill cache");
    }
}

std::size_t SpillMoe::set_kv_lend_bytes(std::size_t target_lent_bytes, Stream stream) {
    if (is_fallback_vmm() || target_lent_bytes == lent_bytes()) return lent_bytes();
    cuda::DeviceGuard guard(impl_->cfg.device_id);
    cuda::sync_setup(stream);
    fence_lending();
    const auto view = cache_view();
    const gpu::CacheSchedule schedule(view.layers);
    const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto max_bytes = impl_->initial_vmm_bytes - std::min(target_lent_bytes, impl_->initial_vmm_bytes);
    const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int n) {
        return cache_bytes(view, schedule.prefix(static_cast<std::size_t>(n))) <= max_bytes;
    });
    const auto counts = schedule.prefix(static_cast<std::size_t>(best.value_or(0)));
    if (counts == view.live) return lent_bytes();
    if (target_lent_bytes > lent_bytes()) lend_slots(view, counts, stream, impl_->reservoir);
    else restore_slots(counts, stream, impl_->reservoir);
    return lent_bytes();
}

void SpillMoe::set_reservoir(cuda::VmmReservoir* reservoir) noexcept {
    if (impl_ != nullptr) impl_->reservoir = reservoir;
}

SpillStats SpillMoe::stats() const noexcept {
    SpillStats s{};
    if (impl_ == nullptr) return s;
    const uint64_t hits = impl_->stat_hits.load(std::memory_order_relaxed);
    const uint64_t misses = impl_->stat_misses.load(std::memory_order_relaxed);
    const uint64_t cpu_m = impl_->stat_cpu_misses.load(std::memory_order_relaxed);
    const uint64_t promos = impl_->stat_promotions.load(std::memory_order_relaxed);
    s.is_active = true;
    s.mode = SpillMode::hybrid;
    s.hit_pct = (hits + misses > 0) ? (100.0 * static_cast<double>(hits) /
                                       static_cast<double>(hits + misses))
                                    : 100.0;
    s.cpu_misses = cpu_m;
    s.promotions = promos;
    s.crossover_tokens = impl_->crossover_tokens;
    s.miss_frac_ema = impl_->miss_frac_ema.load(std::memory_order_relaxed);
    s.measured_pcie_gbps = impl_->measured_pcie_gbps;
    s.off_gpu_expert_bytes = impl_->current_off_gpu_bytes();
    const int n_layers = static_cast<int>(impl_->layers.size());
    s.spilled_layers = n_layers;
    if (n_layers > 0) {
        int min_live = impl_->layers[0].live_slots;
        int max_cap = impl_->layers[0].max_slots;
        for (int i = 1; i < n_layers; ++i) {
            min_live = std::min(min_live, impl_->layers[static_cast<std::size_t>(i)].live_slots);
            max_cap = std::max(max_cap, impl_->layers[static_cast<std::size_t>(i)].max_slots);
        }
        s.min_layer_live_slots = min_live;
        s.max_layer_slots = max_cap;
    }
    return s;
}

int SpillMoe::layer_count() const noexcept {
    return impl_ != nullptr ? static_cast<int>(impl_->layers.size()) : 0;
}

int SpillMoe::layer_id(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].desc.layer;
}

int SpillMoe::num_experts(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].desc.shape.experts;
}

int SpillMoe::live_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].live_slots;
}

int SpillMoe::max_slots(int layer_index) const noexcept {
    if (impl_ == nullptr || layer_index < 0 ||
        static_cast<std::size_t>(layer_index) >= impl_->layers.size()) {
        return 0;
    }
    return impl_->layers[static_cast<std::size_t>(layer_index)].max_slots;
}

int SpillMoe::crossover_tokens() const noexcept {
    return impl_ != nullptr ? impl_->crossover_tokens : 0;
}

double SpillMoe::measured_pcie_gbps() const noexcept {
    return impl_ != nullptr ? impl_->measured_pcie_gbps : 0.0;
}

std::size_t SpillMoe::lent_bytes() const noexcept {
    return impl_ != nullptr ? impl_->lent_bytes : 0;
}

bool SpillMoe::is_fallback_vmm() const noexcept {
    return impl_ != nullptr ? impl_->is_fallback_vmm : true;
}

}  // namespace seppia::models
