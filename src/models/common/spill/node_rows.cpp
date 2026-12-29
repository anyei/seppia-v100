#include "models/common/spill/node_rows.h"

#include "core/math.h"
#include "models/common/spill/host.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace seppia::models {
namespace {

constexpr std::size_t k_page = 4096;
constexpr std::size_t k_ram_floor = std::size_t{8} << 30;

// New pages of this thread come from `node`, even if the kernel must drop cached files there first. Without this a node
// full of file cache silently gives its pages away to the other one. A container needs SYS_NICE for it.
bool bind_new_pages(int node) noexcept {
#ifdef _WIN32
    (void)node;
    return false;
#else
    constexpr int k_mpol_bind = 2;
    if (node < 0 || node >= 64) return false;
    const unsigned long mask = 1ul << static_cast<unsigned>(node);
    return ::syscall(SYS_set_mempolicy, k_mpol_bind, &mask, 65ul) == 0;
#endif
}

}  // namespace

PagesOnNode::PagesOnNode(int node) noexcept {
#ifndef _WIN32
    if (node < 0 || node >= 64 || !os::is_numa_node_allowed(node)) return;
    int mode = 0;
    unsigned long nodes = 0;
    if (::syscall(SYS_get_mempolicy, &mode, &nodes, 65ul, nullptr, 0ul) != 0) return;
    constexpr int k_mpol_preferred = 1;
    const unsigned long mask = 1ul << static_cast<unsigned>(node);
    // Not "bind": on a node full of locked pages that could end the program. These are a few MB, "preferred" finds room for them.
    if (::syscall(SYS_set_mempolicy, k_mpol_preferred, &mask, 65ul) != 0) return;
    old_mode_ = mode;
    old_nodes_ = nodes;
#else
    (void)node;
#endif
}

PagesOnNode::~PagesOnNode() {
#ifndef _WIN32
    if (old_mode_ >= 0) (void)::syscall(SYS_set_mempolicy, old_mode_, old_nodes_ != 0 ? &old_nodes_ : nullptr, old_nodes_ != 0 ? 65ul : 0ul);
#endif
}

void run_threads(int count, const std::function<void(int)>& body) {
    std::mutex mu;
    std::exception_ptr error;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(count));
    for (int t = 0; t < count; ++t) {
        threads.emplace_back([&, t] {
            try {
                body(t);
            } catch (...) {
                std::lock_guard lock(mu);
                if (!error) error = std::current_exception();
            }
        });
    }
    for (auto& t : threads) t.join();
    if (error) std::rethrow_exception(error);
}

NodeRows NodeRows::even(const os::CpuTopology& topo) {
    NodeRows out;
    for (const os::CpuL3Group& g : topo.l3_groups) {
        if (g.physical_cpu_ids.empty()) continue;
        auto it = std::ranges::find(out.nodes, g.numa_node);
        if (it == out.nodes.end()) {
            out.nodes.push_back(g.numa_node);
            out.cpus.emplace_back();
            it = out.nodes.end() - 1;
        }
        auto& cpus = out.cpus[static_cast<std::size_t>(it - out.nodes.begin())];
        cpus.insert(cpus.end(), g.physical_cpu_ids.begin(), g.physical_cpu_ids.end());
    }
    if (out.nodes.empty()) {
        out.nodes.push_back(0);
        out.cpus.emplace_back();
    }
    if (topo.cgroup_cpu_quota > 0) {
        const auto most = static_cast<std::size_t>(std::max(1, topo.cgroup_cpu_quota / out.parts()));
        for (auto& cpus : out.cpus) cpus.resize(std::min(cpus.size(), most));
    }
    for (int p = 1; p <= out.parts(); ++p) out.end.push_back(static_cast<double>(p) / out.parts());
    return out;
}

int NodeRows::row_begin(int rows, int part) const noexcept {
    return expert_row_begin(rows, end, part);
}

NodePages::NodePages(const NodeRows& split) : split_(split), pieces_(static_cast<std::size_t>(split.parts())) {}

void NodePages::add_matrix(std::size_t start, int rows, std::size_t row_bytes) {
    // A page belongs to the node whose rows start in it.
    for (int q = 0; q < split_.parts(); ++q) {
        const std::size_t a = start + row_bytes * split_.row_begin(rows, q);
        const std::size_t b = start + row_bytes * split_.row_begin(rows, q + 1);
        const Piece piece{math::align_up(a, k_page), math::align_up(b, k_page)};
        if (piece.begin < piece.end) pieces_[static_cast<std::size_t>(q)].push_back(piece);
    }
}

void NodePages::touch(std::byte* base, bool keep_bytes) const {
    const auto parts = static_cast<std::size_t>(split_.parts());
    std::vector<std::pair<int, int>> touchers;  // part, cpu (-1: anywhere)
    for (int q = 0; q < split_.parts(); ++q) {
        const auto& cpus = split_.cpus[static_cast<std::size_t>(q)];
        if (cpus.empty()) touchers.emplace_back(q, -1);
        for (const int c : cpus) touchers.emplace_back(q, c);
    }
    std::vector<std::atomic<std::size_t>> next(parts);
    // Pages bound to a node that has no room would end in the out-of-memory killer; unbound ones go to the other node.
    std::vector<char> has_room(parts, 0);
    for (std::size_t q = 0; !keep_bytes && parts > 1 && q < parts; ++q) {
        std::size_t need = k_ram_floor / parts;
        for (const Piece& p : pieces_[q]) need += p.end - p.begin;
        has_room[q] = os::numa_node_free_bytes(split_.nodes[q]) >= need;
    }
    run_threads(static_cast<int>(touchers.size()), [&](int t) {
        const auto [part, cpu] = touchers[static_cast<std::size_t>(t)];
        const auto q = static_cast<std::size_t>(part);
        if (cpu >= 0) (void)os::pin_current_thread(std::span<const int>(&cpu, 1));
        if (has_room[q] != 0) (void)bind_new_pages(split_.nodes[q]);
        for (std::size_t i; (i = next[q].fetch_add(1)) < pieces_[q].size();) {
            for (std::size_t at = pieces_[q][i].begin; at < pieces_[q][i].end; at += k_page) {
                auto* page = reinterpret_cast<volatile unsigned char*>(base + at);
                if (keep_bytes) {
                    (void)*page;
                } else {
                    *page = 0;
                }
            }
        }
    });
}

void NodePages::place(std::byte* base, std::size_t bytes) const {
#ifndef _WIN32
    (void)::madvise(base, bytes, MADV_NOHUGEPAGE);
#else
    (void)bytes;
#endif
    touch(base, false);
}

double NodePages::misplaced(std::byte* base) const {
#ifdef _WIN32
    (void)base;
    return -1.0;
#else
    std::size_t wrong = 0, known = 0;
    for (std::size_t q = 0; q < pieces_.size(); ++q) {
        const std::size_t step = std::max<std::size_t>(1, pieces_[q].size() / 1000);
        for (std::size_t i = 0; i < pieces_[q].size(); i += step) {
            const Piece& p = pieces_[q][i];
            void* const at = base + p.begin + (p.end - p.begin) / k_page * (i % 7) / 7 * k_page;
            // move_pages would answer for all at once, but containers forbid it even with SYS_NICE.
            constexpr unsigned long k_mpol_f_node = 1, k_mpol_f_addr = 2;
            int node = -1;
            if (::syscall(SYS_get_mempolicy, &node, nullptr, 0ul, at, k_mpol_f_node | k_mpol_f_addr) != 0) continue;
            ++known;
            wrong += node != split_.nodes[q];
        }
    }
    return known == 0 ? -1.0 : static_cast<double>(wrong) / static_cast<double>(known);
#endif
}

}  // namespace seppia::models
