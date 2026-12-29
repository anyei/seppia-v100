#pragma once

#include "core/os.h"

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace seppia::models {

void run_threads(int count, const std::function<void(int)>& body);  // the first exception comes back to the caller

// While it lives, new pages of this thread come from this CPU node (threads started meanwhile inherit that); below 0 nothing changes. For
// the small buffers that card and CPUs share: away from the card's node every look across costs more, and which one they got was chance (measured on a
// machine with two nodes: 10 % of the writing speed). A container needs SYS_NICE for it; without, or with one node, nothing changes.
class PagesOnNode {
  public:
    explicit PagesOnNode(int node) noexcept;
    ~PagesOnNode();
    PagesOnNode(const PagesOnNode&) = delete;
    PagesOnNode& operator=(const PagesOnNode&) = delete;

  private:
    int old_mode_ = -1;  // -1: nothing to put back
    unsigned long old_nodes_ = 0;
};

// Every expert's rows are divided over the CPU nodes, so that all nodes work on every expert, each from its own memory.
struct NodeRows {
    std::vector<int> nodes;           // CPU node of each part
    std::vector<std::vector<int>> cpus;  // its physical cores
    std::vector<double> end;          // running share; the last is 1

    static NodeRows even(const os::CpuTopology& topo);
    int parts() const noexcept { return static_cast<int>(nodes.size()); }
    int row_begin(int rows, int part) const noexcept;  // part == parts(): rows
};

// Which node gets which pages of a buffer that holds matrices whose rows are divided like this.
class NodePages {
  public:
    explicit NodePages(const NodeRows& split);
    void add_matrix(std::size_t start, int rows, std::size_t row_bytes);
    // Touches every page on its node: the first thread that touches a page decides where it is. The buffer must be new and must
    // not have huge pages (one would straddle the parts of two nodes). keep_bytes: only read it, which fills in the page table.
    void touch(std::byte* base, bool keep_bytes) const;
    // The same for a new buffer that may have been made for huge pages.
    void place(std::byte* base, std::size_t bytes) const;
    // Share of the pages that are not on their node, from about 1,000 pages per part; negative if the system does not say.
    double misplaced(std::byte* base) const;

  private:
    struct Piece {
        std::size_t begin;
        std::size_t end;
    };
    const NodeRows& split_;
    std::vector<std::vector<Piece>> pieces_;
};

}  // namespace seppia::models
