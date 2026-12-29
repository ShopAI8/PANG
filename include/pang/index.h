#pragma once
#include <cstdint>
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace pang {
using Id = uint32_t;
using Ids = std::vector<Id>;
using Graph = std::vector<Ids>;

struct Data {
    Id dim = 0;
    std::vector<float> vectors;
    std::vector<Ids> labels;
    const float* row(Id i) const { return vectors.data() + size_t(i) * dim; }
    float distance(Id id, const float* query) const;
    void validate() const;
};

struct BuildOptions {
    Id tau = 500, degree = 32, delta = 4, kappa = 4;
    Id construction_list = 100, threads = 8, inter_ef = 32;
    float alpha = 1.2f;
    bool gpu = false;
    Id streams = 4, batch_points = 32768, warps = 4, iterations = 4;
    void validate() const;
};

struct SearchOptions {
    Id k = 10, capacity = 100, sigma = 8, seed = 42;
    // Zero disables the corresponding limit. The original experiment used
    // different budgets for frontier and descendant blocks.
    Id block_seeds = 0, frontier_keep = 0, child_keep = 0, preexpand = 0, intra_cap = 0;
};

struct Stats {
    double entry_ms = 0, cover_ms = 0, setup_ms = 0, graph_ms = 0, total_ms = 0;
    size_t regular = 0, intra = 0, inter = 0, entry_calcs = 0, graph_calcs = 0;
    size_t entries = 0, residual = 0, authorized = 0, seeds = 0, promotions = 0;
    size_t expanded = 0;
    Ids result;
};

struct Group {
    Id parent = 0, block = 0;
    Ids points, children;
};

struct Block {
    Id parent = 0;
    Ids root_labels, groups, children;
};

// The base must remain alive and unchanged for the lifetime of the index.
// All point IDs refer to input rows. Group and block IDs are one-based.
class TrieBlock {
public:
    explicit TrieBlock(const Data& data, BuildOptions options = {});
    TrieBlock(Data&&, BuildOptions = {}) = delete;
    Stats search(const float* query, const Ids& sorted_labels, SearchOptions options) const;
    Ids entry_groups(const Ids& sorted_labels) const;
    const std::vector<Group>& label_groups() const { return groups; }
    const std::vector<Block>& prefix_blocks() const { return blocks; }
    size_t node_count() const { return nodes_.size(); }
    const Graph& level_zero() const { return regular; }
    const Graph& intra_block() const { return intra; }
    const Graph& cross_block() const { return inter; }

private:
    struct Node {
        Id label = 0, parent_id = UINT32_MAX, first_child = 0, child_count = 0;
        Id terminal_group_id = 0;
    };
    const Data& base;
    BuildOptions config;
    std::vector<Node> nodes_;
    // Cache the first branch or terminal below a pivot in its posting.
    struct Posting { Id parent, branch, terminal; };
    std::unordered_map<Id, std::vector<Posting>> label_postings_;
    Ids child_ids_, descent_;
    void build_trie();
    void collect_special_block_members(Id root, Block& block, const Ids& node_to_block) const;
    Ids labels_for_node(Id node_id) const;
    Id child_node_id(Id i, size_t j) const { return child_ids_[nodes_[i].first_child + j]; }
    std::vector<Group> groups{1};
    std::vector<Block> blocks{1};
    Ids owner;
    Graph regular, intra, inter;
    void partition();
    void build_regular();
    void build_inter(const Graph& points);
};
} // namespace pang
