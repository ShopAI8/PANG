#include "internal.h"
#include <algorithm>
#include <iostream>

namespace pang {
namespace {
size_t edges(const Graph& graph) {
    size_t n = 0;
    for (const auto& row : graph) n += row.size();
    return n;
}
} // namespace

void TrieBlock::build_regular() {
    #pragma omp parallel for schedule(dynamic, 64) num_threads(config.threads)
    for (size_t i = 1; i < groups.size(); ++i)
        build_local(base, groups[i].points, regular, config);

    // build_cross_edges_generate_trie_source_exact: all child groups
    // compete in a single bounded queue for each source vector.
    #pragma omp parallel for schedule(dynamic, 16) num_threads(config.threads)
    for (size_t i = 1; i < groups.size(); ++i) {
        const auto& g = groups[i];
        if (g.children.empty()) continue;
        SearchQueue out_neighbors;
        out_neighbors.reserve(config.delta);
        for (Id p : g.points) {
            out_neighbors.clear();
            for (Id child : g.children)
                for (Id q : groups[child].points)
                    out_neighbors.insert(q, base.distance(q, base.row(p)));
            for (int j = 0; j < out_neighbors.size(); ++j)
                regular[p].push_back(out_neighbors[j].id);
        }
        // UNG additional edges: repair each missing LPT link with up to
        // delta edges, at most half the budget from one source.
        for (Id child : g.children) {
            const auto& target = groups[child].points;
            bool connected = false;
            for (Id p : g.points) {
                for (Id q : regular[p])
                    if (std::binary_search(target.begin(), target.end(), q)) {
                        connected = true;
                        break;
                    }
                if (connected) break;
            }
            if (connected) continue;
            Id added = 0;
            out_neighbors.reserve(std::max(1u, config.delta / 2));
            for (Id p : g.points) {
                out_neighbors.clear();
                for (Id q : target) out_neighbors.insert(q, base.distance(q, base.row(p)));
                for (int j = 0; j < out_neighbors.size() && added < config.delta; ++j, ++added)
                    regular[p].push_back(out_neighbors[j].id);
                if (added == config.delta) break;
            }
        }
    }
}

// From build_special_edge_overlay and append_cross_edges_from_target_points.
// The kappa budget is independent for every parent-to-child pair.
void TrieBlock::build_inter(const Graph& points) {
    #pragma omp parallel num_threads(config.threads)
    {
        SearchQueue queue;
        queue.reserve(config.inter_ef);
        #pragma omp for schedule(dynamic, 16)
        for (Id p = 0; p < owner.size(); ++p) {
            for (Id child : blocks[owner[p]].children) {
                const Ids& dst = points[child];
                if (points[owner[p]].size() * dst.size() <= 10000) {
                    queue.clear();
                    for (Id q : dst) queue.insert(q, base.distance(q, base.row(p)));
                } else {
                    iterate_to_fixed_point(base, intra, dst.front(), base.row(p), queue);
                }
                const Id count = std::min(config.kappa, Id(queue.size()));
                for (Id j = 0; j < count; ++j) inter[p].push_back(queue[j].id);
            }
        }
    }
}

TrieBlock::TrieBlock(const Data& data, BuildOptions options)
    : base(data), config(options), owner(data.labels.size()), regular(owner.size()),
      intra(owner.size()), inter(owner.size()) {
    config.validate();
    base.validate();
    auto start = Clock::now();
    partition();
    std::cout << "groups=" << groups.size()-1 << " trie_nodes=" << nodes_.size()
              << " blocks=" << blocks.size()-1 << " partition_ms=" << elapsed(start) << std::endl;
    build_regular();
    Graph points(blocks.size());
    size_t members = 0, relations = 0;
    for (Id b = 1; b < blocks.size(); ++b) {
        for (Id g : blocks[b].groups) {
            const auto& ids = groups[g].points;
            points[b].insert(points[b].end(), ids.begin(), ids.end());
        }
        members += points[b].size();
        relations += blocks[b].children.size();
    }
    std::cout << "member_points=" << members << " child_links=" << relations
              << " regular_edges=" << edges(regular) << std::endl;
    auto local_start = Clock::now();
#ifdef PANG_CUDA
    if (config.gpu) build_cuda(base, points, intra, config);
    else
#endif
    {
        #pragma omp parallel for schedule(dynamic) num_threads(config.threads)
        for (Id b = 1; b < blocks.size(); ++b)
            build_local(base, points[b], intra, config);
    }
    std::cout << "intra_edges=" << edges(intra) << " intra_ms=" << elapsed(local_start) << std::endl;
    build_inter(points);
    std::cout << "inter_edges=" << edges(inter) << " build_ms=" << elapsed(start) << std::endl;
}
} // namespace pang
