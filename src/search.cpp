#include "internal.h"
#include "ung_special_candidate_queue.h"
#include <algorithm>
#include <random>
#include <stdexcept>

namespace pang {
namespace {
// Reuse per-thread buffers, keeping the discovery flags separate from the
// distance cache. A vector scored for seed selection may still be reached later.
struct Scratch {
    Id epoch = 0;
    Ids regular, block, scored;
    std::vector<float> distance;
    SpecialCandidateQueue queue;
    void reset(size_t n, Id capacity) {
        if (++epoch == 0 || scored.size() != n) {
            epoch = 1;
            regular.assign(n, 0);
            block.assign(n, 0);
            scored.assign(n, 0);
            distance.resize(n);
        }
        queue.reset(capacity);
    }
};
} // namespace

// Single-layer containment path of uni_nav_graph_search_backend.cpp.
Stats TrieBlock::search(const float* query, const Ids& labels, SearchOptions opt) const {
    if (!query || !opt.k || !opt.sigma || opt.capacity < opt.k ||
        !std::is_sorted(labels.begin(), labels.end()) ||
        std::adjacent_find(labels.begin(), labels.end()) != labels.end())
        throw std::invalid_argument("invalid query, labels or search limits");
    Stats s;
    const auto start = Clock::now();
    auto entries = entry_groups(labels);
    s.entries = entries.size();
    s.entry_ms = elapsed(start);

    const auto cover_start = Clock::now();
    std::vector<uint8_t> allowed(blocks.size());
    Ids block_order;
    for (Id b = 1; b < blocks.size(); ++b) {
        const auto& root = blocks[b].root_labels;
        if (std::includes(root.begin(), root.end(), labels.begin(), labels.end())) {
            allowed[b] = 1;
            block_order.push_back(b);
        }
    }
    s.authorized = block_order.size();
    s.cover_ms = elapsed(cover_start);

    const auto setup_start = Clock::now();
    thread_local Scratch cache;
    cache.reset(owner.size(), opt.capacity);
    auto& queue = cache.queue;
    auto score_distance = [&](Id p, bool entry) {
        if (cache.scored[p] != cache.epoch) {
            cache.scored[p] = cache.epoch;
            cache.distance[p] = base.distance(p, query);
            if (entry) ++s.entry_calcs;
            else ++s.graph_calcs;
        }
        return cache.distance[p];
    };

    // Algorithm 1. The paper draws one unseen point per group per round.
    // The supplied experiment instead samples evenly spaced group landmarks.
    std::vector<std::vector<SpecialSearchCandidate>> by_block(blocks.size());
    std::vector<size_t> keep(blocks.size());
    std::mt19937 rng(opt.seed);
    for (Id b : block_order) {
        const Block& block = blocks[b];
        const auto& members = block.groups;
        auto& candidates = by_block[b];
        auto sample = [&](Id p) {
            candidates.push_back({p, score_distance(p, true), 1});
            ++s.seeds;
        };
        if (opt.block_seeds) {
            Id previous = 0;
            for (size_t j = 0; j < opt.block_seeds; ++j) {
                const Id g = members[j * members.size() / opt.block_seeds];
                if (g != previous) sample(groups[g].points.front());
                previous = g;
            }
        } else {
            // A partial Fisher-Yates shuffle avoids copying large groups.
            std::unordered_map<Id, std::unordered_map<Id, Id>> swaps;
            for (Id round = 0; candidates.size() < opt.sigma; ++round) {
                const size_t before = candidates.size();
                for (Id g : members) {
                    const auto& pts = groups[g].points;
                    if (round >= pts.size()) continue;
                    if (pts.size() == 1) sample(pts.front());
                    else {
                        auto& map = swaps[g];
                        Id j = std::uniform_int_distribution<Id>(round, pts.size() - 1)(rng);
                        sample(pts[map.count(j) ? map.at(j) : j]);
                        map[j] = map.count(round) ? map.at(round) : round;
                    }
                    if (candidates.size() == opt.sigma) break;
                }
                if (before == candidates.size()) break;
            }
        }
        size_t cap = allowed[block.parent] ? opt.child_keep : opt.frontier_keep;
        keep[b] = cap ? cap : candidates.size();
    }
    auto seeds = select_block_seed_candidates(by_block, block_order, keep, opt.capacity);
    for (auto seed : seeds) cache.block[seed.id] = cache.epoch;
    queue.initialize(seeds);

    std::vector<SpecialSearchCandidate> other;
    other.reserve(entries.size());
    for (Id g : entries) {
        const auto& group = groups[g];
        // Eq. 9: membership in Bq excludes a PMS even if its seeds are
        // subsequently evicted from the bounded result heap.
        if (allowed[group.block]) continue;
        ++s.residual;
        const size_t take = std::min<size_t>(opt.sigma, group.points.size());
        for (size_t j = 0; j < take; ++j) {
            Id p = group.points[j];
            cache.regular[p] = cache.epoch;
            other.push_back({p, score_distance(p, true), 0});
        }
    }
    if (other.size() > opt.capacity) {
        auto last = other.begin() + opt.capacity;
        std::nth_element(other.begin(), last, other.end(), special_candidate_less);
        other.resize(opt.capacity);
    }
    std::sort(other.begin(), other.end(), special_candidate_less);

    // Algorithm 2. A base edge may promote its target. The original queue
    // disables a pending base expansion on promotion and ranks results by L2.
    auto visit_neighbor = [&](Id p, bool from_block) {
        const bool block = allowed[owner[p]];
        if (from_block && !block) return;
        auto& visited = block ? cache.block : cache.regular;
        if (visited[p] == cache.epoch) return;
        visited[p] = cache.epoch;
        if (!from_block && block) ++s.promotions;
        queue.insert(p, score_distance(p, false), block);
    };
    auto expand_block = [&](Id p) {
        const size_t count = opt.intra_cap ? std::min<size_t>(opt.intra_cap, intra[p].size())
                                           : intra[p].size();
        s.intra += count;
        for (size_t i = 0; i < count; ++i) visit_neighbor(intra[p][i], true);
        for (Id q : inter[p]) {
            ++s.inter;
            visit_neighbor(q, true);
        }
    };
    if (opt.preexpand) {
        Ids expanded(blocks.size());
        std::vector<SpecialSearchCandidate> states;
        for (const auto& seed : seeds) {
            if (expanded[owner[seed.id]]++ >= opt.preexpand) continue;
            states.push_back(seed);
            expand_block(seed.id);
            ++s.expanded;
        }
        queue.mark_expanded_states(states);
    }
    for (auto c : other) queue.insert(c.id, c.distance, 0);
    s.setup_ms = elapsed(setup_start);

    const auto graph_start = Clock::now();
    SpecialSearchCandidate cur;
    while (queue.pop_closest_unexpanded(cur)) {
        ++s.expanded;
        if (cur.free()) expand_block(cur.id);
        else {
            s.regular += regular[cur.id].size();
            for (Id q : regular[cur.id]) visit_neighbor(q, false);
        }
    }
    s.graph_ms = elapsed(graph_start);
    for (const auto& c : queue.sorted_results()) {
        s.result.push_back(c.id);
        if (s.result.size() == opt.k) break;
    }
    s.total_ms = elapsed(start);
    return s;
}
} // namespace pang
