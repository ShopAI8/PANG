#include "internal.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace pang {
float Data::distance(Id id, const float* query) const {
    const float* x = row(id);
    float sum = 0;
    #pragma omp simd reduction(+:sum)
    for (Id j = 0; j < dim; ++j) {
        float diff = x[j] - query[j];
        sum += diff * diff;
    }
    return sum;
}

void Data::validate() const {
    if (!dim || labels.empty() || labels.size() >= UINT32_MAX ||
        vectors.size() != labels.size() * dim)
        throw std::invalid_argument("invalid base shape");
    for (const auto& row : labels)
        if (row.empty() || !std::is_sorted(row.begin(), row.end()) ||
            std::adjacent_find(row.begin(), row.end()) != row.end())
            throw std::invalid_argument("base labels must be nonempty and strictly increasing");
    for (float x : vectors)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite base coordinate");
}

void BuildOptions::validate() const {
    if (!degree || !kappa || !delta || !threads || !construction_list ||
        !(alpha >= 1) || !std::isfinite(alpha))
        throw std::invalid_argument("invalid graph parameters");
    if (construction_list >= INT32_MAX || inter_ef >= INT32_MAX || inter_ef < kappa ||
        delta >= INT32_MAX || degree >= INT32_MAX)
        throw std::invalid_argument("invalid queue widths or inter_ef < kappa");
    if (gpu && (degree > 64 || !streams || streams > 16 || !batch_points ||
                !iterations || iterations % 2 || (warps != 1 && warps != 2 && warps != 4 && warps != 8)))
        throw std::invalid_argument("invalid CUDA parameters");
#ifndef PANG_CUDA
    if (gpu) throw std::invalid_argument("CUDA support was not compiled");
#endif
}


// From UNG/codes/vamana/vamana.cpp. Local graphs use the original vector
// IDs directly. Each worker owns its search scratch and one whole graph.
void iterate_to_fixed_point(const Data& data, const Graph& graph, Id entry,
                            const float* query, SearchQueue& search_queue,
                            std::vector<Candidate>* expanded_list, Id target_id)
{
   thread_local Ids visited;
   thread_local Id epoch = 0;
   if (++epoch == 0 || visited.size() != data.labels.size()) {
      visited.assign(data.labels.size(), 0);
      epoch = 1;
   }
   search_queue.clear();
   if (expanded_list) expanded_list->clear();
   search_queue.insert(entry, data.distance(entry, query));
   visited[entry] = epoch;
   while (search_queue.has_unexpanded_node())
   {
      const Candidate cur = search_queue.get_closest_unexpanded();
      if (expanded_list && target_id != cur.id)
         expanded_list->push_back(cur);
      const auto& neighbors = graph[cur.id];
      for (size_t i = 0; i < neighbors.size(); ++i)
      {
         const Id neighbor = neighbors[i];
         if (visited[neighbor] == epoch) continue;
         visited[neighbor] = epoch;
         search_queue.insert(neighbor, data.distance(neighbor, query));
      }
   }
}

namespace {
void prune_neighbors(const Data& data, Id id, std::vector<Candidate>& candidates,
                     Ids& pruned_list, const BuildOptions& cfg)
{
      pruned_list.clear();
      pruned_list.reserve(cfg.degree);
      // init candidates
      std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b)
                { return a.distance < b.distance; });
      auto candidate_size = std::min<size_t>(candidates.size(), 750);

      // init occlude factor
      std::vector<float> occlude_factor;
      occlude_factor.clear();
      occlude_factor.insert(occlude_factor.end(), candidate_size, 0.0f);

      // prune neighbors
      float cur_alpha = 1;
      while (cur_alpha <= cfg.alpha && pruned_list.size() < cfg.degree)
      {
         for (size_t i = 0; i < candidate_size && pruned_list.size() < cfg.degree; ++i)
         {
            if (occlude_factor[i] > cur_alpha)
               continue;

            // set to float::max so that is not considered again
            occlude_factor[i] = std::numeric_limits<float>::max();
            if (candidates[i].id != id)
               pruned_list.push_back(candidates[i].id);

            // update occlude factor for the following candidates
            for (auto j = i + 1; j < candidate_size; ++j)
            {
               if (occlude_factor[j] > cfg.alpha)
                  continue;
               auto distance_ij = data.distance(candidates[i].id, data.row(candidates[j].id));
               occlude_factor[j] = (distance_ij == 0) ? std::numeric_limits<float>::max()
                                                      : std::max(occlude_factor[j], candidates[j].distance / distance_ij);
            }
         }
         cur_alpha *= 1.2f;
      }
   }

void inter_insert(const Data& data, Graph& graph, Id src, const Ids& src_neighbors,
                  const BuildOptions& cfg)
{
   for (Id dst : src_neighbors)
   {
      auto& dst_neighbors = graph[dst];
      if (std::find(dst_neighbors.begin(), dst_neighbors.end(), src) != dst_neighbors.end())
         continue;
      if (dst_neighbors.size() < size_t(1.3f * cfg.degree)) {
         dst_neighbors.push_back(src);
         continue;
      }
      std::vector<Candidate> candidates;
      candidates.reserve(dst_neighbors.size() + 1);
      for (Id neighbor : dst_neighbors)
         candidates.emplace_back(neighbor, data.distance(dst, data.row(neighbor)));
      candidates.emplace_back(src, data.distance(dst, data.row(src)));
      prune_neighbors(data, dst, candidates, dst_neighbors, cfg);
   }
}
} // namespace

// Guarantee reachability from any sampled entry even for duplicate coordinates.
// Reserve one existing degree slot for a directed cycle in DFS order.
void ensure_reachable(const Ids& points, Graph& graph, Id degree) {
    if (points.size() < 2) return;
    Ids order, stack;
    std::unordered_set<Id> seen;
    size_t components = 0;
    for (Id root : points) {
        if (seen.count(root)) continue;
        ++components;
        stack.push_back(root);
        while (!stack.empty()) {
            Id p = stack.back();
            stack.pop_back();
            if (!seen.insert(p).second) continue;
            order.push_back(p);
            for (auto it = graph[p].rbegin(); it != graph[p].rend(); ++it)
                if (!seen.count(*it)) stack.push_back(*it);
        }
    }
    // Preserve the original graph whenever every point can reach the
    // root and the root can reach every point.
    if (components == 1) {
        std::unordered_map<Id, Ids> incoming;
        for (Id p : points)
            for (Id q : graph[p]) incoming[q].push_back(p);
        seen.clear();
        stack.push_back(points.front());
        while (!stack.empty()) {
            Id p = stack.back();
            stack.pop_back();
            if (!seen.insert(p).second) continue;
            for (Id q : incoming[p])
                if (!seen.count(q)) stack.push_back(q);
        }
        if (seen.size() == points.size()) return;
    }
    for (size_t i = 0; i < order.size(); ++i) {
        auto& row = graph[order[i]];
        Id next = order[(i + 1) % order.size()];
        if (std::find(row.begin(), row.end(), next) != row.end()) continue;
        if (row.size() == degree) row.pop_back();
        row.push_back(next);
    }
}

void build_local(const Data& data, const Ids& points, Graph& graph, const BuildOptions& cfg) {
    if (points.size() <= size_t(cfg.degree) + 1) {
        for (Id p : points)
            for (Id q : points) if (q != p) graph[p].push_back(q);
        return;
    }
    std::vector<float> center(data.dim, 0);
    for (Id p : points)
        for (Id d = 0; d < data.dim; ++d) center[d] += data.row(p)[d];
    for (auto& v : center) v /= points.size();
    Id entry = points.front();
    float min_dist = data.distance(entry, center.data());
    for (Id p : points) {
        float dist = data.distance(p, center.data());
        if (dist < min_dist) { entry = p; min_dist = dist; }
    }
    SearchQueue queue;
    queue.reserve(cfg.construction_list);
    std::vector<Candidate> candidates;
    for (Id id : points) {
        iterate_to_fixed_point(data, graph, entry, data.row(id), queue, &candidates, id);
        prune_neighbors(data, id, candidates, graph[id], cfg);
        inter_insert(data, graph, id, graph[id], cfg);
    }
    for (Id id : points) {
        if (graph[id].size() <= cfg.degree) continue;
        candidates.clear();
        for (Id q : graph[id]) candidates.emplace_back(q, data.distance(id, data.row(q)));
        prune_neighbors(data, id, candidates, graph[id], cfg);
    }
    ensure_reachable(points, graph, cfg.degree);
}
} // namespace pang
