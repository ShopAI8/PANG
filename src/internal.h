#pragma once
#include "pang/index.h"
#include <chrono>
#include "search_queue.h"

namespace pang {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void iterate_to_fixed_point(const Data&, const Graph&, Id, const float*, SearchQueue&,
                            std::vector<Candidate>* = nullptr, Id = UINT32_MAX);
void build_local(const Data&, const Ids&, Graph&, const BuildOptions&);
void ensure_reachable(const Ids&, Graph&, Id degree);
#ifdef PANG_CUDA
void build_cuda(const Data&, const Graph& block_points, Graph&, const BuildOptions&);
#endif
} // namespace pang
