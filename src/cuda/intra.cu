// Extracted from UNG/codes/src/tagore_graph_builder.cu, FastGrnnd path.
#include "../internal.h"
#include "nn_descent.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace pang {
namespace {
struct TagoreBuildResult {
   Ids graph;
   Id graph_stride = 0;
   double h2d_ms = 0, convert_ms = 0, memset_ms = 0, gnn_ms = 0, prune_ms = 0, d2h_ms = 0;
};
struct TagoreBatchBuildResult {
   std::vector<TagoreBuildResult> groups;
   double batch_pack_ms = 0, batch_alloc_ms = 0, batch_free_ms = 0;
};
struct TagoreCudaRuntimeConfig {
   Id requested_streams, warps, pipeline_submit_points = 1;
};

void ck(cudaError_t err, const char *what)
{
   if (err != cudaSuccess)
      throw std::runtime_error(std::string("TagoreCuda CUDA error at ") + what + ": " + cudaGetErrorString(err));
}

float compute_norm_factor(const float *data, uint32_t num_points, uint32_t dim)
{
   if (num_points == 0 || dim == 0)
      return 1.0f;
   float tmp_ave = 0.0f;
   for (uint32_t i = 0; i < dim; ++i)
      tmp_ave += std::abs(data[i]);
   tmp_ave /= static_cast<float>(dim);
   float norm_factor = 1.0f;
   while (tmp_ave < 0.5f && tmp_ave > 0.0f)
   {
      tmp_ave *= 10.0f;
      norm_factor *= 10.0f;
   }
   while (tmp_ave > 5.0f)
   {
      tmp_ave /= 10.0f;
      norm_factor /= 10.0f;
   }
   return norm_factor;
}

double elapsed_ms(std::chrono::high_resolution_clock::time_point start)
{
   return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
}

float cuda_event_elapsed_ms(cudaEvent_t start, cudaEvent_t stop, const char *what)
{
   float ms = 0.0f;
   ck(cudaEventElapsedTime(&ms, start, stop), what);
   return ms;
}

__global__ void convert_float_to_half_kernel(const float *data, half *data_half, size_t total, float norm_factor)
{
   const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
   const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
   for (size_t i = tid; i < total; i += stride)
      data_half[i] = __float2half(data[i] * norm_factor);
}

__global__ void compact_graph_rows_kernel(const unsigned *src_graph,
                                          uint32_t *dst_graph,
                                          uint32_t num_points,
                                          uint32_t src_stride,
                                          uint32_t dst_stride,
                                          uint32_t final_degree)
{
   const uint32_t row_id = blockIdx.x;
   const uint32_t tid = threadIdx.x;
   if (row_id >= num_points)
      return;

   const unsigned *src = src_graph + static_cast<size_t>(row_id) * src_stride;
   uint32_t *dst = dst_graph + static_cast<size_t>(row_id) * dst_stride;
   const uint32_t degree = min(static_cast<uint32_t>(src[0]), final_degree);
   if (tid == 0)
      dst[0] = degree;
   for (uint32_t j = tid; j < final_degree; j += blockDim.x)
      dst[1 + j] = j < degree ? src[1 + j] : row_id;
}

__global__ void compute_center_half_kernel(const float *data, half *center_half,
                                           uint32_t num_points, uint32_t dim, float norm_factor)
{
   const uint32_t d = blockIdx.x;
   float sum = 0.0f;
   for (uint32_t i = threadIdx.x; i < num_points; i += blockDim.x)
      sum += data[static_cast<size_t>(i) * dim + d];

   __shared__ float partial[256];
   partial[threadIdx.x] = sum;
   __syncthreads();

   for (uint32_t offset = blockDim.x / 2; offset > 0; offset >>= 1)
   {
      if (threadIdx.x < offset)
         partial[threadIdx.x] += partial[threadIdx.x + offset];
      __syncthreads();
   }

   if (threadIdx.x == 0)
      center_half[d] = __float2half((partial[0] / static_cast<float>(num_points)) * norm_factor);
}

__global__ void build_sampled_reverse_kernel(const unsigned *graph,
                                             unsigned *sampled_reverse,
                                             unsigned *sampled_reverse_num,
                                             unsigned num_points,
                                             unsigned k,
                                             unsigned outgoing_sample_limit,
                                             unsigned reverse_cap)
{
   const unsigned src = blockIdx.x * blockDim.x + threadIdx.x;
   if (src >= num_points)
      return;
   const unsigned degree = min(graph[static_cast<size_t>(src) * k], k > 0 ? k - 1 : 0);
   const unsigned limit = min(degree, outgoing_sample_limit);
   for (unsigned j = 0; j < limit; ++j)
   {
      const unsigned dst = graph[static_cast<size_t>(src) * k + 1 + j];
      if (dst >= num_points || dst == src)
         continue;
      const unsigned pos = atomicAdd(&sampled_reverse_num[dst], 1);
      if (pos < reverse_cap)
         sampled_reverse[static_cast<size_t>(dst) * reverse_cap + pos] = src;
   }
}


#include "prune_wavefront.cuh"

void launch_fast_grnnd_prune_impl(unsigned *graph_dev, const half *data_dev,
    const float *nei_distance, unsigned num_points, unsigned dim, unsigned k,
    unsigned final_degree, float alpha, cudaStream_t stream,
    unsigned *sampled_reverse, unsigned *sampled_reverse_num, unsigned warps)
{
   const unsigned forward_cap = std::min(k - 1, 2 * final_degree);
   const unsigned reverse_cap = final_degree;
   ck(cudaMemsetAsync(sampled_reverse_num, 0, size_t(num_points) * sizeof(unsigned), stream),
      "reset reverse counts");
   const int threads = 256;
   const int blocks = (num_points + threads - 1) / threads;
   build_sampled_reverse_kernel<<<blocks, threads, 0, stream>>>(graph_dev, sampled_reverse,
         sampled_reverse_num, num_points, k, forward_cap, reverse_cap);
   fast_grnnd_prune_wavefront_kernel<<<num_points, 32 * warps, 0, stream>>>(graph_dev,
         data_dev, nei_distance, sampled_reverse, sampled_reverse_num, num_points,
         dim, k, final_degree, forward_cap, reverse_cap, alpha);
   ck(cudaGetLastError(), "FastGrnnd RUC launch");
}
#include "continuous_supply.cuh"
} // namespace

// uni_nav_graph_special_blocks.cpp: pack direct members and translate local rows.
void build_cuda(const Data& base, const Graph& points, Graph& intra, const BuildOptions& cfg)
{
   if (base.dim > DIM_SIZE) throw std::invalid_argument("CUDA supports up to 1024 dimensions");
   // Tagore tiles the feature dimension. Padding adds no squared distance.
   const Id dim = ((base.dim + SS - 1) / SS) * SS;
   Ids ids, sizes;
   for (Id b = 1; b < points.size(); ++b) {
      if (points[b].size() <= 128) {
         build_local(base, points[b], intra, cfg);
         continue;
      }
      if (points[b].size() > UINT32_MAX / dim)
         throw std::overflow_error("block too large for CUDA row offsets");
      ids.push_back(b);
      sizes.push_back(points[b].size());
   }
   const TagoreCudaRuntimeConfig runtime{cfg.streams, cfg.warps};
   auto batch = build_tagore_fast_grnnd_cuda_pipeline(sizes,
       [&](size_t group, float* dst) {
          for (Id p : points[ids[group]]) {
             std::copy_n(base.row(p), base.dim, dst);
             std::fill(dst + base.dim, dst + dim, 0.f);
             dst += dim;
          }
       }, cfg.batch_points, dim, K_SIZE, cfg.degree, cfg.iterations, cfg.alpha, runtime);
   for (size_t i = 0; i < ids.size(); ++i) {
      const auto& members = points[ids[i]];
      const auto& result = batch.groups[i];
      for (size_t j = 0; j < members.size(); ++j) {
         const Id* row = result.graph.data() + j * result.graph_stride;
         if (row[0] > cfg.degree) throw std::runtime_error("invalid CUDA degree");
         auto& neighbors = intra[members[j]];
         for (Id t = 1; t <= row[0]; ++t) {
            if (row[t] >= members.size()) throw std::runtime_error("invalid CUDA neighbor");
            Id q = members[row[t]];
            if (q != members[j] && std::find(neighbors.begin(), neighbors.end(), q) == neighbors.end())
               neighbors.push_back(q);
         }
      }
      ensure_reachable(members, intra, cfg.degree);
   }
   // Stage durations overlap across streams. Report sums separately from wall time.
   double transfers = 0, descent = 0, prune = 0;
   for (const auto& result : batch.groups) {
      transfers += result.h2d_ms + result.d2h_ms;
      descent += result.convert_ms + result.memset_ms + result.gnn_ms;
      prune += result.prune_ms;
   }
   std::cout << "gpu_blocks=" << ids.size() << " streams=" << cfg.streams
             << " window_points=" << cfg.batch_points << " RUC_warps=" << cfg.warps
             << " pack_ms=" << batch.batch_pack_ms
             << " alloc_ms=" << batch.batch_alloc_ms << " free_ms=" << batch.batch_free_ms
             << " sum_copy_ms=" << transfers << " sum_descent_ms=" << descent
             << " sum_prune_ms=" << prune << std::endl;
}
} // namespace pang
