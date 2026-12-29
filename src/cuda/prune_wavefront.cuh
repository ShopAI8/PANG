__device__ __forceinline__ float prune_warp_l2(const half *values, unsigned a, unsigned b, unsigned dim)
{
   float acc = 0.0f;
   for (unsigned d = threadIdx.x % 32; d < dim; d += 32)
   {
      const float va = __half2float(values[static_cast<size_t>(a) * dim + d]);
      const float vb = __half2float(values[static_cast<size_t>(b) * dim + d]);
      const float diff = va - vb;
      acc += diff * diff;
   }
   for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_down_sync(0xffffffff, acc, offset);
   return acc;
}

// Same comparison network and strict-distance comparison as Tagore's original
// bitonic_sort_id_and_dis; only lane mapping and synchronization scope change.
__device__ __forceinline__ void prune_warp_sort(float *dist, unsigned *ids, unsigned len)
{
   const unsigned lane = threadIdx.x % 32;
   for (unsigned stride = 1; stride < len; stride <<= 1)
      for (unsigned step = stride; step > 0; step >>= 1)
      {
         for (unsigned i = lane; i < len / 2; i += 32)
         {
            const unsigned a = 2 * step * (i / step), b = i % step;
            const unsigned u = step == stride ? a + step - 1 - b : a + b;
            const unsigned d = a + b + step;
            if (d < len && dist[u] > dist[d])
            {
               const float value = dist[u]; dist[u] = dist[d]; dist[d] = value;
               const unsigned id = ids[u]; ids[u] = ids[d]; ids[d] = id;
            }
         }
         __syncwarp();
      }
}

// Adapt the candidate-level wavefront in Tagore/src/Tagore_src.cu::Filter_path:
// accept the first surviving candidate, cache that pivot, then let independent
// warps filter the remaining candidates before the next acceptance step.
// Keep FastGrnnd's candidate collection/order, FP32 accumulation over half input,
// strict alpha test, output degree and row layout. This is a Filter adaptation,
// not Tagore's path-based Collect or its reverse-edge Store procedure.
__device__ __forceinline__ float prune_reduce_l2(float acc)
{
   for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
   return acc;
}

__device__ __forceinline__ bool prune_pivot_reject(const half *pivot, const half *values,
                                                   unsigned dst, unsigned dim,
                                                   float alpha, float source_dist)
{
   const unsigned lane = threadIdx.x % 32;
   const half *candidate = values + static_cast<size_t>(dst) * dim;
   float acc = 0.0f;
   for (unsigned d = lane; d < dim; d += 32)
   {
      const float diff = __half2float(pivot[d]) - __half2float(candidate[d]);
      acc += diff * diff;
   }
   return alpha * prune_reduce_l2(acc) < source_dist;
}

// Warp 0 stably ranks the remaining sorted slots, without moving vectors
// or distances. The first live slot is the next greedy pivot. The CTA
// consumes slots 1..live-1 only after the existing pivot publication barrier.
__device__ __forceinline__ unsigned rank_live_candidates(
    const unsigned *cand, unsigned *slots, unsigned begin, unsigned count,
    unsigned src, unsigned num_points, unsigned lane)
{
   unsigned total = 0;
   for (unsigned base = begin; base < count; base += 32)
   {
      const unsigned i = base + lane;
      const unsigned dst = i < count ? cand[i] : 0xffffffffu;
      const bool valid = dst < num_points && dst != src;
      const unsigned mask = __ballot_sync(0xffffffffu, valid);
      if (valid)
         slots[total + __popc(mask & ((1u << lane) - 1u))] = i;
      total += __popc(mask);
   }
   __syncwarp();
   return total;
}


__global__ void fast_grnnd_prune_wavefront_kernel(unsigned *graph,
                                        const half *values,
                                        const float *nei_distance,
                                        const unsigned *sampled_reverse,
                                        const unsigned *sampled_reverse_num,
                                        unsigned num_points,
                                        unsigned dim,
                                        unsigned k,
                                        unsigned final_degree,
                                        unsigned forward_cap,
                                        unsigned reverse_cap,
                                        float alpha)
{
   const unsigned src = blockIdx.x, tid = threadIdx.x;
   const unsigned warp = tid / 32, lane = tid % 32, warps = blockDim.x / 32;
   if (src >= num_points) return;
   __shared__ unsigned cand[128], final_nei[FINAL_DEGREE_SIZE];
   __shared__ float cand_dist[128];
   __shared__ unsigned count, final_count, next, pivot;
   // The existing builder supports dim <= 1024. Like Tagore Filter_path,
   // cache the accepted pivot once per wave, rather than reload it per warp.
   __shared__ half pivot_values[1024];
   if (tid == 0) { count = 0; final_count = 0; next = 0; }
   __syncthreads();

   // One warp uses the same collection schedule as the independent-point
   // kernel, including the order of forward/reverse atomic insertions.
   if (warp == 0)
   {
      const unsigned out_limit = min(min(graph[static_cast<size_t>(src) * k], k - 1), forward_cap);
      for (unsigned j = lane; j < out_limit; j += 32)
      {
         const unsigned dst = graph[static_cast<size_t>(src) * k + 1 + j];
         if (dst < num_points && dst != src)
         {
            const unsigned pos = atomicAdd(&count, 1);
            if (pos < 128) cand[pos] = dst;
         }
      }
      const unsigned rev_count = reverse_cap ? min(sampled_reverse_num[src], reverse_cap) : 0;
      for (unsigned j = lane; j < rev_count; j += 32)
      {
         const unsigned dst = sampled_reverse[static_cast<size_t>(src) * reverse_cap + j];
         if (dst < num_points && dst != src)
         {
            const unsigned pos = atomicAdd(&count, 1);
            if (pos < 128) cand[pos] = dst;
         }
      }
   }
   __syncthreads();
   if (tid == 0) count = min(count, 128u);
   __syncthreads();
   for (unsigned i = warp; i < count; i += warps)
   {
      const float distance = prune_warp_l2(values, src, cand[i], dim);
      if (lane == 0) cand_dist[i] = distance;
   }
   __syncthreads();
   if (warp == 0)
   {
      prune_warp_sort(cand_dist, cand, count);
      // Read the original sorted slots before any lane marks duplicates.
      unsigned duplicates = 0;
      for (unsigned i = lane + 1; i < count; i += 32)
         if (cand[i] == cand[i - 1]) duplicates |= 1u << (i / 32);
      __syncwarp();
      for (unsigned i = lane + 1; i < count; i += 32)
         if (duplicates & (1u << (i / 32))) cand[i] = 0xffffffffu;
      __syncwarp();
   }
   __syncthreads();

   __shared__ unsigned slots[128], live;
   while (true)
   {
      if (warp == 0)
      {
         const unsigned total = rank_live_candidates(cand, slots, next, count, src, num_points, lane);
         if (lane == 0)
         {
            live = total;
            pivot = 0xffffffffu;
            if (total && final_count < final_degree)
            {
               next = slots[0] + 1;
               pivot = cand[slots[0]];
               final_nei[final_count++] = pivot;
            }
         }
      }
      __syncthreads();
      // CTA-uniform termination, including exhausted/empty candidate sets.
      if (pivot == 0xffffffffu || final_count == final_degree) break;
      for (unsigned d = tid; d < dim; d += blockDim.x)
         pivot_values[d] = values[static_cast<size_t>(pivot) * dim + d];
      __syncthreads();
      // Each candidate is owned by exactly one warp in this wave. Survivors
      // have passed all accepted pivots, so the first survivor is exactly the
      // next candidate accepted by the original ordered greedy procedure.
      const unsigned begin = 1u;
      const unsigned end = live;
      for (unsigned rank = begin + warp; rank < end; rank += warps)
      {
         const unsigned i = slots[rank];
         const unsigned dst = cand[i];
         const bool reject = prune_pivot_reject(pivot_values, values, dst, dim, alpha, cand_dist[i]);
         if (lane == 0 && reject) cand[i] = 0xffffffffu;
      }
      __syncthreads();
   }
   for (unsigned i = tid; i < final_degree; i += blockDim.x)
      graph[static_cast<size_t>(src) * k + 1 + i] = i < final_count ? final_nei[i] : src;
   if (tid == 0) graph[static_cast<size_t>(src) * k] = final_count;
   (void)nei_distance;
}
