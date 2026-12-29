// Internal implementation extracted from tagore_continuous_supply.cuh and included by intra.cu.
// BLS and BLP, Section 5.3. Each window owns all live graph slices until its completion event.
namespace {
struct TagoreGnnWorkspace
{
   float *data_float_dev = nullptr;
   float *nei_distance = nullptr;
   float *reverse_distance = nullptr;
   float *data_power_dev = nullptr;
   half *data_dev = nullptr;
   half *center_dev = nullptr;
   unsigned *graph_dev = nullptr;
   unsigned *reverse_graph_dev = nullptr;
   unsigned *reverse_num = nullptr;
   unsigned *reverse_num_old = nullptr;
   unsigned *new_num_global = nullptr;
   unsigned *old_num_global = nullptr;
   unsigned *hybrid_list = nullptr;
   bool *nei_visit = nullptr;
};

void enqueue_tagore_gnn(const TagoreGnnWorkspace &v, uint32_t num_points, uint32_t dim,
                       uint32_t k, uint32_t iterations, float norm_factor, cudaStream_t stream,
                       cudaEvent_t stage_convert_end, cudaEvent_t stage_memset_end)
{
   auto data_float_dev = v.data_float_dev;
   auto nei_distance = v.nei_distance;
   auto reverse_distance = v.reverse_distance;
   auto data_power_dev = v.data_power_dev;
   auto data_dev = v.data_dev;
   auto center_dev = v.center_dev;
   auto graph_dev = v.graph_dev;
   auto reverse_graph_dev = v.reverse_graph_dev;
   auto reverse_num = v.reverse_num;
   auto reverse_num_old = v.reverse_num_old;
   auto new_num_global = v.new_num_global;
   auto old_num_global = v.old_num_global;
   auto hybrid_list = v.hybrid_list;
   auto nei_visit = v.nei_visit;

   const size_t total_values = static_cast<size_t>(num_points) * dim;
   const int threads = 256;
   const int blocks = static_cast<int>(std::min<size_t>((total_values + threads - 1) / threads, 65535));
   convert_float_to_half_kernel<<<blocks, threads, 0, stream>>>(data_float_dev, data_dev, total_values, norm_factor);
   compute_center_half_kernel<<<dim, threads, 0, stream>>>(data_float_dev, center_dev, num_points, dim, norm_factor);
   ck(cudaGetLastError(), "float-to-half conversion launch");
   ck(cudaEventRecord(stage_convert_end, stream), "cudaEventRecord convert_end");

   ck(cudaMemsetAsync(reverse_graph_dev, 0, static_cast<size_t>(num_points) * RESERVENUM * sizeof(unsigned), stream), "clear reverse rows");
   ck(cudaMemsetAsync(reverse_num, 0, static_cast<size_t>(num_points) * sizeof(unsigned), stream), "memset reverse_num");
   ck(cudaMemsetAsync(reverse_num_old, 0, static_cast<size_t>(num_points) * sizeof(unsigned), stream), "memset reverse_num_old");
   ck(cudaMemsetAsync(new_num_global, 0, static_cast<size_t>(num_points) * sizeof(unsigned), stream), "memset new_num_global");
   ck(cudaMemsetAsync(old_num_global, 0, static_cast<size_t>(num_points) * sizeof(unsigned), stream), "memset old_num_global");
   ck(cudaMemsetAsync(data_power_dev, 0, static_cast<size_t>(num_points) * sizeof(float), stream), "memset data_power_dev");
   ck(cudaEventRecord(stage_memset_end, stream), "cudaEventRecord memset_end");

   dim3 grid(num_points, 1, 1);
   dim3 block(32, MAX_P / 32, 1);
   dim3 block2(32, 16, 1);
   dim3 block3(32, 3, 1);

   initialize_graph<<<num_points, 32, 0, stream>>>(graph_dev, num_points, nei_distance, nei_visit, k);
   cal_power<<<num_points, dim, 0, stream>>>(data_dev, data_power_dev, dim, dim);

   const unsigned all_it = iterations / 2;
   const unsigned all_it2 = iterations / 2;
   for (unsigned it = 0; it < all_it; ++it)
   {
      nn_descent_opt_sample<<<num_points, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_visit, reverse_num,
                                                           reverse_num_old, new_num_global, old_num_global, hybrid_list, k);
      nn_descent_opt_reverse_sample<<<num_points, 32, 0, stream>>>(graph_dev, reverse_graph_dev, reverse_num, reverse_num_old,
                                                                   new_num_global, old_num_global, hybrid_list, k);
      reset_reverse_new_old_num<<<1000, 1024, 0, stream>>>(reverse_num, reverse_num_old, num_points);
      nn_descent_opt_cal<<<grid, block2, 0, stream>>>(graph_dev, reverse_graph_dev, data_dev, data_power_dev, it,
                                                         reverse_distance, reverse_num, new_num_global, old_num_global,
                                                         hybrid_list, dim, k);
      nn_descent_opt_merge<<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev, it, all_it, nei_distance,
                                                        reverse_distance, nei_visit, reverse_num, k);
      reset_reverse_num<<<1000, 1024, 0, stream>>>(reverse_num, num_points);
   }
   do_reverse_graph<<<num_points, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num, k);
   reset_visit_reversenum<<<num_points, 32, 0, stream>>>(reverse_graph_dev, nei_visit, reverse_num, num_points, k);

   for (unsigned it = 0; it < all_it2; ++it)
   {
      sample_kernel6<<<grid, block, 0, stream>>>(graph_dev, reverse_graph_dev, it, data_dev, num_points, all_it2,
                                                 nei_distance, reverse_distance, nei_visit, reverse_num, dim, k);
      if (it + 1 < all_it2)
         reset_reverse_num<<<1000, 1024, 0, stream>>>(reverse_num, num_points);
   }
   merge_reverse_plus<<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num, k);
   reset_reverse_num<<<1000, 1024, 0, stream>>>(reverse_num, num_points);
   ck(cudaGetLastError(), "GNN-Descent launch");
}

// Own every allocation immediately, including during partial initialization.
// Synchronize owned streams before freeing pinned/device memory on any exit.
struct TagorePipelineResources
{
   std::vector<void *> device, host;
   std::vector<cudaStream_t> streams;
   std::vector<cudaEvent_t> events;
   TagorePipelineResources() = default;
   TagorePipelineResources(const TagorePipelineResources &) = delete;
   TagorePipelineResources &operator=(const TagorePipelineResources &) = delete;
   ~TagorePipelineResources()
   {
      for (auto s : streams) if (s) cudaStreamSynchronize(s);
      for (auto p : device) cudaFree(p);
      for (auto p : host) cudaFreeHost(p);
      for (auto e : events) if (e) cudaEventDestroy(e);
      for (auto s : streams) if (s) cudaStreamDestroy(s);
   }
   template<class T> T *allocate(size_t count, bool pinned = false)
   {
      if (count > std::numeric_limits<size_t>::max() / sizeof(T))
         throw std::overflow_error("Tagore pipeline allocation size overflow");
      auto &owned = pinned ? host : device;
      owned.push_back(nullptr);
      void *&ptr = owned.back();
      ck(pinned ? cudaMallocHost(&ptr, count * sizeof(T)) : cudaMalloc(&ptr, count * sizeof(T)),
         "pipeline allocation");
      return static_cast<T *>(ptr);
   }
   cudaStream_t stream()
   {
      streams.push_back(nullptr);
      ck(cudaStreamCreateWithFlags(&streams.back(), cudaStreamNonBlocking), "pipeline stream");
      return streams.back();
   }
   cudaEvent_t event(bool timing = false)
   {
      events.push_back(nullptr);
      ck(cudaEventCreateWithFlags(&events.back(), timing ? cudaEventDefault : cudaEventDisableTiming),
         "pipeline event");
      return events.back();
   }
};

struct TagoreSupplyWindow
{
   TagoreGnnWorkspace arena;
   unsigned *reverse = nullptr, *reverse_count = nullptr, *compact = nullptr;
   float *input = nullptr;
   unsigned *output = nullptr;
   std::vector<std::array<cudaEvent_t, 7>> stages;
   std::vector<cudaEvent_t> tails;
   cudaEvent_t done = nullptr;
   std::vector<size_t> order, offsets;
   bool pending = false;

   void initialize(TagorePipelineResources &r, size_t points, size_t groups,
                   uint32_t dim, uint32_t k, uint32_t degree, uint32_t stride, size_t streams)
   {
      arena.data_float_dev = r.allocate<float>(points * dim);
      arena.data_dev = r.allocate<half>(points * dim);
      arena.center_dev = r.allocate<half>(groups * dim);
      arena.graph_dev = r.allocate<unsigned>(points * k);
      arena.reverse_graph_dev = r.allocate<unsigned>(points * RESERVENUM);
      arena.nei_distance = r.allocate<float>(points * k);
      arena.reverse_distance = r.allocate<float>(points * RESERVENUM);
      arena.nei_visit = r.allocate<bool>(points * k);
      arena.reverse_num = r.allocate<unsigned>(points);
      arena.reverse_num_old = r.allocate<unsigned>(points);
      arena.new_num_global = r.allocate<unsigned>(points);
      arena.old_num_global = r.allocate<unsigned>(points);
      arena.hybrid_list = r.allocate<unsigned>(points * SAMPLE * 4);
      arena.data_power_dev = r.allocate<float>(points);
      reverse = r.allocate<unsigned>(points * degree);
      reverse_count = r.allocate<unsigned>(points);
      if (stride < k) compact = r.allocate<unsigned>(points * stride);
      input = r.allocate<float>(points * dim, true);
      output = r.allocate<unsigned>(points * stride, true);
      stages.resize(groups);
      for (auto &stage : stages) for (auto &e : stage) e = r.event(true);
      for (size_t i = 0; i < streams; ++i) tails.push_back(r.event());
      done = r.event();
   }
   TagoreGnnWorkspace slice(size_t offset, size_t group, uint32_t dim, uint32_t k) const
   {
      auto v = arena;
      v.data_float_dev += offset * dim;
      v.data_dev += offset * dim;
      v.center_dev += group * dim;
      v.graph_dev += offset * k;
      v.reverse_graph_dev += offset * RESERVENUM;
      v.nei_distance += offset * k;
      v.reverse_distance += offset * RESERVENUM;
      v.nei_visit += offset * k;
      v.reverse_num += offset;
      v.reverse_num_old += offset;
      v.new_num_global += offset;
      v.old_num_global += offset;
      v.hybrid_list += offset * SAMPLE * 4;
      v.data_power_dev += offset;
      return v;
   }
};
} // namespace

TagoreBatchBuildResult build_tagore_fast_grnnd_cuda_pipeline(
    const std::vector<uint32_t> &group_sizes,
    const std::function<void(size_t, float *)> &fill_group,
    uint64_t window_points, uint32_t dim, uint32_t k,
    uint32_t final_degree, uint32_t iterations, float alpha,
    const TagoreCudaRuntimeConfig &runtime_config)
{
   TagoreBatchBuildResult batch;
   if (group_sizes.empty()) return batch;
   if (!fill_group || !window_points || !dim || dim > 1024 || !k || !final_degree)
      throw std::invalid_argument("Tagore pipeline requires a filler, positive sizes and dim <= 1024");
   const uint32_t stride = final_degree + 1;
   const size_t workers = std::min<size_t>(group_sizes.size(), std::max(1u, std::min(16u, runtime_config.requested_streams)));

   // Plan in caller order; sort only inside each bounded window. A single graph
   // larger than the budget is never split, preserving local graph semantics.
   std::vector<std::vector<size_t>> plan;
   uint64_t points = 0;
   size_t capacity = 0, group_capacity = 0;
   for (size_t i = 0; i < group_sizes.size(); ++i)
   {
      const uint32_t n = group_sizes[i];
      if (!n) throw std::invalid_argument("Tagore pipeline received an empty group");
      if (plan.empty() || points >= window_points || n > window_points - points)
      {
         plan.emplace_back();
         points = 0;
      }
      plan.back().push_back(i);
      points += n;
      if (points > std::numeric_limits<size_t>::max() / std::max<size_t>(dim, RESERVENUM * 4))
         throw std::overflow_error("Tagore pipeline window is too large");
      capacity = std::max(capacity, static_cast<size_t>(points));
      group_capacity = std::max(group_capacity, plan.back().size());
   }
   batch.groups.resize(group_sizes.size());
   auto allocation_start = std::chrono::high_resolution_clock::now();
   {
      TagorePipelineResources resources;
      std::vector<cudaStream_t> work;
      for (size_t i = 0; i < workers; ++i) work.push_back(resources.stream());
      const cudaStream_t completion = resources.stream();
      std::array<TagoreSupplyWindow, 2> windows;
      const size_t slots = std::min<size_t>(2, plan.size());
      for (size_t i = 0; i < slots; ++i)
         windows[i].initialize(resources, capacity, group_capacity, dim, k, final_degree, stride, workers);
      batch.batch_alloc_ms = elapsed_ms(allocation_start);

      auto drain = [&](TagoreSupplyWindow &w) {
         if (!w.pending) return;
         ck(cudaEventSynchronize(w.done), "pipeline window completion");
         for (size_t j = 0; j < w.order.size(); ++j)
         {
            const size_t id = w.order[j];
            auto &result = batch.groups[id];
            const auto *begin = w.output + w.offsets[j] * stride;
            result.graph.assign(begin, begin + static_cast<size_t>(group_sizes[id]) * stride);
            result.graph_stride = stride;
            const auto &e = w.stages[j];
            result.h2d_ms = cuda_event_elapsed_ms(e[0], e[1], "pipeline h2d");
            result.convert_ms = cuda_event_elapsed_ms(e[1], e[2], "pipeline convert");
            result.memset_ms = cuda_event_elapsed_ms(e[2], e[3], "pipeline memset");
            result.gnn_ms = cuda_event_elapsed_ms(e[3], e[4], "pipeline gnn");
            result.prune_ms = cuda_event_elapsed_ms(e[4], e[5], "pipeline prune");
            result.d2h_ms = cuda_event_elapsed_ms(e[5], e[6], "pipeline d2h");
         }
         w.pending = false;
      };

      for (size_t bi = 0; bi < plan.size(); ++bi)
      {
         auto &w = windows[bi % slots];
         drain(w); // Only wait when reusing this window, never after each graph.
         w.order = plan[bi];
         std::stable_sort(w.order.begin(), w.order.end(), [&](size_t a, size_t b) {
            return group_sizes[a] > group_sizes[b];
         });
         w.offsets.clear();
         size_t offset = 0;
         for (size_t id : w.order)
         {
            w.offsets.push_back(offset);
            offset += group_sizes[id];
         }
         std::vector<uint64_t> loads(workers, 0);
         size_t packed_end = 0;
         for (size_t j = 0; j < w.order.size(); ++j)
         {
            // Submit each prepared graph/microbatch immediately. Input slices
            // are disjoint and remain alive until this window's done event.
            if (j == packed_end)
            {
               const auto pack_start = std::chrono::high_resolution_clock::now();
               uint64_t packed_points = 0;
               do
               {
                  const size_t id = w.order[packed_end];
                  fill_group(id, w.input + w.offsets[packed_end] * dim);
                  packed_points += group_sizes[id];
                  ++packed_end;
               } while (packed_end < w.order.size() &&
                        (runtime_config.pipeline_submit_points == 0 ||
                         packed_points < runtime_config.pipeline_submit_points));
               batch.batch_pack_ms += elapsed_ms(pack_start);
            }
            const uint32_t n = group_sizes[w.order[j]];
            const size_t off = w.offsets[j];
            const size_t worker = std::min_element(loads.begin(), loads.end()) - loads.begin();
            loads[worker] += n;
            const auto stream = work[worker];
            const auto v = w.slice(off, j, dim, k);
            const auto &e = w.stages[j];
            const float norm = compute_norm_factor(w.input + off * dim, n, dim);
            ck(cudaEventRecord(e[0], stream), "pipeline h2d start");
            ck(cudaMemcpyAsync(v.data_float_dev, w.input + off * dim, static_cast<size_t>(n) * dim * sizeof(float),
                               cudaMemcpyHostToDevice, stream), "pipeline H2D");
            ck(cudaEventRecord(e[1], stream), "pipeline h2d end");
            enqueue_tagore_gnn(v, n, dim, k, iterations, norm, stream, e[2], e[3]);
            ck(cudaEventRecord(e[4], stream), "pipeline gnn end");
            launch_fast_grnnd_prune_impl(v.graph_dev, v.data_dev, v.nei_distance, n, dim, k,
                final_degree, alpha, stream, w.reverse + off * final_degree, w.reverse_count + off,
                runtime_config.warps);
            ck(cudaEventRecord(e[5], stream), "pipeline prune end");
            unsigned *source = v.graph_dev;
            if (stride < k)
            {
               source = w.compact + off * stride;
               compact_graph_rows_kernel<<<n, 64, 0, stream>>>(v.graph_dev, source, n, k, stride, final_degree);
               ck(cudaGetLastError(), "pipeline compact launch");
            }
            ck(cudaMemcpyAsync(w.output + off * stride, source, static_cast<size_t>(n) * stride * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream), "pipeline D2H");
            ck(cudaEventRecord(e[6], stream), "pipeline d2h end");
         }
         // Fan in only on the completion stream: work streams can immediately
         // accept the next window without waiting for other streams' tails.
         for (size_t i = 0; i < workers; ++i)
         {
            ck(cudaEventRecord(w.tails[i], work[i]), "pipeline tail");
            ck(cudaStreamWaitEvent(completion, w.tails[i], 0), "pipeline completion wait");
         }
         ck(cudaEventRecord(w.done, completion), "pipeline done");
         w.pending = true;
      }
      for (size_t i = 0; i < slots; ++i) drain(windows[i]);
      allocation_start = std::chrono::high_resolution_clock::now();
   }
   batch.batch_free_ms = elapsed_ms(allocation_start);
   return batch;
}
