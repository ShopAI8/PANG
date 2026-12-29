// NN-Descent kernels used by the original Tagore block builder.
// Only the sampling, distance computation and merging stages are needed here.
#pragma once
#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <mma.h>
#include <cstring>

namespace {
using namespace nvcuda;

#define RESERVENUM 128
#define SS 128
#define BLK_H 16
#define BLK_W 16
#define MAX_P 512
#define SAMPLE 32
#define INF_DIS 10000000

#define K_SIZE 96
#define DIM_SIZE 1024
#define FINAL_DEGREE_SIZE 64
struct __align__(8) half4 {
    half2 x, y;
};

__device__ __forceinline__ half4 BitCast(const float2& src) noexcept {
    half4 dst;
    std::memcpy(&dst, &src, sizeof(half4));
    return dst;
}

__device__ __forceinline__ half4 Load(const half* address) {
    float2 x = __ldg(reinterpret_cast<const float2*>(address));
    return BitCast(x);
}

__device__ void swap(float &a, float &b) {
    float t = a;
    a = b;
    b = t;
}

__device__ void swap_ids(unsigned &a, unsigned &b) {
    unsigned t = a;
    a = b;
    b = t;
}

// bitonic sort by distance within thread block
__device__ void bitonic_sort_new2(float* shared_arr, unsigned* ids, unsigned* ids2, unsigned len) {
    const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (unsigned stride = 1; stride < len; stride <<= 1) {
        for (unsigned step = stride; step > 0; step >>= 1) {
            for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                unsigned a = 2 * step * (k / step);
                unsigned b = k % step;
                unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                unsigned d = a + b + step;
                if (d < len && shared_arr[u] > shared_arr[d]) {
                    swap(shared_arr[u],shared_arr[d]);
                    swap_ids(ids[u],ids[d]);
                    swap_ids(ids2[u],ids2[d]);
                }
            }
            __syncthreads();
        }
    }
}

// bitonic sort by id within thread block
__device__ void bitonic_sort_id_new2(unsigned* shared_arr, unsigned len) {
    const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (unsigned stride = 1; stride < len; stride <<= 1) {
        for (unsigned step = stride; step > 0; step >>= 1) {
            for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                unsigned a = 2 * step * (k / step);
                unsigned b = k % step;
                unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                unsigned d = a + b + step;
                if (d < len && shared_arr[u] > shared_arr[d]) {
                    swap_ids(shared_arr[u],shared_arr[d]);
                }
            }
            __syncthreads();
        }
    }
}

// bitonic sort id by distance within thread block
__device__ void bitonic_sort_id_and_dis(float* shared_arr, unsigned* ids, unsigned len) {
    const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (unsigned stride = 1; stride < len; stride <<= 1) {
        for (unsigned step = stride; step > 0; step >>= 1) {
            for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                unsigned a = 2 * step * (k / step);
                unsigned b = k % step;
                unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                unsigned d = a + b + step;
                if (d < len && shared_arr[u] > shared_arr[d]) {
                    swap(shared_arr[u],shared_arr[d]);
                    swap_ids(ids[u],ids[d]);
                }
            }
            __syncthreads();
        }
    }
}

// bitonic sort distance by id within thread block
__device__ void bitonic_sort_by_id(float* shared_arr, unsigned* ids, unsigned len) {
    const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (unsigned stride = 1; stride < len; stride <<= 1) {
        for (unsigned step = stride; step > 0; step >>= 1) {
            for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                unsigned a = 2 * step * (k / step);
                unsigned b = k % step;
                unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                unsigned d = a + b + step;
                if (d < len && ids[u] > ids[d]) {
                    swap(shared_arr[u],shared_arr[d]);
                    swap_ids(ids[u],ids[d]);
                }
            }
            __syncthreads();
        }
    }
}

// Initialize the neighbor lists in graph index using the GPU
__device__ inline unsigned cinn_nvgpu_uniform_random(unsigned long long seed, unsigned node_num) {
    curandStatePhilox4_32_10_t state;
    int idx = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.x * blockDim.x * blockDim.y;
    curand_init(seed, idx, 1, &state);
    return (unsigned)(((float)node_num) * curand_uniform(&state)) % node_num;
}

// Initialize the graph index using the GPU
__global__ void initialize_graph(unsigned* graph, unsigned node_num, float* nei_distance, bool* nei_visit, unsigned K) {
    unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        graph[bid * K + i] = cinn_nvgpu_uniform_random(clock()*(unsigned long long)bid, node_num);

        nei_distance[bid * K + i] = INF_DIS;
        nei_visit[bid*K+i] = false;
    }
}

// Sample forward and reverse neighbors, remove duplicates and merge the closest candidates.
__global__ void sample_kernel6(unsigned* graph, unsigned* reverse_graph, unsigned it, const half*
        __restrict__ values, unsigned node_num, unsigned all_it, float* nei_distance, float*
        reverse_distance, bool* nei_visit, unsigned* reverse_num, unsigned DIM, unsigned K) {
    unsigned tmp_it = threadIdx.y/4;
    unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    __shared__ unsigned fetch_ids[4];
    __shared__ int lock;
    __shared__ unsigned new_list_shared[MAX_P], nei_list_shared[K_SIZE], new_list2[MAX_P];
    __shared__ float new_dist_shared[MAX_P], nei_dist_shared[K_SIZE], new_dist2[MAX_P];
    __shared__ bool nei_visit_shared[K_SIZE];
    __shared__ half4 tmp_val_sha[DIM_SIZE / 4];
    if (tid == 0) lock = 1;
    __syncthreads();
    // sample new candidates
    if (threadIdx.y % 4 == 0 && laneid == 0) {
        while (atomicExch(&lock, 0) == 0);
        while (tmp_it < K && nei_visit[bid*K+tmp_it]) {
            tmp_it++;
        }
        if (tmp_it < K) nei_visit[bid*K+tmp_it] = true;
        __threadfence_block();
        atomicExch(&lock, 1);
        fetch_ids[threadIdx.y / 4] = tmp_it % K;
    }
    __syncthreads();
    tmp_it = fetch_ids[threadIdx.y / 4];

    unsigned samp_id = graph[bid * K + tmp_it];
    if (threadIdx.y % 4 < 2) {
        new_list_shared[tid] = graph[samp_id * K + laneid + (threadIdx.y%4)*32];
    }
    else {
        new_list_shared[tid] = reverse_graph[samp_id * K + cinn_nvgpu_uniform_random(clock(), K)];
    }

    // sort (and remove duplicates)

    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        new_list2[i] = graph[bid * K + i];
    }
    __syncthreads();
    // remove duplicate candidates
    bitonic_sort_id_new2(new_list_shared, MAX_P);
    bitonic_sort_id_new2(new_list2, K);

    for (unsigned i = tid + 1; i < MAX_P; i += blockDim.x * blockDim.y) {
        new_dist_shared[i] = (new_list_shared[i] == new_list_shared[i - 1] ? INF_DIS : (new_list_shared[i] == bid ? INF_DIS : 0));
    }
    if (tid == 0) {
        if (new_list_shared[0] != bid) {
            new_dist_shared[0] = 0;
        }
        else {
            new_dist_shared[0] = INF_DIS;
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
        if (new_dist_shared[i] > 1.0f) continue;
        unsigned tmp = K, res_id = 0;
        unsigned val = new_list_shared[i];
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            unsigned cand = new_list2[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (new_list2[res_id] < val);
        if (res_id < K && new_list2[res_id] == new_list_shared[i]) {
            new_dist_shared[i] = INF_DIS;
        }
    }
    __syncthreads();

    // calculate distances
    for (unsigned i = tid; i < (DIM / 4); i += blockDim.x * blockDim.y) {
        tmp_val_sha[i] = Load(&values[bid * DIM + 4 * i]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = threadIdx.y; i < MAX_P; i += blockDim.y) {
        if (new_dist_shared[i] < 1.0) {
            half2 val_res;
            val_res.x = 0.0; val_res.y = 0.0;

            for (unsigned j = laneid; j < (DIM / 4); j += blockDim.x) {
                half4 val2 = Load(&values[new_list_shared[i] * DIM + j * 4]);
                val_res = __hfma2(__hsub2(tmp_val_sha[j].x, val2.x), __hsub2(tmp_val_sha[j].x, val2.x), val_res);
                val_res = __hfma2(__hsub2(tmp_val_sha[j].y, val2.y), __hsub2(tmp_val_sha[j].y, val2.y), val_res);
            }
            #pragma unroll
            for (int lane_mask = 16; lane_mask > 0; lane_mask /= 2) {
                val_res = __hadd2(val_res, __shfl_down_sync(0xffffffff, val_res, lane_mask));
            }

            if (laneid == 0) {
                new_dist_shared[i] = __half2float(__hadd(val_res.x, val_res.y));
            }
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
        new_list2[i] = new_list_shared[i];
        new_dist2[i] = new_dist_shared[i];
    }

    // Merge and remove duplicates.

    float min_ele = nei_distance[bid * K + K - 1];
    __shared__ unsigned dup_num;
    if (tid == 0) dup_num = 0;
    __syncthreads();

    for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
        if (new_dist2[i] < min_ele) {
            unsigned id_tmp = atomicAdd(&dup_num, 1);
            new_list_shared[id_tmp] = new_list2[i];
            new_dist_shared[id_tmp] = new_dist2[i];
        }
    }

    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        nei_visit_shared[i] = nei_visit[bid*K+i];
        nei_dist_shared[i] = nei_distance[bid*K+i];
        nei_list_shared[i] = graph[bid * K + i];
    }
    __syncthreads();

    for (unsigned i = tid; i < dup_num; i += blockDim.x * blockDim.y) {
        float val = new_dist_shared[i];
        // binary search
        unsigned tmp = K, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            float cand = nei_dist_shared[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (nei_dist_shared[res_id] < val);
        unsigned tmp_count = 0;
        while (res_id + tmp_count < K && nei_dist_shared[res_id + tmp_count] == new_dist_shared[i]) {
            if (nei_list_shared[res_id + tmp_count] == new_list_shared[i]) {
                new_dist_shared[i] = INF_DIS;
                res_id = K;
                break;
            }
            tmp_count++;
        }
        new_list2[i] = res_id;
    }
    __syncthreads();

    bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);

    // merge
    if (dup_num > 0) {
        for (unsigned i = threadIdx.y; i < (K + dup_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
            unsigned res_id = 0, id_reg;
            bool visit_reg = false;
            float val;
            if (i < K / blockDim.x) {
                val = nei_dist_shared[laneid + i * blockDim.x];
                id_reg = nei_list_shared[laneid + i * blockDim.x];
                visit_reg = nei_visit_shared[laneid + i * blockDim.x];
                unsigned tmp = dup_num;
                while (tmp > 1) {
                    unsigned halfsize = tmp / 2;
                    float cand = new_dist_shared[res_id + halfsize];
                    res_id += ((cand <= val) ? halfsize : 0);
                    tmp -= halfsize;
                }
                res_id += (new_dist_shared[res_id] <= val);
                res_id += (laneid + i * blockDim.x);
            }
            else {
                if (laneid + i * blockDim.x - K < dup_num) {
                    val = new_dist_shared[laneid + i * blockDim.x - K];
                    id_reg = new_list_shared[laneid + i * blockDim.x - K];
                    res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                }
                else {
                    res_id = K;
                }
            }
            if (res_id < K) {
                nei_distance[bid * K + res_id] = val;
                graph[bid * K + res_id] = id_reg;
                nei_visit[bid*K+res_id] = visit_reg;
                unsigned tmp_id = atomicAdd(&reverse_num[id_reg], 1);
                if (tmp_id < K) {
                    reverse_graph[id_reg * K + tmp_id] = bid;
                    reverse_distance[id_reg*RESERVENUM+tmp_id] = val;
                }
                else {
                    if (val < reverse_distance[id_reg*RESERVENUM+(tmp_id % K)]) {
                        reverse_graph[id_reg * K + tmp_id % K] = bid;
                        reverse_distance[id_reg*RESERVENUM+(tmp_id % K)] = val;
                    }
                }
            }
        }
    }
}

__global__ void reset_reverse_num(unsigned* reverse_num, unsigned POINTS) {
    unsigned tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (unsigned i = tid ; i < POINTS; i += gridDim.x * blockDim.x) {
        reverse_num[i] = 0;
    }
}

// Merge reverse links into the sorted forward list.
__global__ void merge_reverse_plus(unsigned* graph, unsigned* reverse_graph, float* nei_distance, float*
        reverse_distance, unsigned* reverse_num, unsigned K) {
    unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    __shared__ unsigned graph_nei[K_SIZE], reverse_nei[K_SIZE], new_list2[K_SIZE];
    __shared__ float graph_nei_dist[K_SIZE], reverse_nei_dist[K_SIZE];
    unsigned reverse_act_num = min(K, reverse_num[bid]);
    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        graph_nei[i] = graph[bid * K + i];
        graph_nei_dist[i] = nei_distance[bid*K+i];
    }
    for (unsigned i = tid; i < reverse_act_num; i += blockDim.x * blockDim.y) {
        reverse_nei[i] = reverse_graph[bid * K + i];
        reverse_nei_dist[i] = reverse_distance[bid*RESERVENUM+i];
    }
    __syncthreads();

    bitonic_sort_by_id(reverse_nei_dist, reverse_nei, reverse_act_num);
    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        unsigned val = graph_nei[i];
        // binary search
        unsigned tmp = reverse_act_num, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            unsigned cand = reverse_nei[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (reverse_act_num && reverse_nei[res_id] < val);
        if (res_id < reverse_act_num && reverse_nei[res_id] == graph_nei[i]) {
            new_list2[res_id] = K;
            reverse_nei_dist[res_id] = INF_DIS;
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < reverse_act_num; i += blockDim.x * blockDim.y) {
        float val = reverse_nei_dist[i];
        // binary search
        unsigned tmp = K, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            float cand = graph_nei_dist[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (graph_nei_dist[res_id] < val);
        unsigned tmp_count = 0;
        while (res_id + tmp_count < K && abs(graph_nei_dist[res_id + tmp_count] - reverse_nei_dist[i]) < 0.1) {
            if (graph_nei[res_id + tmp_count] == reverse_nei[i]) {
                reverse_nei_dist[i] = INF_DIS;
                res_id = K;
                break;
            }
            tmp_count++;
        }
        new_list2[i] = res_id;
    }
    __syncthreads();
    bitonic_sort_new2(reverse_nei_dist, reverse_nei, new_list2, reverse_act_num);

    if (reverse_act_num > 0) {
        for (unsigned i = threadIdx.y; i < (K + reverse_act_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
            unsigned res_id = 0, id_reg;
            float val;
            if (i < K / blockDim.x) {
                val = graph_nei_dist[laneid + i * blockDim.x];
                id_reg = graph_nei[laneid + i * blockDim.x];
                unsigned tmp = reverse_act_num;
                while (tmp > 1) {
                    unsigned halfsize = tmp / 2;
                    float cand = reverse_nei_dist[res_id + halfsize];
                    res_id += ((cand <= val) ? halfsize : 0);
                    tmp -= halfsize;
                }
                res_id += (reverse_nei_dist[res_id] <= val);
                res_id += (laneid + i * blockDim.x);
            }
            else {
                if (laneid + i * blockDim.x - K < reverse_act_num) {
                    val = reverse_nei_dist[laneid + i * blockDim.x - K];
                    id_reg = reverse_nei[laneid + i * blockDim.x - K];
                    res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                }
                else {
                    res_id = K;
                }
            }
            if (res_id < K) {
                nei_distance[bid*K+res_id] = val;
                graph[bid * K + res_id] = id_reg;
            }
        }
    }
}

__global__ void reset_reverse_new_old_num(unsigned* reverse_num, unsigned* reverse_num_old, unsigned POINTS) {
    unsigned tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (unsigned i = tid ; i < POINTS; i += gridDim.x * blockDim.x) {
        reverse_num[i] = 0;
        reverse_num_old[i] = 0;
    }
}

// Split visited and unvisited neighbors into old and new samples.
__global__ void nn_descent_opt_sample(unsigned* graph, unsigned* reverse_graph, bool* nei_visit, unsigned*
        reverse_num, unsigned* reverse_num_old, unsigned* new_num_global, unsigned* old_num_global,
        unsigned* hybrid_list, unsigned K) {
    unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];

    __shared__ unsigned new_nn_count, old_nn_count;
    if (tid == 0) {
        new_nn_count = 0;
        old_nn_count = 0;
        unsigned pointer = 0;
        while (new_nn_count < SAMPLE && old_nn_count < SAMPLE && pointer < K) {
            if (nei_visit[bid*K+pointer] == false) {
                new_nn[new_nn_count] = graph[bid * K + pointer];
                nei_visit[bid*K+pointer] = true;
                new_nn_count++;
            }
            else {
                old_nn[old_nn_count] = graph[bid * K + pointer];
                old_nn_count++;
            }
            pointer++;
        }
        while (old_nn_count < SAMPLE && pointer < K) {
            if (nei_visit[bid*K+pointer] == true) {
                old_nn[old_nn_count] = graph[bid * K + pointer];
                old_nn_count++;
            }
            pointer++;
        }
        while (new_nn_count < SAMPLE && pointer < K) {
            if (nei_visit[bid*K+pointer] == false) {
                new_nn[new_nn_count] = graph[bid * K + pointer];
                nei_visit[bid*K+pointer] = true;
                new_nn_count++;
            }
            pointer++;
        }
    }
    __syncthreads();

    for (unsigned i = tid; i < new_nn_count; i += blockDim.x * blockDim.y) {
        unsigned id_tmp = atomicAdd(&reverse_num[new_nn[i]], 1);
        if (id_tmp < SAMPLE) {
            reverse_graph[new_nn[i] * K + id_tmp] = bid;
        }
        hybrid_list[bid*(SAMPLE * 4)+i] = new_nn[i];
    }
    for (unsigned i = tid; i < old_nn_count; i += blockDim.x * blockDim.y) {
        unsigned id_tmp = atomicAdd(&reverse_num_old[old_nn[i]], 1);
        if (id_tmp < SAMPLE) {
            reverse_graph[old_nn[i] * K + SAMPLE + id_tmp] = bid;
        }
        hybrid_list[bid*(SAMPLE * 4)+2 * SAMPLE + i] = old_nn[i];
    }
    if (tid == 0) {
        new_num_global[bid] = new_nn_count;
        old_num_global[bid] = old_nn_count;
    }
}

// Augment both sample lists with incoming links.
__global__ void nn_descent_opt_reverse_sample(unsigned* graph, unsigned* reverse_graph, unsigned*
        reverse_num, unsigned* reverse_num_old, unsigned* new_num_global, unsigned* old_num_global,
        unsigned* hybrid_list, unsigned K) {
    unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];

    unsigned new_num = new_num_global[bid];
    for (unsigned i = tid; i < new_num; i += blockDim.x * blockDim.y) {
        new_nn[i] = hybrid_list[bid*(SAMPLE * 4)+i];
    }
    unsigned new_reverse_num = min(reverse_num[bid], SAMPLE);

    unsigned old_num = old_num_global[bid];
    for (unsigned i = tid; i < old_num; i += blockDim.x * blockDim.y) {
        old_nn[i] = hybrid_list[bid*(SAMPLE * 4)+2 * SAMPLE + i];
    }
    unsigned old_reverse_num = min(reverse_num_old[bid], SAMPLE);

    __syncthreads();

    for (unsigned i = tid; i < new_reverse_num; i += blockDim.x * blockDim.y) {
        unsigned val = reverse_graph[bid * K + i];
        // binary search
        unsigned tmp = new_num, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            unsigned cand = new_nn[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (new_num && new_nn[res_id] < val);
        if (res_id < new_num && new_nn[res_id] == val) {
            reverse_graph[bid * K + i] = 0xFFFFFFFF;
        }
        else {
            unsigned id_tmp = atomicAdd(&new_num_global[bid], 1);
            hybrid_list[bid*(SAMPLE * 4)+id_tmp] = val;
        }
    }
    for (unsigned i = tid; i < old_reverse_num; i += blockDim.x * blockDim.y) {
        unsigned val = reverse_graph[bid * K + SAMPLE + i];
        // binary search
        unsigned tmp = old_num, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            unsigned cand = old_nn[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (old_num && old_nn[res_id] < val);
        if (res_id < old_num && old_nn[res_id] == val) {
            reverse_graph[bid * K + SAMPLE + i] = 0xFFFFFFFF;
        }
        else {
            unsigned id_tmp = atomicAdd(&old_num_global[bid], 1);
            hybrid_list[bid*(SAMPLE * 4)+2 * SAMPLE + id_tmp] = val;
        }
    }
}

// Use WMMA to score new-old and new-new pairs and collect the closest candidates.
__global__ void nn_descent_opt_cal(unsigned* graph, unsigned* reverse_graph, half* data, float* data_power,
        unsigned it, float* reverse_distance, unsigned* reverse_num, unsigned* new_num_global, unsigned*
        old_num_global, unsigned* hybrid_list, unsigned DIM, unsigned K) {
    unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x, warp_id_x = threadIdx.y / 4, warp_id_y = threadIdx.y % 4;
    __shared__ unsigned new_nn[SAMPLE * 2], old_nn[2* SAMPLE];
    __shared__ half new_data[SAMPLE * 2 * SS], old_data[SAMPLE * 2 * SS];

    for (unsigned i = tid; i < SAMPLE * 2 * SS; i += blockDim.x * blockDim.y) {
        new_data[i] = 0.0;
        old_data[i] = 0.0;
    }

    unsigned new_num = new_num_global[bid];
    for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
        if (i < new_num) new_nn[i] = hybrid_list[bid*(SAMPLE * 4)+i];
        else new_nn[i] = 0;
    }
    unsigned old_num = old_num_global[bid];
    for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
        if (i < old_num) old_nn[i] = hybrid_list[bid*(SAMPLE * 4)+2 * SAMPLE + i];
        else old_nn[i] = 0;
    }
    __syncthreads();

    // calculate distance using Tensor cores
    wmma::fragment<wmma::matrix_a, BLK_H, BLK_H, BLK_W, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, BLK_H, BLK_H, BLK_W, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, BLK_H, BLK_H, BLK_W, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);
    __syncthreads();
    if (old_num > 0) {
        for (unsigned k = 0; k < (DIM + SS - 1) / (SS); k++) {
            for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
                if (j < new_num) {
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < DIM ? data[new_nn[j] * DIM + laneid + i * 32 + k * SS] : __float2half(0));
                    }
                }
            }
            for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
                if (j < old_num) {
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        old_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < DIM ? data[old_nn[j] * DIM + laneid + i * 32 + k * SS] : __float2half(0));
                    }
                }
            }
            __syncthreads();

            for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                wmma::load_matrix_sync(b_frag, old_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                __syncthreads();
            }
            __syncthreads();
        }
        __syncthreads();

        for (unsigned i = 0; i < acc_frag.num_elements; i++) {
            if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = -INF_DIS;
        }
        acc_frag.x[0] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2]] - 2 * acc_frag.x[0];
        acc_frag.x[1] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]] - 2 * acc_frag.x[1];
        acc_frag.x[2] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2]] - 2 * acc_frag.x[2];
        acc_frag.x[3] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]] - 2 * acc_frag.x[3];
        acc_frag.x[4] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]] - 2 * acc_frag.x[4];
        acc_frag.x[5] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]] - 2 * acc_frag.x[5];
        acc_frag.x[6] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]] - 2 * acc_frag.x[6];
        acc_frag.x[7] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]] - 2 * acc_frag.x[7];
        for (unsigned i = 0; i < acc_frag.num_elements; i++) {
            if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = INF_DIS;
        }
        unsigned min_ele_id1, min_ele_id2;
        float min_ele_val1, min_ele_val2;

        // find the local nearest candidates
        min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? old_nn[warp_id_y * BLK_W + (laneid%4) * 2] : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]);
        min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
        min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]);
        min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
        min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]);
        min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);

        min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? old_nn[warp_id_y * BLK_W + (laneid%4) * 2] : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]);
        min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
        min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]);
        min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
        min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : old_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]);
        min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);

        float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
        unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
        min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
        min_ele_val1 = min(min_ele_val1, tmp_val1);
        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
        min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
        min_ele_val1 = min(min_ele_val1, tmp_val1);

        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 2);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 2);
        min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
        min_ele_val2 = min(min_ele_val2, tmp_val1);
        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
        min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
        min_ele_val2 = min(min_ele_val2, tmp_val1);
        if (laneid % 4 == 0)
        {
            unsigned id_tmp;
            if (warp_id_x * BLK_H + laneid / 4 < new_num && min_ele_val1 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_id1;
                    reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4]*RESERVENUM+id_tmp] = min_ele_val1;
                }
            }
            if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num && min_ele_val2 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM + id_tmp] = min_ele_id2;
                    reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]*RESERVENUM+id_tmp] = min_ele_val2;
                }
            }
        }
        __syncthreads();
        min_ele_id1 = (acc_frag.x[0] < acc_frag.x[2] ? new_nn[warp_id_x * BLK_H + laneid/4] : new_nn[warp_id_x * BLK_H + laneid/4 + 8]);
        min_ele_val1 = min(acc_frag.x[0], acc_frag.x[2]);

        min_ele_id2 = (acc_frag.x[1] < acc_frag.x[3] ? new_nn[warp_id_x * BLK_H + laneid/4] : new_nn[warp_id_x * BLK_H + laneid/4 + 8]);
        min_ele_val2 = min(acc_frag.x[1], acc_frag.x[3]);

        for (unsigned i = 0; i < 7; i++) {
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 4);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 4);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
        }
        for (unsigned i = 0; i < 7; i++) {
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 4);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 4);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
        }
        if (laneid / 4 == 0) {
            unsigned id_tmp;
            if (warp_id_y * BLK_H + (laneid % 4) * 2 < old_num && min_ele_val1 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * RESERVENUM + id_tmp] = min_ele_id1;
                    reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]*RESERVENUM + id_tmp] = min_ele_val1;
                }
            }
            if (warp_id_y * BLK_H + (laneid % 4) * 2 + 1 < old_num && min_ele_val2 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * RESERVENUM + id_tmp] = min_ele_id2;
                    reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]*RESERVENUM+id_tmp] = min_ele_val2;
                }
            }
        }

        min_ele_id1 = (acc_frag.x[4] < acc_frag.x[6] ? new_nn[warp_id_x * BLK_H + laneid/4] : new_nn[warp_id_x * BLK_H + laneid/4 + 8]);
        min_ele_val1 = min(acc_frag.x[4], acc_frag.x[6]);

        min_ele_id2 = (acc_frag.x[5] < acc_frag.x[7] ? new_nn[warp_id_x * BLK_H + laneid/4] : new_nn[warp_id_x * BLK_H + laneid/4 + 8]);
        min_ele_val2 = min(acc_frag.x[5], acc_frag.x[7]);

        for (unsigned i = 0; i < 7; i++) {
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 4);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 4);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
        }
        for (unsigned i = 0; i < 7; i++) {
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 4);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 4);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
        }
        if (laneid / 4 == 0) {
            unsigned id_tmp;
            if (warp_id_y * BLK_H + (laneid % 4) * 2 + 8 < old_num && min_ele_val1 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * RESERVENUM + id_tmp] = min_ele_id1;
                    reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]*RESERVENUM+id_tmp] = min_ele_val1;
                }
            }

            if (warp_id_y * BLK_H + (laneid % 4) * 2 + 9 < old_num && min_ele_val2 < INF_DIS) {
                id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * RESERVENUM + id_tmp] = min_ele_id2;
                    reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]*RESERVENUM+id_tmp] = min_ele_val2;
                }
            }
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < SAMPLE * 2 * SS; i += blockDim.x * blockDim.y) {
        new_data[i] = 0.0;
    }
    __syncthreads();

    wmma::fill_fragment(acc_frag, 0.0);
    for (unsigned k = 0; k < (DIM + SS - 1) / (SS); k++) {
        for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
            if (j < new_num) {
                for (unsigned i = 0; i < (SS) / 32; i++) {
                    new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < DIM ? data[new_nn[j] * DIM + laneid + i * 32 + k * SS] : __float2half(0));
                }
            }
        }
        __syncthreads();
        for (unsigned j = 0; j < (SS) / BLK_W; j++) {
            wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
            wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            __syncthreads();
        }
        __syncthreads();
    }
    __syncthreads();
    if (warp_id_x <= warp_id_y) {
        for (unsigned i = 0; i < acc_frag.num_elements; i++) {
            if (acc_frag.x[i] < 0.01f) {
                acc_frag.x[i] = -INF_DIS;
            }
        }
        acc_frag.x[0] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2]] - 2 * acc_frag.x[0];
        acc_frag.x[1] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]] - 2 * acc_frag.x[1];
        acc_frag.x[2] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2]] - 2 * acc_frag.x[2];
        acc_frag.x[3] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]] - 2 * acc_frag.x[3];
        acc_frag.x[4] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]] - 2 * acc_frag.x[4];
        acc_frag.x[5] = data_power[new_nn[warp_id_x * BLK_H + laneid/4]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]] - 2 * acc_frag.x[5];
        acc_frag.x[6] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]] - 2 * acc_frag.x[6];
        acc_frag.x[7] = data_power[new_nn[warp_id_x * BLK_H + laneid/4 + 8]] + data_power[new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]] - 2 * acc_frag.x[7];

        for (unsigned i = 0; i < acc_frag.num_elements; i++) {
            if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = INF_DIS;
        }
        unsigned min_ele_id1, min_ele_id2;
        float min_ele_val1, min_ele_val2;

        min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? new_nn[warp_id_y * BLK_W + (laneid%4) * 2] : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]);
        min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
        min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]);
        min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
        min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]);
        min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);
        min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? new_nn[warp_id_y * BLK_W + (laneid%4) * 2] : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 1]);
        min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
        min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 8]);
        min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
        min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : new_nn[warp_id_y * BLK_W + (laneid%4) * 2 + 9]);
        min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);

        float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
        unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
        min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
        min_ele_val1 = min(min_ele_val1, tmp_val1);
        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
        min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
        min_ele_val1 = min(min_ele_val1, tmp_val1);

        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 2);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 2);
        min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
        min_ele_val2 = min(min_ele_val2, tmp_val1);
        tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
        tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
        min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
        min_ele_val2 = min(min_ele_val2, tmp_val1);

        if (laneid % 4 == 0)
        {
            unsigned id_tmp;
            if (warp_id_x * BLK_H + laneid / 4 < new_num) {
                id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_id1;
                    reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4]*RESERVENUM+id_tmp] = min_ele_val1;
                }
            }

            if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num) {
                id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                if (id_tmp < RESERVENUM) {
                    reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM + id_tmp] = min_ele_id2;
                    reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]*RESERVENUM+id_tmp] = min_ele_val2;
                }
            }

        }
    }
}

// Merge incoming candidates into the per-point top-k list.
__global__ void nn_descent_opt_merge(unsigned* graph, unsigned* reverse_graph, unsigned it, unsigned all_it,
        float* nei_distance, float* reverse_distance, bool* nei_visit, unsigned* reverse_num, unsigned K) {
    unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    __shared__ unsigned new_list_shared[RESERVENUM], new_list2[RESERVENUM], nei_list_shared[K_SIZE];
    __shared__ float new_dist_shared[RESERVENUM], nei_dist_shared[K_SIZE];
    __shared__ bool nei_visit_shared[K_SIZE];
    float min_ele = nei_distance[bid*K+K - 1];
    __shared__ unsigned dup_num;
    if (tid == 0) dup_num = 0;
    __syncthreads();
    unsigned new_num = min(RESERVENUM, reverse_num[bid]);
    for (unsigned i = tid; i < new_num; i += blockDim.x * blockDim.y) {
        if (reverse_distance[bid*RESERVENUM+i] < min_ele) {
            unsigned id_tmp = atomicAdd(&dup_num, 1);
            new_list_shared[id_tmp] = reverse_graph[bid * RESERVENUM + i];
            new_dist_shared[id_tmp] = reverse_distance[bid*RESERVENUM+i];
        }
    }

    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        nei_visit_shared[i] = nei_visit[bid*K+i];
        nei_dist_shared[i] = nei_distance[bid*K+i];
        nei_list_shared[i] = graph[bid * K + i];
    }

    for (unsigned i = tid; i < RESERVENUM; i+= blockDim.x * blockDim.y) {
        new_list2[i] = 0;
    }

    __syncthreads();
    bitonic_sort_by_id(new_dist_shared, new_list_shared, dup_num);
    for (unsigned i = tid + 1; i < dup_num; i += blockDim.x * blockDim.y) {
        if (new_list_shared[i] == new_list_shared[i - 1] || new_list_shared[i] == bid) {
            new_list2[i] = K;
            new_dist_shared[i] = INF_DIS;
        }
    }
    if (tid == 0 && dup_num && new_list_shared[0] == bid) {
        new_list2[0] = K;
        new_dist_shared[0] = INF_DIS;
    }
    __syncthreads();

    for (unsigned i = tid; i < dup_num; i += blockDim.x * blockDim.y) {
        if (new_list2[i] == K) {
            continue;
        }
        float val = new_dist_shared[i];
        // binary search
        unsigned tmp = K, res_id = 0;
        while (tmp > 1) {
            unsigned halfsize = tmp / 2;
            float cand = nei_dist_shared[res_id + halfsize];
            res_id += ((cand < val) ? halfsize : 0);
            tmp -= halfsize;
        }
        res_id += (nei_dist_shared[res_id] < val);
        unsigned tmp_count = 0;
        while (res_id + tmp_count < K && nei_dist_shared[res_id + tmp_count] == new_dist_shared[i]) {
            if (nei_list_shared[res_id + tmp_count] == new_list_shared[i]) {
                new_dist_shared[i] = INF_DIS;
                res_id = K;
                break;
            }
            tmp_count++;
        }
        new_list2[i] = res_id;
    }
    __syncthreads();

    bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);

    // merge
    if (dup_num > 0) {
        for (unsigned i = threadIdx.y; i < (K + dup_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
            unsigned res_id = 0, id_reg;
            bool visit_reg = false;
            float val;
            if (i < K / blockDim.x) {
                val = nei_dist_shared[laneid + i * blockDim.x];
                id_reg = nei_list_shared[laneid + i * blockDim.x];
                visit_reg = nei_visit_shared[laneid + i * blockDim.x];
                unsigned tmp = dup_num;
                while (tmp > 1) {
                    unsigned halfsize = tmp / 2;
                    float cand = new_dist_shared[res_id + halfsize];
                    res_id += ((cand <= val) ? halfsize : 0);
                    tmp -= halfsize;
                }
                res_id += (new_dist_shared[res_id] <= val);
                res_id += (laneid + i * blockDim.x);
            }
            else {
                if (laneid + i * blockDim.x - K < dup_num) {
                    val = new_dist_shared[laneid + i * blockDim.x - K];
                    id_reg = new_list_shared[laneid + i * blockDim.x - K];
                    res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                }
                else {
                    res_id = K;
                }
            }
            if (res_id < K) {
                nei_distance[bid*K+res_id] = val;
                graph[bid * K + res_id] = id_reg;
                nei_visit[bid*K+res_id] = visit_reg;
            }
        }
    }
}

// calculate the quadratic sum of each vector in the vector dataset
__global__ void cal_power(half* data_half, float* data_power, unsigned dim, unsigned DIM) {
    unsigned bid = blockIdx.x, tid = threadIdx.x;
    __shared__ half shared_val[(DIM_SIZE + 31) / 32];

    half val_res = data_half[bid * dim + tid];
    val_res = __hmul(val_res, val_res);
    #pragma unroll
    for (int lane_mask = 16; lane_mask > 0; lane_mask /= 2) {
        val_res = __hadd(val_res, __shfl_down_sync(0xffffffff, val_res, lane_mask));
    }
    if (tid % 32 == 0) shared_val[tid / 32] = val_res;
    __syncthreads();
    if (tid == 0) {
        val_res = 0.0;
        for (unsigned i = 0; i < (DIM + 31) / 32; i++) {
            val_res = __hadd(val_res, shared_val[i]);
        }
        data_power[bid] = __half2float(val_res);
    }

}

// calculate the reverse graph based on the graph
__global__ void do_reverse_graph(unsigned* graph_dev, unsigned* reverse_graph_dev, float* nei_distance,
        float* reverse_distance, unsigned* reverse_num, unsigned K) {
    unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        unsigned to_add = graph_dev[bid * K + i];
        unsigned tmp_id = atomicAdd(&reverse_num[to_add], 1);
        if (tmp_id < K) {
            reverse_graph_dev[to_add * K + tmp_id] = bid;
            reverse_distance[to_add*RESERVENUM+tmp_id] = nei_distance[bid*K+i];
        }
    }
}

__global__ void reset_visit_reversenum(unsigned* reverse_graph, bool* nei_visit, unsigned* reverse_num,
        unsigned POINTS, unsigned K) {
    unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
    for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
        nei_visit[bid*K+i] = false;
        if (reverse_graph[bid * K + i] >= POINTS) reverse_graph[bid * K + i] = 0;
    }
    if (tid == 0) reverse_num[bid] = 0;
}
} // namespace
