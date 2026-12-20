// Fused Logits-to-Token Kernel
//
// One block: read the last seq position as F32, apply penalties, then argmax
// (temperature 0) or the canonical filter and the id-order draw.
// `blockDim.x` must be a power of two. Dynamic shared memory holds
// `2 * blockDim.x` floats for the argmax.
// `output[0]` receives the token id on the device.

#include "sampling_filter.cuh"

extern "C" __global__ void logits_to_token_kernel(
    const void* __restrict__ logits_raw,  // [1, seq_len, vocab_size] — f32 or f16/bf16
    float* __restrict__ probs,            // [vocab_size] — scratch buffer
    const int64_t* __restrict__ token_ids,    // [num_unique] — penalty token IDs
    const int32_t* __restrict__ token_counts, // [num_unique] — penalty counts
    int64_t* __restrict__ output,         // [1] — output token ID
    int seq_len,
    int vocab_size,
    int num_unique,
    float repeat_penalty,
    float frequency_penalty,
    float presence_penalty,
    float temperature,  // 0.0 = greedy argmax
    int top_k,          // 0 = disabled
    float top_p,        // 1.0 = disabled
    float min_p,        // 0.0 = disabled
    const float* __restrict__ random_val_ptr, // [1] — uniform [0, 1), read only when temperature > 0
    int dtype           // 0 = f32, 1 = f16, 2 = bf16
) {
    extern __shared__ float scratch[];  // [blockDim.x] for reductions

    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    // Step 1: Read logits at last seq position into probs[], cast to f32, apply penalties
    // Offset into the last position: (seq_len - 1) * vocab_size
    int base_offset = (seq_len - 1) * vocab_size;

    sf_load_row(logits_raw, dtype, base_offset, probs, vocab_size);
    __syncthreads();

    // Step 2: Apply penalties (each thread checks if its vocab indices are in token_ids)
    // Linear scan over num_unique — typically small (64-256 entries)
    if (num_unique > 0) {
        for (int i = tid; i < vocab_size; i += nthreads) {
            for (int j = 0; j < num_unique; j++) {
                if (token_ids[j] == (int64_t)i) {
                    float logit = probs[i];

                    // Repetition penalty
                    if (repeat_penalty != 1.0f) {
                        if (logit > 0.0f) {
                            logit /= repeat_penalty;
                        } else {
                            logit *= repeat_penalty;
                        }
                    }

                    // Frequency penalty
                    logit -= frequency_penalty * (float)token_counts[j];

                    // Presence penalty
                    logit -= presence_penalty;

                    probs[i] = logit;
                    break;
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Greedy argmax path, matching numr's `argmax`.
    // - Equal logits resolve to the lowest id. Thread `tid` scans tid, tid + nthreads, ...
    //   so each merge compares the id on a tie.
    // - NaN never wins: it fails `>` and `==`. A row of only NaN returns id 0.
    if (temperature == 0.0f) {
        const int no_id = 0x7fffffff;  // Lane holds no candidate. Every real id is lower.
        float local_max = __uint_as_float(0xff800000u);  // -inf
        int local_idx = no_id;
        for (int i = tid; i < vocab_size; i += nthreads) {
            float v = probs[i];
            if (v > local_max || (v == local_max && i < local_idx)) {
                local_max = v;
                local_idx = i;
            }
        }

        // Values in scratch[0, nthreads), ids in the upper half reinterpreted as int.
        int* ids = (int*)scratch + nthreads;
        scratch[tid] = local_max;
        ids[tid] = local_idx;
        __syncthreads();

        for (int s = nthreads / 2; s > 0; s >>= 1) {
            if (tid < s) {
                float v = scratch[tid + s];
                int id = ids[tid + s];
                if (v > scratch[tid] || (v == scratch[tid] && id < ids[tid])) {
                    scratch[tid] = v;
                    ids[tid] = id;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            output[0] = ids[0] == no_id ? 0 : (int64_t)ids[0];
        }
        return;
    }

    // Step 4: Stochastic sampling — the canonical filter, then the id-order draw.
    sf_canonical_filter(probs, vocab_size, temperature, top_k, top_p, min_p, scratch);
    int64_t token = sf_draw_id_order(probs, vocab_size, random_val_ptr[0], scratch);
    if (tid == 0) output[0] = token;
}

__device__ __forceinline__ void argmax_merge(float& best_val, int& best_idx, float v, int idx) {
    if (v > best_val || (v == best_val && idx < best_idx)) {
        best_val = v;
        best_idx = idx;
    }
}

// 2-stage greedy argmax stage 1: each block of 256 threads (8 warps) reduces
// a strided slice of the last row directly from F32/F16/BF16 logits into
// `partial_vals[blockIdx.x]` and `partial_ids[blockIdx.x]`.
// Tie-break and NaN rules match `logits_to_token_kernel`: lowest id wins ties,
// NaN fails both `>` and `==`, and an all-NaN slice keeps `no_id = 0x7fffffff`.
extern "C" __global__ void logits_argmax_stage1_kernel(
    const void* __restrict__ logits_raw,  // [1, seq_len, vocab_size] — f32, f16, or bf16
    float* __restrict__ partial_vals,     // [gridDim.x]
    int* __restrict__ partial_ids,        // [gridDim.x]
    int seq_len,
    int vocab_size,
    int dtype                             // 0 = f32, 1 = f16, 2 = bf16
) {
    const int no_id = 0x7fffffff;
    float local_max = __uint_as_float(0xff800000u);  // -inf
    int local_idx = no_id;

    size_t base_offset = (size_t)(seq_len - 1) * (size_t)vocab_size;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int gstride = gridDim.x * blockDim.x;

    if (dtype == 0) {
        const float* row = (const float*)logits_raw + base_offset;
        if (((uintptr_t)row & 15u) == 0u) {
            int vec_count = vocab_size >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int vi = gtid; vi < vec_count; vi += gstride) {
                float4 v4 = row4[vi];
                int i0 = vi << 2;
                argmax_merge(local_max, local_idx, v4.x, i0);
                argmax_merge(local_max, local_idx, v4.y, i0 + 1);
                argmax_merge(local_max, local_idx, v4.z, i0 + 2);
                argmax_merge(local_max, local_idx, v4.w, i0 + 3);
            }
            int tail_start = vec_count << 2;
            for (int i = tail_start + gtid; i < vocab_size; i += gstride) {
                argmax_merge(local_max, local_idx, row[i], i);
            }
        } else {
            for (int i = gtid; i < vocab_size; i += gstride) {
                argmax_merge(local_max, local_idx, row[i], i);
            }
        }
    } else if (dtype == 1) {
        const __half* row = (const __half*)logits_raw + base_offset;
        for (int i = gtid; i < vocab_size; i += gstride) {
            argmax_merge(local_max, local_idx, sf_to_float(row[i]), i);
        }
    } else {
        const __nv_bfloat16* row = (const __nv_bfloat16*)logits_raw + base_offset;
        for (int i = gtid; i < vocab_size; i += gstride) {
            argmax_merge(local_max, local_idx, sf_to_float(row[i]), i);
        }
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffffu, local_max, offset);
        int other_idx = __shfl_down_sync(0xffffffffu, local_idx, offset);
        argmax_merge(local_max, local_idx, other_val, other_idx);
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    if (lane == 0) {
        s_val[warp] = local_max;
        s_idx[warp] = local_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < num_warps) ? s_val[lane] : __uint_as_float(0xff800000u);
        int id = (lane < num_warps) ? s_idx[lane] : no_id;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xffffffffu, v, offset);
            int other_idx = __shfl_down_sync(0xffffffffu, id, offset);
            argmax_merge(v, id, other_val, other_idx);
        }
        if (lane == 0) {
            partial_vals[blockIdx.x] = v;
            partial_ids[blockIdx.x] = id;
        }
    }
}

// 2-stage greedy argmax stage 2: single block reduces `num_blocks` partials
// with the exact same lowest-id tie-break and writes `output[0]`.
// Block size must be a multiple of 32 and at most 256.
extern "C" __global__ void logits_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,  // [num_blocks]
    const int* __restrict__ partial_ids,     // [num_blocks]
    int num_blocks,
    int64_t* __restrict__ output             // [1]
) {
    const int no_id = 0x7fffffff;
    float local_max = __uint_as_float(0xff800000u);  // -inf
    int local_idx = no_id;

    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        argmax_merge(local_max, local_idx, partial_vals[i], partial_ids[i]);
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffffu, local_max, offset);
        int other_idx = __shfl_down_sync(0xffffffffu, local_idx, offset);
        argmax_merge(local_max, local_idx, other_val, other_idx);
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];

    if (lane == 0) {
        s_val[warp] = local_max;
        s_idx[warp] = local_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < num_warps) ? s_val[lane] : __uint_as_float(0xff800000u);
        int id = (lane < num_warps) ? s_idx[lane] : no_id;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xffffffffu, v, offset);
            int other_idx = __shfl_down_sync(0xffffffffu, id, offset);
            argmax_merge(v, id, other_val, other_idx);
        }
        if (lane == 0) {
            output[0] = (id == no_id) ? 0LL : (int64_t)id;
        }
    }
}
