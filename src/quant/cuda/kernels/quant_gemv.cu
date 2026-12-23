// Quantized GEMV CUDA kernels for boostr — optimized for LLM decode (M=1)
//
// Two variants:
//   1. F32 activation: simple warp-per-column, float multiply-add
//   2. Q8_1 activation + dp4a: 4x compute throughput via integer SIMD
//
// Weight layout: [N, K] packed as quantized blocks along K axis
// Output: [M, N] f32

#include <cuda_fp16.h>

// The shared token-batched body and decode policies for the legacy
// 32-element formats, used by `quant_gemv_q4_0_q8_1_mwr_n2` below. It pulls in
// `gemv/common.cuh` — WARP_SIZE, WARPS_PER_BLOCK, NWARPS_K, `load_int_ua`,
// `dp4a`, `silu_f`, `warp_reduce_sum` and the MWR reductions — which in turn
// includes `decode.cuh`, so everything the rest of this file uses is here.
#include "gemv/legacy_ntok.cuh"

// ============================================================================
// Q4_0 GEMV (F32 activation)
// ============================================================================

#define BLOCK_SIZE (WARP_SIZE * WARPS_PER_BLOCK)

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q4_0_f32(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int blocks_per_row = K / 32;
    const unsigned int row_bytes = blocks_per_row * 18;
    const float* act_row = activation + m * K;
    const unsigned char* w_row = weight + col * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w_row + b * 18;
        float d = __half2float(*reinterpret_cast<const __half*>(block));
        const unsigned char* qs = block + 2;
        // Split-half nibble order: lane `l` decodes the LOW nibble of qs[l] for
        // l < 16 and the HIGH nibble of qs[l - 16] for l >= 16 — the byte index
        // is NOT lane/2. See gguf_split_half_nibble in decode.cuh.
        float q = (float)(gguf_split_half_nibble(qs, (int)lane_id) - 8) * d;
        acc += act_row[b * 32 + lane_id] * q;
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q8_0 GEMV (F32 activation)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q8_0_f32(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int blocks_per_row = K / 32;
    const unsigned int row_bytes = blocks_per_row * 34;
    const float* act_row = activation + m * K;
    const unsigned char* w_row = weight + col * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w_row + b * 34;
        float d = __half2float(*reinterpret_cast<const __half*>(block));
        const signed char* qs = reinterpret_cast<const signed char*>(block + 2);
        acc += act_row[b * 32 + lane_id] * ((float)qs[lane_id] * d);
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q4_K GEMV (F32 activation) — fallback for non-dp4a GPUs
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q4_k_f32(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int blocks_per_row = K / 256;
    const unsigned int row_bytes = blocks_per_row * 144;
    const float* act_row = activation + m * K;
    const unsigned char* w_row = weight + col * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w_row + b * 144;
        float d = __half2float(*reinterpret_cast<const __half*>(block));
        float dmin = __half2float(*reinterpret_cast<const __half*>(block + 2));
        const unsigned char* sc = block + 4;
        const unsigned char* qs = block + 16;
        unsigned int base = b * 256;

        unsigned char scales[8], mins[8];
        for (int i = 0; i < 4; i++) {
            scales[i] = sc[i] & 0x3F;
            mins[i] = sc[i + 4] & 0x3F;
        }
        for (int i = 4; i < 8; i++) {
            scales[i] = (sc[i + 4] & 0x0F) | ((sc[i - 4] >> 6) << 4);
            mins[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
        }

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float dl = d * (float)scales[j];
            float ml = dmin * (float)mins[j];
            int chunk = j >> 1;
            int is_high = j & 1;
            float q = is_high ? (float)((qs[chunk * 32 + lane_id] >> 4) & 0x0F)
                              : (float)(qs[chunk * 32 + lane_id] & 0x0F);
            acc += act_row[base + j * 32 + lane_id] * (dl * q - ml);
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q4_K GEMV with dp4a (Q8_1 activation)
//
// Each warp handles 1 output column. 8 warps per block.
// Lane i reads 4 bytes of Q4_K qs data (= 8 nibbles = elements from 2 sub-groups)
// and 4 bytes of Q8_1 int8 data, computes dp4a dot products.
//
// 32 lanes × 4 bytes = 128 bytes = all qs data for one Q4_K block.
// Lane i is in chunk (i/8), at position (i%8)*4 within that chunk.
//
// Q8_1 block layout: [d (half, 2B), s (half, 2B), qs[32] (32B)] = 36 bytes
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q4_k_q8_1(
    const unsigned char* __restrict__ q8_act,  // Q8_1 quantized activation
    const unsigned char* __restrict__ weight,   // Q4_K weights [N, ...]
    float* __restrict__ output,                 // [M, N]
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int q4k_blocks_per_row = K / 256;
    const unsigned int q4k_row_bytes = q4k_blocks_per_row * 144;
    const unsigned int q8_blocks_per_row = K / 32;

    const unsigned char* w_row = weight + col * q4k_row_bytes;
    const unsigned char* q8_row = q8_act + m * q8_blocks_per_row * 36;

    // Which chunk (0-3) and position within chunk this lane handles
    const int chunk = lane_id / 8;        // 0..3
    const int pos = (lane_id % 8) * 4;    // 0,4,8,...,28

    float acc = 0.0f;

    for (unsigned int b = 0; b < q4k_blocks_per_row; b++) {
        const unsigned char* q4k_block = w_row + b * 144;
        float d4 = __half2float(*reinterpret_cast<const __half*>(q4k_block));
        float dmin4 = __half2float(*reinterpret_cast<const __half*>(q4k_block + 2));
        const unsigned char* sc = q4k_block + 4;
        const unsigned char* qs = q4k_block + 16;

        // Unpack 6-bit scales and mins
        unsigned char scales[8], mvals[8];
        for (int i = 0; i < 4; i++) {
            scales[i] = sc[i] & 0x3F;
            mvals[i] = sc[i + 4] & 0x3F;
        }
        for (int i = 4; i < 8; i++) {
            scales[i] = (sc[i + 4] & 0x0F) | ((sc[i - 4] >> 6) << 4);
            mvals[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
        }

        // Load 4 bytes of Q4_K qs (one int32 = 8 nibbles)
        int v = *reinterpret_cast<const int*>(qs + lane_id * 4);
        int v_lo = v & 0x0F0F0F0F;
        int v_hi = (v >> 4) & 0x0F0F0F0F;

        int j_lo = chunk * 2;
        int j_hi = chunk * 2 + 1;

        // Q8_1 block indices (8 Q8_1 blocks per Q4_K block)
        int q8_idx_lo = b * 8 + j_lo;
        int q8_idx_hi = b * 8 + j_hi;

        // Load Q8_1 scales (d field at offset 0 in each 36-byte block)
        float d8_lo = __half2float(*reinterpret_cast<const __half*>(q8_row + q8_idx_lo * 36));
        float d8_hi = __half2float(*reinterpret_cast<const __half*>(q8_row + q8_idx_hi * 36));

        // Load 4 Q8_1 int8 values (at offset 4 in each 36-byte block, then +pos)
        int u_lo = *reinterpret_cast<const int*>(q8_row + q8_idx_lo * 36 + 4 + pos);
        int u_hi = *reinterpret_cast<const int*>(q8_row + q8_idx_hi * 36 + 4 + pos);

        // dp4a: dot product of 4 Q4_K nibbles × 4 Q8_1 int8 values
        int dot_lo = dp4a(v_lo, u_lo, 0);
        int dot_hi = dp4a(v_hi, u_hi, 0);

        // Sum of Q8_1 values (for min compensation)
        int sumi_lo = dp4a(0x01010101, u_lo, 0);
        int sumi_hi = dp4a(0x01010101, u_hi, 0);

        // Accumulate
        acc += d4 * d8_lo * (float)(dot_lo * (int)scales[j_lo])
             + d4 * d8_hi * (float)(dot_hi * (int)scales[j_hi])
             - dmin4 * d8_lo * (float)(sumi_lo * (int)mvals[j_lo])
             - dmin4 * d8_hi * (float)(sumi_hi * (int)mvals[j_hi]);
    }

    // Warp-level reduction
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);

    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q4_K GEMV with multi-warp K-reduction (MWR)
//
// Architecture: 4 warps cooperate on the K-dimension for 1 output column.
// Each warp handles every 4th Q4_K block, then partial sums are reduced
// via shared memory. This 4x improvement in K-parallelism dramatically
// improves memory bandwidth utilization per output element.
//
// Grid: (N, M, 1) — one block per output column
// Block: (128, 1, 1) — 4 warps of 32 threads
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q4_k_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    const int q4k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q4k_bpr * 144;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc = 0.0f;

    // Each warp strides over K blocks with step NWARPS_K
    for (int b = warp_id; b < q4k_bpr; b += NWARPS_K) {
        const unsigned char* q4k = w_row + b * 144;
        float d4 = __half2float(*(const __half*)q4k);
        float dmin4 = __half2float(*(const __half*)(q4k + 2));
        const unsigned char* sc = q4k + 4;
        const unsigned char* qs = q4k + 16;

        // Selective scale unpacking via 16-bit loads
        unsigned char scale_lo, scale_hi, min_lo, min_hi;
        unpack_scales_mwr(sc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

        int v = *(const int*)(qs + lane_id * 4);
        int v_lo = v & 0x0F0F0F0F;
        int v_hi = (v >> 4) & 0x0F0F0F0F;

        int q8_idx_lo = b * 8 + j_lo;
        int q8_idx_hi = b * 8 + j_hi;
        float d8_lo = __half2float(*(const __half*)(q8_row + q8_idx_lo * 36));
        float d8_hi = __half2float(*(const __half*)(q8_row + q8_idx_hi * 36));
        int u_lo = *(const int*)(q8_row + q8_idx_lo * 36 + 4 + pos);
        int u_hi = *(const int*)(q8_row + q8_idx_hi * 36 + 4 + pos);

        int dot_lo = dp4a(v_lo, u_lo, 0);
        int dot_hi = dp4a(v_hi, u_hi, 0);
        int sumi_lo = dp4a(0x01010101, u_lo, 0);
        int sumi_hi = dp4a(0x01010101, u_hi, 0);

        acc += d4 * d8_lo * (float)(dot_lo * (int)scale_lo)
             + d4 * d8_hi * (float)(dot_hi * (int)scale_hi)
             - dmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
             - dmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
    }

    // Multi-warp reduction via shared memory
    __shared__ float smem[NWARPS_K][WARP_SIZE];
    smem[warp_id][lane_id] = acc;
    __syncthreads();

    if (warp_id != 0) return;

    // Warp 0 accumulates all partial sums
    float sum = smem[0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++)
        sum += smem[w][lane_id];

    // Final warp-level reduction
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    if (lane_id == 0) output[m * N + col] = sum;
}

// ============================================================================
// Q4_K GEMV with multi-warp K-reduction, 2 output columns per block (M = 1)
//
// Grid: (ceil(N / 2), M, 1) — two output columns per block
// Block: (128, 1, 1) — 4 warps cooperating on K
//
// Loads Q8_1 activation once per (b, lane_id) and reuses it across both
// output columns. Ragged tail clamps w_row1 = w_row0 when col1 >= N so the
// inner loop stays branchless; only the final output store is guarded.
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q4_k_q8_1_mwr_r2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col0 = blockIdx.x * 2;
    if (col0 >= N) return;
    const unsigned int col1 = col0 + 1;
    const bool has1 = (col1 < N);
    const unsigned int m = blockIdx.y;

    const int q4k_bpr = K / 256;
    const int q8_bpr = K / 32;
    const unsigned long long row_bytes = (unsigned long long)q4k_bpr * 144;

    const unsigned char* w_row0 = weight + (unsigned long long)col0 * row_bytes;
    const unsigned char* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = warp_id; b < q4k_bpr; b += NWARPS_K) {
        const int q8_idx_lo = b * 8 + j_lo;
        const int q8_idx_hi = b * 8 + j_hi;
        const float d8_lo = __half2float(*(const __half*)(q8_row + q8_idx_lo * 36));
        const float d8_hi = __half2float(*(const __half*)(q8_row + q8_idx_hi * 36));
        const int u_lo = *(const int*)(q8_row + q8_idx_lo * 36 + 4 + pos);
        const int u_hi = *(const int*)(q8_row + q8_idx_hi * 36 + 4 + pos);
        const int sumi_lo = dp4a(0x01010101, u_lo, 0);
        const int sumi_hi = dp4a(0x01010101, u_hi, 0);

        // Column 0
        {
            const unsigned char* q4k = w_row0 + b * 144;
            const float d4 = __half2float(*(const __half*)q4k);
            const float dmin4 = __half2float(*(const __half*)(q4k + 2));
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(q4k + 4, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);
            const int v = *(const int*)(q4k + 16 + lane_id * 4);
            const int dot_lo = dp4a(v & 0x0F0F0F0F, u_lo, 0);
            const int dot_hi = dp4a((v >> 4) & 0x0F0F0F0F, u_hi, 0);
            acc0 += d4 * d8_lo * (float)(dot_lo * (int)scale_lo)
                  + d4 * d8_hi * (float)(dot_hi * (int)scale_hi)
                  - dmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
                  - dmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }

        // Column 1 (clamped to col0 when !has1)
        {
            const unsigned char* q4k = w_row1 + b * 144;
            const float d4 = __half2float(*(const __half*)q4k);
            const float dmin4 = __half2float(*(const __half*)(q4k + 2));
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(q4k + 4, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);
            const int v = *(const int*)(q4k + 16 + lane_id * 4);
            const int dot_lo = dp4a(v & 0x0F0F0F0F, u_lo, 0);
            const int dot_hi = dp4a((v >> 4) & 0x0F0F0F0F, u_hi, 0);
            acc1 += d4 * d8_lo * (float)(dot_lo * (int)scale_lo)
                  + d4 * d8_hi * (float)(dot_hi * (int)scale_hi)
                  - dmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
                  - dmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);

    __shared__ float smem[2][NWARPS_K];
    if (lane_id == 0) {
        smem[0][warp_id] = acc0;
        smem[1][warp_id] = acc1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[(unsigned long long)m * N + col0] =
            smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3];
        if (has1) {
            output[(unsigned long long)m * N + col1] =
                smem[1][0] + smem[1][1] + smem[1][2] + smem[1][3];
        }
    }
}

// ============================================================================
// Token-batched Q4_K GEMV with dp4a (Q4_K weight × Q8_1 activation)
//
// `quant_gemv_q4_k_q8_1_mwr` above launches grid (N, M, 1): one block per
// (output column, token), so the whole weight matrix is re-read once per
// token and the weight traffic grows linearly with M.
//
// The token index enters that kernel only as the activation base pointer and
// the output offset — the block decode and the 6-bit scale/min unpack are
// token-invariant — so one block can cover NTOK consecutive tokens, decode
// each Q4_K block ONCE, and dot-product it against every token column in an
// unrolled loop. Same shape as ggml-cuda's `mul_mat_vec_q<type, ncols_dst>`
// (`ggml-cuda/mmvq.cu`), with `ncols_dst` a compile-time tile width.
//
// Grid: (N, ceil(M / NTOK), 1) — one output column, NTOK tokens per block
// Block: (mwr_nwarps_ntok(NTOK) * WARP_SIZE, 1, 1); the launch side must size
// the block from the same function, see `mwr_nwarps_ntok` in gemv/common.cuh.
//
// Ragged tail: M need not be a multiple of NTOK. Each token slot clamps its
// activation row index to M - 1, so every load stays inside the activation
// buffer, and the write is skipped for slots past M - 1.
//
// The single-token kernel is kept: it serves M = 1, where this kernel's token
// loop is pure overhead, and the fused-SwiGLU sibling shares its shape.
// ============================================================================

template <int NTOK>
static __device__ __forceinline__ void quant_gemv_q4_k_q8_1_mwr_ntok(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    constexpr int NWARPS = mwr_nwarps_ntok(NTOK);

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const unsigned int m0 = blockIdx.y * NTOK;
    // Uniform across the block, so the barrier inside the reduction below is
    // still reached by every thread that does not take this exit.
    if (col >= (int)N || m0 >= M) return;

    const int q4k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q4k_bpr * 144;

    // Ragged tail: clamp, never read past the activation buffer.
    const unsigned char* q8_rows[NTOK];
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = (m0 + j < M) ? (m0 + j) : (M - 1);
        q8_rows[j] = q8_act + (unsigned long long)mj * q8_bpr * 36;
    }

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc[NTOK];
    #pragma unroll
    for (int j = 0; j < NTOK; j++) acc[j] = 0.0f;

    for (int b = warp_id; b < q4k_bpr; b += NWARPS) {
        // Block decode and scale/min unpack sit outside the token loop: that
        // is the whole point of the tile.
        const unsigned char* q4k = w_row + b * 144;
        const float d4 = __half2float(*(const __half*)q4k);
        const float dmin4 = __half2float(*(const __half*)(q4k + 2));
        const unsigned char* sc = q4k + 4;
        const unsigned char* qs = q4k + 16;

        unsigned char scale_lo, scale_hi, min_lo, min_hi;
        unpack_scales_mwr(sc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

        const int v = *(const int*)(qs + lane_id * 4);
        const int v_lo = v & 0x0F0F0F0F;
        const int v_hi = (v >> 4) & 0x0F0F0F0F;

        const int q8_idx_lo = b * 8 + j_lo;
        const int q8_idx_hi = b * 8 + j_hi;

        #pragma unroll
        for (int j = 0; j < NTOK; j++) {
            const unsigned char* q8_row = q8_rows[j];
            const float d8_lo = __half2float(*(const __half*)(q8_row + q8_idx_lo * 36));
            const float d8_hi = __half2float(*(const __half*)(q8_row + q8_idx_hi * 36));
            const int u_lo = *(const int*)(q8_row + q8_idx_lo * 36 + 4 + pos);
            const int u_hi = *(const int*)(q8_row + q8_idx_hi * 36 + 4 + pos);

            const int dot_lo = dp4a(v_lo, u_lo, 0);
            const int dot_hi = dp4a(v_hi, u_hi, 0);
            const int sumi_lo = dp4a(0x01010101, u_lo, 0);
            const int sumi_hi = dp4a(0x01010101, u_hi, 0);

            acc[j] += d4 * d8_lo * (float)(dot_lo * (int)scale_lo)
                    + d4 * d8_hi * (float)(dot_hi * (int)scale_hi)
                    - dmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
                    - dmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }
    }

    __shared__ float smem[NWARPS - 1][NTOK][WARP_SIZE];
    float sums[NTOK];
    mwr_reduce_ntok<NTOK, NWARPS>(acc, warp_id, lane_id, smem, sums);

    if (warp_id != 0 || lane_id != 0) return;
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = m0 + j;
        if (mj < M) output[(unsigned long long)mj * N + col] = sums[j];
    }
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(2) * WARP_SIZE, 1) void quant_gemv_q4_k_q8_1_mwr_n2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q4_k_q8_1_mwr_ntok<2>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Q4_K GEMV with fused F32→Q8_1 quantization + dp4a
//
// Same algorithm as quant_gemv_q4_k_q8_1 but quantizes the f32 activation
// in-register instead of reading from a pre-quantized Q8_1 buffer.
// Eliminates the separate quantize_f32_q8_1 kernel launch.
//
// Each 8-lane sub-warp (one chunk) quantizes 32 f32 values into Q8_1 using
// __shfl_xor_sync with offsets 1,2,4 (stays within the 8-lane boundary).
// ============================================================================

// Quantize 4 f32 values to packed int8x4, using sub-warp amax
// amax_inv = 127/amax (pre-computed), returns packed int32 of 4 signed bytes
static __device__ __forceinline__ int quantize_4f32(
    float f0, float f1, float f2, float f3, float amax_inv
) {
    int q0 = (int)roundf(f0 * amax_inv);
    int q1 = (int)roundf(f1 * amax_inv);
    int q2 = (int)roundf(f2 * amax_inv);
    int q3 = (int)roundf(f3 * amax_inv);
    q0 = min(max(q0, -128), 127);
    q1 = min(max(q1, -128), 127);
    q2 = min(max(q2, -128), 127);
    q3 = min(max(q3, -128), 127);
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

// Sub-warp (8 lanes) reduction for max absolute value of 4 floats per lane
static __device__ __forceinline__ float subwarp_amax4(float f0, float f1, float f2, float f3) {
    float a = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    // Reduce across 8 lanes within the chunk (offsets 4,2,1 stay within 8-lane boundary)
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 4));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 1));
    return a;
}

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q4_k_fused(
    const float* __restrict__ activation,  // [M, K] f32
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int q4k_blocks_per_row = K / 256;
    const unsigned int q4k_row_bytes = q4k_blocks_per_row * 144;

    const unsigned char* w_row = weight + col * q4k_row_bytes;
    const float* act_row = activation + m * K;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;

    float acc = 0.0f;

    for (unsigned int b = 0; b < q4k_blocks_per_row; b++) {
        const unsigned char* q4k_block = w_row + b * 144;
        float d4 = __half2float(*reinterpret_cast<const __half*>(q4k_block));
        float dmin4 = __half2float(*reinterpret_cast<const __half*>(q4k_block + 2));
        const unsigned char* sc = q4k_block + 4;
        const unsigned char* qs = q4k_block + 16;

        unsigned char scales[8], mvals[8];
        for (int i = 0; i < 4; i++) {
            scales[i] = sc[i] & 0x3F;
            mvals[i] = sc[i + 4] & 0x3F;
        }
        for (int i = 4; i < 8; i++) {
            scales[i] = (sc[i + 4] & 0x0F) | ((sc[i - 4] >> 6) << 4);
            mvals[i] = (sc[i + 4] >> 4) | ((sc[i] >> 6) << 4);
        }

        int v = *reinterpret_cast<const int*>(qs + lane_id * 4);
        int v_lo = v & 0x0F0F0F0F;
        int v_hi = (v >> 4) & 0x0F0F0F0F;

        int j_lo = chunk * 2;
        int j_hi = chunk * 2 + 1;

        // Fused quantize: load f32 activation, quantize in-register
        unsigned int act_base = b * 256;

        // Q8_1 block j_lo: 32 elements at act_base + j_lo*32
        float f_lo0 = act_row[act_base + j_lo * 32 + pos];
        float f_lo1 = act_row[act_base + j_lo * 32 + pos + 1];
        float f_lo2 = act_row[act_base + j_lo * 32 + pos + 2];
        float f_lo3 = act_row[act_base + j_lo * 32 + pos + 3];

        float amax_lo = subwarp_amax4(f_lo0, f_lo1, f_lo2, f_lo3);
        float d8_lo = amax_lo / 127.0f;
        float id_lo = (amax_lo != 0.0f) ? 127.0f / amax_lo : 0.0f;
        int u_lo = quantize_4f32(f_lo0, f_lo1, f_lo2, f_lo3, id_lo);

        // Q8_1 block j_hi: 32 elements at act_base + j_hi*32
        float f_hi0 = act_row[act_base + j_hi * 32 + pos];
        float f_hi1 = act_row[act_base + j_hi * 32 + pos + 1];
        float f_hi2 = act_row[act_base + j_hi * 32 + pos + 2];
        float f_hi3 = act_row[act_base + j_hi * 32 + pos + 3];

        float amax_hi = subwarp_amax4(f_hi0, f_hi1, f_hi2, f_hi3);
        float d8_hi = amax_hi / 127.0f;
        float id_hi = (amax_hi != 0.0f) ? 127.0f / amax_hi : 0.0f;
        int u_hi = quantize_4f32(f_hi0, f_hi1, f_hi2, f_hi3, id_hi);

        // dp4a + accumulate (same as non-fused kernel)
        int dot_lo = dp4a(v_lo, u_lo, 0);
        int dot_hi = dp4a(v_hi, u_hi, 0);

        int sumi_lo = dp4a(0x01010101, u_lo, 0);
        int sumi_hi = dp4a(0x01010101, u_hi, 0);

        acc += d4 * d8_lo * (float)(dot_lo * (int)scales[j_lo])
             + d4 * d8_hi * (float)(dot_hi * (int)scales[j_hi])
             - dmin4 * d8_lo * (float)(sumi_lo * (int)mvals[j_lo])
             - dmin4 * d8_hi * (float)(sumi_hi * (int)mvals[j_hi]);
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);

    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q6_K GEMV with dp4a (Q8_1 activation)
//
// Each warp handles 1 output column. 8 warps per block.
// Q6_K block: 210 bytes, 256 elements in 2 halves of 128.
// Each half has 4 groups of 32 elements (q1..q4), each with its own scale.
//
// Lane mapping per half:
//   block_in_pass = lane/8 (0..3) → which group (q1/q2/q3/q4)
//   pos = (lane%8)*4 (0,4,...,28) → position within the 32-element group
//
// Q6_K element = 6-bit unsigned (0..63), stored as:
//   low 4 bits in ql[], high 2 bits in qh[]
// We compute dot(q6, q8) - 32*sum(q8) to handle the -32 offset.
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q6_k_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int q6k_blocks_per_row = K / 256;
    const unsigned int q6k_row_bytes = q6k_blocks_per_row * 210;
    const unsigned int q8_blocks_per_row = K / 32;

    const unsigned char* w_row = weight + col * q6k_row_bytes;
    const unsigned char* q8_row = q8_act + m * q8_blocks_per_row * 36;

    const int block_in_pass = lane_id / 8;   // 0..3 (q1/q2/q3/q4 group)
    const int pos = (lane_id % 8) * 4;       // 0,4,8,...,28
    const int is = pos >= 16 ? 1 : 0;        // scale sub-index

    float acc = 0.0f;

    for (unsigned int b = 0; b < q6k_blocks_per_row; b++) {
        const unsigned char* blk = w_row + b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        // d is f16 at offset 208; 210-byte blocks may be 2-byte aligned — safe for __half
        __half d6_h;
        memcpy(&d6_h, blk + 208, 2);
        float d6 = __half2float(d6_h);

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int ql_base = half * 64;
            int qh_base = half * 32;
            int sc_base = half * 8;

            int q8_idx = b * 8 + half * 4 + block_in_pass;

            // Load Q8_1 scale and 4 int8 activation values
            float d8 = __half2float(*(const __half*)(q8_row + q8_idx * 36));
            int u = *(const int*)(q8_row + q8_idx * 36 + 4 + pos);

            // Load ql and qh bytes (unaligned — Q6_K blocks are 210 bytes)
            int ql4_lo = load_int_ua(ql + ql_base + pos);
            int ql4_hi = load_int_ua(ql + ql_base + 32 + pos);
            int qh4    = load_int_ua(qh + qh_base + pos);

            // Unpack 4 unsigned Q6_K values (0..63) based on group
            int q6;
            int scale;
            switch (block_in_pass) {
                case 0:  // q1: ql low nibble + qh bits 0-1
                    q6 = (ql4_lo & 0x0F0F0F0F) | ((qh4 & 0x03030303) << 4);
                    scale = (int)sc[sc_base + is];
                    break;
                case 1:  // q2: ql[+32] low nibble + qh bits 2-3
                    q6 = (ql4_hi & 0x0F0F0F0F) | ((qh4 & 0x0C0C0C0C) << 2);
                    scale = (int)sc[sc_base + is + 2];
                    break;
                case 2:  // q3: ql high nibble + qh bits 4-5
                    q6 = ((ql4_lo >> 4) & 0x0F0F0F0F) | (qh4 & 0x30303030);
                    scale = (int)sc[sc_base + is + 4];
                    break;
                default: // q4: ql[+32] high nibble + qh bits 6-7
                    q6 = ((ql4_hi >> 4) & 0x0F0F0F0F) | ((qh4 & 0xC0C0C0C0) >> 2);
                    scale = (int)sc[sc_base + is + 6];
                    break;
            }

            // dp4a: dot(q6_unsigned, q8) and sum(q8)
            int dot = dp4a(q6, u, 0);
            int sumi = dp4a(0x01010101, u, 0);

            // dot(q6-32, q8) = dot(q6, q8) - 32*sum(q8)
            acc += d6 * d8 * (float)scale * ((float)dot - 32.0f * (float)sumi);
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);

    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q6_K GEMV with multi-warp K-reduction (MWR)
//
// Same multi-warp pattern as Q4_K MWR. Key Q6_K-specific optimization:
// __vsubss4 to handle the -32 zero-point offset in integer domain,
// eliminating the separate sumi dp4a and float correction.
//
// Grid: (N, M, 1), Block: (128, 1, 1) — 4 warps cooperating on K
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q6_k_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    const int q6k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q6k_bpr * 210;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    // Each lane processes one Q8_1 sub-block per Q6_K block per half.
    // block_in_pass (0-3) selects which of the 4 sub-blocks within a half.
    // BRANCHLESS: avoid 4-way warp divergence from switch(block_in_pass).
    const int block_in_pass = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int is = pos >= 16 ? 1 : 0;

    // Pre-compute branchless selection parameters
    const int use_hi = block_in_pass & 1;      // 0: use ql_lo, 1: use ql_hi
    const int ql_shift = (block_in_pass & 2) ? 4 : 0;
    const int qh_shift = block_in_pass * 2;     // qh bit pair position (0,2,4,6)
    const unsigned int qh_mask = 0x03030303u << qh_shift;
    const int qh_left = 4 - qh_shift;           // 4, 2, 0, -2
    const int sc_offset = block_in_pass * 2 + is;

    float acc = 0.0f;

    for (int b = warp_id; b < q6k_bpr; b += NWARPS_K) {
        const unsigned char* blk = w_row + b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        __half d6_h;
        memcpy(&d6_h, blk + 208, 2);
        float d6 = __half2float(d6_h);

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int ql_base = half * 64;
            int qh_base = half * 32;
            int sc_base = half * 8;
            int q8_idx = b * 8 + half * 4 + block_in_pass;

            float d8 = __half2float(*(const __half*)(q8_row + q8_idx * 36));
            int u = *(const int*)(q8_row + q8_idx * 36 + 4 + pos);

            int ql4 = load_int_ua(ql + ql_base + (use_hi ? 32 : 0) + pos);
            int qh4 = load_int_ua(qh + qh_base + pos);
            int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
            unsigned int qh_bits = (unsigned int)qh4 & qh_mask;
            int qh_positioned = (int)((qh_left >= 0)
                ? (qh_bits << qh_left)
                : (qh_bits >> (-qh_left)));
            int q6_unsigned = ql_nibble | qh_positioned;

            int scale = (int)sc[sc_base + sc_offset];

            int q6_signed = __vsubss4(q6_unsigned, 0x20202020);
            int dot = dp4a(q6_signed, u, 0);

            acc += d6 * d8 * (float)(dot * scale);
        }
    }

    // Multi-warp reduction via shared memory
    __shared__ float smem[NWARPS_K][WARP_SIZE];
    smem[warp_id][lane_id] = acc;
    __syncthreads();

    if (warp_id != 0) return;

    float sum = smem[0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++)
        sum += smem[w][lane_id];

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    if (lane_id == 0) output[m * N + col] = sum;
}

// ============================================================================
// Q6_K GEMV with multi-warp K-reduction, 2 output columns per block (M = 1)
//
// Grid: (ceil(N / 2), M, 1) — two output columns per block
// Block: (128, 1, 1) — 4 warps cooperating on K
//
// Loads Q8_1 activation once per (b, half, lane_id) and reuses it across both
// output columns. Hoists the d6 multiply out of the 2-half loop so each
// super-block multiplies by d6 once per column.
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q6_k_q8_1_mwr_r2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col0 = blockIdx.x * 2;
    if (col0 >= N) return;
    const unsigned int col1 = col0 + 1;
    const bool has1 = (col1 < N);
    const unsigned int m = blockIdx.y;

    const int q6k_bpr = K / 256;
    const int q8_bpr = K / 32;
    const unsigned long long row_bytes = (unsigned long long)q6k_bpr * 210;

    const unsigned char* w_row0 = weight + (unsigned long long)col0 * row_bytes;
    const unsigned char* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int block_in_pass = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int is = pos >= 16 ? 1 : 0;

    const int use_hi = block_in_pass & 1;
    const int ql_shift = (block_in_pass & 2) ? 4 : 0;
    const int qh_shift = block_in_pass * 2;
    const unsigned int qh_mask = 0x03030303u << qh_shift;
    const int qh_left = 4 - qh_shift;
    const int sc_offset = block_in_pass * 2 + is;
    const int ql_lane_off = (use_hi ? 32 : 0) + pos;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = warp_id; b < q6k_bpr; b += NWARPS_K) {
        const unsigned char* blk0 = w_row0 + b * 210;
        const unsigned char* blk1 = w_row1 + b * 210;

        const unsigned char* ql0 = blk0;
        const unsigned char* qh0 = blk0 + 128;
        const signed char* sc0 = (const signed char*)(blk0 + 192);
        __half d6_0_h;
        memcpy(&d6_0_h, blk0 + 208, 2);
        const float d6_0 = __half2float(d6_0_h);

        const unsigned char* ql1 = blk1;
        const unsigned char* qh1 = blk1 + 128;
        const signed char* sc1 = (const signed char*)(blk1 + 192);
        __half d6_1_h;
        memcpy(&d6_1_h, blk1 + 208, 2);
        const float d6_1 = __half2float(d6_1_h);

        float half_sum0 = 0.0f;
        float half_sum1 = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int ql_base = half * 64;
            const int qh_base = half * 32;
            const int sc_base = half * 8;
            const int q8_idx = b * 8 + half * 4 + block_in_pass;

            const float d8 = __half2float(*(const __half*)(q8_row + q8_idx * 36));
            const int u = *(const int*)(q8_row + q8_idx * 36 + 4 + pos);

            // Column 0
            {
                const int ql4 = load_int_ua(ql0 + ql_base + ql_lane_off);
                const int qh4 = load_int_ua(qh0 + qh_base + pos);
                const int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
                const unsigned int qh_bits = (unsigned int)qh4 & qh_mask;
                const int qh_positioned = (int)((qh_left >= 0)
                    ? (qh_bits << qh_left)
                    : (qh_bits >> (-qh_left)));
                const int q6_signed = __vsubss4(ql_nibble | qh_positioned, 0x20202020);
                const int scale = (int)sc0[sc_base + sc_offset];
                const int dot = dp4a(q6_signed, u, 0);
                half_sum0 += d8 * (float)(dot * scale);
            }

            // Column 1 (clamped to col0 when !has1)
            {
                const int ql4 = load_int_ua(ql1 + ql_base + ql_lane_off);
                const int qh4 = load_int_ua(qh1 + qh_base + pos);
                const int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
                const unsigned int qh_bits = (unsigned int)qh4 & qh_mask;
                const int qh_positioned = (int)((qh_left >= 0)
                    ? (qh_bits << qh_left)
                    : (qh_bits >> (-qh_left)));
                const int q6_signed = __vsubss4(ql_nibble | qh_positioned, 0x20202020);
                const int scale = (int)sc1[sc_base + sc_offset];
                const int dot = dp4a(q6_signed, u, 0);
                half_sum1 += d8 * (float)(dot * scale);
            }
        }

        acc0 += d6_0 * half_sum0;
        acc1 += d6_1 * half_sum1;
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);

    __shared__ float smem[2][NWARPS_K];
    if (lane_id == 0) {
        smem[0][warp_id] = acc0;
        smem[1][warp_id] = acc1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[(unsigned long long)m * N + col0] =
            smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3];
        if (has1) {
            output[(unsigned long long)m * N + col1] =
                smem[1][0] + smem[1][1] + smem[1][2] + smem[1][3];
        }
    }
}

// ============================================================================
// Token-batched Q6_K GEMV with dp4a (Q6_K weight × Q8_1 activation)
//
// Same transform as the Q4_K tile above: the token index enters
// `quant_gemv_q6_k_q8_1_mwr` only as the activation base pointer and the
// output offset, so one block covers NTOK consecutive tokens and the Q6_K
// decode — the ql/qh recombination, the -32 zero point via `__vsubss4`, and
// the per-16 signed scale — runs once for all of them.
//
// Grid: (N, ceil(M / NTOK), 1); block from `mwr_nwarps_ntok(NTOK)`.
// Ragged tail handled exactly as in the Q4_K tile: clamped activation row,
// gated write, both early exits block-uniform.
// ============================================================================

template <int NTOK>
static __device__ __forceinline__ void quant_gemv_q6_k_q8_1_mwr_ntok(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    constexpr int NWARPS = mwr_nwarps_ntok(NTOK);

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const unsigned int m0 = blockIdx.y * NTOK;
    if (col >= (int)N || m0 >= M) return;

    const int q6k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q6k_bpr * 210;

    const unsigned char* q8_rows[NTOK];
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = (m0 + j < M) ? (m0 + j) : (M - 1);
        q8_rows[j] = q8_act + (unsigned long long)mj * q8_bpr * 36;
    }

    // Same branchless lane mapping as the single-token kernel.
    const int block_in_pass = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int is = pos >= 16 ? 1 : 0;

    const int use_hi = block_in_pass & 1;
    const int ql_shift = (block_in_pass & 2) ? 4 : 0;
    const int qh_shift = block_in_pass * 2;
    const unsigned int qh_mask = 0x03030303u << qh_shift;
    const int qh_left = 4 - qh_shift;
    const int sc_offset = block_in_pass * 2 + is;

    float acc[NTOK];
    #pragma unroll
    for (int j = 0; j < NTOK; j++) acc[j] = 0.0f;

    for (int b = warp_id; b < q6k_bpr; b += NWARPS) {
        const unsigned char* blk = w_row + b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        __half d6_h;
        memcpy(&d6_h, blk + 208, 2);
        const float d6 = __half2float(d6_h);

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int ql_base = half * 64;
            const int qh_base = half * 32;
            const int sc_base = half * 8;
            const int q8_idx = b * 8 + half * 4 + block_in_pass;

            // Weight decode and scale lookup: token-invariant, hoisted above
            // the token loop.
            const int ql4 = load_int_ua(ql + ql_base + (use_hi ? 32 : 0) + pos);
            const int qh4 = load_int_ua(qh + qh_base + pos);
            const int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
            const unsigned int qh_bits = (unsigned int)qh4 & qh_mask;
            const int qh_positioned = (int)((qh_left >= 0)
                ? (qh_bits << qh_left)
                : (qh_bits >> (-qh_left)));
            const int q6_unsigned = ql_nibble | qh_positioned;
            const int q6_signed = __vsubss4(q6_unsigned, 0x20202020);
            const int scale = (int)sc[sc_base + sc_offset];

            #pragma unroll
            for (int j = 0; j < NTOK; j++) {
                const unsigned char* q8_row = q8_rows[j];
                const float d8 = __half2float(*(const __half*)(q8_row + q8_idx * 36));
                const int u = *(const int*)(q8_row + q8_idx * 36 + 4 + pos);
                const int dot = dp4a(q6_signed, u, 0);
                acc[j] += d6 * d8 * (float)(dot * scale);
            }
        }
    }

    __shared__ float smem[NWARPS - 1][NTOK][WARP_SIZE];
    float sums[NTOK];
    mwr_reduce_ntok<NTOK, NWARPS>(acc, warp_id, lane_id, smem, sums);

    if (warp_id != 0 || lane_id != 0) return;
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = m0 + j;
        if (mj < M) output[(unsigned long long)mj * N + col] = sums[j];
    }
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(2) * WARP_SIZE, 1) void quant_gemv_q6_k_q8_1_mwr_n2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q6_k_q8_1_mwr_ntok<2>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(4) * WARP_SIZE, 1) void quant_gemv_q6_k_q8_1_mwr_n4(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q6_k_q8_1_mwr_ntok<4>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Q6_K GEMV (F32 activation) — fallback for non-dp4a GPUs
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q6_k_f32(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const unsigned int warp_id = threadIdx.x / WARP_SIZE;
    const unsigned int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int col = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const unsigned int m = blockIdx.y;
    if (col >= N) return;

    const unsigned int blocks_per_row = K / 256;
    const unsigned int row_bytes = blocks_per_row * 210;
    const float* act_row = activation + m * K;
    const unsigned char* w_row = weight + col * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w_row + b * 210;
        const unsigned char* ql = block;
        const unsigned char* qh = block + 128;
        const signed char* sc = reinterpret_cast<const signed char*>(block + 192);
        float d = __half2float(*reinterpret_cast<const __half*>(block + 208));
        unsigned int base = b * 256;

        #pragma unroll
        for (int n_half = 0; n_half < 2; n_half++) {
            int y_base = n_half * 128;
            int ql_base = n_half * 64;
            int qh_base = n_half * 32;
            int sc_base = n_half * 8;
            int is = lane_id / 16;

            unsigned char ql_lo = ql[ql_base + lane_id];
            unsigned char ql_hi = ql[ql_base + lane_id + 32];
            unsigned char qh_val = qh[qh_base + lane_id];

            int q1 = (int)((ql_lo & 0x0F) | ((qh_val & 0x03) << 4)) - 32;
            int q2 = (int)((ql_hi & 0x0F) | (((qh_val >> 2) & 0x03) << 4)) - 32;
            int q3 = (int)((ql_lo >> 4) | (((qh_val >> 4) & 0x03) << 4)) - 32;
            int q4 = (int)((ql_hi >> 4) | (((qh_val >> 6) & 0x03) << 4)) - 32;

            acc += act_row[base + y_base + lane_id]      * (d * (float)sc[sc_base + is]     * (float)q1);
            acc += act_row[base + y_base + lane_id + 32]  * (d * (float)sc[sc_base + is + 2] * (float)q2);
            acc += act_row[base + y_base + lane_id + 64]  * (d * (float)sc[sc_base + is + 4] * (float)q3);
            acc += act_row[base + y_base + lane_id + 96]  * (d * (float)sc[sc_base + is + 6] * (float)q4);
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Fused SwiGLU GEMV: silu(x @ gate_w) * (x @ up_w) in one kernel
//
// Same MWR pattern as quant_gemv_q4_k_q8_1_mwr but computes TWO dot products
// (gate and up) sharing Q8_1 activation reads, then applies silu*mul before
// writing. Eliminates 2 kernel launches and 1 intermediate buffer vs separate.
//
// Grid: (N, M, 1), Block: (128, 1, 1) — 4 warps cooperating on K
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void fused_swiglu_q4k_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    const int q4k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* g_row = gate_weight + (unsigned long long)col * q4k_bpr * 144;
    const unsigned char* u_row = up_weight   + (unsigned long long)col * q4k_bpr * 144;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int b = warp_id; b < q4k_bpr; b += NWARPS_K) {
        // Gate weight block
        const unsigned char* gblk = g_row + b * 144;
        float gd4 = __half2float(*(const __half*)gblk);
        float gdmin4 = __half2float(*(const __half*)(gblk + 2));
        const unsigned char* gsc = gblk + 4;
        const unsigned char* gqs = gblk + 16;

        // Up weight block
        const unsigned char* ublk = u_row + b * 144;
        float ud4 = __half2float(*(const __half*)ublk);
        float udmin4 = __half2float(*(const __half*)(ublk + 2));
        const unsigned char* usc = ublk + 4;
        const unsigned char* uqs = ublk + 16;

        // Shared Q8_1 activation (read ONCE for both projections)
        int q8_idx_lo = b * 8 + j_lo;
        int q8_idx_hi = b * 8 + j_hi;
        float d8_lo = __half2float(*(const __half*)(q8_row + q8_idx_lo * 36));
        float d8_hi = __half2float(*(const __half*)(q8_row + q8_idx_hi * 36));
        int u_lo = *(const int*)(q8_row + q8_idx_lo * 36 + 4 + pos);
        int u_hi = *(const int*)(q8_row + q8_idx_hi * 36 + 4 + pos);
        int sumi_lo = dp4a(0x01010101, u_lo, 0);
        int sumi_hi = dp4a(0x01010101, u_hi, 0);

        // Gate projection dot product
        {
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(gsc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);
            int v = *(const int*)(gqs + lane_id * 4);
            int dot_lo = dp4a(v & 0x0F0F0F0F, u_lo, 0);
            int dot_hi = dp4a((v >> 4) & 0x0F0F0F0F, u_hi, 0);
            gate_acc += gd4 * d8_lo * (float)(dot_lo * (int)scale_lo)
                      + gd4 * d8_hi * (float)(dot_hi * (int)scale_hi)
                      - gdmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
                      - gdmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }

        // Up projection dot product
        {
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(usc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);
            int v = *(const int*)(uqs + lane_id * 4);
            int dot_lo = dp4a(v & 0x0F0F0F0F, u_lo, 0);
            int dot_hi = dp4a((v >> 4) & 0x0F0F0F0F, u_hi, 0);
            up_acc += ud4 * d8_lo * (float)(dot_lo * (int)scale_lo)
                    + ud4 * d8_hi * (float)(dot_hi * (int)scale_hi)
                    - udmin4 * d8_lo * (float)(sumi_lo * (int)min_lo)
                    - udmin4 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }
    }

    // Multi-warp reduction via shared memory (2 accumulators)
    __shared__ float smem[2][NWARPS_K][WARP_SIZE];
    smem[0][warp_id][lane_id] = gate_acc;
    smem[1][warp_id][lane_id] = up_acc;
    __syncthreads();

    if (warp_id != 0) return;

    float gate_sum = smem[0][0][lane_id];
    float up_sum = smem[1][0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++) {
        gate_sum += smem[0][w][lane_id];
        up_sum += smem[1][w][lane_id];
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, offset);
    }

    if (lane_id == 0) output[m * N + col] = silu_f(gate_sum) * up_sum;
}

// ============================================================================
// Fused SwiGLU GEMV for Q6_K weights
// Same structure as Q4_K version but with Q6_K unpacking + __vsubss4
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void fused_swiglu_q6k_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    const int q6k_bpr = K / 256;
    const int q8_bpr = K / 32;

    const unsigned char* g_row = gate_weight + (unsigned long long)col * q6k_bpr * 210;
    const unsigned char* u_row = up_weight   + (unsigned long long)col * q6k_bpr * 210;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int block_in_pass = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int is = pos >= 16 ? 1 : 0;

    // Branchless selection parameters (same as Q6_K MWR kernel)
    const int use_hi = block_in_pass & 1;
    const int ql_shift = (block_in_pass & 2) ? 4 : 0;
    const int qh_shift = block_in_pass * 2;
    const unsigned int qh_mask = 0x03030303u << qh_shift;
    const int qh_left = 4 - qh_shift;
    const int sc_offset = block_in_pass * 2 + is;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int b = warp_id; b < q6k_bpr; b += NWARPS_K) {
        const unsigned char* gblk = g_row + b * 210;
        const unsigned char* ublk = u_row + b * 210;

        const unsigned char* g_ql = gblk;
        const unsigned char* g_qh = gblk + 128;
        const signed char* g_sc = (const signed char*)(gblk + 192);
        __half g_d6_h; memcpy(&g_d6_h, gblk + 208, 2);
        float g_d6 = __half2float(g_d6_h);

        const unsigned char* u_ql = ublk;
        const unsigned char* u_qh = ublk + 128;
        const signed char* u_sc = (const signed char*)(ublk + 192);
        __half u_d6_h; memcpy(&u_d6_h, ublk + 208, 2);
        float u_d6 = __half2float(u_d6_h);

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int ql_base = half * 64;
            int qh_base = half * 32;
            int sc_base = half * 8;
            int q8_idx = b * 8 + half * 4 + block_in_pass;

            float d8 = __half2float(*(const __half*)(q8_row + q8_idx * 36));
            int u = *(const int*)(q8_row + q8_idx * 36 + 4 + pos);

            // Gate: branchless Q6_K unpack
            {
                int ql4_lo = load_int_ua(g_ql + ql_base + pos);
                int ql4_hi = load_int_ua(g_ql + ql_base + 32 + pos);
                int qh4    = load_int_ua(g_qh + qh_base + pos);
                int ql4 = use_hi ? ql4_hi : ql4_lo;
                int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
                int qh_bits = qh4 & qh_mask;
                int qh_positioned = (qh_left >= 0) ? (qh_bits << qh_left) : ((unsigned int)qh_bits >> (-qh_left));
                int q6_signed = __vsubss4(ql_nibble | qh_positioned, 0x20202020);
                gate_acc += g_d6 * d8 * (float)(dp4a(q6_signed, u, 0) * (int)g_sc[sc_base + sc_offset]);
            }

            // Up: branchless Q6_K unpack
            {
                int ql4_lo = load_int_ua(u_ql + ql_base + pos);
                int ql4_hi = load_int_ua(u_ql + ql_base + 32 + pos);
                int qh4    = load_int_ua(u_qh + qh_base + pos);
                int ql4 = use_hi ? ql4_hi : ql4_lo;
                int ql_nibble = (ql4 >> ql_shift) & 0x0F0F0F0F;
                int qh_bits = qh4 & qh_mask;
                int qh_positioned = (qh_left >= 0) ? (qh_bits << qh_left) : ((unsigned int)qh_bits >> (-qh_left));
                int q6_signed = __vsubss4(ql_nibble | qh_positioned, 0x20202020);
                up_acc += u_d6 * d8 * (float)(dp4a(q6_signed, u, 0) * (int)u_sc[sc_base + sc_offset]);
            }
        }
    }

    // Multi-warp reduction
    __shared__ float smem[2][NWARPS_K][WARP_SIZE];
    smem[0][warp_id][lane_id] = gate_acc;
    smem[1][warp_id][lane_id] = up_acc;
    __syncthreads();

    if (warp_id != 0) return;

    float gate_sum = smem[0][0][lane_id];
    float up_sum = smem[1][0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++) {
        gate_sum += smem[0][w][lane_id];
        up_sum += smem[1][w][lane_id];
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, offset);
    }

    if (lane_id == 0) output[m * N + col] = silu_f(gate_sum) * up_sum;
}

// ============================================================================
// Q8_0 GEMV with dp4a (Q8_0 weight × Q8_1 activation)
//
// Q8_0 block = 34 bytes per 32 elements: [d: f16 (2B), qs: i8×32 (32B)]
// Q8_1 block = 36 bytes per 32 elements: [d: f16 (2B), s: f16 (2B), qs: i8×32 (32B)]
//
// 1:1 block mapping (both 32 elements). Each 8-lane chunk covers one block pair
// (8 lanes × 4 bytes dp4a = 32 elements). 4 chunks per warp = 4 blocks per warp
// per iteration. Much simpler than Q4_K: no nibble unpacking, no scales/mins.
//
// MWR4: 128 threads = 4 warps cooperating on K, 1 block per output column.
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q8_0_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    // Follow Q4_K structure: virtual super-blocks of 8 Q8_0 blocks (256 elements).
    //
    // A Q8_0 block is 32 elements, NOT the 256 a K-quant super-block holds, so
    // the group count must round UP. `K / 256` truncates every row shorter than
    // 256 to ZERO groups, which skips the accumulation loop entirely and writes
    // an all-zero output. VoxCPM2 has three [64, 1024] projections that hit
    // exactly that: K = 64 is two blocks, and only Q8_0 can encode them at all
    // (a K-quant needs 256 per row, so Q6_K and Q4_K leave them F32).
    const int q8_bpr = K / 32; // Q8_1 blocks per row
    const int sbpr = (q8_bpr + 7) / 8; // groups of 8 blocks, rounded up

    const unsigned char* w_row = weight + (unsigned long long)col * q8_bpr * 34;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;      // same as Q4_K
    const int j_hi = chunk * 2 + 1;

    float acc = 0.0f;

    // Each warp strides over super-blocks with step NWARPS_K (same as Q4_K)
    for (int sb = warp_id; sb < sbpr; sb += NWARPS_K) {
        // Two Q8_0 sub-blocks per chunk (j_lo, j_hi), same pattern as Q4_K
        // A trailing group is partial whenever the row is not a multiple of 8
        // blocks, so each half is bounds-checked rather than read past the row.
        const int q8_0_idx_lo = sb * 8 + j_lo;
        const int q8_0_idx_hi = sb * 8 + j_hi;

        if (q8_0_idx_lo < q8_bpr) {
            const unsigned char* wblk = w_row + q8_0_idx_lo * 34;
            float dw = __half2float(*(const __half*)wblk);
            int w = load_int_ua(wblk + 2 + pos);
            float da = __half2float(*(const __half*)(q8_row + q8_0_idx_lo * 36));
            int a = *(const int*)(q8_row + q8_0_idx_lo * 36 + 4 + pos);
            acc += dw * da * (float)dp4a(w, a, 0);
        }
        if (q8_0_idx_hi < q8_bpr) {
            const unsigned char* wblk = w_row + q8_0_idx_hi * 34;
            float dw = __half2float(*(const __half*)wblk);
            int w = load_int_ua(wblk + 2 + pos);
            float da = __half2float(*(const __half*)(q8_row + q8_0_idx_hi * 36));
            int a = *(const int*)(q8_row + q8_0_idx_hi * 36 + 4 + pos);
            acc += dw * da * (float)dp4a(w, a, 0);
        }
    }

    // Multi-warp reduction via shared memory (identical to Q4_K)
    __shared__ float smem[NWARPS_K][WARP_SIZE];
    smem[warp_id][lane_id] = acc;
    __syncthreads();

    if (warp_id != 0) return;

    float sum = smem[0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++)
        sum += smem[w][lane_id];

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    if (lane_id == 0) output[m * N + col] = sum;
}

// ============================================================================
// Token-batched Q8_0 GEMV with dp4a (Q8_0 weight × Q8_1 activation)
//
// `quant_gemv_q8_0_q8_1_mwr` above launches grid (N, M, 1): one block per
// (output column, token), so the whole weight matrix is re-read once per
// token and the weight traffic grows linearly with M.
//
// The weight decode there is already token-invariant — the token index enters
// only as the activation base pointer and the output offset — so one block can
// cover NTOK consecutive tokens, load and decode each weight block ONCE, and
// dot-product it against every token column in an unrolled loop. That is the
// shape ggml-cuda's `mul_mat_vec_q<type, ncols_dst>` uses
// (`ggml-cuda/mmvq.cu`), with `ncols_dst` a compile-time tile width.
//
// The block also tiles the output-row axis: it covers ROWS consecutive output
// columns of the weight matrix, and each activation word a thread loads is
// dot-producted against the weight word of every one of them. The activation
// load is then paid once per ROWS outputs instead of once per output, which is
// where the traffic goes at wide tiles. ROWS defaults to `mwr_rows_ntok` in
// gemv/common.cuh, the counterpart of ggml-cuda's `calc_rows_per_block`; the
// `_r4` instance below overrides it to 4 at NTOK = 1, where the activation
// row is otherwise re-read once per output column; `dispatch_gemv` selects
// it at m = 1, measured against `quant_gemv_q8_0_q8_1_mwr`.
//
// Grid: (ceil(N / ROWS), ceil(M / NTOK), 1) — ROWS output columns, NTOK tokens
// per block.
// Block: (mwr_nwarps_ntok(NTOK) * WARP_SIZE, 1, 1) — warps cooperating on K.
// The warp count follows the tile width rather than staying fixed, because a
// wider tile carries more accumulators per thread; see `mwr_nwarps_ntok` in
// gemv/common.cuh for the trade-off and its ggml-cuda counterpart. The launch
// side must size the block and the grid's x extent from the same two
// functions.
//
// Ragged tail: M need not be a multiple of NTOK. Each token slot clamps its
// activation row index to M - 1, so every load stays inside the activation
// buffer, and the write is skipped for slots past M - 1. A clamped slot
// therefore recomputes the last token's dot product and discards it, which
// costs at most NTOK - 1 wasted columns in one block of the grid. N need not
// be a multiple of ROWS either, and the output-row axis is handled the same
// way: the weight row index is clamped to N - 1 so the weight walk stays in
// bounds, and the write is skipped for slots past N - 1.
//
// The existing single-token kernel is kept: it serves M = 1, where this
// kernel's token loop is pure overhead, and the fused-SwiGLU sibling below
// shares its shape.
// ============================================================================

template <int NTOK, int ROWS = mwr_rows_ntok(NTOK)>
static __device__ __forceinline__ void quant_gemv_q8_0_q8_1_mwr_ntok(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    constexpr int NWARPS = mwr_nwarps_ntok(NTOK);

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const unsigned int n0 = blockIdx.x * ROWS;
    const unsigned int m0 = blockIdx.y * NTOK;
    // Uniform across the block, so the barrier inside the reduction below is
    // still reached by every thread that does not take this exit.
    if (n0 >= N || m0 >= M) return;

    // Rounded UP for the same reason as the single-token kernel: a Q8_0 block
    // is 32 elements, so `K / 256` would truncate a short row to zero groups.
    const int q8_bpr = K / 32;         // Q8_1 blocks per row
    const int sbpr = (q8_bpr + 7) / 8; // groups of 8 blocks, rounded up

    // Ragged output-row tail: clamp, never walk past the weight matrix.
    const unsigned char* w_rows[ROWS];
    #pragma unroll
    for (int i = 0; i < ROWS; i++) {
        const unsigned int ni = (n0 + i < N) ? (n0 + i) : (N - 1);
        w_rows[i] = weight + (unsigned long long)ni * q8_bpr * 34;
    }

    // Ragged tail: clamp, never read past the activation buffer.
    const unsigned char* q8_rows[NTOK];
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = (m0 + j < M) ? (m0 + j) : (M - 1);
        q8_rows[j] = q8_act + (unsigned long long)mj * q8_bpr * 36;
    }

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc[NTOK][ROWS];
    #pragma unroll
    for (int j = 0; j < NTOK; j++)
        #pragma unroll
        for (int i = 0; i < ROWS; i++) acc[j][i] = 0.0f;

    // One Q8_0 block index, against every (token, output row) of the tile.
    // The weight blocks are loaded and decoded outside the token loop — that
    // is what the token axis of the tile buys — and each activation word is
    // loaded once and reused across the ROWS weight words, which is what the
    // output-row axis buys.
    const auto accumulate = [&](int q8_0_idx) {
        float dw[ROWS];
        int w[ROWS];
        #pragma unroll
        for (int i = 0; i < ROWS; i++) {
            const unsigned char* wblk = w_rows[i] + q8_0_idx * 34;
            dw[i] = __half2float(*(const __half*)wblk);
            w[i] = load_int_ua(wblk + 2 + pos);
        }
        #pragma unroll
        for (int j = 0; j < NTOK; j++) {
            const unsigned char* ablk = q8_rows[j] + q8_0_idx * 36;
            const float da = __half2float(*(const __half*)ablk);
            const int a = *(const int*)(ablk + 4 + pos);
            #pragma unroll
            for (int i = 0; i < ROWS; i++) {
                acc[j][i] += dw[i] * da * (float)dp4a(w[i], a, 0);
            }
        }
    };

    for (int sb = warp_id; sb < sbpr; sb += NWARPS) {
        const int q8_0_idx_lo = sb * 8 + j_lo;
        const int q8_0_idx_hi = sb * 8 + j_hi;

        if (q8_0_idx_lo < q8_bpr) accumulate(q8_0_idx_lo);
        if (q8_0_idx_hi < q8_bpr) accumulate(q8_0_idx_hi);
    }

    __shared__ float smem[NWARPS - 1][NTOK][ROWS][WARP_SIZE];
    float sums[NTOK][ROWS];
    mwr_reduce_ntok<NTOK, ROWS, NWARPS>(acc, warp_id, lane_id, smem, sums);

    if (warp_id != 0 || lane_id != 0) return;
    #pragma unroll
    for (int j = 0; j < NTOK; j++) {
        const unsigned int mj = m0 + j;
        if (mj >= M) continue;
        #pragma unroll
        for (int i = 0; i < ROWS; i++) {
            const unsigned int ni = n0 + i;
            if (ni < N) output[(unsigned long long)mj * N + ni] = sums[j][i];
        }
    }
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(2) * WARP_SIZE, 1) void quant_gemv_q8_0_q8_1_mwr_n2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q8_0_q8_1_mwr_ntok<2>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(4) * WARP_SIZE, 1) void quant_gemv_q8_0_q8_1_mwr_n4(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q8_0_q8_1_mwr_ntok<4>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(8) * WARP_SIZE, 1) void quant_gemv_q8_0_q8_1_mwr_n8(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q8_0_q8_1_mwr_ntok<8>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(1) * WARP_SIZE, 1) void quant_gemv_q8_0_q8_1_mwr_r4(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q8_0_q8_1_mwr_ntok<1, 4>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Token-batched Q4_0 GEMV with dp4a (Q4_0 weight × Q8_1 activation)
//
// One block covers NTOK consecutive token columns and decodes each weight
// block once for all of them, instead of re-reading the whole weight matrix
// per token as `quant_gemv_q4_0_f32` at the top of this file does. Both the
// `_n2` and `_n4` tile widths exist; `dispatch_gemv` picks the narrowest one
// that covers M. Body and decode live in `gemv/legacy_ntok.cuh`, shared with
// Q5_0, Q4_1 and Q5_1; see the header for the lane map, the ragged-tail rule
// and the alignment constraint.
//
// There is no single-token sibling: at m = 1 the tile's spare column is pure
// overhead and the F32 kernel already serves that shape.
//
// `build.rs` compiles one PTX module per format file, and Q4_0's F32 GEMV
// lives in this translation unit, so its batched kernel does too. The other
// three legacy formats keep their F32 GEMV, and so their batched kernels,
// under `gemv/`.
// ============================================================================

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(2) * WARP_SIZE, 1) void quant_gemv_q4_0_q8_1_mwr_n2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_legacy_q8_1_mwr_ntok<LegacyQ40, 2>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(4) * WARP_SIZE, 1) void quant_gemv_q4_0_q8_1_mwr_n4(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_legacy_q8_1_mwr_ntok<LegacyQ40, 4>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Fused SwiGLU GEMV for Q8_0 weights (Q8_0 × Q8_1 dp4a)
// Same MWR pattern: reads Q8_1 activation once, computes gate+up dot products,
// applies silu(gate) * up.
// ============================================================================

// ============================================================================
// Q8_0 x Q8_1 -> f32  (MMQ: int8 tiles in shared memory, dp4a accumulation)
//
// # Why an int8 tile and not a dequantized f32 one
//
// A GEMM that dequantizes into shared memory spends 4 bytes per weight element
// and does f32 FMAs. Keeping the tile as int8 spends ONE byte and does dp4a,
// which retires four products per instruction. That is 4x less shared traffic
// and 4x less compute for the same result, and it is what lets the K tile grow
// enough that the barrier cost stops mattering.
//
// Against the f32-staged form at N = 4096, K = 14336, M = 512 on the same
// payload, the f32 form never reached bandwidth bound: it was bound by shared
// traffic and by a barrier every 32 elements of K.
//
// # Scales
//
// Both operands carry one scale per 32-element block, so a block's products are
// accumulated in INT32 and scaled once, not per element. `d_w * d_a` is exact in
// f32 here: both are binary16 values, and their product has at most 22
// significand bits.
//
// # The tiling
//
// BM = 128 rows x BN = 64 columns per block, walking K in steps of 32 (one
// Q8_0 block, one Q8_1 block — they share a 32-element granularity, so no
// staging step ever straddles a scale boundary). 256 threads each hold an
// 8x4 output patch.
//
// A larger BM is what cuts weight traffic: the weight is re-read once per
// M-tile, so M = 512 costs four passes at BM = 128 where it cost eight at 64.
// ============================================================================

#define MMQ_BM 128
#define MMQ_BN 64
#define MMQ_BK 32
// The MMQ kernels below pass the block size to `__launch_bounds__` and NOTHING
// else. A minimum-blocks-per-SM of 1 tells ptxas one resident block suffices,
// so it spends registers freely and occupancy falls; leaving it out lets ptxas
// size the register budget per target architecture. Same reasoning as the
// tensor-core variants in `mmq_mma/token_major.cuh`.
#define MMQ_THREADS 256
#define MMQ_TM 8
#define MMQ_TN 4
// Four consecutive k values per int, which is one dp4a operand.
#define MMQ_K4 (MMQ_BK / 4)

extern "C" __global__ __launch_bounds__(MMQ_THREADS) void quant_mmq_q8_0_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    // Indexed [k4][lane] so that threads reading the SAME k4 and consecutive
    // columns hit consecutive banks. The obvious [col][k] layout gives every
    // thread in a warp the same bank — a 16-way conflict on every load, and
    // measurably slower than not using dp4a at all.
    __shared__ int s_w[MMQ_K4][MMQ_BN];
    __shared__ int s_a[MMQ_K4][MMQ_BM];
    __shared__ float s_wd[MMQ_BN];
    __shared__ float s_ad[MMQ_BM];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid % WARP_SIZE;
    const unsigned int warp = tid / WARP_SIZE;
    const unsigned int warps = MMQ_THREADS / WARP_SIZE;

    const unsigned int row0 = blockIdx.y * MMQ_BM;
    const unsigned int col0 = blockIdx.x * MMQ_BN;
    const unsigned int bpr = K / 32;  // blocks per row, both operands

    // A staging warp covers four columns at once: lane -> (column, k4).
    const unsigned int stage_sub = lane / MMQ_K4;   // 0..3
    const unsigned int stage_k4 = lane % MMQ_K4;    // 0..7

    // Output patch columns and rows are STRIDED, not contiguous: thread tx owns
    // columns tx, tx+16, tx+32, tx+48. Consecutive threads then read
    // consecutive shared words and write consecutive output addresses.
    const unsigned int tx = tid % 16;
    const unsigned int ty = tid / 16;

    float acc[MMQ_TM][MMQ_TN];
#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) {
            acc[u][v] = 0.0f;
        }
    }

    for (unsigned int b = 0; b < bpr; ++b) {
        __syncthreads();

        for (unsigned int c = warp * 4 + stage_sub; c < MMQ_BN; c += warps * 4) {
            const unsigned int gcol = col0 + c;
            int packed = 0;
            float d = 0.0f;
            if (gcol < N) {
                const unsigned char* blk =
                    weight + ((unsigned long long)gcol * bpr + b) * 34;
                d = __half2float(*reinterpret_cast<const __half*>(blk));
                // The quants start at byte 2, so only 2-byte alignment holds.
                packed = load_int_ua(blk + 2 + stage_k4 * 4);
            }
            s_w[stage_k4][c] = packed;
            if (stage_k4 == 0) s_wd[c] = d;
        }

        for (unsigned int r = warp * 4 + stage_sub; r < MMQ_BM; r += warps * 4) {
            const unsigned int grow = row0 + r;
            int packed = 0;
            float d = 0.0f;
            if (grow < M) {
                // Q8_1: d, then the block sum, then 32 quants at byte 4.
                const unsigned char* blk =
                    q8_act + ((unsigned long long)grow * bpr + b) * 36;
                d = __half2float(*reinterpret_cast<const __half*>(blk));
                packed = *reinterpret_cast<const int*>(blk + 4 + stage_k4 * 4);
            }
            s_a[stage_k4][r] = packed;
            if (stage_k4 == 0) s_ad[r] = d;
        }

        __syncthreads();

        // Both scales are constant across the block, so the products are
        // accumulated in int32 and scaled once.
        int isum[MMQ_TM][MMQ_TN];
#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                isum[u][v] = 0;
            }
        }

#pragma unroll
        for (int k4 = 0; k4 < MMQ_K4; ++k4) {
            int a4[MMQ_TM];
            int w4[MMQ_TN];
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) {
                a4[u] = s_a[k4][ty + u * 16];
            }
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                w4[v] = s_w[k4][tx + v * 16];
            }
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
                for (int v = 0; v < MMQ_TN; ++v) {
                    isum[u][v] = dp4a(a4[u], w4[v], isum[u][v]);
                }
            }
        }

#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
            const float da = s_ad[ty + u * 16];
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                acc[u][v] += (float)isum[u][v] * da * s_wd[tx + v * 16];
            }
        }
    }

#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
        const unsigned int r = row0 + ty + u * 16;
        if (r >= M) continue;
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) {
            const unsigned int c = col0 + tx + v * 16;
            if (c < N) output[(unsigned long long)r * N + c] = acc[u][v];
        }
    }
}

// mmq_q4k_scale_min (one Q4_K sub-block scale/min pair, `j` in 0..7) now
// lives in decode.cuh as q4k_scale_min, included above.

// ============================================================================
// Q4_K and Q5_K x Q8_1 -> f32  (MMQ)
//
// Same tiling as `quant_mmq_q8_0_q8_1`; see that kernel for why the tiles are
// int8 and why they are indexed [k4][lane].
//
// Q4_K is ASYMMETRIC: a weight is `d*scale*q - dmin*minimum`, so a column's
// contribution splits into a term in the quant dot product and a term in the
// PLAIN SUM of the activation quants. The second is per row, not per output, so
// it is accumulated once per row with `dp4a(0x01010101, ...)` and applied at the
// end of each sub-block — the same decomposition the Q4_K GEMV uses, which is
// what keeps the two paths agreeing.
//
// A Q4_K 32-element sub-block has ONE scale and ONE minimum, so both are
// constant across the staged block and are applied once.
//
// Q5_K has the same scales, minimums and low nibbles. Its fifth bits sit in the
// 32 bytes before the nibbles: bit `j` of byte `e` belongs to element `e` of
// sub-block `j`. `FIFTH_BIT` adds them; everything else is shared.
// ============================================================================
template <bool FIFTH_BIT>
static __device__ __forceinline__ void mmq_k_asym_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    __shared__ int s_w[MMQ_K4][MMQ_BN];
    __shared__ int s_a[MMQ_K4][MMQ_BM];
    __shared__ float s_wd[MMQ_BN];   // d * scale
    __shared__ float s_wm[MMQ_BN];   // dmin * minimum
    __shared__ float s_ad[MMQ_BM];

    const unsigned int block_bytes = FIFTH_BIT ? 176 : 144;
    const unsigned int nibbles = FIFTH_BIT ? 48 : 16;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid % WARP_SIZE;
    const unsigned int warp = tid / WARP_SIZE;
    const unsigned int warps = MMQ_THREADS / WARP_SIZE;

    const unsigned int row0 = blockIdx.y * MMQ_BM;
    const unsigned int col0 = blockIdx.x * MMQ_BN;

    const unsigned int sub_blocks = K / 32;      // Q8_1 blocks, and Q4_K sub-blocks
    const unsigned int supers = sub_blocks / 8;  // Q4_K 256-element super-blocks

    const unsigned int stage_sub = lane / MMQ_K4;
    const unsigned int stage_k4 = lane % MMQ_K4;

    const unsigned int tx = tid % 16;
    const unsigned int ty = tid / 16;

    float acc[MMQ_TM][MMQ_TN];
#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) acc[u][v] = 0.0f;
    }

    for (unsigned int b = 0; b < sub_blocks; ++b) {
        const unsigned int sup = b / 8;
        const unsigned int j = b % 8;

        __syncthreads();

        for (unsigned int c = warp * 4 + stage_sub; c < MMQ_BN; c += warps * 4) {
            const unsigned int gcol = col0 + c;
            int packed = 0;
            float sd = 0.0f;
            float sm = 0.0f;
            if (gcol < N) {
                const unsigned char* blk =
                    weight + ((unsigned long long)gcol * supers + sup) * block_bytes;
                const float d = __half2float(*reinterpret_cast<const __half*>(blk));
                const float dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
                int scale;
                int minimum;
                q4k_scale_min(blk + 4, (int)j, &scale, &minimum);
                sd = d * (float)scale;
                sm = dmin * (float)minimum;
                // Both block sizes are 16-aligned and every offset here is a
                // multiple of 4, so a plain int load is aligned.
                const int v = *reinterpret_cast<const int*>(
                    blk + nibbles + (j / 2) * 32 + stage_k4 * 4);
                packed = (j & 1) ? ((v >> 4) & 0x0F0F0F0F) : (v & 0x0F0F0F0F);
                if (FIFTH_BIT) {
                    const int h = *reinterpret_cast<const int*>(blk + 16 + stage_k4 * 4);
                    packed |= ((h >> j) & 0x01010101) << 4;
                }
            }
            s_w[stage_k4][c] = packed;
            if (stage_k4 == 0) {
                s_wd[c] = sd;
                s_wm[c] = sm;
            }
        }

        for (unsigned int r = warp * 4 + stage_sub; r < MMQ_BM; r += warps * 4) {
            const unsigned int grow = row0 + r;
            int packed = 0;
            float d = 0.0f;
            if (grow < M) {
                const unsigned char* blk =
                    q8_act + ((unsigned long long)grow * sub_blocks + b) * 36;
                d = __half2float(*reinterpret_cast<const __half*>(blk));
                packed = *reinterpret_cast<const int*>(blk + 4 + stage_k4 * 4);
            }
            s_a[stage_k4][r] = packed;
            if (stage_k4 == 0) s_ad[r] = d;
        }

        __syncthreads();

        int isum[MMQ_TM][MMQ_TN];
        int rsum[MMQ_TM];
#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
            rsum[u] = 0;
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) isum[u][v] = 0;
        }

#pragma unroll
        for (int k4 = 0; k4 < MMQ_K4; ++k4) {
            int a4[MMQ_TM];
            int w4[MMQ_TN];
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) a4[u] = s_a[k4][ty + u * 16];
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) w4[v] = s_w[k4][tx + v * 16];
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) {
                rsum[u] = dp4a(0x01010101, a4[u], rsum[u]);
#pragma unroll
                for (int v = 0; v < MMQ_TN; ++v) {
                    isum[u][v] = dp4a(a4[u], w4[v], isum[u][v]);
                }
            }
        }

#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
            const float da = s_ad[ty + u * 16];
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                const unsigned int c = tx + v * 16;
                acc[u][v] += da * (s_wd[c] * (float)isum[u][v]
                                   - s_wm[c] * (float)rsum[u]);
            }
        }
    }

#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
        const unsigned int r = row0 + ty + u * 16;
        if (r >= M) continue;
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) {
            const unsigned int c = col0 + tx + v * 16;
            if (c < N) output[(unsigned long long)r * N + c] = acc[u][v];
        }
    }
}

extern "C" __global__ __launch_bounds__(MMQ_THREADS) void quant_mmq_q4_k_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    mmq_k_asym_q8_1<false>(q8_act, weight, output, M, K, N);
}

extern "C" __global__ __launch_bounds__(MMQ_THREADS) void quant_mmq_q5_k_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    mmq_k_asym_q8_1<true>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Q6_K x Q8_1 -> f32  (MMQ)
//
// Q6_K is symmetric — `d * scale * (q - 32)` — so there is no minimum term. It
// has a different wrinkle: its scales change every SIXTEEN elements, so a
// 32-element staged block spans TWO of them. The k4 groups split cleanly at the
// boundary (k4 < 4 covers elements 0..15), so the block carries two int
// accumulators and two scales rather than being staged at BK = 16, which would
// double the barrier count for the same work.
// ============================================================================
extern "C" __global__ __launch_bounds__(MMQ_THREADS) void quant_mmq_q6_k_q8_1(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    __shared__ int s_w[MMQ_K4][MMQ_BN];
    __shared__ float s_wd_lo[MMQ_BN];  // d * scale for elements 0..15
    __shared__ float s_wd_hi[MMQ_BN];  // d * scale for elements 16..31
    __shared__ int s_a[MMQ_K4][MMQ_BM];
    __shared__ float s_ad[MMQ_BM];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid % WARP_SIZE;
    const unsigned int warp = tid / WARP_SIZE;
    const unsigned int warps = MMQ_THREADS / WARP_SIZE;

    const unsigned int row0 = blockIdx.y * MMQ_BM;
    const unsigned int col0 = blockIdx.x * MMQ_BN;

    const unsigned int sub_blocks = K / 32;
    const unsigned int supers = sub_blocks / 8;

    const unsigned int stage_sub = lane / MMQ_K4;
    const unsigned int stage_k4 = lane % MMQ_K4;

    const unsigned int tx = tid % 16;
    const unsigned int ty = tid / 16;

    float acc[MMQ_TM][MMQ_TN];
#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) acc[u][v] = 0.0f;
    }

    for (unsigned int b = 0; b < sub_blocks; ++b) {
        const unsigned int sup = b / 8;
        const unsigned int j = b % 8;
        const unsigned int half = j / 4;
        const unsigned int t = j % 4;

        __syncthreads();

        for (unsigned int c = warp * 4 + stage_sub; c < MMQ_BN; c += warps * 4) {
            const unsigned int gcol = col0 + c;
            int packed = 0;
            float sd_lo = 0.0f;
            float sd_hi = 0.0f;
            if (gcol < N) {
                const unsigned char* blk =
                    weight + ((unsigned long long)gcol * supers + sup) * 210;
                const unsigned char* ql = blk + half * 64;
                const unsigned char* qh = blk + 128 + half * 32;
                const signed char* sc =
                    reinterpret_cast<const signed char*>(blk + 192) + half * 8;
                __half d_h;
                memcpy(&d_h, blk + 208, 2);
                const float d = __half2float(d_h);
                sd_lo = d * (float)sc[t * 2];
                sd_hi = d * (float)sc[t * 2 + 1];

                // 210 is only 2-byte aligned, so the 4-byte reads are unaligned.
                const unsigned int e0 = stage_k4 * 4;
                const int ql4 = load_int_ua(ql + ((t & 1) ? e0 + 32 : e0));
                const int qh4 = load_int_ua(qh + e0);
                const int low = (ql4 >> ((t & 2) ? 4 : 0)) & 0x0F0F0F0F;
                const int high = ((qh4 >> (t * 2)) & 0x03030303) << 4;
                // The 6-bit value is unsigned 0..63 biased by 32.
                packed = __vsubss4(low | high, 0x20202020);
            }
            s_w[stage_k4][c] = packed;
            if (stage_k4 == 0) {
                s_wd_lo[c] = sd_lo;
                s_wd_hi[c] = sd_hi;
            }
        }

        for (unsigned int r = warp * 4 + stage_sub; r < MMQ_BM; r += warps * 4) {
            const unsigned int grow = row0 + r;
            int packed = 0;
            float d = 0.0f;
            if (grow < M) {
                const unsigned char* blk =
                    q8_act + ((unsigned long long)grow * sub_blocks + b) * 36;
                d = __half2float(*reinterpret_cast<const __half*>(blk));
                packed = *reinterpret_cast<const int*>(blk + 4 + stage_k4 * 4);
            }
            s_a[stage_k4][r] = packed;
            if (stage_k4 == 0) s_ad[r] = d;
        }

        __syncthreads();

        int isum_lo[MMQ_TM][MMQ_TN];
        int isum_hi[MMQ_TM][MMQ_TN];
#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                isum_lo[u][v] = 0;
                isum_hi[u][v] = 0;
            }
        }

#pragma unroll
        for (int k4 = 0; k4 < MMQ_K4; ++k4) {
            int a4[MMQ_TM];
            int w4[MMQ_TN];
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) a4[u] = s_a[k4][ty + u * 16];
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) w4[v] = s_w[k4][tx + v * 16];
#pragma unroll
            for (int u = 0; u < MMQ_TM; ++u) {
#pragma unroll
                for (int v = 0; v < MMQ_TN; ++v) {
                    if (k4 < 4) {
                        isum_lo[u][v] = dp4a(a4[u], w4[v], isum_lo[u][v]);
                    } else {
                        isum_hi[u][v] = dp4a(a4[u], w4[v], isum_hi[u][v]);
                    }
                }
            }
        }

#pragma unroll
        for (int u = 0; u < MMQ_TM; ++u) {
            const float da = s_ad[ty + u * 16];
#pragma unroll
            for (int v = 0; v < MMQ_TN; ++v) {
                const unsigned int c = tx + v * 16;
                acc[u][v] += da * (s_wd_lo[c] * (float)isum_lo[u][v]
                                   + s_wd_hi[c] * (float)isum_hi[u][v]);
            }
        }
    }

#pragma unroll
    for (int u = 0; u < MMQ_TM; ++u) {
        const unsigned int r = row0 + ty + u * 16;
        if (r >= M) continue;
#pragma unroll
        for (int v = 0; v < MMQ_TN; ++v) {
            const unsigned int c = col0 + tx + v * 16;
            if (c < N) output[(unsigned long long)r * N + c] = acc[u][v];
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 1) void fused_swiglu_q8_0_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ gate_weight,
    const unsigned char* __restrict__ up_weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= N) return;

    // Follow Q4_K structure: virtual super-blocks of 8 Q8_0 blocks (256 elements).
    // Rounded UP for the same reason as `quant_gemv_q8_0_q8_1_mwr`: a Q8_0 block
    // is 32 elements, so `K / 256` zeroes the loop for any row under 256 wide.
    const int q8_bpr = K / 32;
    const int sbpr = (q8_bpr + 7) / 8;

    const unsigned char* g_row = gate_weight + (unsigned long long)col * q8_bpr * 34;
    const unsigned char* u_row = up_weight   + (unsigned long long)col * q8_bpr * 34;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int sb = warp_id; sb < sbpr; sb += NWARPS_K) {
        // Each half is bounds-checked: a trailing group is partial whenever the
        // row is not a multiple of 8 blocks.
        const int idx_lo = sb * 8 + j_lo;
        const int idx_hi = sb * 8 + j_hi;

        if (idx_lo < q8_bpr) {
            // Q8_1 activation (read ONCE for both projections)
            float da = __half2float(*(const __half*)(q8_row + idx_lo * 36));
            int a = *(const int*)(q8_row + idx_lo * 36 + 4 + pos);

            const unsigned char* gblk = g_row + idx_lo * 34;
            float gd = __half2float(*(const __half*)gblk);
            int gw = load_int_ua(gblk + 2 + pos);
            gate_acc += gd * da * (float)dp4a(gw, a, 0);

            const unsigned char* ublk = u_row + idx_lo * 34;
            float ud = __half2float(*(const __half*)ublk);
            int uw = load_int_ua(ublk + 2 + pos);
            up_acc += ud * da * (float)dp4a(uw, a, 0);
        }
        if (idx_hi < q8_bpr) {
            float da = __half2float(*(const __half*)(q8_row + idx_hi * 36));
            int a = *(const int*)(q8_row + idx_hi * 36 + 4 + pos);

            const unsigned char* gblk = g_row + idx_hi * 34;
            float gd = __half2float(*(const __half*)gblk);
            int gw = load_int_ua(gblk + 2 + pos);
            gate_acc += gd * da * (float)dp4a(gw, a, 0);

            const unsigned char* ublk = u_row + idx_hi * 34;
            float ud = __half2float(*(const __half*)ublk);
            int uw = load_int_ua(ublk + 2 + pos);
            up_acc += ud * da * (float)dp4a(uw, a, 0);
        }
    }

    // Multi-warp reduction (2 accumulators)
    __shared__ float smem[2][NWARPS_K][WARP_SIZE];
    smem[0][warp_id][lane_id] = gate_acc;
    smem[1][warp_id][lane_id] = up_acc;
    __syncthreads();

    if (warp_id != 0) return;

    float gate_sum = smem[0][0][lane_id];
    float up_sum = smem[1][0][lane_id];
    #pragma unroll
    for (int w = 1; w < NWARPS_K; w++) {
        gate_sum += smem[0][w][lane_id];
        up_sum += smem[1][w][lane_id];
    }

    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, offset);
        up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, offset);
    }

    if (lane_id == 0) output[m * N + col] = silu_f(gate_sum) * up_sum;
}
