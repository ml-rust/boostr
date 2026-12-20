// Q5_K GEMV kernels — F32 activation + dp4a MWR + fused SwiGLU
//
// Q5_K block: 256 elements, 176 bytes
// Layout: [d:f16(2), dmin:f16(2), sc:12B, qh:32B, qs:128B]
// 8 sub-blocks of 32, 5-bit values (4-bit low nibble + 1-bit from qh)
// Scales/mins: same 6-bit packing as Q4_K (shared unpack_q4k_q5k_scales)

#include "common.cuh"

#define Q5K_BLOCK_SIZE 256
#define Q5K_BLOCK_BYTES 176

// ============================================================================
// Q5_K GEMV (F32 activation) — warp-per-column
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 1) void quant_gemv_q5_k_f32(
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

    const unsigned int blocks_per_row = K / Q5K_BLOCK_SIZE;
    const unsigned int row_bytes = blocks_per_row * Q5K_BLOCK_BYTES;
    const float* act_row = activation + m * K;
    const unsigned char* w_row = weight + col * row_bytes;

    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks_per_row; b++) {
        const unsigned char* block = w_row + b * Q5K_BLOCK_BYTES;
        float d = __half2float(*reinterpret_cast<const __half*>(block));
        float dmin = __half2float(*reinterpret_cast<const __half*>(block + 2));
        const unsigned char* sc = block + 4;
        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;
        unsigned int base = b * Q5K_BLOCK_SIZE;

        unsigned char scales[8], mins[8];
        unpack_q4k_q5k_scales(sc, scales, mins);

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float dl = d * (float)scales[j];
            float ml = dmin * (float)mins[j];
            // Sub-block PAIRS share one 32-byte run of qs (even sub-block takes
            // the low nibbles, odd the high nibbles of the SAME bytes), and qh
            // is indexed by ELEMENT with the BIT selected by sub-block index.
            // Must match the CPU `dequant_q5k` / llama.cpp exactly.
            int qs_idx = (j / 2) * 32 + lane_id;
            int low4 = (j % 2) ? ((qs[qs_idx] >> 4) & 0x0F)
                               : (qs[qs_idx] & 0x0F);
            int high1 = (qh[lane_id] >> j) & 0x01;
            float q = (float)(low4 | (high1 << 4));
            acc += act_row[base + j * 32 + lane_id] * (dl * q - ml);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) output[m * N + col] = acc;
}

// ============================================================================
// Q5_K GEMV with dp4a MWR (Q8_1 activation)
//
// Q5_K has the same scale structure as Q4_K but adds 32 bytes of high bits (qh).
// Lane mapping: chunk = lane/8, pos = (lane%8)*4
// Each lane reads 4 bytes of qs (8 nibbles for 2 sub-blocks) + high bits from qh.
//
// The 5th bit is packed in qh by ELEMENT, not as a flat bitstream: bit j of
// qh[l] is the high bit for element l of sub-block j, so one qh byte carries
// that element's high bit for all 8 sub-blocks (CPU `dequant_q5k`, llama.cpp
// `dequantize_row_q5_K`).
// For dp4a we need to construct packed int8 values with the 5th bit included.
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q5_k_q8_1_mwr(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int col = blockIdx.x;
    const int m = blockIdx.y;
    if (col >= (int)N) return;

    const int q5k_bpr = K / Q5K_BLOCK_SIZE;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q5k_bpr * Q5K_BLOCK_BYTES;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc = 0.0f;

    for (int b = warp_id; b < q5k_bpr; b += NWARPS_K) {
        const unsigned char* q5k = w_row + b * Q5K_BLOCK_BYTES;
        float d5 = __half2float(*(const __half*)q5k);
        float dmin5 = __half2float(*(const __half*)(q5k + 2));
        const unsigned char* sc = q5k + 4;
        const unsigned char* qh = q5k + 16;
        const unsigned char* qs = q5k + 48;

        unsigned char scale_lo, scale_hi, min_lo, min_hi;
        unpack_scales_mwr(sc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

        // Load 4 bytes of qs (8 nibbles covering j_lo and j_hi sub-blocks)
        int v = *(const int*)(qs + lane_id * 4);
        int v_lo = v & 0x0F0F0F0F;
        int v_hi = (v >> 4) & 0x0F0F0F0F;

        // Extract high bits from qh for the 4 elements this lane covers: the
        // byte is the ELEMENT index within the sub-block (pos..pos+3) and the
        // bit is the sub-block index.
        int qh_lo = 0, qh_hi = 0;
        for (int i = 0; i < 4; i++) {
            int h_lo = (qh[pos + i] >> j_lo) & 1;
            int h_hi = (qh[pos + i] >> j_hi) & 1;
            qh_lo |= (h_lo << 4) << (i * 8);
            qh_hi |= (h_hi << 4) << (i * 8);
        }
        v_lo |= qh_lo;  // 5-bit values packed as int8x4
        v_hi |= qh_hi;

        // Q8_1 activation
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

        acc += d5 * d8_lo * (float)(dot_lo * (int)scale_lo)
             + d5 * d8_hi * (float)(dot_hi * (int)scale_hi)
             - dmin5 * d8_lo * (float)(sumi_lo * (int)min_lo)
             - dmin5 * d8_hi * (float)(sumi_hi * (int)min_hi);
    }

    __shared__ float smem[NWARPS_K][WARP_SIZE];
    float sum = mwr_reduce(acc, warp_id, lane_id, smem);
    if (warp_id == 0 && lane_id == 0) output[m * N + col] = sum;
}

// ============================================================================
// Q5_K GEMV with dp4a MWR, 2 output columns per block (M = 1)
//
// Grid: (ceil(N / 2), M, 1) — two output columns per block
// Block: (128, 1, 1) — 4 warps cooperating on K
//
// Loads Q8_1 activation once per (b, lane_id) and reuses it across both
// output columns. Replaces the 4-byte qh loop with a single 32-bit load:
// qh sits at offset 16 inside the 176-byte Q5_K block and pos = (lane_id % 8) * 4,
// so qh + pos is always 4-byte aligned.
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void quant_gemv_q5_k_q8_1_mwr_r2(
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

    const int q5k_bpr = K / Q5K_BLOCK_SIZE;
    const int q8_bpr = K / 32;
    const unsigned long long row_bytes = (unsigned long long)q5k_bpr * Q5K_BLOCK_BYTES;

    const unsigned char* w_row0 = weight + (unsigned long long)col0 * row_bytes;
    const unsigned char* w_row1 = has1 ? (w_row0 + row_bytes) : w_row0;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = warp_id; b < q5k_bpr; b += NWARPS_K) {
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
            const unsigned char* q5k = w_row0 + b * Q5K_BLOCK_BYTES;
            const float d5 = __half2float(*(const __half*)q5k);
            const float dmin5 = __half2float(*(const __half*)(q5k + 2));
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(q5k + 4, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

            const unsigned int qh4 = *(const unsigned int*)(q5k + 16 + pos);
            const int v = *(const int*)(q5k + 48 + lane_id * 4);
            const int v_lo = (v & 0x0F0F0F0F) | (int)(((qh4 >> j_lo) & 0x01010101u) << 4);
            const int v_hi = ((v >> 4) & 0x0F0F0F0F) | (int)(((qh4 >> j_hi) & 0x01010101u) << 4);

            const int dot_lo = dp4a(v_lo, u_lo, 0);
            const int dot_hi = dp4a(v_hi, u_hi, 0);

            acc0 += d5 * d8_lo * (float)(dot_lo * (int)scale_lo)
                  + d5 * d8_hi * (float)(dot_hi * (int)scale_hi)
                  - dmin5 * d8_lo * (float)(sumi_lo * (int)min_lo)
                  - dmin5 * d8_hi * (float)(sumi_hi * (int)min_hi);
        }

        // Column 1 (clamped to col0 when !has1)
        {
            const unsigned char* q5k = w_row1 + b * Q5K_BLOCK_BYTES;
            const float d5 = __half2float(*(const __half*)q5k);
            const float dmin5 = __half2float(*(const __half*)(q5k + 2));
            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(q5k + 4, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

            const unsigned int qh4 = *(const unsigned int*)(q5k + 16 + pos);
            const int v = *(const int*)(q5k + 48 + lane_id * 4);
            const int v_lo = (v & 0x0F0F0F0F) | (int)(((qh4 >> j_lo) & 0x01010101u) << 4);
            const int v_hi = ((v >> 4) & 0x0F0F0F0F) | (int)(((qh4 >> j_hi) & 0x01010101u) << 4);

            const int dot_lo = dp4a(v_lo, u_lo, 0);
            const int dot_hi = dp4a(v_hi, u_hi, 0);

            acc1 += d5 * d8_lo * (float)(dot_lo * (int)scale_lo)
                  + d5 * d8_hi * (float)(dot_hi * (int)scale_hi)
                  - dmin5 * d8_lo * (float)(sumi_lo * (int)min_lo)
                  - dmin5 * d8_hi * (float)(sumi_hi * (int)min_hi);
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
// Token-batched Q5_K GEMV with dp4a (Q5_K weight × Q8_1 activation)
//
// `quant_gemv_q5_k_q8_1_mwr` above launches grid (N, M, 1), so the whole
// weight matrix is re-read once per token. The token index enters it only as
// the activation base pointer and the output offset, so one block can cover
// NTOK consecutive tokens and decode each Q5_K block ONCE — the 6-bit
// scale/min unpack and the qh 5th-bit recombination included. Same shape as
// ggml-cuda's `mul_mat_vec_q<type, ncols_dst>` (`ggml-cuda/mmvq.cu`).
//
// Grid: (N, ceil(M / NTOK), 1); block from `mwr_nwarps_ntok(NTOK)` — the
// launch side must size the block from the same function.
//
// Ragged tail: each token slot clamps its activation row index to M - 1, so
// every load stays inside the activation buffer, and the write is skipped for
// slots past M - 1. Both early exits are block-uniform, so every thread
// reaches the barrier inside the reduction.
//
// The single-token kernel is kept: it serves M = 1 and the fused-SwiGLU
// sibling below shares its shape.
// ============================================================================

template <int NTOK>
static __device__ __forceinline__ void quant_gemv_q5_k_q8_1_mwr_ntok(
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

    const int q5k_bpr = K / Q5K_BLOCK_SIZE;
    const int q8_bpr = K / 32;

    const unsigned char* w_row = weight + (unsigned long long)col * q5k_bpr * Q5K_BLOCK_BYTES;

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

    for (int b = warp_id; b < q5k_bpr; b += NWARPS) {
        // Block decode, scale/min unpack and the qh 5th-bit merge are all
        // token-invariant, so they stay outside the token loop.
        const unsigned char* q5k = w_row + b * Q5K_BLOCK_BYTES;
        const float d5 = __half2float(*(const __half*)q5k);
        const float dmin5 = __half2float(*(const __half*)(q5k + 2));
        const unsigned char* sc = q5k + 4;
        const unsigned char* qh = q5k + 16;
        const unsigned char* qs = q5k + 48;

        unsigned char scale_lo, scale_hi, min_lo, min_hi;
        unpack_scales_mwr(sc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

        int v = *(const int*)(qs + lane_id * 4);
        int v_lo = v & 0x0F0F0F0F;
        int v_hi = (v >> 4) & 0x0F0F0F0F;

        // qh byte = ELEMENT index within the sub-block, bit = sub-block index.
        int qh_lo = 0, qh_hi = 0;
        for (int i = 0; i < 4; i++) {
            int h_lo = (qh[pos + i] >> j_lo) & 1;
            int h_hi = (qh[pos + i] >> j_hi) & 1;
            qh_lo |= (h_lo << 4) << (i * 8);
            qh_hi |= (h_hi << 4) << (i * 8);
        }
        v_lo |= qh_lo;  // 5-bit values packed as int8x4
        v_hi |= qh_hi;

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

            acc[j] += d5 * d8_lo * (float)(dot_lo * (int)scale_lo)
                    + d5 * d8_hi * (float)(dot_hi * (int)scale_hi)
                    - dmin5 * d8_lo * (float)(sumi_lo * (int)min_lo)
                    - dmin5 * d8_hi * (float)(sumi_hi * (int)min_hi);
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

extern "C" __global__ __launch_bounds__(mwr_nwarps_ntok(2) * WARP_SIZE, 1) void quant_gemv_q5_k_q8_1_mwr_n2(
    const unsigned char* __restrict__ q8_act,
    const unsigned char* __restrict__ weight,
    float* __restrict__ output,
    unsigned int M, unsigned int K, unsigned int N
) {
    quant_gemv_q5_k_q8_1_mwr_ntok<2>(q8_act, weight, output, M, K, N);
}

// ============================================================================
// Fused SwiGLU GEMV for Q5_K (dp4a MWR)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 1) void fused_swiglu_q5k_q8_1_mwr(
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
    if (col >= (int)N) return;

    const int q5k_bpr = K / Q5K_BLOCK_SIZE;
    const int q8_bpr = K / 32;

    const unsigned char* g_row = gate_weight + (unsigned long long)col * q5k_bpr * Q5K_BLOCK_BYTES;
    const unsigned char* u_row = up_weight   + (unsigned long long)col * q5k_bpr * Q5K_BLOCK_BYTES;
    const unsigned char* q8_row = q8_act + (unsigned long long)m * q8_bpr * 36;

    const int chunk = lane_id / 8;
    const int pos = (lane_id % 8) * 4;
    const int j_lo = chunk * 2;
    const int j_hi = chunk * 2 + 1;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int b = warp_id; b < q5k_bpr; b += NWARPS_K) {
        // Shared Q8_1 activation
        int q8_idx_lo = b * 8 + j_lo;
        int q8_idx_hi = b * 8 + j_hi;
        float d8_lo = __half2float(*(const __half*)(q8_row + q8_idx_lo * 36));
        float d8_hi = __half2float(*(const __half*)(q8_row + q8_idx_hi * 36));
        int u_lo = *(const int*)(q8_row + q8_idx_lo * 36 + 4 + pos);
        int u_hi = *(const int*)(q8_row + q8_idx_hi * 36 + 4 + pos);
        int sumi_lo = dp4a(0x01010101, u_lo, 0);
        int sumi_hi = dp4a(0x01010101, u_hi, 0);

        // Process gate and up weights with same pattern
        #pragma unroll
        for (int proj = 0; proj < 2; proj++) {
            const unsigned char* w_row_p = (proj == 0) ? g_row : u_row;
            const unsigned char* q5k = w_row_p + b * Q5K_BLOCK_BYTES;
            float d5 = __half2float(*(const __half*)q5k);
            float dmin5 = __half2float(*(const __half*)(q5k + 2));
            const unsigned char* sc = q5k + 4;
            const unsigned char* qh = q5k + 16;
            const unsigned char* qs = q5k + 48;

            unsigned char scale_lo, scale_hi, min_lo, min_hi;
            unpack_scales_mwr(sc, j_lo, &scale_lo, &scale_hi, &min_lo, &min_hi);

            int v = *(const int*)(qs + lane_id * 4);
            int v_lo = v & 0x0F0F0F0F;
            int v_hi = (v >> 4) & 0x0F0F0F0F;

            // qh byte = ELEMENT index within the sub-block, bit = sub-block index.
            int qh_lo = 0, qh_hi = 0;
            for (int i = 0; i < 4; i++) {
                int h_lo = (qh[pos + i] >> j_lo) & 1;
                int h_hi = (qh[pos + i] >> j_hi) & 1;
                qh_lo |= (h_lo << 4) << (i * 8);
                qh_hi |= (h_hi << 4) << (i * 8);
            }
            v_lo |= qh_lo;
            v_hi |= qh_hi;

            int dot_lo = dp4a(v_lo, u_lo, 0);
            int dot_hi = dp4a(v_hi, u_hi, 0);

            float result = d5 * d8_lo * (float)(dot_lo * (int)scale_lo)
                         + d5 * d8_hi * (float)(dot_hi * (int)scale_hi)
                         - dmin5 * d8_lo * (float)(sumi_lo * (int)min_lo)
                         - dmin5 * d8_hi * (float)(sumi_hi * (int)min_hi);

            if (proj == 0) gate_acc += result;
            else           up_acc += result;
        }
    }

    __shared__ float smem[2][NWARPS_K][WARP_SIZE];
    float gate_sum, up_sum;
    mwr_reduce_dual(gate_acc, up_acc, warp_id, lane_id, smem, &gate_sum, &up_sum);
    if (warp_id == 0 && lane_id == 0)
        output[m * N + col] = silu_f(gate_sum) * up_sum;
}
