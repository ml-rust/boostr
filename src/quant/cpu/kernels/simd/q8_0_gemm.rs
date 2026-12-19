//! Tiled AVX-512 VNNI + AVX2 `Q8_0 × Q8_0` CPU GEMM.
//!
//! Computes `out[M, N] = act[M, K] × weights[N, K]^T` where weights are packed
//! Q8_0 blocks (34 bytes per 32 elements: `d: f16` followed by `qs: [i8; 32]`).
//! Activations are quantized once into SoA Q8_0 (`act_d`, `act_qs`, `act_sum`)
//! with codes clamped to `[-127, 127]` to match `Q8_0_FIT` and avoid 16-bit
//! overflow in AVX2 `_mm256_maddubs_epi16`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use half::f16;
use rayon::prelude::*;

const Q8_0_BLOCK_SIZE: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

const TILE_M: usize = 16;
const TILE_N: usize = 16;
const MR: usize = 4;
const NR: usize = 4;

const PAR_ACT_THRESHOLD: usize = 32;
const PAR_TILE_THRESHOLD: usize = 4096;

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);

unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

#[derive(Clone, Copy, Debug)]
enum Backend {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

#[inline]
fn detect_backend() -> Backend {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
        {
            return Backend::Avx512Vnni;
        }
        if is_x86_feature_detected!("avx2") {
            return Backend::Avx2;
        }
    }
    Backend::Scalar
}

/// SoA quantized activations for `M × K` f32 matrix (`K % 32 == 0`).
struct ActQ8_0 {
    /// Per-block f32 scale `[M, num_blocks]`.
    d: Vec<f32>,
    /// Per-element quantized i8 code `[M, K]`, clamped to `[-127, 127]`.
    qs: Vec<i8>,
    /// Per-block sum of quantized codes `[M, num_blocks]` for VNNI bias correction.
    sum: Vec<i32>,
}

fn quantize_act_row_scalar(src: &[f32], dst_d: &mut [f32], dst_qs: &mut [i8], dst_sum: &mut [i32]) {
    let num_blocks = dst_d.len();
    for b in 0..num_blocks {
        let block = &src[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
        let mut amax = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0f32;
        let id = if amax != 0.0 { 127.0f32 / amax } else { 0.0f32 };
        dst_d[b] = d;

        let out_q = &mut dst_qs[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
        let mut sum = 0i32;
        for l in 0..Q8_0_BLOCK_SIZE {
            let q = (block[l] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            out_q[l] = q;
            sum += q as i32;
        }
        dst_sum[b] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32x8(v: __m256i) -> i32 {
    let hi128 = _mm256_extracti128_si256(v, 1);
    let lo128 = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let sum64 = _mm_shuffle_epi32(sum128, 0x4E);
    let sum128 = _mm_add_epi32(sum128, sum64);
    let sum32 = _mm_shuffle_epi32(sum128, 0xB1);
    let sum128 = _mm_add_epi32(sum128, sum32);
    _mm_cvtsi128_si32(sum128)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_act_row_avx2(
    src: &[f32],
    dst_d: &mut [f32],
    dst_qs: &mut [i8],
    dst_sum: &mut [i32],
) {
    unsafe {
        let num_blocks = dst_d.len();
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let lo_clamp = _mm256_set1_ps(-127.0f32);
        let hi_clamp = _mm256_set1_ps(127.0f32);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

        for b in 0..num_blocks {
            let s_ptr = src.as_ptr().add(b * Q8_0_BLOCK_SIZE);
            let v0 = _mm256_loadu_ps(s_ptr);
            let v1 = _mm256_loadu_ps(s_ptr.add(8));
            let v2 = _mm256_loadu_ps(s_ptr.add(16));
            let v3 = _mm256_loadu_ps(s_ptr.add(24));

            let a0 = _mm256_andnot_ps(sign_mask, v0);
            let a1 = _mm256_andnot_ps(sign_mask, v1);
            let a2 = _mm256_andnot_ps(sign_mask, v2);
            let a3 = _mm256_andnot_ps(sign_mask, v3);
            let amax = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));

            let hi128 = _mm256_extractf128_ps(amax, 1);
            let lo128 = _mm256_castps256_ps128(amax);
            let m128 = _mm_max_ps(lo128, hi128);
            let m64 = _mm_movehl_ps(m128, m128);
            let m128 = _mm_max_ps(m128, m64);
            let m32 = _mm_shuffle_ps(m128, m128, 1);
            let amax_f32 = _mm_cvtss_f32(_mm_max_ss(m128, m32));

            let d = amax_f32 / 127.0f32;
            let id = if amax_f32 != 0.0 {
                127.0f32 / amax_f32
            } else {
                0.0f32
            };
            dst_d[b] = d;

            let id_v = _mm256_set1_ps(id);
            let q0 = _mm256_cvtps_epi32(_mm256_max_ps(
                lo_clamp,
                _mm256_min_ps(
                    hi_clamp,
                    _mm256_round_ps(
                        _mm256_mul_ps(v0, id_v),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                ),
            ));
            let q1 = _mm256_cvtps_epi32(_mm256_max_ps(
                lo_clamp,
                _mm256_min_ps(
                    hi_clamp,
                    _mm256_round_ps(
                        _mm256_mul_ps(v1, id_v),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                ),
            ));
            let q2 = _mm256_cvtps_epi32(_mm256_max_ps(
                lo_clamp,
                _mm256_min_ps(
                    hi_clamp,
                    _mm256_round_ps(
                        _mm256_mul_ps(v2, id_v),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                ),
            ));
            let q3 = _mm256_cvtps_epi32(_mm256_max_ps(
                lo_clamp,
                _mm256_min_ps(
                    hi_clamp,
                    _mm256_round_ps(
                        _mm256_mul_ps(v3, id_v),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                ),
            ));

            let sum_v = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
            dst_sum[b] = hsum_i32x8(sum_v);

            // Pack 4 × i32x8 -> 32 × i8 and restore linear lane order.
            let p01 = _mm256_packs_epi32(q0, q1);
            let p23 = _mm256_packs_epi32(q2, q3);
            let packed = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(packed, perm);
            let d_ptr = dst_qs.as_mut_ptr().add(b * Q8_0_BLOCK_SIZE) as *mut __m256i;
            _mm256_storeu_si256(d_ptr, ordered);
        }
    }
}

fn quantize_activations(act: &[f32], m: usize, k: usize, backend: Backend) -> ActQ8_0 {
    let num_blocks = k / Q8_0_BLOCK_SIZE;
    let mut d = vec![0.0f32; m * num_blocks];
    let mut qs = vec![0i8; m * k];
    let mut sum = vec![0i32; m * num_blocks];

    let use_avx2 = match backend {
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512Vnni | Backend::Avx2 => true,
        Backend::Scalar => false,
    };

    let quant_row = |src: &[f32], dst_d: &mut [f32], dst_qs: &mut [i8], dst_sum: &mut [i32]| {
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                quantize_act_row_avx2(src, dst_d, dst_qs, dst_sum);
            }
        } else {
            quantize_act_row_scalar(src, dst_d, dst_qs, dst_sum);
        }
    };

    if m >= PAR_ACT_THRESHOLD {
        act.par_chunks_exact(k)
            .zip(d.par_chunks_exact_mut(num_blocks))
            .zip(qs.par_chunks_exact_mut(k))
            .zip(sum.par_chunks_exact_mut(num_blocks))
            .for_each(|(((src, dst_d), dst_qs), dst_sum)| {
                quant_row(src, dst_d, dst_qs, dst_sum);
            });
    } else {
        for i in 0..m {
            let src = &act[i * k..(i + 1) * k];
            let dst_d = &mut d[i * num_blocks..(i + 1) * num_blocks];
            let dst_qs = &mut qs[i * k..(i + 1) * k];
            let dst_sum = &mut sum[i * num_blocks..(i + 1) * num_blocks];
            quant_row(src, dst_d, dst_qs, dst_sum);
        }
    }

    ActQ8_0 { d, qs, sum }
}

/// Convert `f16` weight block scales once for a tile's columns into `wd[(j - n0) * num_blocks + b]`.
#[inline]
fn decode_tile_weight_scales(
    weights: &[u8],
    n0: usize,
    n1: usize,
    num_blocks: usize,
    row_bytes: usize,
    wd: &mut [f32],
) {
    for col in 0..(n1 - n0) {
        let w_row = (n0 + col) * row_bytes;
        let out_col = &mut wd[col * num_blocks..(col + 1) * num_blocks];
        for (b, out_d) in out_col.iter_mut().enumerate() {
            let off = w_row + b * Q8_0_BLOCK_BYTES;
            *out_d = f16::from_le_bytes([weights[off], weights[off + 1]]).to_f32();
        }
    }
}

/// 4×4 AVX-512 VNNI microkernel using `_mm256_dpbusd_epi32` on 32-byte Q8_0 blocks.
///
/// XORing weight `i8` bytes with `0x80` shifts `[-128, 127]` to `u8 [0, 255]`,
/// adding `+128` to every weight code. Subtracting `128 * act_sum[i, b]` recovers
/// the exact signed `i32` dot product.
///
/// # Safety
/// Requires `avx512f`, `avx512bw`, `avx512vl`, and `avx512vnni`.
/// Caller guarantees `1 <= mr <= MR`, `1 <= nr <= NR`, and valid bounds for all slices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_vnni(
    act: &ActQ8_0,
    weights: &[u8],
    tile_wd: &[f32],
    out: *mut f32,
    i0: usize,
    j0: usize,
    n0: usize,
    mr: usize,
    nr: usize,
    num_blocks: usize,
    n: usize,
) {
    unsafe {
        let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
        let k = num_blocks * Q8_0_BLOCK_SIZE;
        let xor_80 = _mm256_set1_epi8(0x80u8 as i8);
        let zero = _mm256_setzero_si256();

        let mut acc = [[0.0f32; NR]; MR];

        for b in 0..num_blocks {
            let mut w_u8 = [zero; NR];
            let mut w_d = [0.0f32; NR];
            for c in 0..nr {
                let col = j0 + c;
                let w_ptr = weights
                    .as_ptr()
                    .add(col * row_bytes + b * Q8_0_BLOCK_BYTES + 2)
                    as *const __m256i;
                w_u8[c] = _mm256_xor_si256(_mm256_loadu_si256(w_ptr), xor_80);
                w_d[c] = *tile_wd.get_unchecked((col - n0) * num_blocks + b);
            }

            for (r, acc_row) in acc.iter_mut().enumerate().take(mr) {
                let row = i0 + r;
                let a_ptr = act.qs.as_ptr().add(row * k + b * Q8_0_BLOCK_SIZE) as *const __m256i;
                let a_i8 = _mm256_loadu_si256(a_ptr);
                let a_d = *act.d.get_unchecked(row * num_blocks + b);
                let bias = 128 * *act.sum.get_unchecked(row * num_blocks + b);

                for c in 0..nr {
                    let prod = _mm256_dpbusd_epi32(zero, w_u8[c], a_i8);
                    let dot = hsum_i32x8(prod) - bias;
                    acc_row[c] += (dot as f32) * a_d * w_d[c];
                }
            }
        }

        for (r, acc_row) in acc.iter().enumerate().take(mr) {
            let dst = out.add((i0 + r) * n + j0);
            for (c, &val) in acc_row.iter().enumerate().take(nr) {
                *dst.add(c) = val;
            }
        }
    }
}

/// 4×4 AVX2 microkernel using `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16`.
///
/// Activations are clamped to `[-127, 127]`, so `|w_i8| * |a_i8| <= 128 * 127`,
/// guaranteeing adjacent pair sums fit in signed `i16` (`[-32512, 32512]`).
///
/// # Safety
/// Requires `avx2`. Caller guarantees `1 <= mr <= MR`, `1 <= nr <= NR`, and valid bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_avx2(
    act: &ActQ8_0,
    weights: &[u8],
    tile_wd: &[f32],
    out: *mut f32,
    i0: usize,
    j0: usize,
    n0: usize,
    mr: usize,
    nr: usize,
    num_blocks: usize,
    n: usize,
) {
    unsafe {
        let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
        let k = num_blocks * Q8_0_BLOCK_SIZE;
        let ones = _mm256_set1_epi16(1);
        let zero = _mm256_setzero_si256();

        let mut acc = [[0.0f32; NR]; MR];

        for b in 0..num_blocks {
            let mut w_raw = [zero; NR];
            let mut w_abs = [zero; NR];
            let mut w_d = [0.0f32; NR];
            for c in 0..nr {
                let col = j0 + c;
                let w_ptr = weights
                    .as_ptr()
                    .add(col * row_bytes + b * Q8_0_BLOCK_BYTES + 2)
                    as *const __m256i;
                let w = _mm256_loadu_si256(w_ptr);
                w_raw[c] = w;
                w_abs[c] = _mm256_sign_epi8(w, w);
                w_d[c] = *tile_wd.get_unchecked((col - n0) * num_blocks + b);
            }

            for (r, acc_row) in acc.iter_mut().enumerate().take(mr) {
                let row = i0 + r;
                let a_ptr = act.qs.as_ptr().add(row * k + b * Q8_0_BLOCK_SIZE) as *const __m256i;
                let a = _mm256_loadu_si256(a_ptr);
                let a_d = *act.d.get_unchecked(row * num_blocks + b);

                for c in 0..nr {
                    let a_signed = _mm256_sign_epi8(a, w_raw[c]);
                    let prod16 = _mm256_maddubs_epi16(w_abs[c], a_signed);
                    let prod32 = _mm256_madd_epi16(prod16, ones);
                    let dot = hsum_i32x8(prod32);
                    acc_row[c] += (dot as f32) * a_d * w_d[c];
                }
            }
        }

        for (r, acc_row) in acc.iter().enumerate().take(mr) {
            let dst = out.add((i0 + r) * n + j0);
            for (c, &val) in acc_row.iter().enumerate().take(nr) {
                *dst.add(c) = val;
            }
        }
    }
}

/// 4×4 scalar fallback microkernel.
///
/// # Safety
/// Caller guarantees `1 <= mr <= MR`, `1 <= nr <= NR`, disjoint `out` writes, and valid bounds.
#[allow(clippy::too_many_arguments)]
unsafe fn microkernel_scalar(
    act: &ActQ8_0,
    weights: &[u8],
    tile_wd: &[f32],
    out: *mut f32,
    i0: usize,
    j0: usize,
    n0: usize,
    mr: usize,
    nr: usize,
    num_blocks: usize,
    n: usize,
) {
    let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
    let k = num_blocks * Q8_0_BLOCK_SIZE;

    let mut acc = [[0.0f32; NR]; MR];

    for b in 0..num_blocks {
        let mut w_d = [0.0f32; NR];
        for c in 0..nr {
            w_d[c] = tile_wd[(j0 + c - n0) * num_blocks + b];
        }

        for (r, acc_row) in acc.iter_mut().enumerate().take(mr) {
            let row = i0 + r;
            let a_slice =
                &act.qs[row * k + b * Q8_0_BLOCK_SIZE..row * k + (b + 1) * Q8_0_BLOCK_SIZE];
            let a_d = act.d[row * num_blocks + b];

            for c in 0..nr {
                let col = j0 + c;
                let w_off = col * row_bytes + b * Q8_0_BLOCK_BYTES + 2;
                let w_slice = &weights[w_off..w_off + Q8_0_BLOCK_SIZE];
                let mut dot = 0i32;
                for l in 0..Q8_0_BLOCK_SIZE {
                    dot += (a_slice[l] as i32) * (w_slice[l] as i8 as i32);
                }
                acc_row[c] += (dot as f32) * a_d * w_d[c];
            }
        }
    }

    unsafe {
        for (r, acc_row) in acc.iter().enumerate().take(mr) {
            let dst = out.add((i0 + r) * n + j0);
            for (c, &val) in acc_row.iter().enumerate().take(nr) {
                *dst.add(c) = val;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tile(
    act: &ActQ8_0,
    weights: &[u8],
    out: *mut f32,
    m0: usize,
    m1: usize,
    n0: usize,
    n1: usize,
    num_blocks: usize,
    n: usize,
    backend: Backend,
    tile_wd: &mut Vec<f32>,
) {
    let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
    let needed = (n1 - n0) * num_blocks;
    if tile_wd.len() < needed {
        tile_wd.resize(needed, 0.0f32);
    }
    decode_tile_weight_scales(
        weights,
        n0,
        n1,
        num_blocks,
        row_bytes,
        &mut tile_wd[..needed],
    );

    for i0 in (m0..m1).step_by(MR) {
        let mr = (m1 - i0).min(MR);
        for j0 in (n0..n1).step_by(NR) {
            let nr = (n1 - j0).min(NR);
            match backend {
                #[cfg(target_arch = "x86_64")]
                Backend::Avx512Vnni => unsafe {
                    microkernel_vnni(
                        act,
                        weights,
                        &tile_wd[..needed],
                        out,
                        i0,
                        j0,
                        n0,
                        mr,
                        nr,
                        num_blocks,
                        n,
                    );
                },
                #[cfg(target_arch = "x86_64")]
                Backend::Avx2 => unsafe {
                    microkernel_avx2(
                        act,
                        weights,
                        &tile_wd[..needed],
                        out,
                        i0,
                        j0,
                        n0,
                        mr,
                        nr,
                        num_blocks,
                        n,
                    );
                },
                Backend::Scalar => unsafe {
                    microkernel_scalar(
                        act,
                        weights,
                        &tile_wd[..needed],
                        out,
                        i0,
                        j0,
                        n0,
                        mr,
                        nr,
                        num_blocks,
                        n,
                    );
                },
            }
        }
    }
}

fn q8_0_gemm_f32_with_backend(
    act: &[f32],
    weights: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    backend: Backend,
) {
    assert_eq!(k % Q8_0_BLOCK_SIZE, 0);
    assert_eq!(act.len(), m * k);
    assert_eq!(out.len(), m * n);

    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let num_blocks = k / Q8_0_BLOCK_SIZE;
    let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;
    assert_eq!(weights.len(), n * row_bytes);

    let act_q = quantize_activations(act, m, k, backend);
    let out_ptr = SendPtr(out.as_mut_ptr());

    let num_m_tiles = m.div_ceil(TILE_M);
    let num_n_tiles = n.div_ceil(TILE_N);
    let num_tiles = num_m_tiles * num_n_tiles;

    if m * n >= PAR_TILE_THRESHOLD {
        (0..num_tiles).into_par_iter().for_each_init(
            || Vec::<f32>::with_capacity(TILE_N * num_blocks),
            |tile_wd, tile_idx| {
                let mt = tile_idx / num_n_tiles;
                let nt = tile_idx % num_n_tiles;
                let m0 = mt * TILE_M;
                let m1 = (m0 + TILE_M).min(m);
                let n0 = nt * TILE_N;
                let n1 = (n0 + TILE_N).min(n);
                let ptr = out_ptr;
                compute_tile(
                    &act_q, weights, ptr.0, m0, m1, n0, n1, num_blocks, n, backend, tile_wd,
                );
            },
        );
    } else {
        let mut tile_wd = Vec::<f32>::with_capacity(TILE_N * num_blocks);
        for tile_idx in 0..num_tiles {
            let mt = tile_idx / num_n_tiles;
            let nt = tile_idx % num_n_tiles;
            let m0 = mt * TILE_M;
            let m1 = (m0 + TILE_M).min(m);
            let n0 = nt * TILE_N;
            let n1 = (n0 + TILE_N).min(n);
            compute_tile(
                &act_q,
                weights,
                out_ptr.0,
                m0,
                m1,
                n0,
                n1,
                num_blocks,
                n,
                backend,
                &mut tile_wd,
            );
        }
    }
}

/// Tiled `Q8_0 × Q8_0` CPU GEMM: `out[m, n] = act[m, k] × weights[n, k]^T`.
///
/// Requires `k % 32 == 0`. Detects AVX-512 VNNI / AVX2 once per call and falls
/// back to scalar on other targets.
pub fn q8_0_gemm_f32(act: &[f32], weights: &[u8], out: &mut [f32], m: usize, k: usize, n: usize) {
    let backend = detect_backend();
    q8_0_gemm_f32_with_backend(act, weights, out, m, k, n, backend);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::QuantFormat;
    use crate::quant::cpu::kernels::quant_matmul::dequant_row_f32;

    fn make_inputs(m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<u8>) {
        let num_blocks = k / Q8_0_BLOCK_SIZE;
        let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;

        let act: Vec<f32> = (0..m * k)
            .map(|idx| ((idx as f32 * 0.037).sin() * 2.5) + ((idx as f32 * 0.11).cos() * 0.5))
            .collect();

        let mut weights = vec![0u8; n * row_bytes];
        for j in 0..n {
            for b in 0..num_blocks {
                let off = j * row_bytes + b * Q8_0_BLOCK_BYTES;
                let scale = 0.05 + (((j * 7 + b * 13) % 29) as f32) * 0.02;
                weights[off..off + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
                for l in 0..Q8_0_BLOCK_SIZE {
                    // Covers full i8 range [-128, 127] including -128.
                    let q = (((j * 31 + b * 17 + l * 19) % 256) as i32 - 128) as i8;
                    weights[off + 2 + l] = q as u8;
                }
            }
        }

        (act, weights)
    }

    fn reference_matmul(act: &[f32], weights: &[u8], m: usize, k: usize, n: usize) -> Vec<f32> {
        let row_bytes = (k / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
        let mut out = vec![0.0f32; m * n];
        let mut dequant_row = vec![0.0f32; k];
        for j in 0..n {
            let row = &weights[j * row_bytes..(j + 1) * row_bytes];
            dequant_row_f32(row, &mut dequant_row, QuantFormat::Q8_0);
            for i in 0..m {
                out[i * n + j] = act[i * k..(i + 1) * k]
                    .iter()
                    .zip(dequant_row.iter())
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        out
    }

    fn quant_error_bounds(act: &[f32], weights: &[u8], m: usize, k: usize, n: usize) -> Vec<f32> {
        let num_blocks = k / Q8_0_BLOCK_SIZE;
        let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;

        let mut act_err_l2 = vec![0.0f32; m];
        for (i, err_l2) in act_err_l2.iter_mut().enumerate() {
            let mut sum_sq = 0.0f32;
            for b in 0..num_blocks {
                let block = &act[i * k + b * Q8_0_BLOCK_SIZE..i * k + (b + 1) * Q8_0_BLOCK_SIZE];
                let amax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let half_step = (amax / 127.0f32) * 0.5f32;
                sum_sq += (Q8_0_BLOCK_SIZE as f32) * half_step * half_step;
            }
            *err_l2 = sum_sq.sqrt();
        }

        let mut w_l2 = vec![0.0f32; n];
        let mut dequant_row = vec![0.0f32; k];
        for (j, norm) in w_l2.iter_mut().enumerate() {
            let row = &weights[j * row_bytes..(j + 1) * row_bytes];
            dequant_row_f32(row, &mut dequant_row, QuantFormat::Q8_0);
            *norm = dequant_row.iter().map(|&v| v * v).sum::<f32>().sqrt();
        }

        // Cauchy-Schwarz: |<a_q - a, w>| <= ||a_q - a||_2 * ||w||_2 (+ f32 rounding slack).
        let mut bounds = vec![0.0f32; m * n];
        for (i, &a_err) in act_err_l2.iter().enumerate() {
            for (j, &w_norm) in w_l2.iter().enumerate() {
                bounds[i * n + j] = a_err * w_norm + 1e-3;
            }
        }
        bounds
    }

    fn check_within_bounds(got: &[f32], expected: &[f32], bounds: &[f32], label: &str) {
        assert_eq!(got.len(), expected.len());
        assert_eq!(got.len(), bounds.len());
        for (idx, ((&g, &e), &tol)) in got
            .iter()
            .zip(expected.iter())
            .zip(bounds.iter())
            .enumerate()
        {
            let err = (g - e).abs();
            assert!(
                err <= tol,
                "{label} mismatch at {idx}: got={g}, ref={e}, err={err}, cs_bound={tol}"
            );
        }
    }

    fn check_close(got: &[f32], expected: &[f32], rel_tol: f32, abs_tol: f32, label: &str) {
        assert_eq!(got.len(), expected.len());
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            let err = (g - e).abs();
            let tol = abs_tol + rel_tol * e.abs();
            assert!(
                err <= tol,
                "{label} mismatch at {idx}: got={g}, ref={e}, err={err}, tol={tol}"
            );
        }
    }

    fn run_shape(m: usize, k: usize, n: usize) {
        let (act, weights) = make_inputs(m, k, n);
        let reference = reference_matmul(&act, &weights, m, k, n);
        let cs_bounds = quant_error_bounds(&act, &weights, m, k, n);

        let mut out_scalar = vec![0.0f32; m * n];
        q8_0_gemm_f32_with_backend(&act, &weights, &mut out_scalar, m, k, n, Backend::Scalar);
        check_within_bounds(
            &out_scalar,
            &reference,
            &cs_bounds,
            &format!("scalar {m}x{k}x{n}"),
        );

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut out_avx2 = vec![0.0f32; m * n];
            q8_0_gemm_f32_with_backend(&act, &weights, &mut out_avx2, m, k, n, Backend::Avx2);
            check_within_bounds(
                &out_avx2,
                &reference,
                &cs_bounds,
                &format!("avx2 {m}x{k}x{n}"),
            );
            check_close(
                &out_avx2,
                &out_scalar,
                1e-4,
                1e-3,
                &format!("avx2-vs-scalar {m}x{k}x{n}"),
            );
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
        {
            let mut out_vnni = vec![0.0f32; m * n];
            q8_0_gemm_f32_with_backend(&act, &weights, &mut out_vnni, m, k, n, Backend::Avx512Vnni);
            check_within_bounds(
                &out_vnni,
                &reference,
                &cs_bounds,
                &format!("vnni {m}x{k}x{n}"),
            );
            check_close(
                &out_vnni,
                &out_scalar,
                1e-4,
                1e-3,
                &format!("vnni-vs-scalar {m}x{k}x{n}"),
            );
        }
    }

    #[test]
    fn test_q8_0_gemm_1x32x1() {
        run_shape(1, 32, 1);
    }

    #[test]
    fn test_q8_0_gemm_7x64x13() {
        run_shape(7, 64, 13);
    }

    #[test]
    fn test_q8_0_gemm_64x384x384() {
        run_shape(64, 384, 384);
    }

    #[test]
    fn test_q8_0_gemm_400x384x384() {
        run_shape(400, 384, 384);
    }

    #[test]
    fn test_q8_0_gemm_extreme_i8_minus_128() {
        let m = 5;
        let k = 64;
        let n = 5;
        let num_blocks = k / Q8_0_BLOCK_SIZE;
        let row_bytes = num_blocks * Q8_0_BLOCK_BYTES;

        // Constant extreme activations hit max magnitude -> quantized to ±127.
        let mut act = vec![10.0f32; m * k];
        for i in 0..m {
            for l in 0..k {
                if (i + l) % 2 == 1 {
                    act[i * k + l] = -10.0;
                }
            }
        }

        // All weights set to -128 (0x80) to trigger maddubs overflow if unclamped.
        let mut weights = vec![0u8; n * row_bytes];
        for j in 0..n {
            for b in 0..num_blocks {
                let off = j * row_bytes + b * Q8_0_BLOCK_BYTES;
                weights[off..off + 2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
                weights[off + 2..off + 34].fill(0x80);
            }
        }

        let reference = reference_matmul(&act, &weights, m, k, n);

        let mut out_scalar = vec![0.0f32; m * n];
        q8_0_gemm_f32_with_backend(&act, &weights, &mut out_scalar, m, k, n, Backend::Scalar);
        check_close(&out_scalar, &reference, 1e-3, 1e-2, "extreme scalar");

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut out_avx2 = vec![0.0f32; m * n];
            q8_0_gemm_f32_with_backend(&act, &weights, &mut out_avx2, m, k, n, Backend::Avx2);
            check_close(&out_avx2, &out_scalar, 1e-4, 1e-3, "extreme avx2");
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
        {
            let mut out_vnni = vec![0.0f32; m * n];
            q8_0_gemm_f32_with_backend(&act, &weights, &mut out_vnni, m, k, n, Backend::Avx512Vnni);
            check_close(&out_vnni, &out_scalar, 1e-4, 1e-3, "extreme vnni");
        }
    }

    #[test]
    fn test_q8_0_gemm_zeros() {
        let m = 4;
        let k = 64;
        let n = 4;
        let act = vec![0.0f32; m * k];
        let weights = vec![0u8; n * (k / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES];
        let mut out = vec![1.0f32; m * n];
        q8_0_gemm_f32(&act, &weights, &mut out, m, k, n);
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
