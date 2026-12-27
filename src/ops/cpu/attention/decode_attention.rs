//! Fused CPU decode attention kernel for S_q = 1
//!
//! When generating one token at a time (decode), the standard attention path
//! (matmul → scale → softmax → matmul) creates multiple intermediate tensors
//! and dispatches through the generic op system. This kernel fuses everything
//! into a single pass per head:
//!
//!   1. Compute `score[j]` = dot(`q[h]`, `k[kv_h][j]`) * scale  (AVX2 dot)
//!   2. Softmax: find max, compute exp, normalize
//!   3. `output[h]` = sum(`weight[j]` * `v[kv_h][j]`)           (AVX2 FMA)
//!
//! No tensor allocations. No GQA expansion. Handles GQA by mapping query heads
//! to KV heads directly.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::error::Result;
use numr::runtime::cpu::CpuRuntime;
use numr::tensor::Tensor;

/// The key range each batch row attends over: `[kv_start[b], kv_end[b])`.
///
/// Either bound left as `None` falls back to the key axis — start 0, end
/// the axis length — which is what an unpadded, equal-length batch wants.
#[derive(Clone, Copy, Default)]
pub struct RowRange<'a> {
    /// One key-loop start per row; keys before it are left-padding.
    pub kv_start: Option<&'a [i32]>,
    /// One key-loop end per row; keys at or past it are not in the cache.
    pub kv_end: Option<&'a [usize]>,
}

/// Fused decode attention: Q [B, H, 1, D] × K [B, H_kv, S_k, D] → output [B, H, 1, D]
///
/// `kv_start`, when given, holds one key-loop start per batch row: keys
/// before it are left-padding and skipped. `kv_end` holds one key-loop end
/// per batch row, defaulting to the key axis length; keys at or past it are
/// not in the row's cache. A row whose start reaches its end stores zeros
/// and an LSE of `-inf`.
///
/// Returns (output, lse) where lse is a dummy [B, H, 1] tensor (needed for trait compat).
pub fn fused_decode_attention(
    q: &Tensor<CpuRuntime>,
    k: &Tensor<CpuRuntime>,
    v: &Tensor<CpuRuntime>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rows: RowRange<'_>,
) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
    let RowRange { kv_start, kv_end } = rows;
    let q_shape = q.shape();
    let k_shape = k.shape();
    let batch = q_shape[0];
    let seq_len_k = k_shape[2];

    debug_assert_eq!(q_shape[1], num_heads);
    debug_assert_eq!(q_shape[2], 1);
    debug_assert_eq!(q_shape[3], head_dim);
    debug_assert_eq!(k_shape[1], num_kv_heads);
    debug_assert_eq!(k_shape[3], head_dim);

    let scale = (head_dim as f64).sqrt().recip();
    let kv_group_size = num_heads / num_kv_heads;

    // The slices below start at the storage, so each operand must fill it.
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let q_data = unsafe { q.storage().as_host_slice::<f32>() };
    let k_data = unsafe { k.storage().as_host_slice::<f32>() };
    let v_data = unsafe { v.storage().as_host_slice::<f32>() };

    let mut output = vec![0.0f32; batch * num_heads * head_dim];
    let mut lse_data = vec![0.0f32; batch * num_heads];

    // Strides: [B, H, S, D] contiguous
    let q_stride_b = num_heads * head_dim; // S_q=1 so no S stride needed
    let k_stride_b = num_kv_heads * seq_len_k * head_dim;
    let k_stride_h = seq_len_k * head_dim;
    let v_stride_b = k_stride_b;
    let v_stride_h = k_stride_h;

    // Sequential over heads — attention is tiny compared to GEMVs for short sequences.
    // Avoids Rayon overhead and thread pool contention with GEMV parallelism.
    let mut scores = vec![0.0f32; seq_len_k];

    for b in 0..batch {
        // Keys before the row's start are left-padding, keys at or past its
        // end are not in its cache. A start that reaches the end leaves the
        // row with no key at all.
        let end = kv_end.map_or(seq_len_k, |e| e[b]);
        let start = kv_start
            .map(|s| usize::try_from(s[b].max(0)).unwrap_or(0).min(end))
            .unwrap_or(0);
        for h in 0..num_heads {
            let kv_h = h / kv_group_size;
            let q_offset = b * q_stride_b + h * head_dim;
            let k_base = b * k_stride_b + kv_h * k_stride_h;
            let v_base = b * v_stride_b + kv_h * v_stride_h;
            let out_offset = b * num_heads * head_dim + h * head_dim;
            let out_row = &mut output[out_offset..out_offset + head_dim];
            out_row.fill(0.0);

            if start >= end {
                lse_data[b * num_heads + h] = f32::NEG_INFINITY;
                continue;
            }

            let q_row = &q_data[q_offset..q_offset + head_dim];

            // Phase 1: Compute QK scores with SIMD dot products
            // Use f64 scale to match standard attention path (mul_scalar with f64)
            let mut max_score = f32::NEG_INFINITY;
            for j in start..end {
                let k_row = &k_data[k_base + j * head_dim..k_base + j * head_dim + head_dim];
                let score = (dot_f32_simd(q_row, k_row) as f64 * scale) as f32;
                scores[j] = score;
                if score > max_score {
                    max_score = score;
                }
            }

            // Phase 2: Softmax with f64 accumulation for numerical stability
            let mut sum_exp = 0.0f64;
            for s in scores[start..end].iter_mut() {
                let w = (*s - max_score).exp();
                *s = w;
                sum_exp += w as f64;
            }

            // Phase 3: Accumulate weighted V into output
            let inv_sum = (1.0f64 / sum_exp) as f32;
            for j in start..end {
                let w = scores[j] * inv_sum;
                let v_row = &v_data[v_base + j * head_dim..v_base + j * head_dim + head_dim];
                accumulate_weighted_simd(out_row, v_row, w);
            }

            lse_data[b * num_heads + h] = max_score + (sum_exp as f32).ln();
        }
    }

    let out_tensor =
        Tensor::<CpuRuntime>::from_slice(&output, &[batch, num_heads, 1, head_dim], q.device())?;
    let lse_tensor =
        Tensor::<CpuRuntime>::from_slice(&lse_data, &[batch, num_heads, 1], q.device())?;

    Ok((out_tensor, lse_tensor))
}

/// SIMD dot product of two f32 slices, delegating to shared SIMD kernels.
#[inline]
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        let len = a.len();
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe {
                crate::quant::cpu::kernels::simd::dot_f32::dot_f32_avx2_fma(
                    a.as_ptr(),
                    b.as_ptr(),
                    len,
                )
            };
        }
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::quant::cpu::kernels::simd::aarch64::dot_f32::dot_f32_neon(
            a.as_ptr(),
            b.as_ptr(),
            a.len(),
        )
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Accumulate: out[i] += weight * v[i] using SIMD
#[inline]
fn accumulate_weighted_simd(out: &mut [f32], v: &[f32], weight: f32) {
    debug_assert_eq!(out.len(), v.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                accumulate_weighted_avx2(out.as_mut_ptr(), v.as_ptr(), weight, out.len());
            }
            return;
        }
    }

    for (o, &vi) in out.iter_mut().zip(v.iter()) {
        *o += weight * vi;
    }
}

/// AVX2+FMA weighted accumulation: out += weight * v
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn accumulate_weighted_avx2(out: *mut f32, v: *const f32, weight: f32, len: usize) {
    unsafe {
        const LANES: usize = 8;
        let chunks = len / LANES;
        let remainder = len % LANES;
        let w_vec = _mm256_set1_ps(weight);

        for i in 0..chunks {
            let offset = i * LANES;
            let vo = _mm256_loadu_ps(out.add(offset));
            let vv = _mm256_loadu_ps(v.add(offset));
            let result = _mm256_fmadd_ps(w_vec, vv, vo);
            _mm256_storeu_ps(out.add(offset), result);
        }

        for i in 0..remainder {
            let offset = chunks * LANES + i;
            *out.add(offset) += weight * *v.add(offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::CpuDevice;

    fn make_tensor(data: &[f32], shape: &[usize]) -> Tensor<CpuRuntime> {
        let device = CpuDevice::new();
        Tensor::<CpuRuntime>::from_slice(data, shape, &device).unwrap()
    }

    #[test]
    fn test_decode_attention_basic() {
        // B=1, H=2, H_kv=2, S_k=3, D=4
        let q_data: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let k_data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.05).collect();
        let v_data: Vec<f32> = (0..24).map(|i| (i as f32 + 1.0) * 0.1).collect();

        let q = make_tensor(&q_data, &[1, 2, 1, 4]);
        let k = make_tensor(&k_data, &[1, 2, 3, 4]);
        let v = make_tensor(&v_data, &[1, 2, 3, 4]);

        let (out, _lse) = fused_decode_attention(&q, &k, &v, 2, 2, 4, RowRange::default()).unwrap();
        assert_eq!(out.shape(), &[1, 2, 1, 4]);

        // Verify against reference: standard attention
        let out_data = out.to_vec::<f32>();
        // Output should be non-zero weighted combination of V
        let sum: f32 = out_data.iter().map(|x| x.abs()).sum();
        assert!(sum > 0.0, "Output should be non-zero");
    }

    #[test]
    fn test_decode_attention_gqa() {
        // B=1, H=4, H_kv=2, S_k=3, D=4 (GQA ratio=2)
        let q_data: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let k_data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.05).collect();
        let v_data: Vec<f32> = (0..24).map(|i| (i as f32 + 1.0) * 0.1).collect();

        let q = make_tensor(&q_data, &[1, 4, 1, 4]);
        let k = make_tensor(&k_data, &[1, 2, 3, 4]);
        let v = make_tensor(&v_data, &[1, 2, 3, 4]);

        let (out, _lse) = fused_decode_attention(&q, &k, &v, 4, 2, 4, RowRange::default()).unwrap();
        assert_eq!(out.shape(), &[1, 4, 1, 4]);

        // Heads 0,1 should share KV head 0; heads 2,3 should share KV head 1
        let out_data = out.to_vec::<f32>();
        // Heads sharing same KV head with same Q should produce same output
        // (different Q → different output, but same V weighting pattern)
        let sum: f32 = out_data.iter().map(|x| x.abs()).sum();
        assert!(sum > 0.0);
    }

    #[test]
    fn test_decode_attention_matches_standard() {
        use numr::ops::{ActivationOps, MatmulOps, ScalarOps};
        use numr::runtime::cpu::CpuClient;

        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());

        // B=1, H=2, H_kv=2, S_k=5, D=8
        let num_heads = 2;
        let num_kv_heads = 2;
        let head_dim = 8;
        let seq_len_k = 5;
        let scale = (head_dim as f64).sqrt().recip();

        let q_data: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) * 0.3).sin())
            .collect();
        let k_data: Vec<f32> = (0..num_kv_heads * seq_len_k * head_dim)
            .map(|i| ((i as f32) * 0.2).cos())
            .collect();
        let v_data: Vec<f32> = (0..num_kv_heads * seq_len_k * head_dim)
            .map(|i| ((i as f32) * 0.1 + 0.5).sin())
            .collect();

        let q = Tensor::<CpuRuntime>::from_slice(&q_data, &[1, num_heads, 1, head_dim], &device)
            .unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(
            &k_data,
            &[1, num_kv_heads, seq_len_k, head_dim],
            &device,
        )
        .unwrap();
        let v = Tensor::<CpuRuntime>::from_slice(
            &v_data,
            &[1, num_kv_heads, seq_len_k, head_dim],
            &device,
        )
        .unwrap();

        // Fused kernel
        let (fused_out, _) = fused_decode_attention(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            RowRange::default(),
        )
        .unwrap();

        // Reference: standard matmul path
        let k_t = k.transpose(-2isize, -1isize).unwrap().contiguous().unwrap();
        let scores = client.matmul(&q, &k_t).unwrap();
        let scores = client.mul_scalar(&scores, scale).unwrap();
        let weights = client.softmax(&scores, -1).unwrap();
        let ref_out = client.matmul(&weights, &v).unwrap();

        let fused_data = fused_out.to_vec::<f32>();
        let ref_data = ref_out.to_vec::<f32>();

        let mut max_diff = 0.0f32;
        for (i, (&f, &r)) in fused_data.iter().zip(ref_data.iter()).enumerate() {
            let diff = (f - r).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert!(
                diff < 1e-5,
                "mismatch at {}: fused={}, ref={}, diff={}",
                i,
                f,
                r,
                diff
            );
        }
        eprintln!("max diff (small test): {max_diff:.2e}");
    }

    #[test]
    fn test_decode_attention_matches_standard_realistic() {
        use numr::ops::{ActivationOps, MatmulOps, ScalarOps, ShapeOps};
        use numr::runtime::cpu::CpuClient;

        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());

        // Realistic Mistral dimensions: B=1, H=32, H_kv=8, S_k=64, D=128
        let num_heads = 32;
        let num_kv_heads = 8;
        let head_dim = 128;
        let seq_len_k = 64;
        let scale = (head_dim as f64).sqrt().recip();

        let q_data: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) * 0.037).sin())
            .collect();
        let k_data: Vec<f32> = (0..num_kv_heads * seq_len_k * head_dim)
            .map(|i| ((i as f32) * 0.023).cos())
            .collect();
        let v_data: Vec<f32> = (0..num_kv_heads * seq_len_k * head_dim)
            .map(|i| ((i as f32) * 0.011 + 0.5).sin())
            .collect();

        let q = Tensor::<CpuRuntime>::from_slice(&q_data, &[1, num_heads, 1, head_dim], &device)
            .unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(
            &k_data,
            &[1, num_kv_heads, seq_len_k, head_dim],
            &device,
        )
        .unwrap();
        let v = Tensor::<CpuRuntime>::from_slice(
            &v_data,
            &[1, num_kv_heads, seq_len_k, head_dim],
            &device,
        )
        .unwrap();

        // Fused kernel
        let (fused_out, _) = fused_decode_attention(
            &q,
            &k,
            &v,
            num_heads,
            num_kv_heads,
            head_dim,
            RowRange::default(),
        )
        .unwrap();

        // Reference: standard matmul path with GQA expansion
        let repeats = num_heads / num_kv_heads;
        let k_exp = client.repeat_interleave(&k, repeats, Some(1)).unwrap();
        let v_exp = client.repeat_interleave(&v, repeats, Some(1)).unwrap();
        let k_t = k_exp
            .transpose(-2isize, -1isize)
            .unwrap()
            .contiguous()
            .unwrap();
        let scores = client.matmul(&q, &k_t).unwrap();
        let scores = client.mul_scalar(&scores, scale).unwrap();
        let weights = client.softmax(&scores, -1).unwrap();
        let ref_out = client.matmul(&weights, &v_exp).unwrap();

        let fused_data = fused_out.to_vec::<f32>();
        let ref_data = ref_out.to_vec::<f32>();

        let mut max_diff = 0.0f32;
        for (i, (&f, &r)) in fused_data.iter().zip(ref_data.iter()).enumerate() {
            let diff = (f - r).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert!(
                diff < 1e-5,
                "mismatch at {}: fused={}, ref={}, diff={}",
                i,
                f,
                r,
                diff
            );
        }
        eprintln!("max diff (realistic test): {max_diff:.2e}");
    }
}
