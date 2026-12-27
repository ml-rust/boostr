//! CPU fallback for KV cache quantization
//!
//! Provides correct (but not optimized) implementations for testing.

use crate::error::{Error, Result};
use crate::ops::impl_generic::operands::{check_even_head_dim, element_count, host_elements};
use crate::ops::traits::cache::kv_cache_quant::{Int4GroupSize, KvCacheQuantOps};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

#[allow(clippy::needless_range_loop)]
impl KvCacheQuantOps<CpuRuntime> for CpuClient {
    fn quantize_kv_fp8_per_token(
        &self,
        input: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        let data = host_elements::<f32, _>(input, "input", &[num_tokens, head_dim])?;
        let device = input.device();
        let mut quantized = vec![0u8; num_tokens * head_dim];
        let mut scales = vec![0.0f32; num_tokens];

        for (t, scale_out) in scales.iter_mut().enumerate().take(num_tokens) {
            let offset = t * head_dim;
            let mut max_abs = 0.0f32;
            for d in 0..head_dim {
                max_abs = max_abs.max(data[offset + d].abs());
            }
            // Scale so max maps to 127 (symmetric INT8-like quant for CPU fallback)
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            *scale_out = scale;

            for d in 0..head_dim {
                let val = (data[offset + d] / scale).round().clamp(-127.0, 127.0) as i8;
                quantized[offset + d] = val as u8;
            }
        }

        let q_tensor =
            Tensor::<CpuRuntime>::from_slice(&quantized, &[num_tokens, head_dim], device)?;
        let s_tensor = Tensor::<CpuRuntime>::from_slice(&scales, &[num_tokens], device)?;
        Ok((q_tensor, s_tensor))
    }

    fn quantize_kv_fp8_per_head(
        &self,
        input: &Tensor<CpuRuntime>,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        let data = host_elements::<f32, _>(input, "input", &[num_heads, seq_len, head_dim])?;
        let device = input.device();
        let span = seq_len * head_dim;
        let mut quantized = vec![0u8; num_heads * span];
        let mut scales = vec![0.0f32; num_heads];

        for (h, scale_out) in scales.iter_mut().enumerate().take(num_heads) {
            let offset = h * span;
            let mut max_abs = 0.0f32;
            for d in 0..span {
                max_abs = max_abs.max(data[offset + d].abs());
            }
            // Scale so max maps to 127 (symmetric INT8-like quant for CPU fallback)
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            *scale_out = scale;

            for d in 0..span {
                let val = (data[offset + d] / scale).round().clamp(-127.0, 127.0) as i8;
                quantized[offset + d] = val as u8;
            }
        }

        let q_tensor =
            Tensor::<CpuRuntime>::from_slice(&quantized, &[num_heads, seq_len, head_dim], device)?;
        let s_tensor = Tensor::<CpuRuntime>::from_slice(&scales, &[num_heads], device)?;
        Ok((q_tensor, s_tensor))
    }

    fn dequantize_kv_fp8_per_token(
        &self,
        quantized: &Tensor<CpuRuntime>,
        scales: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
        output_dtype: DType,
    ) -> Result<Tensor<CpuRuntime>> {
        let q_data = host_elements::<u8, _>(quantized, "quantized", &[num_tokens, head_dim])?;
        let s_data = host_elements::<f32, _>(scales, "scales", &[num_tokens])?;
        let device = quantized.device();

        let mut output = vec![0.0f32; num_tokens * head_dim];
        for t in 0..num_tokens {
            let scale = s_data[t];
            let offset = t * head_dim;
            for d in 0..head_dim {
                output[offset + d] = (q_data[offset + d] as i8 as f32) * scale;
            }
        }

        let f32_out = Tensor::<CpuRuntime>::from_slice(&output, &[num_tokens, head_dim], device)?;
        match output_dtype {
            DType::F32 => Ok(f32_out),
            DType::F16 | DType::BF16 => Ok(f32_out.to_dtype(output_dtype)?),
            _ => Err(Error::KernelError {
                reason: format!("FP8 dequant: unsupported output dtype {output_dtype:?}"),
            }),
        }
    }

    fn quantize_kv_fp8_per_tensor(
        &self,
        input: &Tensor<CpuRuntime>,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        super::kv_cache_fp8_per_tensor::quantize_kv_fp8_per_tensor_impl(self, input)
    }

    fn dequantize_kv_fp8_per_tensor(
        &self,
        quantized: &Tensor<CpuRuntime>,
        scale: &Tensor<CpuRuntime>,
        output_dtype: DType,
    ) -> Result<Tensor<CpuRuntime>> {
        super::kv_cache_fp8_per_tensor::dequantize_kv_fp8_per_tensor_impl(
            self,
            quantized,
            scale,
            output_dtype,
        )
    }

    fn quantize_kv_int4(
        &self,
        input: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
        group_size: Int4GroupSize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        check_even_head_dim(head_dim)?;
        let data = host_elements::<f32, _>(input, "input", &[num_tokens, head_dim])?;
        let device = input.device();
        let gs = group_size as usize;
        let num_groups = (num_tokens * head_dim).div_ceil(gs);

        let mut packed = vec![0u8; num_tokens * head_dim / 2];
        let mut scales_vec = vec![0.0f32; num_groups];
        let mut zeros_vec = vec![0.0f32; num_groups];

        for g in 0..num_groups {
            let start = g * gs;
            let end = (start + gs).min(num_tokens * head_dim);

            let mut min_val = f32::MAX;
            let mut max_val = f32::MIN;
            for i in start..end {
                min_val = min_val.min(data[i]);
                max_val = max_val.max(data[i]);
            }

            let range = max_val - min_val;
            let scale = if range > 0.0 { range / 15.0 } else { 1.0 };
            scales_vec[g] = scale;
            zeros_vec[g] = min_val;

            for i in start..end {
                let q = ((data[i] - min_val) / scale).round().clamp(0.0, 15.0) as u8;
                let byte_idx = i / 2;
                if i % 2 == 0 {
                    packed[byte_idx] |= q & 0xF;
                } else {
                    packed[byte_idx] |= (q & 0xF) << 4;
                }
            }
        }

        let p = Tensor::<CpuRuntime>::from_slice(&packed, &[num_tokens, head_dim / 2], device)?;
        let s = Tensor::<CpuRuntime>::from_slice(&scales_vec, &[num_groups], device)?;
        let z = Tensor::<CpuRuntime>::from_slice(&zeros_vec, &[num_groups], device)?;
        Ok((p, s, z))
    }

    fn dequantize_kv_int4(
        &self,
        packed: &Tensor<CpuRuntime>,
        scales: &Tensor<CpuRuntime>,
        zeros: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
        group_size: Int4GroupSize,
        output_dtype: DType,
    ) -> Result<Tensor<CpuRuntime>> {
        check_even_head_dim(head_dim)?;
        let p_data = host_elements::<u8, _>(packed, "packed", &[num_tokens, head_dim / 2])?;
        let groups =
            element_count("num_tokens", &[num_tokens, head_dim])?.div_ceil(group_size as usize);
        let s_data = host_elements::<f32, _>(scales, "scales", &[groups])?;
        let z_data = host_elements::<f32, _>(zeros, "zeros", &[groups])?;
        let device = packed.device();
        let gs = group_size as usize;

        let total = num_tokens * head_dim;
        let mut output = vec![0.0f32; total];

        for i in 0..total {
            let byte_idx = i / 2;
            let nibble = if i % 2 == 0 {
                p_data[byte_idx] & 0xF
            } else {
                (p_data[byte_idx] >> 4) & 0xF
            };
            let g = i / gs;
            output[i] = nibble as f32 * s_data[g] + z_data[g];
        }

        let shape = [num_tokens, head_dim];
        let f32_out = Tensor::<CpuRuntime>::from_slice(&output, &shape, device)?;
        match output_dtype {
            DType::F32 => Ok(f32_out),
            DType::F16 | DType::BF16 => Ok(f32_out.to_dtype(output_dtype)?),
            _ => Err(Error::KernelError {
                reason: format!("INT4 dequant: unsupported output dtype {output_dtype:?}"),
            }),
        }
    }

    fn quantize_kv_int8(
        &self,
        input: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        let data = host_elements::<f32, _>(input, "input", &[num_tokens, head_dim])?;
        let device = input.device();
        let mut quantized = vec![0i8; num_tokens * head_dim];
        let mut scales = vec![0.0f32; num_tokens];

        for t in 0..num_tokens {
            let offset = t * head_dim;
            let mut max_abs = 0.0f32;
            for d in 0..head_dim {
                max_abs = max_abs.max(data[offset + d].abs());
            }
            let scale = max_abs / 127.0;
            scales[t] = scale;

            for d in 0..head_dim {
                quantized[offset + d] = if scale > 0.0 {
                    (data[offset + d] / scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0i8
                };
            }
        }

        let q = Tensor::<CpuRuntime>::from_slice(&quantized, &[num_tokens, head_dim], device)?;
        let s = Tensor::<CpuRuntime>::from_slice(&scales, &[num_tokens], device)?;
        Ok((q, s))
    }

    fn dequantize_kv_int8(
        &self,
        quantized: &Tensor<CpuRuntime>,
        scales: &Tensor<CpuRuntime>,
        num_tokens: usize,
        head_dim: usize,
    ) -> Result<Tensor<CpuRuntime>> {
        let q_data = host_elements::<i8, _>(quantized, "quantized", &[num_tokens, head_dim])?;
        let s_data = host_elements::<f32, _>(scales, "scales", &[num_tokens])?;
        let device = quantized.device();

        let mut output = vec![0.0f32; num_tokens * head_dim];
        for t in 0..num_tokens {
            let offset = t * head_dim;
            for d in 0..head_dim {
                output[offset + d] = q_data[offset + d] as f32 * s_data[t];
            }
        }

        Ok(Tensor::<CpuRuntime>::from_slice(
            &output,
            &[num_tokens, head_dim],
            device,
        )?)
    }

    fn kv_fp8_bwd_per_tensor(
        &self,
        grad_output: &Tensor<CpuRuntime>,
        kv_fp8: &Tensor<CpuRuntime>,
        scale: f32,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        super::kv_cache_fp8_bwd::kv_fp8_bwd_per_tensor_impl(self, grad_output, kv_fp8, scale)
    }

    fn kv_fp8_bwd_per_token(
        &self,
        grad_output: &Tensor<CpuRuntime>,
        kv_fp8: &Tensor<CpuRuntime>,
        scales: &Tensor<CpuRuntime>,
        batch: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        super::kv_cache_fp8_bwd::kv_fp8_bwd_per_token_impl(
            self,
            grad_output,
            kv_fp8,
            scales,
            batch,
            num_kv_heads,
            seq_len,
            head_dim,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;

    #[test]
    fn test_fp8_roundtrip() {
        let (client, dev) = cpu_setup();
        let num_tokens = 4;
        let head_dim = 8;
        let data: Vec<f32> = (0..num_tokens * head_dim)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let input = Tensor::<CpuRuntime>::from_slice(&data, &[num_tokens, head_dim], &dev).unwrap();

        let (q, s) = client
            .quantize_kv_fp8_per_token(&input, num_tokens, head_dim)
            .unwrap();
        let output = client
            .dequantize_kv_fp8_per_token(&q, &s, num_tokens, head_dim, DType::F32)
            .unwrap();

        let out_data = output.to_vec::<f32>();
        let max_err: f32 = data
            .iter()
            .zip(out_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.1, "FP8 roundtrip error too high: {max_err}");
    }

    #[test]
    fn test_fp8_per_tensor_roundtrip() {
        let (client, dev) = cpu_setup();
        let shape = [4, 8];
        let data: Vec<f32> = (0..32).map(|i| (i as f32 * 0.3).sin() * 3.0).collect();
        let input = Tensor::<CpuRuntime>::from_slice(&data, &shape, &dev).unwrap();

        let (q, s) = client.quantize_kv_fp8_per_tensor(&input).unwrap();
        assert_eq!(q.dtype(), DType::FP8E4M3);
        assert_eq!(s.shape(), &[1]);

        let output = client
            .dequantize_kv_fp8_per_tensor(&q, &s, DType::F32)
            .unwrap();
        let out_data = output.to_vec::<f32>();

        // FP8 e4m3 keeps 3 mantissa bits, i.e. a relative step of 1/8 near any
        // representable value; 15% covers that plus scale-rounding slop.
        let max_rel_err: f32 = data
            .iter()
            .zip(out_data.iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1e-6))
            .fold(0.0f32, f32::max);
        assert!(
            max_rel_err < 0.15,
            "FP8 per-tensor roundtrip relative error too high: {max_rel_err}"
        );
    }

    #[test]
    fn test_int4_roundtrip() {
        let (client, dev) = cpu_setup();
        let num_tokens = 2;
        let head_dim = 8;
        let data: Vec<f32> = (0..num_tokens * head_dim).map(|i| i as f32 * 0.1).collect();
        let input = Tensor::<CpuRuntime>::from_slice(&data, &[num_tokens, head_dim], &dev).unwrap();

        let (p, s, z) = client
            .quantize_kv_int4(&input, num_tokens, head_dim, Int4GroupSize::Group32)
            .unwrap();
        assert_eq!(p.shape(), &[num_tokens, head_dim / 2]);

        let output = client
            .dequantize_kv_int4(
                &p,
                &s,
                &z,
                num_tokens,
                head_dim,
                Int4GroupSize::Group32,
                DType::F32,
            )
            .unwrap();
        let out_data = output.to_vec::<f32>();
        let max_err: f32 = data
            .iter()
            .zip(out_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.2, "INT4 roundtrip error too high: {max_err}");
    }

    #[test]
    fn test_int8_roundtrip() {
        let (client, dev) = cpu_setup();
        let num_tokens = 4;
        let head_dim = 8;
        let data: Vec<f32> = (0..num_tokens * head_dim)
            .map(|i| (i as f32 * 0.5).sin())
            .collect();
        let input = Tensor::<CpuRuntime>::from_slice(&data, &[num_tokens, head_dim], &dev).unwrap();

        let (q, s) = client
            .quantize_kv_int8(&input, num_tokens, head_dim)
            .unwrap();
        let output = client
            .dequantize_kv_int8(&q, &s, num_tokens, head_dim)
            .unwrap();

        let out_data = output.to_vec::<f32>();
        let max_err: f32 = data
            .iter()
            .zip(out_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "INT8 roundtrip error too high: {max_err}");
    }
}
