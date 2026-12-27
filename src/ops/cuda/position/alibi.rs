//! ALiBi attention bias CUDA launcher

use crate::error::{Error, Result};
use crate::ops::impl_generic::operands::check_alibi_scores;
use crate::ops::traits::AlibiOps;
use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::LaunchConfig;
use numr::dtype::DType;
use numr::runtime::Device;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

use crate::ops::cuda::kernels::{self, ALIBI_MODULE};

impl AlibiOps<CudaRuntime> for CudaClient {
    fn alibi_add_bias(
        &self,
        scores: &Tensor<CudaRuntime>,
        batch_size: usize,
        num_heads: usize,
        seq_len_q: usize,
        seq_len_k: usize,
    ) -> Result<()> {
        check_alibi_scores(scores, [batch_size, num_heads, seq_len_q, seq_len_k])?;
        let dtype = scores.dtype();
        let kernel_name = match dtype {
            DType::F32 => "alibi_add_bias_fp32",
            DType::F16 => "alibi_add_bias_fp16",
            DType::BF16 => "alibi_add_bias_bf16",
            DType::FP8E4M3 => "alibi_add_bias_fp8_e4m3",
            DType::FP8E5M2 => "alibi_add_bias_fp8_e5m2",
            _ => {
                return Err(Error::KernelError {
                    reason: format!("ALiBi: unsupported dtype {dtype:?}"),
                });
            }
        };
        let is_fp8 = matches!(dtype, DType::FP8E4M3 | DType::FP8E5M2);

        let device = scores.device();
        let device_index = device.id();
        let module = kernels::get_or_load_module(self.context(), device_index, ALIBI_MODULE)?;
        let func = kernels::get_kernel_function(&module, kernel_name)?;

        let total = (batch_size * num_heads * seq_len_q * seq_len_k) as u32;
        let block_size = 256u32;
        let grid_size = total.div_ceil(block_size);

        let cfg = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let s_ptr = scores.ptr();
        let b_i32 = batch_size as i32;
        let nh_i32 = num_heads as i32;
        let sq_i32 = seq_len_q as i32;
        let sk_i32 = seq_len_k as i32;
        // The FP8 kernels decode/encode `scores` through `score_scale`/`out_scale`
        // factors (see `alibi_add_bias_fp8_e4m3`/`_e5m2` in alibi.cu). `scores`
        // is a plain `Tensor`, which carries no scale metadata (unlike the KV
        // cache quant path, where a separate scale tensor travels with the
        // data) and this trait's signature takes no scale argument, so both
        // factors are fixed at 1.0 — the same "unscaled" convention numr's
        // `TypeConversionOps::cast` uses for F32<->FP8 conversion.
        let unit_scale = 1.0f32;

        unsafe {
            let mut builder = self.stream().launch_builder(&func);
            builder.arg(&s_ptr);
            builder.arg(&b_i32);
            builder.arg(&nh_i32);
            builder.arg(&sq_i32);
            builder.arg(&sk_i32);
            if is_fp8 {
                builder.arg(&unit_scale);
                builder.arg(&unit_scale);
            }
            builder.launch(cfg).map_err(|e| Error::KernelError {
                reason: format!("ALiBi kernel failed: {e:?}"),
            })?;
        }

        Ok(())
    }

    fn alibi_add_bias_causal(
        &self,
        scores: &Tensor<CudaRuntime>,
        batch_size: usize,
        num_heads: usize,
        seq_len_q: usize,
        seq_len_k: usize,
        position: usize,
    ) -> Result<()> {
        check_alibi_scores(scores, [batch_size, num_heads, seq_len_q, seq_len_k])?;
        // No `alibi_add_bias_causal_fp8_*` kernel exists in alibi.cu, so FP8
        // falls into the `_` arm below and errors naming the dtype instead of
        // silently running a wrong kernel.
        let dtype = scores.dtype();
        let kernel_name = match dtype {
            DType::F32 => "alibi_add_bias_causal_fp32",
            DType::F16 => "alibi_add_bias_causal_fp16",
            DType::BF16 => "alibi_add_bias_causal_bf16",
            _ => {
                return Err(Error::KernelError {
                    reason: format!("ALiBi causal: unsupported dtype {dtype:?}"),
                });
            }
        };

        let device = scores.device();
        let device_index = device.id();
        let module = kernels::get_or_load_module(self.context(), device_index, ALIBI_MODULE)?;
        let func = kernels::get_kernel_function(&module, kernel_name)?;

        let total = (batch_size * num_heads * seq_len_q * seq_len_k) as u32;
        let block_size = 256u32;
        let grid_size = total.div_ceil(block_size);

        let cfg = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let s_ptr = scores.ptr();
        let b_i32 = batch_size as i32;
        let nh_i32 = num_heads as i32;
        let sq_i32 = seq_len_q as i32;
        let sk_i32 = seq_len_k as i32;
        let pos_i32 = position as i32;

        unsafe {
            let mut builder = self.stream().launch_builder(&func);
            builder.arg(&s_ptr);
            builder.arg(&b_i32);
            builder.arg(&nh_i32);
            builder.arg(&sq_i32);
            builder.arg(&sk_i32);
            builder.arg(&pos_i32);
            builder.launch(cfg).map_err(|e| Error::KernelError {
                reason: format!("ALiBi causal kernel failed: {e:?}"),
            })?;
        }

        Ok(())
    }

    fn alibi_attention_bwd(
        &self,
        grad_output: &Tensor<CudaRuntime>,
        probs: &Tensor<CudaRuntime>,
        q: &Tensor<CudaRuntime>,
        k: &Tensor<CudaRuntime>,
        v: &Tensor<CudaRuntime>,
        batch_size: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(
        Tensor<CudaRuntime>,
        Tensor<CudaRuntime>,
        Tensor<CudaRuntime>,
    )> {
        super::alibi_bwd::alibi_attention_bwd_impl(
            self,
            grad_output,
            probs,
            q,
            k,
            v,
            batch_size,
            num_heads,
            head_dim,
            scale,
        )
    }
}
