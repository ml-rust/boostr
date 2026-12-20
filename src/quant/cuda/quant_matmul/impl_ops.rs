//! impl `QuantMatmulOps<CudaRuntime>` for CudaClient

use crate::error::{Error, Result};
use crate::quant::traits::{QuantMatmulOps, Rotation};
use crate::quant::{QuantFormat, QuantTensor};
use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::LaunchConfig;
use numr::dtype::DType;
use numr::ops::ActivationOps;
use numr::runtime::Device;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

use super::super::int4_gemm as int4_dispatch;
use super::super::kernels::{
    self, GEMV_Q2_K_MODULE, GEMV_Q3_K_MODULE, GEMV_Q5_K_MODULE, QUANT_GEMV_MODULE,
};
use super::batched_gemv::quant_matmul_batch_impl;
use super::fallback::{quant_matmul_via_dequant, quant_swiglu_via_dequant};
use super::format_dispatch::{dispatch_gemv, dispatch_matmul, feat_major_format, gemv_max_m};
use super::helpers::{
    BLOCK_CONTRACT, prefer_q4k_mwr_gemv1, quantize_activation_q8_1, validate_input_cuda,
};
use super::mmq_feat_major;
use super::rotated::quant_matmul_batch_rotated_impl;

impl QuantMatmulOps<CudaRuntime> for CudaClient {
    fn int4_gemm(
        &self,
        input: &Tensor<CudaRuntime>,
        qweight: &Tensor<CudaRuntime>,
        scales: &Tensor<CudaRuntime>,
        zeros: &Tensor<CudaRuntime>,
        group_size: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        let (m, k) = validate_input_cuda(input)?;
        let n = qweight.shape()[1] * 8;
        let act_contig = input.contiguous()?;

        let mut out_shape = input.shape()[..input.shape().len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::launch_int4_gemm(
            self,
            &act_contig,
            qweight,
            scales,
            zeros,
            &output,
            m as u32,
            k as u32,
            n as u32,
            group_size as u32,
        )?;
        Ok(output)
    }

    fn int4_gemm_gptq(
        &self,
        input: &Tensor<CudaRuntime>,
        qweight: &Tensor<CudaRuntime>,
        qzeros: &Tensor<CudaRuntime>,
        scales: &Tensor<CudaRuntime>,
        g_idx: &Tensor<CudaRuntime>,
    ) -> Result<Tensor<CudaRuntime>> {
        let (m, k) = validate_input_cuda(input)?;
        let n = qweight.shape()[1];
        let act_contig = input.contiguous()?;

        let mut out_shape = input.shape()[..input.shape().len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::launch_int4_gemm_gptq(
            self,
            &act_contig,
            qweight,
            qzeros,
            scales,
            g_idx,
            &output,
            m as u32,
            k as u32,
            n as u32,
        )?;
        Ok(output)
    }

    fn marlin_gemm(
        &self,
        input: &Tensor<CudaRuntime>,
        weight: &Tensor<CudaRuntime>,
        scales: &Tensor<CudaRuntime>,
        zeros: &Tensor<CudaRuntime>,
        group_size: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        let (m, k) = validate_input_cuda(input)?;
        let n = weight.shape()[1];
        let act_contig = input.contiguous()?;

        let mut out_shape = input.shape()[..input.shape().len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::launch_marlin_gemm(
            self,
            &act_contig,
            weight,
            scales,
            zeros,
            &output,
            m as u32,
            k as u32,
            n as u32,
            group_size as u32,
        )?;
        Ok(output)
    }

    fn quant_matmul(
        &self,
        activation: &Tensor<CudaRuntime>,
        weight: &QuantTensor<CudaRuntime>,
    ) -> Result<Tensor<CudaRuntime>> {
        // Section 9: the weight's declared contract gates the kernel before
        // any shape check, so a refusal names the contract and not a shape.
        weight.check_activation_contract(&BLOCK_CONTRACT)?;

        if activation.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!(
                    "quant_matmul activation must be F32, got {:?}",
                    activation.dtype()
                ),
            });
        }

        let w_shape = weight.shape();
        if w_shape.len() != 2 {
            return Err(Error::QuantError {
                reason: format!("quant_matmul weight must be 2D [N, K], got {:?}", w_shape),
            });
        }
        let n = w_shape[0];
        let k = w_shape[1];

        let a_shape = activation.shape();
        if a_shape.is_empty() {
            return Err(Error::QuantError {
                reason: "quant_matmul activation must be at least 1D".into(),
            });
        }
        let a_k = a_shape[a_shape.len() - 1];
        if a_k != k {
            return Err(Error::QuantError {
                reason: format!(
                    "quant_matmul dimension mismatch: activation K={}, weight K={}",
                    a_k, k
                ),
            });
        }

        let m = a_shape.iter().product::<usize>() / k;
        let act_contig = activation.contiguous()?;

        let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, activation.device())?;
        let output_ptr = output.ptr();

        // Every M of a weight with a feature-major MMQ kernel takes it: the
        // tiling follows M, the float sequence each output element receives
        // does not, so a row's result is the same bits at every batch size.
        // The GEMV/GEMM crossover below is only for the formats and devices
        // without one.
        let format = weight.format();
        let device_index = activation.device().id();
        // M = 1 Q4_K decode skips MMQ to avoid its `gemv1` split-K fixup and
        // 19 KB shared-memory staging, falling through to `dispatch_gemv`
        // (`quant_gemv_q4_k_q8_1_mwr`).
        if !prefer_q4k_mwr_gemv1(m, format, k)
            && let Some(fm) = feat_major_format(format, k, device_index)
            && mmq_feat_major::dispatch(
                fm,
                self,
                &act_contig,
                weight,
                output_ptr,
                m,
                k,
                n,
                mmq_feat_major::FeatTile::Auto,
                mmq_feat_major::Schedule::Auto,
            )?
            .is_some()
        {
            return Ok(output);
        }
        if m <= gemv_max_m(format, device_index) {
            match dispatch_gemv(self, &act_contig, weight, output_ptr, m, k, n)? {
                Some(()) => {}
                None => return quant_matmul_via_dequant(self, activation, weight),
            }
        } else {
            match dispatch_matmul(self, &act_contig, weight, output_ptr, m, k, n)? {
                Some(()) => {}
                None => return quant_matmul_via_dequant(self, activation, weight),
            }
        }

        Ok(output)
    }

    fn quant_matmul_batch(
        &self,
        activation: &Tensor<CudaRuntime>,
        weights: &[&QuantTensor<CudaRuntime>],
    ) -> Result<Vec<Tensor<CudaRuntime>>> {
        quant_matmul_batch_impl(self, activation, weights)
    }

    fn quant_matmul_batch_rotated(
        &self,
        activation: &Tensor<CudaRuntime>,
        rotation: &Rotation<'_, CudaRuntime>,
        weights: &[&QuantTensor<CudaRuntime>],
    ) -> Result<Vec<Tensor<CudaRuntime>>> {
        quant_matmul_batch_rotated_impl(self, activation, rotation, weights)
    }

    fn quant_swiglu(
        &self,
        activation: &Tensor<CudaRuntime>,
        gate_weight: &QuantTensor<CudaRuntime>,
        up_weight: &QuantTensor<CudaRuntime>,
    ) -> Result<Tensor<CudaRuntime>> {
        gate_weight.check_activation_contract(&BLOCK_CONTRACT)?;
        up_weight.check_activation_contract(&BLOCK_CONTRACT)?;
        let (m, k) = validate_input_cuda(activation)?;
        let n = gate_weight.shape()[0];
        let device_index = activation.device().id();

        if up_weight.shape()[0] != n || up_weight.shape()[1] != k {
            return Err(Error::QuantError {
                reason: format!(
                    "gate_weight shape {:?} vs up_weight shape {:?}",
                    gate_weight.shape(),
                    up_weight.shape()
                ),
            });
        }
        let gate_format = gate_weight.format();
        let up_format = up_weight.format();
        if gate_format != up_format {
            return Err(Error::QuantError {
                reason: format!("gate format {gate_format:?} != up format {up_format:?}"),
            });
        }

        let act_contig = activation.contiguous()?;
        let a_shape = activation.shape();
        let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, activation.device())?;
        let output_ptr = output.ptr();
        let m_u32 = m as u32;
        let k_u32 = k as u32;
        let n_u32 = n as u32;

        // The two projections run as one batched MMQ call over a shared
        // activation record wherever the format has a feature-major kernel:
        // the same bits per row at every M as `quant_matmul` gives, and
        // `silu_mul` sums gate and up in one fixed order. The fused dp4a
        // kernel below re-reads both weights once per token and is kept only
        // for the formats and devices without that kernel.
        // M = 1 Q4_K decode skips the batched MMQ + `silu_mul` path to avoid
        // split-K fixup and 19 KB shared-memory staging, hitting
        // `fused_swiglu_q4k_q8_1_mwr` directly (1 Q8_1 quant, 1 launch, no
        // intermediate gate/up tensors).
        if !(prefer_q4k_mwr_gemv1(m, gate_format, k) && up_format == QuantFormat::Q4K)
            && feat_major_format(gate_format, k, device_index).is_some()
        {
            let mut outputs = self.quant_matmul_batch(activation, &[gate_weight, up_weight])?;
            let up = outputs.pop().ok_or_else(|| Error::QuantError {
                reason: "quant_swiglu: batched matmul returned no up projection".into(),
            })?;
            let gate = outputs.pop().ok_or_else(|| Error::QuantError {
                reason: "quant_swiglu: batched matmul returned no gate projection".into(),
            })?;
            return self.silu_mul(&gate, &up).map_err(Error::Numr);
        }

        // Use fused kernel for GEMV path (decode + short prefill)
        let use_fused = m <= 64
            && matches!(
                gate_format,
                QuantFormat::Q4K
                    | QuantFormat::Q6K
                    | QuantFormat::Q8_0
                    | QuantFormat::Q5K
                    | QuantFormat::Q3K
                    | QuantFormat::Q2K
            )
            && k % 32 == 0;

        if use_fused {
            let q8_buf = quantize_activation_q8_1(self, &act_contig, m, k)?;
            let q8_ptr = q8_buf.ptr();
            let gate_ptr = gate_weight.storage().ptr();
            let up_ptr = up_weight.storage().ptr();

            let (kernel_name, module_name) = match gate_format {
                QuantFormat::Q4K => ("fused_swiglu_q4k_q8_1_mwr", QUANT_GEMV_MODULE),
                QuantFormat::Q6K => ("fused_swiglu_q6k_q8_1_mwr", QUANT_GEMV_MODULE),
                QuantFormat::Q8_0 => ("fused_swiglu_q8_0_q8_1_mwr", QUANT_GEMV_MODULE),
                QuantFormat::Q5K => ("fused_swiglu_q5k_q8_1_mwr", GEMV_Q5_K_MODULE),
                QuantFormat::Q3K => ("fused_swiglu_q3k_q8_1_mwr", GEMV_Q3_K_MODULE),
                QuantFormat::Q2K => ("fused_swiglu_q2k_q8_1_mwr", GEMV_Q2_K_MODULE),
                _ => unreachable!(),
            };

            // Q4_K uses 4 warps × 1 gate+up pair/warp (4 cols/block);
            // other formats use 1 col/block, 4 warps cooperating on K.
            let grid_x = match gate_format {
                QuantFormat::Q4K => n_u32.div_ceil(4),
                _ => n_u32,
            };
            let cfg = LaunchConfig {
                grid_dim: (grid_x, m_u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };

            let module = kernels::get_or_load_module(self.context(), device_index, module_name)?;
            let func = kernels::get_kernel_function(&module, kernel_name)?;

            unsafe {
                let mut builder = self.stream().launch_builder(&func);
                builder.arg(&q8_ptr);
                builder.arg(&gate_ptr);
                builder.arg(&up_ptr);
                builder.arg(&output_ptr);
                builder.arg(&m_u32);
                builder.arg(&k_u32);
                builder.arg(&n_u32);
                builder.launch(cfg).map_err(|e| Error::QuantError {
                    reason: format!("CUDA {} launch failed: {:?}", kernel_name, e),
                })?;
            }

            Ok(output)
        } else if m <= 64 {
            // Generic fused SwiGLU: gate+up matmul + silu in one kernel
            quant_swiglu_via_dequant(self, &act_contig, gate_weight, up_weight, &output, m, k, n)
                .map(|_| output)
        } else {
            // Large batch: separate matmuls + fused silu_mul
            let gate = self.quant_matmul(activation, gate_weight)?;
            let up = self.quant_matmul(activation, up_weight)?;
            self.silu_mul(&gate, &up).map_err(Error::Numr)
        }
    }
}
