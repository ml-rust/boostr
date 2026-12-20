//! Batched paths for `quant_matmul_batch`: one activation, several weights.
//!
//! Quantizes the shared activation once, then reuses it across every weight
//! in the batch instead of re-quantizing per weight: the feature-major MMQ
//! record when every weight has such a kernel, at every M, so a row's bits
//! never depend on the batch; the dp4a GEMV record on the devices and
//! formats without one. A projection trio (q, k, v) or pair (gate, up) then
//! costs one activation pass, not one per weight.

use crate::error::{Error, Result};
use crate::quant::traits::QuantMatmulOps;
use crate::quant::{QuantFormat, QuantTensor};
use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::LaunchConfig;
use numr::dtype::DType;
use numr::runtime::Device;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

use super::super::kernels::{
    self, GEMV_Q2_K_MODULE, GEMV_Q3_K_MODULE, GEMV_Q5_K_MODULE, QUANT_GEMV_MODULE,
};
use super::format_dispatch::{feat_major_format, gemv_max_m};
use super::helpers::{BLOCK_CONTRACT, prefer_mwr_gemv1_batch, quantize_activation_q8_1};
use super::mmq_feat_major;

/// Batched quantized matmul: the feature-major MMQ kernels over one shared
/// activation record when every weight has one, else dp4a GEMV when every
/// weight is in its GEMV regime, else `quant_matmul` per weight.
pub(super) fn quant_matmul_batch_impl(
    client: &CudaClient,
    activation: &Tensor<CudaRuntime>,
    weights: &[&QuantTensor<CudaRuntime>],
) -> Result<Vec<Tensor<CudaRuntime>>> {
    if weights.is_empty() {
        return Ok(vec![]);
    }
    for weight in weights {
        weight.check_activation_contract(&BLOCK_CONTRACT)?;
    }

    if activation.dtype() != DType::F32 {
        return Err(Error::QuantError {
            reason: format!(
                "quant_matmul_batch activation must be F32, got {:?}",
                activation.dtype()
            ),
        });
    }

    let a_shape = activation.shape();
    if a_shape.is_empty() {
        return Err(Error::QuantError {
            reason: "quant_matmul_batch activation must be at least 1D".into(),
        });
    }
    let k = a_shape[a_shape.len() - 1];
    let m = a_shape.iter().product::<usize>() / k;
    let act_contig = activation.contiguous()?;

    // Check if all weights support dp4a (Q4_K, Q6_K, Q8_0, Q5_K, Q3_K, Q2_K)
    let all_dp4a = weights.iter().all(|w| {
        matches!(
            w.format(),
            QuantFormat::Q4K
                | QuantFormat::Q6K
                | QuantFormat::Q8_0
                | QuantFormat::Q5K
                | QuantFormat::Q3K
                | QuantFormat::Q2K
        )
    });
    let device_index = activation.device().id();
    // Skip MMQ for M = 1 Q4_K/Q5_K/Q6_K/Q8_0 decode (including mixed-format
    // batches) to avoid split-K fixup and shared-memory staging; the dp4a loop
    // below shares one Q8_1 activation quant across all weights and runs the
    // `*_mwr` kernels directly.
    if !prefer_mwr_gemv1_batch(m, weights, k)
        && let Some(outputs) = mmq_batch(client, activation, &act_contig, weights, m, k)?
    {
        return Ok(outputs);
    }
    // The batch takes the GEMV kernels only where the single-weight dispatch
    // would: past a format's crossover the MMQ kernels win, and a batch is
    // no reason to hand it a slower kernel.
    let all_gemv_regime = weights
        .iter()
        .all(|w| m <= gemv_max_m(w.format(), device_index));
    let use_dp4a = all_dp4a && all_gemv_regime && m <= 4 && k.is_multiple_of(32);

    if use_dp4a {
        // Quantize activation to Q8_1 ONCE, reuse for all weights
        let q8_buf = quantize_activation_q8_1(client, &act_contig, m, k)?;
        let q8_ptr = q8_buf.ptr();

        let m_u32 = m as u32;
        let k_u32 = k as u32;

        // Pre-load modules for all formats that might appear
        let module_main =
            kernels::get_or_load_module(client.context(), device_index, QUANT_GEMV_MODULE)?;
        let q4k_kernel = if m == 1 {
            "quant_gemv_q4_k_q8_1_mwr_r2"
        } else {
            "quant_gemv_q4_k_q8_1_mwr"
        };
        let q6k_kernel = if m == 1 {
            "quant_gemv_q6_k_q8_1_mwr_r2"
        } else {
            "quant_gemv_q6_k_q8_1_mwr"
        };
        let func_q4k = kernels::get_kernel_function(&module_main, q4k_kernel)?;
        let func_q6k = kernels::get_kernel_function(&module_main, q6k_kernel)?;
        let q8_0_kernel = if m == 1 {
            "quant_gemv_q8_0_q8_1_mwr_r4"
        } else {
            "quant_gemv_q8_0_q8_1_mwr"
        };
        let func_q8_0 = kernels::get_kernel_function(&module_main, q8_0_kernel)?;

        // Lazily load per-format modules only if needed
        let has_q5k = weights.iter().any(|w| w.format() == QuantFormat::Q5K);
        let has_q3k = weights.iter().any(|w| w.format() == QuantFormat::Q3K);
        let has_q2k = weights.iter().any(|w| w.format() == QuantFormat::Q2K);

        let func_q5k = if has_q5k {
            let mod_q5k =
                kernels::get_or_load_module(client.context(), device_index, GEMV_Q5_K_MODULE)?;
            let q5k_kernel = if m == 1 {
                "quant_gemv_q5_k_q8_1_mwr_r2"
            } else {
                "quant_gemv_q5_k_q8_1_mwr"
            };
            Some(kernels::get_kernel_function(&mod_q5k, q5k_kernel)?)
        } else {
            None
        };
        let func_q3k = if has_q3k {
            let m = kernels::get_or_load_module(client.context(), device_index, GEMV_Q3_K_MODULE)?;
            Some(kernels::get_kernel_function(
                &m,
                "quant_gemv_q3_k_q8_1_mwr",
            )?)
        } else {
            None
        };
        let func_q2k = if has_q2k {
            let m = kernels::get_or_load_module(client.context(), device_index, GEMV_Q2_K_MODULE)?;
            Some(kernels::get_kernel_function(
                &m,
                "quant_gemv_q2_k_q8_1_mwr",
            )?)
        } else {
            None
        };

        let mut results = Vec::with_capacity(weights.len());
        for w in weights {
            let w_shape = w.shape();
            if w_shape.len() != 2 || w_shape[1] != k {
                return Err(Error::QuantError {
                    reason: format!(
                        "quant_matmul_batch weight shape mismatch: {:?}, expected [N, {}]",
                        w_shape, k
                    ),
                });
            }
            let n = w_shape[0];
            let n_u32 = n as u32;

            let func = match w.format() {
                QuantFormat::Q4K => &func_q4k,
                QuantFormat::Q6K => &func_q6k,
                QuantFormat::Q8_0 => &func_q8_0,
                QuantFormat::Q5K => func_q5k.as_ref().ok_or_else(|| Error::QuantError {
                    reason: "Q5K GEMV module failed to load".into(),
                })?,
                QuantFormat::Q3K => func_q3k.as_ref().ok_or_else(|| Error::QuantError {
                    reason: "Q3K GEMV module failed to load".into(),
                })?,
                QuantFormat::Q2K => func_q2k.as_ref().ok_or_else(|| Error::QuantError {
                    reason: "Q2K GEMV module failed to load".into(),
                })?,
                _ => unreachable!(),
            };

            let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
            out_shape.push(n);
            let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, activation.device())?;
            let output_ptr = output.ptr();
            let weight_ptr = w.storage().ptr();

            // MWR: 128 threads (4 warps); at M = 1, Q8_0 uses `_r4` (4 output
            // columns per block) and Q4_K/Q5_K/Q6_K use `_r2` (2 output columns
            // per block).
            let rows_per_block: u32 = if m == 1 {
                match w.format() {
                    QuantFormat::Q8_0 => 4,
                    QuantFormat::Q4K | QuantFormat::Q5K | QuantFormat::Q6K => 2,
                    _ => 1,
                }
            } else {
                1
            };
            let cfg = LaunchConfig {
                grid_dim: (n_u32.div_ceil(rows_per_block), m_u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };

            unsafe {
                let mut builder = client.stream().launch_builder(func);
                builder.arg(&q8_ptr);
                builder.arg(&weight_ptr);
                builder.arg(&output_ptr);
                builder.arg(&m_u32);
                builder.arg(&k_u32);
                builder.arg(&n_u32);
                builder.launch(cfg).map_err(|e| Error::QuantError {
                    reason: format!("CUDA dp4a mr batch launch failed: {:?}", e),
                })?;
            }

            results.push(output);
        }
        Ok(results)
    } else {
        // Fallback: call quant_matmul individually
        weights
            .iter()
            .map(|w| client.quant_matmul(activation, w))
            .collect()
    }
}

/// The feature-major MMQ kernels over ONE activation record shared by every
/// weight. `Ok(None)` when some weight has no such kernel at this `k` on
/// this device, or no variant fits it; the caller then runs each weight on
/// its own.
fn mmq_batch(
    client: &CudaClient,
    activation: &Tensor<CudaRuntime>,
    act_contig: &Tensor<CudaRuntime>,
    weights: &[&QuantTensor<CudaRuntime>],
    m: usize,
    k: usize,
) -> Result<Option<Vec<Tensor<CudaRuntime>>>> {
    let Some(formats) = mmq_plan(weights, m, k, activation.device().id())? else {
        return Ok(None);
    };
    let (q8_buf, ntok) =
        mmq_feat_major::quantize_shared_activation(client, act_contig, &formats, m, k)?;
    mmq_run(
        client,
        activation,
        weights,
        &formats,
        q8_buf.ptr(),
        ntok,
        m,
        k,
    )
    .map(Some)
}

/// The feature-major format of every weight, or `None` when some weight
/// has no such kernel at this `k` on this device or no variant fits `m`.
///
/// Every weight is checked before anything is quantized or launched, so a
/// batch never runs half on one path and half on another.
pub(super) fn mmq_plan(
    weights: &[&QuantTensor<CudaRuntime>],
    m: usize,
    k: usize,
    device_index: usize,
) -> Result<Option<Vec<&'static mmq_feat_major::FeatMajorFormat>>> {
    let mut formats = Vec::with_capacity(weights.len());
    for w in weights {
        let w_shape = w.shape();
        if w_shape.len() != 2 || w_shape[1] != k {
            return Err(Error::QuantError {
                reason: format!(
                    "quant_matmul_batch weight shape mismatch: {:?}, expected [N, {}]",
                    w_shape, k
                ),
            });
        }
        let Some(fm) = feat_major_format(w.format(), k, device_index) else {
            return Ok(None);
        };
        if !mmq_feat_major::variant_fits(fm, m, device_index) {
            return Ok(None);
        }
        formats.push(fm);
    }
    Ok(Some(formats))
}

/// Every weight of a [`mmq_plan`] over the activation record at `q8_ptr`
/// with token stride `ntok`; one output per weight, in order.
#[allow(clippy::too_many_arguments)]
pub(super) fn mmq_run(
    client: &CudaClient,
    activation: &Tensor<CudaRuntime>,
    weights: &[&QuantTensor<CudaRuntime>],
    formats: &[&'static mmq_feat_major::FeatMajorFormat],
    q8_ptr: u64,
    ntok: u32,
    m: usize,
    k: usize,
) -> Result<Vec<Tensor<CudaRuntime>>> {
    let device = activation.device();
    let a_shape = activation.shape();
    let mut results = Vec::with_capacity(weights.len());
    for (w, fm) in weights.iter().zip(formats) {
        let n = w.shape()[0];
        let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<CudaRuntime>::empty(&out_shape, DType::F32, device)?;
        let launched = mmq_feat_major::dispatch_quantized(
            fm,
            client,
            device,
            q8_ptr,
            ntok,
            w,
            output.ptr(),
            m,
            k,
            n,
            mmq_feat_major::FeatTile::Auto,
            mmq_feat_major::Schedule::Auto,
        )?;
        if launched.is_none() {
            return Err(Error::QuantError {
                reason: "MMQ batch: a variant that fit at planning time did not launch".into(),
            });
        }
        results.push(output);
    }
    Ok(results)
}
