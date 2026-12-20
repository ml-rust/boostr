//! Shared helpers for CUDA quantized matmul operations.

use crate::error::{Error, Result};
use crate::quant::{KernelContract, QuantFormat, QuantTensor};
use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::LaunchConfig;
use numr::dtype::DType;
use numr::runtime::Device;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

use super::super::kernels::{self, QUANT_ACT_MODULE};

/// The contract every CUDA block-format matmul kernel satisfies.
///
/// The dp4a GEMV and the MMA families quantize the activation to Q8_1
/// groups of 32 along K and accumulate on integers, as `ggml-cuda` does;
/// the dequantize-then-matmul fallback reads it as f32. A TCF weight
/// declaring anything more specific is refused at entry.
pub(super) const BLOCK_CONTRACT: KernelContract =
    KernelContract::ggml_reference("cuda ggml block matmul");

/// Route `M = 1` Q4_K, Q5_K, Q6_K, and Q8_0 decode directly to the `mwr` GEMV
/// kernel (and fused SwiGLU) when `k` aligns to the format's block size
/// (256 for K-quants, 32 for Q8_0). Avoids MMQ `gemv1` split-K fixup launches
/// and shared-memory staging during decode.
#[inline]
pub(super) fn prefer_mwr_gemv1(m: usize, format: QuantFormat, k: usize) -> bool {
    m == 1
        && match format {
            QuantFormat::Q4K | QuantFormat::Q5K | QuantFormat::Q6K => k.is_multiple_of(256),
            QuantFormat::Q8_0 => k.is_multiple_of(32),
            _ => false,
        }
}

/// Batch equivalent of [`prefer_mwr_gemv1`]: true when `m == 1`, `weights` is
/// non-empty, and every weight passes [`prefer_mwr_gemv1`].
#[inline]
pub(super) fn prefer_mwr_gemv1_batch(
    m: usize,
    weights: &[&QuantTensor<CudaRuntime>],
    k: usize,
) -> bool {
    prefer_mwr_gemv1_formats(m, weights.iter().map(|w| w.format()), k)
}

#[inline]
fn prefer_mwr_gemv1_formats(
    m: usize,
    mut formats: impl ExactSizeIterator<Item = QuantFormat>,
    k: usize,
) -> bool {
    m == 1 && formats.len() > 0 && formats.all(|f| prefer_mwr_gemv1(m, f, k))
}

/// Validate input is F32 and extract (M, K).
pub(super) fn validate_input_cuda(input: &Tensor<CudaRuntime>) -> Result<(usize, usize)> {
    if input.dtype() != DType::F32 {
        return Err(Error::QuantError {
            reason: format!("input must be F32, got {:?}", input.dtype()),
        });
    }
    let shape = input.shape();
    if shape.len() < 2 {
        return Err(Error::QuantError {
            reason: format!("input must be at least 2D, got {:?}", shape),
        });
    }
    let k = shape[shape.len() - 1];
    let m: usize = shape.iter().product::<usize>() / k;
    Ok((m, k))
}

/// Quantize F32 activation to Q8_1 format on GPU.
/// Returns a raw byte tensor of shape [m * num_blocks * 36] containing Q8_1 blocks.
///
/// Visible across `quant::cuda` rather than to this module alone: the TCF dp4a
/// GEMV in `quant::cuda::tcf` reads the same records, and a second producer
/// would let the two codecs' activations drift apart.
pub(in crate::quant::cuda) fn quantize_activation_q8_1(
    client: &CudaClient,
    activation: &Tensor<CudaRuntime>,
    m: usize,
    k: usize,
) -> Result<Tensor<CudaRuntime>> {
    let device_index = activation.device().id();
    let num_blocks = k / 32;
    let q8_bytes = m * num_blocks * 36;

    // Allocate Q8_1 buffer as U8 tensor
    let q8_buf = Tensor::<CudaRuntime>::empty(&[q8_bytes], DType::U8, activation.device())?;

    let module = kernels::get_or_load_module(client.context(), device_index, QUANT_ACT_MODULE)?;
    let func = kernels::get_kernel_function(&module, "quantize_f32_q8_1")?;

    let act_ptr = activation.ptr();
    let q8_ptr = q8_buf.ptr();
    let m_u32 = m as u32;
    let k_u32 = k as u32;

    // Grid: (num_blocks, M, 1), Block: (32, 1, 1) — one warp per Q8_1 block
    let cfg = LaunchConfig {
        grid_dim: (num_blocks as u32, m_u32, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };

    unsafe {
        let mut builder = client.stream().launch_builder(&func);
        builder.arg(&act_ptr);
        builder.arg(&q8_ptr);
        builder.arg(&m_u32);
        builder.arg(&k_u32);
        builder.launch(cfg).map_err(|e| Error::QuantError {
            reason: format!("CUDA quantize_f32_q8_1 kernel launch failed: {:?}", e),
        })?;
    }

    Ok(q8_buf)
}

/// Warps per launch block of `quantize_f32_q8_1_mmq`. Must match
/// `QACT_MMQ_WARPS` in `kernels/quant_act.cu`.
const QACT_MMQ_WARPS: usize = 4;

/// Quantize F32 activation into the repacked Q8_1 layout the feature-major MMQ
/// kernels read.
///
/// A record holds 128 k-values of one token — four header words, each a `half`
/// block scale in bits 0..15 and that block's int16 quant sum in bits 16..31,
/// then 128 int8 — and records are indexed k-group-major, token-minor, so the
/// `mmq_x` records a token tile needs are contiguous and the kernel stages them
/// with a flat copy. Padded token slots and padded k-blocks are zeroed by the kernel.
///
/// Distinct from [`quantize_activation_q8_1`], which stays the producer for the
/// dp4a, `quant_mmq_q8_0_q8_1_mma`, and K-quant kernels. Returns the buffer and
/// its token stride.
///
/// Format-neutral: every MMQ path quantizes activations to Q8_1, so a future
/// format (Q4_K, Q6_K) reuses this producer rather than adding its own.
///
/// Public so a test can hold the Hadamard-fused producer
/// (`rotated::fwht_quantize_activation_q8_1_mmq`) to this record byte for
/// byte.
pub fn quantize_activation_q8_1_mmq(
    client: &CudaClient,
    activation: &Tensor<CudaRuntime>,
    m: usize,
    k: usize,
    mmq_x: usize,
) -> Result<(Tensor<CudaRuntime>, u32)> {
    let device_index = activation.device().id();
    // Rounding the token count up to the tile makes the last tile's flat copy
    // land inside the buffer without a bounds test in the kernel.
    let ntok = m.div_ceil(mmq_x) * mmq_x;
    let kgroups = k.div_ceil(128);
    let bytes = kgroups * ntok * 144;

    let buf = Tensor::<CudaRuntime>::empty(&[bytes], DType::U8, activation.device())?;

    let module = kernels::get_or_load_module(client.context(), device_index, QUANT_ACT_MODULE)?;
    let func = kernels::get_kernel_function(&module, "quantize_f32_q8_1_mmq")?;

    let act_ptr = activation.ptr();
    let out_ptr = buf.ptr();
    let m_u32 = m as u32;
    let k_u32 = k as u32;
    let ntok_u32 = ntok as u32;

    // One warp per 32-value block, `QACT_MMQ_WARPS` warps per launch block,
    // one grid row per token slot. The kernel guards the tail bundle, so the
    // grid rounds up.
    let blocks_per_row = (kgroups * 4).div_ceil(QACT_MMQ_WARPS);
    let cfg = LaunchConfig {
        grid_dim: (blocks_per_row as u32, ntok_u32, 1),
        block_dim: ((32 * QACT_MMQ_WARPS) as u32, 1, 1),
        shared_mem_bytes: 0,
    };

    unsafe {
        let mut builder = client.stream().launch_builder(&func);
        builder.arg(&act_ptr);
        builder.arg(&out_ptr);
        builder.arg(&m_u32);
        builder.arg(&k_u32);
        builder.arg(&ntok_u32);
        builder.launch(cfg).map_err(|e| Error::QuantError {
            reason: format!("CUDA quantize_f32_q8_1_mmq kernel launch failed: {:?}", e),
        })?;
    }

    Ok((buf, ntok_u32))
}

#[cfg(test)]
mod tests {
    use super::{prefer_mwr_gemv1, prefer_mwr_gemv1_formats};
    use crate::quant::QuantFormat;

    #[test]
    fn prefer_mwr_gemv1_eligible_formats() {
        for fmt in [QuantFormat::Q4K, QuantFormat::Q5K, QuantFormat::Q6K] {
            assert!(prefer_mwr_gemv1(1, fmt, 256));
            assert!(prefer_mwr_gemv1(1, fmt, 4096));
            assert!(!prefer_mwr_gemv1(1, fmt, 32));
            assert!(!prefer_mwr_gemv1(1, fmt, 288));
            assert!(!prefer_mwr_gemv1(2, fmt, 256));
        }

        assert!(prefer_mwr_gemv1(1, QuantFormat::Q8_0, 32));
        assert!(prefer_mwr_gemv1(1, QuantFormat::Q8_0, 256));
        assert!(!prefer_mwr_gemv1(1, QuantFormat::Q8_0, 16));
        assert!(!prefer_mwr_gemv1(2, QuantFormat::Q8_0, 32));
    }

    #[test]
    fn prefer_mwr_gemv1_rejects_unsupported_formats() {
        for fmt in [
            QuantFormat::Q4_0,
            QuantFormat::Q5_0,
            QuantFormat::Q2K,
            QuantFormat::Q3K,
            QuantFormat::IQ4XS,
            QuantFormat::PTQ1_0,
        ] {
            assert!(!prefer_mwr_gemv1(1, fmt, 256));
        }
    }

    #[test]
    fn prefer_mwr_gemv1_batch_mixed_and_edge_cases() {
        let empty: [QuantFormat; 0] = [];
        assert!(!prefer_mwr_gemv1_formats(1, empty.iter().copied(), 256));

        let mixed = [
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::Q6K,
            QuantFormat::Q8_0,
        ];
        assert!(prefer_mwr_gemv1_formats(1, mixed.iter().copied(), 256));
        assert!(!prefer_mwr_gemv1_formats(1, mixed.iter().copied(), 32));
        assert!(!prefer_mwr_gemv1_formats(2, mixed.iter().copied(), 256));

        let q8_only = [QuantFormat::Q8_0, QuantFormat::Q8_0];
        assert!(prefer_mwr_gemv1_formats(1, q8_only.iter().copied(), 32));

        let with_unsupported = [QuantFormat::Q4K, QuantFormat::Q4_0];
        assert!(!prefer_mwr_gemv1_formats(
            1,
            with_unsupported.iter().copied(),
            256
        ));
    }
}
