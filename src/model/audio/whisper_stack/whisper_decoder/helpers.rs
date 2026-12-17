//! Shared loading and attention helpers for the Whisper decoder.

use crate::error::{Error, Result};
use crate::nn::{LayerNorm, MaybeQuantLinear, VarBuilder};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

pub(super) fn load_layernorm<R: Runtime>(
    vb: &mut VarBuilder<'_, R>,
    name: &str,
) -> Result<LayerNorm<R>> {
    let mut ln_vb = vb.pp(name);
    let w = ln_vb.take_tensor("weight")?;
    let b = ln_vb.take_tensor("bias")?;
    Ok(LayerNorm::new(w, b, 1e-5, false))
}

type QkvOutLinears<R> = (
    MaybeQuantLinear<R>,
    MaybeQuantLinear<R>,
    MaybeQuantLinear<R>,
    MaybeQuantLinear<R>,
);

pub(super) fn load_attn<R: Runtime>(
    vb: &mut VarBuilder<'_, R>,
    prefix: &str,
) -> Result<QkvOutLinears<R>> {
    let mut attn_vb = vb.pp(prefix);
    let q = attn_vb.take_maybe_quant_linear("q_proj.weight", Some("q_proj.bias"))?;
    // Whisper's k_proj has no bias; take_maybe_quant_linear accepts either form.
    let k = attn_vb.take_maybe_quant_linear("k_proj.weight", Some("k_proj.bias"))?;
    let v = attn_vb.take_maybe_quant_linear("v_proj.weight", Some("v_proj.bias"))?;
    let out = attn_vb.take_maybe_quant_linear("out_proj.weight", Some("out_proj.bias"))?;
    Ok((q, k, v, out))
}

pub(super) fn reshape_heads<R: Runtime>(
    x: &Tensor<R>,
    batch: usize,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Tensor<R>> {
    x.reshape(&[batch, seq, num_heads, head_dim])
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .map_err(Error::Numr)
}

/// A causal (upper-triangular) additive mask, broadcast and made contiguous
/// to `[B, H, T, T]`: `f32::NEG_INFINITY` above the diagonal, 0 on/below it.
///
/// The caller adds this to attention scores before softmax (see
/// `attention_core::attend`). Built on CPU then uploaded; runs once per
/// decoder block per step but construction cost is O(T^2), tiny vs the
/// attention matmul.
pub(super) fn causal_mask<R: Runtime<DType = DType>>(
    batch: usize,
    num_heads: usize,
    seq_len: usize,
    device: &R::Device,
) -> Result<Tensor<R>> {
    causal_mask_rect(batch, num_heads, seq_len, 0, device)
}

/// Rectangular causal additive mask `[B, H, cur_len, prev_len + cur_len]`.
///
/// Query row `i` (absolute position `prev_len + i`) attends to key columns
/// `0..=(prev_len + i)` (`0.0`) and masks future columns `(prev_len + i + 1)..`
/// (`f32::NEG_INFINITY`).
pub(super) fn causal_mask_rect<R: Runtime<DType = DType>>(
    batch: usize,
    num_heads: usize,
    cur_len: usize,
    prev_len: usize,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let total_len = prev_len + cur_len;
    let mut mask = vec![0.0f32; cur_len * total_len];
    for i in 0..cur_len {
        let cutoff = prev_len + i + 1;
        for j in cutoff..total_len {
            mask[i * total_len + j] = f32::NEG_INFINITY;
        }
    }
    // Upload as f32; cast to scores' dtype is handled by runtime on add-broadcast.
    let mask_tensor = Tensor::<R>::from_slice(&mask, &[1, 1, cur_len, total_len], device)?;
    mask_tensor
        .broadcast_to(&[batch, num_heads, cur_len, total_len])
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)
}
