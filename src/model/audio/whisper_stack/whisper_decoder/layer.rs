//! A single Whisper decoder block (self-attn → cross-attn → MLP).

use super::attention_core::attend;
use super::cache::DecoderLayerCache;
use super::helpers::{causal_mask, causal_mask_rect, load_attn, load_layernorm, reshape_heads};
use crate::error::{Error, Result};
use crate::nn::{LayerNorm, MaybeQuantLinear, VarBuilder};
use crate::ops::KvCacheOps;
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConditionalOps, MatmulOps, NormalizationOps, ReduceOps, ScalarOps,
    ShapeOps, TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// A single Whisper decoder block:
///   pre-norm → causal self-attn → residual
///   pre-norm → cross-attn(encoder) → residual
///   pre-norm → MLP (GELU) → residual
pub struct WhisperDecoderLayer<R: Runtime> {
    self_attn_ln: LayerNorm<R>,
    self_q_proj: MaybeQuantLinear<R>,
    self_k_proj: MaybeQuantLinear<R>,
    self_v_proj: MaybeQuantLinear<R>,
    self_out_proj: MaybeQuantLinear<R>,

    cross_attn_ln: LayerNorm<R>,
    pub(super) cross_q_proj: MaybeQuantLinear<R>,
    pub(super) cross_k_proj: MaybeQuantLinear<R>,
    pub(super) cross_v_proj: MaybeQuantLinear<R>,
    pub(super) cross_out_proj: MaybeQuantLinear<R>,

    final_ln: LayerNorm<R>,
    fc1: MaybeQuantLinear<R>,
    fc2: MaybeQuantLinear<R>,

    pub(super) num_heads: usize,
    pub(super) head_dim: usize,
}

impl<R: Runtime<DType = DType>> WhisperDecoderLayer<R> {
    pub fn from_varbuilder(
        vb: &mut VarBuilder<'_, R>,
        hidden_size: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let head_dim = hidden_size / num_heads;

        // Self-attention
        let (self_q_proj, self_k_proj, self_v_proj, self_out_proj) = load_attn(vb, "self_attn")?;
        let self_attn_ln = load_layernorm(vb, "self_attn_layer_norm")?;

        // Cross-attention
        let (cross_q_proj, cross_k_proj, cross_v_proj, cross_out_proj) =
            load_attn(vb, "encoder_attn")?;
        let cross_attn_ln = load_layernorm(vb, "encoder_attn_layer_norm")?;

        // FFN
        let mut fc1_vb = vb.pp("fc1");
        let fc1 = fc1_vb.take_maybe_quant_linear("weight", Some("bias"))?;
        drop(fc1_vb);
        let mut fc2_vb = vb.pp("fc2");
        let fc2 = fc2_vb.take_maybe_quant_linear("weight", Some("bias"))?;
        drop(fc2_vb);

        let final_ln = load_layernorm(vb, "final_layer_norm")?;

        Ok(Self {
            self_attn_ln,
            self_q_proj,
            self_k_proj,
            self_v_proj,
            self_out_proj,
            cross_attn_ln,
            cross_q_proj,
            cross_k_proj,
            cross_v_proj,
            cross_out_proj,
            final_ln,
            fc1,
            fc2,
            num_heads,
            head_dim,
        })
    }

    /// One forward step (no KV cache — full sequence recompute).
    ///
    /// - `x`: decoder input `[B, T, hidden]`
    /// - `encoder_out`: encoder output `[B, S, hidden]`
    /// - `causal`: apply causal mask to self-attention scores
    ///
    /// Returns `[B, T, hidden]`.
    pub fn forward_inference<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        encoder_out: &Tensor<R>,
        causal: bool,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + UnaryOps<R>
            + ConditionalOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        // Self-attention block (causal).
        let normed = self
            .self_attn_ln
            .forward(client, &Var::new(x.clone(), false))?;
        let sa_out = self.self_attention(client, normed.tensor(), causal)?;
        let x1 = client.add(x, &sa_out).map_err(Error::Numr)?;

        // Cross-attention block.
        let normed2 = self
            .cross_attn_ln
            .forward(client, &Var::new(x1.clone(), false))?;
        let ca_out = self.cross_attention(client, normed2.tensor(), encoder_out)?;
        let x2 = client.add(&x1, &ca_out).map_err(Error::Numr)?;

        // FFN block.
        let normed3 = self
            .final_ln
            .forward(client, &Var::new(x2.clone(), false))?;
        let h = self
            .fc1
            .forward(client, &Var::new(normed3.tensor().clone(), false))?;
        let h = client.gelu_erf(h.tensor()).map_err(Error::Numr)?;
        let h = self.fc2.forward(client, &Var::new(h, false))?;

        client.add(&x2, h.tensor()).map_err(Error::Numr)
    }

    /// Forward pass using a KV cache. Handles both prefill (`cache` empty,
    /// `x` carries multiple tokens, causal mask applied) and incremental steps
    /// (`cache` primed, `x` carries one token, no mask needed — past positions
    /// already precede the current one in the concatenated K/V).
    ///
    /// Delegates to `Self::forward_with_cache_capturing` with no capture
    /// sink, so a caller that never asks for cross-attention weights pays
    /// nothing beyond the `None` check.
    pub fn forward_with_cache<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        encoder_out: &Tensor<R>,
        cache: &mut DecoderLayerCache<R>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + UnaryOps<R>
            + ConditionalOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        self.forward_with_cache_capturing(client, x, encoder_out, cache, None)
    }

    /// Same as [`Self::forward_with_cache`], with an optional sink for this
    /// layer's cross-attention probabilities `[B, H, cur_len, S]`.
    ///
    /// `capture_cross_attn`: `Some` pushes one row-batch tensor for this call
    /// onto the sink; `None` skips the push and the clone it needs.
    pub(crate) fn forward_with_cache_capturing<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        encoder_out: &Tensor<R>,
        cache: &mut DecoderLayerCache<R>,
        capture_cross_attn: Option<&mut Vec<Tensor<R>>>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + UnaryOps<R>
            + ConditionalOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        // Self-attention block with KV cache.
        let normed = self
            .self_attn_ln
            .forward(client, &Var::new(x.clone(), false))?;
        let sa_out = self.self_attention_cached(client, normed.tensor(), cache)?;
        let x1 = client.add(x, &sa_out).map_err(Error::Numr)?;

        // Cross-attention with precomputed K/V (populated on first call).
        let normed2 = self
            .cross_attn_ln
            .forward(client, &Var::new(x1.clone(), false))?;
        let ca_out = self.cross_attention_cached(
            client,
            normed2.tensor(),
            encoder_out,
            cache,
            capture_cross_attn,
        )?;
        let x2 = client.add(&x1, &ca_out).map_err(Error::Numr)?;

        // FFN.
        let normed3 = self
            .final_ln
            .forward(client, &Var::new(x2.clone(), false))?;
        let h = self
            .fc1
            .forward(client, &Var::new(normed3.tensor().clone(), false))?;
        let h = client.gelu_erf(h.tensor()).map_err(Error::Numr)?;
        let h = self.fc2.forward(client, &Var::new(h, false))?;

        client.add(&x2, h.tensor()).map_err(Error::Numr)
    }

    fn self_attention_cached<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        cache: &mut DecoderLayerCache<R>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + ShapeOps<R>
            + UnaryOps<R>
            + ConditionalOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        let shape = x.shape();
        let batch = shape[0];
        let cur_len = shape[1];

        let x_var = Var::new(x.clone(), false);
        let q = self.self_q_proj.forward(client, &x_var)?;
        let k_new = self.self_k_proj.forward(client, &x_var)?;
        let v_new = self.self_v_proj.forward(client, &x_var)?;

        let q = reshape_heads(q.tensor(), batch, cur_len, self.num_heads, self.head_dim)?;
        let k_new = reshape_heads(
            k_new.tensor(),
            batch,
            cur_len,
            self.num_heads,
            self.head_dim,
        )?;
        let v_new = reshape_heads(
            v_new.tensor(),
            batch,
            cur_len,
            self.num_heads,
            self.head_dim,
        )?;

        let prev_len = cache.self_seq_len;
        let new_len = prev_len
            .checked_add(cur_len)
            .ok_or_else(|| Error::ModelError {
                reason: format!("KV cache length overflow: prev_len={prev_len}, cur_len={cur_len}"),
            })?;

        let kv_dtype = k_new.dtype();
        let shape_or_dtype_mismatch = match (&cache.self_k, &cache.self_v) {
            (Some(k_buf), Some(v_buf)) => {
                let ks = k_buf.shape();
                let vs = v_buf.shape();
                ks[0] != batch
                    || ks[1] != self.num_heads
                    || ks[3] != self.head_dim
                    || k_buf.dtype() != kv_dtype
                    || vs != ks
                    || v_buf.dtype() != kv_dtype
            }
            _ => true,
        };

        if shape_or_dtype_mismatch {
            if prev_len > 0 {
                return Err(Error::InvalidArgument {
                    arg: "cache",
                    reason: format!(
                        "cannot change batch ({batch}) or dtype ({kv_dtype:?}) with non-empty KV cache (self_seq_len={prev_len}); call DecoderCache::reset() first"
                    ),
                });
            }
            let capacity = if cache.max_seq_len > 0 {
                cache.max_seq_len
            } else {
                new_len
            };
            let cache_shape = [batch, self.num_heads, capacity, self.head_dim];
            cache.self_k = Some(Tensor::<R>::zeros(&cache_shape, kv_dtype, q.device())?);
            cache.self_v = Some(Tensor::<R>::zeros(&cache_shape, kv_dtype, q.device())?);
        }

        let k_cache = cache.self_k.as_ref().ok_or_else(|| Error::ModelError {
            reason: "self_k cache buffer missing right after allocation".into(),
        })?;
        let v_cache = cache.self_v.as_ref().ok_or_else(|| Error::ModelError {
            reason: "self_v cache buffer missing right after allocation".into(),
        })?;

        client.kv_cache_update(k_cache, v_cache, &k_new, &v_new, prev_len)?;

        let k_all = k_cache.narrow(2, 0, new_len).map_err(Error::Numr)?;
        let v_all = v_cache.narrow(2, 0, new_len).map_err(Error::Numr)?;

        let mask = if prev_len == 0 && cur_len > 1 {
            Some(causal_mask::<R>(
                batch,
                self.num_heads,
                cur_len,
                q.device(),
            )?)
        } else if prev_len > 0 && cur_len > 1 {
            Some(causal_mask_rect::<R>(
                batch,
                self.num_heads,
                cur_len,
                prev_len,
                q.device(),
            )?)
        } else {
            None
        };

        let out = attend(
            client,
            &q,
            &k_all,
            &v_all,
            mask.as_ref(),
            self.head_dim,
            None,
        )?;

        cache.self_seq_len = new_len;

        let projected = self.self_out_proj.forward(client, &Var::new(out, false))?;
        Ok(projected.tensor().clone())
    }

    fn self_attention<C>(&self, client: &C, x: &Tensor<R>, causal: bool) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + ShapeOps<R>
            + UnaryOps<R>
            + ConditionalOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>,
        R::Client: TensorOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];

        let x_var = Var::new(x.clone(), false);
        let q = self.self_q_proj.forward(client, &x_var)?;
        let k = self.self_k_proj.forward(client, &x_var)?;
        let v = self.self_v_proj.forward(client, &x_var)?;

        let q = reshape_heads(q.tensor(), batch, seq_len, self.num_heads, self.head_dim)?;
        let k = reshape_heads(k.tensor(), batch, seq_len, self.num_heads, self.head_dim)?;
        let v = reshape_heads(v.tensor(), batch, seq_len, self.num_heads, self.head_dim)?;

        let mask = if causal && seq_len > 1 {
            Some(causal_mask::<R>(
                batch,
                self.num_heads,
                seq_len,
                q.device(),
            )?)
        } else {
            None
        };

        let out = attend(client, &q, &k, &v, mask.as_ref(), self.head_dim, None)?;

        let projected = self.self_out_proj.forward(client, &Var::new(out, false))?;
        Ok(projected.tensor().clone())
    }
}
