//! Autoregressive cross-attention decoder for Moonshine v2 Streaming.
//!
//! Architecture:
//! - Token embeddings `model.decoder.embed_tokens.weight`
//! - Encoder positional embeddings `model.decoder.pos_emb.weight` added to
//!   `encoder_hidden_states` at positions `0..T_enc`
//! - Optional linear projection `model.decoder.proj.weight` (bias-free) when
//!   `encoder_hidden_size != hidden_size`
//! - `num_hidden_layers` decoder layers (`model.decoder.layers.{i}`):
//!   1. Pre-norm bias-free `LayerNorm` + causal GQA self-attention with
//!      interleaved partial RoPE and incremental KV cache.
//!   2. Pre-norm bias-free `LayerNorm` + GQA cross-attention to encoder states
//!      (no RoPE) with lazy K/V caching on the first decode step.
//!   3. Pre-norm bias-free `LayerNorm` + gated MLP where
//!      `[up, gate] = fc1(x).chunk(2, dim=-1)` and output is `fc2(act(gate) * up)`.
//! - Final bias-free `LayerNorm` `model.decoder.norm.weight`.
//!
//! All math executes via `numr` tensor ops for any `R: Runtime<DType = DType>`
//! and floating-point `DType`, with no host readbacks in forward passes.

use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, IndexingOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps,
    TypeConversionOps, UnaryOps,
};
use numr::runtime::{Device, Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::MoonshineDecoderConfig;
use crate::model::audio::moonshine::encoder::{
    DEFAULT_LAYERNORM_EPS, EncoderActivation, check_dtype_device, check_opt_bias, check_shape,
    linear_forward, repeat_kv_tensor, transpose_2d_contig,
};

/// Bias-free LayerNorm without unit offset:
/// `LayerNorm(elementwise_affine=False, eps)(x) * weight`.
pub struct BiasFreeLayerNorm<R: Runtime<DType = DType>> {
    weight: Tensor<R>,
    eps: f64,
}

impl<R: Runtime<DType = DType>> BiasFreeLayerNorm<R> {
    /// Construct from a 1-D scale parameter `weight` of shape `[hidden_size]`.
    pub fn new(weight: Tensor<R>, hidden_size: usize, eps: f64) -> Result<Self> {
        check_shape("layernorm.weight", weight.shape(), &[hidden_size])?;
        if !weight.dtype().is_float() {
            return Err(Error::InvalidArgument {
                arg: "weight",
                reason: format!("expected floating-point weight, got {:?}", weight.dtype()),
            });
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument {
                arg: "eps",
                reason: format!("eps must be finite and non-negative, got {eps}"),
            });
        }
        Ok(Self { weight, eps })
    }

    /// Reference to the stored `weight` tensor.
    pub fn weight(&self) -> &Tensor<R> {
        &self.weight
    }

    /// Apply `(x - mean) * rsqrt(var + eps) * weight` along the last axis.
    pub fn forward<C>(&self, client: &C, x: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R> + BinaryOps<R> + ReduceOps<R> + ScalarOps<R> + UnaryOps<R>,
    {
        let last_dim = x
            .shape()
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::InvalidArgument {
                arg: "x",
                reason: "expected tensor with rank >= 1".into(),
            })?;
        let expected_hidden = self.weight.shape()[0];
        if x.shape()[last_dim] != expected_hidden {
            return Err(Error::InvalidArgument {
                arg: "x",
                reason: format!(
                    "last dimension mismatch: expected {expected_hidden}, got {}",
                    x.shape()[last_dim]
                ),
            });
        }
        let mean = client.mean(x, &[last_dim], true).map_err(Error::Numr)?;
        let centered = client.sub(x, &mean).map_err(Error::Numr)?;
        let sq = client.mul(&centered, &centered).map_err(Error::Numr)?;
        let var = client.mean(&sq, &[last_dim], true).map_err(Error::Numr)?;
        let var_eps = client.add_scalar(&var, self.eps).map_err(Error::Numr)?;
        let inv_std = client.rsqrt(&var_eps).map_err(Error::Numr)?;
        let normed = client.mul(&centered, &inv_std).map_err(Error::Numr)?;
        client.mul(&normed, &self.weight).map_err(Error::Numr)
    }
}

/// Interleaved partial rotary position embedding parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PartialRotaryEmbedding {
    head_dim: usize,
    rotary_dim: usize,
    inv_freq: Vec<f64>,
}

impl PartialRotaryEmbedding {
    /// Build interleaved partial RoPE tables from `head_dim`, `partial_rotary_factor`, and `rope_theta`.
    pub fn new(head_dim: usize, partial_rotary_factor: f64, rope_theta: f64) -> Result<Self> {
        if head_dim == 0 {
            return Err(Error::InvalidArgument {
                arg: "head_dim",
                reason: "head_dim must be greater than zero".into(),
            });
        }
        if !partial_rotary_factor.is_finite() || !(0.0..=1.0).contains(&partial_rotary_factor) {
            return Err(Error::InvalidArgument {
                arg: "partial_rotary_factor",
                reason: format!(
                    "partial_rotary_factor must be in [0.0, 1.0], got {partial_rotary_factor}"
                ),
            });
        }
        let rotary_dim = (head_dim as f64 * partial_rotary_factor) as usize;
        if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(Error::InvalidArgument {
                arg: "partial_rotary_factor",
                reason: format!(
                    "computed rotary_dim={rotary_dim} must be even and <= head_dim={head_dim}"
                ),
            });
        }
        if rotary_dim > 0 && (!rope_theta.is_finite() || rope_theta <= 0.0) {
            return Err(Error::InvalidArgument {
                arg: "rope_theta",
                reason: format!("rope_theta must be finite and positive, got {rope_theta}"),
            });
        }
        let half = rotary_dim / 2;
        let inv_freq = (0..half)
            .map(|k| 1.0 / rope_theta.powf((2 * k) as f64 / rotary_dim as f64))
            .collect();
        Ok(Self {
            head_dim,
            rotary_dim,
            inv_freq,
        })
    }

    /// Number of trailing dimensions rotated by RoPE.
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// Apply interleaved partial RoPE to `x` of shape `[B, H, S, head_dim]` starting at `pos`.
    ///
    /// Pairs `(x[..., 2k], x[..., 2k+1])` are rotated by `angle = (pos + s) * inv_freq[k]`
    /// while `x[..., rotary_dim:]` passes through unchanged.
    pub fn apply<R, C>(&self, client: &C, x: &Tensor<R>, pos: usize) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        C: RuntimeClient<R> + BinaryOps<R> + ShapeOps<R> + TypeConversionOps<R>,
    {
        if self.rotary_dim == 0 {
            return Ok(x.clone());
        }
        let shape = x.shape();
        if shape.len() != 4 || shape[3] != self.head_dim {
            return Err(Error::InvalidArgument {
                arg: "x",
                reason: format!(
                    "expected [batch, heads, seq_len, {}], got {shape:?}",
                    self.head_dim
                ),
            });
        }
        let seq_len = shape[2];
        let (cos, sin) = self.build_cos_sin(client, pos, seq_len, x.dtype(), x.device())?;
        self.apply_with_cos_sin(client, x, &cos, &sin)
    }

    fn apply_with_cos_sin<R, C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        cos: &Tensor<R>,
        sin: &Tensor<R>,
    ) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        C: RuntimeClient<R> + BinaryOps<R> + ShapeOps<R>,
    {
        if self.rotary_dim == 0 {
            return Ok(x.clone());
        }
        let shape = x.shape();
        if shape.len() != 4 || shape[3] != self.head_dim {
            return Err(Error::InvalidArgument {
                arg: "x",
                reason: format!(
                    "expected [batch, heads, seq_len, {}], got {shape:?}",
                    self.head_dim
                ),
            });
        }
        let (batch, heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let half = self.rotary_dim / 2;

        let x_rot = if self.rotary_dim == head_dim {
            x.contiguous().map_err(Error::Numr)?
        } else {
            x.narrow(3, 0, self.rotary_dim)
                .map_err(Error::Numr)?
                .contiguous()
                .map_err(Error::Numr)?
        };

        let x_pairs = x_rot
            .reshape(&[batch, heads, seq_len, half, 2])
            .map_err(Error::Numr)?;
        let x_even = x_pairs
            .narrow(4, 0, 1)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        let x_odd = x_pairs
            .narrow(4, 1, 1)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        // Interleaved rotate_half: (-x_odd, x_even) ->
        //   y_even = x_even * cos - x_odd * sin
        //   y_odd  = x_odd  * cos + x_even * sin
        let even_cos = client.mul(&x_even, cos).map_err(Error::Numr)?;
        let odd_sin = client.mul(&x_odd, sin).map_err(Error::Numr)?;
        let y_even = client.sub(&even_cos, &odd_sin).map_err(Error::Numr)?;

        let odd_cos = client.mul(&x_odd, cos).map_err(Error::Numr)?;
        let even_sin = client.mul(&x_even, sin).map_err(Error::Numr)?;
        let y_odd = client.add(&odd_cos, &even_sin).map_err(Error::Numr)?;

        let y_rot = client
            .cat(&[&y_even, &y_odd], 4)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?
            .reshape(&[batch, heads, seq_len, self.rotary_dim])
            .map_err(Error::Numr)?;

        if self.rotary_dim == head_dim {
            Ok(y_rot)
        } else {
            let x_pass = x
                .narrow(3, self.rotary_dim, head_dim - self.rotary_dim)
                .map_err(Error::Numr)?
                .contiguous()
                .map_err(Error::Numr)?;
            client.cat(&[&y_rot, &x_pass], 3).map_err(Error::Numr)
        }
    }

    fn build_cos_sin<R, C>(
        &self,
        client: &C,
        pos: usize,
        seq_len: usize,
        dtype: DType,
        device: &R::Device,
    ) -> Result<(Tensor<R>, Tensor<R>)>
    where
        R: Runtime<DType = DType>,
        C: RuntimeClient<R> + TypeConversionOps<R>,
    {
        let half = self.inv_freq.len();
        let table_shape = [1, 1, seq_len, half, 1];
        let mut cos_f64 = Vec::with_capacity(seq_len * half);
        let mut sin_f64 = Vec::with_capacity(seq_len * half);
        for s in 0..seq_len {
            let p = (pos + s) as f64;
            for &inv_f in &self.inv_freq {
                let angle = p * inv_f;
                cos_f64.push(angle.cos());
                sin_f64.push(angle.sin());
            }
        }
        match dtype {
            DType::F64 => Ok((
                Tensor::<R>::from_slice(&cos_f64, &table_shape, device).map_err(Error::Numr)?,
                Tensor::<R>::from_slice(&sin_f64, &table_shape, device).map_err(Error::Numr)?,
            )),
            DType::F32 => {
                let cos_f32: Vec<f32> = cos_f64.into_iter().map(|v| v as f32).collect();
                let sin_f32: Vec<f32> = sin_f64.into_iter().map(|v| v as f32).collect();
                Ok((
                    Tensor::<R>::from_slice(&cos_f32, &table_shape, device).map_err(Error::Numr)?,
                    Tensor::<R>::from_slice(&sin_f32, &table_shape, device).map_err(Error::Numr)?,
                ))
            }
            other => {
                let cos_f32: Vec<f32> = cos_f64.into_iter().map(|v| v as f32).collect();
                let sin_f32: Vec<f32> = sin_f64.into_iter().map(|v| v as f32).collect();
                let cos_t =
                    Tensor::<R>::from_slice(&cos_f32, &table_shape, device).map_err(Error::Numr)?;
                let sin_t =
                    Tensor::<R>::from_slice(&sin_f32, &table_shape, device).map_err(Error::Numr)?;
                Ok((
                    client.cast(&cos_t, other).map_err(Error::Numr)?,
                    client.cast(&sin_t, other).map_err(Error::Numr)?,
                ))
            }
        }
    }
}

/// Incremental self-attention KV cache for one decoder layer.
pub struct SelfKvCache<R: Runtime<DType = DType>> {
    pub k: Option<Tensor<R>>,
    pub v: Option<Tensor<R>>,
}

impl<R: Runtime<DType = DType>> SelfKvCache<R> {
    pub fn empty() -> Self {
        Self { k: None, v: None }
    }
}

/// Lazily populated cross-attention KV cache for one decoder layer.
pub struct CrossKvCache<R: Runtime<DType = DType>> {
    pub k: Option<Tensor<R>>,
    pub v: Option<Tensor<R>>,
}

impl<R: Runtime<DType = DType>> CrossKvCache<R> {
    pub fn empty() -> Self {
        Self { k: None, v: None }
    }
}

/// Per-layer self-attention and cross-attention KV caches for [`MoonshineDecoder`].
pub struct DecoderCache<R: Runtime<DType = DType>> {
    pub self_kv: Vec<SelfKvCache<R>>,
    pub cross_kv: Vec<CrossKvCache<R>>,
    pub pos: usize,
    batch: usize,
}

impl<R: Runtime<DType = DType>> DecoderCache<R> {
    /// Allocate an empty decoder cache for `num_layers` and `batch`.
    pub fn new(num_layers: usize, batch: usize) -> Self {
        Self {
            self_kv: (0..num_layers).map(|_| SelfKvCache::empty()).collect(),
            cross_kv: (0..num_layers).map(|_| CrossKvCache::empty()).collect(),
            pos: 0,
            batch,
        }
    }

    /// Current cached decode token offset.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Batch size this cache belongs to.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Number of decoder layers tracked by this cache.
    pub fn num_layers(&self) -> usize {
        self.self_kv.len()
    }

    /// Clear all cached tensors and reset `pos` to 0.
    pub fn reset(&mut self) {
        for kv in &mut self.self_kv {
            kv.k = None;
            kv.v = None;
        }
        for kv in &mut self.cross_kv {
            kv.k = None;
            kv.v = None;
        }
        self.pos = 0;
    }

    fn needs_cross_kv(&self) -> bool {
        self.cross_kv.iter().any(|c| c.k.is_none() || c.v.is_none())
    }
}

/// Weights for one [`MoonshineDecoderLayer`].
pub struct MoonshineDecoderLayerWeights<R: Runtime<DType = DType>> {
    pub input_layernorm_weight: Tensor<R>,
    pub self_q_proj_weight: Tensor<R>,
    pub self_q_proj_bias: Option<Tensor<R>>,
    pub self_k_proj_weight: Tensor<R>,
    pub self_k_proj_bias: Option<Tensor<R>>,
    pub self_v_proj_weight: Tensor<R>,
    pub self_v_proj_bias: Option<Tensor<R>>,
    pub self_o_proj_weight: Tensor<R>,
    pub post_attention_layernorm_weight: Tensor<R>,
    pub enc_q_proj_weight: Tensor<R>,
    pub enc_q_proj_bias: Option<Tensor<R>>,
    pub enc_k_proj_weight: Tensor<R>,
    pub enc_k_proj_bias: Option<Tensor<R>>,
    pub enc_v_proj_weight: Tensor<R>,
    pub enc_v_proj_bias: Option<Tensor<R>>,
    pub enc_o_proj_weight: Tensor<R>,
    pub final_layernorm_weight: Tensor<R>,
    pub fc1_weight: Tensor<R>,
    pub fc1_bias: Tensor<R>,
    pub fc2_weight: Tensor<R>,
    pub fc2_bias: Tensor<R>,
}

/// Single Moonshine v2 Streaming decoder layer.
pub struct MoonshineDecoderLayer<R: Runtime<DType = DType>> {
    input_layernorm: BiasFreeLayerNorm<R>,
    self_q_weight_t: Tensor<R>,
    self_q_bias: Option<Tensor<R>>,
    self_k_weight_t: Tensor<R>,
    self_k_bias: Option<Tensor<R>>,
    self_v_weight_t: Tensor<R>,
    self_v_bias: Option<Tensor<R>>,
    self_o_weight_t: Tensor<R>,
    post_attention_layernorm: BiasFreeLayerNorm<R>,
    enc_q_weight_t: Tensor<R>,
    enc_q_bias: Option<Tensor<R>>,
    enc_k_weight_t: Tensor<R>,
    enc_k_bias: Option<Tensor<R>>,
    enc_v_weight_t: Tensor<R>,
    enc_v_bias: Option<Tensor<R>>,
    enc_o_weight_t: Tensor<R>,
    final_layernorm: BiasFreeLayerNorm<R>,
    fc1_weight_t: Tensor<R>,
    fc1_bias: Tensor<R>,
    fc2_weight_t: Tensor<R>,
    fc2_bias: Tensor<R>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    scaling: f64,
    hidden_act: EncoderActivation,
    rope: PartialRotaryEmbedding,
}

impl<R: Runtime<DType = DType>> MoonshineDecoderLayer<R> {
    /// Construct and check all tensor shapes, dtypes, and devices for one decoder layer.
    pub fn new(
        weights: MoonshineDecoderLayerWeights<R>,
        cfg: &MoonshineDecoderConfig,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        if h == 0 || inter == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(Error::InvalidArgument {
                arg: "decoder_config",
                reason:
                    "hidden_size, intermediate_size, head counts, and head_dim must be non-zero"
                        .into(),
            });
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(Error::InvalidArgument {
                arg: "num_key_value_heads",
                reason: format!(
                    "num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"
                ),
            });
        }

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let hidden_act = EncoderActivation::from_config(&cfg.hidden_act)?;
        let rope = PartialRotaryEmbedding::new(
            head_dim,
            cfg.rope_parameters.partial_rotary_factor,
            cfg.rope_parameters.rope_theta,
        )?;

        let expected_dtype = weights.self_q_proj_weight.dtype();
        if !expected_dtype.is_float() {
            return Err(Error::InvalidArgument {
                arg: "weights",
                reason: format!(
                    "expected floating-point weights, got {expected_dtype:?} for 'self_attn.q_proj.weight'"
                ),
            });
        }
        let expected_device = weights.self_q_proj_weight.device();

        check_shape(
            "self_attn.q_proj.weight",
            weights.self_q_proj_weight.shape(),
            &[q_dim, h],
        )?;
        check_shape(
            "self_attn.k_proj.weight",
            weights.self_k_proj_weight.shape(),
            &[kv_dim, h],
        )?;
        check_shape(
            "self_attn.v_proj.weight",
            weights.self_v_proj_weight.shape(),
            &[kv_dim, h],
        )?;
        check_shape(
            "self_attn.o_proj.weight",
            weights.self_o_proj_weight.shape(),
            &[h, q_dim],
        )?;
        check_shape(
            "encoder_attn.q_proj.weight",
            weights.enc_q_proj_weight.shape(),
            &[q_dim, h],
        )?;
        check_shape(
            "encoder_attn.k_proj.weight",
            weights.enc_k_proj_weight.shape(),
            &[kv_dim, h],
        )?;
        check_shape(
            "encoder_attn.v_proj.weight",
            weights.enc_v_proj_weight.shape(),
            &[kv_dim, h],
        )?;
        check_shape(
            "encoder_attn.o_proj.weight",
            weights.enc_o_proj_weight.shape(),
            &[h, q_dim],
        )?;
        check_shape(
            "mlp.fc1.weight",
            weights.fc1_weight.shape(),
            &[2 * inter, h],
        )?;
        check_shape("mlp.fc1.bias", weights.fc1_bias.shape(), &[2 * inter])?;
        check_shape("mlp.fc2.weight", weights.fc2_weight.shape(), &[h, inter])?;
        check_shape("mlp.fc2.bias", weights.fc2_bias.shape(), &[h])?;

        for (name, t) in [
            ("input_layernorm.weight", &weights.input_layernorm_weight),
            ("self_attn.k_proj.weight", &weights.self_k_proj_weight),
            ("self_attn.v_proj.weight", &weights.self_v_proj_weight),
            ("self_attn.o_proj.weight", &weights.self_o_proj_weight),
            (
                "post_attention_layernorm.weight",
                &weights.post_attention_layernorm_weight,
            ),
            ("encoder_attn.q_proj.weight", &weights.enc_q_proj_weight),
            ("encoder_attn.k_proj.weight", &weights.enc_k_proj_weight),
            ("encoder_attn.v_proj.weight", &weights.enc_v_proj_weight),
            ("encoder_attn.o_proj.weight", &weights.enc_o_proj_weight),
            ("final_layernorm.weight", &weights.final_layernorm_weight),
            ("mlp.fc1.weight", &weights.fc1_weight),
            ("mlp.fc1.bias", &weights.fc1_bias),
            ("mlp.fc2.weight", &weights.fc2_weight),
            ("mlp.fc2.bias", &weights.fc2_bias),
        ] {
            check_dtype_device(name, t, expected_dtype, expected_device)?;
        }

        for (name, b, dim) in [
            ("self_attn.q_proj.bias", &weights.self_q_proj_bias, q_dim),
            ("self_attn.k_proj.bias", &weights.self_k_proj_bias, kv_dim),
            ("self_attn.v_proj.bias", &weights.self_v_proj_bias, kv_dim),
            ("encoder_attn.q_proj.bias", &weights.enc_q_proj_bias, q_dim),
            ("encoder_attn.k_proj.bias", &weights.enc_k_proj_bias, kv_dim),
            ("encoder_attn.v_proj.bias", &weights.enc_v_proj_bias, kv_dim),
        ] {
            check_opt_bias(name, b, dim, expected_dtype, expected_device)?;
        }

        let input_layernorm =
            BiasFreeLayerNorm::new(weights.input_layernorm_weight, h, DEFAULT_LAYERNORM_EPS)?;
        let post_attention_layernorm = BiasFreeLayerNorm::new(
            weights.post_attention_layernorm_weight,
            h,
            DEFAULT_LAYERNORM_EPS,
        )?;
        let final_layernorm =
            BiasFreeLayerNorm::new(weights.final_layernorm_weight, h, DEFAULT_LAYERNORM_EPS)?;

        Ok(Self {
            input_layernorm,
            self_q_weight_t: transpose_2d_contig(&weights.self_q_proj_weight)?,
            self_q_bias: weights.self_q_proj_bias,
            self_k_weight_t: transpose_2d_contig(&weights.self_k_proj_weight)?,
            self_k_bias: weights.self_k_proj_bias,
            self_v_weight_t: transpose_2d_contig(&weights.self_v_proj_weight)?,
            self_v_bias: weights.self_v_proj_bias,
            self_o_weight_t: transpose_2d_contig(&weights.self_o_proj_weight)?,
            post_attention_layernorm,
            enc_q_weight_t: transpose_2d_contig(&weights.enc_q_proj_weight)?,
            enc_q_bias: weights.enc_q_proj_bias,
            enc_k_weight_t: transpose_2d_contig(&weights.enc_k_proj_weight)?,
            enc_k_bias: weights.enc_k_proj_bias,
            enc_v_weight_t: transpose_2d_contig(&weights.enc_v_proj_weight)?,
            enc_v_bias: weights.enc_v_proj_bias,
            enc_o_weight_t: transpose_2d_contig(&weights.enc_o_proj_weight)?,
            final_layernorm,
            fc1_weight_t: transpose_2d_contig(&weights.fc1_weight)?,
            fc1_bias: weights.fc1_bias,
            fc2_weight_t: transpose_2d_contig(&weights.fc2_weight)?,
            fc2_bias: weights.fc2_bias,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size: inter,
            scaling: (head_dim as f64).powf(-0.5),
            hidden_act,
            rope,
        })
    }

    /// Hidden dimension expected by this layer.
    pub fn hidden_size(&self) -> usize {
        self.input_layernorm.weight().shape()[0]
    }

    /// Parameter dtype of this layer.
    pub fn dtype(&self) -> DType {
        self.input_layernorm.weight().dtype()
    }

    /// Device holding this layer's weights.
    pub fn device(&self) -> &R::Device {
        self.input_layernorm.weight().device()
    }

    /// Forward pass for one decoder layer with incremental self-attn and lazy cross-attn caches.
    pub fn forward<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        encoder_hidden_states: Option<&Tensor<R>>,
        pos: usize,
        self_kv: &mut SelfKvCache<R>,
        cross_kv: &mut CrossKvCache<R>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + UnaryOps<R>,
    {
        self.forward_with_rope(
            client,
            x,
            encoder_hidden_states,
            pos,
            self_kv,
            cross_kv,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_rope<C>(
        &self,
        client: &C,
        x: &Tensor<R>,
        encoder_hidden_states: Option<&Tensor<R>>,
        pos: usize,
        self_kv: &mut SelfKvCache<R>,
        cross_kv: &mut CrossKvCache<R>,
        cos_sin: Option<(&Tensor<R>, &Tensor<R>)>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + UnaryOps<R>,
    {
        let shape = x.shape();
        if shape.len() != 3 || shape[2] != self.hidden_size() {
            return Err(Error::InvalidArgument {
                arg: "x",
                reason: format!(
                    "expected [batch, seq_len, {}], got {shape:?}",
                    self.hidden_size()
                ),
            });
        }
        let (batch, seq_len, hidden) = (shape[0], shape[1], shape[2]);
        let repeat = self.num_heads / self.num_kv_heads;

        // 1. Causal self-attention with interleaved partial RoPE and KV cache.
        let norm_x = self.input_layernorm.forward(client, x)?;
        let q = linear_forward(
            client,
            &norm_x,
            &self.self_q_weight_t,
            self.self_q_bias.as_ref(),
        )?
        .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
        .map_err(Error::Numr)?
        .transpose(1, 2)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;
        let k_new = linear_forward(
            client,
            &norm_x,
            &self.self_k_weight_t,
            self.self_k_bias.as_ref(),
        )?
        .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
        .map_err(Error::Numr)?
        .transpose(1, 2)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;
        let v_new = linear_forward(
            client,
            &norm_x,
            &self.self_v_weight_t,
            self.self_v_bias.as_ref(),
        )?
        .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
        .map_err(Error::Numr)?
        .transpose(1, 2)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;

        let owned_cos_sin = match (cos_sin, self.rope.rotary_dim() > 0) {
            (None, true) => {
                Some(
                    self.rope
                        .build_cos_sin(client, pos, seq_len, q.dtype(), q.device())?,
                )
            }
            _ => None,
        };
        let (q, k_new) = match cos_sin.or_else(|| owned_cos_sin.as_ref().map(|(c, s)| (c, s))) {
            Some((cos, sin)) => (
                self.rope.apply_with_cos_sin(client, &q, cos, sin)?,
                self.rope.apply_with_cos_sin(client, &k_new, cos, sin)?,
            ),
            None => (q, k_new),
        };

        let k_full = match self_kv.k.take() {
            Some(prev) => client.cat(&[&prev, &k_new], 2).map_err(Error::Numr)?,
            None => k_new,
        };
        let v_full = match self_kv.v.take() {
            Some(prev) => client.cat(&[&prev, &v_new], 2).map_err(Error::Numr)?,
            None => v_new,
        };
        let kv_len = k_full.shape()[2];
        self_kv.k = Some(k_full.clone());
        self_kv.v = Some(v_full.clone());

        let k_rep = repeat_kv_tensor(client, &k_full, repeat)?;
        let v_rep = repeat_kv_tensor(client, &v_full, repeat)?;
        let k_t = k_rep
            .transpose(2, 3)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        let mut scores = client.matmul(&q, &k_t).map_err(Error::Numr)?;
        scores = client
            .mul_scalar(&scores, self.scaling)
            .map_err(Error::Numr)?;
        if seq_len > 1 {
            let mask = build_causal_mask::<R>(seq_len, kv_len, pos, scores.device())?;
            scores = client
                .masked_fill(&scores, &mask, f64::NEG_INFINITY)
                .map_err(Error::Numr)?;
        }
        let attn_weights = client.softmax(&scores, -1).map_err(Error::Numr)?;
        let self_ctx = client
            .matmul(&attn_weights, &v_rep)
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?
            .reshape(&[batch, seq_len, self.num_heads * self.head_dim])
            .map_err(Error::Numr)?;
        let self_out = linear_forward(client, &self_ctx, &self.self_o_weight_t, None)?;
        let h = client.add(x, &self_out).map_err(Error::Numr)?;

        // 2. Cross-attention to encoder states (no RoPE, lazily cached K/V).
        let norm_h = self.post_attention_layernorm.forward(client, &h)?;
        let q_enc = linear_forward(
            client,
            &norm_h,
            &self.enc_q_weight_t,
            self.enc_q_bias.as_ref(),
        )?
        .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
        .map_err(Error::Numr)?
        .transpose(1, 2)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;

        let (k_enc, v_enc) = match (&cross_kv.k, &cross_kv.v) {
            (Some(k), Some(v)) => (k.clone(), v.clone()),
            _ => {
                let enc = encoder_hidden_states.ok_or_else(|| Error::InvalidArgument {
                    arg: "encoder_hidden_states",
                    reason:
                        "encoder_hidden_states must be provided to populate cross-attention cache"
                            .into(),
                })?;
                let enc_shape = enc.shape();
                if enc_shape.len() != 3 || enc_shape[0] != batch {
                    return Err(Error::InvalidArgument {
                        arg: "encoder_hidden_states",
                        reason: format!("expected [{batch}, enc_len, enc_dim], got {enc_shape:?}"),
                    });
                }
                let enc_len = enc_shape[1];
                let k =
                    linear_forward(client, enc, &self.enc_k_weight_t, self.enc_k_bias.as_ref())?
                        .reshape(&[batch, enc_len, self.num_kv_heads, self.head_dim])
                        .map_err(Error::Numr)?
                        .transpose(1, 2)
                        .map_err(Error::Numr)?
                        .contiguous()
                        .map_err(Error::Numr)?;
                let v =
                    linear_forward(client, enc, &self.enc_v_weight_t, self.enc_v_bias.as_ref())?
                        .reshape(&[batch, enc_len, self.num_kv_heads, self.head_dim])
                        .map_err(Error::Numr)?
                        .transpose(1, 2)
                        .map_err(Error::Numr)?
                        .contiguous()
                        .map_err(Error::Numr)?;
                cross_kv.k = Some(k.clone());
                cross_kv.v = Some(v.clone());
                (k, v)
            }
        };

        let k_enc_rep = repeat_kv_tensor(client, &k_enc, repeat)?;
        let v_enc_rep = repeat_kv_tensor(client, &v_enc, repeat)?;
        let k_enc_t = k_enc_rep
            .transpose(2, 3)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        let enc_scores = client
            .mul_scalar(
                &client.matmul(&q_enc, &k_enc_t).map_err(Error::Numr)?,
                self.scaling,
            )
            .map_err(Error::Numr)?;
        let enc_weights = client.softmax(&enc_scores, -1).map_err(Error::Numr)?;
        let enc_ctx = client
            .matmul(&enc_weights, &v_enc_rep)
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?
            .reshape(&[batch, seq_len, self.num_heads * self.head_dim])
            .map_err(Error::Numr)?;
        let enc_out = linear_forward(client, &enc_ctx, &self.enc_o_weight_t, None)?;
        let h = client.add(&h, &enc_out).map_err(Error::Numr)?;

        // 3. Gated MLP: [up, gate] = fc1(x).chunk(2, dim=-1); fc2(act(gate) * up).
        let mlp_in = self.final_layernorm.forward(client, &h)?;
        let mlp_mid = linear_forward(client, &mlp_in, &self.fc1_weight_t, Some(&self.fc1_bias))?;
        let up = mlp_mid
            .narrow(2, 0, self.intermediate_size)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        let gate = mlp_mid
            .narrow(2, self.intermediate_size, self.intermediate_size)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        let act_gate = self.hidden_act.apply(client, &gate)?;
        let gated = client.mul(&act_gate, &up).map_err(Error::Numr)?;
        let mlp_out = linear_forward(client, &gated, &self.fc2_weight_t, Some(&self.fc2_bias))?;
        let out = client.add(&h, &mlp_out).map_err(Error::Numr)?;
        debug_assert_eq!(out.shape(), &[batch, seq_len, hidden]);
        Ok(out)
    }
}

/// Moonshine v2 Streaming autoregressive decoder (`model.decoder`).
pub struct MoonshineDecoder<R: Runtime<DType = DType>> {
    embed_tokens: Tensor<R>,
    pos_emb: Tensor<R>,
    proj_weight_t: Option<Tensor<R>>,
    layers: Vec<MoonshineDecoderLayer<R>>,
    norm: BiasFreeLayerNorm<R>,
    max_position_embeddings: usize,
    encoder_hidden_size: usize,
    hidden_size: usize,
}

impl<R: Runtime<DType = DType>> MoonshineDecoder<R> {
    /// Construct and validate a decoder from loaded tensors and layers.
    pub fn new(
        embed_tokens: Tensor<R>,
        pos_emb: Tensor<R>,
        proj_weight: Option<Tensor<R>>,
        layers: Vec<MoonshineDecoderLayer<R>>,
        norm: BiasFreeLayerNorm<R>,
        encoder_hidden_size: usize,
        cfg: &MoonshineDecoderConfig,
    ) -> Result<Self> {
        let hidden_size = cfg.hidden_size;
        let vocab_size = cfg.vocab_size;
        let max_position_embeddings = cfg.max_position_embeddings;

        if layers.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "layers",
                reason: "decoder must have at least one layer".into(),
            });
        }
        check_shape(
            "model.decoder.embed_tokens.weight",
            embed_tokens.shape(),
            &[vocab_size, hidden_size],
        )?;
        check_shape(
            "model.decoder.pos_emb.weight",
            pos_emb.shape(),
            &[max_position_embeddings, encoder_hidden_size],
        )?;

        let expected_dtype = embed_tokens.dtype();
        if !expected_dtype.is_float() {
            return Err(Error::InvalidArgument {
                arg: "embed_tokens",
                reason: format!("expected floating-point embeddings, got {expected_dtype:?}"),
            });
        }
        let expected_device = embed_tokens.device();
        check_dtype_device(
            "model.decoder.pos_emb.weight",
            &pos_emb,
            expected_dtype,
            expected_device,
        )?;
        check_dtype_device(
            "model.decoder.norm.weight",
            norm.weight(),
            expected_dtype,
            expected_device,
        )?;

        let proj_weight_t = if encoder_hidden_size != hidden_size {
            let pw = proj_weight.ok_or_else(|| Error::ModelError {
                reason: format!(
                    "model.decoder.proj.weight is required when encoder_hidden_size ({encoder_hidden_size}) != hidden_size ({hidden_size})"
                ),
            })?;
            check_shape(
                "model.decoder.proj.weight",
                pw.shape(),
                &[hidden_size, encoder_hidden_size],
            )?;
            check_dtype_device(
                "model.decoder.proj.weight",
                &pw,
                expected_dtype,
                expected_device,
            )?;
            Some(transpose_2d_contig(&pw)?)
        } else if let Some(pw) = proj_weight {
            check_shape(
                "model.decoder.proj.weight",
                pw.shape(),
                &[hidden_size, encoder_hidden_size],
            )?;
            check_dtype_device(
                "model.decoder.proj.weight",
                &pw,
                expected_dtype,
                expected_device,
            )?;
            Some(transpose_2d_contig(&pw)?)
        } else {
            None
        };

        for (idx, layer) in layers.iter().enumerate() {
            if layer.hidden_size() != hidden_size {
                return Err(Error::InvalidArgument {
                    arg: "layers",
                    reason: format!(
                        "layer {idx} hidden_size mismatch: expected {hidden_size}, got {}",
                        layer.hidden_size()
                    ),
                });
            }
            if layer.dtype() != expected_dtype {
                return Err(Error::InvalidArgument {
                    arg: "layers",
                    reason: format!(
                        "layer {idx} dtype mismatch: expected {expected_dtype:?}, got {:?}",
                        layer.dtype()
                    ),
                });
            }
            if !layer.device().is_same(expected_device) {
                return Err(Error::InvalidArgument {
                    arg: "layers",
                    reason: format!(
                        "layer {idx} device mismatch: expected {}, got {}",
                        expected_device.name(),
                        layer.device().name()
                    ),
                });
            }
        }

        Ok(Self {
            embed_tokens,
            pos_emb,
            proj_weight_t,
            layers,
            norm,
            max_position_embeddings,
            encoder_hidden_size,
            hidden_size,
        })
    }

    /// Reference to the token embedding matrix `[vocab_size, hidden_size]`.
    pub fn embed_tokens(&self) -> &Tensor<R> {
        &self.embed_tokens
    }

    /// Number of decoder layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Decoder hidden dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Expected encoder hidden dimension before optional projection.
    pub fn encoder_hidden_size(&self) -> usize {
        self.encoder_hidden_size
    }

    /// Parameter dtype of the decoder.
    pub fn dtype(&self) -> DType {
        self.embed_tokens.dtype()
    }

    /// Device holding the decoder weights.
    pub fn device(&self) -> &R::Device {
        self.embed_tokens.device()
    }

    /// Allocate a fresh [`DecoderCache`] matching this decoder's layer count.
    pub fn new_cache(&self, batch: usize) -> DecoderCache<R> {
        DecoderCache::new(self.layers.len(), batch)
    }

    /// Run one decoder forward pass for `input_ids` `[B, S]` returning `[B, S, hidden_size]`.
    pub fn forward<C>(
        &self,
        client: &C,
        input_ids: &Tensor<R>,
        encoder_hidden_states: &Tensor<R>,
        cache: &mut DecoderCache<R>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + UnaryOps<R>,
    {
        let ids_shape = input_ids.shape();
        if ids_shape.len() != 2 || ids_shape[0] == 0 || ids_shape[1] == 0 {
            return Err(Error::InvalidArgument {
                arg: "input_ids",
                reason: format!(
                    "expected [batch, seq_len] with batch > 0 and seq_len > 0, got {ids_shape:?}"
                ),
            });
        }
        let (batch, seq_len) = (ids_shape[0], ids_shape[1]);
        if batch != cache.batch {
            return Err(Error::InvalidArgument {
                arg: "input_ids",
                reason: format!("batch mismatch: cache expects {}, got {batch}", cache.batch),
            });
        }
        if cache.num_layers() != self.layers.len() || cache.cross_kv.len() != self.layers.len() {
            return Err(Error::InvalidArgument {
                arg: "cache",
                reason: format!(
                    "layer count mismatch: expected {}, got self={} cross={}",
                    self.layers.len(),
                    cache.self_kv.len(),
                    cache.cross_kv.len()
                ),
            });
        }

        let projected_enc = if cache.needs_cross_kv() {
            let enc_shape = encoder_hidden_states.shape();
            if enc_shape.len() != 3
                || enc_shape[0] != batch
                || enc_shape[1] == 0
                || enc_shape[2] != self.encoder_hidden_size
            {
                return Err(Error::InvalidArgument {
                    arg: "encoder_hidden_states",
                    reason: format!(
                        "expected [{batch}, enc_len>0, {}], got {enc_shape:?}",
                        self.encoder_hidden_size
                    ),
                });
            }
            let enc_len = enc_shape[1];
            if enc_len > self.max_position_embeddings {
                return Err(Error::InvalidArgument {
                    arg: "encoder_hidden_states",
                    reason: format!(
                        "encoder sequence length {enc_len} exceeds max_position_embeddings {}",
                        self.max_position_embeddings
                    ),
                });
            }
            check_dtype_device(
                "encoder_hidden_states",
                encoder_hidden_states,
                self.dtype(),
                self.device(),
            )?;
            let pos_slice = self
                .pos_emb
                .narrow(0, 0, enc_len)
                .map_err(Error::Numr)?
                .contiguous()
                .map_err(Error::Numr)?;
            let with_pos = client
                .add(encoder_hidden_states, &pos_slice)
                .map_err(Error::Numr)?;
            match &self.proj_weight_t {
                Some(wt) => Some(linear_forward(client, &with_pos, wt, None)?),
                None => Some(with_pos),
            }
        } else {
            None
        };

        let mut h = client
            .embedding_lookup(&self.embed_tokens, input_ids)
            .map_err(Error::Numr)?;
        let pos = cache.pos;
        let next_pos = pos.checked_add(seq_len).ok_or_else(|| Error::ModelError {
            reason: "decoder cache position overflow".into(),
        })?;
        if next_pos > self.max_position_embeddings {
            return Err(Error::InvalidArgument {
                arg: "input_ids",
                reason: format!(
                    "decoder position {next_pos} exceeds max_position_embeddings {}",
                    self.max_position_embeddings
                ),
            });
        }
        let rope_cos_sin = match self.layers.first() {
            Some(first) if first.rope.rotary_dim() > 0 => {
                Some(
                    first
                        .rope
                        .build_cos_sin(client, pos, seq_len, self.dtype(), self.device())?,
                )
            }
            _ => None,
        };
        let rope_ref = rope_cos_sin.as_ref().map(|(c, s)| (c, s));
        for ((layer, self_kv), cross_kv) in self
            .layers
            .iter()
            .zip(cache.self_kv.iter_mut())
            .zip(cache.cross_kv.iter_mut())
        {
            h = layer.forward_with_rope(
                client,
                &h,
                projected_enc.as_ref(),
                pos,
                self_kv,
                cross_kv,
                rope_ref,
            )?;
        }
        cache.pos = next_pos;
        self.norm.forward(client, &h)
    }
}

/// Build the causal `U8` mask `[1, 1, q_len, kv_len]` where `1` means masked out
/// (`k_idx > pos + q_idx`) and `0` means attended.
fn build_causal_mask<R: Runtime<DType = DType>>(
    q_len: usize,
    kv_len: usize,
    pos: usize,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let mut mask = vec![0u8; q_len * kv_len];
    for q in 0..q_len {
        let q_idx = pos + q;
        let row = q * kv_len;
        for k in (q_idx + 1)..kv_len {
            mask[row + k] = 1;
        }
    }
    Tensor::<R>::from_slice(&mask, &[1, 1, q_len, kv_len], device).map_err(Error::Numr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio::moonshine::config::MoonshineRopeParameters;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn tiny_decoder_cfg(
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        partial_rotary_factor: f64,
    ) -> MoonshineDecoderConfig {
        MoonshineDecoderConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            bos_token_id: 1,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            ffn_mult: 4.0,
            head_dim,
            hidden_act: "silu".to_string(),
            hidden_size,
            intermediate_size,
            max_position_embeddings: 32,
            num_attention_heads: num_heads,
            num_hidden_layers: 2,
            num_key_value_heads: num_kv_heads,
            pad_head_dim_to_multiple_of: None,
            rope_parameters: MoonshineRopeParameters {
                partial_rotary_factor,
                rope_theta: 10000.0,
                rope_type: "default".to_string(),
            },
            tie_word_embeddings: false,
            use_cache: true,
            vocab_size: 16,
        }
    }

    fn make_ramp(
        len: usize,
        seed: f64,
        shape: &[usize],
        device: &<CpuRuntime as Runtime>::Device,
    ) -> Tensor<CpuRuntime> {
        let data: Vec<f32> = (0..len)
            .map(|i| (((i as f64) * 0.13 + seed).sin() * 0.25) as f32)
            .collect();
        Tensor::from_slice(&data, shape, device).unwrap()
    }

    fn make_ramp_f64(
        len: usize,
        seed: f64,
        shape: &[usize],
        device: &<CpuRuntime as Runtime>::Device,
    ) -> Tensor<CpuRuntime> {
        let data: Vec<f64> = (0..len)
            .map(|i| ((i as f64) * 0.13 + seed).sin() * 0.25)
            .collect();
        Tensor::from_slice(&data, shape, device).unwrap()
    }

    fn build_decoder_layer(
        cfg: &MoonshineDecoderConfig,
        seed: f64,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> MoonshineDecoderLayer<CpuRuntime> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        MoonshineDecoderLayer::new(
            MoonshineDecoderLayerWeights {
                input_layernorm_weight: Tensor::ones(&[h], DType::F32, device).unwrap(),
                self_q_proj_weight: make_ramp(q_dim * h, seed + 0.1, &[q_dim, h], device),
                self_q_proj_bias: None,
                self_k_proj_weight: make_ramp(kv_dim * h, seed + 0.2, &[kv_dim, h], device),
                self_k_proj_bias: None,
                self_v_proj_weight: make_ramp(kv_dim * h, seed + 0.3, &[kv_dim, h], device),
                self_v_proj_bias: None,
                self_o_proj_weight: make_ramp(h * q_dim, seed + 0.4, &[h, q_dim], device),
                post_attention_layernorm_weight: Tensor::ones(&[h], DType::F32, device).unwrap(),
                enc_q_proj_weight: make_ramp(q_dim * h, seed + 0.5, &[q_dim, h], device),
                enc_q_proj_bias: None,
                enc_k_proj_weight: make_ramp(kv_dim * h, seed + 0.6, &[kv_dim, h], device),
                enc_k_proj_bias: None,
                enc_v_proj_weight: make_ramp(kv_dim * h, seed + 0.7, &[kv_dim, h], device),
                enc_v_proj_bias: None,
                enc_o_proj_weight: make_ramp(h * q_dim, seed + 0.8, &[h, q_dim], device),
                final_layernorm_weight: Tensor::ones(&[h], DType::F32, device).unwrap(),
                fc1_weight: make_ramp(2 * inter * h, seed + 0.9, &[2 * inter, h], device),
                fc1_bias: make_ramp(2 * inter, seed + 1.0, &[2 * inter], device),
                fc2_weight: make_ramp(h * inter, seed + 1.1, &[h, inter], device),
                fc2_bias: make_ramp(h, seed + 1.2, &[h], device),
            },
            cfg,
        )
        .unwrap()
    }

    #[test]
    fn partial_interleaved_rope_exact_and_passthrough() {
        let (client, device) = cpu_setup();
        let head_dim = 40usize;
        let rope = PartialRotaryEmbedding::new(head_dim, 0.8, 10000.0).unwrap();
        assert_eq!(rope.rotary_dim(), 32);

        let data: Vec<f64> = (0..head_dim).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let x = Tensor::<CpuRuntime>::from_slice(&data, &[1, 1, 1, head_dim], &device).unwrap();
        let pos = 3usize;
        let out: Vec<f64> = rope.apply(&client, &x, pos).unwrap().to_vec();

        for k in 0..16 {
            let inv_freq = 1.0 / 10000.0_f64.powf((2 * k) as f64 / 32.0);
            let angle = (pos as f64) * inv_freq;
            let (sin, cos) = angle.sin_cos();
            let x_even = data[2 * k];
            let x_odd = data[2 * k + 1];
            let exp_even = x_even * cos - x_odd * sin;
            let exp_odd = x_odd * cos + x_even * sin;
            assert!((out[2 * k] - exp_even).abs() < 1e-12, "pair {k} even");
            assert!((out[2 * k + 1] - exp_odd).abs() < 1e-12, "pair {k} odd");
        }
        // Passthrough dims [32..40] must remain untouched.
        for d in 32..head_dim {
            assert_eq!(out[d], data[d], "passthrough dim {d}");
        }
    }

    #[test]
    fn decoder_mlp_chunk_order_is_up_then_gate() {
        let (client, device) = cpu_setup();
        // Zero attention weights so only MLP contributes to the residual.
        let h = 2usize;
        let inter = 1usize;
        let cfg = tiny_decoder_cfg(h, inter, 1, 1, 2, 0.0);
        let zeros_hh = Tensor::<CpuRuntime>::zeros(&[h, h], DType::F32, &device).unwrap();
        // fc1 outputs [up, gate] = [3.0, -2.0] via bias, weights = 0.
        let fc1_bias = Tensor::<CpuRuntime>::from_slice(&[3.0f32, -2.0], &[2], &device).unwrap();
        let fc2_weight =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, 0.0], &[h, inter], &device).unwrap();
        let layer = MoonshineDecoderLayer::new(
            MoonshineDecoderLayerWeights {
                input_layernorm_weight: Tensor::ones(&[h], DType::F32, &device).unwrap(),
                self_q_proj_weight: zeros_hh.clone(),
                self_q_proj_bias: None,
                self_k_proj_weight: zeros_hh.clone(),
                self_k_proj_bias: None,
                self_v_proj_weight: zeros_hh.clone(),
                self_v_proj_bias: None,
                self_o_proj_weight: zeros_hh.clone(),
                post_attention_layernorm_weight: Tensor::ones(&[h], DType::F32, &device).unwrap(),
                enc_q_proj_weight: zeros_hh.clone(),
                enc_q_proj_bias: None,
                enc_k_proj_weight: zeros_hh.clone(),
                enc_k_proj_bias: None,
                enc_v_proj_weight: zeros_hh.clone(),
                enc_v_proj_bias: None,
                enc_o_proj_weight: zeros_hh,
                final_layernorm_weight: Tensor::ones(&[h], DType::F32, &device).unwrap(),
                fc1_weight: Tensor::zeros(&[2 * inter, h], DType::F32, &device).unwrap(),
                fc1_bias,
                fc2_weight,
                fc2_bias: Tensor::zeros(&[h], DType::F32, &device).unwrap(),
            },
            &cfg,
        )
        .unwrap();

        let x = Tensor::<CpuRuntime>::zeros(&[1, 1, h], DType::F32, &device).unwrap();
        let enc = Tensor::<CpuRuntime>::zeros(&[1, 1, h], DType::F32, &device).unwrap();
        let mut self_kv = SelfKvCache::empty();
        let mut cross_kv = CrossKvCache::empty();
        let out: Vec<f32> = layer
            .forward(&client, &x, Some(&enc), 0, &mut self_kv, &mut cross_kv)
            .unwrap()
            .to_vec();

        // silu(gate=-2.0) * up=3.0 (NOT silu(3.0) * -2.0).
        let silu_neg2 = -2.0f32 / (1.0 + 2.0f32.exp());
        let expected = silu_neg2 * 3.0;
        assert!(
            (out[0] - expected).abs() < 1e-6,
            "got {}, expected {expected}",
            out[0]
        );
        assert!((out[1]).abs() < 1e-6);
    }

    #[test]
    fn kv_cache_prefill_matches_step_by_step() {
        let (client, device) = cpu_setup();
        let h = 8usize;
        let enc_h = 6usize;
        let cfg = tiny_decoder_cfg(h, 16, 2, 1, 4, 0.5);
        let layers = vec![
            build_decoder_layer(&cfg, 1.0, &device),
            build_decoder_layer(&cfg, 3.0, &device),
        ];
        let decoder = MoonshineDecoder::new(
            make_ramp(cfg.vocab_size * h, 0.1, &[cfg.vocab_size, h], &device),
            make_ramp(
                cfg.max_position_embeddings * enc_h,
                0.2,
                &[cfg.max_position_embeddings, enc_h],
                &device,
            ),
            Some(make_ramp(h * enc_h, 0.3, &[h, enc_h], &device)),
            layers,
            BiasFreeLayerNorm::new(
                Tensor::ones(&[h], DType::F32, &device).unwrap(),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
            enc_h,
            &cfg,
        )
        .unwrap();

        let enc = make_ramp(5 * enc_h, 0.7, &[1, 5, enc_h], &device);
        let tokens = [1i64, 4, 7, 2];

        // Full multi-token prefill [1, 4].
        let mut cache_full = decoder.new_cache(1);
        let ids_full = Tensor::<CpuRuntime>::from_slice(&tokens, &[1, 4], &device).unwrap();
        let out_full: Vec<f32> = decoder
            .forward(&client, &ids_full, &enc, &mut cache_full)
            .unwrap()
            .to_vec();
        assert_eq!(cache_full.pos(), 4);

        // Step-by-step cached decode [1, 1] x 4.
        let mut cache_step = decoder.new_cache(1);
        let mut out_steps = Vec::with_capacity(tokens.len() * h);
        for (i, &tok) in tokens.iter().enumerate() {
            let ids = Tensor::<CpuRuntime>::from_slice(&[tok], &[1, 1], &device).unwrap();
            let step: Vec<f32> = decoder
                .forward(&client, &ids, &enc, &mut cache_step)
                .unwrap()
                .to_vec();
            assert_eq!(cache_step.pos(), i + 1);
            out_steps.extend(step);
        }

        let max_diff = out_full
            .iter()
            .zip(out_steps.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max KV-cache parity diff = {max_diff}");
    }

    #[test]
    fn decoder_runs_in_f64() {
        let (client, device) = cpu_setup();
        let h = 4usize;
        let inter = 8usize;
        let cfg = tiny_decoder_cfg(h, inter, 1, 1, 4, 0.5);
        let layer = MoonshineDecoderLayer::new(
            MoonshineDecoderLayerWeights {
                input_layernorm_weight: Tensor::ones(&[h], DType::F64, &device).unwrap(),
                self_q_proj_weight: make_ramp_f64(h * h, 0.1, &[h, h], &device),
                self_q_proj_bias: None,
                self_k_proj_weight: make_ramp_f64(h * h, 0.2, &[h, h], &device),
                self_k_proj_bias: None,
                self_v_proj_weight: make_ramp_f64(h * h, 0.3, &[h, h], &device),
                self_v_proj_bias: None,
                self_o_proj_weight: make_ramp_f64(h * h, 0.4, &[h, h], &device),
                post_attention_layernorm_weight: Tensor::ones(&[h], DType::F64, &device).unwrap(),
                enc_q_proj_weight: make_ramp_f64(h * h, 0.5, &[h, h], &device),
                enc_q_proj_bias: None,
                enc_k_proj_weight: make_ramp_f64(h * h, 0.6, &[h, h], &device),
                enc_k_proj_bias: None,
                enc_v_proj_weight: make_ramp_f64(h * h, 0.7, &[h, h], &device),
                enc_v_proj_bias: None,
                enc_o_proj_weight: make_ramp_f64(h * h, 0.8, &[h, h], &device),
                final_layernorm_weight: Tensor::ones(&[h], DType::F64, &device).unwrap(),
                fc1_weight: make_ramp_f64(2 * inter * h, 0.9, &[2 * inter, h], &device),
                fc1_bias: make_ramp_f64(2 * inter, 1.0, &[2 * inter], &device),
                fc2_weight: make_ramp_f64(h * inter, 1.1, &[h, inter], &device),
                fc2_bias: make_ramp_f64(h, 1.2, &[h], &device),
            },
            &cfg,
        )
        .unwrap();

        let decoder = MoonshineDecoder::new(
            make_ramp_f64(cfg.vocab_size * h, 0.1, &[cfg.vocab_size, h], &device),
            make_ramp_f64(
                cfg.max_position_embeddings * h,
                0.2,
                &[cfg.max_position_embeddings, h],
                &device,
            ),
            None,
            vec![layer],
            BiasFreeLayerNorm::new(
                Tensor::ones(&[h], DType::F64, &device).unwrap(),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
            h,
            &cfg,
        )
        .unwrap();

        let ids = Tensor::<CpuRuntime>::from_slice(&[1i64, 3], &[1, 2], &device).unwrap();
        let enc = make_ramp_f64(3 * h, 0.5, &[1, 3, h], &device);
        let mut cache = decoder.new_cache(1);
        let out = decoder.forward(&client, &ids, &enc, &mut cache).unwrap();
        assert_eq!(out.dtype(), DType::F64);
        assert_eq!(out.shape(), &[1, 2, h]);
    }
}
