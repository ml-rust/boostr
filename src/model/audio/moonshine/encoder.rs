//! Ergodic sliding-window streaming encoder for Moonshine v2 Streaming.
//!
//! Architecture per layer (`model.encoder.layers.{i}`):
//! 1. Pre-norm via [`UnitOffsetLayerNorm`] (`LayerNorm(x, eps=1e-5) * (gamma + 1.0)`).
//! 2. Multi-head / GQA self-attention (no RoPE) with exact per-layer sliding-window
//!    mask `[left, right]`: query `q` attends to key `k` iff
//!    `(dist >= 0 && dist < left) || (dist < 0 && -dist < right)` where `dist = q - k`.
//! 3. Residual add + post-attention [`UnitOffsetLayerNorm`] + MLP (`fc1 -> act -> fc2`).
//! 4. Final [`UnitOffsetLayerNorm`] (`model.encoder.final_norm.gamma`).
//!
//! All math executes via `numr` tensor ops for any `R: Runtime<DType = DType>`
//! and floating-point `DType`, with no host readbacks in forward or streaming paths.

use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, IndexingOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps,
    UnaryOps,
};
use numr::runtime::{Device, Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::MoonshineEncoderConfig;
use crate::model::audio::moonshine::frontend::MoonshineFrontend;

/// Default epsilon for [`UnitOffsetLayerNorm`].
pub const DEFAULT_LAYERNORM_EPS: f64 = 1e-5;

/// Unit-offset LayerNorm matching HF `MoonshineStreamingLayerNorm`:
/// `LayerNorm(elementwise_affine=False, eps)(x) * (gamma + 1.0)`.
pub struct UnitOffsetLayerNorm<R: Runtime<DType = DType>> {
    gamma: Tensor<R>,
    eps: f64,
}

impl<R: Runtime<DType = DType>> UnitOffsetLayerNorm<R> {
    /// Construct from a 1-D scale parameter `gamma` of shape `[hidden_size]`.
    pub fn new(gamma: Tensor<R>, hidden_size: usize, eps: f64) -> Result<Self> {
        if gamma.shape() != [hidden_size] {
            return Err(Error::ModelError {
                reason: format!(
                    "shape mismatch for layer norm gamma: expected [{hidden_size}], got {:?}",
                    gamma.shape()
                ),
            });
        }
        if !gamma.dtype().is_float() {
            return Err(Error::InvalidArgument {
                arg: "gamma",
                reason: format!("expected floating-point gamma, got {:?}", gamma.dtype()),
            });
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument {
                arg: "eps",
                reason: format!("eps must be finite and non-negative, got {eps}"),
            });
        }
        Ok(Self { gamma, eps })
    }

    /// Reference to the stored `gamma` tensor.
    pub fn gamma(&self) -> &Tensor<R> {
        &self.gamma
    }

    /// Apply `(x - mean) * rsqrt(var + eps) * (gamma + 1.0)` along the last axis.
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
        let expected_hidden = self.gamma.shape()[0];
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
        let scale = client.add_scalar(&self.gamma, 1.0).map_err(Error::Numr)?;
        client.mul(&normed, &scale).map_err(Error::Numr)
    }
}

/// Supported feed-forward activation functions for the encoder MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderActivation {
    Gelu,
    Silu,
}

impl EncoderActivation {
    pub fn from_config(name: &str) -> Result<Self> {
        match name {
            "gelu" => Ok(Self::Gelu),
            "silu" => Ok(Self::Silu),
            other => Err(Error::InvalidArgument {
                arg: "hidden_act",
                reason: format!(
                    "unsupported encoder activation '{other}', expected 'gelu' or 'silu'"
                ),
            }),
        }
    }

    pub(super) fn apply<R, C>(&self, client: &C, x: &Tensor<R>) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        C: RuntimeClient<R> + ActivationOps<R>,
    {
        match self {
            Self::Gelu => client.gelu(x).map_err(Error::Numr),
            Self::Silu => client.silu(x).map_err(Error::Numr),
        }
    }
}

/// Weights for one [`MoonshineEncoderLayer`].
pub struct MoonshineEncoderLayerWeights<R: Runtime<DType = DType>> {
    pub input_layernorm_gamma: Tensor<R>,
    pub q_proj_weight: Tensor<R>,
    pub q_proj_bias: Option<Tensor<R>>,
    pub k_proj_weight: Tensor<R>,
    pub k_proj_bias: Option<Tensor<R>>,
    pub v_proj_weight: Tensor<R>,
    pub v_proj_bias: Option<Tensor<R>>,
    pub o_proj_weight: Tensor<R>,
    pub o_proj_bias: Option<Tensor<R>>,
    pub post_attention_layernorm_gamma: Tensor<R>,
    pub fc1_weight: Tensor<R>,
    pub fc1_bias: Tensor<R>,
    pub fc2_weight: Tensor<R>,
    pub fc2_bias: Tensor<R>,
}

/// Single sliding-window Transformer encoder layer.
pub struct MoonshineEncoderLayer<R: Runtime<DType = DType>> {
    input_layernorm: UnitOffsetLayerNorm<R>,
    q_weight_t: Tensor<R>,
    q_bias: Option<Tensor<R>>,
    k_weight_t: Tensor<R>,
    k_bias: Option<Tensor<R>>,
    v_weight_t: Tensor<R>,
    v_bias: Option<Tensor<R>>,
    o_weight_t: Tensor<R>,
    o_bias: Option<Tensor<R>>,
    post_attention_layernorm: UnitOffsetLayerNorm<R>,
    fc1_weight_t: Tensor<R>,
    fc1_bias: Tensor<R>,
    fc2_weight_t: Tensor<R>,
    fc2_bias: Tensor<R>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scaling: f64,
    hidden_act: EncoderActivation,
    sliding_window: [usize; 2],
}

impl<R: Runtime<DType = DType>> MoonshineEncoderLayer<R> {
    /// Construct and check all tensor shapes, dtypes, and devices for one layer.
    pub fn new(
        weights: MoonshineEncoderLayerWeights<R>,
        cfg: &MoonshineEncoderConfig,
        sliding_window: [usize; 2],
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        if h == 0 || inter == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(Error::InvalidArgument {
                arg: "encoder_config",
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
        if sliding_window[0] == 0 {
            return Err(Error::InvalidArgument {
                arg: "sliding_window",
                reason:
                    "left window size must be at least 1 so self-attention never masks dist == 0"
                        .into(),
            });
        }

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let hidden_act = EncoderActivation::from_config(&cfg.hidden_act)?;

        let expected_dtype = weights.q_proj_weight.dtype();
        if !expected_dtype.is_float() {
            return Err(Error::InvalidArgument {
                arg: "weights",
                reason: format!(
                    "expected floating-point weights, got {expected_dtype:?} for 'q_proj.weight'"
                ),
            });
        }
        let expected_device = weights.q_proj_weight.device();

        check_shape("q_proj.weight", weights.q_proj_weight.shape(), &[q_dim, h])?;
        check_shape("k_proj.weight", weights.k_proj_weight.shape(), &[kv_dim, h])?;
        check_shape("v_proj.weight", weights.v_proj_weight.shape(), &[kv_dim, h])?;
        check_shape("o_proj.weight", weights.o_proj_weight.shape(), &[h, q_dim])?;
        check_shape("mlp.fc1.weight", weights.fc1_weight.shape(), &[inter, h])?;
        check_shape("mlp.fc1.bias", weights.fc1_bias.shape(), &[inter])?;
        check_shape("mlp.fc2.weight", weights.fc2_weight.shape(), &[h, inter])?;
        check_shape("mlp.fc2.bias", weights.fc2_bias.shape(), &[h])?;

        for (name, t) in [
            ("input_layernorm.gamma", &weights.input_layernorm_gamma),
            ("k_proj.weight", &weights.k_proj_weight),
            ("v_proj.weight", &weights.v_proj_weight),
            ("o_proj.weight", &weights.o_proj_weight),
            (
                "post_attention_layernorm.gamma",
                &weights.post_attention_layernorm_gamma,
            ),
            ("mlp.fc1.weight", &weights.fc1_weight),
            ("mlp.fc1.bias", &weights.fc1_bias),
            ("mlp.fc2.weight", &weights.fc2_weight),
            ("mlp.fc2.bias", &weights.fc2_bias),
        ] {
            check_dtype_device(name, t, expected_dtype, expected_device)?;
        }

        check_opt_bias(
            "q_proj.bias",
            &weights.q_proj_bias,
            q_dim,
            expected_dtype,
            expected_device,
        )?;
        check_opt_bias(
            "k_proj.bias",
            &weights.k_proj_bias,
            kv_dim,
            expected_dtype,
            expected_device,
        )?;
        check_opt_bias(
            "v_proj.bias",
            &weights.v_proj_bias,
            kv_dim,
            expected_dtype,
            expected_device,
        )?;
        check_opt_bias(
            "o_proj.bias",
            &weights.o_proj_bias,
            h,
            expected_dtype,
            expected_device,
        )?;

        let input_layernorm =
            UnitOffsetLayerNorm::new(weights.input_layernorm_gamma, h, DEFAULT_LAYERNORM_EPS)?;
        let post_attention_layernorm = UnitOffsetLayerNorm::new(
            weights.post_attention_layernorm_gamma,
            h,
            DEFAULT_LAYERNORM_EPS,
        )?;

        Ok(Self {
            input_layernorm,
            q_weight_t: transpose_2d_contig(&weights.q_proj_weight)?,
            q_bias: weights.q_proj_bias,
            k_weight_t: transpose_2d_contig(&weights.k_proj_weight)?,
            k_bias: weights.k_proj_bias,
            v_weight_t: transpose_2d_contig(&weights.v_proj_weight)?,
            v_bias: weights.v_proj_bias,
            o_weight_t: transpose_2d_contig(&weights.o_proj_weight)?,
            o_bias: weights.o_proj_bias,
            post_attention_layernorm,
            fc1_weight_t: transpose_2d_contig(&weights.fc1_weight)?,
            fc1_bias: weights.fc1_bias,
            fc2_weight_t: transpose_2d_contig(&weights.fc2_weight)?,
            fc2_bias: weights.fc2_bias,
            num_heads,
            num_kv_heads,
            head_dim,
            scaling: (head_dim as f64).powf(-0.5),
            hidden_act,
            sliding_window,
        })
    }

    /// Sliding window `[left, right]` for this layer.
    pub fn sliding_window(&self) -> [usize; 2] {
        self.sliding_window
    }

    /// Maximum past context frames needed before each query (`left.saturating_sub(1)`).
    pub fn past_keep(&self) -> usize {
        self.sliding_window[0].saturating_sub(1)
    }

    /// Future lookahead frames required before emitting a query (`right.saturating_sub(1)`).
    pub fn lookahead(&self) -> usize {
        self.sliding_window[1].saturating_sub(1)
    }

    /// Hidden dimension expected by this layer.
    pub fn hidden_size(&self) -> usize {
        self.input_layernorm.gamma().shape()[0]
    }

    /// Parameter dtype of this layer.
    pub fn dtype(&self) -> DType {
        self.input_layernorm.gamma().dtype()
    }

    /// Device holding this layer's weights.
    pub fn device(&self) -> &R::Device {
        self.input_layernorm.gamma().device()
    }

    /// Full-sequence batch forward on `x` of shape `[B, T, H]`.
    pub fn forward<C>(&self, client: &C, x: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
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
        self.forward_windowed(client, x, 0, shape[1])
    }

    /// Windowed forward computing outputs for queries `kv_in[:, q_offset .. q_offset + q_len, :]`
    /// attending over keys/values `kv_in[:, 0 .. kv_len, :]`.
    fn forward_windowed<C>(
        &self,
        client: &C,
        kv_in: &Tensor<R>,
        q_offset: usize,
        q_len: usize,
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
            + UnaryOps<R>,
    {
        let shape = kv_in.shape();
        if shape.len() != 3 || shape[2] != self.hidden_size() {
            return Err(Error::InvalidArgument {
                arg: "kv_in",
                reason: format!(
                    "expected [batch, kv_len, {}], got {shape:?}",
                    self.hidden_size()
                ),
            });
        }
        let (batch, kv_len, hidden) = (shape[0], shape[1], shape[2]);

        let kv_norm = self.input_layernorm.forward(client, kv_in)?;
        let (q_residual, q_norm) = if q_offset == 0 && q_len == kv_len {
            (kv_in.clone(), kv_norm.clone())
        } else {
            (
                kv_in
                    .narrow(1, q_offset, q_len)
                    .map_err(Error::Numr)?
                    .contiguous()
                    .map_err(Error::Numr)?,
                kv_norm
                    .narrow(1, q_offset, q_len)
                    .map_err(Error::Numr)?
                    .contiguous()
                    .map_err(Error::Numr)?,
            )
        };

        let q = linear_forward(client, &q_norm, &self.q_weight_t, self.q_bias.as_ref())?
            .reshape(&[batch, q_len, self.num_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        let k = linear_forward(client, &kv_norm, &self.k_weight_t, self.k_bias.as_ref())?
            .reshape(&[batch, kv_len, self.num_kv_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        let v = linear_forward(client, &kv_norm, &self.v_weight_t, self.v_bias.as_ref())?
            .reshape(&[batch, kv_len, self.num_kv_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        let repeat = self.num_heads / self.num_kv_heads;
        let k = repeat_kv_tensor(client, &k, repeat)?;
        let v = repeat_kv_tensor(client, &v, repeat)?;

        let k_t = k
            .transpose(2, 3)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        let mut scores = client.matmul(&q, &k_t).map_err(Error::Numr)?;
        scores = client
            .mul_scalar(&scores, self.scaling)
            .map_err(Error::Numr)?;

        let mask = build_sliding_window_mask::<R>(
            q_len,
            kv_len,
            q_offset,
            self.sliding_window,
            scores.device(),
        )?;
        scores = client
            .masked_fill(&scores, &mask, f64::NEG_INFINITY)
            .map_err(Error::Numr)?;

        let attn_weights = client.softmax(&scores, -1).map_err(Error::Numr)?;
        let attn_ctx = client
            .matmul(&attn_weights, &v)
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?
            .reshape(&[batch, q_len, self.num_heads * self.head_dim])
            .map_err(Error::Numr)?;

        let attn_out = linear_forward(client, &attn_ctx, &self.o_weight_t, self.o_bias.as_ref())?;
        let h = client.add(&q_residual, &attn_out).map_err(Error::Numr)?;

        let mlp_in = self.post_attention_layernorm.forward(client, &h)?;
        let mlp_mid = linear_forward(client, &mlp_in, &self.fc1_weight_t, Some(&self.fc1_bias))?;
        let mlp_act = self.hidden_act.apply(client, &mlp_mid)?;
        let mlp_out = linear_forward(client, &mlp_act, &self.fc2_weight_t, Some(&self.fc2_bias))?;
        let out = client.add(&h, &mlp_out).map_err(Error::Numr)?;
        debug_assert_eq!(out.shape(), &[batch, q_len, hidden]);
        Ok(out)
    }
}

/// Per-layer rolling context and pending-frame buffer for streaming encoding.
struct LayerCache<R: Runtime<DType = DType>> {
    buf: Option<Tensor<R>>,
    pending_start: usize,
}

impl<R: Runtime<DType = DType>> LayerCache<R> {
    fn empty() -> Self {
        Self {
            buf: None,
            pending_start: 0,
        }
    }
}

/// Streaming state for [`MoonshineEncoder`].
///
/// Carrying this cache across [`MoonshineEncoder::push_features`] calls and
/// finishing with [`MoonshineEncoder::flush`] produces outputs matching batch
/// [`MoonshineEncoder::forward_features`] across arbitrary chunk sizes.
pub struct EncoderCache<R: Runtime<DType = DType>> {
    layers: Vec<LayerCache<R>>,
    batch: usize,
}

impl<R: Runtime<DType = DType>> EncoderCache<R> {
    /// Allocate an empty streaming cache for `num_layers` and `batch`.
    pub fn new(num_layers: usize, batch: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerCache::empty()).collect(),
            batch,
        }
    }

    /// Batch size this cache belongs to.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Number of encoder layers tracked by this cache.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

/// Moonshine v2 Streaming ergodic sliding-window encoder (`model.encoder`).
pub struct MoonshineEncoder<R: Runtime<DType = DType>> {
    embedder: MoonshineFrontend<R>,
    layers: Vec<MoonshineEncoderLayer<R>>,
    final_norm: UnitOffsetLayerNorm<R>,
    hidden_size: usize,
}

impl<R: Runtime<DType = DType>> MoonshineEncoder<R> {
    /// Construct an encoder from loaded embedder, layers, and final norm.
    pub fn new(
        embedder: MoonshineFrontend<R>,
        layers: Vec<MoonshineEncoderLayer<R>>,
        final_norm: UnitOffsetLayerNorm<R>,
    ) -> Result<Self> {
        let hidden_size = embedder.hidden_size();
        if layers.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "layers",
                reason: "encoder must have at least one layer".into(),
            });
        }
        let expected_dtype = embedder.dtype();
        let expected_device = embedder.device();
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
        check_dtype_device(
            "final_norm.gamma",
            final_norm.gamma(),
            expected_dtype,
            expected_device,
        )?;
        Ok(Self {
            embedder,
            layers,
            final_norm,
            hidden_size,
        })
    }

    /// Reference to the 50 Hz raw-audio frontend (`model.encoder.embedder`).
    pub fn embedder(&self) -> &MoonshineFrontend<R> {
        &self.embedder
    }

    /// Encoder hidden dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Number of Transformer layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Parameter dtype of the encoder.
    pub fn dtype(&self) -> DType {
        self.embedder.dtype()
    }

    /// Device holding the encoder weights.
    pub fn device(&self) -> &R::Device {
        self.embedder.device()
    }

    /// Allocate a fresh [`EncoderCache`] matching this encoder's layer count.
    pub fn new_cache(&self, batch: usize) -> EncoderCache<R> {
        EncoderCache::new(self.layers.len(), batch)
    }

    /// Single-shot batch encode from raw audio `[B, T_samples]` -> `[B, T_50hz, H]`.
    pub fn forward<C>(&self, client: &C, audio: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + ConvOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        let features =
            self.embedder
                .forward(client, audio)?
                .ok_or_else(|| Error::InvalidArgument {
                    arg: "audio",
                    reason: "audio input is too short to produce any encoder frames".into(),
                })?;
        self.forward_features(client, &features)
    }

    /// Single-shot batch encode from frontend features `[B, T_50hz, H]` -> `[B, T_50hz, H]`.
    pub fn forward_features<C>(&self, client: &C, features: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        self.validate_features(features, None)?;
        if features.shape()[1] == 0 {
            return Err(Error::InvalidArgument {
                arg: "features",
                reason: "sequence length must be greater than zero for batch forward".into(),
            });
        }
        let mut h = features.clone();
        for layer in &self.layers {
            h = layer.forward(client, &h)?;
        }
        self.final_norm.forward(client, &h)
    }

    /// Stream a chunk of frontend features `[B, chunk_len, H]` through the encoder.
    ///
    /// Returns `Some([B, emitted, H])` whenever one or more frames have complete
    /// lookahead windows across every layer, or `None` while buffering context.
    pub fn push_features<C>(
        &self,
        client: &C,
        features: &Tensor<R>,
        cache: &mut EncoderCache<R>,
    ) -> Result<Option<Tensor<R>>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        self.validate_features(features, Some(cache))?;
        if features.shape()[1] == 0 {
            return Ok(None);
        }

        let mut cur = features.clone();
        for (layer, state) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let Some(next) = push_layer(client, layer, state, &cur)? else {
                return Ok(None);
            };
            cur = next;
        }
        Ok(Some(self.final_norm.forward(client, &cur)?))
    }

    /// Flush all remaining buffered frames at end-of-utterance, truncating right
    /// windows at the sequence boundary to match single-shot [`Self::forward_features`].
    pub fn flush<C>(&self, client: &C, cache: &mut EncoderCache<R>) -> Result<Option<Tensor<R>>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        if cache.layers.len() != self.layers.len() {
            return Err(Error::InvalidArgument {
                arg: "cache",
                reason: format!(
                    "layer count mismatch: expected {}, got {}",
                    self.layers.len(),
                    cache.layers.len()
                ),
            });
        }

        let mut incoming: Option<Tensor<R>> = None;
        for (layer, state) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let pushed = match &incoming {
                Some(t) => push_layer(client, layer, state, t)?,
                None => None,
            };
            let flushed = flush_layer(client, layer, state)?;
            incoming = cat_optional(client, pushed, flushed)?;
        }

        match incoming {
            Some(out) => Ok(Some(self.final_norm.forward(client, &out)?)),
            None => Ok(None),
        }
    }

    fn validate_features(
        &self,
        features: &Tensor<R>,
        cache: Option<&EncoderCache<R>>,
    ) -> Result<()> {
        let shape = features.shape();
        if shape.len() != 3 || shape[2] != self.hidden_size {
            return Err(Error::InvalidArgument {
                arg: "features",
                reason: format!(
                    "expected [batch, seq_len, {}], got {shape:?}",
                    self.hidden_size
                ),
            });
        }
        if features.dtype() != self.dtype() {
            return Err(Error::InvalidArgument {
                arg: "features",
                reason: format!(
                    "dtype mismatch: expected {:?}, got {:?}",
                    self.dtype(),
                    features.dtype()
                ),
            });
        }
        if !features.device().is_same(self.device()) {
            return Err(Error::InvalidArgument {
                arg: "features",
                reason: format!(
                    "device mismatch: expected {}, got {}",
                    self.device().name(),
                    features.device().name()
                ),
            });
        }
        if let Some(c) = cache {
            if c.layers.len() != self.layers.len() {
                return Err(Error::InvalidArgument {
                    arg: "cache",
                    reason: format!(
                        "layer count mismatch: expected {}, got {}",
                        self.layers.len(),
                        c.layers.len()
                    ),
                });
            }
            if shape[0] != c.batch {
                return Err(Error::InvalidArgument {
                    arg: "features",
                    reason: format!("batch mismatch: expected {}, got {}", c.batch, shape[0]),
                });
            }
        }
        Ok(())
    }
}

fn push_layer<R, C>(
    client: &C,
    layer: &MoonshineEncoderLayer<R>,
    state: &mut LayerCache<R>,
    x: &Tensor<R>,
) -> Result<Option<Tensor<R>>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>
        + ActivationOps<R>
        + BinaryOps<R>
        + IndexingOps<R>
        + MatmulOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + UnaryOps<R>,
{
    let combined = match state.buf.take() {
        Some(prev) => client.cat(&[&prev, x], 1).map_err(Error::Numr)?,
        None => x.contiguous().map_err(Error::Numr)?,
    };
    let total_len = combined.shape()[1];
    let lookahead = layer.lookahead();
    let emit_end = total_len.saturating_sub(lookahead);

    if emit_end <= state.pending_start {
        state.buf = Some(combined);
        return Ok(None);
    }

    let q_offset = state.pending_start;
    let q_len = emit_end - q_offset;
    let out = layer.forward_windowed(client, &combined, q_offset, q_len)?;

    let past_keep = layer.past_keep();
    let new_start = emit_end.saturating_sub(past_keep);
    state.pending_start = emit_end - new_start;
    state.buf = Some(
        combined
            .narrow(1, new_start, total_len - new_start)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?,
    );
    Ok(Some(out))
}

fn flush_layer<R, C>(
    client: &C,
    layer: &MoonshineEncoderLayer<R>,
    state: &mut LayerCache<R>,
) -> Result<Option<Tensor<R>>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>
        + ActivationOps<R>
        + BinaryOps<R>
        + IndexingOps<R>
        + MatmulOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + UnaryOps<R>,
{
    let Some(combined) = state.buf.take() else {
        state.pending_start = 0;
        return Ok(None);
    };
    let total_len = combined.shape()[1];
    let q_offset = state.pending_start;
    state.pending_start = 0;

    if q_offset >= total_len {
        return Ok(None);
    }
    let q_len = total_len - q_offset;
    let out = layer.forward_windowed(client, &combined, q_offset, q_len)?;
    Ok(Some(out))
}

fn cat_optional<R, C>(
    client: &C,
    a: Option<Tensor<R>>,
    b: Option<Tensor<R>>,
) -> Result<Option<Tensor<R>>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + ShapeOps<R>,
{
    match (a, b) {
        (Some(ta), Some(tb)) => Ok(Some(client.cat(&[&ta, &tb], 1).map_err(Error::Numr)?)),
        (Some(ta), None) => Ok(Some(ta)),
        (None, Some(tb)) => Ok(Some(tb)),
        (None, None) => Ok(None),
    }
}

/// Build the boolean `U8` mask `[1, 1, q_len, kv_len]` where `1` means **masked out**
/// (disallowed) and `0` means **attended**.
///
/// Exact rule: `dist = (q_offset + q) - kv`; attend iff
/// `(dist >= 0 && dist < left) || (dist < 0 && -dist < right)`.
fn build_sliding_window_mask<R: Runtime<DType = DType>>(
    q_len: usize,
    kv_len: usize,
    q_offset: usize,
    window: [usize; 2],
    device: &R::Device,
) -> Result<Tensor<R>> {
    let left = window[0] as isize;
    let right = window[1] as isize;
    let mut mask = vec![1u8; q_len * kv_len];
    for q in 0..q_len {
        let q_idx = (q_offset + q) as isize;
        let row = q * kv_len;
        for kv in 0..kv_len {
            let dist = q_idx - kv as isize;
            let attend = (dist >= 0 && dist < left) || (dist < 0 && -dist < right);
            if attend {
                mask[row + kv] = 0;
            }
        }
    }
    Tensor::<R>::from_slice(&mask, &[1, 1, q_len, kv_len], device).map_err(Error::Numr)
}

pub(super) fn repeat_kv_tensor<R, C>(client: &C, x: &Tensor<R>, repeat: usize) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + ShapeOps<R>,
{
    if repeat == 1 {
        return Ok(x.clone());
    }
    let shape = x.shape();
    let (b, h_kv, s, d) = (shape[0], shape[1], shape[2], shape[3]);
    let expanded = x
        .contiguous()
        .map_err(Error::Numr)?
        .reshape(&[b, h_kv, 1, s, d])
        .map_err(Error::Numr)?;
    let pieces: Vec<&Tensor<R>> = vec![&expanded; repeat];
    client
        .cat(&pieces, 2)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?
        .reshape(&[b, h_kv * repeat, s, d])
        .map_err(Error::Numr)
}

pub(super) fn linear_forward<R, C>(
    client: &C,
    x: &Tensor<R>,
    weight_t: &Tensor<R>,
    bias: Option<&Tensor<R>>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + BinaryOps<R> + MatmulOps<R>,
{
    let shape = x.shape();
    let last = shape.len() - 1;
    let in_dim = shape[last];
    let out_dim = weight_t.shape()[1];
    let leading: usize = shape[..last].iter().product();
    let flat = x
        .contiguous()
        .map_err(Error::Numr)?
        .reshape(&[leading, in_dim])
        .map_err(Error::Numr)?;
    let mut out = client.matmul(&flat, weight_t).map_err(Error::Numr)?;
    if let Some(b) = bias {
        out = client.add(&out, b).map_err(Error::Numr)?;
    }
    let mut out_shape = shape.to_vec();
    out_shape[last] = out_dim;
    out.reshape(&out_shape).map_err(Error::Numr)
}

pub(super) fn transpose_2d_contig<R: Runtime<DType = DType>>(w: &Tensor<R>) -> Result<Tensor<R>> {
    w.transpose(0, 1)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)
}

pub(super) fn check_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(Error::ModelError {
            reason: format!("shape mismatch for '{name}': expected {expected:?}, got {actual:?}"),
        });
    }
    Ok(())
}

pub(super) fn check_dtype_device<R: Runtime<DType = DType>>(
    name: &str,
    tensor: &Tensor<R>,
    expected_dtype: DType,
    expected_device: &R::Device,
) -> Result<()> {
    if tensor.dtype() != expected_dtype {
        return Err(Error::InvalidArgument {
            arg: "weights",
            reason: format!(
                "dtype mismatch for '{name}': expected {expected_dtype:?}, got {:?}",
                tensor.dtype()
            ),
        });
    }
    if !tensor.device().is_same(expected_device) {
        return Err(Error::InvalidArgument {
            arg: "weights",
            reason: format!(
                "device mismatch for '{name}': expected {}, got {}",
                expected_device.name(),
                tensor.device().name()
            ),
        });
    }
    Ok(())
}

pub(super) fn check_opt_bias<R: Runtime<DType = DType>>(
    name: &str,
    bias: &Option<Tensor<R>>,
    expected_len: usize,
    expected_dtype: DType,
    expected_device: &R::Device,
) -> Result<()> {
    if let Some(b) = bias {
        check_shape(name, b.shape(), &[expected_len])?;
        check_dtype_device(name, b, expected_dtype, expected_device)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio::moonshine::frontend::{CONV_KERNEL_SIZE, MoonshineFrontendWeights};
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn det_vec(n: usize, seed: usize, scale: f64) -> Vec<f32> {
        let mut s = (seed as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f64) / ((1u64 << 31) as f64);
                ((u - 0.5) * 2.0 * scale) as f32
            })
            .collect()
    }

    fn det_tensor_f32(
        shape: &[usize],
        seed: usize,
        scale: f64,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> Tensor<CpuRuntime> {
        let n: usize = shape.iter().product();
        Tensor::from_slice(&det_vec(n, seed, scale), shape, device).unwrap()
    }

    fn det_tensor_f64(
        shape: &[usize],
        seed: usize,
        scale: f64,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> Tensor<CpuRuntime> {
        let n: usize = shape.iter().product();
        let data: Vec<f64> = det_vec(n, seed, scale).into_iter().map(f64::from).collect();
        Tensor::from_slice(&data, shape, device).unwrap()
    }

    fn tiny_encoder_cfg(windows: Vec<[usize; 2]>) -> MoonshineEncoderConfig {
        MoonshineEncoderConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            frame_ms: 5.0,
            head_dim: 4,
            hidden_act: "gelu".to_string(),
            hidden_size: 8,
            intermediate_size: 16,
            max_position_embeddings: 64,
            model_type: "moonshine_streaming_encoder".to_string(),
            num_attention_heads: 2,
            num_hidden_layers: windows.len(),
            num_key_value_heads: 1, // exercise GQA repeat_kv
            sample_rate: 16000,
            sliding_windows: windows,
        }
    }

    fn make_synthetic_encoder(
        cfg: &MoonshineEncoderConfig,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> MoonshineEncoder<CpuRuntime> {
        let h = cfg.hidden_size;
        let mid = h * 2;
        let frame_len = cfg.frame_len().unwrap();
        let embedder = MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k: Tensor::from_slice(&[0.0f32], &[1], device).unwrap(),
                linear_weight: det_tensor_f32(&[h, frame_len], 1, 0.2, device),
                conv1_weight: det_tensor_f32(&[mid, h, CONV_KERNEL_SIZE], 2, 0.2, device),
                conv1_bias: det_tensor_f32(&[mid], 3, 0.05, device),
                conv2_weight: det_tensor_f32(&[h, mid, CONV_KERNEL_SIZE], 4, 0.2, device),
                conv2_bias: det_tensor_f32(&[h], 5, 0.05, device),
            },
            frame_len,
            h,
        )
        .unwrap();

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let layers = cfg
            .sliding_windows
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let s = 100 + i * 20;
                MoonshineEncoderLayer::new(
                    MoonshineEncoderLayerWeights {
                        input_layernorm_gamma: det_tensor_f32(&[h], s + 1, 0.3, device),
                        q_proj_weight: det_tensor_f32(&[q_dim, h], s + 2, 0.25, device),
                        q_proj_bias: None,
                        k_proj_weight: det_tensor_f32(&[kv_dim, h], s + 3, 0.25, device),
                        k_proj_bias: None,
                        v_proj_weight: det_tensor_f32(&[kv_dim, h], s + 4, 0.25, device),
                        v_proj_bias: None,
                        o_proj_weight: det_tensor_f32(&[h, q_dim], s + 5, 0.25, device),
                        o_proj_bias: None,
                        post_attention_layernorm_gamma: det_tensor_f32(&[h], s + 6, 0.3, device),
                        fc1_weight: det_tensor_f32(&[inter, h], s + 7, 0.2, device),
                        fc1_bias: det_tensor_f32(&[inter], s + 8, 0.05, device),
                        fc2_weight: det_tensor_f32(&[h, inter], s + 9, 0.2, device),
                        fc2_bias: det_tensor_f32(&[h], s + 10, 0.05, device),
                    },
                    cfg,
                    w,
                )
                .unwrap()
            })
            .collect();

        let final_norm = UnitOffsetLayerNorm::new(
            det_tensor_f32(&[h], 999, 0.3, device),
            h,
            DEFAULT_LAYERNORM_EPS,
        )
        .unwrap();

        MoonshineEncoder::new(embedder, layers, final_norm).unwrap()
    }

    #[test]
    fn unit_offset_layernorm_matches_formula() {
        let (client, device) = cpu_setup();
        let x_data = [1.0f32, 2.0, 3.0, 4.0, -2.0, 0.5, 1.5, 0.0];
        let g_data = [0.25f32, -0.5, 1.0, 0.0];
        let x = Tensor::from_slice(&x_data, &[1, 2, 4], &device).unwrap();
        let gamma = Tensor::from_slice(&g_data, &[4], &device).unwrap();
        let ln = UnitOffsetLayerNorm::new(gamma, 4, DEFAULT_LAYERNORM_EPS).unwrap();

        let out = ln.forward(&client, &x).unwrap().to_vec::<f32>();
        for row in 0..2 {
            let slice = &x_data[row * 4..(row + 1) * 4];
            let mean = slice.iter().sum::<f32>() / 4.0;
            let var = slice.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
            let inv_std = 1.0 / (var + DEFAULT_LAYERNORM_EPS as f32).sqrt();
            for col in 0..4 {
                let expected = (slice[col] - mean) * inv_std * (g_data[col] + 1.0);
                assert!(
                    (out[row * 4 + col] - expected).abs() < 1e-5,
                    "row={row} col={col}: got {}, expected {expected}",
                    out[row * 4 + col]
                );
            }
        }
    }

    #[test]
    fn sliding_window_mask_exact_semantics() {
        let (_client, device) = cpu_setup();
        let t = 24usize;

        // [16, 4]: attend iff q - 15 <= kv <= q + 3.
        let m_asym = build_sliding_window_mask::<CpuRuntime>(t, t, 0, [16, 4], &device)
            .unwrap()
            .to_vec::<u8>();
        for q in 0..t {
            for kv in 0..t {
                let dist = q as isize - kv as isize;
                let expected_attend = (-3..=15).contains(&dist);
                let is_masked = m_asym[q * t + kv] != 0;
                assert_eq!(
                    !is_masked, expected_attend,
                    "window [16, 4] mismatch at q={q}, kv={kv}"
                );
            }
        }

        // [16, 0]: strictly causal, attend iff q - 15 <= kv <= q.
        let m_causal = build_sliding_window_mask::<CpuRuntime>(t, t, 0, [16, 0], &device)
            .unwrap()
            .to_vec::<u8>();
        for q in 0..t {
            for kv in 0..t {
                let dist = q as isize - kv as isize;
                let expected_attend = (0..=15).contains(&dist);
                let is_masked = m_causal[q * t + kv] != 0;
                assert_eq!(
                    !is_masked, expected_attend,
                    "window [16, 0] mismatch at q={q}, kv={kv}"
                );
            }
        }
    }

    #[test]
    fn streaming_matches_batch_uneven_chunks() {
        let (client, device) = cpu_setup();
        let cfg = tiny_encoder_cfg(vec![[4, 2], [4, 0], [4, 2]]);
        let enc = make_synthetic_encoder(&cfg, &device);
        let features = det_tensor_f32(&[2, 13, cfg.hidden_size], 77, 0.5, &device);

        let batch_out = enc.forward_features(&client, &features).unwrap();
        let mut cache = enc.new_cache(2);
        let mut chunks: Vec<Tensor<CpuRuntime>> = Vec::new();
        let mut offset = 0usize;
        for chunk_len in [1usize, 3, 2, 1, 4, 2] {
            let chunk = features
                .narrow(1, offset, chunk_len)
                .unwrap()
                .contiguous()
                .unwrap();
            offset += chunk_len;
            if let Some(out) = enc.push_features(&client, &chunk, &mut cache).unwrap() {
                chunks.push(out);
            }
        }
        assert_eq!(offset, 13);
        if let Some(tail) = enc.flush(&client, &mut cache).unwrap() {
            chunks.push(tail);
        }

        let refs: Vec<&Tensor<CpuRuntime>> = chunks.iter().collect();
        let stream_out = client.cat(&refs, 1).unwrap();
        assert_eq!(stream_out.shape(), batch_out.shape());

        let a = batch_out.to_vec::<f32>();
        let b = stream_out.to_vec::<f32>();
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "streaming vs batch max_diff={max_diff} exceeds 1e-4"
        );
    }

    #[test]
    fn f64_dtype_runs_cleanly() {
        let (client, device) = cpu_setup();
        let cfg = tiny_encoder_cfg(vec![[4, 2], [4, 0]]);
        let h = cfg.hidden_size;
        let mid = h * 2;
        let frame_len = cfg.frame_len().unwrap();

        let embedder = MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k: Tensor::from_slice(&[0.0f64], &[1], &device).unwrap(),
                linear_weight: det_tensor_f64(&[h, frame_len], 1, 0.2, &device),
                conv1_weight: det_tensor_f64(&[mid, h, CONV_KERNEL_SIZE], 2, 0.2, &device),
                conv1_bias: det_tensor_f64(&[mid], 3, 0.05, &device),
                conv2_weight: det_tensor_f64(&[h, mid, CONV_KERNEL_SIZE], 4, 0.2, &device),
                conv2_bias: det_tensor_f64(&[h], 5, 0.05, &device),
            },
            frame_len,
            h,
        )
        .unwrap();

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let layers = cfg
            .sliding_windows
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let s = 200 + i * 20;
                MoonshineEncoderLayer::new(
                    MoonshineEncoderLayerWeights {
                        input_layernorm_gamma: det_tensor_f64(&[h], s + 1, 0.3, &device),
                        q_proj_weight: det_tensor_f64(&[q_dim, h], s + 2, 0.25, &device),
                        q_proj_bias: None,
                        k_proj_weight: det_tensor_f64(&[kv_dim, h], s + 3, 0.25, &device),
                        k_proj_bias: None,
                        v_proj_weight: det_tensor_f64(&[kv_dim, h], s + 4, 0.25, &device),
                        v_proj_bias: None,
                        o_proj_weight: det_tensor_f64(&[h, q_dim], s + 5, 0.25, &device),
                        o_proj_bias: None,
                        post_attention_layernorm_gamma: det_tensor_f64(&[h], s + 6, 0.3, &device),
                        fc1_weight: det_tensor_f64(&[inter, h], s + 7, 0.2, &device),
                        fc1_bias: det_tensor_f64(&[inter], s + 8, 0.05, &device),
                        fc2_weight: det_tensor_f64(&[h, inter], s + 9, 0.2, &device),
                        fc2_bias: det_tensor_f64(&[h], s + 10, 0.05, &device),
                    },
                    &cfg,
                    w,
                )
                .unwrap()
            })
            .collect();

        let final_norm = UnitOffsetLayerNorm::new(
            det_tensor_f64(&[h], 777, 0.3, &device),
            h,
            DEFAULT_LAYERNORM_EPS,
        )
        .unwrap();
        let enc = MoonshineEncoder::new(embedder, layers, final_norm).unwrap();

        let features = det_tensor_f64(&[1, 7, h], 42, 0.5, &device);
        let out = enc.forward_features(&client, &features).unwrap();
        assert_eq!(out.dtype(), DType::F64);
        assert_eq!(out.shape(), &[1, 7, h]);
        assert!(out.to_vec::<f64>().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_zero_left_window() {
        let (_client, device) = cpu_setup();
        let cfg = tiny_encoder_cfg(vec![[0, 2]]);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let res = MoonshineEncoderLayer::new(
            MoonshineEncoderLayerWeights {
                input_layernorm_gamma: det_tensor_f32(&[h], 1, 0.1, &device),
                q_proj_weight: det_tensor_f32(&[q_dim, h], 2, 0.1, &device),
                q_proj_bias: None,
                k_proj_weight: det_tensor_f32(&[kv_dim, h], 3, 0.1, &device),
                k_proj_bias: None,
                v_proj_weight: det_tensor_f32(&[kv_dim, h], 4, 0.1, &device),
                v_proj_bias: None,
                o_proj_weight: det_tensor_f32(&[h, q_dim], 5, 0.1, &device),
                o_proj_bias: None,
                post_attention_layernorm_gamma: det_tensor_f32(&[h], 6, 0.1, &device),
                fc1_weight: det_tensor_f32(&[inter, h], 7, 0.1, &device),
                fc1_bias: det_tensor_f32(&[inter], 8, 0.05, &device),
                fc2_weight: det_tensor_f32(&[h, inter], 9, 0.1, &device),
                fc2_bias: det_tensor_f32(&[h], 10, 0.05, &device),
            },
            &cfg,
            [0, 2],
        );
        assert!(res.is_err());
    }

    #[test]
    fn empty_push_and_double_flush_return_none() {
        let (client, device) = cpu_setup();
        let cfg = tiny_encoder_cfg(vec![[4, 2], [4, 0]]);
        let enc = make_synthetic_encoder(&cfg, &device);
        let mut cache = enc.new_cache(1);

        let empty = Tensor::zeros(&[1, 0, cfg.hidden_size], DType::F32, &device).unwrap();
        assert!(
            enc.push_features(&client, &empty, &mut cache)
                .unwrap()
                .is_none()
        );

        let features = det_tensor_f32(&[1, 5, cfg.hidden_size], 55, 0.5, &device);
        let _ = enc.push_features(&client, &features, &mut cache).unwrap();
        let _ = enc.flush(&client, &mut cache).unwrap();
        assert!(enc.flush(&client, &mut cache).unwrap().is_none());
    }

    #[test]
    fn short_sequence_below_total_lookahead_flushes_matching_batch() {
        let (client, device) = cpu_setup();
        // Total lookahead = 2 + 1 + 2 = 5, feed only 3 frames.
        let cfg = tiny_encoder_cfg(vec![[4, 3], [4, 2], [4, 3]]);
        let enc = make_synthetic_encoder(&cfg, &device);
        let features = det_tensor_f32(&[1, 3, cfg.hidden_size], 88, 0.5, &device);

        let batch_out = enc.forward_features(&client, &features).unwrap();
        let mut cache = enc.new_cache(1);
        assert!(
            enc.push_features(&client, &features, &mut cache)
                .unwrap()
                .is_none()
        );
        let stream_out = enc.flush(&client, &mut cache).unwrap().unwrap();
        assert_eq!(stream_out.shape(), batch_out.shape());

        let a = batch_out.to_vec::<f32>();
        let b = stream_out.to_vec::<f32>();
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "short flush vs batch max_diff={max_diff} exceeds 1e-4"
        );
    }
}
