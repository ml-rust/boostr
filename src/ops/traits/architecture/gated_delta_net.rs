//! Gated DeltaNet recurrence operations trait
//!
//! The linear-attention recurrence used by Qwen3-Next style hybrid models:
//! a per-head `[S_k, S_v]` state updated by a gated delta rule. Two entry
//! points: a single-token step for decode and a chunked prefill (chunk 64,
//! UT transform) for prompts. `gdn_chunk_backward` gives the gradients of the
//! chunked prefill. All compose numr primitives and run on every backend
//! without device transfers.
//!
//! The math ports `build_delta_net_autoregressive` and
//! `build_delta_net_chunking` from llama.cpp
//! (`src/models/delta-net-base.cpp`) one to one.
//!
//! # State orientation
//!
//! State here is `[batch, H, S_k, S_v]`: row index is the key dimension,
//! column index is the value dimension, so `o = q @ state`, `state += k ⊗ d`
//! with `k` down the rows and `d` along the columns.
//!
//! The fork stores the transpose. In ggml `ne[0]` is the fastest axis and
//! its state is `[S_v, S_v, H_v, n_seqs]`. The autoregressive path contracts
//! `k` against `ne[0]`:
//!
//! ```text
//! sk = ggml_mul     (ctx0, s, k);      // k is [S_k, 1, H, B]: broadcast over ne[1]
//! sk = ggml_sum_rows(ctx0, sk);        // sums ne[0]  -> ne[0] is the k index
//! d  = ggml_sub(ctx0, v, ggml_transpose(ctx0, sk));  // [S_v, 1, H, B]
//! kd = ggml_mul   (ctx0, ggml_repeat(ctx0, k, s), ggml_transpose(ctx0, d));
//! o  = ggml_sum_rows(ctx0, ggml_mul(ctx0, s, q));   // contracts ne[0] with q
//! ```
//!
//! So the fork's state element `[b][h][ne1 = v][ne0 = k]` is this op's
//! `[b][h][k][v]`. Shapes agree because `S_k == S_v`. A state copied from
//! the fork's recurrent cache must be transposed on its last two axes.
//!
//! # Scale
//!
//! `q` is multiplied by `1 / sqrt(S_k)` at the top of both paths, before
//! any use (`q = ggml_scale(ctx0, q, 1.0f / sqrtf(S_k))`). Nothing else is
//! scaled.

use crate::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Gradients of one GDN call. Each field has the shape and dtype of its input.
pub struct GdnGrads<R: Runtime> {
    /// `dL/dq` for the unscaled `q`: `[batch, seq, H, S_k]`.
    pub dq: Tensor<R>,
    /// `dL/dk`: `[batch, seq, H, S_k]`.
    pub dk: Tensor<R>,
    /// `dL/dv`: `[batch, seq, H, S_v]`.
    pub dv: Tensor<R>,
    /// `dL/dg`: `[batch, seq, H]`.
    pub dg: Tensor<R>,
    /// `dL/dbeta`: `[batch, seq, H]`.
    pub dbeta: Tensor<R>,
    /// `dL/dstate` for the initial state: `[batch, H, S_k, S_v]`.
    pub dstate: Tensor<R>,
}

/// Gated DeltaNet recurrence.
///
/// # Layout
///
/// - `q`, `k`: `[batch, seq, H, S_k]`. `H` is the value head count. The
///   caller repeats key heads to match before the call. `k` is L2-normalized
///   by the caller.
/// - `v`: `[batch, seq, H, S_v]`
/// - `g`: `[batch, seq, H]` log decay, `<= 0`
/// - `beta`: `[batch, seq, H]` write strength in `(0, 1)`
/// - `state`: `[batch, H, S_k, S_v]`
///
/// # Returns `(o, state)`
///
/// - `o`: `[batch, seq, H, S_v]`
/// - `state`: `[batch, H, S_k, S_v]` after the last token
///
/// # Per-token math
///
/// ```text
/// S  = S * exp(g)
/// d  = beta * (v - k @ S)
/// S  = S + k^T ⊗ d
/// o  = (q / sqrt(S_k)) @ S
/// ```
pub trait GatedDeltaNetOps<R: Runtime> {
    /// Single-token recurrence. `seq` must be 1.
    fn gdn_step(
        &self,
        q: &Tensor<R>,
        k: &Tensor<R>,
        v: &Tensor<R>,
        g: &Tensor<R>,
        beta: &Tensor<R>,
        state: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>)>;

    /// Chunked prefill over the whole sequence.
    ///
    /// Splits `seq` into chunks of `chunk_size` (the fork uses 64), solves
    /// the intra-chunk delta rule with the UT transform `(I + A)^-1`, and
    /// carries the state across chunks. The sequence is zero-padded to a
    /// chunk multiple; padded tokens have `beta = 0` and `g = 0`, so they
    /// contribute nothing to the state. Output is sliced back to `seq`.
    ///
    /// Same result as `seq` calls to [`gdn_step`](Self::gdn_step) up to
    /// float rounding.
    ///
    /// `segment_ids` (I32 `[batch, seq]`) packs documents into a row. A
    /// document starts where the id differs from the previous one. Exact
    /// masks keep all state inside a document: `state` reaches only the
    /// first document, later ones start from zero, and the returned state
    /// is the last document's. `None`: one document per row.
    #[allow(
        clippy::too_many_arguments,
        reason = "six forward inputs, segment ids and the chunk size"
    )]
    fn gdn_chunk_prefill(
        &self,
        q: &Tensor<R>,
        k: &Tensor<R>,
        v: &Tensor<R>,
        g: &Tensor<R>,
        beta: &Tensor<R>,
        state: &Tensor<R>,
        segment_ids: Option<&Tensor<R>>,
        chunk_size: usize,
    ) -> Result<(Tensor<R>, Tensor<R>)>;

    /// Backward of [`gdn_chunk_prefill`](Self::gdn_chunk_prefill).
    ///
    /// - `q` .. `state`, `segment_ids`, `chunk_size`: the forward arguments.
    ///   With segment ids, no gradient crosses a document start.
    /// - `d_o`: `dL/do`, `[batch, seq, H, S_v]`.
    /// - `d_state_final`: `dL/dstate` of the returned state, `[batch, H, S_k, S_v]`.
    ///   `None` means zero.
    ///
    /// `dq` is the gradient of the unscaled `q`, so it includes the `1 / sqrt(S_k)` factor.
    /// A wrong `d_o` or `d_state_final` shape, or `chunk_size == 0`, is an error.
    #[allow(
        clippy::too_many_arguments,
        reason = "six forward inputs, segment ids, two output gradients and the chunk size"
    )]
    fn gdn_chunk_backward(
        &self,
        q: &Tensor<R>,
        k: &Tensor<R>,
        v: &Tensor<R>,
        g: &Tensor<R>,
        beta: &Tensor<R>,
        state: &Tensor<R>,
        segment_ids: Option<&Tensor<R>>,
        d_o: &Tensor<R>,
        d_state_final: Option<&Tensor<R>>,
        chunk_size: usize,
    ) -> Result<GdnGrads<R>>;

    /// Single-token recurrence from the post-SiLU conv output and the raw
    /// gate projections. `seq` must be 1.
    ///
    /// Runs the whole per-token chain in front of [`gdn_step`](Self::gdn_step):
    ///
    /// ```text
    /// q    = l2_normalize(qkv[.., 0 .. key_dim]         as [B, 1, H_k, S_k], eps)
    /// k    = l2_normalize(qkv[.., key_dim .. 2 key_dim] as [B, 1, H_k, S_k], eps)
    /// v    = qkv[.., 2 key_dim ..]                      as [B, 1, H_v, S_v]
    /// q, k = tiled to H_v heads: value head h_v reads key head h_v % H_k
    /// beta = sigmoid(beta_raw)
    /// g    = ssm_a * softplus(alpha_raw + dt_bias)
    /// ```
    ///
    /// # Layout
    ///
    /// - `qkv`: `[batch, 1, 2 * key_dim + value_dim]`
    /// - `alpha_raw`, `beta_raw`: `[batch, 1, H_v]`
    /// - `dt_bias`, `ssm_a`: `[H_v]`; `ssm_a` holds `-exp(A_log)`
    /// - `state`: `[batch, H_v, S_k, S_v]` with `S_k = key_dim / h_k`,
    ///   `S_v = value_dim / H_v`
    ///
    /// Returns `(o: [batch, 1, H_v, S_v], state: [batch, H_v, S_k, S_v])`.
    /// A backend's fused path returns the same bits as the primitive chain.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_from_conv(
        &self,
        qkv: &Tensor<R>,
        alpha_raw: &Tensor<R>,
        beta_raw: &Tensor<R>,
        dt_bias: &Tensor<R>,
        ssm_a: &Tensor<R>,
        state: &Tensor<R>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<(Tensor<R>, Tensor<R>)>;

    /// Single-token causal depthwise conv1d followed by SiLU, updating
    /// `conv_state` in place.
    ///
    /// # Layout
    ///
    /// - `qkv`: `[batch, 1, qkv_dim]`
    /// - `conv_weight`: `[qkv_dim, 1, kernel_size]`
    /// - `conv_state`: contiguous `[batch, qkv_dim, kernel_size - 1]`
    ///
    /// Shifts each lane's window left by 1, appends `qkv`, writes the updated
    /// window back into `conv_state` in place, and returns `silu(conv_out)` of
    /// shape `[batch, 1, qkv_dim]`.
    fn causal_conv1d_silu_step_inplace(
        &self,
        qkv: &Tensor<R>,
        conv_weight: &Tensor<R>,
        conv_state: &Tensor<R>,
    ) -> Result<Tensor<R>>;

    /// Single-token recurrence from the post-SiLU conv output and the raw
    /// gate projections, updating `state` in place. `seq` must be 1.
    ///
    /// Same math and layout as [`gdn_step_from_conv`](Self::gdn_step_from_conv),
    /// except `state` must be contiguous and is updated in place without
    /// changing its buffer address.
    ///
    /// Returns `o: [batch, 1, H_v, S_v]`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_from_conv_inplace(
        &self,
        qkv: &Tensor<R>,
        alpha_raw: &Tensor<R>,
        beta_raw: &Tensor<R>,
        dt_bias: &Tensor<R>,
        ssm_a: &Tensor<R>,
        state: &Tensor<R>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<Tensor<R>>;
}
