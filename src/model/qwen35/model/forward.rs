//! [`Qwen35Model`] token forward, hidden-state forward, and accessors.
//!
//! The layer walk both forwards run lives in `forward_layers`.

use super::build::Qwen35Model;
use super::forward_layers::AttentionStep;
use crate::error::{Error, Result};
use crate::inference::kv_cache::layered::LayeredKvCacheConfig;
use crate::inference::{LayeredGdnState, LayeredKvCache};
use crate::model::config::{GdnConfig, HybridConfig, Qwen35AttentionConfig, UniversalConfig};
use crate::model::traits::ModelClient;
use crate::nn::RoPE;
use crate::quant::traits::DequantOps;
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, CompareOps, ConditionalOps, ConvOps, IndexingOps, MatmulOps,
    ReduceOps, ScalarOps, ShapeOps, TensorOps, UnaryOps,
};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

impl<R: Runtime<DType = DType>> Qwen35Model<R>
where
    R::Client: IndexingOps<R>,
{
    /// Inference forward: logits `[batch, seq, vocab_size]`.
    ///
    /// `rope_pos` is the IMROPE position of `input_ids[.., 0]`; token `i`
    /// sits at `rope_pos + i` on the `t`, `h` and `w` streams and `0` on
    /// `e`. The KV slot comes from `kv_cache.seq_len()`, so after an image
    /// the two counters differ and the caller passes its own rope counter.
    /// Text-only callers pass `kv_cache.seq_len()`.
    ///
    /// The token path is [`embed_tokens`](Self::embed_tokens) followed by
    /// [`forward_qwen35_embeds`](Self::forward_qwen35_embeds).
    ///
    /// # Errors
    ///
    /// [`Error::ModelError`] when `input_ids` is not `[batch, seq]`, when
    /// `rope_pos + seq` exceeds the rope table, or when `kv_cache` /
    /// `gdn_state` hold fewer layers than the model has of that kind. Block
    /// errors propagate.
    pub fn forward_qwen35<C>(
        &self,
        client: &C,
        input_ids: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
        rope_pos: usize,
    ) -> Result<Tensor<R>>
    where
        C: ModelClient<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ReduceOps<R>
            + IndexingOps<R>
            + ShapeOps<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + UnaryOps<R>
            + CompareOps<R>
            + ConditionalOps<R>
            + ConvOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let shape = input_ids.shape();
        if shape.len() != 2 {
            return Err(Error::ModelError {
                reason: format!("qwen35: input_ids must be [batch, seq], got {shape:?}"),
            });
        }
        let positions = self.text_positions(shape[1], rope_pos, input_ids.device())?;
        let embeds = self.embed_tokens(client, input_ids)?;
        self.forward_qwen35_embeds(client, &embeds, &positions, kv_cache, gdn_state)
    }

    /// Inference forward returning `(logits, normed_hidden_states)` without
    /// re-running the trunk.
    ///
    /// Both tensors have batch and sequence dims `[batch, seq, ..]`:
    /// `logits` is `[batch, seq, vocab_size]` and `normed_hidden_states` is
    /// `[batch, seq, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`forward_qwen35`](Self::forward_qwen35).
    pub fn forward_qwen35_with_hidden<C>(
        &self,
        client: &C,
        input_ids: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        gdn_state: &mut LayeredGdnState<R>,
        rope_pos: usize,
    ) -> Result<(Tensor<R>, Tensor<R>)>
    where
        C: ModelClient<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ReduceOps<R>
            + IndexingOps<R>
            + ShapeOps<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + UnaryOps<R>
            + CompareOps<R>
            + ConditionalOps<R>
            + ConvOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let shape = input_ids.shape();
        if shape.len() != 2 {
            return Err(Error::ModelError {
                reason: format!("qwen35: input_ids must be [batch, seq], got {shape:?}"),
            });
        }
        let positions = self.text_positions(shape[1], rope_pos, input_ids.device())?;
        let embeds = self.embed_tokens(client, input_ids)?;
        self.check_embeds(&embeds, &positions)?;
        let hidden = Var::new(embeds, false);
        let normed_hidden = self.forward_layers(
            client,
            hidden,
            &positions,
            kv_cache,
            gdn_state,
            &AttentionStep::Shared,
        )?;
        let logits = self.logits_from_hidden(client, &normed_hidden)?;
        Ok((logits, normed_hidden.tensor().clone()))
    }

    /// Contextualized hidden states for embedding extraction.
    ///
    /// Runs embed + every block + `output_norm` (no `lm_head`) over fresh
    /// throwaway KV cache and GDN state. Returns `[batch, seq, hidden]`.
    pub fn forward_hidden<C>(&self, client: &C, input_ids: &Tensor<R>) -> Result<Var<R>>
    where
        C: ModelClient<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ReduceOps<R>
            + IndexingOps<R>
            + ShapeOps<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + UnaryOps<R>
            + CompareOps<R>
            + ConditionalOps<R>
            + ConvOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let shape = input_ids.shape();
        if shape.len() != 2 {
            return Err(Error::ModelError {
                reason: format!("qwen35: input_ids must be [batch, seq], got {shape:?}"),
            });
        }
        let (batch, seq_len) = (shape[0], shape[1]);
        let device = input_ids.device();
        let dtype = self.norm.weight().tensor().dtype();

        let kv_config = LayeredKvCacheConfig {
            batch_size: batch,
            num_kv_heads: self.attention_config.num_kv_heads,
            initial_capacity: seq_len,
            max_seq_len: self.config.max_seq_len,
            head_dim: self.attention_config.head_dim,
            dtype,
        };
        let mut kv_cache =
            LayeredKvCache::<R>::new(self.num_attention_layers(), &kv_config, device)?;
        let mut gdn_state = LayeredGdnState::<R>::zeros(
            self.num_gdn_layers(),
            &self.gdn_config,
            batch,
            dtype,
            device,
        )?;
        let positions = self.text_positions(seq_len, 0, device)?;
        let hidden = self.embed_tokens.forward(client, input_ids)?;
        self.forward_layers(
            client,
            hidden,
            &positions,
            &mut kv_cache,
            &mut gdn_state,
            &AttentionStep::Shared,
        )
    }

    /// `lm_head` over an already-normed hidden state, flattened to a plain
    /// tensor. Shared tail of [`forward_qwen35_embeds`](Self::forward_qwen35_embeds)
    /// and the batched decode forward.
    pub(super) fn logits_from_hidden<C>(&self, client: &C, hidden: &Var<R>) -> Result<Tensor<R>>
    where
        C: ModelClient<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ReduceOps<R>
            + IndexingOps<R>
            + ShapeOps<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + UnaryOps<R>
            + CompareOps<R>
            + ConditionalOps<R>
            + ConvOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let logits = self.lm_head.forward(client, hidden)?;
        Ok(logits.tensor().clone())
    }

    pub fn config(&self) -> &UniversalConfig {
        &self.config
    }

    /// The dtype every forward pass computes and returns logits in.
    pub fn dtype(&self) -> DType {
        self.norm.weight().tensor().dtype()
    }

    pub fn gdn_config(&self) -> &GdnConfig {
        &self.gdn_config
    }

    pub fn attention_config(&self) -> &Qwen35AttentionConfig {
        &self.attention_config
    }

    /// Per-layer kind assignment.
    pub fn layers(&self) -> &HybridConfig {
        &self.layers
    }

    /// GDN layer count (for GDN state allocation).
    pub fn num_gdn_layers(&self) -> usize {
        self.layers.ssm_layers.len()
    }

    /// Attention layer count (for KV cache allocation).
    pub fn num_attention_layers(&self) -> usize {
        self.layers.attention_layers.len()
    }

    /// The IMROPE cos/sin table, `[max_seq_len, rope_dim / 2]`.
    pub fn rope(&self) -> &RoPE<R> {
        &self.rope
    }
}

#[cfg(test)]
mod tests {
    use super::super::build::tests::{
        H_KV, HD, HIDDEN, MAX_POS, SEQ, VOCAB, rotated_model, tiny_model,
    };
    use super::*;
    use crate::test_utils::{cpu_setup, tensor_max_abs_diff as max_abs_diff};
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn caches(
        device: &CpuDevice,
        model: &Qwen35Model<CpuRuntime>,
    ) -> (LayeredKvCache<CpuRuntime>, LayeredGdnState<CpuRuntime>) {
        let kv_config = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: H_KV,
            initial_capacity: MAX_POS,
            max_seq_len: MAX_POS,
            head_dim: HD,
            dtype: DType::F32,
        };
        let kv =
            LayeredKvCache::<CpuRuntime>::new(model.num_attention_layers(), &kv_config, device)
                .unwrap();
        let gdn = LayeredGdnState::<CpuRuntime>::zeros(
            model.num_gdn_layers(),
            model.gdn_config(),
            1,
            DType::F32,
            device,
        )
        .unwrap();
        (kv, gdn)
    }

    fn tokens(device: &CpuDevice) -> Tensor<CpuRuntime> {
        let ids: Vec<i64> = (0..SEQ).map(|i| ((i * 5 + 3) % VOCAB) as i64).collect();
        Tensor::<CpuRuntime>::from_slice(&ids, &[1, SEQ], device).unwrap()
    }

    fn run(
        client: &CpuClient,
        model: &Qwen35Model<CpuRuntime>,
        ids: &Tensor<CpuRuntime>,
        kv: &mut LayeredKvCache<CpuRuntime>,
        gdn: &mut LayeredGdnState<CpuRuntime>,
        position: usize,
    ) -> Tensor<CpuRuntime> {
        model
            .forward_qwen35(client, ids, kv, gdn, position)
            .unwrap()
    }

    #[test]
    fn logits_shape() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0010);
        let (mut kv, mut gdn) = caches(&device, &model);
        let logits = run(&client, &model, &tokens(&device), &mut kv, &mut gdn, 0);
        assert_eq!(logits.shape(), &[1, SEQ, VOCAB]);
        assert!(logits.to_vec::<f32>().iter().all(|v| v.is_finite()));
        assert_eq!(kv.seq_len(), SEQ);
    }

    /// Prefill of 7 tokens equals prefill of 4 then 3 decode steps through
    /// the same KV cache and GDN state.
    #[test]
    fn prefill_matches_prefill_then_decode() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0011);
        let ids = tokens(&device);

        let (mut kv, mut gdn) = caches(&device, &model);
        let full = run(&client, &model, &ids, &mut kv, &mut gdn, 0);

        let (mut kv, mut gdn) = caches(&device, &model);
        let head = ids.narrow(1, 0, 4).unwrap().contiguous().unwrap();
        let mut parts = vec![run(&client, &model, &head, &mut kv, &mut gdn, 0)];
        for t in 4..SEQ {
            let step = ids.narrow(1, t, 1).unwrap().contiguous().unwrap();
            parts.push(run(&client, &model, &step, &mut kv, &mut gdn, t));
        }
        let refs: Vec<&Tensor<CpuRuntime>> = parts.iter().collect();
        let stepped = client.cat(&refs, 1).unwrap();

        let diff = max_abs_diff(&full, &stepped);
        assert!(diff < 1e-4, "logits diff {diff}");
    }

    #[test]
    fn rope_pos_beyond_table_is_an_error() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0012);
        let (mut kv, mut gdn) = caches(&device, &model);
        let ids = tokens(&device);
        assert!(
            model
                .forward_qwen35(&client, &ids, &mut kv, &mut gdn, MAX_POS - SEQ + 1)
                .is_err()
        );
    }

    /// The rope position is independent of the KV slot: decoding at a rope
    /// position ahead of the cache length runs and differs from the aligned
    /// decode.
    #[test]
    fn rope_pos_decoupled_from_kv_slot() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0015);
        let ids = tokens(&device);
        let head = ids.narrow(1, 0, 4).unwrap().contiguous().unwrap();
        let step = ids.narrow(1, 4, 1).unwrap().contiguous().unwrap();

        let (mut kv_a, mut gdn_a) = caches(&device, &model);
        run(&client, &model, &head, &mut kv_a, &mut gdn_a, 0);
        let aligned = run(&client, &model, &step, &mut kv_a, &mut gdn_a, 4);

        let (mut kv_b, mut gdn_b) = caches(&device, &model);
        run(&client, &model, &head, &mut kv_b, &mut gdn_b, 0);
        let shifted = run(&client, &model, &step, &mut kv_b, &mut gdn_b, 7);

        assert_eq!(kv_a.seq_len(), 5);
        assert_eq!(kv_b.seq_len(), 5);
        assert!(max_abs_diff(&aligned, &shifted) > 1e-6);
    }

    /// Same weights wrapped as `Rotated` linears run, and the output differs
    /// from the `Plain` wrapping — the rotation is applied, not skipped.
    #[test]
    fn rotated_linears_change_output() {
        let (client, device) = cpu_setup();
        let plain = tiny_model(&device, 0x3535_0013);
        let rotated = rotated_model(&device, 0x3535_0013);
        let ids = tokens(&device);
        let (mut kv_a, mut gdn_a) = caches(&device, &plain);
        let (mut kv_b, mut gdn_b) = caches(&device, &rotated);
        let a = run(&client, &plain, &ids, &mut kv_a, &mut gdn_a, 0);
        let b = run(&client, &rotated, &ids, &mut kv_b, &mut gdn_b, 0);
        assert_eq!(b.shape(), &[1, SEQ, VOCAB]);
        assert!(b.to_vec::<f32>().iter().all(|v| v.is_finite()));
        assert!(max_abs_diff(&a, &b) > 1e-4);
    }

    #[test]
    fn forward_hidden_matches_prefill_before_lm_head() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0014);
        let ids = tokens(&device);
        let hidden = model.forward_hidden(&client, &ids).unwrap();
        assert_eq!(hidden.shape(), &[1, SEQ, HIDDEN]);

        let (mut kv, mut gdn) = caches(&device, &model);
        let logits = run(&client, &model, &ids, &mut kv, &mut gdn, 0);
        let from_hidden = model.lm_head.forward(&client, &hidden).unwrap();
        assert!(max_abs_diff(&logits, from_hidden.tensor()) < 1e-5);
    }

    #[test]
    fn forward_qwen35_with_hidden_matches_separate_outputs() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device, 0x3535_0016);
        let ids = tokens(&device);

        let (mut kv_a, mut gdn_a) = caches(&device, &model);
        let (logits_both, hidden_both) = model
            .forward_qwen35_with_hidden(&client, &ids, &mut kv_a, &mut gdn_a, 0)
            .unwrap();
        assert_eq!(logits_both.shape(), &[1, SEQ, VOCAB]);
        assert_eq!(hidden_both.shape(), &[1, SEQ, HIDDEN]);

        let (mut kv_b, mut gdn_b) = caches(&device, &model);
        let logits_only = run(&client, &model, &ids, &mut kv_b, &mut gdn_b, 0);
        let hidden_only = model.forward_hidden(&client, &ids).unwrap();

        assert!(max_abs_diff(&logits_both, &logits_only) < 1e-5);
        assert!(max_abs_diff(&hidden_both, hidden_only.tensor()) < 1e-5);
    }
}
