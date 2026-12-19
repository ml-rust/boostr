//! Multi-Token Prediction (MTP) head for Qwen3.5.
//!
//! For one draft step:
//!
//! ```text
//! e   = pre_fc_norm_embedding(next_token_embeds)
//! h   = pre_fc_norm_hidden(prev_hidden)
//! x   = fc(cat([e, h], dim = -1))           // [2 * hidden_size -> hidden_size]
//! for layer in layers:
//!     h_a = x + layer.mixer(layer.attn_norm(x))
//!     x   = h_a + layer.mlp(layer.post_attention_norm(h_a))
//! out = norm(x)                             // ready for shared lm_head
//! ```
//!
//! Returns `(mtp_hidden, mtp_normed_hidden)` so callers can project
//! `mtp_normed_hidden` with the model's shared `lm_head` and chain
//! `mtp_hidden` into the next speculative depth.

use super::model::{Attach, Qwen35AttentionLayer, attention_layer, ffn_residual, rms_norm};
use crate::error::{Error, Result};
use crate::inference::LayeredKvCache;
use crate::model::config::UniversalConfig;
use crate::model::traits::ModelClient;
use crate::nn::{MaybeQuantLinear, RmsNorm, RoPE, VarBuilder};
use crate::quant::traits::DequantOps;
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, CompareOps, ConditionalOps, IndexingOps, MatmulOps, ReduceOps,
    ScalarOps, ShapeOps, TensorOps, UnaryOps,
};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Qwen3.5 multi-token prediction head (`mtp.*`).
pub struct Qwen35MtpHead<R: Runtime> {
    pub(crate) pre_fc_norm_embedding: RmsNorm<R>,
    pub(crate) pre_fc_norm_hidden: RmsNorm<R>,
    pub(crate) fc: MaybeQuantLinear<R>,
    pub(crate) layers: Vec<Qwen35AttentionLayer<R>>,
    pub(crate) norm: RmsNorm<R>,
    pub(crate) rope: RoPE<R>,
    pub(crate) hidden_size: usize,
}

impl<R: Runtime<DType = DType>> Qwen35MtpHead<R> {
    /// Construct an MTP head from pre-built components.
    ///
    /// # Errors
    ///
    /// [`Error::ModelError`] when `layers` is empty or `fc` is not
    /// `[hidden_size, 2 * hidden_size]`.
    pub fn new(
        pre_fc_norm_embedding: RmsNorm<R>,
        pre_fc_norm_hidden: RmsNorm<R>,
        fc: MaybeQuantLinear<R>,
        layers: Vec<Qwen35AttentionLayer<R>>,
        norm: RmsNorm<R>,
        rope: RoPE<R>,
        hidden_size: usize,
    ) -> Result<Self> {
        if layers.is_empty() {
            return Err(Error::ModelError {
                reason: "qwen35 mtp: requires at least one attention layer".into(),
            });
        }
        let want_fc = [hidden_size, 2 * hidden_size];
        if fc.shape() != want_fc.as_slice() {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen35 mtp: fc.weight shape is {:?}, expected {want_fc:?}",
                    fc.shape()
                ),
            });
        }
        Ok(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            layers,
            norm,
            rope,
            hidden_size,
        })
    }

    /// Load `mtp.*` tensors from a root-scoped `VarBuilder`.
    ///
    /// Expects `mtp.pre_fc_norm_embedding.weight`,
    /// `mtp.pre_fc_norm_hidden.weight`, `mtp.fc.weight`, `mtp.layers.0.*`,
    /// and `mtp.norm.weight` in the `qwen35` loader layout.
    ///
    /// # Errors
    ///
    /// [`Error::ModelError`] when `config` lacks `qwen35_attention`, a
    /// required tensor is missing or malformed, or no `mtp.layers.*` exist.
    pub fn from_varbuilder(vb: &mut VarBuilder<R>, config: &UniversalConfig) -> Result<Self> {
        let attention_config =
            config
                .qwen35_attention
                .as_ref()
                .ok_or_else(|| Error::ModelError {
                    reason: "qwen35 mtp requires a qwen35_attention config".into(),
                })?;
        let eps = config.rms_norm_eps as f32;
        let device = vb.device().clone();
        let attach = Attach::<R>::new(None, &device);
        let rope = attention_config.rope_table::<R>(config.max_seq_len, &device)?;

        let mut mtp_vb = vb.pp("mtp");
        let pre_fc_norm_embedding = rms_norm(&mut mtp_vb, "pre_fc_norm_embedding.weight", eps)?;
        let pre_fc_norm_hidden = rms_norm(&mut mtp_vb, "pre_fc_norm_hidden.weight", eps)?;
        let fc = mtp_vb.take_maybe_quant_linear("fc.weight", None)?;

        let mut layers = Vec::new();
        let mut idx = 0usize;
        while mtp_vb.contains(&format!("layers.{idx}.input_layernorm.weight")) {
            let mut layers_vb = mtp_vb.pp("layers");
            let mut layer_vb = layers_vb.pp(&idx.to_string());
            let layer = attention_layer(&mut layer_vb, &attach, idx, attention_config, eps)?;
            layers.push(layer);
            idx += 1;
        }
        let norm = rms_norm(&mut mtp_vb, "norm.weight", eps)?;

        Self::new(
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            layers,
            norm,
            rope,
            config.hidden_size,
        )
    }

    /// Number of MTP transformer layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Run one MTP draft step.
    ///
    /// Takes `next_token_embeds` `[batch, seq, hidden_size]` and `prev_hidden`
    /// `[batch, seq, hidden_size]`, updates `kv_cache`, and returns
    /// `(mtp_hidden, mtp_normed_hidden)`, each `[batch, seq, hidden_size]`.
    ///
    /// # Errors
    ///
    /// [`Error::ModelError`] on mismatched input shapes, `position + seq`
    /// exceeding the RoPE table, or missing KV cache layers.
    pub fn forward_step<C>(
        &self,
        next_token_embeds: &Tensor<R>,
        prev_hidden: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        position: usize,
        client: &C,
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
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let e_shape = next_token_embeds.shape();
        let h_shape = prev_hidden.shape();
        if e_shape.len() != 3 || e_shape[2] != self.hidden_size {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen35 mtp: next_token_embeds must be [batch, seq, {}], got {e_shape:?}",
                    self.hidden_size
                ),
            });
        }
        if h_shape != e_shape {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen35 mtp: prev_hidden shape {h_shape:?} must match next_token_embeds {e_shape:?}"
                ),
            });
        }
        let seq = e_shape[1];
        let max_pos = self.rope.cos_cache().shape()[0];
        if position.checked_add(seq).is_none_or(|end| end > max_pos) {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen35 mtp: positions {position}..{} exceed the rope table of {max_pos}",
                    position.saturating_add(seq)
                ),
            });
        }

        let mut pos_data = Vec::with_capacity(4 * seq);
        for _ in 0..3 {
            pos_data.extend((0..seq).map(|i| (position + i) as i32));
        }
        pos_data.resize(4 * seq, 0);
        let positions = Tensor::<R>::from_slice(&pos_data, &[4, seq], next_token_embeds.device())?;

        let normed_embed = self
            .pre_fc_norm_embedding
            .forward(client, &Var::new(next_token_embeds.clone(), false))?;
        let normed_hidden = self
            .pre_fc_norm_hidden
            .forward(client, &Var::new(prev_hidden.clone(), false))?;

        let concat = client
            .cat(&[normed_embed.tensor(), normed_hidden.tensor()], 2)
            .map_err(Error::Numr)?;
        let mut hidden = self.fc.forward(client, &Var::new(concat, false))?;

        for (i, layer) in self.layers.iter().enumerate() {
            let cache = kv_cache.layer_mut(i).ok_or_else(|| Error::ModelError {
                reason: format!("qwen35 mtp: KV cache missing for layer {i}"),
            })?;
            let normed = layer.attn_norm.forward(client, &hidden)?;
            let mixed = layer
                .mixer
                .forward(client, &normed, &self.rope, &positions, cache)?;
            hidden = ffn_residual(
                client,
                &hidden,
                &mixed,
                &layer.post_attention_norm,
                &layer.mlp,
            )?;
        }

        let normed_out = self.norm.forward(client, &hidden)?;
        Ok((hidden.tensor().clone(), normed_out.tensor().clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::kv_cache::layered::LayeredKvCacheConfig;
    use crate::model::qwen35::model::tiny_config;
    use crate::nn::VarMap;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn insert(map: &mut VarMap<CpuRuntime>, device: &CpuDevice, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
        map.insert(
            name.into(),
            Tensor::<CpuRuntime>::from_slice(&data, shape, device).unwrap(),
        );
    }

    fn fill_mtp(map: &mut VarMap<CpuRuntime>, device: &CpuDevice, config: &UniversalConfig) {
        let attn = config.qwen35_attention.as_ref().unwrap();
        let h = config.hidden_size;
        let inter = config.intermediate_size();
        insert(map, device, "mtp.pre_fc_norm_embedding.weight", &[h]);
        insert(map, device, "mtp.pre_fc_norm_hidden.weight", &[h]);
        insert(map, device, "mtp.fc.weight", &[h, 2 * h]);
        insert(map, device, "mtp.norm.weight", &[h]);

        let p = "mtp.layers.0";
        insert(map, device, &format!("{p}.input_layernorm.weight"), &[h]);
        insert(
            map,
            device,
            &format!("{p}.post_attention_layernorm.weight"),
            &[h],
        );
        insert(
            map,
            device,
            &format!("{p}.mlp.gate_proj.weight"),
            &[inter, h],
        );
        insert(map, device, &format!("{p}.mlp.up_proj.weight"), &[inter, h]);
        insert(
            map,
            device,
            &format!("{p}.mlp.down_proj.weight"),
            &[h, inter],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.q_proj.weight"),
            &[attn.q_gate_dim(), h],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.k_proj.weight"),
            &[attn.kv_dim(), h],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.v_proj.weight"),
            &[attn.kv_dim(), h],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.o_proj.weight"),
            &[h, attn.q_dim()],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.q_norm.weight"),
            &[attn.head_dim],
        );
        insert(
            map,
            device,
            &format!("{p}.self_attn.k_norm.weight"),
            &[attn.head_dim],
        );
    }

    fn make_kv(
        device: &CpuDevice,
        config: &UniversalConfig,
        num_layers: usize,
    ) -> LayeredKvCache<CpuRuntime> {
        let attn = config.qwen35_attention.as_ref().unwrap();
        let kv_config = LayeredKvCacheConfig {
            batch_size: 1,
            num_kv_heads: attn.num_kv_heads,
            initial_capacity: config.max_seq_len,
            max_seq_len: config.max_seq_len,
            head_dim: attn.head_dim,
            dtype: DType::F32,
        };
        LayeredKvCache::<CpuRuntime>::new(num_layers, &kv_config, device).unwrap()
    }

    #[test]
    fn mtp_head_forward_step_is_finite_and_deterministic() {
        let (client, device) = cpu_setup();
        let config = tiny_config();
        let mut map = VarMap::<CpuRuntime>::new();
        fill_mtp(&mut map, &device, &config);
        let mut vb = VarBuilder::new(&mut map, &device);
        let head = Qwen35MtpHead::<CpuRuntime>::from_varbuilder(&mut vb, &config).unwrap();
        assert_eq!(head.num_layers(), 1);
        assert_eq!(map.len(), 0, "mtp loader left tensors behind");

        let h = config.hidden_size;
        let v = config.vocab_size;
        let embeds_data: Vec<f32> = (0..2 * h).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let prev_data: Vec<f32> = (0..2 * h).map(|i| (i as f32) * -0.04 + 0.2).collect();
        let embeds = Tensor::<CpuRuntime>::from_slice(&embeds_data, &[1, 2, h], &device).unwrap();
        let prev = Tensor::<CpuRuntime>::from_slice(&prev_data, &[1, 2, h], &device).unwrap();

        let lm_head_w: Vec<f32> = (0..v * h).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
        let lm_head = crate::nn::Linear::new(
            Tensor::<CpuRuntime>::from_slice(&lm_head_w, &[v, h], &device).unwrap(),
            None,
            false,
        );

        let mut kv_a = make_kv(&device, &config, head.num_layers());
        let (hidden_a, normed_a) = head
            .forward_step(&embeds, &prev, &mut kv_a, 0, &client)
            .unwrap();
        assert_eq!(hidden_a.shape(), &[1, 2, h]);
        assert_eq!(normed_a.shape(), &[1, 2, h]);
        assert!(hidden_a.to_vec::<f32>().iter().all(|x| x.is_finite()));
        assert!(normed_a.to_vec::<f32>().iter().all(|x| x.is_finite()));

        let logits_a = lm_head
            .forward(&client, &Var::new(normed_a, false))
            .unwrap();
        assert_eq!(logits_a.shape(), &[1, 2, v]);
        assert!(
            logits_a
                .tensor()
                .to_vec::<f32>()
                .iter()
                .all(|x| x.is_finite())
        );

        let mut kv_b = make_kv(&device, &config, head.num_layers());
        let (hidden_b, normed_b) = head
            .forward_step(&embeds, &prev, &mut kv_b, 0, &client)
            .unwrap();
        let logits_b = lm_head
            .forward(&client, &Var::new(normed_b, false))
            .unwrap();

        assert_eq!(hidden_a.to_vec::<f32>(), hidden_b.to_vec::<f32>());
        assert_eq!(
            logits_a.tensor().to_vec::<f32>(),
            logits_b.tensor().to_vec::<f32>()
        );
    }
}
