//! Forward pass for inference with a flat (non-paged) KV cache.

use super::super::Llama;
use crate::error::{Error, Result};
use crate::inference::LayeredKvCache;
use crate::model::traits::ModelClient;
use crate::quant::traits::DequantOps;
use numr::autograd::var_add;
use numr::ops::{
    ActivationOps, BinaryOps, CompareOps, ConditionalOps, IndexingOps, ReduceOps, ScalarOps,
    ScatterReduceOp, ShapeOps, TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

impl<R: Runtime<DType = numr::dtype::DType>> Llama<R> {
    /// Forward pass for inference with KV cache.
    ///
    /// Unlike `Model::forward`, this:
    /// - Accepts `Tensor<R>` input (no autograd overhead)
    /// - Uses a KV cache for efficient autoregressive decoding
    /// - Takes a position offset for RoPE
    ///
    /// # Arguments
    /// * `client` - Runtime client
    /// * `input_ids` - Token IDs `[B, S]`
    /// * `kv_cache` - Layered KV cache (one per transformer layer)
    /// * `position` - RoPE position offset (= number of previously decoded tokens)
    ///
    /// # Returns
    /// Logits `[B, S, vocab_size]`
    pub fn forward_with_kv_cache<C>(
        &self,
        client: &C,
        input_ids: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        position: usize,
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
            + DequantOps<R>,
    {
        let profile = std::env::var("BOOSTR_PROFILE").is_ok();
        let device = input_ids.device();
        let rc = R::default_client(device);

        macro_rules! sync_log {
            ($t:expr, $msg:expr) => {
                if profile {
                    rc.synchronize();
                    eprintln!("[profile] {}: {:?}", $msg, $t.elapsed());
                }
            };
        }

        let t = std::time::Instant::now();

        // Embed tokens: [B, S] -> [B, S, hidden]
        let mut hidden = self.embed(client, input_ids)?;
        sync_log!(t, "embed");

        // Transformer blocks with KV cache — deferred residual add fusion
        let mut prev_mlp_out: Option<numr::autograd::Var<R>> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let t_layer = std::time::Instant::now();
            let cache = kv_cache.layer_mut(i).ok_or_else(|| Error::ModelError {
                reason: format!("KV cache missing for layer {i}"),
            })?;
            let (h, mlp_out) = layer.forward_with_kv_cache(
                client,
                &hidden,
                prev_mlp_out.as_ref(),
                &self.rope,
                cache,
                position,
            )?;
            hidden = h;
            prev_mlp_out = Some(mlp_out);
            sync_log!(t_layer, format!("layer {i}"));
        }

        // Final residual add (deferred from last layer) + norm
        let t_norm = std::time::Instant::now();
        if let Some(last_mlp) = prev_mlp_out {
            hidden = var_add(&hidden, &last_mlp, client).map_err(Error::Numr)?;
        }
        hidden = self.norm.forward(client, &hidden)?;
        sync_log!(t_norm, "norm");

        // LM head: [B, S, hidden] -> [B, S, vocab]
        let t_lm = std::time::Instant::now();
        let logits = self.head(client, &hidden)?;
        sync_log!(t_lm, "lm_head");

        if profile {
            eprintln!("[profile] total forward: {:?}", t.elapsed());
        }

        Ok(logits.tensor().clone())
    }

    /// Forward pass from precomputed embeddings `[B, S, hidden_size]` with
    /// optional 4-stream IMROPE `positions` (`[4, S]`) and optional DeepStack
    /// visual feature injection after each decoder layer.
    ///
    /// `deepstack_embeds` is `(per_layer_features, visual_token_indices)` where
    /// `per_layer_features[i]` has shape `[n_vis, hidden_size]` and
    /// `visual_token_indices` has shape `[n_vis]` (I32 or I64 positions in
    /// `0..S`). For each layer `i < per_layer_features.len()`, the visual
    /// features are scatter-added into the hidden state at those positions
    /// right after layer `i`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds_with_kv_cache<C>(
        &self,
        client: &C,
        embeds: &Tensor<R>,
        kv_cache: &mut LayeredKvCache<R>,
        positions: Option<&Tensor<R>>,
        position: usize,
        deepstack_embeds: Option<(&[Tensor<R>], &Tensor<R>)>,
    ) -> Result<Tensor<R>>
    where
        C: ModelClient<R> + TypeConversionOps<R>,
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
            + DequantOps<R>,
    {
        let deepstack_state = match deepstack_embeds {
            Some((ds_layers, vis_indices)) => prepare_deepstack(embeds, ds_layers, vis_indices)?,
            None => None,
        };

        let mut hidden = numr::autograd::Var::new(embeds.clone(), false);
        let mut prev_mlp_out: Option<numr::autograd::Var<R>> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let cache = kv_cache.layer_mut(i).ok_or_else(|| Error::ModelError {
                reason: format!("KV cache missing for layer {i}"),
            })?;
            let (h, mlp_out) = layer.forward_with_kv_cache_and_positions(
                client,
                &hidden,
                prev_mlp_out.as_ref(),
                &self.rope,
                cache,
                position,
                positions,
            )?;
            hidden = h;
            prev_mlp_out = Some(mlp_out);

            if let Some(ds) = &deepstack_state
                && let Some(ds_feat) = ds.layers.get(i)
            {
                let updated =
                    inject_deepstack(client, hidden.tensor(), ds_feat, &ds.idx_expanded, ds.n_vis)?;
                hidden = numr::autograd::Var::new(updated, false);
            }
        }

        if let Some(last_mlp) = prev_mlp_out {
            hidden = var_add(&hidden, &last_mlp, client).map_err(Error::Numr)?;
        }
        hidden = self.norm.forward(client, &hidden)?;
        let logits = self.head(client, &hidden)?;
        Ok(logits.tensor().clone())
    }
}

struct PreparedDeepstack<'a, R: Runtime> {
    layers: &'a [Tensor<R>],
    idx_expanded: Tensor<R>,
    n_vis: usize,
}

/// Validate DeepStack inputs and pre-expand `vis_indices` (`[n_vis]`) once to
/// `[B, n_vis, H]` before the decoder layer loop.
fn prepare_deepstack<'a, R: Runtime<DType = numr::dtype::DType>>(
    embeds: &Tensor<R>,
    ds_layers: &'a [Tensor<R>],
    vis_indices: &Tensor<R>,
) -> Result<Option<PreparedDeepstack<'a, R>>> {
    let h_shape = embeds.shape();
    if h_shape.len() != 3 {
        return Err(Error::InvalidArgument {
            arg: "embeds",
            reason: format!("deepstack inject expects [B, S, H], got {h_shape:?}"),
        });
    }
    let idx_shape = vis_indices.shape();
    if idx_shape.len() != 1 {
        return Err(Error::InvalidArgument {
            arg: "vis_indices",
            reason: format!("deepstack visual_token_indices must be [n_vis], got {idx_shape:?}"),
        });
    }
    let idx_dtype = vis_indices.dtype();
    if !matches!(idx_dtype, numr::dtype::DType::I32 | numr::dtype::DType::I64) {
        return Err(Error::InvalidArgument {
            arg: "vis_indices",
            reason: format!("deepstack visual_token_indices must be I32 or I64, got {idx_dtype:?}"),
        });
    }
    let n_vis = idx_shape[0];
    if n_vis == 0 || ds_layers.is_empty() {
        return Ok(None);
    }
    let (batch, _seq, hidden_size) = (h_shape[0], h_shape[1], h_shape[2]);
    let target = [batch, n_vis, hidden_size];
    let idx_expanded = vis_indices
        .reshape(&[1, n_vis, 1])?
        .broadcast_to(&target)?
        .contiguous()?;
    Ok(Some(PreparedDeepstack {
        layers: ds_layers,
        idx_expanded,
        n_vis,
    }))
}

/// Scatter-add `ds_feat` (`[n_vis, H]`) into `hidden` (`[B, S, H]`) using the
/// pre-expanded `idx_expanded` (`[B, n_vis, H]`).
fn inject_deepstack<R, C>(
    client: &C,
    hidden: &Tensor<R>,
    ds_feat: &Tensor<R>,
    idx_expanded: &Tensor<R>,
    n_vis: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = numr::dtype::DType>,
    C: ModelClient<R> + TypeConversionOps<R>,
    R::Client: IndexingOps<R>,
{
    let h_shape = hidden.shape();
    let (batch, _seq, hidden_size) = (h_shape[0], h_shape[1], h_shape[2]);
    if ds_feat.shape() != [n_vis, hidden_size].as_slice() {
        return Err(Error::InvalidArgument {
            arg: "deepstack_embeds",
            reason: format!(
                "deepstack feature shape {:?} does not match [n_vis={n_vis}, hidden={hidden_size}]",
                ds_feat.shape()
            ),
        });
    }
    let cast_feat;
    let feat = if ds_feat.dtype() != hidden.dtype() {
        cast_feat = client.cast(ds_feat, hidden.dtype()).map_err(Error::Numr)?;
        &cast_feat
    } else {
        ds_feat
    };
    let target = [batch, n_vis, hidden_size];
    let src_expanded = feat
        .reshape(&[1, n_vis, hidden_size])?
        .broadcast_to(&target)?
        .contiguous()?;
    client
        .scatter_reduce(
            hidden,
            1,
            idx_expanded,
            &src_expanded,
            ScatterReduceOp::Sum,
            true,
        )
        .map_err(Error::Numr)
}

#[cfg(test)]
mod tests {
    use super::super::super::Llama;
    use crate::inference::LayeredKvCache;
    use crate::model::config::ModelConfig;
    use crate::model::traits::Model;
    use crate::test_utils::cpu_setup;
    use numr::dtype::DType;
    use numr::runtime::cpu::CpuRuntime;
    use numr::tensor::Tensor;

    fn tiny_config() -> ModelConfig {
        let yaml = r#"
model_type: llama
vocab_size: 32
hidden_size: 16
num_layers: 2
max_seq_len: 32
intermediate_size: 32
rms_norm_eps: 1.0e-5
attention:
  num_heads: 2
  rope_theta: 10000.0
"#;
        serde_saphyr::from_str(yaml).unwrap()
    }

    fn tiny_alibi_config() -> ModelConfig {
        let yaml = r#"
model_type: falcon
vocab_size: 32
hidden_size: 16
num_layers: 2
max_seq_len: 32
intermediate_size: 32
rms_norm_eps: 1.0e-5
attention:
  num_heads: 2
  use_alibi: true
"#;
        serde_saphyr::from_str(yaml).unwrap()
    }

    #[test]
    fn test_llama_forward_with_kv_cache_shape() {
        let (client, device) = cpu_setup();
        let config = tiny_config();
        let model = Llama::<CpuRuntime>::from_config(&config, &device).unwrap();

        let num_kv_heads = config.attention.as_ref().unwrap().kv_heads();
        let head_dim = config
            .attention
            .as_ref()
            .unwrap()
            .head_dim(config.hidden_size);

        let mut kv_cache = LayeredKvCache::<CpuRuntime>::new_positional(
            config.num_layers,
            1,
            num_kv_heads,
            16,
            config.max_seq_len,
            head_dim,
            DType::F32,
            &device,
        )
        .unwrap();

        // Prefill: 4 tokens at position 0
        let input_ids =
            Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2, 3], &[1, 4], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &input_ids, &mut kv_cache, 0)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 4, 32]);
        assert_eq!(kv_cache.seq_len(), 4);

        // Decode: 1 token at position 4
        let next_token = Tensor::<CpuRuntime>::from_slice(&[5i64], &[1, 1], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &next_token, &mut kv_cache, 4)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 1, 32]);
        assert_eq!(kv_cache.seq_len(), 5);

        // Decode another token at position 5
        let next_token = Tensor::<CpuRuntime>::from_slice(&[6i64], &[1, 1], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &next_token, &mut kv_cache, 5)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 1, 32]);
        assert_eq!(kv_cache.seq_len(), 6);
    }

    #[test]
    fn test_llama_kv_cache_gqa() {
        let (client, device) = cpu_setup();
        let yaml = r#"
model_type: llama
vocab_size: 32
hidden_size: 16
num_layers: 1
max_seq_len: 16
intermediate_size: 32
attention:
  num_heads: 4
  num_kv_heads: 2
"#;
        let config: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        let model = Llama::<CpuRuntime>::from_config(&config, &device).unwrap();

        let num_kv_heads = config.attention.as_ref().unwrap().kv_heads();
        let head_dim = config
            .attention
            .as_ref()
            .unwrap()
            .head_dim(config.hidden_size);

        let mut kv_cache = LayeredKvCache::<CpuRuntime>::new_positional(
            config.num_layers,
            1,
            num_kv_heads,
            8,
            config.max_seq_len,
            head_dim,
            DType::F32,
            &device,
        )
        .unwrap();

        // Prefill
        let input_ids = Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2], &[1, 3], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &input_ids, &mut kv_cache, 0)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 3, 32]);

        // Decode
        let next = Tensor::<CpuRuntime>::from_slice(&[3i64], &[1, 1], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &next, &mut kv_cache, 3)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 1, 32]);
        assert_eq!(kv_cache.seq_len(), 4);
    }

    #[test]
    fn test_alibi_kv_cache_shape() {
        let (client, device) = cpu_setup();
        let config = tiny_alibi_config();
        let model = Llama::<CpuRuntime>::from_config(&config, &device).unwrap();

        let num_kv_heads = config.attention.as_ref().unwrap().kv_heads();
        let head_dim = config
            .attention
            .as_ref()
            .unwrap()
            .head_dim(config.hidden_size);

        let mut kv_cache = LayeredKvCache::<CpuRuntime>::new_positional(
            config.num_layers,
            1,
            num_kv_heads,
            16,
            config.max_seq_len,
            head_dim,
            DType::F32,
            &device,
        )
        .unwrap();

        // Prefill: 4 tokens
        let input_ids =
            Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2, 3], &[1, 4], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &input_ids, &mut kv_cache, 0)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 4, 32]);
        assert_eq!(kv_cache.seq_len(), 4);

        // Decode: 1 token
        let next = Tensor::<CpuRuntime>::from_slice(&[5i64], &[1, 1], &device).unwrap();
        let logits = model
            .forward_with_kv_cache(&client, &next, &mut kv_cache, 4)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 1, 32]);
        assert_eq!(kv_cache.seq_len(), 5);
    }

    #[test]
    fn test_llama_forward_embeds_imrope_and_deepstack() {
        use crate::nn::{VarBuilder, VarMap};
        use crate::test_utils::Lcg;

        let (client, device) = cpu_setup();
        let yaml = r#"
model_type: llama
vocab_size: 32
hidden_size: 16
num_layers: 2
max_seq_len: 32
intermediate_size: 32
rms_norm_eps: 1.0e-5
attention:
  num_heads: 2
  rope_theta: 10000.0
  rope_sections: [2, 1, 1, 0]
"#;
        let config: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        let hidden = config.hidden_size;
        let inter = config.intermediate_size();
        let vocab = config.vocab_size;

        let mut rng = Lcg(0x3D1E_2D01);
        let mut map = VarMap::<CpuRuntime>::new();
        map.insert(
            "model.embed_tokens.weight".into(),
            rng.tensor(&device, &[vocab, hidden], 0.25),
        );
        for i in 0..config.num_layers {
            let p = format!("model.layers.{i}");
            map.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, &device).unwrap(),
            );
            map.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, &device).unwrap(),
            );
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                map.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    rng.tensor(&device, &[hidden, hidden], 0.2),
                );
            }
            map.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rng.tensor(&device, &[inter, hidden], 0.2),
            );
            map.insert(
                format!("{p}.mlp.up_proj.weight"),
                rng.tensor(&device, &[inter, hidden], 0.2),
            );
            map.insert(
                format!("{p}.mlp.down_proj.weight"),
                rng.tensor(&device, &[hidden, inter], 0.2),
            );
        }
        map.insert(
            "model.norm.weight".into(),
            Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, &device).unwrap(),
        );
        map.insert(
            "lm_head.weight".into(),
            rng.tensor(&device, &[vocab, hidden], 0.25),
        );

        let mut vb = VarBuilder::new(&mut map, &device);
        let model = Llama::<CpuRuntime>::from_varbuilder(&mut vb, &config).unwrap();
        let num_kv_heads = config.attention.as_ref().unwrap().kv_heads();
        let head_dim = config
            .attention
            .as_ref()
            .unwrap()
            .head_dim(config.hidden_size);

        let new_cache = || {
            LayeredKvCache::<CpuRuntime>::new_positional(
                config.num_layers,
                1,
                num_kv_heads,
                16,
                config.max_seq_len,
                head_dim,
                DType::F32,
                &device,
            )
            .unwrap()
        };

        let seq_len = 4usize;
        let embed_data: Vec<f32> = (0..seq_len * hidden)
            .map(|i| (i as f32 * 0.13).sin())
            .collect();
        let embeds =
            Tensor::<CpuRuntime>::from_slice(&embed_data, &[1, seq_len, hidden], &device).unwrap();

        // Standard 1D fallback when positions is None and deepstack_embeds is None
        // must match forward_with_kv_cache on the embedded tokens.
        let token_ids =
            Tensor::<CpuRuntime>::from_slice(&[1i64, 2, 3, 4], &[1, seq_len], &device).unwrap();
        let token_embeds = model.embed(&client, &token_ids).unwrap().tensor().clone();
        let mut cache_tok = new_cache();
        let out_tok = model
            .forward_with_kv_cache(&client, &token_ids, &mut cache_tok, 0)
            .unwrap();
        let mut cache_emb_1d = new_cache();
        let out_emb_1d = model
            .forward_embeds_with_kv_cache(&client, &token_embeds, &mut cache_emb_1d, None, 0, None)
            .unwrap();
        let tok_vec = out_tok.to_vec::<f32>();
        let emb_1d_vec = out_emb_1d.to_vec::<f32>();
        for (idx, (a, b)) in tok_vec.iter().zip(&emb_1d_vec).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "1D embed forward mismatch at {idx}: {a} vs {b}"
            );
        }

        // [4, seq_len] IMROPE positions: t, h, w, e.
        let pos_data = [
            0i32, 1, 2, 3, // t
            0, 0, 1, 2, // h
            0, 1, 0, 3, // w
            0, 0, 0, 0, // e
        ];
        let positions =
            Tensor::<CpuRuntime>::from_slice(&pos_data, &[4, seq_len], &device).unwrap();

        // Baseline: IMROPE without DeepStack.
        let mut cache_base = new_cache();
        let out_base = model
            .forward_embeds_with_kv_cache(
                &client,
                &embeds,
                &mut cache_base,
                Some(&positions),
                0,
                None,
            )
            .unwrap();
        assert_eq!(out_base.shape(), &[1, seq_len, vocab]);

        // With DeepStack injected at visual token indices [1, 2].
        let vis_indices = Tensor::<CpuRuntime>::from_slice(&[1i32, 2], &[2], &device).unwrap();
        let ds0_data: Vec<f32> = (0..2 * hidden).map(|i| 0.5 + (i as f32) * 0.05).collect();
        let ds1_data: Vec<f32> = (0..2 * hidden).map(|i| -0.3 + (i as f32) * 0.04).collect();
        let ds = vec![
            Tensor::<CpuRuntime>::from_slice(&ds0_data, &[2, hidden], &device).unwrap(),
            Tensor::<CpuRuntime>::from_slice(&ds1_data, &[2, hidden], &device).unwrap(),
        ];
        let mut cache_ds = new_cache();
        let out_ds = model
            .forward_embeds_with_kv_cache(
                &client,
                &embeds,
                &mut cache_ds,
                Some(&positions),
                0,
                Some((&ds, &vis_indices)),
            )
            .unwrap();
        assert_eq!(out_ds.shape(), &[1, seq_len, vocab]);

        let base_vec = out_base.to_vec::<f32>();
        let ds_vec = out_ds.to_vec::<f32>();
        // Token 0 is strictly before visual indices [1, 2] under causal attention.
        for v in 0..vocab {
            assert!(
                (base_vec[v] - ds_vec[v]).abs() < 1e-6,
                "token 0 logit {v} drifted: {} vs {}",
                base_vec[v],
                ds_vec[v]
            );
        }
        // Visual token 1 must change.
        let tok1_diff: f32 = (0..vocab)
            .map(|v| (base_vec[vocab + v] - ds_vec[vocab + v]).abs())
            .sum();
        assert!(
            tok1_diff > 1e-4,
            "expected deepstack to change token 1 logits, got diff {tok1_diff}"
        );

        // Batch = 2 with I64 vis_indices and mismatched ds_feat dtype (F64 -> F32).
        let batch = 2usize;
        let embed_b2: Vec<f32> = (0..batch * seq_len * hidden)
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let embeds_b2 =
            Tensor::<CpuRuntime>::from_slice(&embed_b2, &[batch, seq_len, hidden], &device)
                .unwrap();
        let new_cache_b2 = || {
            LayeredKvCache::<CpuRuntime>::new_positional(
                config.num_layers,
                batch,
                num_kv_heads,
                16,
                config.max_seq_len,
                head_dim,
                DType::F32,
                &device,
            )
            .unwrap()
        };
        let mut cache_b2_base = new_cache_b2();
        let out_b2_base = model
            .forward_embeds_with_kv_cache(
                &client,
                &embeds_b2,
                &mut cache_b2_base,
                Some(&positions),
                0,
                None,
            )
            .unwrap();
        let vis_i64 = Tensor::<CpuRuntime>::from_slice(&[1i64, 2], &[2], &device).unwrap();
        let ds_f64 = vec![
            Tensor::<CpuRuntime>::from_slice(
                &ds0_data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                &[2, hidden],
                &device,
            )
            .unwrap(),
            Tensor::<CpuRuntime>::from_slice(
                &ds1_data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                &[2, hidden],
                &device,
            )
            .unwrap(),
        ];
        let mut cache_b2_ds = new_cache_b2();
        let out_b2_ds = model
            .forward_embeds_with_kv_cache(
                &client,
                &embeds_b2,
                &mut cache_b2_ds,
                Some(&positions),
                0,
                Some((&ds_f64, &vis_i64)),
            )
            .unwrap();
        assert_eq!(out_b2_ds.shape(), &[batch, seq_len, vocab]);
        let b2_base_vec = out_b2_base.to_vec::<f32>();
        let b2_ds_vec = out_b2_ds.to_vec::<f32>();
        for b in 0..batch {
            let row0 = b * seq_len * vocab;
            for v in 0..vocab {
                assert!(
                    (b2_base_vec[row0 + v] - b2_ds_vec[row0 + v]).abs() < 1e-6,
                    "batch {b} token 0 logit {v} drifted"
                );
            }
            let row1 = row0 + vocab;
            let diff: f32 = (0..vocab)
                .map(|v| (b2_base_vec[row1 + v] - b2_ds_vec[row1 + v]).abs())
                .sum();
            assert!(
                diff > 1e-4,
                "expected deepstack I64/F64 cast to change batch {b} token 1 logits, got {diff}"
            );
        }

        // Non-integer vis_indices dtype must be rejected.
        let bad_indices = Tensor::<CpuRuntime>::from_slice(&[1.0f32, 2.0], &[2], &device).unwrap();
        let mut cache_bad = new_cache();
        let err = model
            .forward_embeds_with_kv_cache(
                &client,
                &embeds,
                &mut cache_bad,
                Some(&positions),
                0,
                Some((&ds, &bad_indices)),
            )
            .unwrap_err();
        assert!(matches!(err, crate::error::Error::InvalidArgument { .. }));
    }
}
