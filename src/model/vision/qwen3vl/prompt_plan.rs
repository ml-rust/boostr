//! Prompt embedding and 3D M-RoPE / DeepStack planner for Qwen3-VL.
//!
//! Reuses [`plan_positions_only`] from `qwen35::multimodal::layout` for
//! segment layout and 4-stream IMROPE position indices, then splices text
//! token embeddings from [`Llama::forward_embed`] with visual embeddings and
//! per-layer DeepStack features.

use crate::error::{Error, Result};
use crate::model::llama::Llama;
use crate::model::qwen35::multimodal::layout::{
    ImageGrid, Segment, VisionMarkers, plan_positions_only,
};
use crate::model::qwen35::multimodal::splice::ImageEmbeds;
use crate::model::traits::{Model, ModelClient};
use numr::dtype::DType;
use numr::ops::{IndexingOps, ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Expanded prompt embeddings, IMROPE positions, and DeepStack injection
/// tensors ready for [`Llama::forward_embeds_with_kv_cache`].
pub struct Qwen3VlPromptPlan<R: Runtime> {
    /// Spliced prompt embeddings `[1, seq_len, hidden]`.
    pub embeds: Tensor<R>,
    /// 4-stream IMROPE positions `[4, seq_len]` (`I32`).
    pub positions: Tensor<R>,
    /// Expanded row indices of every visual token in `0..seq_len`, `[n_vis]` (`I32`).
    pub visual_token_indices: Tensor<R>,
    /// Per-layer DeepStack visual features, each `[n_vis, hidden]`.
    /// Empty when no DeepStack taps are provided.
    pub deepstack_layers: Vec<Tensor<R>>,
    /// RoPE position of the token that follows the prompt.
    pub next_rope_pos: usize,
    /// Number of rows in the expanded sequence.
    pub seq_len: usize,
}

impl<R: Runtime<DType = DType>> Qwen3VlPromptPlan<R>
where
    R::Client: IndexingOps<R> + ScalarOps<R> + TensorOps<R>,
{
    /// Build a prompt plan from token ids, encoded images (with optional
    /// per-layer DeepStack features), and Qwen3-VL vision marker ids.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ModelError`] when:
    /// - placeholder and image counts differ, or a placeholder is not bracketed
    ///   by `markers.vision_start` and `markers.vision_end`,
    /// - positions exceed the model's RoPE table,
    /// - images have mismatched `deepstack.len()`,
    /// - any image embedding or DeepStack tensor does not match
    ///   `[grid.n_tokens(), hidden]`,
    /// - image embedding or DeepStack dtype differs from expected dtype, or
    /// - the prompt has no tokens and no images.
    pub fn build<C>(
        llama: &Llama<R>,
        client: &C,
        prompt_tokens: &[u32],
        images: &[(ImageEmbeds<R>, Vec<Tensor<R>>)],
        markers: VisionMarkers,
    ) -> Result<Self>
    where
        C: ModelClient<R>,
    {
        let hidden = llama.config().hidden_size;
        let deepstack_count = images.first().map(|(_, ds)| ds.len()).unwrap_or(0);

        for (index, (img, ds)) in images.iter().enumerate() {
            if ds.len() != deepstack_count {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl prompt: image {index} has {} deepstack layers, expected {deepstack_count}",
                        ds.len()
                    ),
                });
            }
            let want = [img.grid.n_tokens(), hidden];
            if img.embeds.shape() != want.as_slice() {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl prompt: image {index} embeds are {:?}, want {want:?} for a {}x{} grid",
                        img.embeds.shape(),
                        img.grid.nx,
                        img.grid.ny
                    ),
                });
            }
            for (layer_idx, feat) in ds.iter().enumerate() {
                if feat.shape() != want.as_slice() {
                    return Err(Error::ModelError {
                        reason: format!(
                            "qwen3vl prompt: image {index} deepstack[{layer_idx}] is {:?}, want {want:?}",
                            feat.shape()
                        ),
                    });
                }
                if feat.dtype() != img.embeds.dtype() {
                    return Err(Error::ModelError {
                        reason: format!(
                            "qwen3vl prompt: image {index} deepstack[{layer_idx}] dtype is {:?}, want {:?}",
                            feat.dtype(),
                            img.embeds.dtype()
                        ),
                    });
                }
            }
        }

        let grids: Vec<ImageGrid> = images.iter().map(|(img, _)| img.grid).collect();
        let layout = plan_positions_only(prompt_tokens, &grids, &markers, 0)?;

        let max_pos = llama.rope().cos_cache().shape()[0];
        if layout.next_rope_pos > max_pos {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen3vl prompt: rope positions 0..{} exceed the rope table of {max_pos}",
                    layout.next_rope_pos
                ),
            });
        }

        let device = client.device();
        let text_ids: Vec<i64> = prompt_tokens
            .iter()
            .filter(|&&id| id != markers.image_pad)
            .map(|&id| i64::from(id))
            .collect();
        let text_embeds = if text_ids.is_empty() {
            None
        } else {
            let id_tensor = Tensor::<R>::from_slice(&text_ids, &[1, text_ids.len()], device)?;
            Some(llama.forward_embed(client, &id_tensor)?.tensor().clone())
        };

        let mut pieces: Vec<Tensor<R>> = Vec::with_capacity(layout.segments.len());
        let mut vis_indices: Vec<i32> = Vec::new();
        let mut ds_per_layer: Vec<Vec<Tensor<R>>> = (0..deepstack_count)
            .map(|_| Vec::with_capacity(images.len()))
            .collect();

        let mut text_off = 0usize;
        let mut row_cursor = 0usize;
        for segment in &layout.segments {
            match *segment {
                Segment::Text { start, end } => {
                    let len = end - start;
                    let all = text_embeds.as_ref().ok_or_else(|| Error::ModelError {
                        reason: "qwen3vl prompt: text segment without text rows".into(),
                    })?;
                    pieces.push(
                        all.narrow(1, text_off, len)?
                            .contiguous()?
                            .reshape(&[len, hidden])?,
                    );
                    text_off += len;
                    row_cursor += len;
                }
                Segment::Image { index } => {
                    let (img, ds) = &images[index];
                    if let Some(text) = &text_embeds
                        && img.embeds.dtype() != text.dtype()
                    {
                        return Err(Error::ModelError {
                            reason: format!(
                                "qwen3vl prompt: image {index} embeds are {:?}, text rows are {:?}",
                                img.embeds.dtype(),
                                text.dtype()
                            ),
                        });
                    }
                    let n = img.grid.n_tokens();
                    pieces.push(img.embeds.contiguous()?.reshape(&[n, hidden])?);
                    for r in 0..n {
                        vis_indices.push((row_cursor + r) as i32);
                    }
                    for (layer_idx, feat) in ds.iter().enumerate() {
                        ds_per_layer[layer_idx].push(feat.contiguous()?);
                    }
                    row_cursor += n;
                }
            }
        }

        let flat_embeds = match pieces.as_slice() {
            [] => {
                return Err(Error::ModelError {
                    reason: "qwen3vl prompt: no ids and no images".into(),
                });
            }
            [one] => one.clone(),
            many => {
                let refs: Vec<&Tensor<R>> = many.iter().collect();
                client.cat(&refs, 0)?
            }
        };
        let embeds = flat_embeds.reshape(&[1, layout.seq_len, hidden])?;

        let deepstack_layers = if deepstack_count == 0 || images.is_empty() {
            Vec::new()
        } else {
            let mut merged = Vec::with_capacity(deepstack_count);
            for layer_chunks in ds_per_layer {
                let t = match layer_chunks.as_slice() {
                    [one] => one.clone(),
                    many => {
                        let refs: Vec<&Tensor<R>> = many.iter().collect();
                        client.cat(&refs, 0)?
                    }
                };
                merged.push(t);
            }
            merged
        };

        let positions = Tensor::<R>::from_slice(&layout.positions, &[4, layout.seq_len], device)?;
        let visual_token_indices = if vis_indices.is_empty() {
            Tensor::<R>::zeros(&[0], DType::I32, device)?
        } else {
            Tensor::<R>::from_slice(&vis_indices, &[vis_indices.len()], device)?
        };

        Ok(Self {
            embeds,
            positions,
            visual_token_indices,
            deepstack_layers,
            next_rope_pos: layout.next_rope_pos,
            seq_len: layout.seq_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::LayeredKvCache;
    use crate::model::config::ModelConfig;
    use crate::nn::{VarBuilder, VarMap};
    use crate::test_utils::{Lcg, cpu_setup};
    use numr::runtime::cpu::CpuRuntime;

    const MARKERS: VisionMarkers = VisionMarkers {
        vision_start: 20,
        vision_end: 21,
        image_pad: 22,
    };

    fn tiny_mrope_llama(
        device: &numr::runtime::cpu::CpuDevice,
    ) -> (Llama<CpuRuntime>, ModelConfig) {
        let yaml = r#"
model_type: llama
vocab_size: 32
hidden_size: 24
num_layers: 2
max_seq_len: 32
intermediate_size: 32
rms_norm_eps: 1.0e-5
attention:
  num_heads: 2
  rope_theta: 10000.0
  rope_sections: [2, 2, 2, 0]
"#;
        let config: ModelConfig = serde_saphyr::from_str(yaml).unwrap();
        let hidden = config.hidden_size;
        let inter = config.intermediate_size();
        let vocab = config.vocab_size;

        let mut rng = Lcg(0x3C01_0001);
        let mut map = VarMap::<CpuRuntime>::new();
        map.insert(
            "model.embed_tokens.weight".into(),
            rng.tensor(device, &[vocab, hidden], 0.2),
        );
        for i in 0..config.num_layers {
            let p = format!("model.layers.{i}");
            map.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, device).unwrap(),
            );
            map.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, device).unwrap(),
            );
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                map.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    rng.tensor(device, &[hidden, hidden], 0.15),
                );
            }
            map.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rng.tensor(device, &[inter, hidden], 0.15),
            );
            map.insert(
                format!("{p}.mlp.up_proj.weight"),
                rng.tensor(device, &[inter, hidden], 0.15),
            );
            map.insert(
                format!("{p}.mlp.down_proj.weight"),
                rng.tensor(device, &[hidden, inter], 0.15),
            );
        }
        map.insert(
            "model.norm.weight".into(),
            Tensor::<CpuRuntime>::ones(&[hidden], DType::F32, device).unwrap(),
        );
        map.insert(
            "lm_head.weight".into(),
            rng.tensor(device, &[vocab, hidden], 0.2),
        );

        let mut vb = VarBuilder::new(&mut map, device);
        let llama = Llama::<CpuRuntime>::from_varbuilder(&mut vb, &config).unwrap();
        (llama, config)
    }

    #[test]
    fn builds_two_image_plan_with_deepstack_and_runs_llama() {
        let (client, device) = cpu_setup();
        let (llama, config) = tiny_mrope_llama(&device);
        let hidden = config.hidden_size;

        // Image 0: 2x1 grid (2 tokens, n_pos = 2)
        let img0_grid = ImageGrid { nx: 2, ny: 1 };
        let img0_embeds = Tensor::<CpuRuntime>::from_slice(
            &(0..2 * hidden)
                .map(|i| 0.1 + i as f32 * 0.01)
                .collect::<Vec<_>>(),
            &[2, hidden],
            &device,
        )
        .unwrap();
        let img0_ds = vec![
            Tensor::<CpuRuntime>::ones(&[2, hidden], DType::F32, &device).unwrap(),
            Tensor::<CpuRuntime>::zeros(&[2, hidden], DType::F32, &device).unwrap(),
        ];

        // Image 1: 2x2 grid (4 tokens, n_pos = 2)
        let img1_grid = ImageGrid { nx: 2, ny: 2 };
        let img1_embeds = Tensor::<CpuRuntime>::from_slice(
            &(0..4 * hidden)
                .map(|i| -0.2 + i as f32 * 0.01)
                .collect::<Vec<_>>(),
            &[4, hidden],
            &device,
        )
        .unwrap();
        let img1_ds = vec![
            Tensor::<CpuRuntime>::zeros(&[4, hidden], DType::F32, &device).unwrap(),
            Tensor::<CpuRuntime>::ones(&[4, hidden], DType::F32, &device).unwrap(),
        ];

        // Prompt: [1, <vs>, <pad>, <ve>, 2, <vs>, <pad>, <ve>, 3]
        // Expanded rows:
        //   0: 1 (pos 0)
        //   1: <vs> (pos 1)
        //   2..4: img0 (pos 2, n_pos=2)
        //   4: <ve> (pos 4)
        //   5: 2 (pos 5)
        //   6: <vs> (pos 6)
        //   7..11: img1 (pos 7, n_pos=2)
        //   11: <ve> (pos 9)
        //   12: 3 (pos 10)
        // seq_len = 13, next_rope_pos = 11
        let prompt = [1u32, 20, 22, 21, 2, 20, 22, 21, 3];
        let images = [
            (
                ImageEmbeds {
                    embeds: img0_embeds,
                    grid: img0_grid,
                },
                img0_ds,
            ),
            (
                ImageEmbeds {
                    embeds: img1_embeds,
                    grid: img1_grid,
                },
                img1_ds,
            ),
        ];

        let plan = Qwen3VlPromptPlan::build(&llama, &client, &prompt, &images, MARKERS).unwrap();

        assert_eq!(plan.seq_len, 13);
        assert_eq!(plan.next_rope_pos, 11);
        assert_eq!(plan.embeds.shape(), &[1, 13, hidden]);
        assert_eq!(plan.positions.shape(), &[4, 13]);
        assert_eq!(
            plan.visual_token_indices.to_vec::<i32>(),
            vec![2, 3, 7, 8, 9, 10]
        );
        assert_eq!(plan.deepstack_layers.len(), 2);
        assert_eq!(plan.deepstack_layers[0].shape(), &[6, hidden]);
        assert_eq!(plan.deepstack_layers[1].shape(), &[6, hidden]);

        let attn = config.attention.as_ref().unwrap();
        let mut kv_cache = LayeredKvCache::<CpuRuntime>::new_positional(
            config.num_layers,
            1,
            attn.kv_heads(),
            16,
            config.max_seq_len,
            attn.head_dim(config.hidden_size),
            DType::F32,
            &device,
        )
        .unwrap();

        let logits = llama
            .forward_embeds_with_kv_cache(
                &client,
                &plan.embeds,
                &mut kv_cache,
                Some(&plan.positions),
                0,
                Some((&plan.deepstack_layers, &plan.visual_token_indices)),
            )
            .unwrap();

        assert_eq!(logits.shape(), &[1, 13, config.vocab_size]);
        assert!(
            logits.to_vec::<f32>().iter().all(|v| v.is_finite()),
            "logits must be finite"
        );
    }

    #[test]
    fn rejects_mismatched_deepstack_layer_count() {
        let (client, device) = cpu_setup();
        let (llama, config) = tiny_mrope_llama(&device);
        let hidden = config.hidden_size;
        let prompt = [20u32, 22, 21, 20, 22, 21];
        let images = [
            (
                ImageEmbeds {
                    embeds: Tensor::<CpuRuntime>::zeros(&[1, hidden], DType::F32, &device).unwrap(),
                    grid: ImageGrid { nx: 1, ny: 1 },
                },
                vec![Tensor::<CpuRuntime>::zeros(&[1, hidden], DType::F32, &device).unwrap()],
            ),
            (
                ImageEmbeds {
                    embeds: Tensor::<CpuRuntime>::zeros(&[1, hidden], DType::F32, &device).unwrap(),
                    grid: ImageGrid { nx: 1, ny: 1 },
                },
                vec![],
            ),
        ];
        let err = match Qwen3VlPromptPlan::build(&llama, &client, &prompt, &images, MARKERS) {
            Ok(_) => panic!("mismatched deepstack count must error"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("deepstack layers"), "{err}");
    }
}
