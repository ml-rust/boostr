//! The vision tower: patch tokens -> 27 blocks -> post norm -> 2x2 merger.
//!
//! # Encoder graph
//!
//! 1. The preprocessed `[1, 3, H, W]` image passes through two stride-16
//!    convolutions over the same pixels. Their sum is the patch token grid
//!    `[hidden, H/16, W/16]`.
//! 2. Patch tokens reorder into merge-block order: for each 2x2 block in
//!    raster order `(by, bx)`, the four patches `(dy, dx)` follow one
//!    another. Token `t` holds patch `(2*by + dy, 2*bx + dx)` with
//!    `t = ((by * W/32 + bx) * 2 + dy) * 2 + dx`.
//! 3. The learned 48x48 position table resamples bilinearly with aligned
//!    corners to the `(H/16, W/16)` grid, takes the same block order, and
//!    adds to the tokens together with the patch bias.
//! 4. Each of the 27 blocks runs `LN1 -> fused qkv -> 2D rope on q and k
//!    -> full softmax attention at scale 1/sqrt(72) -> out`, adds the
//!    residual, then `LN2 -> up -> gelu -> down` and adds the residual.
//!    The 2D rope rotates the first 18 pairs of each 72-wide head by the
//!    patch row and the next 18 by the patch column.
//! 5. `post_ln` normalizes every token. The four tokens of one block
//!    concatenate into a 4608-wide row, `mm.0 -> gelu -> mm.2` maps each
//!    row to 5120, and the rows come out in raster order over the
//!    `(H/32, W/32)` token grid.

use super::block::Qwen3VlBlock;
use super::config::Qwen3VlVisionConfig;
use super::embed::PatchEmbed;
use super::preprocess::PreprocessedImage;
use super::rope2d::rope2d_tables;
use crate::error::{Error, Result};
use crate::model::traits::ModelClient;
use crate::nn::{LayerNorm, MaybeQuantLinear, VarBuilder};
use crate::quant::traits::DequantOps;
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, CompareOps, ConditionalOps, IndexingOps, ReduceOps, ScalarOps,
    ShapeOps, TensorOps, UnaryOps,
};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Rotary base of the 2D position encoding.
pub const ROPE_THETA: f32 = 10000.0;

/// Patch merger attached to a DeepStack ViT block tap.
///
/// Supports post-shuffle norm (`use_postshuffle_norm = true`, `LayerNorm(merged_dim)`
/// after merging 2x2 patches) and pre-shuffle norm (`use_postshuffle_norm = false`,
/// `LayerNorm(hidden_size)` before merging 2x2 patches).
pub struct DeepStackMerger<R: Runtime> {
    norm: LayerNorm<R>,
    fc1: MaybeQuantLinear<R>,
    fc2: MaybeQuantLinear<R>,
    use_postshuffle_norm: bool,
}

impl<R: Runtime<DType = DType>> DeepStackMerger<R> {
    /// Load merger `index` for ViT block `layer_idx`.
    ///
    /// Probes `v.deepstack.{layer_idx}.*` first, then
    /// `visual.deepstack_merger_list.{index}.*`, then `v.deepstack.{index}.*`.
    /// Selects post-shuffle or pre-shuffle normalization from `norm.weight.shape()[0]`.
    pub(super) fn from_varbuilder(
        vb: &mut VarBuilder<R>,
        index: usize,
        layer_idx: usize,
        hidden: usize,
        merged: usize,
        projection_dim: usize,
        eps: f32,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let (norm_p, fc1_p, fc2_p) = if vb.contains(&format!("v.deepstack.{layer_idx}.norm.weight"))
        {
            (
                format!("v.deepstack.{layer_idx}.norm"),
                format!("v.deepstack.{layer_idx}.fc1"),
                format!("v.deepstack.{layer_idx}.fc2"),
            )
        } else if vb.contains(&format!("visual.deepstack_merger_list.{index}.norm.weight")) {
            (
                format!("visual.deepstack_merger_list.{index}.norm"),
                format!("visual.deepstack_merger_list.{index}.linear_fc1"),
                format!("visual.deepstack_merger_list.{index}.linear_fc2"),
            )
        } else {
            (
                format!("v.deepstack.{index}.norm"),
                format!("v.deepstack.{index}.fc1"),
                format!("v.deepstack.{index}.fc2"),
            )
        };
        let w = vb.take_tensor_dequant(&format!("{norm_p}.weight"), DType::F32)?;
        let b = vb.take_tensor_dequant(&format!("{norm_p}.bias"), DType::F32)?;
        let use_postshuffle_norm = if w.shape() == [merged].as_slice()
            && b.shape() == [merged].as_slice()
        {
            true
        } else if w.shape() == [hidden].as_slice() && b.shape() == [hidden].as_slice() {
            false
        } else {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen3vl vision: {norm_p} has shape {:?}/{:?}, want [{merged}] or [{hidden}]",
                    w.shape(),
                    b.shape()
                ),
            });
        };
        let norm = LayerNorm::new(w, b, eps, false);
        let fc1 = vb.take_maybe_quant_linear(
            &format!("{fc1_p}.weight"),
            Some(format!("{fc1_p}.bias").as_str()),
        )?;
        let fc2 = vb.take_maybe_quant_linear(
            &format!("{fc2_p}.weight"),
            Some(format!("{fc2_p}.bias").as_str()),
        )?;
        for (name, layer, want) in [
            (fc1_p.as_str(), &fc1, [merged, merged]),
            (fc2_p.as_str(), &fc2, [projection_dim, merged]),
        ] {
            if layer.shape() != want.as_slice() {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl vision: {name}.weight has shape {:?}, want {want:?}",
                        layer.shape()
                    ),
                });
            }
        }
        Ok(Self {
            norm,
            fc1,
            fc2,
            use_postshuffle_norm,
        })
    }

    /// Merge `[n_patches, hidden]` into `[n_tokens, projection_dim]`.
    pub(super) fn forward<C>(
        &self,
        client: &C,
        h: &Tensor<R>,
        n_tokens: usize,
        merged_width: usize,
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
        let normed = if self.use_postshuffle_norm {
            let merged = h.reshape(&[n_tokens, merged_width])?;
            self.norm.forward(client, &Var::new(merged, false))?
        } else {
            let pre_normed = self.norm.forward(client, &Var::new(h.clone(), false))?;
            Var::new(
                pre_normed.tensor().reshape(&[n_tokens, merged_width])?,
                false,
            )
        };
        let h1 = self.fc1.forward(client, &normed)?;
        let act = client.gelu_erf(h1.tensor())?;
        let h2 = self.fc2.forward(client, &Var::new(act, false))?;
        Ok(h2.tensor().clone())
    }
}

/// Qwen3-VL vision encoder with its merger projection.
pub struct Qwen3VlVision<R: Runtime> {
    cfg: Qwen3VlVisionConfig,
    embed: PatchEmbed<R>,
    blocks: Vec<Qwen3VlBlock<R>>,
    post_ln: LayerNorm<R>,
    mm0: MaybeQuantLinear<R>,
    mm2: MaybeQuantLinear<R>,
    deepstack_mergers: Vec<DeepStackMerger<R>>,
}

impl<R: Runtime<DType = DType>> Qwen3VlVision<R> {
    /// Build from a map holding the mmproj tensors under their GGUF names
    /// (`v.patch_embd.*`, `v.position_embd.weight`, `v.blk.N.*`,
    /// `v.post_ln.*`, `mm.0.*`, `mm.2.*`, and optional `v.deepstack.{layer_idx}.*`).
    pub fn from_varbuilder(vb: &mut VarBuilder<R>, cfg: &Qwen3VlVisionConfig) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        cfg.check()?;
        let hidden = cfg.hidden_size;
        let embed = PatchEmbed::from_varbuilder(
            vb,
            cfg.patch_size,
            hidden,
            cfg.pos_grid_side(),
            cfg.spatial_merge,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Qwen3VlBlock::from_varbuilder(
                vb,
                i,
                hidden,
                cfg.intermediate_size,
                cfg.num_heads,
                cfg.layer_norm_eps,
            )?);
        }
        let post_w = vb.take_tensor_dequant("v.post_ln.weight", DType::F32)?;
        let post_b = vb.take_tensor_dequant("v.post_ln.bias", DType::F32)?;
        if post_w.shape() != [hidden].as_slice() || post_b.shape() != [hidden].as_slice() {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen3vl vision: v.post_ln has shape {:?}/{:?}, want [{hidden}]",
                    post_w.shape(),
                    post_b.shape()
                ),
            });
        }
        let post_ln = LayerNorm::new(post_w, post_b, cfg.layer_norm_eps, false);
        let merged = cfg.merged_width();
        let mm0 = vb.take_maybe_quant_linear("mm.0.weight", Some("mm.0.bias"))?;
        let mm2 = vb.take_maybe_quant_linear("mm.2.weight", Some("mm.2.bias"))?;
        for (name, layer, want) in [
            ("mm.0.weight", &mm0, [merged, merged]),
            ("mm.2.weight", &mm2, [cfg.projection_dim, merged]),
        ] {
            if layer.shape() != want.as_slice() {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl vision: {name} has shape {:?}, want {want:?}",
                        layer.shape()
                    ),
                });
            }
        }
        let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
        for (i, &layer_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
            deepstack_mergers.push(DeepStackMerger::from_varbuilder(
                vb,
                i,
                layer_idx,
                hidden,
                merged,
                cfg.projection_dim,
                cfg.layer_norm_eps,
            )?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            blocks,
            post_ln,
            mm0,
            mm2,
            deepstack_mergers,
        })
    }

    /// The sizes this tower was built with.
    pub fn config(&self) -> &Qwen3VlVisionConfig {
        &self.cfg
    }

    /// Encode one preprocessed image. Returns `[nx * ny, projection_dim]`.
    pub fn encode_image<C>(&self, client: &C, image: &PreprocessedImage) -> Result<Tensor<R>>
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
        self.encode(client, &image.pixels, image.width, image.height)
    }

    /// Encode planar CHW pixels of a `width x height` image. Both sides must
    /// be multiples of `patch * merge`. Returns `[n_tokens, projection_dim]`
    /// with tokens in raster order over the `(height / 32, width / 32)`
    /// grid.
    pub fn encode<C>(
        &self,
        client: &C,
        pixels: &[f32],
        width: usize,
        height: usize,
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
        if pixels.len() != 3 * width * height {
            return Err(Error::InvalidArgument {
                arg: "pixels",
                reason: format!(
                    "qwen3vl vision: {} floats for a {width}x{height} image, want {}",
                    pixels.len(),
                    3 * width * height
                ),
            });
        }
        let input = Tensor::<R>::from_slice(pixels, &[1, 3, height, width], client.device())?;
        self.encode_tensor(client, &input)
    }

    /// Encode a `[1, 3, H, W]` device tensor. See [`Self::encode`].
    pub fn encode_tensor<C>(&self, client: &C, pixels: &Tensor<R>) -> Result<Tensor<R>>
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
        Ok(self.encode_tensor_with_deepstack(client, pixels)?.0)
    }

    /// Encode a `[1, 3, H, W]` device tensor and return both the final merged
    /// visual tokens `[n_tokens, projection_dim]` and one DeepStack feature
    /// tensor `[n_tokens, projection_dim]` per index in
    /// `config.deepstack_visual_indexes`.
    pub fn encode_tensor_with_deepstack<C>(
        &self,
        client: &C,
        pixels: &Tensor<R>,
    ) -> Result<(Tensor<R>, Vec<Tensor<R>>)>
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
        let shape = pixels.shape();
        if shape.len() != 4 || shape[0] != 1 || shape[1] != 3 {
            return Err(Error::InvalidArgument {
                arg: "pixels",
                reason: format!("qwen3vl vision: pixel tensor is {shape:?}, want [1, 3, H, W]"),
            });
        }
        let (height, width) = (shape[2], shape[3]);
        let align = self.cfg.align();
        if width == 0 || height == 0 || width % align != 0 || height % align != 0 {
            return Err(Error::InvalidArgument {
                arg: "pixels",
                reason: format!(
                    "qwen3vl vision: image {width}x{height} is not a multiple of {align}"
                ),
            });
        }
        let patch = self.cfg.patch_size;
        let merge = self.cfg.spatial_merge;
        let (ph, pw) = (height / patch, width / patch);
        let n_patches = ph * pw;
        let n_tokens = n_patches / (merge * merge);
        let merged_width = self.cfg.merged_width();
        let device = client.device();

        let tables = rope2d_tables(ph, pw, merge, self.cfg.head_dim(), ROPE_THETA);
        let half = tables.half_dim;
        let cos = Var::new(
            Tensor::<R>::from_slice(&tables.cos, &[n_patches, half], device)?,
            false,
        );
        let sin = Var::new(
            Tensor::<R>::from_slice(&tables.sin, &[n_patches, half], device)?,
            false,
        );

        let mut deepstack_slots: Vec<Option<Tensor<R>>> =
            vec![None; self.cfg.deepstack_visual_indexes.len()];
        let mut h = self.embed.forward(client, pixels, ph, pw)?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            h = block.forward(client, &h, &cos, &sin)?;
            for (tap_pos, &target_idx) in self.cfg.deepstack_visual_indexes.iter().enumerate() {
                if layer_idx == target_idx
                    && let Some(merger) = self.deepstack_mergers.get(tap_pos)
                {
                    deepstack_slots[tap_pos] =
                        Some(merger.forward(client, &h, n_tokens, merged_width)?);
                }
            }
        }
        let h = self.post_ln.forward(client, &Var::new(h, false))?;

        let merged = h.tensor().reshape(&[n_tokens, merged_width])?;
        let m0 = self.mm0.forward(client, &Var::new(merged, false))?;
        let act = client.gelu_erf(m0.tensor())?;
        let m2 = self.mm2.forward(client, &Var::new(act, false))?;
        let deepstack = deepstack_slots.into_iter().flatten().collect();
        Ok((m2.tensor().clone(), deepstack))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::VarMap;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn small_vision_config(deepstack_visual_indexes: Vec<usize>) -> Qwen3VlVisionConfig {
        Qwen3VlVisionConfig {
            image_size: 16,
            patch_size: 4,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 2,
            num_heads: 2,
            spatial_merge: 2,
            projection_dim: 12,
            layer_norm_eps: 1e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_min_tokens: 1,
            image_max_tokens: 16,
            deepstack_visual_indexes,
        }
    }

    fn base_vision_varmap(
        cfg: &Qwen3VlVisionConfig,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> VarMap<CpuRuntime> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let p = cfg.patch_size;
        let g = cfg.pos_grid_side();
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;

        let mut map = VarMap::<CpuRuntime>::new();
        let mut insert_fill = |name: &str, shape: &[usize], val: f32| {
            let t = if val == 0.0 {
                Tensor::<CpuRuntime>::zeros(shape, DType::F32, device).unwrap()
            } else {
                Tensor::<CpuRuntime>::ones(shape, DType::F32, device).unwrap()
            };
            map.insert(name.into(), t);
        };

        insert_fill("v.patch_embd.weight", &[h, 3, p, p], 0.0);
        insert_fill("v.patch_embd.weight.1", &[h, 3, p, p], 0.0);
        insert_fill("v.patch_embd.bias", &[h], 0.0);
        insert_fill("v.position_embd.weight", &[g * g, h], 0.0);

        for i in 0..cfg.num_layers {
            insert_fill(&format!("v.blk.{i}.ln1.weight"), &[h], 1.0);
            insert_fill(&format!("v.blk.{i}.ln1.bias"), &[h], 0.0);
            insert_fill(&format!("v.blk.{i}.ln2.weight"), &[h], 1.0);
            insert_fill(&format!("v.blk.{i}.ln2.bias"), &[h], 0.0);
            insert_fill(&format!("v.blk.{i}.attn_qkv.weight"), &[3 * h, h], 0.0);
            insert_fill(&format!("v.blk.{i}.attn_qkv.bias"), &[3 * h], 0.0);
            insert_fill(&format!("v.blk.{i}.attn_out.weight"), &[h, h], 0.0);
            insert_fill(&format!("v.blk.{i}.attn_out.bias"), &[h], 0.0);
            insert_fill(&format!("v.blk.{i}.ffn_up.weight"), &[inter, h], 0.0);
            insert_fill(&format!("v.blk.{i}.ffn_up.bias"), &[inter], 0.0);
            insert_fill(&format!("v.blk.{i}.ffn_down.weight"), &[h, inter], 0.0);
            insert_fill(&format!("v.blk.{i}.ffn_down.bias"), &[h], 0.0);
        }
        insert_fill("v.post_ln.weight", &[h], 1.0);
        insert_fill("v.post_ln.bias", &[h], 0.0);
        insert_fill("mm.0.weight", &[merged, merged], 0.0);
        insert_fill("mm.0.bias", &[merged], 0.0);
        insert_fill("mm.2.weight", &[proj, merged], 0.0);
        insert_fill("mm.2.bias", &[proj], 0.0);
        map
    }

    fn insert_deepstack_merger(
        map: &mut VarMap<CpuRuntime>,
        device: &<CpuRuntime as Runtime>::Device,
        key_idx: usize,
        norm_w_dim: usize,
        norm_b_dim: usize,
        merged: usize,
        proj: usize,
    ) {
        let prefix = format!("v.deepstack.{key_idx}");
        map.insert(
            format!("{prefix}.norm.weight"),
            Tensor::<CpuRuntime>::ones(&[norm_w_dim], DType::F32, device).unwrap(),
        );
        map.insert(
            format!("{prefix}.norm.bias"),
            Tensor::<CpuRuntime>::zeros(&[norm_b_dim], DType::F32, device).unwrap(),
        );
        map.insert(
            format!("{prefix}.fc1.weight"),
            Tensor::<CpuRuntime>::zeros(&[merged, merged], DType::F32, device).unwrap(),
        );
        map.insert(
            format!("{prefix}.fc1.bias"),
            Tensor::<CpuRuntime>::zeros(&[merged], DType::F32, device).unwrap(),
        );
        map.insert(
            format!("{prefix}.fc2.weight"),
            Tensor::<CpuRuntime>::zeros(&[proj, merged], DType::F32, device).unwrap(),
        );
        map.insert(
            format!("{prefix}.fc2.bias"),
            Tensor::<CpuRuntime>::zeros(&[proj], DType::F32, device).unwrap(),
        );
    }

    #[test]
    fn deepstack_visual_taps_return_expected_shapes() {
        let (client, device) = cpu_setup();
        let cfg = small_vision_config(vec![0, 1]);
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;
        let mut map = base_vision_varmap(&cfg, &device);
        for i in 0..cfg.deepstack_visual_indexes.len() {
            insert_deepstack_merger(&mut map, &device, i, merged, merged, merged, proj);
        }

        let mut vb = VarBuilder::new(&mut map, &device);
        let vision = Qwen3VlVision::from_varbuilder(&mut vb, &cfg).unwrap();
        let pixels = Tensor::<CpuRuntime>::zeros(&[1, 3, 16, 16], DType::F32, &device).unwrap();
        let (main, deepstack) = vision
            .encode_tensor_with_deepstack(&client, &pixels)
            .unwrap();
        assert_eq!(main.shape(), &[4, proj]);
        assert_eq!(deepstack.len(), 2);
        for feat in &deepstack {
            assert_eq!(feat.shape(), &[4, proj]);
        }
    }

    #[test]
    fn deepstack_postshuffle_norm_keyed_by_layer_idx() {
        let (client, device) = cpu_setup();
        let cfg = small_vision_config(vec![1]);
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;
        let mut map = base_vision_varmap(&cfg, &device);
        // Keyed by ViT block index (1), not sequential merger index (0).
        insert_deepstack_merger(&mut map, &device, 1, merged, merged, merged, proj);

        let mut vb = VarBuilder::new(&mut map, &device);
        let vision = Qwen3VlVision::from_varbuilder(&mut vb, &cfg).unwrap();
        assert!(vision.deepstack_mergers[0].use_postshuffle_norm);

        let pixels = Tensor::<CpuRuntime>::zeros(&[1, 3, 16, 16], DType::F32, &device).unwrap();
        let (main, deepstack) = vision
            .encode_tensor_with_deepstack(&client, &pixels)
            .unwrap();
        assert_eq!(main.shape(), &[4, proj]);
        assert_eq!(deepstack.len(), 1);
        assert_eq!(deepstack[0].shape(), &[4, proj]);
    }

    #[test]
    fn deepstack_preshuffle_norm_uses_hidden_size() {
        let (client, device) = cpu_setup();
        let cfg = small_vision_config(vec![1]);
        let h = cfg.hidden_size;
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;
        let mut map = base_vision_varmap(&cfg, &device);
        insert_deepstack_merger(&mut map, &device, 1, h, h, merged, proj);

        let mut vb = VarBuilder::new(&mut map, &device);
        let vision = Qwen3VlVision::from_varbuilder(&mut vb, &cfg).unwrap();
        assert!(!vision.deepstack_mergers[0].use_postshuffle_norm);

        let pixels = Tensor::<CpuRuntime>::zeros(&[1, 3, 16, 16], DType::F32, &device).unwrap();
        let (main, deepstack) = vision
            .encode_tensor_with_deepstack(&client, &pixels)
            .unwrap();
        assert_eq!(main.shape(), &[4, proj]);
        assert_eq!(deepstack.len(), 1);
        assert_eq!(deepstack[0].shape(), &[4, proj]);
    }

    #[test]
    fn deepstack_rejects_mismatched_norm_shapes() {
        let (_client, device) = cpu_setup();
        let cfg = small_vision_config(vec![1]);
        let h = cfg.hidden_size;
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;
        let mut map = base_vision_varmap(&cfg, &device);
        insert_deepstack_merger(&mut map, &device, 1, merged, h, merged, proj);

        let mut vb = VarBuilder::new(&mut map, &device);
        let err = match Qwen3VlVision::from_varbuilder(&mut vb, &cfg) {
            Ok(_) => panic!("expected error for mismatched deepstack norm shapes"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::ModelError { .. }));
    }
}
