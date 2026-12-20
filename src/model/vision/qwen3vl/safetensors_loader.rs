//! Load a Qwen3-VL vision tower from HuggingFace SafeTensors tensor names.

use super::config::Qwen3VlVisionConfig;
use super::encoder::Qwen3VlVision;
use crate::error::{Error, Result};
use crate::nn::{VarBuilder, VarMap, Weight};
use crate::quant::traits::DequantOps;
use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Build a [`Qwen3VlVision`] from a [`VarBuilder`] holding HuggingFace
/// SafeTensors keys (`visual.patch_embed.proj.*`, `visual.pos_embed.weight`,
/// `visual.blocks.{i}.*`, `visual.merger.*`,
/// `visual.deepstack_merger_list.{i}.*`).
pub fn from_hf_varbuilder<R>(
    vb: &mut VarBuilder<R>,
    cfg: &Qwen3VlVisionConfig,
) -> Result<Qwen3VlVision<R>>
where
    R: Runtime<DType = DType>,
    R::Client: DequantOps<R> + TypeConversionOps<R>,
{
    cfg.check()?;
    let device = vb.device().clone();
    let mut map = VarMap::<R>::new();

    let proj_w = vb.take_tensor_dequant("visual.patch_embed.proj.weight", DType::F32)?;
    let (w0, w1) = split_patch_conv(proj_w, cfg.hidden_size, cfg.patch_size)?;
    map.insert("v.patch_embd.weight".into(), w0);
    map.insert("v.patch_embd.weight.1".into(), w1);
    map.insert(
        "v.patch_embd.bias".into(),
        vb.take_tensor_dequant("visual.patch_embed.proj.bias", DType::F32)?,
    );
    map.insert(
        "v.position_embd.weight".into(),
        vb.take_tensor_dequant("visual.pos_embed.weight", DType::F32)?,
    );

    let mut copy_pair = |src: &str, dst: &str| -> Result<()> {
        let w = vb.take_weight(&format!("{src}.weight"))?;
        let target_dtype = match &w {
            Weight::Standard(t) if t.dtype().is_float() => t.dtype(),
            _ => DType::F32,
        };
        let mut b = vb.take_tensor_dequant(&format!("{src}.bias"), target_dtype)?;
        if b.dtype() != target_dtype {
            let client = R::default_client(&device);
            b = client.cast(&b, target_dtype).map_err(Error::Numr)?;
        }
        map.insert_weight(format!("{dst}.weight"), w);
        map.insert(format!("{dst}.bias"), b);
        Ok(())
    };

    for i in 0..cfg.num_layers {
        let s = format!("visual.blocks.{i}");
        let d = format!("v.blk.{i}");
        copy_pair(&format!("{s}.norm1"), &format!("{d}.ln1"))?;
        copy_pair(&format!("{s}.norm2"), &format!("{d}.ln2"))?;
        copy_pair(&format!("{s}.attn.qkv"), &format!("{d}.attn_qkv"))?;
        copy_pair(&format!("{s}.attn.proj"), &format!("{d}.attn_out"))?;
        copy_pair(&format!("{s}.mlp.linear_fc1"), &format!("{d}.ffn_up"))?;
        copy_pair(&format!("{s}.mlp.linear_fc2"), &format!("{d}.ffn_down"))?;
    }

    copy_pair("visual.merger.norm", "v.post_ln")?;
    copy_pair("visual.merger.linear_fc1", "mm.0")?;
    copy_pair("visual.merger.linear_fc2", "mm.2")?;

    for (i, &layer_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
        let s = format!("visual.deepstack_merger_list.{i}");
        let d = format!("v.deepstack.{layer_idx}");
        copy_pair(&format!("{s}.norm"), &format!("{d}.norm"))?;
        copy_pair(&format!("{s}.linear_fc1"), &format!("{d}.fc1"))?;
        copy_pair(&format!("{s}.linear_fc2"), &format!("{d}.fc2"))?;
    }

    let mut canonical_vb = VarBuilder::new(&mut map, &device);
    Qwen3VlVision::from_varbuilder(&mut canonical_vb, cfg)
}

fn split_patch_conv<R: Runtime<DType = DType>>(
    proj_w: Tensor<R>,
    hidden: usize,
    patch: usize,
) -> Result<(Tensor<R>, Tensor<R>)> {
    match proj_w.shape() {
        [h, 3, 2, ph, pw] if *h == hidden && *ph == patch && *pw == patch => {
            let w0 = proj_w
                .narrow(2, 0, 1)?
                .contiguous()?
                .reshape(&[hidden, 3, patch, patch])?;
            let w1 = proj_w
                .narrow(2, 1, 1)?
                .contiguous()?
                .reshape(&[hidden, 3, patch, patch])?;
            Ok((w0, w1))
        }
        [h, 3, ph, pw] if *h == hidden && *ph == patch && *pw == patch => {
            let zeros =
                Tensor::<R>::zeros(&[hidden, 3, patch, patch], DType::F32, proj_w.device())?;
            Ok((proj_w, zeros))
        }
        other => Err(Error::ModelError {
            reason: format!(
                "qwen3vl vision: visual.patch_embed.proj.weight has shape {other:?}, \
                 want [{hidden}, 3, 2, {patch}, {patch}] or [{hidden}, 3, {patch}, {patch}]"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    #[test]
    fn hf_deepstack_non_sequential_indexes_map_to_layer_keys() {
        let (client, device) = cpu_setup();
        let cfg = Qwen3VlVisionConfig {
            image_size: 16,
            patch_size: 4,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 12,
            num_heads: 2,
            spatial_merge: 2,
            projection_dim: 12,
            layer_norm_eps: 1e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_min_tokens: 1,
            image_max_tokens: 16,
            deepstack_visual_indexes: vec![5, 11],
        };
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let p = cfg.patch_size;
        let g = cfg.pos_grid_side();
        let merged = cfg.merged_width();
        let proj = cfg.projection_dim;

        let mut map = VarMap::<CpuRuntime>::new();
        let mut insert_fill = |name: &str, shape: &[usize], val: f32| {
            let t = if val == 0.0 {
                Tensor::<CpuRuntime>::zeros(shape, DType::F32, &device).unwrap()
            } else {
                let n: usize = shape.iter().product();
                Tensor::<CpuRuntime>::from_slice(&vec![val; n], shape, &device).unwrap()
            };
            map.insert(name.into(), t);
        };

        insert_fill("visual.patch_embed.proj.weight", &[h, 3, 2, p, p], 0.0);
        insert_fill("visual.patch_embed.proj.bias", &[h], 0.0);
        insert_fill("visual.pos_embed.weight", &[g * g, h], 0.0);

        for i in 0..cfg.num_layers {
            let s = format!("visual.blocks.{i}");
            insert_fill(&format!("{s}.norm1.weight"), &[h], 1.0);
            insert_fill(&format!("{s}.norm1.bias"), &[h], 0.0);
            insert_fill(&format!("{s}.norm2.weight"), &[h], 1.0);
            insert_fill(&format!("{s}.norm2.bias"), &[h], 0.0);
            insert_fill(&format!("{s}.attn.qkv.weight"), &[3 * h, h], 0.0);
            insert_fill(&format!("{s}.attn.qkv.bias"), &[3 * h], 0.0);
            insert_fill(&format!("{s}.attn.proj.weight"), &[h, h], 0.0);
            insert_fill(&format!("{s}.attn.proj.bias"), &[h], 0.0);
            insert_fill(&format!("{s}.mlp.linear_fc1.weight"), &[inter, h], 0.0);
            insert_fill(&format!("{s}.mlp.linear_fc1.bias"), &[inter], 0.0);
            insert_fill(&format!("{s}.mlp.linear_fc2.weight"), &[h, inter], 0.0);
            insert_fill(&format!("{s}.mlp.linear_fc2.bias"), &[h], 0.0);
        }

        insert_fill("visual.merger.norm.weight", &[h], 1.0);
        insert_fill("visual.merger.norm.bias", &[h], 0.0);
        insert_fill("visual.merger.linear_fc1.weight", &[merged, merged], 0.0);
        insert_fill("visual.merger.linear_fc1.bias", &[merged], 0.0);
        insert_fill("visual.merger.linear_fc2.weight", &[proj, merged], 0.0);
        insert_fill("visual.merger.linear_fc2.bias", &[proj], 0.0);

        for (i, bias_val) in [1.0f32, 2.0f32].into_iter().enumerate() {
            let s = format!("visual.deepstack_merger_list.{i}");
            insert_fill(&format!("{s}.norm.weight"), &[merged], 1.0);
            insert_fill(&format!("{s}.norm.bias"), &[merged], 0.0);
            insert_fill(&format!("{s}.linear_fc1.weight"), &[merged, merged], 0.0);
            insert_fill(&format!("{s}.linear_fc1.bias"), &[merged], 0.0);
            insert_fill(&format!("{s}.linear_fc2.weight"), &[proj, merged], 0.0);
            insert_fill(&format!("{s}.linear_fc2.bias"), &[proj], bias_val);
        }

        let mut vb = VarBuilder::new(&mut map, &device);
        let vision = from_hf_varbuilder(&mut vb, &cfg).unwrap();
        let pixels = Tensor::<CpuRuntime>::zeros(&[1, 3, 16, 16], DType::F32, &device).unwrap();
        let (main, deepstack) = vision
            .encode_tensor_with_deepstack(&client, &pixels)
            .unwrap();
        assert_eq!(main.shape(), &[4, proj]);
        assert_eq!(deepstack.len(), 2);
        assert_eq!(deepstack[0].shape(), &[4, proj]);
        assert_eq!(deepstack[1].shape(), &[4, proj]);
        assert_eq!(deepstack[0].to_vec::<f32>(), vec![1.0; 4 * proj]);
        assert_eq!(deepstack[1].to_vec::<f32>(), vec![2.0; 4 * proj]);
    }
}
