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

    for i in 0..cfg.deepstack_visual_indexes.len() {
        let s = format!("visual.deepstack_merger_list.{i}");
        let d = format!("v.deepstack.{i}");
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
