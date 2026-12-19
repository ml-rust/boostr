//! SafeTensors checkpoint loader for the Moonshine v2 Streaming frontend and encoder.
//!
//! Reads `config.json` and `model.safetensors` (or sharded
//! `model.safetensors.index.json`) and loads `model.encoder.*`:
//! - `model.encoder.embedder.comp.log_k`
//! - `model.encoder.embedder.linear.weight`
//! - `model.encoder.embedder.conv1.weight`
//! - `model.encoder.embedder.conv1.bias`
//! - `model.encoder.embedder.conv2.weight`
//! - `model.encoder.embedder.conv2.bias`
//! - `model.encoder.layers.{i}.{input_layernorm.gamma, post_attention_layernorm.gamma, self_attn.*, mlp.*}`
//! - `model.encoder.final_norm.gamma`

use std::path::Path;

use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::{MoonshineConfig, MoonshineEncoderConfig};
use crate::model::audio::moonshine::encoder::{
    DEFAULT_LAYERNORM_EPS, MoonshineEncoder, MoonshineEncoderLayer, MoonshineEncoderLayerWeights,
    UnitOffsetLayerNorm,
};
use crate::model::audio::moonshine::frontend::{MoonshineFrontend, MoonshineFrontendWeights};
use crate::nn::weight::Weight;
use crate::nn::{VarBuilder, VarMap};

/// Loaded Moonshine v2 Streaming frontend paired with its parsed `config.json`.
pub struct MoonshineFrontendCheckpoint<R: Runtime<DType = DType>> {
    pub frontend: MoonshineFrontend<R>,
    pub config: MoonshineConfig,
}

/// Loaded Moonshine v2 Streaming encoder paired with its parsed `config.json`.
pub struct MoonshineEncoderCheckpoint<R: Runtime<DType = DType>> {
    pub encoder: MoonshineEncoder<R>,
    pub config: MoonshineConfig,
}

const EMBEDDER_PREFIX: &str = "model.encoder.embedder.";
const ENCODER_PREFIX: &str = "model.encoder.";

type CastToDtype<'a, R> = (&'a dyn Fn(&Tensor<R>) -> Result<Tensor<R>>, DType);

impl<R: Runtime<DType = DType>> MoonshineFrontend<R> {
    /// Build a [`MoonshineFrontend`] from a [`VarBuilder`] rooted at the
    /// checkpoint's top-level namespace.
    pub fn from_varbuilder(
        vb: &mut VarBuilder<'_, R>,
        encoder_cfg: &MoonshineEncoderConfig,
    ) -> Result<Self> {
        let frame_len = encoder_cfg.frame_len()?;
        let mut emb = vb.pp("model.encoder.embedder");
        let log_k = emb.take_tensor("comp.log_k")?;
        let linear_weight = emb.take_tensor("linear.weight")?;
        let conv1_weight = emb.take_tensor("conv1.weight")?;
        let conv1_bias = emb.take_tensor("conv1.bias")?;
        let conv2_weight = emb.take_tensor("conv2.weight")?;
        let conv2_bias = emb.take_tensor("conv2.bias")?;

        Self::new(
            MoonshineFrontendWeights {
                log_k,
                linear_weight,
                conv1_weight,
                conv1_bias,
                conv2_weight,
                conv2_bias,
            },
            frame_len,
            encoder_cfg.hidden_size,
        )
    }

    /// Load a checkpoint directory, keeping tensors in their stored dtype.
    pub fn from_checkpoint<P: AsRef<Path>>(
        dir: P,
        device: &R::Device,
    ) -> Result<MoonshineFrontendCheckpoint<R>> {
        Self::load_checkpoint(dir.as_ref(), device, None)
    }

    /// Load a checkpoint directory, casting weights to `compute_dtype`.
    pub fn from_checkpoint_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        compute_dtype: DType,
    ) -> Result<MoonshineFrontendCheckpoint<R>> {
        validate_compute_dtype::<R>(compute_dtype)?;
        let cast = |t: &Tensor<R>| client.cast(t, compute_dtype).map_err(Error::Numr);
        Self::load_checkpoint(dir.as_ref(), device, Some((&cast, compute_dtype)))
    }

    fn load_checkpoint(
        dir: &Path,
        device: &R::Device,
        cast_to: Option<CastToDtype<'_, R>>,
    ) -> Result<MoonshineFrontendCheckpoint<R>> {
        let config = read_config(&dir.join("config.json"))?;
        let mut varmap = load_safetensors_varmap::<R>(dir, device)?;
        if let Some((cast, target)) = cast_to {
            cast_prefixed_tensors(&mut varmap, EMBEDDER_PREFIX, cast, target)?;
        }
        let mut vb = VarBuilder::new(&mut varmap, device);
        let frontend = Self::from_varbuilder(&mut vb, &config.encoder_config)?;
        Ok(MoonshineFrontendCheckpoint { frontend, config })
    }
}

impl<R: Runtime<DType = DType>> MoonshineEncoder<R> {
    /// Build a [`MoonshineEncoder`] from a [`VarBuilder`] rooted at the
    /// checkpoint's top-level namespace.
    pub fn from_varbuilder(
        vb: &mut VarBuilder<'_, R>,
        encoder_cfg: &MoonshineEncoderConfig,
    ) -> Result<Self> {
        let embedder = MoonshineFrontend::from_varbuilder(vb, encoder_cfg)?;
        let num_layers = encoder_cfg.num_hidden_layers;
        if encoder_cfg.sliding_windows.len() != num_layers {
            return Err(Error::InvalidArgument {
                arg: "sliding_windows",
                reason: format!(
                    "expected {num_layers} sliding windows matching num_hidden_layers, got {}",
                    encoder_cfg.sliding_windows.len()
                ),
            });
        }

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let mut layer_vb = vb.pp(&format!("model.encoder.layers.{i}"));
            let input_layernorm_gamma = layer_vb.take_tensor("input_layernorm.gamma")?;

            let mut attn_vb = layer_vb.pp("self_attn");
            let q_proj_weight = attn_vb.take_tensor("q_proj.weight")?;
            let k_proj_weight = attn_vb.take_tensor("k_proj.weight")?;
            let v_proj_weight = attn_vb.take_tensor("v_proj.weight")?;
            let o_proj_weight = attn_vb.take_tensor("o_proj.weight")?;
            let (q_proj_bias, k_proj_bias, v_proj_bias, o_proj_bias) = if encoder_cfg.attention_bias
            {
                (
                    Some(attn_vb.take_tensor("q_proj.bias")?),
                    Some(attn_vb.take_tensor("k_proj.bias")?),
                    Some(attn_vb.take_tensor("v_proj.bias")?),
                    Some(attn_vb.take_tensor("o_proj.bias")?),
                )
            } else {
                (None, None, None, None)
            };

            let post_attention_layernorm_gamma =
                layer_vb.take_tensor("post_attention_layernorm.gamma")?;

            let mut mlp_vb = layer_vb.pp("mlp");
            let fc1_weight = mlp_vb.take_tensor("fc1.weight")?;
            let fc1_bias = mlp_vb.take_tensor("fc1.bias")?;
            let fc2_weight = mlp_vb.take_tensor("fc2.weight")?;
            let fc2_bias = mlp_vb.take_tensor("fc2.bias")?;

            let layer = MoonshineEncoderLayer::new(
                MoonshineEncoderLayerWeights {
                    input_layernorm_gamma,
                    q_proj_weight,
                    q_proj_bias,
                    k_proj_weight,
                    k_proj_bias,
                    v_proj_weight,
                    v_proj_bias,
                    o_proj_weight,
                    o_proj_bias,
                    post_attention_layernorm_gamma,
                    fc1_weight,
                    fc1_bias,
                    fc2_weight,
                    fc2_bias,
                },
                encoder_cfg,
                encoder_cfg.sliding_windows[i],
            )?;
            layers.push(layer);
        }

        let mut enc_vb = vb.pp("model.encoder");
        let final_norm_gamma = enc_vb.take_tensor("final_norm.gamma")?;
        let final_norm = UnitOffsetLayerNorm::new(
            final_norm_gamma,
            encoder_cfg.hidden_size,
            DEFAULT_LAYERNORM_EPS,
        )?;

        Self::new(embedder, layers, final_norm)
    }

    /// Load an encoder from a checkpoint directory, keeping tensors in their stored dtype.
    pub fn from_checkpoint<P: AsRef<Path>>(
        dir: P,
        device: &R::Device,
    ) -> Result<MoonshineEncoderCheckpoint<R>> {
        Self::load_checkpoint(dir.as_ref(), device, None)
    }

    /// Load an encoder from a checkpoint directory, casting only `model.encoder.*`
    /// weights to `compute_dtype` (leaving decoder weights untouched).
    pub fn from_checkpoint_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        compute_dtype: DType,
    ) -> Result<MoonshineEncoderCheckpoint<R>> {
        validate_compute_dtype::<R>(compute_dtype)?;
        let cast = |t: &Tensor<R>| client.cast(t, compute_dtype).map_err(Error::Numr);
        Self::load_checkpoint(dir.as_ref(), device, Some((&cast, compute_dtype)))
    }

    fn load_checkpoint(
        dir: &Path,
        device: &R::Device,
        cast_to: Option<CastToDtype<'_, R>>,
    ) -> Result<MoonshineEncoderCheckpoint<R>> {
        let config = read_config(&dir.join("config.json"))?;
        let mut varmap = load_safetensors_varmap::<R>(dir, device)?;
        if let Some((cast, target)) = cast_to {
            cast_prefixed_tensors(&mut varmap, ENCODER_PREFIX, cast, target)?;
        }
        let mut vb = VarBuilder::new(&mut varmap, device);
        let encoder = Self::from_varbuilder(&mut vb, &config.encoder_config)?;
        Ok(MoonshineEncoderCheckpoint { encoder, config })
    }
}

fn cast_prefixed_tensors<R: Runtime<DType = DType>>(
    varmap: &mut VarMap<R>,
    prefix: &str,
    cast: &dyn Fn(&Tensor<R>) -> Result<Tensor<R>>,
    target: DType,
) -> Result<()> {
    let names: Vec<String> = varmap
        .names()
        .filter(|name| name.starts_with(prefix))
        .map(str::to_string)
        .collect();
    for name in names {
        let Ok(Weight::Standard(tensor)) = varmap.get(&name) else {
            continue;
        };
        if tensor.dtype() == target {
            continue;
        }
        let converted = cast(tensor)?;
        varmap.insert(name, converted);
    }
    Ok(())
}

fn validate_compute_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<()> {
    if !dtype.is_float() || !R::computes_float_dtype(dtype) {
        return Err(Error::InvalidArgument {
            arg: "dtype",
            reason: format!(
                "dtype {dtype:?} is not supported for floating-point compute on this runtime"
            ),
        });
    }
    Ok(())
}

fn read_config(path: &Path) -> Result<MoonshineConfig> {
    let bytes = std::fs::read(path).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", path.display()),
    })?;
    serde_json::from_slice(&bytes).map_err(|e| Error::ModelError {
        reason: format!("parsing {}: {e}", path.display()),
    })
}

fn load_safetensors_varmap<R: Runtime<DType = DType>>(
    dir: &Path,
    device: &R::Device,
) -> Result<VarMap<R>> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return VarMap::<R>::from_safetensors(&single, device);
    }
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        return VarMap::<R>::from_safetensors_sharded(dir, device).map_err(|e| Error::ModelError {
            reason: format!("loading sharded checkpoint via {}: {e}", index.display()),
        });
    }
    Err(Error::ModelError {
        reason: format!(
            "no model.safetensors or model.safetensors.index.json found in {}",
            dir.display()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio::moonshine::frontend::CONV_KERNEL_SIZE;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn sample_encoder_cfg(hidden_size: usize) -> MoonshineEncoderConfig {
        MoonshineEncoderConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            frame_ms: 5.0,
            head_dim: 4,
            hidden_act: "gelu".to_string(),
            hidden_size,
            intermediate_size: hidden_size * 4,
            max_position_embeddings: 64,
            model_type: "moonshine_streaming_encoder".to_string(),
            num_attention_heads: 1,
            num_hidden_layers: 1,
            num_key_value_heads: 1,
            sample_rate: 16000,
            sliding_windows: vec![[16, 4]],
        }
    }

    #[test]
    fn varbuilder_loads_exact_embedder_keys() {
        let (_client, device) = cpu_setup();
        let h = 4usize;
        let mid = h * 2;
        let frame_len = 80usize;

        let mut map = VarMap::<CpuRuntime>::new();
        map.insert(
            "model.encoder.embedder.comp.log_k".into(),
            Tensor::zeros(&[1], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.linear.weight".into(),
            Tensor::zeros(&[h, frame_len], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv1.weight".into(),
            Tensor::zeros(&[mid, h, CONV_KERNEL_SIZE], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv1.bias".into(),
            Tensor::zeros(&[mid], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv2.weight".into(),
            Tensor::zeros(&[h, mid, CONV_KERNEL_SIZE], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv2.bias".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );

        let mut vb = VarBuilder::new(&mut map, &device);
        let fe = MoonshineFrontend::from_varbuilder(&mut vb, &sample_encoder_cfg(h)).unwrap();
        assert_eq!(fe.frame_len(), frame_len);
        assert_eq!(fe.hidden_size(), h);
        assert_eq!(fe.dtype(), DType::F32);
    }

    #[test]
    fn validate_compute_dtype_rejects_non_float() {
        assert!(validate_compute_dtype::<CpuRuntime>(DType::F32).is_ok());
        assert!(validate_compute_dtype::<CpuRuntime>(DType::F64).is_ok());
        assert!(validate_compute_dtype::<CpuRuntime>(DType::I32).is_err());
    }

    #[test]
    fn varbuilder_loads_exact_encoder_keys() {
        let (_client, device) = cpu_setup();
        let h = 4usize;
        let mid = h * 2;
        let inter = h * 4;
        let frame_len = 80usize;
        let cfg = sample_encoder_cfg(h);

        let mut map = VarMap::<CpuRuntime>::new();
        map.insert(
            "model.encoder.embedder.comp.log_k".into(),
            Tensor::zeros(&[1], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.linear.weight".into(),
            Tensor::zeros(&[h, frame_len], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv1.weight".into(),
            Tensor::zeros(&[mid, h, CONV_KERNEL_SIZE], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv1.bias".into(),
            Tensor::zeros(&[mid], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv2.weight".into(),
            Tensor::zeros(&[h, mid, CONV_KERNEL_SIZE], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.embedder.conv2.bias".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.input_layernorm.gamma".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.q_proj.weight".into(),
            Tensor::zeros(&[h, h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.k_proj.weight".into(),
            Tensor::zeros(&[h, h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.v_proj.weight".into(),
            Tensor::zeros(&[h, h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.o_proj.weight".into(),
            Tensor::zeros(&[h, h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.post_attention_layernorm.gamma".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc1.weight".into(),
            Tensor::zeros(&[inter, h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc1.bias".into(),
            Tensor::zeros(&[inter], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc2.weight".into(),
            Tensor::zeros(&[h, inter], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc2.bias".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );
        map.insert(
            "model.encoder.final_norm.gamma".into(),
            Tensor::zeros(&[h], DType::F32, &device).unwrap(),
        );

        let mut vb = VarBuilder::new(&mut map, &device);
        let enc = MoonshineEncoder::from_varbuilder(&mut vb, &cfg).unwrap();
        assert_eq!(enc.num_layers(), 1);
        assert_eq!(enc.hidden_size(), h);
        assert_eq!(enc.dtype(), DType::F32);
    }
}
