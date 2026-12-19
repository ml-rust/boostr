//! SafeTensors checkpoint loader for the Moonshine v2 Streaming frontend, encoder, decoder, and full model.
//!
//! Reads `config.json` and `model.safetensors` (or sharded
//! `model.safetensors.index.json`) and loads:
//! - `model.encoder.embedder.{comp.log_k, linear.weight, conv1.{weight,bias}, conv2.{weight,bias}}`
//! - `model.encoder.layers.{i}.{input_layernorm.gamma, post_attention_layernorm.gamma, self_attn.*, mlp.*}`
//! - `model.encoder.final_norm.gamma`
//! - `model.decoder.{embed_tokens.weight, pos_emb.weight, proj.weight?, norm.weight}`
//! - `model.decoder.layers.{i}.{input_layernorm.weight, self_attn.*, post_attention_layernorm.weight, encoder_attn.*, final_layernorm.weight, mlp.*}`
//! - `proj_out.weight` (when `tie_word_embeddings` is `false`)

use std::path::Path;

use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::{MoonshineConfig, MoonshineEncoderConfig};
use crate::model::audio::moonshine::decoder::{
    BiasFreeLayerNorm, MoonshineDecoder, MoonshineDecoderLayer, MoonshineDecoderLayerWeights,
};
use crate::model::audio::moonshine::encoder::{
    DEFAULT_LAYERNORM_EPS, MoonshineEncoder, MoonshineEncoderLayer, MoonshineEncoderLayerWeights,
    UnitOffsetLayerNorm,
};
use crate::model::audio::moonshine::frontend::{MoonshineFrontend, MoonshineFrontendWeights};
use crate::model::audio::moonshine::model::MoonshineModel;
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

/// Loaded full Moonshine v2 Streaming model paired with its parsed `config.json`.
pub struct MoonshineModelCheckpoint<R: Runtime<DType = DType>> {
    pub model: MoonshineModel<R>,
    pub config: MoonshineConfig,
}

const EMBEDDER_PREFIX: &str = "model.encoder.embedder.";
const ENCODER_PREFIX: &str = "model.encoder.";
const DECODER_PREFIX: &str = "model.decoder.";
const PROJ_OUT_KEY: &str = "proj_out.weight";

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

impl<R: Runtime<DType = DType>> MoonshineDecoder<R> {
    /// Build a [`MoonshineDecoder`] from a [`VarBuilder`] rooted at the
    /// checkpoint's top-level namespace.
    pub fn from_varbuilder(vb: &mut VarBuilder<'_, R>, config: &MoonshineConfig) -> Result<Self> {
        let dec_cfg = config.decoder_config();
        let mut dec_vb = vb.pp("model.decoder");
        let embed_tokens = dec_vb.take_tensor("embed_tokens.weight")?;
        let pos_emb = dec_vb.take_tensor("pos_emb.weight")?;
        let proj_weight =
            if config.encoder_hidden_size != config.hidden_size || dec_vb.contains("proj.weight") {
                Some(dec_vb.take_tensor("proj.weight")?)
            } else {
                None
            };

        let mut layers = Vec::with_capacity(dec_cfg.num_hidden_layers);
        for i in 0..dec_cfg.num_hidden_layers {
            let mut layer_vb = vb.pp(&format!("model.decoder.layers.{i}"));
            let input_layernorm_weight = layer_vb.take_tensor("input_layernorm.weight")?;

            let mut self_vb = layer_vb.pp("self_attn");
            let self_q_proj_weight = self_vb.take_tensor("q_proj.weight")?;
            let self_k_proj_weight = self_vb.take_tensor("k_proj.weight")?;
            let self_v_proj_weight = self_vb.take_tensor("v_proj.weight")?;
            let self_o_proj_weight = self_vb.take_tensor("o_proj.weight")?;
            let (self_q_proj_bias, self_k_proj_bias, self_v_proj_bias) = if dec_cfg.attention_bias {
                (
                    Some(self_vb.take_tensor("q_proj.bias")?),
                    Some(self_vb.take_tensor("k_proj.bias")?),
                    Some(self_vb.take_tensor("v_proj.bias")?),
                )
            } else {
                (None, None, None)
            };

            let post_attention_layernorm_weight =
                layer_vb.take_tensor("post_attention_layernorm.weight")?;

            let mut enc_attn_vb = layer_vb.pp("encoder_attn");
            let enc_q_proj_weight = enc_attn_vb.take_tensor("q_proj.weight")?;
            let enc_k_proj_weight = enc_attn_vb.take_tensor("k_proj.weight")?;
            let enc_v_proj_weight = enc_attn_vb.take_tensor("v_proj.weight")?;
            let enc_o_proj_weight = enc_attn_vb.take_tensor("o_proj.weight")?;
            let (enc_q_proj_bias, enc_k_proj_bias, enc_v_proj_bias) = if dec_cfg.attention_bias {
                (
                    Some(enc_attn_vb.take_tensor("q_proj.bias")?),
                    Some(enc_attn_vb.take_tensor("k_proj.bias")?),
                    Some(enc_attn_vb.take_tensor("v_proj.bias")?),
                )
            } else {
                (None, None, None)
            };

            let final_layernorm_weight = layer_vb.take_tensor("final_layernorm.weight")?;

            let mut mlp_vb = layer_vb.pp("mlp");
            let fc1_weight = mlp_vb.take_tensor("fc1.weight")?;
            let fc1_bias = mlp_vb.take_tensor("fc1.bias")?;
            let fc2_weight = mlp_vb.take_tensor("fc2.weight")?;
            let fc2_bias = mlp_vb.take_tensor("fc2.bias")?;

            layers.push(MoonshineDecoderLayer::new(
                MoonshineDecoderLayerWeights {
                    input_layernorm_weight,
                    self_q_proj_weight,
                    self_q_proj_bias,
                    self_k_proj_weight,
                    self_k_proj_bias,
                    self_v_proj_weight,
                    self_v_proj_bias,
                    self_o_proj_weight,
                    post_attention_layernorm_weight,
                    enc_q_proj_weight,
                    enc_q_proj_bias,
                    enc_k_proj_weight,
                    enc_k_proj_bias,
                    enc_v_proj_weight,
                    enc_v_proj_bias,
                    enc_o_proj_weight,
                    final_layernorm_weight,
                    fc1_weight,
                    fc1_bias,
                    fc2_weight,
                    fc2_bias,
                },
                &dec_cfg,
            )?);
        }

        let mut norm_vb = vb.pp("model.decoder");
        let norm_weight = norm_vb.take_tensor("norm.weight")?;
        let norm = BiasFreeLayerNorm::new(norm_weight, dec_cfg.hidden_size, DEFAULT_LAYERNORM_EPS)?;

        Self::new(
            embed_tokens,
            pos_emb,
            proj_weight,
            layers,
            norm,
            config.encoder_hidden_size,
            &dec_cfg,
        )
    }
}

impl<R: Runtime<DType = DType>> MoonshineModel<R> {
    /// Build a full [`MoonshineModel`] from a [`VarBuilder`] rooted at the
    /// checkpoint's top-level namespace.
    pub fn from_varbuilder(vb: &mut VarBuilder<'_, R>, config: &MoonshineConfig) -> Result<Self> {
        let encoder = MoonshineEncoder::from_varbuilder(vb, &config.encoder_config)?;
        let decoder = MoonshineDecoder::from_varbuilder(vb, config)?;
        let proj_out = if config.tie_word_embeddings && !vb.contains(PROJ_OUT_KEY) {
            None
        } else {
            Some(vb.take_tensor(PROJ_OUT_KEY)?)
        };
        Self::new(encoder, decoder, proj_out, config.clone())
    }

    /// Load a full model from a checkpoint directory, keeping tensors in their stored dtype.
    pub fn from_checkpoint<P: AsRef<Path>>(
        dir: P,
        device: &R::Device,
    ) -> Result<MoonshineModelCheckpoint<R>> {
        Self::load_checkpoint(dir.as_ref(), device, None)
    }

    /// Load a full model from a checkpoint directory, casting weights to `compute_dtype`.
    pub fn from_checkpoint_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        compute_dtype: DType,
    ) -> Result<MoonshineModelCheckpoint<R>> {
        validate_compute_dtype::<R>(compute_dtype)?;
        let cast = |t: &Tensor<R>| client.cast(t, compute_dtype).map_err(Error::Numr);
        Self::load_checkpoint(dir.as_ref(), device, Some((&cast, compute_dtype)))
    }

    fn load_checkpoint(
        dir: &Path,
        device: &R::Device,
        cast_to: Option<CastToDtype<'_, R>>,
    ) -> Result<MoonshineModelCheckpoint<R>> {
        let config = read_config(&dir.join("config.json"))?;
        let mut varmap = load_safetensors_varmap::<R>(dir, device)?;
        if let Some((cast, target)) = cast_to {
            cast_prefixed_tensors(&mut varmap, ENCODER_PREFIX, cast, target)?;
            cast_prefixed_tensors(&mut varmap, DECODER_PREFIX, cast, target)?;
            cast_exact_tensor(&mut varmap, PROJ_OUT_KEY, cast, target)?;
        }
        let mut vb = VarBuilder::new(&mut varmap, device);
        let model = Self::from_varbuilder(&mut vb, &config)?;
        Ok(MoonshineModelCheckpoint { model, config })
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
        cast_exact_tensor(varmap, &name, cast, target)?;
    }
    Ok(())
}

fn cast_exact_tensor<R: Runtime<DType = DType>>(
    varmap: &mut VarMap<R>,
    name: &str,
    cast: &dyn Fn(&Tensor<R>) -> Result<Tensor<R>>,
    target: DType,
) -> Result<()> {
    let Ok(Weight::Standard(tensor)) = varmap.get(name) else {
        return Ok(());
    };
    if tensor.dtype() == target {
        return Ok(());
    }
    let converted = cast(tensor)?;
    varmap.insert(name.to_string(), converted);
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

    #[test]
    fn varbuilder_loads_full_moonshine_model_keys() {
        use crate::model::audio::moonshine::config::MoonshineRopeParameters;

        let (_client, device) = cpu_setup();
        let enc_h = 4usize;
        let dec_h = 8usize;
        let mid = enc_h * 2;
        let enc_inter = enc_h * 2;
        let dec_inter = dec_h * 2;
        let vocab = 12usize;
        let max_pos = 16usize;
        let frame_len = 80usize;

        let cfg = MoonshineConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            bos_token_id: 1,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            encoder_hidden_size: enc_h,
            ffn_mult: 2.0,
            head_dim: 4,
            hidden_act: "silu".to_string(),
            hidden_size: dec_h,
            intermediate_size: dec_inter,
            is_encoder_decoder: true,
            max_position_embeddings: max_pos,
            model_type: "moonshine_streaming".to_string(),
            num_attention_heads: 2,
            num_hidden_layers: 1,
            num_key_value_heads: 1,
            pad_head_dim_to_multiple_of: None,
            rope_parameters: MoonshineRopeParameters {
                partial_rotary_factor: 0.5,
                rope_theta: 10000.0,
                rope_type: "default".to_string(),
            },
            tie_word_embeddings: false,
            use_cache: true,
            vocab_size: vocab,
            encoder_config: MoonshineEncoderConfig {
                attention_bias: false,
                attention_dropout: 0.0,
                frame_ms: 5.0,
                head_dim: 4,
                hidden_act: "gelu".to_string(),
                hidden_size: enc_h,
                intermediate_size: enc_inter,
                max_position_embeddings: max_pos,
                model_type: "moonshine_streaming_encoder".to_string(),
                num_attention_heads: 1,
                num_hidden_layers: 1,
                num_key_value_heads: 1,
                sample_rate: 16000,
                sliding_windows: vec![[4, 2]],
            },
        };

        let mut map = VarMap::<CpuRuntime>::new();
        let z = |shape: &[usize]| Tensor::<CpuRuntime>::zeros(shape, DType::F32, &device).unwrap();

        // Encoder
        map.insert("model.encoder.embedder.comp.log_k".into(), z(&[1]));
        map.insert(
            "model.encoder.embedder.linear.weight".into(),
            z(&[enc_h, frame_len]),
        );
        map.insert(
            "model.encoder.embedder.conv1.weight".into(),
            z(&[mid, enc_h, CONV_KERNEL_SIZE]),
        );
        map.insert("model.encoder.embedder.conv1.bias".into(), z(&[mid]));
        map.insert(
            "model.encoder.embedder.conv2.weight".into(),
            z(&[enc_h, mid, CONV_KERNEL_SIZE]),
        );
        map.insert("model.encoder.embedder.conv2.bias".into(), z(&[enc_h]));
        map.insert(
            "model.encoder.layers.0.input_layernorm.gamma".into(),
            z(&[enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.q_proj.weight".into(),
            z(&[enc_h, enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.k_proj.weight".into(),
            z(&[enc_h, enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.v_proj.weight".into(),
            z(&[enc_h, enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.self_attn.o_proj.weight".into(),
            z(&[enc_h, enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.post_attention_layernorm.gamma".into(),
            z(&[enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc1.weight".into(),
            z(&[enc_inter, enc_h]),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc1.bias".into(),
            z(&[enc_inter]),
        );
        map.insert(
            "model.encoder.layers.0.mlp.fc2.weight".into(),
            z(&[enc_h, enc_inter]),
        );
        map.insert("model.encoder.layers.0.mlp.fc2.bias".into(), z(&[enc_h]));
        map.insert("model.encoder.final_norm.gamma".into(), z(&[enc_h]));

        // Decoder (GQA q_dim=8, kv_dim=4; enc_h=4 != dec_h=8 -> proj.weight)
        map.insert(
            "model.decoder.embed_tokens.weight".into(),
            z(&[vocab, dec_h]),
        );
        map.insert("model.decoder.pos_emb.weight".into(), z(&[max_pos, enc_h]));
        map.insert("model.decoder.proj.weight".into(), z(&[dec_h, enc_h]));
        map.insert(
            "model.decoder.layers.0.input_layernorm.weight".into(),
            z(&[dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.self_attn.q_proj.weight".into(),
            z(&[8, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.self_attn.k_proj.weight".into(),
            z(&[4, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.self_attn.v_proj.weight".into(),
            z(&[4, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.self_attn.o_proj.weight".into(),
            z(&[dec_h, 8]),
        );
        map.insert(
            "model.decoder.layers.0.post_attention_layernorm.weight".into(),
            z(&[dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.encoder_attn.q_proj.weight".into(),
            z(&[8, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.encoder_attn.k_proj.weight".into(),
            z(&[4, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.encoder_attn.v_proj.weight".into(),
            z(&[4, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.encoder_attn.o_proj.weight".into(),
            z(&[dec_h, 8]),
        );
        map.insert(
            "model.decoder.layers.0.final_layernorm.weight".into(),
            z(&[dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.mlp.fc1.weight".into(),
            z(&[2 * dec_inter, dec_h]),
        );
        map.insert(
            "model.decoder.layers.0.mlp.fc1.bias".into(),
            z(&[2 * dec_inter]),
        );
        map.insert(
            "model.decoder.layers.0.mlp.fc2.weight".into(),
            z(&[dec_h, dec_inter]),
        );
        map.insert("model.decoder.layers.0.mlp.fc2.bias".into(), z(&[dec_h]));
        map.insert("model.decoder.norm.weight".into(), z(&[dec_h]));

        // Untied output projection
        map.insert("proj_out.weight".into(), z(&[vocab, dec_h]));

        let mut vb = VarBuilder::new(&mut map, &device);
        let model = MoonshineModel::from_varbuilder(&mut vb, &cfg).unwrap();
        assert_eq!(model.encoder().num_layers(), 1);
        assert_eq!(model.decoder().num_layers(), 1);
        assert_eq!(model.decoder().hidden_size(), dec_h);
        assert_eq!(model.decoder().encoder_hidden_size(), enc_h);
        assert_eq!(model.dtype(), DType::F32);
    }
}
