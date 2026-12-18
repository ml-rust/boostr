//! Smart Turn v3 model architecture and inference pass.
//!
//! Runs a Whisper-tiny encoder over `[B, 80, 800]` log-mel spectrograms, pools
//! the `[B, 400, 384]` sequence via tanh attention pooling, and predicts a
//! turn-completion probability in `[0.0, 1.0]`.

use super::config::SmartTurnConfig;
use crate::error::{Error, Result};
use crate::model::audio::whisper::WhisperEncoder;
use crate::nn::{LayerNorm, Linear, VarBuilder};
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use crate::readback::scalar_f32;
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, MatmulOps, NormalizationOps, ReduceOps, ScalarOps, ShapeOps,
    TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

const ENCODER_PREFIXES: [&str; 3] = ["encoder", "whisper.encoder", "model.encoder"];

/// Smart Turn v3 turn-detection network.
pub struct SmartTurn<R: Runtime> {
    encoder: WhisperEncoder<R>,
    pool_fc1: Linear<R>,
    pool_fc2: Linear<R>,
    cls_fc1: Linear<R>,
    cls_norm: LayerNorm<R>,
    cls_fc2: Linear<R>,
    cls_fc3: Linear<R>,
    config: SmartTurnConfig,
}

impl<R: Runtime<DType = DType>> SmartTurn<R> {
    /// Load from `vb` using `config`.
    ///
    /// Probes `"encoder."`, `"whisper.encoder."`, `"model.encoder."`, or bare
    /// `""` for the Whisper encoder prefix via `VarMap::contains`, and tolerates
    /// classifier layers exported with or without a dropout index gap.
    pub fn from_varbuilder(vb: &mut VarBuilder<'_, R>, config: &SmartTurnConfig) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let audio_config = config.to_audio_config();
        let encoder = match detect_encoder_prefix(vb)? {
            Some(prefix) => {
                let mut enc_vb = vb.pp(prefix);
                WhisperEncoder::from_varbuilder(&mut enc_vb, &audio_config)?
            }
            None => WhisperEncoder::from_varbuilder(vb, &audio_config)?,
        };

        let mut pool_vb = vb.pp("pool_attention");
        let pool_fc1 = take_linear(&mut pool_vb, "0", config.pool_hidden_dim, config.d_model)?;
        let pool_fc2 = take_linear(&mut pool_vb, "2", 1, config.pool_hidden_dim)?;
        drop(pool_vb);

        let mut cls_vb = vb.pp("classifier");
        let cls_fc1 = take_linear(&mut cls_vb, "0", config.classifier_hidden_1, config.d_model)?;
        let cls_norm = take_layer_norm(&mut cls_vb, "1", config.classifier_hidden_1, 1e-5)?;
        let fc2_idx = resolve_first_present(&cls_vb, &["4", "3"])?;
        let cls_fc2 = take_linear(
            &mut cls_vb,
            fc2_idx,
            config.classifier_hidden_2,
            config.classifier_hidden_1,
        )?;
        let fc3_idx = resolve_first_present(&cls_vb, &["6", "5"])?;
        let cls_fc3 = take_linear(&mut cls_vb, fc3_idx, 1, config.classifier_hidden_2)?;
        drop(cls_vb);

        Ok(Self {
            encoder,
            pool_fc1,
            pool_fc2,
            cls_fc1,
            cls_norm,
            cls_fc2,
            cls_fc3,
            config: config.clone(),
        })
    }

    /// Architecture config for this model.
    pub fn config(&self) -> &SmartTurnConfig {
        &self.config
    }

    /// Weight dtype of the model encoder.
    pub fn dtype(&self) -> DType {
        self.encoder.dtype()
    }

    /// Run inference on log-mel tensor `mel` with shape `[B, 80, 800]`.
    ///
    /// Returns turn-completion probabilities with shape `[B, 1]` in `[0.0, 1.0]`.
    pub fn forward_mel<C>(&self, client: &C, mel: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let shape = mel.shape();
        if shape.len() != 3 || shape[0] == 0 {
            return Err(Error::InvalidArgument {
                arg: "mel",
                reason: format!(
                    "expected 3D mel tensor [B, {}, <= {}] with B >= 1, got {:?}",
                    self.config.num_mel_bins, self.config.max_frames, shape
                ),
            });
        }
        if shape[1] != self.config.num_mel_bins {
            return Err(Error::InvalidArgument {
                arg: "mel",
                reason: format!(
                    "expected {} mel bins on axis 1, got {}",
                    self.config.num_mel_bins, shape[1]
                ),
            });
        }
        if shape[2] == 0 || shape[2] > self.config.max_frames {
            return Err(Error::InvalidArgument {
                arg: "mel",
                reason: format!(
                    "expected frame count in 1..={} on axis 2, got {}",
                    self.config.max_frames, shape[2]
                ),
            });
        }

        // [B, 80, 800] -> [B, T, D] (e.g. [B, 400, 384])
        let hidden_states = self.encoder.forward_inference(client, mel)?;
        let hidden_shape = hidden_states.shape();
        let batch = hidden_shape[0];
        let seq_len = hidden_shape[1];
        let hidden_dim = hidden_shape[2];

        // Attention pooling over frames: softmax(scores^T) @ hidden_states
        let pool_h = self
            .pool_fc1
            .forward(client, &Var::new(hidden_states.clone(), false))?;
        let pool_act = client.tanh(pool_h.tensor()).map_err(Error::Numr)?;
        let scores = self.pool_fc2.forward(client, &Var::new(pool_act, false))?;
        let scores_b1t = scores
            .tensor()
            .reshape(&[batch, 1, seq_len])
            .map_err(Error::Numr)?;
        let weights_b1t = client.softmax(&scores_b1t, -1).map_err(Error::Numr)?;
        let pooled_b1d = client
            .matmul(&weights_b1t, &hidden_states)
            .map_err(Error::Numr)?;
        let pooled = pooled_b1d
            .reshape(&[batch, hidden_dim])
            .map_err(Error::Numr)?;

        // Classifier head: Linear -> LayerNorm -> GELU -> Linear -> GELU -> Linear -> Sigmoid
        let h1 = self.cls_fc1.forward(client, &Var::new(pooled, false))?;
        let h1 = self.cls_norm.forward(client, &h1)?;
        let h1 = client.gelu_erf(h1.tensor()).map_err(Error::Numr)?;
        let h2 = self.cls_fc2.forward(client, &Var::new(h1, false))?;
        let h2 = client.gelu_erf(h2.tensor()).map_err(Error::Numr)?;
        let logits = self.cls_fc3.forward(client, &Var::new(h2, false))?;

        client.sigmoid(logits.tensor()).map_err(Error::Numr)
    }

    /// Predict turn-completion probability for a single `[1, 80, 800]` mel tensor.
    pub fn predict_probability<C>(&self, client: &C, mel: &Tensor<R>) -> Result<f32>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let shape = mel.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Err(Error::InvalidArgument {
                arg: "mel",
                reason: format!(
                    "predict_probability requires batch size 1 ([1, {}, <= {}]), got {:?}",
                    self.config.num_mel_bins, self.config.max_frames, shape
                ),
            });
        }
        let probs = self.forward_mel(client, mel)?;
        scalar_f32(client, &probs)
    }
}

impl<R: Runtime<DType = DType>> std::fmt::Debug for SmartTurn<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmartTurn")
            .field("config", &self.config)
            .field("dtype", &self.dtype())
            .finish_non_exhaustive()
    }
}

fn detect_encoder_prefix<R: Runtime>(vb: &VarBuilder<'_, R>) -> Result<Option<&'static str>> {
    for prefix in ENCODER_PREFIXES {
        if vb.contains(&format!("{prefix}.conv1.weight")) {
            return Ok(Some(prefix));
        }
    }
    if vb.contains("conv1.weight") {
        return Ok(None);
    }
    Err(Error::ModelError {
        reason: format!(
            "missing Whisper encoder weights: expected '{}' (or under 'encoder.', 'whisper.encoder.', or 'model.encoder.')",
            vb.full_name("conv1.weight")
        ),
    })
}

fn resolve_first_present<'a, R: Runtime>(
    vb: &VarBuilder<'_, R>,
    candidates: &[&'a str],
) -> Result<&'a str> {
    for &idx in candidates {
        if vb.contains(&format!("{idx}.weight")) {
            return Ok(idx);
        }
    }
    let expected: Vec<String> = candidates
        .iter()
        .map(|idx| vb.full_name(&format!("{idx}.weight")))
        .collect();
    Err(Error::ModelError {
        reason: format!("weight not found: expected one of {}", expected.join(", ")),
    })
}

fn take_linear<R: Runtime<DType = DType>>(
    vb: &mut VarBuilder<'_, R>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Linear<R>> {
    let mut layer_vb = vb.pp(name);
    let weight = layer_vb.take_tensor("weight")?;
    let bias = layer_vb.take_tensor("bias")?;
    check_shape(&layer_vb, "weight", &weight, &[out_dim, in_dim])?;
    check_shape(&layer_vb, "bias", &bias, &[out_dim])?;
    Ok(Linear::new(weight, Some(bias), false))
}

fn take_layer_norm<R: Runtime<DType = DType>>(
    vb: &mut VarBuilder<'_, R>,
    name: &str,
    dim: usize,
    eps: f32,
) -> Result<LayerNorm<R>> {
    let mut norm_vb = vb.pp(name);
    let weight = norm_vb.take_tensor("weight")?;
    let bias = norm_vb.take_tensor("bias")?;
    check_shape(&norm_vb, "weight", &weight, &[dim])?;
    check_shape(&norm_vb, "bias", &bias, &[dim])?;
    Ok(LayerNorm::new(weight, bias, eps, false))
}

fn check_shape<R: Runtime>(
    vb: &VarBuilder<'_, R>,
    key: &str,
    tensor: &Tensor<R>,
    expected: &[usize],
) -> Result<()> {
    if tensor.shape() != expected {
        return Err(Error::ModelError {
            reason: format!(
                "{}: expected shape {expected:?}, got {:?}",
                vb.full_name(key),
                tensor.shape()
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::nn::VarMap;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    pub(in crate::model::audio::smart_turn) fn tiny_config() -> SmartTurnConfig {
        SmartTurnConfig {
            d_model: 16,
            num_heads: 2,
            num_layers: 1,
            ffn_dim: 32,
            num_mel_bins: 8,
            max_frames: 16,
            max_source_positions: 8,
            pool_hidden_dim: 8,
            classifier_hidden_1: 8,
            classifier_hidden_2: 4,
        }
    }

    pub(in crate::model::audio::smart_turn) fn det_f32(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761);
                ((x >> 8) as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect()
    }

    pub(in crate::model::audio::smart_turn) fn synthetic_varmap(
        cfg: &SmartTurnConfig,
        enc_prefix: &str,
        compact_classifier: bool,
        device: &CpuDevice,
    ) -> VarMap<CpuRuntime> {
        let mut map = VarMap::<CpuRuntime>::new();
        let mut seed = 1u32;

        let mut push = |name: String, shape: &[usize], val_override: Option<f32>| {
            let n: usize = shape.iter().product();
            let data = match val_override {
                Some(v) => vec![v; n],
                None => {
                    seed = seed.wrapping_add(17);
                    det_f32(n, seed)
                }
            };
            let t = Tensor::<CpuRuntime>::from_slice(&data, shape, device).expect("tensor");
            map.insert(name, t);
        };

        let ek = |suffix: &str| {
            if enc_prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{enc_prefix}{suffix}")
            }
        };

        push(
            ek("conv1.weight"),
            &[cfg.d_model, cfg.num_mel_bins, 3],
            None,
        );
        push(ek("conv1.bias"), &[cfg.d_model], None);
        push(ek("conv2.weight"), &[cfg.d_model, cfg.d_model, 3], None);
        push(ek("conv2.bias"), &[cfg.d_model], None);
        push(
            ek("embed_positions.weight"),
            &[cfg.max_source_positions, cfg.d_model],
            None,
        );
        for i in 0..cfg.num_layers {
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push(
                    ek(&format!("layers.{i}.self_attn.{proj}.weight")),
                    &[cfg.d_model, cfg.d_model],
                    None,
                );
                push(
                    ek(&format!("layers.{i}.self_attn.{proj}.bias")),
                    &[cfg.d_model],
                    None,
                );
            }
            push(
                ek(&format!("layers.{i}.self_attn_layer_norm.weight")),
                &[cfg.d_model],
                Some(1.0),
            );
            push(
                ek(&format!("layers.{i}.self_attn_layer_norm.bias")),
                &[cfg.d_model],
                Some(0.0),
            );
            push(
                ek(&format!("layers.{i}.fc1.weight")),
                &[cfg.ffn_dim, cfg.d_model],
                None,
            );
            push(ek(&format!("layers.{i}.fc1.bias")), &[cfg.ffn_dim], None);
            push(
                ek(&format!("layers.{i}.fc2.weight")),
                &[cfg.d_model, cfg.ffn_dim],
                None,
            );
            push(ek(&format!("layers.{i}.fc2.bias")), &[cfg.d_model], None);
            push(
                ek(&format!("layers.{i}.final_layer_norm.weight")),
                &[cfg.d_model],
                Some(1.0),
            );
            push(
                ek(&format!("layers.{i}.final_layer_norm.bias")),
                &[cfg.d_model],
                Some(0.0),
            );
        }
        push(ek("layer_norm.weight"), &[cfg.d_model], Some(1.0));
        push(ek("layer_norm.bias"), &[cfg.d_model], Some(0.0));

        // Attention pooling
        push(
            "pool_attention.0.weight".into(),
            &[cfg.pool_hidden_dim, cfg.d_model],
            None,
        );
        push("pool_attention.0.bias".into(), &[cfg.pool_hidden_dim], None);
        push(
            "pool_attention.2.weight".into(),
            &[1, cfg.pool_hidden_dim],
            None,
        );
        push("pool_attention.2.bias".into(), &[1], None);

        // Classifier head
        push(
            "classifier.0.weight".into(),
            &[cfg.classifier_hidden_1, cfg.d_model],
            None,
        );
        push("classifier.0.bias".into(), &[cfg.classifier_hidden_1], None);
        push(
            "classifier.1.weight".into(),
            &[cfg.classifier_hidden_1],
            Some(1.0),
        );
        push(
            "classifier.1.bias".into(),
            &[cfg.classifier_hidden_1],
            Some(0.0),
        );
        let (fc2_idx, fc3_idx) = if compact_classifier { (3, 5) } else { (4, 6) };
        push(
            format!("classifier.{fc2_idx}.weight"),
            &[cfg.classifier_hidden_2, cfg.classifier_hidden_1],
            None,
        );
        push(
            format!("classifier.{fc2_idx}.bias"),
            &[cfg.classifier_hidden_2],
            None,
        );
        push(
            format!("classifier.{fc3_idx}.weight"),
            &[1, cfg.classifier_hidden_2],
            None,
        );
        push(format!("classifier.{fc3_idx}.bias"), &[1], None);

        map
    }

    #[test]
    fn forward_mel_and_predict_probability_roundtrip_and_determinism() {
        let (client, device) = cpu_setup();
        let cfg = tiny_config();
        let mut map = synthetic_varmap(&cfg, "encoder.", false, &device);
        let mut vb = VarBuilder::new(&mut map, &device);
        let model = SmartTurn::from_varbuilder(&mut vb, &cfg).expect("build model");
        assert_eq!(model.dtype(), DType::F32);
        assert!(format!("{model:?}").contains("SmartTurn"));

        let mel_1 = Tensor::<CpuRuntime>::from_slice(
            &det_f32(cfg.num_mel_bins * cfg.max_frames, 77),
            &[1, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel_1");
        let out_1 = model.forward_mel(&client, &mel_1).expect("forward_mel B=1");
        assert_eq!(out_1.shape(), &[1, 1]);

        let p1 = model.predict_probability(&client, &mel_1).expect("prob 1");
        let p2 = model.predict_probability(&client, &mel_1).expect("prob 2");
        assert!((0.0..=1.0).contains(&p1), "probability out of range: {p1}");
        assert_eq!(p1, p2, "predict_probability must be deterministic");

        let mel_2_data = det_f32(2 * cfg.num_mel_bins * cfg.max_frames, 99);
        let frame_elems = cfg.num_mel_bins * cfg.max_frames;
        let mel_2 = Tensor::<CpuRuntime>::from_slice(
            &mel_2_data,
            &[2, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel_2");
        let out_2 = model.forward_mel(&client, &mel_2).expect("forward_mel B=2");
        assert_eq!(out_2.shape(), &[2, 1]);
        let out_2_vals = out_2.to_vec::<f32>();
        assert!(out_2_vals.iter().all(|v| (0.0..=1.0).contains(v)));
        for (idx, chunk) in mel_2_data.chunks_exact(frame_elems).enumerate() {
            let single = Tensor::<CpuRuntime>::from_slice(
                chunk,
                &[1, cfg.num_mel_bins, cfg.max_frames],
                &device,
            )
            .expect("single mel");
            let single_p = model
                .predict_probability(&client, &single)
                .expect("single prob");
            assert!(
                (out_2_vals[idx] - single_p).abs() < 1e-5,
                "batched output[{idx}]={} drifted from single={single_p}",
                out_2_vals[idx]
            );
        }

        let err = model
            .predict_probability(&client, &mel_2)
            .expect_err("batch size 2 must be rejected");
        assert!(matches!(err, Error::InvalidArgument { arg: "mel", .. }));
    }

    #[test]
    fn encoder_prefixes_and_compact_classifier_indices_are_supported() {
        let (client, device) = cpu_setup();
        let cfg = tiny_config();
        let mel = Tensor::<CpuRuntime>::from_slice(
            &det_f32(cfg.num_mel_bins * cfg.max_frames, 5),
            &[1, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel");

        let mut baseline = None;
        for (prefix, compact) in [
            ("encoder.", false),
            ("whisper.encoder.", false),
            ("model.encoder.", false),
            ("", true),
        ] {
            let mut map = synthetic_varmap(&cfg, prefix, compact, &device);
            let mut vb = VarBuilder::new(&mut map, &device);
            let model = SmartTurn::from_varbuilder(&mut vb, &cfg).expect("build model");
            let prob = model.predict_probability(&client, &mel).expect("predict");
            assert!((0.0..=1.0).contains(&prob));
            match baseline {
                None => baseline = Some(prob),
                Some(b) => assert_eq!(prob, b, "prefix={prefix} compact={compact} drifted"),
            }
        }
    }

    #[test]
    fn missing_keys_report_clear_model_error() {
        let (_client, device) = cpu_setup();
        let cfg = tiny_config();

        let mut empty = VarMap::<CpuRuntime>::new();
        let mut vb = VarBuilder::new(&mut empty, &device);
        let Err(err) = SmartTurn::from_varbuilder(&mut vb, &cfg) else {
            panic!("empty varmap must fail");
        };
        assert!(matches!(err, Error::ModelError { .. }));
        assert!(err.to_string().contains("conv1.weight"), "{err}");

        let mut partial = synthetic_varmap(&cfg, "encoder.", false, &device);
        partial.remove("pool_attention.2.bias");
        let mut vb = VarBuilder::new(&mut partial, &device);
        let Err(err) = SmartTurn::from_varbuilder(&mut vb, &cfg) else {
            panic!("missing pool_attention.2.bias must fail");
        };
        assert!(matches!(err, Error::ModelError { .. }));
        assert!(err.to_string().contains("pool_attention.2.bias"), "{err}");
    }

    #[test]
    fn smart_turn_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SmartTurn<CpuRuntime>>();
    }
}
