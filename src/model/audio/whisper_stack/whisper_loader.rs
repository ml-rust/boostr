//! Load the weights of a standalone Whisper checkpoint (HF layout).
//!
//! Expected directory layout (what `openai/whisper-*` ships on HuggingFace):
//! ```text
//! <dir>/
//!   config.json                    # architecture + vocab_size + hidden sizes
//!   model.safetensors              # weights (all prefixes under `model.*`)
//!                                  # — or, for a sharded checkpoint,
//!                                  # model.safetensors.index.json plus its shards
//! ```
//!
//! The tokenizer, `generation_config.json` and the transcription front end are
//! not read here. They belong to `voxr::whisper::WhisperBundle`, which
//! wraps the [`WhisperCheckpoint`] this module produces.
//!
//! Auto-detects the [`WhisperVariant`] from config.json:
//! - `"_name_or_path"` containing `"v3"` / `"large-v3"` → V3
//! - `"_name_or_path"` containing `".en"` or `num_languages == 0` → EnglishOnly
//! - `vocab_size == 51866` → V3
//! - `vocab_size == 51864` → EnglishOnly
//! - otherwise → V2 (the common multilingual case)

use std::path::{Path, PathBuf};

use serde::Deserialize;
use splintr::WhisperVariant;

use crate::error::{Error, Result};
use crate::format::gguf::{Gguf, GgufMetadata};
use crate::model::audio::whisper_model::WhisperModel;
use crate::model::config::AudioConfig;
use crate::nn::weight::Weight;
use crate::nn::{VarBuilder, VarMap};
use crate::quant::traits::DequantOps;
use numr::dtype::DType;
use numr::ops::{ShapeOps, TypeConversionOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// A Whisper checkpoint's weights plus the metadata read from its
/// `config.json`: everything a tokenizer-carrying bundle builds on.
pub struct WhisperCheckpoint<R: Runtime> {
    /// Encoder and decoder, built from the checkpoint's weights.
    pub model: WhisperModel<R>,
    /// The architecture as `config.json` describes it.
    pub config: AudioConfig,
    /// Which token table the checkpoint was trained with.
    pub variant: WhisperVariant,
    /// Number of mel filterbank bins (80 for tiny/base/small/medium/large, 128 for v3).
    pub num_mel_bins: usize,
}

/// A weight-casting callback paired with the dtype it casts to, threaded
/// through [`WhisperModel::load_checkpoint`]. Named to keep the signature
/// under clippy's `type_complexity` threshold.
type CastToDtype<'a, R> = (&'a dyn Fn(&Tensor<R>) -> Result<Tensor<R>>, DType);

impl<R: Runtime<DType = DType>> WhisperModel<R> {
    /// Load a checkpoint directory, keeping each weight in the dtype the file
    /// stores it in.
    ///
    /// `openai/whisper-large-v3` ships **fp16** weights, so this yields an fp16
    /// model. numr's ops require the input and the weight to share a dtype, so
    /// feeding it an f32 mel fails with `conv1d requires same dtype`. Use
    /// [`Self::from_checkpoint_with_dtype`] with `DType::F32` to load such a
    /// checkpoint for f32 compute — at 2x the memory, which is why it is not
    /// the default here.
    pub fn from_checkpoint<P: AsRef<Path>>(
        dir: P,
        device: &R::Device,
    ) -> Result<WhisperCheckpoint<R>>
    where
        R::Client: DequantOps<R>,
    {
        Self::load_checkpoint(dir.as_ref(), device, None)
    }

    /// Load a checkpoint directory, casting every weight to `dtype` on the way in.
    ///
    /// This is what lets an fp16 checkpoint such as `whisper-large-v3` run
    /// against an f32 mel. A client is required because numr builds no client
    /// from a device alone, and the caller already holds one to run `encode`.
    pub fn from_checkpoint_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
    ) -> Result<WhisperCheckpoint<R>>
    where
        R::Client: DequantOps<R>,
    {
        validate_compute_dtype::<R>(dtype)?;
        let cast = |t: &Tensor<R>| client.cast(t, dtype).map_err(Error::Numr);
        Self::load_checkpoint(dir.as_ref(), device, Some((&cast, dtype)))
    }

    /// Load a standalone Whisper GGUF file (either OpenAI/whisper.cpp or
    /// HuggingFace tensor names), inferring architecture config from GGUF
    /// metadata and tensor shapes.
    pub fn from_gguf<P: AsRef<Path>>(
        gguf_path: P,
        device: &R::Device,
    ) -> Result<WhisperCheckpoint<R>>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        let mut gguf = Gguf::open_with_mmap(gguf_path.as_ref(), true)?;
        let meta = gguf.metadata().clone();
        let mut varmap = VarMap::<R>::from_gguf_reader(&mut gguf, device)?;
        let (config, variant, num_mel_bins) = infer_whisper_config_from_gguf(&meta, &varmap)?;
        let mut vb = VarBuilder::new(&mut varmap, device);
        let model = WhisperModel::from_varbuilder(&mut vb, &config)?;
        Ok(WhisperCheckpoint {
            model,
            config,
            variant,
            num_mel_bins,
        })
    }

    /// Load a Whisper GGUF file paired with an explicit HuggingFace `config.json`.
    pub fn from_gguf_with_config<P: AsRef<Path>, Q: AsRef<Path>>(
        gguf_path: P,
        config_path: Q,
        device: &R::Device,
    ) -> Result<WhisperCheckpoint<R>>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        let hf = read_hf_config(config_path.as_ref())?;
        let variant = detect_variant(&hf);
        let config = hf.to_audio_config();
        let num_mel_bins = hf.num_mel_bins.unwrap_or(80);
        let mut varmap = VarMap::<R>::from_gguf(gguf_path.as_ref(), device)?;
        let mut vb = VarBuilder::new(&mut varmap, device);
        let model = WhisperModel::from_varbuilder(&mut vb, &config)?;
        Ok(WhisperCheckpoint {
            model,
            config,
            variant,
            num_mel_bins,
        })
    }

    fn load_checkpoint(
        dir: &Path,
        device: &R::Device,
        cast_to: Option<CastToDtype<'_, R>>,
    ) -> Result<WhisperCheckpoint<R>>
    where
        R::Client: DequantOps<R>,
    {
        let cfg_path = dir.join("config.json");
        let hf = read_hf_config(&cfg_path)?;

        let variant = detect_variant(&hf);
        let config = hf.to_audio_config();
        let num_mel_bins = hf.num_mel_bins.unwrap_or(80);

        // Both arms feed the same `varmap`, so the dtype cast below applies to a
        // sharded checkpoint exactly as it does to a single-file one.
        let mut varmap = match find_safetensors(dir)? {
            SafetensorsLayout::Single(path) => VarMap::<R>::from_safetensors(&path, device)?,
            // `from_safetensors_sharded` reads `model.safetensors.index.json` from the
            // directory itself and loads every shard it names.
            SafetensorsLayout::Sharded(index) => VarMap::<R>::from_safetensors_sharded(dir, device)
                .map_err(|e| Error::ModelError {
                    reason: format!("loading sharded checkpoint via {}: {e}", index.display()),
                })?,
        };
        if let Some((cast, target)) = cast_to {
            let names: Vec<String> = varmap.names().map(str::to_string).collect();
            for name in names {
                // Only plain tensors are castable; a safetensors load produces
                // nothing else, but skipping rather than erroring keeps this
                // correct if a quantized weight ever reaches here.
                let Ok(Weight::Standard(tensor)) = varmap.get(&name) else {
                    continue;
                };
                if tensor.dtype() == target {
                    continue;
                }
                let converted = cast(tensor)?;
                varmap.insert(name, converted);
            }
        }
        let mut vb = VarBuilder::new(&mut varmap, device);
        let model = WhisperModel::from_varbuilder(&mut vb, &config)?;

        Ok(WhisperCheckpoint {
            model,
            config,
            variant,
            num_mel_bins,
        })
    }
}

// ── internals ───────────────────────────────────────────────────────────────

fn validate_compute_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<()> {
    if !dtype.is_float() || !R::computes_float_dtype(dtype) {
        return Err(Error::InvalidArgument {
            arg: "dtype",
            reason: format!(
                "dtype {dtype:?} is not supported for floating-point compute on this runtime; use DType::F32"
            ),
        });
    }
    Ok(())
}

fn read_hf_config(cfg_path: &Path) -> Result<HfWhisperConfig> {
    let cfg_bytes = std::fs::read(cfg_path).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", cfg_path.display()),
    })?;
    serde_json::from_slice(&cfg_bytes).map_err(|e| Error::ModelError {
        reason: format!("parsing {}: {e}", cfg_path.display()),
    })
}

fn infer_whisper_config_from_gguf<R: Runtime<DType = DType>>(
    meta: &GgufMetadata,
    varmap: &VarMap<R>,
) -> Result<(AudioConfig, WhisperVariant, usize)> {
    let conv1 = varmap
        .get("model.encoder.conv1.weight")
        .map_err(|_| Error::ModelError {
            reason: "GGUF missing model.encoder.conv1.weight (or encoder.conv1.weight)".into(),
        })?;
    let conv1_shape = conv1.shape();
    if conv1_shape.len() != 3 {
        return Err(Error::ModelError {
            reason: format!(
                "expected 3D conv1.weight [hidden, num_mel_bins, kernel], got {conv1_shape:?}"
            ),
        });
    }
    let hidden_size = conv1_shape[0];
    let num_mel_bins = conv1_shape[1];

    let enc_pos = varmap
        .get("model.encoder.embed_positions.weight")
        .map_err(|_| Error::ModelError {
            reason: "GGUF missing model.encoder.embed_positions.weight (or encoder.positional_embedding)".into(),
        })?;
    let enc_pos_shape = enc_pos.shape();
    if enc_pos_shape.len() != 2 {
        return Err(Error::ModelError {
            reason: format!(
                "expected 2D encoder embed_positions.weight [max_source_positions, hidden], got {enc_pos_shape:?}"
            ),
        });
    }
    let max_source_positions = enc_pos_shape[0];

    let tok_emb = varmap
        .get("model.decoder.embed_tokens.weight")
        .map_err(|_| Error::ModelError {
            reason:
                "GGUF missing model.decoder.embed_tokens.weight (or decoder.token_embedding.weight)"
                    .into(),
        })?;
    let tok_shape = tok_emb.shape();
    if tok_shape.len() != 2 {
        return Err(Error::ModelError {
            reason: format!(
                "expected 2D decoder embed_tokens.weight [vocab_size, hidden], got {tok_shape:?}"
            ),
        });
    }
    let vocab_size = tok_shape[0];

    let dec_pos = varmap
        .get("model.decoder.embed_positions.weight")
        .map_err(|_| Error::ModelError {
            reason: "GGUF missing model.decoder.embed_positions.weight (or decoder.positional_embedding)".into(),
        })?;
    let dec_pos_shape = dec_pos.shape();
    if dec_pos_shape.len() != 2 {
        return Err(Error::ModelError {
            reason: format!(
                "expected 2D decoder embed_positions.weight [max_target_positions, hidden], got {dec_pos_shape:?}"
            ),
        });
    }
    let max_target_positions = dec_pos_shape[0];

    let mut encoder_layers = 0usize;
    while varmap.contains(&format!(
        "model.encoder.layers.{encoder_layers}.self_attn.q_proj.weight"
    )) {
        encoder_layers += 1;
    }
    if encoder_layers == 0 {
        return Err(Error::ModelError {
            reason: "GGUF contains no Whisper encoder layers".into(),
        });
    }

    let mut decoder_layers = 0usize;
    while varmap.contains(&format!(
        "model.decoder.layers.{decoder_layers}.self_attn.q_proj.weight"
    )) {
        decoder_layers += 1;
    }
    if decoder_layers == 0 {
        return Err(Error::ModelError {
            reason: "GGUF contains no Whisper decoder layers".into(),
        });
    }

    let num_heads = if let Some(h) = meta
        .get_u32("whisper.attention.head_count")
        .or_else(|| meta.get_u32("whisper.encoder.attention.head_count"))
    {
        let h = h as usize;
        if h == 0 || !hidden_size.is_multiple_of(h) {
            return Err(Error::ModelError {
                reason: format!(
                    "invalid whisper attention head_count {h} for hidden_size {hidden_size}"
                ),
            });
        }
        h
    } else if hidden_size > 0 && hidden_size.is_multiple_of(64) {
        hidden_size / 64
    } else {
        return Err(Error::ModelError {
            reason: format!(
                "cannot infer Whisper num_heads for hidden_size={hidden_size} (not divisible by 64): \
                 set whisper.attention.head_count or whisper.encoder.attention.head_count metadata, \
                 or use WhisperModel::from_gguf_with_config"
            ),
        });
    };

    let intermediate_size = varmap
        .get("model.decoder.layers.0.fc1.weight")
        .or_else(|_| varmap.get("model.encoder.layers.0.fc1.weight"))
        .ok()
        .map(|w| w.shape()[0]);

    let variant = detect_variant_from_gguf(meta, vocab_size);
    let config = AudioConfig {
        encoder_type: "whisper".to_string(),
        hidden_size,
        num_layers: encoder_layers,
        num_heads,
        num_mel_bins,
        max_audio_len: max_source_positions * 2,
        projector_type: "linear".to_string(),
        vocab_size,
        decoder_layers: Some(decoder_layers),
        max_target_positions,
        intermediate_size,
    };

    Ok((config, variant, num_mel_bins))
}

fn detect_variant_from_gguf(meta: &GgufMetadata, vocab_size: usize) -> WhisperVariant {
    for key in ["general.name", "general.basename"] {
        if let Some(name) = meta.get_string(key) {
            let lower = name.to_ascii_lowercase();
            if lower.contains(".en") || lower.contains("-en-") || lower.ends_with("-en") {
                return WhisperVariant::EnglishOnly;
            }
            if lower.contains("v3") {
                return WhisperVariant::V3Multilingual;
            }
            if lower.contains("v2") {
                return WhisperVariant::V2Multilingual;
            }
            if lower.contains("v1") {
                return WhisperVariant::V1Multilingual;
            }
        }
    }
    match vocab_size {
        51864 => WhisperVariant::EnglishOnly,
        51866 => WhisperVariant::V3Multilingual,
        _ => WhisperVariant::V2Multilingual,
    }
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)] // fields kept for config completeness / future use
struct HfWhisperConfig {
    #[serde(default)]
    _name_or_path: Option<String>,
    #[serde(default)]
    model_type: Option<String>,

    // Dimensions
    d_model: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    #[serde(default)]
    decoder_layers: Option<usize>,
    #[serde(default)]
    decoder_attention_heads: Option<usize>,
    #[serde(default)]
    encoder_ffn_dim: Option<usize>,
    #[serde(default)]
    decoder_ffn_dim: Option<usize>,

    // Positional / vocab
    #[serde(default = "default_max_source_positions")]
    max_source_positions: usize,
    #[serde(default = "default_max_target_positions")]
    max_target_positions: usize,
    #[serde(default = "default_num_mel_bins_opt")]
    num_mel_bins: Option<usize>,
    #[serde(default = "default_vocab_size")]
    vocab_size: usize,
}

fn default_max_source_positions() -> usize {
    1500
}
fn default_max_target_positions() -> usize {
    448
}
fn default_num_mel_bins_opt() -> Option<usize> {
    Some(80)
}
fn default_vocab_size() -> usize {
    51865
}

impl HfWhisperConfig {
    fn to_audio_config(&self) -> AudioConfig {
        AudioConfig {
            encoder_type: "whisper".to_string(),
            hidden_size: self.d_model,
            num_layers: self.encoder_layers,
            num_heads: self.encoder_attention_heads,
            num_mel_bins: self.num_mel_bins.unwrap_or(80),
            max_audio_len: self.max_source_positions * 2, // encoder conv downsamples 2x
            projector_type: "linear".to_string(),
            vocab_size: self.vocab_size,
            decoder_layers: self.decoder_layers,
            max_target_positions: self.max_target_positions,
            intermediate_size: self.decoder_ffn_dim.or(self.encoder_ffn_dim),
        }
    }
}

fn detect_variant(cfg: &HfWhisperConfig) -> WhisperVariant {
    // `_name_or_path` is the most reliable hint when present.
    if let Some(name) = &cfg._name_or_path {
        let lower = name.to_ascii_lowercase();
        if lower.contains(".en") || lower.contains("-en-") || lower.ends_with("en") {
            return WhisperVariant::EnglishOnly;
        }
        if lower.contains("v3") {
            return WhisperVariant::V3Multilingual;
        }
        if lower.contains("v2") {
            return WhisperVariant::V2Multilingual;
        }
        if lower.contains("v1") {
            return WhisperVariant::V1Multilingual;
        }
    }

    // Fall back to vocab_size — unambiguous for english-only (51864) and v3 (51866).
    match cfg.vocab_size {
        51864 => WhisperVariant::EnglishOnly,
        51866 => WhisperVariant::V3Multilingual,
        _ => WhisperVariant::V2Multilingual,
    }
}

/// Which safetensors layout a checkpoint directory ships.
#[derive(Debug, PartialEq, Eq)]
enum SafetensorsLayout {
    /// One `model.safetensors` holding every weight.
    Single(PathBuf),
    /// A `model.safetensors.index.json` naming the shard each weight lives in.
    ///
    /// Holds the index path; the loader passes the *directory* to
    /// `VarMap::from_safetensors_sharded`, which reads the index itself.
    Sharded(PathBuf),
}

/// Decide how to load a checkpoint directory's weights.
///
/// Selection only — no file is opened — so the choice is testable without real
/// weights.
///
/// `model.safetensors` wins when present: `whisper-large-v3` ships a single-file
/// copy, and that path is verified working.
///
/// This never falls back to an arbitrary `*.safetensors` entry. The old code took
/// the first one `read_dir` returned, which for a sharded checkpoint is one shard
/// out of many, in whatever order the filesystem happened to yield — the model then
/// loaded with most of its weights missing.
fn find_safetensors(dir: &Path) -> Result<SafetensorsLayout> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(SafetensorsLayout::Single(single));
    }

    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        return Ok(SafetensorsLayout::Sharded(index));
    }

    Err(Error::ModelError {
        reason: format!(
            "no safetensors weights found in {}: expected either model.safetensors \
             (single-file checkpoint) or model.safetensors.index.json (sharded checkpoint)",
            dir.display()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_v3_from_name() {
        let cfg = HfWhisperConfig {
            _name_or_path: Some("openai/whisper-large-v3".into()),
            model_type: None,
            d_model: 1280,
            encoder_layers: 32,
            encoder_attention_heads: 20,
            decoder_layers: Some(32),
            decoder_attention_heads: Some(20),
            encoder_ffn_dim: Some(5120),
            decoder_ffn_dim: Some(5120),
            max_source_positions: 1500,
            max_target_positions: 448,
            num_mel_bins: Some(128),
            vocab_size: 51866,
        };
        assert_eq!(detect_variant(&cfg), WhisperVariant::V3Multilingual);
    }

    #[test]
    fn detect_english_only_from_vocab() {
        let cfg = HfWhisperConfig {
            _name_or_path: None,
            model_type: None,
            d_model: 512,
            encoder_layers: 6,
            encoder_attention_heads: 8,
            decoder_layers: Some(6),
            decoder_attention_heads: Some(8),
            encoder_ffn_dim: Some(2048),
            decoder_ffn_dim: Some(2048),
            max_source_positions: 1500,
            max_target_positions: 448,
            num_mel_bins: Some(80),
            vocab_size: 51864,
        };
        assert_eq!(detect_variant(&cfg), WhisperVariant::EnglishOnly);
    }

    #[test]
    fn detect_v2_fallback() {
        let cfg = HfWhisperConfig {
            _name_or_path: Some("openai/whisper-base".into()),
            model_type: None,
            d_model: 512,
            encoder_layers: 6,
            encoder_attention_heads: 8,
            decoder_layers: Some(6),
            decoder_attention_heads: Some(8),
            encoder_ffn_dim: Some(2048),
            decoder_ffn_dim: Some(2048),
            max_source_positions: 1500,
            max_target_positions: 448,
            num_mel_bins: Some(80),
            vocab_size: 51865,
        };
        assert_eq!(detect_variant(&cfg), WhisperVariant::V2Multilingual);
    }

    /// The single-file fast path must be unchanged: `whisper-large-v3` ships one
    /// `model.safetensors` and is verified working against it.
    #[test]
    fn find_safetensors_picks_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let single = dir.path().join("model.safetensors");
        std::fs::write(&single, b"").unwrap();

        assert_eq!(
            find_safetensors(dir.path()).unwrap(),
            SafetensorsLayout::Single(single)
        );
    }

    /// A sharded checkpoint must resolve to the index, never to one shard.
    ///
    /// The old code returned the first `*.safetensors` entry `read_dir` yielded,
    /// which here is an arbitrary one of the two shards — a model loaded from it is
    /// missing most of its weights.
    #[test]
    fn find_safetensors_picks_index_for_sharded_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(&index, b"{\"weight_map\":{}}").unwrap();
        std::fs::write(dir.path().join("model-00001-of-00002.safetensors"), b"").unwrap();
        std::fs::write(dir.path().join("model-00002-of-00002.safetensors"), b"").unwrap();

        assert_eq!(
            find_safetensors(dir.path()).unwrap(),
            SafetensorsLayout::Sharded(index)
        );
    }

    /// `model.safetensors` wins over an index when a checkpoint ships both.
    #[test]
    fn find_safetensors_prefers_single_file_over_index() {
        let dir = tempfile::tempdir().unwrap();
        let single = dir.path().join("model.safetensors");
        std::fs::write(&single, b"").unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            b"{\"weight_map\":{}}",
        )
        .unwrap();

        assert_eq!(
            find_safetensors(dir.path()).unwrap(),
            SafetensorsLayout::Single(single)
        );
    }

    /// A stray shard with neither a single file nor an index is not a checkpoint,
    /// and the error must name both files it looked for.
    #[test]
    fn find_safetensors_errors_naming_both_candidates() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model-00001-of-00002.safetensors"), b"").unwrap();

        let err = find_safetensors(dir.path()).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("model.safetensors"),
            "error must name model.safetensors: {msg}"
        );
        assert!(
            msg.contains("model.safetensors.index.json"),
            "error must name model.safetensors.index.json: {msg}"
        );
    }

    #[test]
    fn validate_compute_dtype_rejects_non_float_and_wgpu_f16_bf16() {
        use numr::runtime::cpu::CpuRuntime;

        assert!(validate_compute_dtype::<CpuRuntime>(DType::F32).is_ok());
        assert!(validate_compute_dtype::<CpuRuntime>(DType::I32).is_err());

        #[cfg(feature = "wgpu")]
        {
            use numr::runtime::wgpu::WgpuRuntime;

            assert!(validate_compute_dtype::<WgpuRuntime>(DType::F32).is_ok());
            for bad in [DType::F16, DType::BF16] {
                let err = validate_compute_dtype::<WgpuRuntime>(bad).unwrap_err();
                let msg = err.to_string();
                assert!(
                    msg.contains("DType::F32"),
                    "error must recommend DType::F32: {msg}"
                );
            }
        }
    }

    #[test]
    fn detect_variant_from_gguf_handles_v1_v2_v3_and_english_only() {
        use crate::format::gguf::GgufValue;

        let mut meta = GgufMetadata::default();
        meta.kv.insert(
            "general.name".into(),
            GgufValue::String("whisper-large-v1".into()),
        );
        assert_eq!(
            detect_variant_from_gguf(&meta, 51865),
            WhisperVariant::V1Multilingual
        );

        let mut meta = GgufMetadata::default();
        meta.kv.insert(
            "general.basename".into(),
            GgufValue::String("whisper-large-v1".into()),
        );
        assert_eq!(
            detect_variant_from_gguf(&meta, 51865),
            WhisperVariant::V1Multilingual
        );

        let empty = GgufMetadata::default();
        assert_eq!(
            detect_variant_from_gguf(&empty, 51864),
            WhisperVariant::EnglishOnly
        );
        assert_eq!(
            detect_variant_from_gguf(&empty, 51866),
            WhisperVariant::V3Multilingual
        );
        assert_eq!(
            detect_variant_from_gguf(&empty, 51865),
            WhisperVariant::V2Multilingual
        );
    }

    // ── Synthetic GGUF round-trip tests ─────────────────────────────────

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn det_f32(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761);
                ((x >> 8) as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect()
    }

    struct GgufSpec {
        hidden: usize,
        num_heads: Option<u32>,
        mel_bins: usize,
        vocab: usize,
        max_src: usize,
        max_tgt: usize,
        format: crate::quant::QuantFormat,
        use_hf_names: bool,
        conv_bias_2d: bool,
        name_meta: Option<&'static str>,
    }

    fn build_synthetic_whisper_gguf(spec: &GgufSpec) -> tempfile::NamedTempFile {
        use crate::format::gguf::types::{GgmlType, GgufValueType};
        use crate::quant::QuantFormat;
        use crate::quant::traits::QuantizeOps;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};
        use std::io::Write;

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let ggml_q = match spec.format {
            QuantFormat::Q4K => GgmlType::Q4K,
            QuantFormat::Q5_0 => GgmlType::Q5_0,
            QuantFormat::Q8_0 => GgmlType::Q8_0,
            QuantFormat::Q6K => GgmlType::Q6K,
            other => panic!("unsupported test format {other:?}"),
        };

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();

        let push_f32 = |tensors: &mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
                        name: String,
                        row_major_shape: &[usize],
                        data: &[f32]| {
            let mut gguf_dims: Vec<u64> = row_major_shape.iter().map(|&d| d as u64).collect();
            gguf_dims.reverse();
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push((name, gguf_dims, GgmlType::F32, bytes));
        };

        let pack_q5_0_bytes = |data: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity((data.len() / 32) * 22);
            for block in data.as_chunks::<32>().0 {
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 15.0;
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                let mut qh = 0u32;
                let mut qs = [0u8; 16];
                for j in 0..16 {
                    let q0 = ((block[j] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                    let q1 = ((block[j + 16] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                    qh |= ((q0 >> 4) & 1) << j;
                    qh |= ((q1 >> 4) & 1) << (j + 16);
                    qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                }
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend_from_slice(&qs);
            }
            out
        };

        let push_quant = |tensors: &mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
                          name: String,
                          rows: usize,
                          cols: usize,
                          seed: u32| {
            let data = det_f32(rows * cols, seed);
            let bytes = if spec.format == QuantFormat::Q5_0 {
                pack_q5_0_bytes(&data)
            } else {
                let t = Tensor::<CpuRuntime>::from_slice(&data, &[rows, cols], &device).unwrap();
                let qt = client.quantize(&t, spec.format).unwrap();
                qt.to_bytes().unwrap()
            };
            tensors.push((name, vec![cols as u64, rows as u64], ggml_q, bytes));
        };

        let h = spec.hidden;
        let ffn = h;
        let n = |openai: &str, hf: &str| -> String {
            if spec.use_hf_names {
                hf.to_string()
            } else {
                openai.to_string()
            }
        };

        // Encoder conv stem + pos emb
        push_f32(
            &mut tensors,
            n("encoder.conv1.weight", "model.encoder.conv1.weight"),
            &[h, spec.mel_bins, 3],
            &det_f32(h * spec.mel_bins * 3, 1),
        );
        let bias1_shape: &[usize] = if spec.conv_bias_2d { &[1, h] } else { &[h] };
        push_f32(
            &mut tensors,
            n("encoder.conv1.bias", "model.encoder.conv1.bias"),
            bias1_shape,
            &det_f32(h, 2),
        );
        push_f32(
            &mut tensors,
            n("encoder.conv2.weight", "model.encoder.conv2.weight"),
            &[h, h, 3],
            &det_f32(h * h * 3, 3),
        );
        let bias2_shape: &[usize] = if spec.conv_bias_2d { &[1, h, 1] } else { &[h] };
        push_f32(
            &mut tensors,
            n("encoder.conv2.bias", "model.encoder.conv2.bias"),
            bias2_shape,
            &det_f32(h, 4),
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.positional_embedding",
                "model.encoder.embed_positions.weight",
            ),
            &[spec.max_src, h],
            &det_f32(spec.max_src * h, 5),
        );

        // Encoder layer 0
        for (i, (oa, hf)) in [
            ("attn.query", "self_attn.q_proj"),
            ("attn.key", "self_attn.k_proj"),
            ("attn.value", "self_attn.v_proj"),
            ("attn.out", "self_attn.out_proj"),
        ]
        .iter()
        .enumerate()
        {
            push_quant(
                &mut tensors,
                n(
                    &format!("encoder.blocks.0.{oa}.weight"),
                    &format!("model.encoder.layers.0.{hf}.weight"),
                ),
                h,
                h,
                100 + i as u32 * 10,
            );
            if *oa != "attn.key" {
                push_f32(
                    &mut tensors,
                    n(
                        &format!("encoder.blocks.0.{oa}.bias"),
                        &format!("model.encoder.layers.0.{hf}.bias"),
                    ),
                    &[h],
                    &det_f32(h, 101 + i as u32 * 10),
                );
            }
        }
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.attn_ln.weight",
                "model.encoder.layers.0.self_attn_layer_norm.weight",
            ),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.attn_ln.bias",
                "model.encoder.layers.0.self_attn_layer_norm.bias",
            ),
            &[h],
            &vec![0.0f32; h],
        );
        push_quant(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp.0.weight",
                "model.encoder.layers.0.fc1.weight",
            ),
            ffn,
            h,
            200,
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp.0.bias",
                "model.encoder.layers.0.fc1.bias",
            ),
            &[ffn],
            &det_f32(ffn, 201),
        );
        push_quant(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp.2.weight",
                "model.encoder.layers.0.fc2.weight",
            ),
            h,
            ffn,
            210,
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp.2.bias",
                "model.encoder.layers.0.fc2.bias",
            ),
            &[h],
            &det_f32(h, 211),
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp_ln.weight",
                "model.encoder.layers.0.final_layer_norm.weight",
            ),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "encoder.blocks.0.mlp_ln.bias",
                "model.encoder.layers.0.final_layer_norm.bias",
            ),
            &[h],
            &vec![0.0f32; h],
        );
        push_f32(
            &mut tensors,
            n("encoder.ln_post.weight", "model.encoder.layer_norm.weight"),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n("encoder.ln_post.bias", "model.encoder.layer_norm.bias"),
            &[h],
            &vec![0.0f32; h],
        );

        // Decoder embeddings (quantized token_embedding to exercise MaybeQuantEmbedding + quantized tied_out)
        push_quant(
            &mut tensors,
            n(
                "decoder.token_embedding.weight",
                "model.decoder.embed_tokens.weight",
            ),
            spec.vocab,
            h,
            300,
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.positional_embedding",
                "model.decoder.embed_positions.weight",
            ),
            &[spec.max_tgt, h],
            &det_f32(spec.max_tgt * h, 301),
        );

        // Decoder layer 0 (self + cross + mlp)
        for (group_idx, (oa_p, hf_p)) in [("attn", "self_attn"), ("cross_attn", "encoder_attn")]
            .iter()
            .enumerate()
        {
            for (i, (oa_s, hf_s)) in [
                ("query", "q_proj"),
                ("key", "k_proj"),
                ("value", "v_proj"),
                ("out", "out_proj"),
            ]
            .iter()
            .enumerate()
            {
                let seed = 400 + group_idx as u32 * 50 + i as u32 * 10;
                push_quant(
                    &mut tensors,
                    n(
                        &format!("decoder.blocks.0.{oa_p}.{oa_s}.weight"),
                        &format!("model.decoder.layers.0.{hf_p}.{hf_s}.weight"),
                    ),
                    h,
                    h,
                    seed,
                );
                if *oa_s != "key" {
                    push_f32(
                        &mut tensors,
                        n(
                            &format!("decoder.blocks.0.{oa_p}.{oa_s}.bias"),
                            &format!("model.decoder.layers.0.{hf_p}.{hf_s}.bias"),
                        ),
                        &[h],
                        &det_f32(h, seed + 1),
                    );
                }
            }
        }
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.attn_ln.weight",
                "model.decoder.layers.0.self_attn_layer_norm.weight",
            ),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.attn_ln.bias",
                "model.decoder.layers.0.self_attn_layer_norm.bias",
            ),
            &[h],
            &vec![0.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.cross_attn_ln.weight",
                "model.decoder.layers.0.encoder_attn_layer_norm.weight",
            ),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.cross_attn_ln.bias",
                "model.decoder.layers.0.encoder_attn_layer_norm.bias",
            ),
            &[h],
            &vec![0.0f32; h],
        );
        push_quant(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp.0.weight",
                "model.decoder.layers.0.fc1.weight",
            ),
            ffn,
            h,
            500,
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp.0.bias",
                "model.decoder.layers.0.fc1.bias",
            ),
            &[ffn],
            &det_f32(ffn, 501),
        );
        push_quant(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp.2.weight",
                "model.decoder.layers.0.fc2.weight",
            ),
            h,
            ffn,
            510,
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp.2.bias",
                "model.decoder.layers.0.fc2.bias",
            ),
            &[h],
            &det_f32(h, 511),
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp_ln.weight",
                "model.decoder.layers.0.final_layer_norm.weight",
            ),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n(
                "decoder.blocks.0.mlp_ln.bias",
                "model.decoder.layers.0.final_layer_norm.bias",
            ),
            &[h],
            &vec![0.0f32; h],
        );
        push_f32(
            &mut tensors,
            n("decoder.ln.weight", "model.decoder.layer_norm.weight"),
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            n("decoder.ln.bias", "model.decoder.layer_norm.bias"),
            &[h],
            &vec![0.0f32; h],
        );

        let mut kv_count = 1u64;
        if spec.num_heads.is_some() {
            kv_count += 1;
        }
        if spec.name_meta.is_some() {
            kv_count += 1;
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(&0x46554747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_gguf_str(&mut buf, "whisper");

        if let Some(heads) = spec.num_heads {
            write_gguf_str(&mut buf, "whisper.attention.head_count");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&heads.to_le_bytes());
        }
        if let Some(name) = spec.name_meta {
            write_gguf_str(&mut buf, "general.name");
            buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
            write_gguf_str(&mut buf, name);
        }

        let mut offset = 0u64;
        for (name, dims, ty, data) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += (data.len() as u64).div_ceil(32) * 32;
        }
        for (_, _, _, data) in &tensors {
            buf.resize(buf.len().div_ceil(32) * 32, 0);
            buf.extend_from_slice(data);
        }

        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&buf).unwrap();
        file.flush().unwrap();
        file
    }

    fn run_via_whisper_client<R, C>(
        client: &C,
        model: &WhisperModel<R>,
        mel: &Tensor<R>,
    ) -> (Tensor<R>, Vec<u32>, u32)
    where
        R: Runtime<DType = DType>,
        C: crate::model::audio::WhisperClient<R>,
        R::Client: crate::model::audio::WhisperClient<R>,
    {
        use crate::model::audio::GenerateOptions;

        let enc = model.encode(client, mel).expect("encode");
        let opts = GenerateOptions {
            max_new_tokens: 3,
            ..GenerateOptions::default()
        };
        let tokens = model
            .generate(client, &enc, &[1, 2], &opts)
            .expect("generate");
        let lang = model
            .detect_language(client, &enc, 1, &[4, 5, 6, 7])
            .expect("detect_language");
        (enc, tokens, lang)
    }

    #[test]
    fn from_gguf_roundtrip_q4k_q5_0_q8_0_q6k_cpu() {
        use crate::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let configs = [
            (QuantFormat::Q5_0, 64usize, None, false, true),
            (QuantFormat::Q8_0, 64usize, Some(4u32), true, false),
            (QuantFormat::Q4K, 256usize, None, false, true),
            (QuantFormat::Q6K, 256usize, Some(4u32), true, false),
        ];

        for (format, hidden, num_heads, use_hf_names, conv_bias_2d) in configs {
            let file = build_synthetic_whisper_gguf(&GgufSpec {
                hidden,
                num_heads,
                mel_bins: 8,
                vocab: 16,
                max_src: 8,
                max_tgt: 16,
                format,
                use_hf_names,
                conv_bias_2d,
                name_meta: Some("whisper-large-v1"),
            });

            let ckpt = WhisperModel::<CpuRuntime>::from_gguf(file.path(), &device)
                .unwrap_or_else(|e| panic!("from_gguf failed for {format:?}: {e}"));
            assert_eq!(ckpt.config.hidden_size, hidden);
            assert_eq!(ckpt.num_mel_bins, 8);
            assert_eq!(ckpt.variant, WhisperVariant::V1Multilingual);
            assert!(
                ckpt.model.decoder.is_tied_out_quantized(),
                "tied_out must stay quantized without full-vocab dequant"
            );

            let mel =
                Tensor::<CpuRuntime>::from_slice(&det_f32(8 * 8, 99), &[1, 8, 8], &device).unwrap();
            let (enc, tokens, lang) = run_via_whisper_client(&client, &ckpt.model, &mel);
            assert_eq!(enc.shape(), &[1, 4, hidden]);
            assert_eq!(tokens.len(), 3);
            assert!([4, 5, 6, 7].contains(&lang));

            // Verify uncached forward_inference agrees with cached forward_with_cache on quantized tied_out.
            let ids = Tensor::<CpuRuntime>::from_slice(&[1i64, 2, 3], &[1, 3], &device).unwrap();
            let uncached = ckpt
                .model
                .decoder
                .forward_inference(&client, &ids, &enc, 0)
                .expect("uncached quantized forward");
            let mut cache = ckpt.model.new_cache();
            let cached = ckpt
                .model
                .decoder
                .forward_with_cache(&client, &ids, &enc, 0, &mut cache)
                .expect("cached quantized forward");
            let u = uncached.contiguous().unwrap().to_vec::<f32>();
            let c = cached.contiguous().unwrap().to_vec::<f32>();
            assert_eq!(u.len(), c.len());
            for (a, b) in u.iter().zip(c.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{format:?} uncached vs cached mismatch: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn from_gguf_with_config_loads_explicit_hf_config() {
        use crate::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};
        use std::io::Write;

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let file = build_synthetic_whisper_gguf(&GgufSpec {
            hidden: 32,
            num_heads: None, // Intentionally omitted in GGUF; config.json supplies it.
            mel_bins: 8,
            vocab: 16,
            max_src: 8,
            max_tgt: 16,
            format: QuantFormat::Q8_0,
            use_hf_names: false,
            conv_bias_2d: true,
            name_meta: None,
        });

        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        write!(
            cfg_file,
            r#"{{
                "_name_or_path": "openai/whisper-large-v3",
                "d_model": 32,
                "encoder_layers": 1,
                "encoder_attention_heads": 4,
                "decoder_layers": 1,
                "decoder_attention_heads": 4,
                "encoder_ffn_dim": 32,
                "decoder_ffn_dim": 32,
                "max_source_positions": 8,
                "max_target_positions": 16,
                "num_mel_bins": 8,
                "vocab_size": 16
            }}"#
        )
        .unwrap();
        cfg_file.flush().unwrap();

        let ckpt = WhisperModel::<CpuRuntime>::from_gguf_with_config(
            file.path(),
            cfg_file.path(),
            &device,
        )
        .expect("from_gguf_with_config");
        assert_eq!(ckpt.config.num_heads, 4);
        assert_eq!(ckpt.variant, WhisperVariant::V3Multilingual);

        let mel =
            Tensor::<CpuRuntime>::from_slice(&det_f32(8 * 8, 7), &[1, 8, 8], &device).unwrap();
        let (_enc, tokens, _lang) = run_via_whisper_client(&client, &ckpt.model, &mel);
        assert_eq!(tokens.len(), 3);
    }

    #[test]
    fn from_gguf_errors_when_head_count_missing_for_non_multiple_of_64() {
        use crate::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let file = build_synthetic_whisper_gguf(&GgufSpec {
            hidden: 32, // Not divisible by 64
            num_heads: None,
            mel_bins: 8,
            vocab: 16,
            max_src: 8,
            max_tgt: 16,
            format: QuantFormat::Q8_0,
            use_hf_names: false,
            conv_bias_2d: false,
            name_meta: None,
        });

        let err = match WhisperModel::<CpuRuntime>::from_gguf(file.path(), &device) {
            Ok(_) => panic!("expected error when head_count missing for hidden_size=32"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("head_count"),
            "error must mention head_count: {msg}"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn from_gguf_roundtrip_wgpu_when_adapter_present() {
        use crate::quant::QuantFormat;
        use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};

        let device = WgpuDevice::new(0);
        let Ok(client) = WgpuClient::new(device.clone()) else {
            return;
        };

        // Verify from_checkpoint_with_dtype rejects F16 upfront on WgpuRuntime.
        let dir = tempfile::tempdir().unwrap();
        let err = match WhisperModel::<WgpuRuntime>::from_checkpoint_with_dtype(
            dir.path(),
            &device,
            &client,
            DType::F16,
        ) {
            Ok(_) => panic!("expected F16 rejection on WgpuRuntime"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("DType::F32"));

        let file = build_synthetic_whisper_gguf(&GgufSpec {
            hidden: 64,
            num_heads: None,
            mel_bins: 8,
            vocab: 16,
            max_src: 8,
            max_tgt: 16,
            format: QuantFormat::Q5_0,
            use_hf_names: false,
            conv_bias_2d: true,
            name_meta: None,
        });
        let ckpt =
            WhisperModel::<WgpuRuntime>::from_gguf(file.path(), &device).expect("from_gguf wgpu");
        let mel =
            Tensor::<WgpuRuntime>::from_slice(&det_f32(8 * 8, 99), &[1, 8, 8], &device).unwrap();
        let (_enc, tokens, _lang) = run_via_whisper_client(&client, &ckpt.model, &mel);
        assert_eq!(tokens.len(), 3);
    }
}
