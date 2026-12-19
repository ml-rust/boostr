//! Configuration schema for Moonshine v2 Streaming checkpoints.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Default epsilon for per-frame CMVN normalization.
pub const DEFAULT_CMVN_EPS: f64 = 1e-6;

/// Partial rotary position embedding parameters from HF `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoonshineRopeParameters {
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_rope_type() -> String {
    "default".to_string()
}

/// Encoder configuration nested under `encoder_config` in HF `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoonshineEncoderConfig {
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f64,
    pub frame_ms: f64,
    pub head_dim: usize,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub model_type: String,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub sample_rate: usize,
    #[serde(default)]
    pub sliding_windows: Vec<[usize; 2]>,
}

impl MoonshineEncoderConfig {
    /// Number of raw audio samples per input frame (`sample_rate * frame_ms / 1000`).
    pub fn frame_len(&self) -> Result<usize> {
        if self.sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample_rate must be greater than zero".into(),
            });
        }
        if !self.frame_ms.is_finite() || self.frame_ms <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "frame_ms",
                reason: format!(
                    "frame_ms must be finite and positive, got {}",
                    self.frame_ms
                ),
            });
        }
        let len = (self.sample_rate as f64 * self.frame_ms / 1000.0).round() as usize;
        if len == 0 {
            return Err(Error::InvalidArgument {
                arg: "frame_len",
                reason: format!(
                    "computed frame_len is zero for sample_rate={}, frame_ms={}",
                    self.sample_rate, self.frame_ms
                ),
            });
        }
        Ok(len)
    }
}

/// Decoder configuration view derived from top-level fields of HF `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoonshineDecoderConfig {
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub bos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub ffn_mult: f64,
    pub head_dim: usize,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub pad_head_dim_to_multiple_of: Option<usize>,
    pub rope_parameters: MoonshineRopeParameters,
    pub tie_word_embeddings: bool,
    pub use_cache: bool,
    pub vocab_size: usize,
}

/// Top-level Moonshine v2 Streaming checkpoint configuration (`config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoonshineConfig {
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f64,
    pub bos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub encoder_hidden_size: usize,
    pub ffn_mult: f64,
    pub head_dim: usize,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_true")]
    pub is_encoder_decoder: bool,
    pub max_position_embeddings: usize,
    pub model_type: String,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub pad_head_dim_to_multiple_of: Option<usize>,
    pub rope_parameters: MoonshineRopeParameters,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    pub vocab_size: usize,
    pub encoder_config: MoonshineEncoderConfig,
}

fn default_true() -> bool {
    true
}

impl MoonshineConfig {
    /// Number of raw audio samples per input frame (`encoder_config.frame_len()`).
    pub fn frame_len(&self) -> Result<usize> {
        self.encoder_config.frame_len()
    }

    /// Build the decoder configuration view from top-level fields.
    pub fn decoder_config(&self) -> MoonshineDecoderConfig {
        MoonshineDecoderConfig {
            attention_bias: self.attention_bias,
            attention_dropout: self.attention_dropout,
            bos_token_id: self.bos_token_id,
            decoder_start_token_id: self.decoder_start_token_id,
            eos_token_id: self.eos_token_id,
            pad_token_id: self.pad_token_id,
            ffn_mult: self.ffn_mult,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act.clone(),
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            max_position_embeddings: self.max_position_embeddings,
            num_attention_heads: self.num_attention_heads,
            num_hidden_layers: self.num_hidden_layers,
            num_key_value_heads: self.num_key_value_heads,
            pad_head_dim_to_multiple_of: self.pad_head_dim_to_multiple_of,
            rope_parameters: self.rope_parameters.clone(),
            tie_word_embeddings: self.tie_word_embeddings,
            use_cache: self.use_cache,
            vocab_size: self.vocab_size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_CONFIG_JSON: &str = r#"{
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "decoder_start_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "encoder_hidden_size": 320,
        "ffn_mult": 4.0,
        "head_dim": 40,
        "hidden_act": "silu",
        "hidden_size": 320,
        "intermediate_size": 1280,
        "is_encoder_decoder": true,
        "max_position_embeddings": 4096,
        "model_type": "moonshine_streaming",
        "num_attention_heads": 8,
        "num_hidden_layers": 6,
        "num_key_value_heads": 8,
        "pad_head_dim_to_multiple_of": null,
        "rope_parameters": {
            "partial_rotary_factor": 0.8,
            "rope_theta": 10000.0,
            "rope_type": "default"
        },
        "tie_word_embeddings": false,
        "use_cache": true,
        "vocab_size": 32768,
        "encoder_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "frame_ms": 5.0,
            "head_dim": 40,
            "hidden_act": "gelu",
            "hidden_size": 320,
            "intermediate_size": 1280,
            "max_position_embeddings": 4096,
            "model_type": "moonshine_streaming_encoder",
            "num_attention_heads": 8,
            "num_hidden_layers": 6,
            "num_key_value_heads": 8,
            "sample_rate": 16000,
            "sliding_windows": [[16, 4], [16, 4], [16, 0], [16, 0], [16, 0], [16, 0]]
        }
    }"#;

    #[test]
    fn deserialize_tiny_config() {
        let cfg: MoonshineConfig = serde_json::from_str(TINY_CONFIG_JSON).unwrap();
        assert_eq!(cfg.model_type, "moonshine_streaming");
        assert_eq!(cfg.encoder_config.sample_rate, 16000);
        assert_eq!(cfg.encoder_config.frame_ms, 5.0);
        assert_eq!(cfg.frame_len().unwrap(), 80);
        assert_eq!(cfg.rope_parameters.partial_rotary_factor, 0.8);
        assert_eq!(cfg.rope_parameters.rope_theta, 10000.0);
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.vocab_size, 32768);
        assert_eq!(cfg.encoder_config.sliding_windows.len(), 6);
        assert_eq!(cfg.encoder_config.sliding_windows[0], [16, 4]);
        assert_eq!(cfg.encoder_config.sliding_windows[2], [16, 0]);

        let dec = cfg.decoder_config();
        assert_eq!(dec.hidden_size, 320);
        assert_eq!(dec.vocab_size, 32768);
        assert!(!dec.tie_word_embeddings);
    }

    #[test]
    fn reject_invalid_frame_params() {
        let mut cfg: MoonshineConfig = serde_json::from_str(TINY_CONFIG_JSON).unwrap();
        cfg.encoder_config.sample_rate = 0;
        assert!(cfg.frame_len().is_err());

        cfg.encoder_config.sample_rate = 16000;
        cfg.encoder_config.frame_ms = 0.0;
        assert!(cfg.frame_len().is_err());

        cfg.encoder_config.frame_ms = f64::NAN;
        assert!(cfg.frame_len().is_err());
    }
}
