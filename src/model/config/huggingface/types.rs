//! HuggingFace `config.json` wire format: field layout and file loading.

use crate::error::{Error, Result};
use crate::model::config::universal::default_rms_norm_eps;
use serde::Deserialize;
use std::path::Path;

/// HuggingFace config.json format
///
/// Use `to_universal()` to convert to our UniversalConfig format.
///
/// Field aliases cover the GPT-NeoX, Falcon and DBRX key names
/// (`n_head`, `n_layer`, `d_model`, ...).
#[derive(Debug, Clone, Deserialize)]
pub struct HuggingFaceConfig {
    #[serde(default)]
    pub model_type: Option<String>,

    #[serde(default)]
    pub architectures: Option<Vec<String>>,

    pub vocab_size: usize,

    #[serde(alias = "d_model")]
    pub hidden_size: usize,

    #[serde(alias = "num_hidden_layers", alias = "n_layer", alias = "n_layers")]
    pub num_layers: usize,

    /// Falcon-RW configs omit it. `FalconConfig` defaults it to 2048.
    #[serde(
        alias = "max_position_embeddings",
        alias = "n_positions",
        default = "default_max_positions"
    )]
    pub max_seq_len: usize,

    #[serde(default, alias = "n_head", alias = "n_heads")]
    pub num_attention_heads: Option<usize>,

    #[serde(default, alias = "num_key_value_heads")]
    pub num_kv_heads: Option<usize>,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub intermediate_size: Option<usize>,

    /// RoPE base. GPT-NeoX names it `rotary_emb_base`. A transformers v5
    /// file carries it in `rope_parameters` instead, and DBRX in
    /// `attn_config`.
    #[serde(default, alias = "rotary_emb_base")]
    pub rope_theta: Option<f32>,

    /// transformers v5 RoPE block: `{"rope_theta": .., "rope_type": ..}`.
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,

    /// Top-level IMROPE section pair counts (`[t, h, w]` or `[t, h, w, e]`).
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,

    /// Top-level IMROPE interleaved flag.
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,

    #[serde(default)]
    pub sliding_window: Option<usize>,

    /// Qwen2 ships `sliding_window` with `use_sliding_window: false`.
    #[serde(default)]
    pub use_sliding_window: Option<bool>,

    /// Qwen2: layers from this index on slide when `use_sliding_window`.
    #[serde(default)]
    pub max_window_layers: Option<usize>,

    /// Per-layer attention kind: `sliding_attention` or `full_attention`.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,

    /// LayerNorm epsilon of the LayerNorm architectures.
    #[serde(default, alias = "layer_norm_epsilon", alias = "norm_epsilon")]
    pub layer_norm_eps: Option<f64>,

    #[serde(default)]
    pub rope_scaling: Option<HuggingFaceRopeScaling>,

    /// Pretraining context of a LongRoPE model (Phi-3). Phi-3 configs set
    /// it here and leave it out of `rope_scaling`.
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,

    /// `None` takes the architecture's own default: true for Gemma,
    /// Cohere, Falcon and StarCoder2, false otherwise.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,

    // ── MoE fields ──────────────────────────────────────────────────
    /// Number of experts (Mixtral; Qwen2-MoE names it `num_experts`)
    #[serde(default, alias = "num_experts")]
    pub num_local_experts: Option<usize>,

    /// Number of active experts per token (top-k routing)
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,

    /// Qwen2-MoE: renormalize the top-k routing weights.
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,

    /// Qwen2-MoE expert width.
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,

    // ── Architecture-specific flags ─────────────────────────────────
    /// Whether attention layers use bias (GPT-NeoX, Falcon, some Qwen)
    #[serde(default)]
    pub attention_bias: Option<bool>,

    /// Use ALiBi position embeddings instead of RoPE (Falcon v1)
    #[serde(default)]
    pub alibi: Option<bool>,

    /// Multi-query attention flag (Falcon)
    #[serde(default)]
    pub multi_query: Option<bool>,

    /// New decoder architecture flag (Falcon-40B+)
    #[serde(default)]
    pub new_decoder_architecture: Option<bool>,

    /// Parallel attention + MLP with one norm (Falcon)
    #[serde(default)]
    pub parallel_attn: Option<bool>,

    /// Parallel attention + MLP with two norms (GPT-NeoX)
    #[serde(default)]
    pub use_parallel_residual: Option<bool>,

    /// MLP activation. Gemma names it `hidden_activation`.
    #[serde(default)]
    pub hidden_act: Option<String>,

    #[serde(default)]
    pub hidden_activation: Option<String>,

    /// Rotated fraction of each head (Phi, StarCoder2 forks).
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,

    /// Rotated fraction of each head (GPT-NeoX).
    #[serde(default)]
    pub rotary_pct: Option<f32>,

    /// Gemma 2: attention scale is `query_pre_attn_scalar^-0.5`.
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f32>,

    /// Gemma 2 attention score softcap.
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,

    /// Gemma 2 output logit softcap.
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,

    /// Cohere output logit multiplier.
    #[serde(default)]
    pub logit_scale: Option<f32>,

    /// Cohere per-head Q/K LayerNorm.
    #[serde(default)]
    pub use_qk_norm: Option<bool>,

    /// DBRX attention block: `kv_n_heads`, `clip_qkv`, `rope_theta`.
    #[serde(default)]
    pub attn_config: Option<serde_json::Value>,

    /// DBRX FFN block: `moe_num_experts`, `moe_top_k`, `ffn_hidden_size`,
    /// `ffn_act_fn`, `moe_normalize_expert_weights`.
    #[serde(default)]
    pub ffn_config: Option<serde_json::Value>,

    // ── Vision/multimodal fields ─────────────────────────────────────
    /// Vision encoder configuration (LLaVA, Qwen-VL, etc.)
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,

    /// Audio encoder configuration (Ultravox, Qwen2-Audio, Qwen2.5-Omni)
    #[serde(default)]
    pub audio_config: Option<serde_json::Value>,
}

fn default_max_positions() -> usize {
    2048
}

/// HuggingFace RoPE scaling format
#[derive(Debug, Clone, Deserialize)]
pub struct HuggingFaceRopeScaling {
    #[serde(rename = "type", alias = "rope_type")]
    pub scaling_type: Option<String>,
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub attention_factor: Option<f32>,
    #[serde(default)]
    pub beta_fast: Option<f32>,
    #[serde(default)]
    pub beta_slow: Option<f32>,
    #[serde(default)]
    pub low_freq_factor: Option<f32>,
    #[serde(default)]
    pub high_freq_factor: Option<f32>,
    #[serde(default)]
    pub short_factor: Option<Vec<f32>>,
    #[serde(default)]
    pub long_factor: Option<Vec<f32>>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

impl HuggingFaceConfig {
    pub fn from_json(content: &str) -> Result<Self> {
        let value: serde_json::Value =
            serde_json::from_str(content).map_err(|e| Error::ModelError {
                reason: format!("Failed to parse HuggingFace config: {e}"),
            })?;
        let normalized = unwrap_qwen3_vl_text_config(value);
        serde_json::from_value(normalized).map_err(|e| Error::ModelError {
            reason: format!("Failed to parse HuggingFace config: {e}"),
        })
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| Error::ModelError {
            reason: format!("IO error: {e}"),
        })?;
        Self::from_json(&content)
    }
}

/// Unwrap nested `text_config` for HuggingFace `qwen3_vl` /
/// `Qwen3VLForConditionalGeneration` configs while preserving `model_type`,
/// `architectures`, and top-level RoPE / tying fields. Omits `vision_config`
/// so `to_universal()` routes the text backbone cleanly to `LoadedModel::Llama`.
fn unwrap_qwen3_vl_text_config(value: serde_json::Value) -> serde_json::Value {
    let is_qwen3_vl = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mt| {
            let lower = mt.to_lowercase();
            lower == "qwen3_vl" || lower == "qwen3vl"
        })
        || value
            .get("architectures")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(serde_json::Value::as_str)
            .is_some_and(|arch| {
                let lower = arch.to_lowercase();
                lower.contains("qwen3_vl") || lower.contains("qwen3vl")
            });

    if !is_qwen3_vl {
        return value;
    }
    let Some(text_cfg) = value
        .get("text_config")
        .and_then(serde_json::Value::as_object)
    else {
        return value;
    };

    let mut merged = text_cfg.clone();
    merged.insert(
        "model_type".to_string(),
        serde_json::Value::String("qwen3_vl".to_string()),
    );
    if let Some(archs) = value.get("architectures") {
        merged.insert("architectures".to_string(), archs.clone());
    }
    for key in [
        "rope_scaling",
        "rope_parameters",
        "mrope_section",
        "mrope_interleaved",
        "tie_word_embeddings",
    ] {
        let missing = merged.get(key).is_none_or(serde_json::Value::is_null);
        if missing
            && let Some(top_val) = value.get(key)
            && !top_val.is_null()
        {
            merged.insert(key.to_string(), top_val.clone());
        }
    }
    merged.remove("vision_config");
    serde_json::Value::Object(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_vl_nested_text_config_unwraps_cleanly() {
        let json = r#"{
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "tie_word_embeddings": false,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_interleaved": true,
                "mrope_section": [24, 20, 20]
            },
            "text_config": {
                "model_type": "qwen3_vl_text",
                "vocab_size": 151936,
                "hidden_size": 2560,
                "intermediate_size": 9728,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "rope_theta": 5000000.0
            },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "out_hidden_size": 2560,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "deepstack_visual_indexes": [8, 16, 24]
            }
        }"#;

        let hf = HuggingFaceConfig::from_json(json).unwrap();
        assert_eq!(hf.model_type.as_deref(), Some("qwen3_vl"));
        assert_eq!(
            hf.architectures.as_deref(),
            Some(["Qwen3VLForConditionalGeneration".to_string()].as_slice())
        );

        let uc = hf.to_universal().unwrap();
        assert_eq!(uc.model_type, "qwen3_vl");
        assert_eq!(uc.vocab_size, 151936);
        assert_eq!(uc.hidden_size, 2560);
        assert_eq!(uc.num_layers, 36);
        assert_eq!(uc.intermediate_size, Some(9728));
        assert!(uc.vision.is_none());

        let attn = uc.attention.as_ref().unwrap();
        assert_eq!(attn.num_heads, 32);
        assert_eq!(attn.num_kv_heads, Some(8));
        assert_eq!(attn.head_dim, Some(128));
        assert_eq!(attn.rope_sections, Some([24, 20, 20, 0]));
    }
}
