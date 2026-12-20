//! Hyperparameters of the Qwen3-VL vision tower, read from `clip.*` keys.

use crate::error::{Error, Result};
use crate::format::gguf::GgufMetadata;

/// Projector type string this encoder accepts.
pub const PROJECTOR_TYPE: &str = "qwen3vl_merger";

/// Vision tower and merger sizes.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3VlVisionConfig {
    /// Side of the square training grid in pixels. The learned position table
    /// covers `(image_size / patch_size)^2` cells.
    pub image_size: usize,
    /// Side of one patch in pixels.
    pub patch_size: usize,
    /// Width of one patch token.
    pub hidden_size: usize,
    /// Width of the feed-forward hidden layer.
    pub intermediate_size: usize,
    /// Number of transformer blocks.
    pub num_layers: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Side of the square of patches merged into one output token.
    pub spatial_merge: usize,
    /// Width of one output token after the merger.
    pub projection_dim: usize,
    /// Epsilon of every layer norm.
    pub layer_norm_eps: f32,
    /// Per-channel mean subtracted after scaling pixels to `[0, 1]`.
    pub image_mean: [f32; 3],
    /// Per-channel divisor applied after the mean.
    pub image_std: [f32; 3],
    /// Smallest number of output tokens an image resizes up to.
    pub image_min_tokens: usize,
    /// Largest number of output tokens an image resizes down to.
    pub image_max_tokens: usize,
    /// ViT block indices whose intermediate states are tapped by DeepStack mergers.
    pub deepstack_visual_indexes: Vec<usize>,
}

impl Qwen3VlVisionConfig {
    /// Read the tower sizes from an mmproj header.
    ///
    /// Fails when `general.architecture` is not `clip`, when
    /// `clip.projector_type` is not [`PROJECTOR_TYPE`], or when any size key
    /// is missing. Token limits default to 8 and 4096.
    pub fn from_gguf(meta: &GgufMetadata) -> Result<Self> {
        let arch = meta.architecture().unwrap_or("");
        if arch != "clip" {
            return Err(Error::ModelError {
                reason: format!("qwen3vl vision: general.architecture is '{arch}', want 'clip'"),
            });
        }
        let proj = meta.get_string("clip.projector_type").unwrap_or("");
        if proj != PROJECTOR_TYPE {
            return Err(Error::ModelError {
                reason: format!(
                    "qwen3vl vision: clip.projector_type is '{proj}', want '{PROJECTOR_TYPE}'"
                ),
            });
        }
        let u32_key = |key: &str| -> Result<usize> {
            meta.get_u32(key)
                .map(|v| v as usize)
                .ok_or_else(|| Error::ModelError {
                    reason: format!("qwen3vl vision: metadata key '{key}' missing"),
                })
        };
        let image_size = u32_key("clip.vision.image_size")?;
        let patch_size = u32_key("clip.vision.patch_size")?;
        let hidden_size = u32_key("clip.vision.embedding_length")?;
        let intermediate_size = u32_key("clip.vision.feed_forward_length")?;
        let num_layers = u32_key("clip.vision.block_count")?;
        let num_heads = u32_key("clip.vision.attention.head_count")?;
        let projection_dim = u32_key("clip.vision.projection_dim")?;
        let spatial_merge = meta
            .get_u32("clip.vision.spatial_merge_size")
            .map(|v| v as usize)
            .unwrap_or(2);
        let layer_norm_eps = meta
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);
        let image_mean = f32_triple(meta, "clip.vision.image_mean")?;
        let image_std = f32_triple(meta, "clip.vision.image_std")?;
        let deepstack_visual_indexes = if let Some(arr) =
            meta.get_array("clip.vision.deepstack_visual_indexes")
        {
            arr.iter()
                .map(|v| {
                    v.as_u64()
                        .or_else(|| v.as_u32().map(u64::from))
                        .map(|n| n as usize)
                        .ok_or_else(|| Error::ModelError {
                            reason: "qwen3vl vision: clip.vision.deepstack_visual_indexes entry is not an integer".into(),
                        })
                })
                .collect::<Result<Vec<_>>>()?
        } else if let Some(arr) = meta.get_array("clip.vision.is_deepstack_layers") {
            if arr.len() != num_layers {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl vision: clip.vision.is_deepstack_layers has {} entries, want {num_layers}",
                        arr.len()
                    ),
                });
            }
            let mut indexes = Vec::new();
            for (idx, v) in arr.iter().enumerate() {
                let is_tap = v.as_bool().ok_or_else(|| Error::ModelError {
                    reason: format!(
                        "qwen3vl vision: clip.vision.is_deepstack_layers[{idx}] is not a bool"
                    ),
                })?;
                if is_tap {
                    indexes.push(idx);
                }
            }
            indexes
        } else {
            Vec::new()
        };

        let cfg = Self {
            image_size,
            patch_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            spatial_merge,
            projection_dim,
            layer_norm_eps,
            image_mean,
            image_std,
            image_min_tokens: 8,
            image_max_tokens: 4096,
            deepstack_visual_indexes,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// Parse tower sizes from a HuggingFace `vision_config` JSON object.
    pub fn from_hf_json(value: &serde_json::Value) -> Result<Self> {
        let req_usize = |keys: &[&str]| -> Result<usize> {
            for &key in keys {
                if let Some(n) = value.get(key).and_then(serde_json::Value::as_u64) {
                    return Ok(n as usize);
                }
            }
            Err(Error::ModelError {
                reason: format!("qwen3vl vision: missing HF config key {:?}", keys),
            })
        };
        let opt_usize = |keys: &[&str], default: usize| -> usize {
            for &key in keys {
                if let Some(n) = value.get(key).and_then(serde_json::Value::as_u64) {
                    return n as usize;
                }
            }
            default
        };
        let opt_triple = |key: &str| -> [f32; 3] {
            value
                .get(key)
                .and_then(serde_json::Value::as_array)
                .filter(|a| a.len() == 3)
                .and_then(|a| {
                    Some([
                        a[0].as_f64()? as f32,
                        a[1].as_f64()? as f32,
                        a[2].as_f64()? as f32,
                    ])
                })
                .unwrap_or([0.5; 3])
        };
        let deepstack_visual_indexes = match value.get("deepstack_visual_indexes") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| Error::ModelError {
                            reason: format!(
                                "qwen3vl vision: deepstack_visual_indexes[{i}] must be a non-negative integer, got {v}"
                            ),
                        })
                })
                .collect::<Result<Vec<_>>>()?,
            Some(other) => {
                return Err(Error::ModelError {
                    reason: format!(
                        "qwen3vl vision: deepstack_visual_indexes must be an array of integers, got {other}"
                    ),
                });
            }
        };

        let cfg = Self {
            image_size: opt_usize(&["image_size"], 768),
            patch_size: req_usize(&["patch_size"])?,
            hidden_size: req_usize(&["hidden_size"])?,
            intermediate_size: req_usize(&["intermediate_size"])?,
            num_layers: req_usize(&["depth", "num_hidden_layers", "num_layers"])?,
            num_heads: req_usize(&["num_heads", "num_attention_heads"])?,
            spatial_merge: opt_usize(&["spatial_merge_size", "spatial_merge"], 2),
            projection_dim: req_usize(&["out_hidden_size", "projection_dim"])?,
            layer_norm_eps: value
                .get("layer_norm_eps")
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(1e-6),
            image_mean: opt_triple("image_mean"),
            image_std: opt_triple("image_std"),
            image_min_tokens: opt_usize(&["image_min_tokens"], 8),
            image_max_tokens: opt_usize(&["image_max_tokens"], 4096),
            deepstack_visual_indexes,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// Reject sizes the graph cannot run.
    pub fn check(&self) -> Result<()> {
        let bad = |what: &str| Error::ModelError {
            reason: format!("qwen3vl vision: {what}"),
        };
        if self.patch_size == 0 || !self.image_size.is_multiple_of(self.patch_size) {
            return Err(bad(&format!(
                "image_size {} is not a multiple of patch_size {}",
                self.image_size, self.patch_size
            )));
        }
        if self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(bad(&format!(
                "hidden_size {} is not a multiple of head_count {}",
                self.hidden_size, self.num_heads
            )));
        }
        if !self.head_dim().is_multiple_of(4) {
            return Err(bad(&format!(
                "head_dim {} is not a multiple of 4 (2D rope needs four equal sections)",
                self.head_dim()
            )));
        }
        if self.spatial_merge != 2 {
            return Err(bad(&format!(
                "spatial_merge_size {} unsupported, want 2",
                self.spatial_merge
            )));
        }
        if self.image_min_tokens == 0 || self.image_max_tokens < self.image_min_tokens {
            return Err(bad(&format!(
                "token limits min {} max {} invalid",
                self.image_min_tokens, self.image_max_tokens
            )));
        }
        for &idx in &self.deepstack_visual_indexes {
            if idx >= self.num_layers {
                return Err(bad(&format!(
                    "deepstack_visual_indexes entry {idx} out of range for num_layers {}",
                    self.num_layers
                )));
            }
        }
        Ok(())
    }

    /// Width of one attention head.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Pixels covered by one output token on a side.
    pub fn align(&self) -> usize {
        self.patch_size * self.spatial_merge
    }

    /// Pixel area of one output token.
    pub fn token_area(&self) -> usize {
        self.align() * self.align()
    }

    /// Smallest pixel area after resize.
    pub fn min_pixels(&self) -> usize {
        self.image_min_tokens * self.token_area()
    }

    /// Largest pixel area after resize.
    pub fn max_pixels(&self) -> usize {
        self.image_max_tokens * self.token_area()
    }

    /// Side of the learned position grid in patches.
    pub fn pos_grid_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Width of one merger input row: `spatial_merge^2` patch tokens.
    pub fn merged_width(&self) -> usize {
        self.hidden_size * self.spatial_merge * self.spatial_merge
    }
}

fn f32_triple(meta: &GgufMetadata, key: &str) -> Result<[f32; 3]> {
    let arr = meta.get_array(key).ok_or_else(|| Error::ModelError {
        reason: format!("qwen3vl vision: metadata key '{key}' missing"),
    })?;
    if arr.len() != 3 {
        return Err(Error::ModelError {
            reason: format!(
                "qwen3vl vision: metadata key '{key}' has {} entries, want 3",
                arr.len()
            ),
        });
    }
    let mut out = [0f32; 3];
    for (dst, v) in out.iter_mut().zip(arr) {
        *dst = v.as_f32().ok_or_else(|| Error::ModelError {
            reason: format!("qwen3vl vision: metadata key '{key}' entry is not f32"),
        })?;
    }
    Ok(out)
}

/// Sizes of the shipped mmproj, for tests that need a config without a file.
#[cfg(test)]
pub(crate) fn bonsai2_test_config() -> Qwen3VlVisionConfig {
    Qwen3VlVisionConfig {
        image_size: 768,
        patch_size: 16,
        hidden_size: 1152,
        intermediate_size: 4304,
        num_layers: 27,
        num_heads: 16,
        spatial_merge: 2,
        projection_dim: 5120,
        layer_norm_eps: 1e-6,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        image_min_tokens: 8,
        image_max_tokens: 4096,
        deepstack_visual_indexes: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::gguf::GgufValue;
    use std::collections::HashMap;

    #[test]
    fn derived_sizes() {
        let cfg = bonsai2_test_config();
        assert!(cfg.check().is_ok());
        assert_eq!(cfg.head_dim(), 72);
        assert_eq!(cfg.align(), 32);
        assert_eq!(cfg.min_pixels(), 8 * 1024);
        assert_eq!(cfg.max_pixels(), 4096 * 1024);
        assert_eq!(cfg.pos_grid_side(), 48);
        assert_eq!(cfg.merged_width(), 4608);
    }

    #[test]
    fn check_rejects_bad_head_split() {
        let mut cfg = bonsai2_test_config();
        cfg.num_heads = 7;
        assert!(cfg.check().is_err());
    }

    fn base_mmproj_kv() -> HashMap<String, GgufValue> {
        let mut kv = HashMap::new();
        kv.insert(
            "general.architecture".into(),
            GgufValue::String("clip".into()),
        );
        kv.insert(
            "clip.projector_type".into(),
            GgufValue::String(PROJECTOR_TYPE.into()),
        );
        kv.insert("clip.vision.image_size".into(), GgufValue::Uint32(16));
        kv.insert("clip.vision.patch_size".into(), GgufValue::Uint32(4));
        kv.insert("clip.vision.embedding_length".into(), GgufValue::Uint32(8));
        kv.insert(
            "clip.vision.feed_forward_length".into(),
            GgufValue::Uint32(16),
        );
        kv.insert("clip.vision.block_count".into(), GgufValue::Uint32(4));
        kv.insert(
            "clip.vision.attention.head_count".into(),
            GgufValue::Uint32(2),
        );
        kv.insert("clip.vision.projection_dim".into(), GgufValue::Uint32(12));
        kv.insert(
            "clip.vision.image_mean".into(),
            GgufValue::Array(vec![GgufValue::Float32(0.5); 3]),
        );
        kv.insert(
            "clip.vision.image_std".into(),
            GgufValue::Array(vec![GgufValue::Float32(0.5); 3]),
        );
        kv
    }

    #[test]
    fn from_gguf_parses_is_deepstack_layers_bool_array() {
        let mut kv = base_mmproj_kv();
        kv.insert(
            "clip.vision.is_deepstack_layers".into(),
            GgufValue::Array(vec![
                GgufValue::Bool(false),
                GgufValue::Bool(true),
                GgufValue::Bool(false),
                GgufValue::Bool(true),
            ]),
        );
        let meta = GgufMetadata { kv };
        let cfg = Qwen3VlVisionConfig::from_gguf(&meta).unwrap();
        assert_eq!(cfg.deepstack_visual_indexes, vec![1, 3]);
    }

    #[test]
    fn from_gguf_rejects_is_deepstack_layers_non_bool() {
        let mut kv = base_mmproj_kv();
        kv.insert(
            "clip.vision.is_deepstack_layers".into(),
            GgufValue::Array(vec![
                GgufValue::Bool(false),
                GgufValue::Uint32(1),
                GgufValue::Bool(false),
                GgufValue::Bool(true),
            ]),
        );
        let meta = GgufMetadata { kv };
        let err = Qwen3VlVisionConfig::from_gguf(&meta).unwrap_err();
        assert!(matches!(err, Error::ModelError { .. }));
    }

    #[test]
    fn from_gguf_rejects_is_deepstack_layers_length_mismatch() {
        let mut kv = base_mmproj_kv();
        kv.insert(
            "clip.vision.is_deepstack_layers".into(),
            GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(true)]),
        );
        let meta = GgufMetadata { kv };
        let err = Qwen3VlVisionConfig::from_gguf(&meta).unwrap_err();
        assert!(matches!(err, Error::ModelError { .. }));
    }
}
