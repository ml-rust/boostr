//! Architecture config for Smart Turn v3.

use crate::model::config::AudioConfig;
use serde::{Deserialize, Serialize};

/// Geometry of the Smart Turn v3 turn-detection network.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartTurnConfig {
    /// Whisper encoder hidden width (`384`).
    pub d_model: usize,
    /// Whisper encoder attention head count (`6`).
    pub num_heads: usize,
    /// Whisper encoder transformer block count (`4`).
    pub num_layers: usize,
    /// Whisper encoder feed-forward width (`1536`).
    pub ffn_dim: usize,
    /// Input log-mel bin count (`80`).
    pub num_mel_bins: usize,
    /// Input log-mel frame count for an 8 s window (`800`).
    pub max_frames: usize,
    /// Encoder positional embedding frame count after 2x conv downsampling (`400`).
    pub max_source_positions: usize,
    /// Attention-pooling hidden width (`256`).
    pub pool_hidden_dim: usize,
    /// First classifier hidden width (`256`).
    pub classifier_hidden_1: usize,
    /// Second classifier hidden width (`64`).
    pub classifier_hidden_2: usize,
}

impl SmartTurnConfig {
    /// Default Smart Turn v3 architecture matching `pipecat-ai/smart-turn`.
    pub const fn v3_default() -> Self {
        Self {
            d_model: 384,
            num_heads: 6,
            num_layers: 4,
            ffn_dim: 1536,
            num_mel_bins: 80,
            max_frames: 800,
            max_source_positions: 400,
            pool_hidden_dim: 256,
            classifier_hidden_1: 256,
            classifier_hidden_2: 64,
        }
    }

    /// Convert to [`AudioConfig`] for constructing `WhisperEncoder`.
    pub fn to_audio_config(&self) -> AudioConfig {
        AudioConfig {
            encoder_type: "whisper".to_string(),
            hidden_size: self.d_model,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            num_mel_bins: self.num_mel_bins,
            max_audio_len: self.max_frames,
            projector_type: "linear".to_string(),
            vocab_size: 51865,
            decoder_layers: None,
            max_target_positions: 448,
            intermediate_size: Some(self.ffn_dim),
        }
    }
}

impl Default for SmartTurnConfig {
    fn default() -> Self {
        Self::v3_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_default_matches_smart_turn_v3_geometry() {
        let cfg = SmartTurnConfig::default();
        assert_eq!(cfg.d_model, 384);
        assert_eq!(cfg.num_heads, 6);
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(cfg.ffn_dim, 1536);
        assert_eq!(cfg.num_mel_bins, 80);
        assert_eq!(cfg.max_frames, 800);
        assert_eq!(cfg.max_source_positions, 400);
        assert_eq!(cfg.pool_hidden_dim, 256);
        assert_eq!(cfg.classifier_hidden_1, 256);
        assert_eq!(cfg.classifier_hidden_2, 64);

        let audio = cfg.to_audio_config();
        assert_eq!(audio.hidden_size, 384);
        assert_eq!(audio.num_layers, 4);
        assert_eq!(audio.num_heads, 6);
        assert_eq!(audio.num_mel_bins, 80);
        assert_eq!(audio.max_audio_len, 800);
        assert_eq!(audio.ffn_dim(), 1536);
    }
}
