//! Whisper: the encoder, the decoder, the full model, and the checkpoint loader.

#[cfg(feature = "whisper")]
mod client;
pub mod whisper;
#[cfg(feature = "whisper")]
pub mod whisper_decoder;
#[cfg(feature = "whisper")]
pub mod whisper_loader;
#[cfg(feature = "whisper")]
pub mod whisper_model;

#[cfg(feature = "whisper")]
pub use client::WhisperClient;
pub use whisper::WhisperEncoder;
#[cfg(feature = "whisper")]
pub use whisper_decoder::{
    CrossAttentionCapture, DecoderCache, DecoderLayerCache, WhisperDecoder, WhisperDecoderLayer,
};
#[cfg(feature = "whisper")]
pub use whisper_loader::WhisperCheckpoint;
#[cfg(feature = "whisper")]
pub use whisper_model::{CrossAttentionWeights, GenerateOptions, WhisperModel, alignment_matrix};
