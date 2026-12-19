//! Moonshine v2 Streaming ASR model components.
//!
//! Covers configuration, client trait alias, streaming 50 Hz raw-audio
//! frontend, sliding-window streaming encoder, autoregressive cross-attention
//! decoder, full model wrapper, and SafeTensors checkpoint loading behind the
//! `moonshine` feature flag.

mod client;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod frontend;
pub mod loader;
pub mod model;

pub use client::MoonshineClient;
pub use config::{
    MoonshineConfig, MoonshineDecoderConfig, MoonshineEncoderConfig, MoonshineRopeParameters,
};
pub use decoder::{
    BiasFreeLayerNorm, CrossKvCache, DecoderCache, MoonshineDecoder, MoonshineDecoderLayer,
    MoonshineDecoderLayerWeights, PartialRotaryEmbedding, SelfKvCache,
};
pub use encoder::{EncoderCache, MoonshineEncoder, UnitOffsetLayerNorm};
pub use frontend::{FrontendCache, MoonshineFrontend, MoonshineFrontendWeights};
pub use loader::{
    MoonshineEncoderCheckpoint, MoonshineFrontendCheckpoint, MoonshineModelCheckpoint,
};
pub use model::MoonshineModel;
