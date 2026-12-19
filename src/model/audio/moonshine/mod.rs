//! Moonshine v2 Streaming ASR model components.
//!
//! Covers configuration, client trait alias, streaming 50 Hz raw-audio
//! frontend, and SafeTensors checkpoint loading behind the `moonshine`
//! feature flag.

mod client;
pub mod config;
pub mod frontend;
pub mod loader;

pub use client::MoonshineClient;
pub use config::{
    MoonshineConfig, MoonshineDecoderConfig, MoonshineEncoderConfig, MoonshineRopeParameters,
};
pub use frontend::{FrontendCache, MoonshineFrontend, MoonshineFrontendWeights};
pub use loader::MoonshineFrontendCheckpoint;
