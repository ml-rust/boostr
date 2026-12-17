//! Smart Turn v3 native turn-detection model.
//!
//! Combines an 8-second Whisper-tiny encoder, attention pooling, and an MLP
//! classifier head behind the `smart-turn` feature flag.

pub mod config;
pub mod features;
pub mod loader;
pub mod model;

pub use config::SmartTurnConfig;
pub use features::{
    SMART_TURN_SAMPLE_RATE, SMART_TURN_WINDOW_SAMPLES, SmartTurnFeatureExtractor, fit_window,
    normalize_waveform_f64,
};
pub use model::SmartTurn;
