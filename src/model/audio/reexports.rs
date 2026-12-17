//! The flat `crate::model::audio::*` names, re-exported from each signal op
//! and gated model tree.

pub use super::mel::{
    LogSpec, MelFrontend, MelNorm, MelOptions, MelScale, compute_mel_spectrogram,
    compute_mel_spectrogram_with, mel_filterbank,
};
pub use super::phoneme_vocab::{PhonemeVocab, phonemes_to_ids};
#[cfg(feature = "smart-turn")]
pub use super::smart_turn::{
    SMART_TURN_SAMPLE_RATE, SMART_TURN_WINDOW_SAMPLES, SmartTurn, SmartTurnConfig,
    SmartTurnFeatureExtractor, fit_window, normalize_waveform_f64,
};
pub use super::stft::{
    IStftClient, IStftOptions, IStftPadding, StftClient, StftOptions, hann_window, istft, stft,
    stft_complex,
};
#[cfg(feature = "silero-vad")]
pub use super::vad::{SileroVad, SileroVadWeights, VadConfig, VadState};
#[cfg(any(feature = "whisper", feature = "smart-turn"))]
pub use super::whisper_stack::*;
