//! Audio preprocessing for Smart Turn v3.
//!
//! Fits mono 16 kHz audio into an 8-second window (`128_000` samples), normalizes
//! in `f64`, and runs Whisper's 80-bin log-mel frontend without 30 s padding.

use crate::error::{Error, Result};
use crate::model::audio::mel::{MelFrontend, MelOptions};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Required audio sample rate in Hz (`16_000`).
pub const SMART_TURN_SAMPLE_RATE: u32 = 16_000;

/// Fixed 8-second input window length in samples (`128_000`).
pub const SMART_TURN_WINDOW_SAMPLES: usize = 128_000;

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Fit `samples` to `target_samples`.
///
/// Left-pads with `0.0` when shorter, or keeps the trailing `target_samples`
/// when longer. Maps non-finite (`NaN` / `Inf`) samples to `0.0`.
pub fn fit_window(samples: &[f32], target_samples: usize) -> Vec<f32> {
    if samples.len() >= target_samples {
        return samples[samples.len() - target_samples..]
            .iter()
            .copied()
            .map(sanitize_sample)
            .collect();
    }
    let mut out = vec![0.0f32; target_samples];
    let pad = target_samples - samples.len();
    for (dst, &src) in out[pad..].iter_mut().zip(samples) {
        *dst = sanitize_sample(src);
    }
    out
}

fn waveform_mean_and_denom(samples: &[f32]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples
        .iter()
        .map(|&x| f64::from(sanitize_sample(x)))
        .sum::<f64>()
        / n;
    let var = samples
        .iter()
        .map(|&x| {
            let diff = f64::from(sanitize_sample(x)) - mean;
            diff * diff
        })
        .sum::<f64>()
        / n;
    (mean, (var + 1e-7).sqrt())
}

fn normalize_in_place_f64(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let (mean, denom) = waveform_mean_and_denom(samples);
    for x in samples.iter_mut() {
        *x = ((f64::from(sanitize_sample(*x)) - mean) / denom) as f32;
    }
}

/// Normalize `samples` in `f64` as `(x - mean) / sqrt(var + 1e-7)`, then cast
/// to `f32`. Non-finite inputs are treated as `0.0`.
pub fn normalize_waveform_f64(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let (mean, denom) = waveform_mean_and_denom(samples);
    samples
        .iter()
        .map(|&x| ((f64::from(sanitize_sample(x)) - mean) / denom) as f32)
        .collect()
}

/// Log-mel feature extractor for Smart Turn v3.
pub struct SmartTurnFeatureExtractor {
    frontend: MelFrontend,
}

impl SmartTurnFeatureExtractor {
    /// Build an extractor using Whisper's 80-bin mel config at 16 kHz without
    /// 30-second padding.
    pub fn new() -> Result<Self> {
        let mut opts = MelOptions::whisper(80, SMART_TURN_SAMPLE_RATE as usize);
        opts.pad_to_samples = None;
        let frontend = MelFrontend::new(SMART_TURN_SAMPLE_RATE as usize, opts)?;
        Ok(Self { frontend })
    }

    /// Compute `[80, 800]` row-major `f32` log-mel features from mono 16 kHz
    /// samples.
    pub fn extract(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let mut windowed = fit_window(samples, SMART_TURN_WINDOW_SAMPLES);
        normalize_in_place_f64(&mut windowed);
        self.frontend.compute(&windowed)
    }

    /// Compute a `[1, 80, 800]` `f32` mel tensor on `device`.
    pub fn extract_tensor<R: Runtime<DType = DType>>(
        &self,
        samples: &[f32],
        device: &R::Device,
    ) -> Result<Tensor<R>> {
        let mel = self.extract(samples)?;
        let bins = self.frontend.options().num_mel_bins;
        if bins == 0 || !mel.len().is_multiple_of(bins) {
            return Err(Error::ModelError {
                reason: format!(
                    "unexpected mel feature count {} for {} bins",
                    mel.len(),
                    bins
                ),
            });
        }
        let frames = mel.len() / bins;
        Tensor::<R>::from_slice(&mel, &[1, bins, frames], device).map_err(Error::Numr)
    }
}

impl std::fmt::Debug for SmartTurnFeatureExtractor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmartTurnFeatureExtractor")
            .field("sample_rate", &self.frontend.sample_rate())
            .field("options", self.frontend.options())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    #[test]
    fn fit_window_pads_left_and_truncates_from_front() {
        assert_eq!(fit_window(&[], 4), vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(fit_window(&[1.0, 2.0], 5), vec![0.0, 0.0, 0.0, 1.0, 2.0]);
        assert_eq!(fit_window(&[1.0, 2.0, 3.0], 3), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            fit_window(&[1.0, 2.0, 3.0, 4.0, 5.0], 3),
            vec![3.0, 4.0, 5.0]
        );
    }

    #[test]
    fn normalize_waveform_f64_produces_zero_mean_unit_var_and_stable_silence() {
        assert!(normalize_waveform_f64(&[]).is_empty());

        let silence = vec![0.0f32; 64];
        let norm_silence = normalize_waveform_f64(&silence);
        assert_eq!(norm_silence.len(), 64);
        assert!(norm_silence.iter().all(|&x| x == 0.0 && x.is_finite()));

        let constant = vec![3.25f32; 64];
        let norm_constant = normalize_waveform_f64(&constant);
        assert!(norm_constant.iter().all(|&x| x == 0.0 && x.is_finite()));

        let signal = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let normed = normalize_waveform_f64(&signal);
        let mean = normed.iter().map(|&x| f64::from(x)).sum::<f64>() / normed.len() as f64;
        let var = normed
            .iter()
            .map(|&x| {
                let d = f64::from(x) - mean;
                d * d
            })
            .sum::<f64>()
            / normed.len() as f64;
        assert!(mean.abs() < 1e-6, "mean {mean} not near zero");
        assert!((var - 1.0).abs() < 1e-6, "var {var} not near one");
    }

    #[test]
    fn extractor_outputs_80_by_800_finite_values_across_lengths() {
        let fx = SmartTurnFeatureExtractor::new().expect("feature extractor");

        let silence = vec![0.0f32; 16_000];
        let short: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        let long: Vec<f32> = (0..160_000)
            .map(|i| (i as f32 * 220.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.5)
            .collect();

        for clip in [&[][..], &silence[..], &short[..], &long[..]] {
            let mel = fx.extract(clip).expect("extract mel");
            assert_eq!(mel.len(), 80 * 800);
            assert!(mel.iter().all(|v| v.is_finite()));
        }

        let device = CpuDevice::new();
        let tensor = fx
            .extract_tensor::<CpuRuntime>(&short, &device)
            .expect("extract tensor");
        assert_eq!(tensor.shape(), &[1, 80, 800]);
        assert_eq!(tensor.dtype(), DType::F32);
    }

    #[test]
    fn non_finite_samples_are_sanitized_to_finite_mel() {
        assert_eq!(
            fit_window(&[f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY], 6),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            fit_window(&[f32::NAN, 1.0, f32::INFINITY, -2.0, f32::NEG_INFINITY], 3),
            vec![0.0, -2.0, 0.0]
        );

        let mixed = [f32::NAN, 1.0, f32::INFINITY, -1.0, f32::NEG_INFINITY];
        let normed = normalize_waveform_f64(&mixed);
        assert_eq!(normed.len(), mixed.len());
        assert!(normed.iter().all(|v| v.is_finite()));

        let fx = SmartTurnFeatureExtractor::new().expect("feature extractor");
        let only_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let mut with_sine: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        with_sine[0] = f32::NAN;
        with_sine[500] = f32::INFINITY;
        with_sine[1000] = f32::NEG_INFINITY;

        for clip in [&only_bad[..], &with_sine[..]] {
            let mel = fx.extract(clip).expect("extract mel with non-finite");
            assert_eq!(mel.len(), 80 * 800);
            assert!(mel.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn feature_extractor_debug_and_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SmartTurnFeatureExtractor>();

        let fx = SmartTurnFeatureExtractor::new().expect("feature extractor");
        assert!(format!("{fx:?}").contains("SmartTurnFeatureExtractor"));
    }
}
