//! Framing, batched FFT, mel projection and log compression.
//!
//! Numerical parity against HuggingFace's `WhisperFeatureExtractor` lives in
//! `tests/whisper_mel_parity.rs`, which needs an out-of-repo fixture. The
//! inline tests pin the parts that can be checked in isolation: the two mel
//! scales, the filterbank shape, and the framing arithmetic.

use std::borrow::Cow;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::{Arc, OnceLock, RwLock};

use super::filterbank::{MelNorm, SparseMelFilter, sparse_mel_filterbank};
use super::options::{LogSpec, MelOptions};
use super::scale::MelScale;
use crate::error::{Error, Result};
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::dtype::Complex64;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

/// Maximum number of cached [`MelFrontend`] instances kept by
/// [`compute_mel_spectrogram_with`].
const MAX_CACHED_FRONTENDS: usize = 32;

static FRONTEND_CACHE: OnceLock<RwLock<HashMap<MelCacheKey, Arc<MelFrontend>>>> = OnceLock::new();

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MelCacheKey {
    sample_rate: usize,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    num_mel_bins: usize,
    fmin_bits: u32,
    fmax_bits: Option<u32>,
    mel_scale: u8,
    normalize: MelNorm,
    log: LogSpec,
    center: bool,
    pad_to_samples: Option<usize>,
}

impl MelCacheKey {
    fn from_opts(sample_rate: usize, opts: &MelOptions) -> Self {
        let mel_scale = match opts.mel_scale {
            MelScale::Htk => 0,
            MelScale::Slaney => 1,
        };
        Self {
            sample_rate,
            n_fft: opts.n_fft,
            hop_length: opts.hop_length,
            win_length: opts.win_length,
            num_mel_bins: opts.num_mel_bins,
            fmin_bits: canonical_f32_bits(opts.fmin),
            fmax_bits: opts.fmax.map(canonical_f32_bits),
            mel_scale,
            normalize: opts.normalize,
            log: opts.log,
            center: opts.center,
            pad_to_samples: opts.pad_to_samples,
        }
    }
}

/// Reusable CPU mel spectrogram frontend.
///
/// Precomputes and caches the periodic Hann window, sparse-trimmed `f64`
/// triangular mel filterbank, and `CpuDevice`/`CpuClient` handle so repeated
/// calls skip filterbank construction and client initialization.
pub struct MelFrontend {
    opts: MelOptions,
    sample_rate: usize,
    hann: Vec<f32>,
    filterbank: Vec<SparseMelFilter>,
    device: CpuDevice,
    client: CpuClient,
}

impl MelFrontend {
    /// Validate `opts` and `sample_rate`, then precompute the Hann window and
    /// sparse mel filterbank.
    pub fn new(sample_rate: usize, opts: MelOptions) -> Result<Self> {
        if opts.n_fft == 0 || opts.hop_length == 0 || opts.win_length == 0 {
            return Err(Error::InvalidArgument {
                arg: "opts",
                reason: format!(
                    "n_fft ({}), hop_length ({}) and win_length ({}) must all be non-zero",
                    opts.n_fft, opts.hop_length, opts.win_length
                ),
            });
        }
        if opts.win_length > opts.n_fft {
            return Err(Error::InvalidArgument {
                arg: "opts.win_length",
                reason: format!(
                    "win_length ({}) must be <= n_fft ({})",
                    opts.win_length, opts.n_fft
                ),
            });
        }
        if opts.num_mel_bins == 0 {
            return Err(Error::InvalidArgument {
                arg: "opts.num_mel_bins",
                reason: "must be non-zero".to_string(),
            });
        }
        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "must be non-zero".to_string(),
            });
        }
        if !opts.fmin.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "opts.fmin",
                reason: format!("fmin ({}) must be finite", opts.fmin),
            });
        }
        let nyquist = sample_rate as f32 / 2.0;
        if let Some(explicit_fmax) = opts.fmax {
            if !explicit_fmax.is_finite() {
                return Err(Error::InvalidArgument {
                    arg: "opts.fmax",
                    reason: format!("fmax ({explicit_fmax}) must be finite"),
                });
            }
            if explicit_fmax > nyquist {
                return Err(Error::InvalidArgument {
                    arg: "opts.fmax",
                    reason: format!(
                        "fmax ({explicit_fmax}) must not exceed the Nyquist frequency ({nyquist}) for sample_rate {sample_rate}"
                    ),
                });
            }
        }
        let fmax = opts.fmax.unwrap_or(nyquist);
        if opts.fmin >= fmax {
            return Err(Error::InvalidArgument {
                arg: "opts.fmin",
                reason: format!("fmin ({}) must be less than fmax ({fmax})", opts.fmin),
            });
        }

        let win = opts.win_length;
        let hann: Vec<f32> = (0..win)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win as f32).cos()))
            .collect();

        let filterbank = sparse_mel_filterbank(
            opts.num_mel_bins,
            opts.n_fft,
            sample_rate as f64,
            opts.fmin as f64,
            fmax as f64,
            opts.mel_scale,
            opts.normalize,
        );

        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());

        Ok(Self {
            opts,
            sample_rate,
            hann,
            filterbank,
            device,
            client,
        })
    }

    /// The validated [`MelOptions`] used by this frontend.
    pub fn options(&self) -> &MelOptions {
        &self.opts
    }

    /// The audio sample rate in Hz used by this frontend.
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Compute a log-mel spectrogram from raw mono PCM samples.
    ///
    /// Returns a `Vec<f32>` in `[num_mel_bins, num_frames]` row-major layout.
    pub fn compute(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let num_mel_bins = self.opts.num_mel_bins;
        let n_fft = self.opts.n_fft;
        let hop = self.opts.hop_length;
        let win = self.opts.win_length;

        // 1. Pad or trim to a fixed length. Whisper's 30 s window: shorter clips
        //    are zero-filled, longer ones truncated, so every output has the same
        //    frame count.
        let fixed: Cow<'_, [f32]> = match self.opts.pad_to_samples {
            Some(target) => {
                let mut v = vec![0.0f32; target];
                let n = samples.len().min(target);
                v[..n].copy_from_slice(&samples[..n]);
                Cow::Owned(v)
            }
            None => Cow::Borrowed(samples),
        };

        // 2. Reflect-pad both ends by n_fft / 2, PyTorch `center=True` semantics.
        let signal: Cow<'_, [f32]> = if self.opts.center && n_fft / 2 > 0 {
            Cow::Owned(reflect_pad_1d(&fixed, n_fft / 2)?)
        } else {
            fixed
        };

        // 3. Frame count. Centering produces one frame past the reference's
        //    output (3001 vs 3000 for Whisper); the reference drops the last.
        let mut num_frames = if signal.len() >= n_fft {
            (signal.len() - n_fft) / hop + 1
        } else {
            0
        };
        if self.opts.center {
            num_frames = num_frames.saturating_sub(1);
        }

        let num_fft_bins = n_fft / 2 + 1;

        let mut output = vec![0.0f32; num_mel_bins * num_frames];
        if num_frames == 0 {
            return Ok(output);
        }

        // 4. Window ALL frames into one `[num_frames, n_fft]` buffer so the FFT
        //    below runs as a single batched call instead of one call per frame.
        let mut windowed = vec![0.0f32; num_frames * n_fft];
        for (frame_idx, buf) in windowed.chunks_mut(n_fft).enumerate() {
            let start = frame_idx * hop;
            for n in 0..win {
                let sample = signal.get(start + n).copied().unwrap_or(0.0);
                buf[n] = sample * self.hann[n];
            }
        }

        // 5. Batched real FFT → power spectrum, `[num_frames, num_fft_bins]`.
        let power =
            power_spectra_with_client(&self.device, &self.client, &windowed, num_frames, n_fft)?;

        // 6 + 7. Sparse mel projection (bit-exact f64) then log compression.
        let floor = 1e-10f64;
        for (frame_idx, frame_power) in power.chunks(num_fft_bins).take(num_frames).enumerate() {
            for (m, filter) in self.filterbank.iter().enumerate() {
                let mut energy = 0.0f64;
                let slice = &frame_power[filter.k_start..filter.k_start + filter.weights.len()];
                for (&w, &p) in filter.weights.iter().zip(slice.iter()) {
                    energy += w * p as f64;
                }
                let compressed = match self.opts.log {
                    LogSpec::Natural => energy.max(floor).ln(),
                    LogSpec::Whisper => energy.max(floor).log10(),
                };
                output[m * num_frames + frame_idx] = compressed as f32;
            }
        }

        if self.opts.log == LogSpec::Whisper {
            // ONE maximum over every bin and every frame — a per-frame maximum
            // would renormalize silence up to the level of speech.
            let global_max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let clamp_floor = global_max - 8.0;
            for v in output.iter_mut() {
                *v = (v.max(clamp_floor) + 4.0) / 4.0;
            }
        }

        Ok(output)
    }
}

/// Reflect-pad a 1D slice by `pad` samples on both ends (PyTorch `mode="reflect"`
/// / `center=True` semantics: boundary elements are not repeated).
fn reflect_pad_1d(signal: &[f32], pad: usize) -> Result<Vec<f32>> {
    if signal.len() <= pad {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: format!(
                "centered framing needs more than n_fft/2 ({pad}) samples, got {}",
                signal.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(signal.len() + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(signal[i]);
    }
    out.extend_from_slice(signal);
    let last = signal.len() - 1;
    for i in 1..=pad {
        out.push(signal[last - i]);
    }
    Ok(out)
}

/// Compute a log-mel spectrogram from raw audio samples.
///
/// Returns a `Vec<f32>` in `[num_mel_bins, num_frames]` row-major layout.
///
/// Thin wrapper over [`compute_mel_spectrogram_with`] using [`MelOptions::new`]:
/// a 400-sample window, 160-sample hop, HTK mel scale, unnormalized filters
/// and a natural log. It does NOT produce Whisper-compatible features — use
/// [`MelOptions::whisper`] with [`compute_mel_spectrogram_with`] for that.
///
/// Parameters:
/// - `samples`: mono 16-bit PCM as f32 (range [-1, 1])
/// - `num_mel_bins`: number of mel filterbank channels (typically 80 or 128)
/// - `sample_rate`: audio sample rate in Hz (typically 16000)
pub fn compute_mel_spectrogram(
    samples: &[f32],
    num_mel_bins: usize,
    sample_rate: usize,
) -> Result<Vec<f32>> {
    compute_mel_spectrogram_with(samples, sample_rate, &MelOptions::new(num_mel_bins))
}

/// Compute a log-mel spectrogram under an explicit [`MelOptions`].
///
/// Returns a `Vec<f32>` in `[num_mel_bins, num_frames]` row-major layout.
///
/// Fallible because the FFT is numr's, and numr's `rfft` reports shape/dtype
/// errors rather than panicking. A wrong spectrum is silently wrong AUDIO —
/// the caller must see the error rather than receive plausible-looking silence.
pub fn compute_mel_spectrogram_with(
    samples: &[f32],
    sample_rate: usize,
    opts: &MelOptions,
) -> Result<Vec<f32>> {
    let key = MelCacheKey::from_opts(sample_rate, opts);
    let cache = FRONTEND_CACHE.get_or_init(|| RwLock::new(HashMap::new()));

    let cached = {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        guard.get(&key).cloned()
    };

    let frontend = match cached {
        Some(f) => f,
        None => {
            let created = Arc::new(MelFrontend::new(sample_rate, opts.clone())?);
            let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= MAX_CACHED_FRONTENDS && !guard.contains_key(&key) {
                guard.clear();
            }
            Arc::clone(guard.entry(key).or_insert_with(|| Arc::clone(&created)))
        }
    };

    frontend.compute(samples)
}

/// Batched real FFT over `[num_frames, n_fft]`, returning `|X[k]|^2` as
/// `[num_frames, n_fft/2 + 1]`.
///
/// numr owns the FFT; boostr does not reimplement it. `n_fft` need not be a
/// power of two — numr's CPU FFT falls back to Bluestein.
///
/// The error paths (shape/dtype/size validation) are unreachable given
/// `windowed.len() == num_frames * n_fft`. They are still propagated rather
/// than swallowed: substituting an all-zero spectrum would turn an impossible
/// error into silently wrong audio features, which is far harder to diagnose
/// than a returned error.
fn power_spectra_with_client(
    device: &CpuDevice,
    client: &CpuClient,
    windowed: &[f32],
    num_frames: usize,
    n_fft: usize,
) -> Result<Vec<f32>> {
    let input = Tensor::<CpuRuntime>::from_slice(windowed, &[num_frames, n_fft], device)
        .map_err(Error::Numr)?;
    let spectrum = client
        .rfft(&input, FftNormalization::None)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;
    let bins: Vec<Complex64> = spectrum.to_vec();
    Ok(bins.iter().map(|c| c.re * c.re + c.im * c.im).collect())
}

#[cfg(test)]
fn power_spectra(windowed: &[f32], num_frames: usize, n_fft: usize) -> Result<Vec<f32>> {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    power_spectra_with_client(&device, &client, windowed, num_frames, n_fft)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectrogram_shape() {
        // 1 second of silence at 16kHz
        let samples = vec![0.0f32; 16000];
        let result = compute_mel_spectrogram(&samples, 128, 16000).expect("mel");
        let num_frames = (16000 - 400) / 160 + 1; // 98
        assert_eq!(result.len(), 128 * num_frames);
    }

    #[test]
    fn test_spectrogram_short_audio() {
        // Too short for even one frame
        let samples = vec![0.0f32; 100];
        let result = compute_mel_spectrogram(&samples, 80, 16000).expect("mel");
        assert!(result.is_empty());
    }

    // --- Framing ----------------------------------------------------------------

    #[test]
    fn whisper_options_always_produce_3000_frames() {
        let opts = MelOptions::whisper(80, 16000);
        // Half a second of silence: pad-to-30s then centered framing.
        let half_second = vec![0.0f32; 8000];
        let short = compute_mel_spectrogram_with(&half_second, 16000, &opts).expect("mel");
        assert_eq!(short.len(), 80 * 3000);
        // Longer than 30 s: truncated to the same length.
        let over_thirty = vec![0.0f32; 500_000];
        let long = compute_mel_spectrogram_with(&over_thirty, 16000, &opts).expect("mel");
        assert_eq!(long.len(), 80 * 3000);
    }

    #[test]
    fn whisper_log_floor_is_eight_below_the_global_max() {
        // A tone in the first half, silence in the second. The silent frames must
        // sit at the global floor, which is (max - 8 + 4) / 4 in output units —
        // a per-frame max would instead lift them back to the tone's level.
        let mut samples = vec![0.0f32; 16000 * 30];
        for (i, s) in samples.iter_mut().take(16000).enumerate() {
            *s = (2.0 * PI * 440.0 * i as f32 / 16000.0).sin();
        }
        let opts = MelOptions::whisper(80, 16000);
        let mel = compute_mel_spectrogram_with(&samples, 16000, &opts).expect("mel");
        let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            (max - min - 2.0).abs() < 1e-4,
            "span should be exactly 8 log10 units / 4 = 2.0, got {}",
            max - min
        );
    }

    #[test]
    fn rejects_win_length_longer_than_n_fft() {
        let mut opts = MelOptions::new(80);
        opts.win_length = 512;
        assert!(compute_mel_spectrogram_with(&[0.0f32; 4000], 16000, &opts).is_err());
    }

    #[test]
    fn rejects_zero_sized_parameters() {
        let mut opts = MelOptions::new(80);
        opts.hop_length = 0;
        assert!(compute_mel_spectrogram_with(&[0.0f32; 4000], 16000, &opts).is_err());

        let zero_bins = MelOptions::new(0);
        assert!(compute_mel_spectrogram_with(&[0.0f32; 4000], 16000, &zero_bins).is_err());
    }

    // --- power_spectra ----------------------------------------------------------

    // Ported from the deleted `fft.rs` (which hand-rolled a radix-2 FFT):
    // known-signal power spectrum checks against `power_spectra`, numr's
    // batched `rfft` now doing the work. Dropped `rejects_non_power_of_two`
    // — it asserted the radix-2 implementation's own panic message, which no
    // longer exists now that numr's fallible `rfft` is behind it.

    fn naive_dft_power(x: &[f32]) -> Vec<f32> {
        let n = x.len();
        let bins = n / 2 + 1;
        let mut out = Vec::with_capacity(bins);
        for k in 0..bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for (i, &v) in x.iter().enumerate() {
                let angle = -2.0 * PI * k as f32 * i as f32 / n as f32;
                re += v * angle.cos();
                im += v * angle.sin();
            }
            out.push(re * re + im * im);
        }
        out
    }

    #[test]
    fn power_spectra_dc_signal() {
        let x = vec![1.0f32; 8];
        let p = power_spectra(&x, 1, 8).expect("rfft");
        // All energy in bin 0: |sum|^2 = 64
        assert!((p[0] - 64.0).abs() < 1e-3);
        for v in &p[1..] {
            assert!(v.abs() < 1e-3);
        }
    }

    #[test]
    fn power_spectra_matches_naive_dft_small() {
        // Arbitrary waveform, size 16 (power of 2).
        let x: Vec<f32> = (0..16)
            .map(|i| (0.3 * i as f32).sin() + 0.5 * (0.7 * i as f32).cos())
            .collect();
        let fft = power_spectra(&x, 1, 16).expect("rfft");
        let dft = naive_dft_power(&x);
        assert_eq!(fft.len(), dft.len());
        for (a, b) in fft.iter().zip(dft.iter()) {
            assert!((a - b).abs() < 1e-3, "fft {a} != dft {b}");
        }
    }

    #[test]
    fn power_spectra_matches_naive_dft_512() {
        let x: Vec<f32> = (0..512)
            .map(|i| (0.01 * i as f32).sin() + 0.3 * ((0.05 * i as f32).cos()))
            .collect();
        let fft = power_spectra(&x, 1, 512).expect("rfft");
        let dft = naive_dft_power(&x);
        assert_eq!(fft.len(), 257);
        // Relative tolerance per-bin since absolute magnitudes vary.
        // Widened from the radix-2 test's 1e-3 to 1e-2: numr's rfft
        // accumulates 512-point sums in a different order (and via F32
        // Complex64 intermediates) than this naive O(n^2) DFT reference,
        // so per-bin drift is legitimately larger while still tiny.
        for (a, b) in fft.iter().zip(dft.iter()) {
            let denom = b.abs().max(1.0);
            assert!((a - b).abs() / denom < 1e-2, "fft {a} vs dft {b}");
        }
    }

    #[test]
    fn power_spectra_matches_naive_dft_at_n_fft_400() {
        // Non-power-of-two: numr routes this through Bluestein. Whisper's exact
        // FFT size, so this pins the path the parity test depends on.
        let x: Vec<f32> = (0..400)
            .map(|i| (0.02 * i as f32).sin() + 0.4 * ((0.11 * i as f32).cos()))
            .collect();
        let fft = power_spectra(&x, 1, 400).expect("rfft");
        let dft = naive_dft_power(&x);
        assert_eq!(fft.len(), 201);
        for (a, b) in fft.iter().zip(dft.iter()) {
            let denom = b.abs().max(1.0);
            assert!((a - b).abs() / denom < 1e-2, "fft {a} vs dft {b}");
        }
    }

    #[test]
    fn mel_frontend_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MelFrontend>();
    }

    #[test]
    fn rejects_non_finite_fmin_and_fmax() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut opts = MelOptions::new(80);
            opts.fmin = bad;
            assert!(
                MelFrontend::new(16000, opts.clone()).is_err(),
                "fmin={bad} must be rejected"
            );
            assert!(compute_mel_spectrogram_with(&[0.0f32; 800], 16000, &opts).is_err());

            let mut opts_max = MelOptions::new(80);
            opts_max.fmax = Some(bad);
            assert!(
                MelFrontend::new(16000, opts_max.clone()).is_err(),
                "fmax={bad} must be rejected"
            );
            assert!(compute_mel_spectrogram_with(&[0.0f32; 800], 16000, &opts_max).is_err());
        }
    }

    #[test]
    fn cache_key_canonicalizes_negative_zero() {
        let mut a = MelOptions::new(80);
        a.fmin = 0.0f32;
        let mut b = MelOptions::new(80);
        b.fmin = -0.0f32;
        assert_eq!(
            MelCacheKey::from_opts(16000, &a),
            MelCacheKey::from_opts(16000, &b)
        );
    }

    #[test]
    fn reflect_pad_1d_matches_pytorch_semantics_and_boundaries() {
        // signal.len() == pad must error; signal.len() == pad + 1 must succeed.
        assert!(reflect_pad_1d(&[1.0, 2.0], 2).is_err());
        assert_eq!(
            reflect_pad_1d(&[1.0, 2.0, 3.0], 2).expect("pad + 1"),
            vec![3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]
        );
        assert_eq!(
            reflect_pad_1d(&[10.0, 20.0, 30.0, 40.0], 2).expect("even pad"),
            vec![30.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0, 20.0]
        );
    }

    #[test]
    fn centered_odd_n_fft_and_boundary_lengths() {
        // Odd n_fft = 25 -> pad = 12.
        let mut opts = MelOptions::new(16);
        opts.n_fft = 25;
        opts.win_length = 25;
        opts.hop_length = 10;
        opts.center = true;

        let frontend = MelFrontend::new(16000, opts).expect("valid odd n_fft");
        // signal.len() == pad (12) -> rejected.
        assert!(frontend.compute(&[0.1f32; 12]).is_err());
        // signal.len() == pad + 1 (13) -> padded len = 37, frames = (37-25)/10 + 1 - 1 = 1.
        let mel = frontend.compute(&[0.1f32; 13]).expect("pad + 1 succeeds");
        assert_eq!(mel.len(), 16);
    }

    #[test]
    fn sparse_filterbank_matches_dense_bit_for_bit() {
        use super::super::filterbank::mel_filterbank;

        let opts = MelOptions::whisper(80, 16000);
        let frontend = MelFrontend::new(16000, opts.clone()).expect("frontend");
        let samples: Vec<f32> = (0..16000)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.5 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 1760.0 * t).cos()
            })
            .collect();

        let sparse_mel = frontend.compute(&samples).expect("sparse mel");

        // Recompute mel projection with dense mel_filterbank to confirm bit-exact parity.
        let mut fixed = vec![0.0f32; 30 * 16000];
        fixed[..samples.len()].copy_from_slice(&samples);
        let signal = reflect_pad_1d(&fixed, opts.n_fft / 2).expect("reflect");
        let num_frames = (signal.len() - opts.n_fft) / opts.hop_length;
        let num_fft_bins = opts.n_fft / 2 + 1;
        let mut windowed = vec![0.0f32; num_frames * opts.n_fft];
        for (frame_idx, buf) in windowed.chunks_mut(opts.n_fft).enumerate() {
            let start = frame_idx * opts.hop_length;
            for n in 0..opts.win_length {
                buf[n] = signal[start + n] * frontend.hann[n];
            }
        }
        let power = power_spectra(&windowed, num_frames, opts.n_fft).expect("power");
        let dense_fb = mel_filterbank(
            opts.num_mel_bins,
            opts.n_fft,
            16000.0,
            opts.fmin as f64,
            8000.0,
            opts.mel_scale,
            opts.normalize,
        );
        let mut dense_mel = vec![0.0f32; opts.num_mel_bins * num_frames];
        for (frame_idx, frame_power) in power.chunks(num_fft_bins).take(num_frames).enumerate() {
            for m in 0..opts.num_mel_bins {
                let mut energy = 0.0f64;
                for k in 0..num_fft_bins {
                    energy += dense_fb[m * num_fft_bins + k] * frame_power[k] as f64;
                }
                dense_mel[m * num_frames + frame_idx] = energy.max(1e-10f64).log10() as f32;
            }
        }
        let global_max = dense_mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let clamp_floor = global_max - 8.0;
        for v in dense_mel.iter_mut() {
            *v = (v.max(clamp_floor) + 4.0) / 4.0;
        }

        assert_eq!(sparse_mel.len(), dense_mel.len());
        for (idx, (&a, &b)) in sparse_mel.iter().zip(dense_mel.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit mismatch at index {idx}: sparse={a} vs dense={b}"
            );
        }
    }
}
