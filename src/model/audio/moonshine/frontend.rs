//! 50 Hz raw-audio streaming frontend for Moonshine v2 Streaming.
//!
//! Pipeline:
//! 1. Frame raw waveform `[B, T_samples]` into `[B, n_frames, frame_len]`.
//! 2. Per-frame CMVN: `(x - mean) * rsqrt(mean((x - mean)^2) + eps)`.
//! 3. Learnable compression: `asinh(exp(log_k) * x)`.
//! 4. Linear projection (no bias): `silu(x @ W^T)`.
//! 5. Two causal stride-2 Conv1d layers (`kernel = 5`, `left_pad = 4`):
//!    `conv2(silu(conv1(x)))` -> `[B, T_50hz, hidden_size]`.
//!
//! All math executes via `numr` tensor ops for any `R: Runtime<DType = DType>`
//! and floating-point `DType`, with no host readbacks in the forward pass.

use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, MatmulOps, PaddingMode, ReduceOps, ScalarOps, ShapeOps,
    UnaryOps,
};
use numr::runtime::{Device, Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::DEFAULT_CMVN_EPS;
use crate::nn::Conv1d;

/// Kernel size for both causal stride-2 frontend convolutions.
pub const CONV_KERNEL_SIZE: usize = 5;
/// Stride for both causal frontend convolutions (total 4x downsampling).
pub const CONV_STRIDE: usize = 2;
/// Left causal padding for a kernel of size 5 (`kernel_size - 1`).
pub const CONV_LEFT_PAD: usize = CONV_KERNEL_SIZE - 1;

/// Streaming overlap state for [`MoonshineFrontend`].
///
/// Carrying this state across [`MoonshineFrontend::push_audio`] calls yields
/// outputs matching a single-shot [`MoonshineFrontend::forward`] call for any
/// sequence of chunk sizes.
pub struct FrontendCache<R: Runtime<DType = DType>> {
    audio_rem: Option<Tensor<R>>,
    conv1_buf: Tensor<R>,
    conv2_buf: Tensor<R>,
    batch: usize,
}

impl<R: Runtime<DType = DType>> FrontendCache<R> {
    /// Allocate zero-initialized causal overlap buffers for `batch`.
    pub fn new(batch: usize, hidden_size: usize, dtype: DType, device: &R::Device) -> Result<Self> {
        let conv1_buf = Tensor::<R>::zeros(&[batch, hidden_size, CONV_LEFT_PAD], dtype, device)
            .map_err(Error::Numr)?;
        let conv2_buf = Tensor::<R>::zeros(&[batch, hidden_size * 2, CONV_LEFT_PAD], dtype, device)
            .map_err(Error::Numr)?;
        Ok(Self {
            audio_rem: None,
            conv1_buf,
            conv2_buf,
            batch,
        })
    }

    /// Batch size this cache was allocated for.
    pub fn batch(&self) -> usize {
        self.batch
    }
}

/// Loaded tensors for [`MoonshineFrontend`].
pub struct MoonshineFrontendWeights<R: Runtime<DType = DType>> {
    pub log_k: Tensor<R>,
    pub linear_weight: Tensor<R>,
    pub conv1_weight: Tensor<R>,
    pub conv1_bias: Tensor<R>,
    pub conv2_weight: Tensor<R>,
    pub conv2_bias: Tensor<R>,
}

/// Moonshine v2 Streaming 50 Hz raw-audio frontend (`model.encoder.embedder`).
pub struct MoonshineFrontend<R: Runtime<DType = DType>> {
    log_k: Tensor<R>,
    linear_weight_t: Tensor<R>,
    conv1: Conv1d<R>,
    conv2: Conv1d<R>,
    frame_len: usize,
    hidden_size: usize,
    cmvn_eps: f64,
}

impl<R: Runtime<DType = DType>> MoonshineFrontend<R> {
    /// Construct a frontend from loaded tensors, checking required shapes.
    pub fn new(
        weights: MoonshineFrontendWeights<R>,
        frame_len: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        Self::with_eps(weights, frame_len, hidden_size, DEFAULT_CMVN_EPS)
    }

    /// Construct a frontend with an explicit CMVN epsilon.
    pub fn with_eps(
        weights: MoonshineFrontendWeights<R>,
        frame_len: usize,
        hidden_size: usize,
        cmvn_eps: f64,
    ) -> Result<Self> {
        let MoonshineFrontendWeights {
            log_k,
            linear_weight,
            conv1_weight,
            conv1_bias,
            conv2_weight,
            conv2_bias,
        } = weights;
        if frame_len == 0 {
            return Err(Error::InvalidArgument {
                arg: "frame_len",
                reason: "frame_len must be greater than zero".into(),
            });
        }
        if hidden_size == 0 {
            return Err(Error::InvalidArgument {
                arg: "hidden_size",
                reason: "hidden_size must be greater than zero".into(),
            });
        }
        if !cmvn_eps.is_finite() || cmvn_eps < 0.0 {
            return Err(Error::InvalidArgument {
                arg: "cmvn_eps",
                reason: format!("cmvn_eps must be finite and non-negative, got {cmvn_eps}"),
            });
        }
        let log_k_shape = log_k.shape();
        if !log_k_shape.is_empty() && log_k_shape != [1] {
            return Err(Error::ModelError {
                reason: format!(
                    "shape mismatch for 'comp.log_k': expected [] or [1], got {log_k_shape:?}"
                ),
            });
        }
        let mid_channels = hidden_size * 2;
        check_shape(
            "linear.weight",
            linear_weight.shape(),
            &[hidden_size, frame_len],
        )?;
        check_shape(
            "conv1.weight",
            conv1_weight.shape(),
            &[mid_channels, hidden_size, CONV_KERNEL_SIZE],
        )?;
        check_shape("conv1.bias", conv1_bias.shape(), &[mid_channels])?;
        check_shape(
            "conv2.weight",
            conv2_weight.shape(),
            &[hidden_size, mid_channels, CONV_KERNEL_SIZE],
        )?;
        check_shape("conv2.bias", conv2_bias.shape(), &[hidden_size])?;

        let expected_dtype = linear_weight.dtype();
        if !expected_dtype.is_float() {
            return Err(Error::InvalidArgument {
                arg: "weights",
                reason: format!(
                    "expected floating-point weights, got {expected_dtype:?} for 'linear.weight'"
                ),
            });
        }
        let expected_device = linear_weight.device();
        for (name, tensor) in [
            ("comp.log_k", &log_k),
            ("conv1.weight", &conv1_weight),
            ("conv1.bias", &conv1_bias),
            ("conv2.weight", &conv2_weight),
            ("conv2.bias", &conv2_bias),
        ] {
            if tensor.dtype() != expected_dtype {
                return Err(Error::InvalidArgument {
                    arg: "weights",
                    reason: format!(
                        "dtype mismatch for '{name}': expected {expected_dtype:?}, got {:?}",
                        tensor.dtype()
                    ),
                });
            }
            if !tensor.device().is_same(expected_device) {
                return Err(Error::InvalidArgument {
                    arg: "weights",
                    reason: format!(
                        "device mismatch for '{name}': expected {}, got {}",
                        expected_device.name(),
                        tensor.device().name()
                    ),
                });
            }
        }

        let linear_weight_t = linear_weight
            .transpose(0, 1)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        Ok(Self {
            log_k,
            linear_weight_t,
            conv1: Conv1d::new(
                conv1_weight,
                Some(conv1_bias),
                CONV_STRIDE,
                PaddingMode::Valid,
                1,
                1,
                false,
            ),
            conv2: Conv1d::new(
                conv2_weight,
                Some(conv2_bias),
                CONV_STRIDE,
                PaddingMode::Valid,
                1,
                1,
                false,
            ),
            frame_len,
            hidden_size,
            cmvn_eps,
        })
    }

    /// Input frame length in raw audio samples.
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// Output hidden dimension.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Parameter dtype of the loaded frontend weights.
    pub fn dtype(&self) -> DType {
        self.linear_weight_t.dtype()
    }

    /// Device holding the loaded frontend weights.
    pub fn device(&self) -> &R::Device {
        self.linear_weight_t.device()
    }

    /// Allocate a fresh [`FrontendCache`] matching this frontend's dtype and device.
    pub fn new_cache(&self, batch: usize) -> Result<FrontendCache<R>> {
        FrontendCache::new(batch, self.hidden_size, self.dtype(), self.device())
    }

    /// Run batch feature extraction on raw audio `[B, T_samples]`.
    ///
    /// Returns `[B, T_50hz, hidden_size]`, or `None` if fewer than one full
    /// frame of audio is supplied.
    pub fn forward<C>(&self, client: &C, audio: &Tensor<R>) -> Result<Option<Tensor<R>>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + ConvOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        if audio.shape().len() != 2 {
            return Err(Error::InvalidArgument {
                arg: "audio",
                reason: format!("expected [batch, samples], got {:?}", audio.shape()),
            });
        }
        let mut cache = self.new_cache(audio.shape()[0])?;
        self.push_audio(client, audio, &mut cache)
    }

    /// Push a chunk of raw audio `[B, chunk_samples]` through the streaming frontend.
    ///
    /// Updates `cache` in place and returns `Some([B, T_50hz, hidden_size])`
    /// whenever one or more 50 Hz output frames are ready, or `None` while
    /// accumulating partial frames or convolution context.
    pub fn push_audio<C>(
        &self,
        client: &C,
        audio: &Tensor<R>,
        cache: &mut FrontendCache<R>,
    ) -> Result<Option<Tensor<R>>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + ConvOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        let shape = audio.shape();
        if shape.len() != 2 {
            return Err(Error::InvalidArgument {
                arg: "audio",
                reason: format!("expected [batch, samples], got {shape:?}"),
            });
        }
        let (batch, chunk_len) = (shape[0], shape[1]);
        if batch != cache.batch {
            return Err(Error::InvalidArgument {
                arg: "audio",
                reason: format!("batch mismatch: expected {}, got {batch}", cache.batch),
            });
        }
        if audio.dtype() != self.dtype() {
            return Err(Error::InvalidArgument {
                arg: "audio",
                reason: format!(
                    "dtype mismatch: expected {:?}, got {:?}",
                    self.dtype(),
                    audio.dtype()
                ),
            });
        }
        if chunk_len == 0 && cache.audio_rem.is_none() {
            return Ok(None);
        }

        // 1. Frame raw waveform with carried remainder.
        let combined = match cache.audio_rem.take() {
            Some(rem) if chunk_len > 0 => client.cat(&[&rem, audio], 1).map_err(Error::Numr)?,
            Some(rem) => rem,
            None => audio.contiguous().map_err(Error::Numr)?,
        };
        let total_samples = combined.shape()[1];
        let n_frames = total_samples / self.frame_len;
        let consumed = n_frames * self.frame_len;
        if consumed < total_samples {
            let tail = combined
                .narrow(1, consumed, total_samples - consumed)
                .map_err(Error::Numr)?
                .contiguous()
                .map_err(Error::Numr)?;
            cache.audio_rem = Some(tail);
        }
        if n_frames == 0 {
            return Ok(None);
        }

        let frames = combined
            .narrow(1, 0, consumed)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?
            .reshape(&[batch, n_frames, self.frame_len])
            .map_err(Error::Numr)?;

        // 2. Per-frame CMVN: centered * rsqrt(mean(centered^2) + eps).
        let mean = client.mean(&frames, &[2], true).map_err(Error::Numr)?;
        let centered = client.sub(&frames, &mean).map_err(Error::Numr)?;
        let sq = client.mul(&centered, &centered).map_err(Error::Numr)?;
        let var = client.mean(&sq, &[2], true).map_err(Error::Numr)?;
        let var_eps = client
            .add_scalar(&var, self.cmvn_eps)
            .map_err(Error::Numr)?;
        let inv_rms = client.rsqrt(&var_eps).map_err(Error::Numr)?;
        let normed = client.mul(&centered, &inv_rms).map_err(Error::Numr)?;

        // 3. Learnable asinh compression: asinh(exp(log_k) * normed).
        let k_raw = client.exp(&self.log_k).map_err(Error::Numr)?;
        let k = if k_raw.shape().is_empty() {
            k_raw.reshape(&[1]).map_err(Error::Numr)?
        } else {
            k_raw
        };
        let scaled = client.mul(&normed, &k).map_err(Error::Numr)?;
        let compressed = client.asinh(&scaled).map_err(Error::Numr)?;

        // 4. Linear projection (no bias) + SiLU -> [B, H, n_frames].
        let flat = compressed
            .reshape(&[batch * n_frames, self.frame_len])
            .map_err(Error::Numr)?;
        let proj = client
            .matmul(&flat, &self.linear_weight_t)
            .map_err(Error::Numr)?;
        let activated = client.silu(&proj).map_err(Error::Numr)?;
        let x = activated
            .reshape(&[batch, n_frames, self.hidden_size])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;

        // 5. Causal stride-2 conv1 -> silu -> causal stride-2 conv2.
        let Some(c1_out) = causal_stride_conv1d(client, &self.conv1, &x, &mut cache.conv1_buf)?
        else {
            return Ok(None);
        };
        let c1_act = client.silu(&c1_out).map_err(Error::Numr)?;
        let Some(c2_out) =
            causal_stride_conv1d(client, &self.conv2, &c1_act, &mut cache.conv2_buf)?
        else {
            return Ok(None);
        };

        // 6. Transpose [B, H, T_50hz] -> [B, T_50hz, H].
        let out = c2_out
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()
            .map_err(Error::Numr)?;
        Ok(Some(out))
    }
}

/// Causal stride-2 `Conv1d` (`kernel = 5`, `PaddingMode::Valid`) with exact
/// unconsumed-tail caching for arbitrary chunk sizes.
fn causal_stride_conv1d<R, C>(
    client: &C,
    conv: &Conv1d<R>,
    x: &Tensor<R>,
    buf: &mut Tensor<R>,
) -> Result<Option<Tensor<R>>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + ConvOps<R> + ShapeOps<R>,
{
    let x_len = x.shape()[2];
    if x_len == 0 {
        return Ok(None);
    }

    let input = client.cat(&[&*buf, x], 2).map_err(Error::Numr)?;
    let total = input.shape()[2];
    if total < CONV_KERNEL_SIZE {
        *buf = input;
        return Ok(None);
    }

    let out_len = (total - CONV_KERNEL_SIZE) / CONV_STRIDE + 1;
    let out = conv.forward_inference(client, &input)?;

    let next_start = out_len * CONV_STRIDE;
    let next_len = total - next_start;
    *buf = input
        .narrow(2, next_start, next_len)
        .map_err(Error::Numr)?
        .contiguous()
        .map_err(Error::Numr)?;
    Ok(Some(out))
}

fn check_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(Error::ModelError {
            reason: format!("shape mismatch for '{name}': expected {expected:?}, got {actual:?}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;
    use numr::ops::TypeConversionOps;
    use numr::runtime::cpu::CpuRuntime;

    fn build_frontend(
        device: &<CpuRuntime as Runtime>::Device,
        frame_len: usize,
        hidden_size: usize,
    ) -> MoonshineFrontend<CpuRuntime> {
        let mid = hidden_size * 2;
        let log_k = Tensor::<CpuRuntime>::from_slice(&[0.25f32], &[1], device).unwrap();
        let lin_data: Vec<f32> = (0..hidden_size * frame_len)
            .map(|i| ((i * 13) % 29) as f32 * 0.02 - 0.28)
            .collect();
        let c1_data: Vec<f32> = (0..mid * hidden_size * CONV_KERNEL_SIZE)
            .map(|i| ((i * 7) % 19) as f32 * 0.03 - 0.27)
            .collect();
        let c1_bias: Vec<f32> = (0..mid).map(|i| (i as f32) * 0.01 - 0.05).collect();
        let c2_data: Vec<f32> = (0..hidden_size * mid * CONV_KERNEL_SIZE)
            .map(|i| ((i * 11) % 23) as f32 * 0.02 - 0.22)
            .collect();
        let c2_bias: Vec<f32> = (0..hidden_size).map(|i| (i as f32) * 0.02 - 0.04).collect();

        MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k,
                linear_weight: Tensor::from_slice(&lin_data, &[hidden_size, frame_len], device)
                    .unwrap(),
                conv1_weight: Tensor::from_slice(
                    &c1_data,
                    &[mid, hidden_size, CONV_KERNEL_SIZE],
                    device,
                )
                .unwrap(),
                conv1_bias: Tensor::from_slice(&c1_bias, &[mid], device).unwrap(),
                conv2_weight: Tensor::from_slice(
                    &c2_data,
                    &[hidden_size, mid, CONV_KERNEL_SIZE],
                    device,
                )
                .unwrap(),
                conv2_bias: Tensor::from_slice(&c2_bias, &[hidden_size], device).unwrap(),
            },
            frame_len,
            hidden_size,
        )
        .unwrap()
    }

    fn make_wave(batch: usize, samples: usize) -> Vec<f32> {
        (0..batch * samples)
            .map(|i| {
                let t = i as f32;
                (t * 0.07).sin() * 0.5 + (t * 0.19).cos() * 0.25
            })
            .collect()
    }

    fn expected_conv_len(len: usize) -> usize {
        if len == 0 {
            0
        } else {
            (CONV_LEFT_PAD + len - CONV_KERNEL_SIZE) / CONV_STRIDE + 1
        }
    }

    #[test]
    fn batch_output_shape_50hz() {
        let (client, device) = cpu_setup();
        let frame_len = 80;
        let hidden = 8;
        let samples = 960; // 12 frames -> conv1: 6 -> conv2: 3
        let fe = build_frontend(&device, frame_len, hidden);
        let audio =
            Tensor::<CpuRuntime>::from_slice(&make_wave(2, samples), &[2, samples], &device)
                .unwrap();

        let out = fe.forward(&client, &audio).unwrap().unwrap();
        let n_frames = samples / frame_len;
        let t_50hz = expected_conv_len(expected_conv_len(n_frames));
        assert_eq!(out.shape(), &[2, t_50hz, hidden]);
        assert_eq!(t_50hz, 3);
    }

    #[test]
    fn streaming_matches_batch_uneven_chunks() {
        let (client, device) = cpu_setup();
        let frame_len = 80;
        let hidden = 8;
        let chunk_sizes = [130usize, 290, 540]; // sum = 960 (non-multiples of 80)
        let total: usize = chunk_sizes.iter().sum();
        let wave = make_wave(1, total);
        let fe = build_frontend(&device, frame_len, hidden);

        let full_audio = Tensor::<CpuRuntime>::from_slice(&wave, &[1, total], &device).unwrap();
        let batch_out = fe.forward(&client, &full_audio).unwrap().unwrap();

        let mut cache = fe.new_cache(1).unwrap();
        let mut chunks = Vec::new();
        let mut offset = 0;
        for sz in chunk_sizes {
            let slice = &wave[offset..offset + sz];
            offset += sz;
            let chunk = Tensor::<CpuRuntime>::from_slice(slice, &[1, sz], &device).unwrap();
            if let Some(y) = fe.push_audio(&client, &chunk, &mut cache).unwrap() {
                chunks.push(y);
            }
        }
        assert!(!chunks.is_empty());
        let refs: Vec<&Tensor<CpuRuntime>> = chunks.iter().collect();
        let streamed = client.cat(&refs, 1).unwrap();

        assert_eq!(streamed.shape(), batch_out.shape());
        let a = batch_out.to_vec::<f32>();
        let b = streamed.to_vec::<f32>();
        for (i, (va, vb)) in a.iter().zip(&b).enumerate() {
            assert!(
                (va - vb).abs() < 1e-5,
                "mismatch at idx {i}: batch={va}, stream={vb}"
            );
        }
    }

    #[test]
    fn streaming_matches_batch_odd_frame_counts() {
        let (client, device) = cpu_setup();
        let frame_len = 80;
        let hidden = 4;
        let chunk_sizes = [80usize, 80, 80, 80, 80, 80, 80]; // 7 single-frame pushes
        let total = chunk_sizes.len() * frame_len;
        let wave = make_wave(1, total);
        let fe = build_frontend(&device, frame_len, hidden);

        let full = Tensor::<CpuRuntime>::from_slice(&wave, &[1, total], &device).unwrap();
        let batch_out = fe.forward(&client, &full).unwrap().unwrap();

        let mut cache = fe.new_cache(1).unwrap();
        let mut chunks = Vec::new();
        let mut offset = 0;
        for sz in chunk_sizes {
            let chunk =
                Tensor::<CpuRuntime>::from_slice(&wave[offset..offset + sz], &[1, sz], &device)
                    .unwrap();
            offset += sz;
            if let Some(y) = fe.push_audio(&client, &chunk, &mut cache).unwrap() {
                chunks.push(y);
            }
        }
        let refs: Vec<&Tensor<CpuRuntime>> = chunks.iter().collect();
        let streamed = client.cat(&refs, 1).unwrap();

        assert_eq!(streamed.shape(), batch_out.shape());
        for (i, (va, vb)) in batch_out
            .to_vec::<f32>()
            .iter()
            .zip(streamed.to_vec::<f32>().iter())
            .enumerate()
        {
            assert!(
                (va - vb).abs() < 1e-5,
                "odd-frame mismatch at idx {i}: batch={va}, stream={vb}"
            );
        }
    }

    #[test]
    fn runs_with_f64_dtype() {
        let (client, device) = cpu_setup();
        let frame_len = 80;
        let hidden = 4;
        let mid = hidden * 2;
        let samples = 400; // 5 frames

        let log_k = client
            .cast(
                &Tensor::<CpuRuntime>::from_slice(&[0.1f32], &[1], &device).unwrap(),
                DType::F64,
            )
            .unwrap();
        let lin_w = Tensor::<CpuRuntime>::from_slice(
            &vec![0.01f64; hidden * frame_len],
            &[hidden, frame_len],
            &device,
        )
        .unwrap();
        let c1_w = Tensor::<CpuRuntime>::from_slice(
            &vec![0.01f64; mid * hidden * CONV_KERNEL_SIZE],
            &[mid, hidden, CONV_KERNEL_SIZE],
            &device,
        )
        .unwrap();
        let c1_b = Tensor::<CpuRuntime>::zeros(&[mid], DType::F64, &device).unwrap();
        let c2_w = Tensor::<CpuRuntime>::from_slice(
            &vec![0.01f64; hidden * mid * CONV_KERNEL_SIZE],
            &[hidden, mid, CONV_KERNEL_SIZE],
            &device,
        )
        .unwrap();
        let c2_b = Tensor::<CpuRuntime>::zeros(&[hidden], DType::F64, &device).unwrap();

        let fe = MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k,
                linear_weight: lin_w,
                conv1_weight: c1_w,
                conv1_bias: c1_b,
                conv2_weight: c2_w,
                conv2_bias: c2_b,
            },
            frame_len,
            hidden,
        )
        .unwrap();
        assert_eq!(fe.dtype(), DType::F64);

        let wave_f64: Vec<f64> = make_wave(1, samples).into_iter().map(f64::from).collect();
        let audio = Tensor::<CpuRuntime>::from_slice(&wave_f64, &[1, samples], &device).unwrap();
        let out = fe.forward(&client, &audio).unwrap().unwrap();
        assert_eq!(out.dtype(), DType::F64);
        assert_eq!(out.shape()[0], 1);
        assert_eq!(out.shape()[2], hidden);
    }

    #[test]
    fn zero_length_chunk_returns_none() {
        let (client, device) = cpu_setup();
        let fe = build_frontend(&device, 80, 4);
        let mut cache = fe.new_cache(1).unwrap();
        let empty = Tensor::<CpuRuntime>::zeros(&[1, 0], DType::F32, &device).unwrap();
        assert!(
            fe.push_audio(&client, &empty, &mut cache)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn sub_frame_chunks_accumulate_to_match_batch() {
        let (client, device) = cpu_setup();
        let frame_len = 80;
        let hidden = 4;
        let chunk_sizes = [
            30usize, 25, 25, 0, 50, 30, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        ];
        let total: usize = chunk_sizes.iter().sum(); // 560 = 7 frames
        let wave = make_wave(1, total);
        let fe = build_frontend(&device, frame_len, hidden);

        let full = Tensor::<CpuRuntime>::from_slice(&wave, &[1, total], &device).unwrap();
        let batch_out = fe.forward(&client, &full).unwrap().unwrap();

        let mut cache = fe.new_cache(1).unwrap();
        let mut chunks = Vec::new();
        let mut offset = 0;
        for sz in chunk_sizes {
            let chunk = if sz == 0 {
                Tensor::<CpuRuntime>::zeros(&[1, 0], DType::F32, &device).unwrap()
            } else {
                Tensor::<CpuRuntime>::from_slice(&wave[offset..offset + sz], &[1, sz], &device)
                    .unwrap()
            };
            offset += sz;
            if let Some(y) = fe.push_audio(&client, &chunk, &mut cache).unwrap() {
                chunks.push(y);
            }
        }
        assert!(!chunks.is_empty());
        let refs: Vec<&Tensor<CpuRuntime>> = chunks.iter().collect();
        let streamed = client.cat(&refs, 1).unwrap();
        assert_eq!(streamed.shape(), batch_out.shape());
        for (i, (va, vb)) in batch_out
            .to_vec::<f32>()
            .iter()
            .zip(streamed.to_vec::<f32>().iter())
            .enumerate()
        {
            assert!(
                (va - vb).abs() < 1e-5,
                "sub-frame mismatch at idx {i}: batch={va}, stream={vb}"
            );
        }
    }

    #[test]
    fn batch_size_mismatch_returns_err() {
        let (client, device) = cpu_setup();
        let fe = build_frontend(&device, 80, 4);
        let mut cache = fe.new_cache(2).unwrap();
        let audio = Tensor::<CpuRuntime>::zeros(&[1, 160], DType::F32, &device).unwrap();
        assert!(fe.push_audio(&client, &audio, &mut cache).is_err());
    }

    #[test]
    fn dtype_mismatch_returns_err() {
        let (client, device) = cpu_setup();
        let fe = build_frontend(&device, 80, 4);
        let mut cache = fe.new_cache(1).unwrap();
        let audio = Tensor::<CpuRuntime>::zeros(&[1, 160], DType::F64, &device).unwrap();
        assert!(fe.push_audio(&client, &audio, &mut cache).is_err());
    }
}
