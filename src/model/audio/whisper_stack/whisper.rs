//! Whisper audio encoder: Conv1d stem + transformer encoder layers.
//!
//! Implements the encoder portion of OpenAI's Whisper model, which transforms
//! log-mel spectrograms into a sequence of hidden representations.

use crate::error::{Error, Result};
use crate::model::config::AudioConfig;
use crate::nn::VarBuilder;
use crate::nn::conv1d::Conv1d;
use crate::nn::layernorm::LayerNorm;
use crate::nn::linear::MaybeQuantLinear;
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use numr::autograd::Var;
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, MatmulOps, NormalizationOps, ReduceOps, ScalarOps, ShapeOps,
    TensorOps, TypeConversionOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// A single Whisper encoder transformer layer.
///
/// Standard transformer encoder with bidirectional (non-causal) self-attention.
pub struct WhisperEncoderLayer<R: Runtime> {
    ln1: LayerNorm<R>,
    q_proj: MaybeQuantLinear<R>,
    k_proj: MaybeQuantLinear<R>,
    v_proj: MaybeQuantLinear<R>,
    out_proj: MaybeQuantLinear<R>,
    ln2: LayerNorm<R>,
    fc1: MaybeQuantLinear<R>,
    fc2: MaybeQuantLinear<R>,
    num_heads: usize,
    head_dim: usize,
}

impl<R: Runtime<DType = DType>> WhisperEncoderLayer<R> {
    /// Load a single encoder layer from a VarBuilder scoped to this layer's prefix.
    pub fn from_varbuilder(
        vb: &mut VarBuilder<'_, R>,
        hidden_size: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let head_dim = hidden_size / num_heads;

        let mut self_attn = vb.pp("self_attn");

        let q_proj = self_attn.take_maybe_quant_linear("q_proj.weight", Some("q_proj.bias"))?;
        let k_proj = self_attn.take_maybe_quant_linear("k_proj.weight", Some("k_proj.bias"))?;
        let v_proj = self_attn.take_maybe_quant_linear("v_proj.weight", Some("v_proj.bias"))?;
        let out_proj =
            self_attn.take_maybe_quant_linear("out_proj.weight", Some("out_proj.bias"))?;

        drop(self_attn);

        let mut ln1_vb = vb.pp("self_attn_layer_norm");
        let ln1_w = ln1_vb.take_tensor("weight")?;
        let ln1_b = ln1_vb.take_tensor("bias")?;
        let ln1 = LayerNorm::new(ln1_w, ln1_b, 1e-5, false);
        drop(ln1_vb);

        let mut fc_vb = vb.pp("fc1");
        let fc1 = fc_vb.take_maybe_quant_linear("weight", Some("bias"))?;
        drop(fc_vb);

        let mut fc2_vb = vb.pp("fc2");
        let fc2 = fc2_vb.take_maybe_quant_linear("weight", Some("bias"))?;
        drop(fc2_vb);

        let mut ln2_vb = vb.pp("final_layer_norm");
        let ln2_w = ln2_vb.take_tensor("weight")?;
        let ln2_b = ln2_vb.take_tensor("bias")?;
        let ln2 = LayerNorm::new(ln2_w, ln2_b, 1e-5, false);

        Ok(Self {
            ln1,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            ln2,
            fc1,
            fc2,
            num_heads,
            head_dim,
        })
    }

    /// Forward pass (inference, no autograd).
    ///
    /// Input/output: `[B, seq_len, hidden]`
    /// Uses bidirectional attention (no causal mask).
    pub fn forward_inference<C>(&self, client: &C, x: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R>,
    {
        let shape = x.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let hidden = shape[2];

        // Pre-norm
        let x_var = Var::new(x.clone(), false);
        let normed = self.ln1.forward(client, &x_var)?;
        let normed_t = normed.tensor().clone();

        // Q, K, V projections
        let normed_var = Var::new(normed_t.clone(), false);
        let q = self.q_proj.forward(client, &normed_var)?;
        let k = self.k_proj.forward(client, &normed_var)?;
        let v = self.v_proj.forward(client, &normed_var)?;

        // Reshape to [B, num_heads, seq_len, head_dim]
        let q = q
            .tensor()
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()?;
        let k = k
            .tensor()
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()?;
        let v = v
            .tensor()
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(Error::Numr)?
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()?;

        // Attention: softmax(Q @ K^T / sqrt(d)) @ V. K^T stays a view so the
        // matmul reads K transposed without a copy.
        let k_t = k.transpose(2, 3).map_err(Error::Numr)?;
        let scale = (self.head_dim as f32).sqrt();
        let scores = client.matmul(&q, &k_t).map_err(Error::Numr)?;
        let scores = client
            .div_scalar(&scores, scale as f64)
            .map_err(Error::Numr)?;
        // Bidirectional: no causal mask
        let attn_weights = client.softmax(&scores, -1).map_err(Error::Numr)?;
        let attn_out = client.matmul(&attn_weights, &v).map_err(Error::Numr)?;

        // Reshape back to [B, seq_len, hidden]
        let attn_out = attn_out
            .transpose(1, 2)
            .map_err(Error::Numr)?
            .contiguous()?
            .reshape(&[batch, seq_len, hidden])
            .map_err(Error::Numr)?;

        // Project out
        let attn_out_var = Var::new(attn_out, false);
        let projected = self.out_proj.forward(client, &attn_out_var)?;

        // Residual
        let after_attn = client.add(x, projected.tensor()).map_err(Error::Numr)?;

        // FFN with pre-norm
        let after_attn_var = Var::new(after_attn.clone(), false);
        let normed2 = self.ln2.forward(client, &after_attn_var)?;
        let normed2_var = Var::new(normed2.tensor().clone(), false);

        let fc1_out = self.fc1.forward(client, &normed2_var)?;
        let activated = client.gelu_erf(fc1_out.tensor()).map_err(Error::Numr)?;
        let activated_var = Var::new(activated, false);
        let fc2_out = self.fc2.forward(client, &activated_var)?;

        // Residual
        client
            .add(&after_attn, fc2_out.tensor())
            .map_err(Error::Numr)
    }
}

/// Whisper audio encoder.
///
/// Architecture:
/// 1. Two Conv1d layers (stem) to downsample mel spectrogram
/// 2. Learned positional embedding
/// 3. Stack of transformer encoder layers (bidirectional attention)
/// 4. Final layer norm
pub struct WhisperEncoder<R: Runtime> {
    conv1: Conv1d<R>,
    conv2: Conv1d<R>,
    position_embedding: Var<R>,
    layers: Vec<WhisperEncoderLayer<R>>,
    ln_post: LayerNorm<R>,
}

impl<R: Runtime<DType = DType>> WhisperEncoder<R> {
    /// Weight dtype of the encoder stem.
    pub fn dtype(&self) -> DType {
        self.conv1.weight().tensor().dtype()
    }

    /// Load from a VarBuilder and AudioConfig.
    pub fn from_varbuilder(vb: &mut VarBuilder<'_, R>, config: &AudioConfig) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let hidden = config.hidden_size;
        // Conv stem (dequantize if stored quantized in GGUF; preserve dense dtype otherwise).
        let mut conv1_vb = vb.pp("conv1");
        let conv1_w = conv1_vb.take_tensor_dequant("weight", DType::F32)?;
        let conv1_b = conv1_vb
            .take_tensor_optional("bias")?
            .map(|b| normalize_conv_bias(b, hidden, &conv1_vb.full_name("bias")))
            .transpose()?;
        drop(conv1_vb);
        let conv1 = Conv1d::new(
            conv1_w,
            conv1_b,
            1,                                    // stride=1
            numr::ops::PaddingMode::conv1d(1, 1), // padding=1
            1,                                    // dilation=1
            1,                                    // groups=1
            false,
        );

        let mut conv2_vb = vb.pp("conv2");
        let conv2_w = conv2_vb.take_tensor_dequant("weight", DType::F32)?;
        let conv2_b = conv2_vb
            .take_tensor_optional("bias")?
            .map(|b| normalize_conv_bias(b, hidden, &conv2_vb.full_name("bias")))
            .transpose()?;
        drop(conv2_vb);
        let conv2 = Conv1d::new(
            conv2_w,
            conv2_b,
            2,                                    // stride=2 (downsample)
            numr::ops::PaddingMode::conv1d(1, 1), // padding=1
            1,                                    // dilation=1
            1,                                    // groups=1
            false,
        );

        // Learned positional embedding: [max_audio_len, hidden]
        let pos_emb = vb.take_tensor_dequant("embed_positions.weight", DType::F32)?;
        let position_embedding = Var::new(pos_emb, false);

        // Transformer layers
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let mut layer_vb = vb.pp(&format!("layers.{i}"));
            layers.push(WhisperEncoderLayer::from_varbuilder(
                &mut layer_vb,
                hidden,
                config.num_heads,
            )?);
        }

        // Final layer norm
        let mut ln_vb = vb.pp("layer_norm");
        let ln_w = ln_vb.take_tensor("weight")?;
        let ln_b = ln_vb.take_tensor("bias")?;
        let ln_post = LayerNorm::new(ln_w, ln_b, 1e-5, false);

        Ok(Self {
            conv1,
            conv2,
            position_embedding,
            layers,
            ln_post,
        })
    }

    /// Forward pass (inference only).
    ///
    /// Input: `mel` with shape `[B, num_mel_bins, audio_len]`
    /// Output: `[B, seq_len, hidden]` where `seq_len ≈ audio_len / 2`
    pub fn forward_inference<C>(&self, client: &C, mel: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        // Conv stem: [B, num_mel_bins, audio_len] -> [B, hidden, seq_len]
        let x = self.conv1.forward_inference(client, mel)?;
        let x = client.gelu_erf(&x).map_err(Error::Numr)?;
        let x = self.conv2.forward_inference(client, &x)?;
        let x = client.gelu_erf(&x).map_err(Error::Numr)?;

        // Transpose to [B, seq_len, hidden]
        let x = x.transpose(1, 2).map_err(Error::Numr)?.contiguous()?;

        let seq_len = x.shape()[1];

        // Add positional embedding (truncate if audio is shorter than max)
        let pos = self.position_embedding.tensor();
        let pos_seq_len = pos.shape()[0]; // [max_len, hidden]
        let pos_slice = if seq_len <= pos_seq_len {
            pos.narrow(0, 0, seq_len).map_err(Error::Numr)?
        } else {
            // Pad with zeros if audio exceeds max length (unusual but handle gracefully)
            pos.clone()
        };

        // Broadcast add: [B, seq_len, hidden] + [seq_len, hidden]
        let x = client.add(&x, &pos_slice).map_err(Error::Numr)?;

        // Transformer layers
        let mut hidden = x;
        for layer in &self.layers {
            hidden = layer.forward_inference(client, &hidden)?;
        }

        // Final layer norm
        let hidden_var = Var::new(hidden, false);
        let output = self.ln_post.forward(client, &hidden_var)?;

        Ok(output.tensor().clone())
    }
}

/// Normalize 1D/2D/3D Whisper conv bias (`[C]`, `[1, C]`, `[C, 1]`, or
/// `[1, C, 1]`) to 1D `[C]`.
fn normalize_conv_bias<R: Runtime>(
    bias: Tensor<R>,
    expected_channels: usize,
    name: &str,
) -> Result<Tensor<R>> {
    match bias.shape() {
        [c] if *c == expected_channels => Ok(bias),
        [1, c] | [c, 1] | [1, c, 1] if *c == expected_channels => bias
            .contiguous()?
            .reshape(&[expected_channels])
            .map_err(Error::Numr),
        other => Err(Error::ModelError {
            reason: format!(
                "{name}: expected bias shape [{expected_channels}] (or [1, {expected_channels}], [{expected_channels}, 1], [1, {expected_channels}, 1]), got {other:?}"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::VarMap;
    use crate::quant::QuantFormat;
    use crate::quant::traits::QuantizeOps;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn cpu_setup() -> (numr::runtime::cpu::CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        (client, device)
    }

    #[test]
    fn normalize_conv_bias_handles_1d_2d_3d_and_rejects_mismatch() {
        let (_client, device) = cpu_setup();
        let vals = [1.0f32, 2.0, 3.0, 4.0];

        for shape in [&[4][..], &[1, 4][..], &[4, 1][..], &[1, 4, 1][..]] {
            let t = Tensor::<CpuRuntime>::from_slice(&vals, shape, &device).unwrap();
            let norm = normalize_conv_bias(t, 4, "conv1.bias").unwrap();
            assert_eq!(norm.shape(), &[4]);
            assert_eq!(norm.to_vec::<f32>(), vals);
        }

        let bad = Tensor::<CpuRuntime>::from_slice(&[0.0f32; 8], &[2, 4], &device).unwrap();
        assert!(normalize_conv_bias(bad, 4, "conv1.bias").is_err());
    }

    #[test]
    fn encoder_loads_2d_3d_conv_biases_and_dequants_quantized_conv1_and_pos_emb() {
        let (client, device) = cpu_setup();
        let hidden = 32usize;
        let mel_bins = 32usize;
        let max_pos = 8usize;
        let cfg = AudioConfig {
            encoder_type: "whisper".to_string(),
            hidden_size: hidden,
            num_layers: 1,
            num_heads: 4,
            num_mel_bins: mel_bins,
            max_audio_len: max_pos * 2,
            projector_type: "linear".to_string(),
            vocab_size: 32,
            decoder_layers: Some(1),
            max_target_positions: 8,
            intermediate_size: Some(hidden * 2),
        };

        let mut varmap = VarMap::<CpuRuntime>::new();
        // Quantized conv1.weight [hidden, mel_bins, 3] (innermost dim 3 -> flatten? Wait: Q8_0 requires last dim % 32 == 0;
        // test with [hidden, 3, 32] or conv1 [hidden, mel_bins, 1] — use kernel=32? No, QuantTensor::quantize works on last dim % 32 == 0,
        // so test quantized conv1.weight with kernel_size=32? Wait: Conv1d supports any kernel size, and embed_positions [max_pos, 32] has last dim 32!)
        // Use Q8_0 for conv1.weight with shape [hidden, 1, 32] (actually mel_bins=1, kernel=32 -> 1*32 divisible by 32)
        // AND Q8_0 for embed_positions [max_pos, hidden=32].
        let conv1_f32 = Tensor::<CpuRuntime>::from_slice(
            &vec![0.05f32; hidden * mel_bins * 32],
            &[hidden, mel_bins, 32],
            &device,
        )
        .unwrap();
        let conv1_q = client.quantize(&conv1_f32, QuantFormat::Q8_0).unwrap();
        varmap.insert_quant("conv1.weight".into(), conv1_q);
        // 2D [1, hidden] conv1.bias
        varmap.insert(
            "conv1.bias".into(),
            Tensor::<CpuRuntime>::from_slice(&vec![0.1f32; hidden], &[1, hidden], &device).unwrap(),
        );
        // Dense conv2.weight + 3D [1, hidden, 1] conv2.bias
        varmap.insert(
            "conv2.weight".into(),
            Tensor::<CpuRuntime>::from_slice(
                &vec![0.02f32; hidden * hidden * 3],
                &[hidden, hidden, 3],
                &device,
            )
            .unwrap(),
        );
        varmap.insert(
            "conv2.bias".into(),
            Tensor::<CpuRuntime>::from_slice(&vec![-0.1f32; hidden], &[1, hidden, 1], &device)
                .unwrap(),
        );
        // Quantized embed_positions [max_pos, hidden]
        let pos_f32 = Tensor::<CpuRuntime>::from_slice(
            &vec![0.03f32; max_pos * hidden],
            &[max_pos, hidden],
            &device,
        )
        .unwrap();
        let pos_q = client.quantize(&pos_f32, QuantFormat::Q8_0).unwrap();
        varmap.insert_quant("embed_positions.weight".into(), pos_q);

        // Single encoder layer with quantized projections
        let q_mat = |rows: usize, cols: usize| {
            let t = Tensor::<CpuRuntime>::from_slice(
                &vec![0.01f32; rows * cols],
                &[rows, cols],
                &device,
            )
            .unwrap();
            client.quantize(&t, QuantFormat::Q8_0).unwrap()
        };
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            varmap.insert_quant(
                format!("layers.0.self_attn.{proj}.weight"),
                q_mat(hidden, hidden),
            );
            varmap.insert(
                format!("layers.0.self_attn.{proj}.bias"),
                Tensor::<CpuRuntime>::from_slice(&vec![0.0f32; hidden], &[hidden], &device)
                    .unwrap(),
            );
        }
        varmap.insert_quant("layers.0.fc1.weight".into(), q_mat(hidden * 2, hidden));
        varmap.insert(
            "layers.0.fc1.bias".into(),
            Tensor::<CpuRuntime>::from_slice(&vec![0.0f32; hidden * 2], &[hidden * 2], &device)
                .unwrap(),
        );
        varmap.insert_quant("layers.0.fc2.weight".into(), q_mat(hidden, hidden * 2));
        varmap.insert(
            "layers.0.fc2.bias".into(),
            Tensor::<CpuRuntime>::from_slice(&vec![0.0f32; hidden], &[hidden], &device).unwrap(),
        );
        for ln in [
            "layers.0.self_attn_layer_norm",
            "layers.0.final_layer_norm",
            "layer_norm",
        ] {
            varmap.insert(
                format!("{ln}.weight"),
                Tensor::<CpuRuntime>::from_slice(&vec![1.0f32; hidden], &[hidden], &device)
                    .unwrap(),
            );
            varmap.insert(
                format!("{ln}.bias"),
                Tensor::<CpuRuntime>::from_slice(&vec![0.0f32; hidden], &[hidden], &device)
                    .unwrap(),
            );
        }

        let mut vb = VarBuilder::new(&mut varmap, &device);
        let encoder = WhisperEncoder::from_varbuilder(&mut vb, &cfg).expect("build encoder");
        assert_eq!(encoder.dtype(), DType::F32);
        assert_eq!(encoder.conv1.weight().tensor().dtype(), DType::F32);
        assert_eq!(encoder.conv1.bias().unwrap().tensor().shape(), &[hidden]);
        assert_eq!(encoder.conv2.bias().unwrap().tensor().shape(), &[hidden]);
        assert_eq!(encoder.position_embedding.tensor().dtype(), DType::F32);

        // Run a forward pass through the quantized encoder.
        let mel = Tensor::<CpuRuntime>::from_slice(
            &vec![0.25f32; mel_bins * 36],
            &[1, mel_bins, 36],
            &device,
        )
        .unwrap();
        let out = encoder.forward_inference(&client, &mel).expect("encode");
        assert_eq!(out.shape()[0], 1);
        assert_eq!(out.shape()[2], hidden);
    }
}
