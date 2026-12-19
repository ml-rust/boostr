//! Full Moonshine v2 Streaming encoder-decoder ASR model.

use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, IndexingOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps,
    TypeConversionOps, UnaryOps,
};
use numr::runtime::{Device, Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{Error, Result};
use crate::model::audio::moonshine::config::MoonshineConfig;
use crate::model::audio::moonshine::decoder::{DecoderCache, MoonshineDecoder};
use crate::model::audio::moonshine::encoder::{
    MoonshineEncoder, check_dtype_device, check_shape, linear_forward, transpose_2d_contig,
};

/// End-to-end Moonshine v2 Streaming speech recognition model.
pub struct MoonshineModel<R: Runtime<DType = DType>> {
    encoder: MoonshineEncoder<R>,
    decoder: MoonshineDecoder<R>,
    proj_out_weight_t: Tensor<R>,
    config: MoonshineConfig,
}

impl<R: Runtime<DType = DType>> MoonshineModel<R> {
    /// Assemble a [`MoonshineModel`] from encoder, decoder, and optional untied `proj_out.weight`.
    ///
    /// When `config.tie_word_embeddings` is `true` and `proj_out` is `None`, the
    /// output projection ties directly to `decoder.embed_tokens()`.
    pub fn new(
        encoder: MoonshineEncoder<R>,
        decoder: MoonshineDecoder<R>,
        proj_out: Option<Tensor<R>>,
        config: MoonshineConfig,
    ) -> Result<Self> {
        let expected_dtype = decoder.dtype();
        let expected_device = decoder.device();
        if encoder.hidden_size() != decoder.encoder_hidden_size() {
            return Err(Error::InvalidArgument {
                arg: "encoder",
                reason: format!(
                    "encoder hidden_size ({}) does not match decoder encoder_hidden_size ({})",
                    encoder.hidden_size(),
                    decoder.encoder_hidden_size()
                ),
            });
        }
        if !encoder.device().is_same(expected_device) {
            return Err(Error::InvalidArgument {
                arg: "encoder",
                reason: format!(
                    "encoder device ({}) does not match decoder device ({})",
                    encoder.device().name(),
                    expected_device.name()
                ),
            });
        }
        if encoder.dtype() != expected_dtype {
            return Err(Error::InvalidArgument {
                arg: "encoder",
                reason: format!(
                    "encoder dtype ({:?}) does not match decoder dtype ({expected_dtype:?})",
                    encoder.dtype()
                ),
            });
        }

        let proj_out_weight_t = match proj_out {
            Some(w) => {
                check_shape(
                    "proj_out.weight",
                    w.shape(),
                    &[config.vocab_size, config.hidden_size],
                )?;
                check_dtype_device("proj_out.weight", &w, expected_dtype, expected_device)?;
                transpose_2d_contig(&w)?
            }
            None if config.tie_word_embeddings => transpose_2d_contig(decoder.embed_tokens())?,
            None => {
                return Err(Error::ModelError {
                    reason: "proj_out.weight is required when config.tie_word_embeddings is false"
                        .into(),
                });
            }
        };

        Ok(Self {
            encoder,
            decoder,
            proj_out_weight_t,
            config,
        })
    }

    /// Reference to the streaming encoder.
    pub fn encoder(&self) -> &MoonshineEncoder<R> {
        &self.encoder
    }

    /// Reference to the autoregressive decoder.
    pub fn decoder(&self) -> &MoonshineDecoder<R> {
        &self.decoder
    }

    /// Parsed checkpoint configuration.
    pub fn config(&self) -> &MoonshineConfig {
        &self.config
    }

    /// Parameter dtype of the model.
    pub fn dtype(&self) -> DType {
        self.decoder.dtype()
    }

    /// Device holding the model weights.
    pub fn device(&self) -> &R::Device {
        self.decoder.device()
    }

    /// Allocate a fresh decoder KV cache for `batch` sequences.
    pub fn new_decoder_cache(&self, batch: usize) -> DecoderCache<R> {
        self.decoder.new_cache(batch)
    }

    /// Encode raw audio `[B, T_samples]` into encoder hidden states `[B, T_50hz, encoder_hidden_size]`.
    pub fn encode_audio<C>(&self, client: &C, audio: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + ConvOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + UnaryOps<R>,
    {
        self.encoder.forward(client, audio)
    }

    /// Run one cached decoder step returning vocabulary logits `[B, S, vocab_size]`.
    pub fn decode_step<C>(
        &self,
        client: &C,
        input_ids: &Tensor<R>,
        encoder_out: &Tensor<R>,
        cache: &mut DecoderCache<R>,
    ) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + UnaryOps<R>,
    {
        let hidden = self
            .decoder
            .forward(client, input_ids, encoder_out, cache)?;
        linear_forward(client, &hidden, &self.proj_out_weight_t, None)
    }

    /// Batch-1 greedy decoding loop starting at `decoder_start_token_id` until
    /// `eos_token_id` is emitted or `max_tokens` tokens are generated.
    pub fn greedy_decode<C>(
        &self,
        client: &C,
        encoder_out: &Tensor<R>,
        max_tokens: usize,
    ) -> Result<Vec<u32>>
    where
        C: RuntimeClient<R>
            + ActivationOps<R>
            + BinaryOps<R>
            + IndexingOps<R>
            + MatmulOps<R>
            + ReduceOps<R>
            + ScalarOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + UnaryOps<R>,
    {
        let shape = encoder_out.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Err(Error::InvalidArgument {
                arg: "encoder_out",
                reason: format!("greedy_decode expects batch size 1 [1, T, H], got {shape:?}"),
            });
        }
        if max_tokens == 0 {
            return Ok(Vec::new());
        }

        let mut cache = self.decoder.new_cache(1);
        let mut cur_token = self.config.decoder_start_token_id;
        let eos = self.config.eos_token_id;
        let mut out_tokens = Vec::with_capacity(max_tokens.min(64));

        for _ in 0..max_tokens {
            let input_ids = Tensor::<R>::from_slice(&[cur_token as i64], &[1, 1], self.device())
                .map_err(Error::Numr)?;
            let logits = self.decode_step(client, &input_ids, encoder_out, &mut cache)?;
            let argmax = client.argmax(&logits, 2, false).map_err(Error::Numr)?;
            let ids: Vec<i64> = argmax.to_vec();
            let raw_id = *ids.first().ok_or_else(|| Error::ModelError {
                reason: "argmax returned empty tensor during greedy_decode".into(),
            })?;
            let next_token = u32::try_from(raw_id).map_err(|_| Error::ModelError {
                reason: format!("argmax produced invalid token id {raw_id}"),
            })?;
            if next_token == eos {
                break;
            }
            out_tokens.push(next_token);
            cur_token = next_token;
        }

        Ok(out_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio::moonshine::config::{MoonshineEncoderConfig, MoonshineRopeParameters};
    use crate::model::audio::moonshine::decoder::{
        BiasFreeLayerNorm, MoonshineDecoderLayer, MoonshineDecoderLayerWeights,
    };
    use crate::model::audio::moonshine::encoder::{
        DEFAULT_LAYERNORM_EPS, MoonshineEncoderLayer, MoonshineEncoderLayerWeights,
        UnitOffsetLayerNorm,
    };
    use crate::model::audio::moonshine::frontend::{
        CONV_KERNEL_SIZE, MoonshineFrontend, MoonshineFrontendWeights,
    };
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn tiny_config(
        tie_word_embeddings: bool,
        hidden_size: usize,
        vocab_size: usize,
    ) -> MoonshineConfig {
        MoonshineConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            bos_token_id: 1,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            encoder_hidden_size: hidden_size,
            ffn_mult: 2.0,
            head_dim: hidden_size,
            hidden_act: "silu".to_string(),
            hidden_size,
            intermediate_size: hidden_size * 2,
            is_encoder_decoder: true,
            max_position_embeddings: 16,
            model_type: "moonshine_streaming".to_string(),
            num_attention_heads: 1,
            num_hidden_layers: 1,
            num_key_value_heads: 1,
            pad_head_dim_to_multiple_of: None,
            rope_parameters: MoonshineRopeParameters {
                partial_rotary_factor: 0.5,
                rope_theta: 10000.0,
                rope_type: "default".to_string(),
            },
            tie_word_embeddings,
            use_cache: true,
            vocab_size,
            encoder_config: MoonshineEncoderConfig {
                attention_bias: false,
                attention_dropout: 0.0,
                frame_ms: 5.0,
                head_dim: hidden_size,
                hidden_act: "gelu".to_string(),
                hidden_size,
                intermediate_size: hidden_size * 2,
                max_position_embeddings: 16,
                model_type: "moonshine_streaming_encoder".to_string(),
                num_attention_heads: 1,
                num_hidden_layers: 1,
                num_key_value_heads: 1,
                sample_rate: 16000,
                sliding_windows: vec![[4, 2]],
            },
        }
    }

    fn build_model(
        cfg: MoonshineConfig,
        dtype: DType,
        proj_out: Option<Tensor<CpuRuntime>>,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> MoonshineModel<CpuRuntime> {
        let h = cfg.hidden_size;
        let mid = h * 2;
        let inter = cfg.intermediate_size;
        let frame_len = cfg.frame_len().unwrap();

        let fe = MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k: Tensor::zeros(&[1], dtype, device).unwrap(),
                linear_weight: Tensor::zeros(&[h, frame_len], dtype, device).unwrap(),
                conv1_weight: Tensor::zeros(&[mid, h, CONV_KERNEL_SIZE], dtype, device).unwrap(),
                conv1_bias: Tensor::zeros(&[mid], dtype, device).unwrap(),
                conv2_weight: Tensor::zeros(&[h, mid, CONV_KERNEL_SIZE], dtype, device).unwrap(),
                conv2_bias: Tensor::zeros(&[h], dtype, device).unwrap(),
            },
            frame_len,
            h,
        )
        .unwrap();
        let enc_layer = MoonshineEncoderLayer::new(
            MoonshineEncoderLayerWeights {
                input_layernorm_gamma: Tensor::zeros(&[h], dtype, device).unwrap(),
                q_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                q_proj_bias: None,
                k_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                k_proj_bias: None,
                v_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                v_proj_bias: None,
                o_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                o_proj_bias: None,
                post_attention_layernorm_gamma: Tensor::zeros(&[h], dtype, device).unwrap(),
                fc1_weight: Tensor::zeros(&[inter, h], dtype, device).unwrap(),
                fc1_bias: Tensor::zeros(&[inter], dtype, device).unwrap(),
                fc2_weight: Tensor::zeros(&[h, inter], dtype, device).unwrap(),
                fc2_bias: Tensor::zeros(&[h], dtype, device).unwrap(),
            },
            &cfg.encoder_config,
            cfg.encoder_config.sliding_windows[0],
        )
        .unwrap();
        let encoder = MoonshineEncoder::new(
            fe,
            vec![enc_layer],
            UnitOffsetLayerNorm::new(
                Tensor::zeros(&[h], dtype, device).unwrap(),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
        )
        .unwrap();

        let dec_cfg = cfg.decoder_config();
        let dec_layer = MoonshineDecoderLayer::new(
            MoonshineDecoderLayerWeights {
                input_layernorm_weight: Tensor::ones(&[h], dtype, device).unwrap(),
                self_q_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                self_q_proj_bias: None,
                self_k_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                self_k_proj_bias: None,
                self_v_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                self_v_proj_bias: None,
                self_o_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                post_attention_layernorm_weight: Tensor::ones(&[h], dtype, device).unwrap(),
                enc_q_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                enc_q_proj_bias: None,
                enc_k_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                enc_k_proj_bias: None,
                enc_v_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                enc_v_proj_bias: None,
                enc_o_proj_weight: Tensor::zeros(&[h, h], dtype, device).unwrap(),
                final_layernorm_weight: Tensor::ones(&[h], dtype, device).unwrap(),
                fc1_weight: Tensor::zeros(&[2 * inter, h], dtype, device).unwrap(),
                fc1_bias: Tensor::zeros(&[2 * inter], dtype, device).unwrap(),
                fc2_weight: Tensor::zeros(&[h, inter], dtype, device).unwrap(),
                fc2_bias: Tensor::zeros(&[h], dtype, device).unwrap(),
            },
            &dec_cfg,
        )
        .unwrap();
        let decoder = MoonshineDecoder::new(
            Tensor::zeros(&[cfg.vocab_size, h], dtype, device).unwrap(),
            Tensor::zeros(&[cfg.max_position_embeddings, h], dtype, device).unwrap(),
            None,
            vec![dec_layer],
            BiasFreeLayerNorm::new(
                Tensor::ones(&[h], dtype, device).unwrap(),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
            h,
            &dec_cfg,
        )
        .unwrap();

        MoonshineModel::new(encoder, decoder, proj_out, cfg).unwrap()
    }

    #[test]
    fn greedy_decode_stops_at_max_tokens_and_handles_f64() {
        let (client, device) = cpu_setup();
        let cfg = tiny_config(true, 4, 8);
        let model = build_model(cfg, DType::F64, None, &device);
        let enc_out = Tensor::<CpuRuntime>::zeros(&[1, 3, 4], DType::F64, &device).unwrap();

        let ids = Tensor::<CpuRuntime>::from_slice(&[1i64], &[1, 1], &device).unwrap();
        let mut cache = model.new_decoder_cache(1);
        let logits = model
            .decode_step(&client, &ids, &enc_out, &mut cache)
            .unwrap();
        assert_eq!(logits.dtype(), DType::F64);
        assert_eq!(logits.shape(), &[1, 1, 8]);

        let tokens = model.greedy_decode(&client, &enc_out, 3).unwrap();
        assert_eq!(tokens, vec![0, 0, 0]);
    }
}
