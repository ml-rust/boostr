//! SafeTensors and GGUF checkpoint loading for Smart Turn v3.

use std::path::Path;

use super::config::SmartTurnConfig;
use super::model::SmartTurn;
use crate::error::{Error, Result};
use crate::format::safetensors::SafeTensors;
use crate::nn::{VarBuilder, VarMap};
use crate::quant::QuantFormat;
use crate::quant::traits::{DequantOps, QuantizeOps};
use numr::dtype::DType;
use numr::ops::{ShapeOps, TypeConversionOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

impl<R: Runtime<DType = DType>> SmartTurn<R> {
    /// Load a Smart Turn v3 `.safetensors` file, keeping each tensor in its
    /// stored dtype when the runtime computes in that dtype.
    pub fn from_safetensors<P: AsRef<Path>>(path: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        Self::from_safetensors_with_config(path, device, &SmartTurnConfig::v3_default())
    }

    /// Load a Smart Turn `.safetensors` file with an explicit [`SmartTurnConfig`],
    /// keeping each tensor in its stored dtype when the runtime computes in
    /// that dtype.
    pub fn from_safetensors_with_config<P: AsRef<Path>>(
        path: P,
        device: &R::Device,
        config: &SmartTurnConfig,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let mut varmap = VarMap::<R>::from_safetensors(path, device)?;
        let mut vb = VarBuilder::new(&mut varmap, device);
        Self::from_varbuilder(&mut vb, config)
    }

    /// Load a Smart Turn v3 `.safetensors` file and convert every float weight
    /// to `dtype`.
    ///
    /// Decodes `F16`/`BF16` weights to `F32` on the host when `dtype` is
    /// [`DType::F32`], so half-precision checkpoints load on `WgpuRuntime` and
    /// default CPU builds without `f16` kernels. Fails with
    /// [`Error::InvalidArgument`] when `dtype` is not a supported
    /// floating-point compute dtype on `R`.
    pub fn from_safetensors_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        path: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        Self::from_safetensors_with_dtype_and_config(
            path,
            device,
            client,
            dtype,
            &SmartTurnConfig::v3_default(),
        )
    }

    /// Load a Smart Turn `.safetensors` file with an explicit [`SmartTurnConfig`]
    /// and convert every float tensor to `dtype`.
    ///
    /// Non-float tensors (such as integer buffers) keep their stored dtype.
    pub fn from_safetensors_with_dtype_and_config<P: AsRef<Path>, C: TypeConversionOps<R>>(
        path: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
        config: &SmartTurnConfig,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        validate_compute_dtype::<R>(dtype)?;
        let mut st = SafeTensors::open(path)?;
        let names: Vec<String> = st.tensor_names().map(str::to_string).collect();
        let mut varmap = VarMap::<R>::new();
        for name in names {
            let info = st.tensor_info(&name)?.clone();
            let tensor = if !info.dtype.is_float() {
                st.load_tensor::<R>(&name, device)?
            } else {
                match (info.dtype, dtype) {
                    (DType::F16 | DType::BF16, DType::F32) => {
                        let bytes = st.read_tensor_bytes(&name)?;
                        let data = decode_half_to_f32(&bytes, info.dtype);
                        Tensor::<R>::from_slice(&data, &info.shape, device).map_err(Error::Numr)?
                    }
                    _ => {
                        let loaded = st.load_tensor::<R>(&name, device)?;
                        if loaded.dtype() == dtype {
                            loaded
                        } else {
                            client.cast(&loaded, dtype).map_err(Error::Numr)?
                        }
                    }
                }
            };
            varmap.insert(name, tensor);
        }
        let mut vb = VarBuilder::new(&mut varmap, device);
        Self::from_varbuilder(&mut vb, config)
    }

    /// Load a Smart Turn v3 `.gguf` file using the default v3 config.
    pub fn from_gguf<P: AsRef<Path>>(path: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R> + ShapeOps<R>,
    {
        Self::from_gguf_with_config(path, device, &SmartTurnConfig::v3_default())
    }

    /// Load a Smart Turn `.gguf` file with an explicit [`SmartTurnConfig`].
    pub fn from_gguf_with_config<P: AsRef<Path>>(
        path: P,
        device: &R::Device,
        config: &SmartTurnConfig,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R> + ShapeOps<R>,
    {
        let mut varmap = VarMap::<R>::from_gguf(path, device)?;
        let mut vb = VarBuilder::new(&mut varmap, device);
        Self::from_varbuilder(&mut vb, config)
    }

    /// Load a Smart Turn v3 `.safetensors` file and quantize eligible 2D
    /// encoder linear weights to `format`.
    pub fn from_safetensors_quantized<P: AsRef<Path>, C: QuantizeOps<R>>(
        path: P,
        format: QuantFormat,
        device: &R::Device,
        client: &C,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        Self::from_safetensors_quantized_with_config(
            path,
            format,
            device,
            client,
            &SmartTurnConfig::v3_default(),
        )
    }

    /// Load a Smart Turn `.safetensors` file with an explicit [`SmartTurnConfig`]
    /// and quantize eligible 2D encoder linear weights to `format`.
    ///
    /// Quantizes `layers.*.weight` tensors (with or without an encoder prefix)
    /// when `shape.len() == 2`, dtype is float, and `shape[0] > 0` and
    /// `shape[1]` is a non-zero multiple of `format.block_size()`. LayerNorm,
    /// conv, bias, positional embedding, pooling, and classifier tensors remain
    /// unquantized. Requires `DType::F32` compute support on `R`.
    pub fn from_safetensors_quantized_with_config<P: AsRef<Path>, C: QuantizeOps<R>>(
        path: P,
        format: QuantFormat,
        device: &R::Device,
        client: &C,
        config: &SmartTurnConfig,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        validate_compute_dtype::<R>(DType::F32)?;
        let mut varmap = VarMap::<R>::from_safetensors(path, device)?;
        quantize_encoder_linears(&mut varmap, format, client)?;
        let mut vb = VarBuilder::new(&mut varmap, device);
        Self::from_varbuilder(&mut vb, config)
    }
}

fn should_quantize_tensor(name: &str, shape: &[usize], dtype: DType, block_size: usize) -> bool {
    if !dtype.is_float() || shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return false;
    }
    if !shape[1].is_multiple_of(block_size) || !name.ends_with(".weight") {
        return false;
    }
    let is_encoder_layer = name.starts_with("layers.") || name.contains(".layers.");
    is_encoder_layer && !name.contains("norm")
}

fn quantize_encoder_linears<R: Runtime<DType = DType>, C: QuantizeOps<R>>(
    varmap: &mut VarMap<R>,
    format: QuantFormat,
    client: &C,
) -> Result<()> {
    let block_size = format.block_size();
    let targets: Vec<String> = varmap
        .iter()
        .filter_map(|(name, weight)| {
            let tensor = weight.as_tensor().ok()?;
            if should_quantize_tensor(name, tensor.shape(), tensor.dtype(), block_size) {
                Some(name.to_string())
            } else {
                None
            }
        })
        .collect();

    for name in targets {
        let tensor = varmap.take_tensor(&name)?;
        let quantized = client.quantize(&tensor, format)?;
        varmap.insert_quant(name, quantized);
    }
    Ok(())
}

fn validate_compute_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<()> {
    if !dtype.is_float() || !R::computes_float_dtype(dtype) {
        return Err(Error::InvalidArgument {
            arg: "dtype",
            reason: format!(
                "dtype {dtype:?} is not supported for floating-point compute on this runtime; use DType::F32"
            ),
        });
    }
    Ok(())
}

// Decode F16/BF16 on host instead of calling `client.cast` because numr's
// `cast` rejects half dtypes when `f16` kernels are disabled.
fn decode_half_to_f32(bytes: &[u8], dtype: DType) -> Vec<f32> {
    let words = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b));
    match dtype {
        DType::BF16 => words.map(|w| half::bf16::from_bits(w).to_f32()).collect(),
        _ => words.map(|w| half::f16::from_bits(w).to_f32()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::audio::smart_turn::model::tests::{det_f32, synthetic_varmap, tiny_config};
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;
    use std::io::Write;

    #[derive(Clone, Copy)]
    enum SaveDtype {
        F32,
        F16,
        BF16,
    }

    fn write_safetensors_from_varmap(path: &Path, varmap: &VarMap<CpuRuntime>, dtype: SaveDtype) {
        let float_dtype_tag = match dtype {
            SaveDtype::F32 => "F32",
            SaveDtype::F16 => "F16",
            SaveDtype::BF16 => "BF16",
        };
        let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, weight) in varmap.iter() {
            let tensor = weight.as_tensor().expect("standard tensor");
            let mut raw = Vec::new();
            let dtype_tag = if tensor.dtype() == DType::I64 {
                for v in tensor.to_vec::<i64>() {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                "I64"
            } else {
                for v in tensor.to_vec::<f32>() {
                    match dtype {
                        SaveDtype::F32 => raw.extend_from_slice(&v.to_le_bytes()),
                        SaveDtype::F16 => {
                            raw.extend_from_slice(&half::f16::from_f32(v).to_le_bytes())
                        }
                        SaveDtype::BF16 => {
                            raw.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes())
                        }
                    }
                }
                float_dtype_tag
            };
            entries.push((name.to_string(), dtype_tag, tensor.shape().to_vec(), raw));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut offset = 0usize;
        let mut header_map = serde_json::Map::new();
        for (name, dtype_tag, shape, raw) in &entries {
            let end = offset + raw.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype_tag,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();

        let mut file = std::fs::File::create(path).expect("create safetensors");
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .expect("write header len");
        file.write_all(&header_bytes).expect("write header");
        for (_, _, _, raw) in &entries {
            file.write_all(raw).expect("write payload");
        }
    }

    #[test]
    fn from_safetensors_loads_f32_f16_and_bf16_checkpoints() {
        let (client, device) = cpu_setup();
        let cfg = SmartTurnConfig::v3_default();
        let varmap = synthetic_varmap(&cfg, "whisper.encoder.", false, &device);
        let mel = Tensor::<CpuRuntime>::from_slice(
            &det_f32(cfg.num_mel_bins * cfg.max_frames, 123),
            &[1, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel");

        // F32 round-trip via from_safetensors
        let f32_file = tempfile::NamedTempFile::new().expect("temp f32");
        write_safetensors_from_varmap(f32_file.path(), &varmap, SaveDtype::F32);
        let model_f32 =
            SmartTurn::<CpuRuntime>::from_safetensors(f32_file.path(), &device).expect("load f32");
        let prob_f32 = model_f32
            .predict_probability(&client, &mel)
            .expect("predict f32");
        assert!((0.0..=1.0).contains(&prob_f32));

        // F16 and BF16 -> F32 via from_safetensors_with_dtype
        for save_dtype in [SaveDtype::F16, SaveDtype::BF16] {
            let tmp = tempfile::NamedTempFile::new().expect("temp half");
            write_safetensors_from_varmap(tmp.path(), &varmap, save_dtype);
            let model = SmartTurn::<CpuRuntime>::from_safetensors_with_dtype(
                tmp.path(),
                &device,
                &client,
                DType::F32,
            )
            .expect("load cast to f32");
            let prob = model.predict_probability(&client, &mel).expect("predict");
            assert!((0.0..=1.0).contains(&prob));
            assert!(
                (prob - prob_f32).abs() < 0.05,
                "half-precision probability {prob} drifted too far from f32 {prob_f32}"
            );
        }
    }

    #[test]
    fn validate_compute_dtype_rejects_unsupported_dtypes() {
        let (client, device) = cpu_setup();
        let tmp = tempfile::NamedTempFile::new().expect("temp");
        let err = match SmartTurn::<CpuRuntime>::from_safetensors_with_dtype(
            tmp.path(),
            &device,
            &client,
            DType::I32,
        ) {
            Ok(_) => panic!("I32 must be rejected"),
            Err(e) => e,
        };
        assert!(matches!(err, Error::InvalidArgument { arg: "dtype", .. }));

        #[cfg(feature = "wgpu")]
        {
            use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};

            let wgpu_device = WgpuDevice::new(0);
            if let Ok(wgpu_client) = WgpuClient::new(wgpu_device.clone()) {
                let err = match SmartTurn::<WgpuRuntime>::from_safetensors_with_dtype(
                    tmp.path(),
                    &wgpu_device,
                    &wgpu_client,
                    DType::F16,
                ) {
                    Ok(_) => panic!("F16 must be rejected on WgpuRuntime"),
                    Err(e) => e,
                };
                assert!(err.to_string().contains("DType::F32"), "{err}");
            }
        }
    }

    #[test]
    fn from_safetensors_with_config_and_non_float_buffers_load_cleanly() {
        let (client, device) = cpu_setup();
        let cfg = tiny_config();
        let mut varmap = synthetic_varmap(&cfg, "encoder.", false, &device);
        varmap.insert(
            "position_ids".into(),
            Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2, 3], &[4], &device).expect("i64"),
        );
        let mel = Tensor::<CpuRuntime>::from_slice(
            &det_f32(cfg.num_mel_bins * cfg.max_frames, 31),
            &[1, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel");

        let f32_file = tempfile::NamedTempFile::new().expect("temp f32");
        write_safetensors_from_varmap(f32_file.path(), &varmap, SaveDtype::F32);
        let model_f32 =
            SmartTurn::<CpuRuntime>::from_safetensors_with_config(f32_file.path(), &device, &cfg)
                .expect("load tiny config f32");
        assert_eq!(model_f32.config(), &cfg);
        assert_eq!(model_f32.dtype(), DType::F32);
        let prob_f32 = model_f32
            .predict_probability(&client, &mel)
            .expect("predict f32");

        let f16_file = tempfile::NamedTempFile::new().expect("temp f16");
        write_safetensors_from_varmap(f16_file.path(), &varmap, SaveDtype::F16);
        let model_f16 = SmartTurn::<CpuRuntime>::from_safetensors_with_dtype_and_config(
            f16_file.path(),
            &device,
            &client,
            DType::F32,
            &cfg,
        )
        .expect("load tiny config f16 with i64 buffer");
        assert_eq!(model_f16.config(), &cfg);
        assert_eq!(model_f16.dtype(), DType::F32);
        let prob_f16 = model_f16
            .predict_probability(&client, &mel)
            .expect("predict f16");
        assert!((prob_f16 - prob_f32).abs() < 0.05);
    }

    #[test]
    fn from_safetensors_quantized_q8_0_matches_f32_baseline() {
        let (client, device) = cpu_setup();
        let cfg = SmartTurnConfig {
            d_model: 32,
            num_heads: 4,
            num_layers: 1,
            ffn_dim: 64,
            num_mel_bins: 8,
            max_frames: 16,
            max_source_positions: 8,
            pool_hidden_dim: 8,
            classifier_hidden_1: 8,
            classifier_hidden_2: 4,
        };
        let varmap = synthetic_varmap(&cfg, "encoder.", false, &device);
        let mel = Tensor::<CpuRuntime>::from_slice(
            &det_f32(cfg.num_mel_bins * cfg.max_frames, 42),
            &[1, cfg.num_mel_bins, cfg.max_frames],
            &device,
        )
        .expect("mel");

        let f32_file = tempfile::NamedTempFile::new().expect("temp f32");
        write_safetensors_from_varmap(f32_file.path(), &varmap, SaveDtype::F32);

        let model_f32 =
            SmartTurn::<CpuRuntime>::from_safetensors_with_config(f32_file.path(), &device, &cfg)
                .expect("load f32");
        let prob_f32 = model_f32
            .predict_probability(&client, &mel)
            .expect("predict f32");

        let model_q8 = SmartTurn::<CpuRuntime>::from_safetensors_quantized_with_config(
            f32_file.path(),
            QuantFormat::Q8_0,
            &device,
            &client,
            &cfg,
        )
        .expect("load q8_0");
        assert_eq!(model_q8.config(), &cfg);
        let prob_q8 = model_q8
            .predict_probability(&client, &mel)
            .expect("predict q8_0");
        assert!(prob_q8.is_finite() && (0.0..=1.0).contains(&prob_q8));
        assert!(
            (prob_q8 - prob_f32).abs() < 0.05,
            "q8_0 probability {prob_q8} drifted too far from f32 {prob_f32}"
        );
    }

    #[test]
    fn should_quantize_tensor_filters_non_encoder_and_unaligned_weights() {
        assert!(should_quantize_tensor(
            "encoder.layers.0.self_attn.q_proj.weight",
            &[384, 384],
            DType::F32,
            32
        ));
        assert!(should_quantize_tensor(
            "layers.0.fc1.weight",
            &[1536, 384],
            DType::F16,
            32
        ));
        assert!(!should_quantize_tensor(
            "encoder.layers.0.self_attn.q_proj.weight",
            &[16, 16],
            DType::F32,
            32
        ));
        assert!(!should_quantize_tensor(
            "encoder.layers.0.self_attn_layer_norm.weight",
            &[384],
            DType::F32,
            32
        ));
        assert!(!should_quantize_tensor(
            "encoder.conv1.weight",
            &[384, 80, 3],
            DType::F32,
            32
        ));
        assert!(!should_quantize_tensor(
            "encoder.layers.0.fc1.bias",
            &[1536],
            DType::F32,
            32
        ));
        assert!(!should_quantize_tensor(
            "classifier.0.weight",
            &[256, 384],
            DType::F32,
            32
        ));
        assert!(!should_quantize_tensor(
            "encoder.layers.0.self_attn.q_proj.weight",
            &[0, 384],
            DType::F32,
            32
        ));
    }

    #[test]
    fn from_gguf_missing_file_returns_error() {
        let (_client, device) = cpu_setup();
        let err =
            SmartTurn::<CpuRuntime>::from_gguf("/nonexistent/smart-turn-missing.gguf", &device);
        assert!(err.is_err());
        let cfg = tiny_config();
        let err_cfg = SmartTurn::<CpuRuntime>::from_gguf_with_config(
            "/nonexistent/smart-turn-missing.gguf",
            &device,
            &cfg,
        );
        assert!(err_cfg.is_err());
    }
}
