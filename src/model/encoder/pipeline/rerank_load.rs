//! Loading a [`RerankerPipeline`] from a single GGUF file.

use super::super::model::{ClassifierHead, Pooling};
use super::load::load_encoder_from_gguf;
use super::rerank::RerankerPipeline;
use crate::error::Result;
use crate::format::Gguf;
use crate::quant::traits::DequantOps;
use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::Runtime;

impl<R: Runtime<DType = DType>> RerankerPipeline<R> {
    /// Load a cross-encoder reranker (backbone, classifier head, tokenizer) from GGUF.
    ///
    /// Always configures `Pooling::Cls` on the backbone regardless of the file's
    /// `pooling_type` field (some reranker GGUFs declare `4` for rank pooling).
    pub fn from_gguf(gguf: &mut Gguf, device: R::Device) -> Result<Self>
    where
        R::Client: Clone + TypeConversionOps<R> + DequantOps<R>,
    {
        let (encoder, tokenizer) = load_encoder_from_gguf::<R>(gguf, &device, Some(Pooling::Cls))?;
        let hidden_size = encoder.config().hidden_size;
        let head = ClassifierHead::from_gguf(gguf, &device, hidden_size)?;
        Ok(Self::new(encoder, head, tokenizer, device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;
    use numr::tensor::Tensor;

    /// Build a minimal valid GGUF v3 buffer containing the given F32 tensors.
    /// `dims` are supplied in HF order `[rows, cols]` (or `[len]`) and reversed
    /// to GGML order on write so `load_tensor_f32` returns the original shape.
    fn synthetic_gguf(tensors: &[(&str, &[usize], Vec<f32>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes()); // tensor_count
        buf.extend_from_slice(&0u64.to_le_bytes()); // metadata_kv_count

        let mut data = Vec::new();
        for (name, hf_dims, vals) in tensors {
            let offset = data.len() as u64;
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(hf_dims.len() as u32).to_le_bytes());
            for &d in hf_dims.iter().rev() {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
            buf.extend_from_slice(&offset.to_le_bytes());
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            // Align each tensor payload to 32 bytes.
            let pad = (32 - (data.len() % 32)) % 32;
            data.resize(data.len() + pad, 0);
        }

        // Align tensor data section start to 32 bytes.
        let header_pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + header_pad, 0);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn loads_two_layer_cls_and_cls_out_head() {
        let (client, device) = cpu_setup();
        let buf = synthetic_gguf(&[
            ("cls.weight", &[2, 2], vec![0.5, 0.0, 0.0, 0.5]),
            ("cls.bias", &[2], vec![0.0, 0.0]),
            ("cls_out.weight", &[1, 2], vec![1.0, 1.0]),
            ("cls_out.bias", &[1], vec![0.1]),
        ]);
        let mut gguf = Gguf::from_bytes(buf).unwrap();
        let head = ClassifierHead::<CpuRuntime>::from_gguf(&mut gguf, &device, 2).unwrap();
        let cls = Tensor::<CpuRuntime>::from_slice(&[0.0f32, 0.0], &[1, 2], &device).unwrap();
        let out: Vec<f32> = head.forward(&client, &cls).unwrap().to_vec();
        assert!((out[0] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn loads_single_linear_cls_head() {
        let (client, device) = cpu_setup();
        let buf = synthetic_gguf(&[
            ("cls.weight", &[1, 2], vec![2.0, -1.0]),
            ("cls.bias", &[1], vec![0.5]),
        ]);
        let mut gguf = Gguf::from_bytes(buf).unwrap();
        let head = ClassifierHead::<CpuRuntime>::from_gguf(&mut gguf, &device, 2).unwrap();
        let cls = Tensor::<CpuRuntime>::from_slice(&[1.0f32, 1.0], &[1, 2], &device).unwrap();
        let out: Vec<f32> = head.forward(&client, &cls).unwrap().to_vec();
        assert!((out[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn loads_classifier_dense_and_out_proj_head() {
        let (client, device) = cpu_setup();
        let buf = synthetic_gguf(&[
            ("classifier.dense.weight", &[2, 2], vec![1.0, 0.0, 0.0, 1.0]),
            ("classifier.dense.bias", &[2], vec![0.0, 0.0]),
            ("classifier.out_proj.weight", &[1, 2], vec![1.0, -1.0]),
            ("classifier.out_proj.bias", &[1], vec![0.0]),
        ]);
        let mut gguf = Gguf::from_bytes(buf).unwrap();
        let head = ClassifierHead::<CpuRuntime>::from_gguf(&mut gguf, &device, 2).unwrap();
        let cls = Tensor::<CpuRuntime>::from_slice(&[0.5f32, 0.5], &[1, 2], &device).unwrap();
        let out: Vec<f32> = head.forward(&client, &cls).unwrap().to_vec();
        assert!(out[0].abs() < 1e-6);
    }

    #[test]
    fn missing_head_returns_descriptive_error() {
        let (_client, device) = cpu_setup();
        let buf = synthetic_gguf(&[("token_embd.weight", &[2, 2], vec![0.0; 4])]);
        let mut gguf = Gguf::from_bytes(buf).unwrap();
        let err = match ClassifierHead::<CpuRuntime>::from_gguf(&mut gguf, &device, 2) {
            Ok(_) => panic!("expected missing classifier head error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("cls_out.weight"), "unexpected error: {err}");
        assert!(err.contains("cls.weight"), "unexpected error: {err}");
    }
}
