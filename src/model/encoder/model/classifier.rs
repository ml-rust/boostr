//! Cross-encoder classification head: optional dense+tanh projection + linear logit head.

use super::encoder::EncoderClient;
use crate::error::{Error, Result};
use crate::format::Gguf;
use crate::nn::Linear;
use numr::autograd::Var;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::tensor::Tensor;
use std::collections::HashSet;

const DENSE_CANDIDATES: &[(&str, &str)] = &[
    ("cls.weight", "cls.bias"),
    ("classifier.dense.weight", "classifier.dense.bias"),
    ("pooler.dense.weight", "pooler.dense.bias"),
];

const OUT_CANDIDATES: &[(&str, &str)] = &[
    ("cls_out.weight", "cls_out.bias"),
    ("cls.output.weight", "cls.output.bias"),
    ("classifier.out_proj.weight", "classifier.out_proj.bias"),
    ("classifier.weight", "classifier.bias"),
];

/// Binary relevance head placed on top of a cross-encoder's `[CLS]` vector.
///
/// Computes either:
/// - `out_proj(cls)` when `dense` is `None` (single-linear BERT rerankers), or
/// - `out_proj(tanh(dense(cls)))` when `dense` is `Some` (XLM-R / RoBERTa heads).
pub struct ClassifierHead<R: Runtime> {
    dense: Option<Linear<R>>,
    out_proj: Linear<R>,
}

impl<R: Runtime<DType = DType>> ClassifierHead<R> {
    /// Construct a classifier head from pre-loaded linear layers.
    pub fn new(dense: Option<Linear<R>>, out_proj: Linear<R>) -> Self {
        Self { dense, out_proj }
    }

    /// Forward `[B, H]` `[CLS]` hidden states to `[B, 1]` raw logits.
    pub fn forward<C>(&self, client: &C, cls: &Tensor<R>) -> Result<Tensor<R>>
    where
        C: EncoderClient<R>,
        R::Client: numr::ops::TensorOps<R>,
    {
        let input = Var::new(cls.clone(), false);
        let projected = match &self.dense {
            Some(dense) => {
                let h = dense.forward(client, &input)?;
                let act = client.tanh(h.tensor()).map_err(Error::Numr)?;
                Var::new(act, false)
            }
            None => input,
        };
        let logits = self.out_proj.forward(client, &projected)?;
        Ok(logits.tensor().clone())
    }

    /// Load a binary classifier head from GGUF, validating shapes against `hidden_size`.
    ///
    /// Disambiguates single-linear `cls.weight` (`[1, H]`) from two-layer
    /// `cls.weight` (`[H, H]`) + `cls_out.weight` (`[1, H]`). Errors cleanly
    /// when no known classifier head is present or when `out_proj` has `rows != 1`.
    pub fn from_gguf(gguf: &mut Gguf, device: &R::Device, hidden_size: usize) -> Result<Self> {
        let names: HashSet<String> = gguf.tensor_names().map(str::to_string).collect();

        let load_linear = |gguf: &mut Gguf,
                           w_name: &str,
                           b_name: &str,
                           expected_bias_len: usize|
         -> Result<Linear<R>> {
            let weight = gguf.load_tensor_f32::<R>(w_name, device)?;
            let bias = if names.contains(b_name) {
                let tensor = gguf.load_tensor_f32::<R>(b_name, device)?;
                validate_bias_shape(tensor.shape(), expected_bias_len, b_name)?;
                Some(tensor)
            } else {
                None
            };
            Ok(Linear::new(weight, bias, false))
        };

        let explicit_out = OUT_CANDIDATES
            .iter()
            .copied()
            .find(|(w, _)| names.contains(*w));

        let (dense, out_proj, out_name) = if let Some((out_w, out_b)) = explicit_out {
            let dense_pair = DENSE_CANDIDATES
                .iter()
                .copied()
                .find(|(w, _)| names.contains(*w));
            let dense = match dense_pair {
                Some((dw, db)) => {
                    let layer = load_linear(gguf, dw, db, hidden_size)?;
                    validate_dense_shape(layer.weight().tensor().shape(), hidden_size, dw)?;
                    Some(layer)
                }
                None => None,
            };
            let out_proj = load_linear(gguf, out_w, out_b, 1)?;
            (dense, out_proj, out_w)
        } else if names.contains("cls.weight") {
            let out_proj = load_linear(gguf, "cls.weight", "cls.bias", 1)?;
            let shape = out_proj.weight().tensor().shape();
            if shape != [1, hidden_size] {
                return Err(Error::ModelError {
                    reason: format!(
                        "classifier head 'cls.weight' has shape {shape:?} without an explicit \
                         output projection (expected [1, {hidden_size}] for a single-linear head \
                         or paired cls_out.weight)"
                    ),
                });
            }
            (None, out_proj, "cls.weight")
        } else {
            return Err(Error::ModelError {
                reason: format!(
                    "GGUF missing cross-encoder classifier head; searched output tensors {:?} \
                     and single-linear 'cls.weight'",
                    OUT_CANDIDATES.iter().map(|(w, _)| *w).collect::<Vec<_>>()
                ),
            });
        };

        validate_out_shape(out_proj.weight().tensor().shape(), hidden_size, out_name)?;
        Ok(Self { dense, out_proj })
    }
}

fn validate_dense_shape(shape: &[usize], hidden_size: usize, name: &str) -> Result<()> {
    if shape != [hidden_size, hidden_size] {
        return Err(Error::ModelError {
            reason: format!(
                "classifier dense weight '{name}' has shape {shape:?}, expected \
                 [{hidden_size}, {hidden_size}]"
            ),
        });
    }
    Ok(())
}

fn validate_out_shape(shape: &[usize], hidden_size: usize, name: &str) -> Result<()> {
    if shape != [1, hidden_size] {
        return Err(Error::ModelError {
            reason: format!(
                "classifier output weight '{name}' has shape {shape:?}, expected \
                 [1, {hidden_size}] (only binary single-logit rerankers are supported)"
            ),
        });
    }
    Ok(())
}

fn validate_bias_shape(shape: &[usize], expected_len: usize, name: &str) -> Result<()> {
    if shape != [expected_len] {
        return Err(Error::ModelError {
            reason: format!(
                "classifier bias '{name}' has shape {shape:?}, expected [{expected_len}]"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    #[test]
    fn single_linear_head_matches_dot_plus_bias() {
        let (client, device) = cpu_setup();
        let out_w =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, -2.0, 0.5, 4.0], &[1, 4], &device).unwrap();
        let out_b = Tensor::<CpuRuntime>::from_slice(&[0.25f32], &[1], &device).unwrap();
        let head = ClassifierHead::new(None, Linear::new(out_w, Some(out_b), false));

        let cls = Tensor::<CpuRuntime>::from_slice(
            &[1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, 0.5],
            &[2, 4],
            &device,
        )
        .unwrap();
        let logits: Vec<f32> = head.forward(&client, &cls).unwrap().to_vec();
        let expected = [
            (1.0 * 1.0 - 2.0 * 2.0 + 0.5 * 3.0 + 4.0 * 4.0) + 0.25,
            (-1.0 + 0.5 * 2.0 + 4.0 * 0.5) + 0.25,
        ];
        assert_eq!(logits.len(), 2);
        for (a, b) in logits.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "got {a}, expected {b}");
        }
    }

    #[test]
    fn dense_tanh_head_matches_hand_computation() {
        let (client, device) = cpu_setup();
        let dense_w =
            Tensor::<CpuRuntime>::from_slice(&[0.5f32, 0.0, 0.0, -0.5], &[2, 2], &device).unwrap();
        let dense_b = Tensor::<CpuRuntime>::from_slice(&[0.1f32, 0.2], &[2], &device).unwrap();
        let out_w = Tensor::<CpuRuntime>::from_slice(&[2.0f32, -1.0], &[1, 2], &device).unwrap();
        let out_b = Tensor::<CpuRuntime>::from_slice(&[-0.3f32], &[1], &device).unwrap();

        let head = ClassifierHead::new(
            Some(Linear::new(dense_w, Some(dense_b), false)),
            Linear::new(out_w, Some(out_b), false),
        );

        let cls = Tensor::<CpuRuntime>::from_slice(&[1.2f32, 0.8], &[1, 2], &device).unwrap();
        let logits: Vec<f32> = head.forward(&client, &cls).unwrap().to_vec();

        let h0 = (0.5f32 * 1.2 + 0.1).tanh();
        let h1 = (-0.5f32 * 0.8 + 0.2).tanh();
        let expected = 2.0 * h0 - 1.0 * h1 - 0.3;
        assert_eq!(logits.len(), 1);
        assert!(
            (logits[0] - expected).abs() < 1e-5,
            "got {}, expected {expected}",
            logits[0]
        );
    }

    #[test]
    fn multi_class_out_shape_is_rejected() {
        let err = validate_out_shape(&[2, 8], 8, "classifier.weight")
            .unwrap_err()
            .to_string();
        assert!(err.contains("classifier.weight"));
        assert!(err.contains("[1, 8]"));
    }

    #[test]
    fn invalid_bias_shape_is_rejected() {
        let dense_err = validate_bias_shape(&[4], 8, "classifier.dense.bias")
            .unwrap_err()
            .to_string();
        assert!(dense_err.contains("classifier.dense.bias"));
        assert!(dense_err.contains("[8]"));

        let out_err = validate_bias_shape(&[2], 1, "classifier.out_proj.bias")
            .unwrap_err()
            .to_string();
        assert!(out_err.contains("classifier.out_proj.bias"));
        assert!(out_err.contains("[1]"));
    }
}
