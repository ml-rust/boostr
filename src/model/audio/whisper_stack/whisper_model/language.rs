//! Language detection: the single token following `<|startoftranscript|>`.

use super::mask::{allow_only_mask, greedy_pick_last};
use super::model::WhisperModel;
use crate::error::{Error, Result};
use crate::ops::KvCacheOps;
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConditionalOps, IndexingOps, MatmulOps, NormalizationOps, ReduceOps,
    ScalarOps, ShapeOps, TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

impl<R: Runtime<DType = DType>> WhisperModel<R> {
    /// Pick the most likely token among `candidates` after a `[<|sot|>]`-only
    /// prefill, which is how Whisper detects the spoken language: the decoder
    /// is asked for the token that follows start-of-transcript and every id
    /// outside the language block is masked out of the argmax.
    ///
    /// Returns the winning candidate id. `candidates` must be non-empty and
    /// every id must lie inside the vocabulary.
    pub fn detect_language<C>(
        &self,
        client: &C,
        encoder_out: &Tensor<R>,
        sot_token: u32,
        candidates: &[u32],
    ) -> Result<u32>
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
            + UnaryOps<R>
            + ConditionalOps<R>
            + IndexingOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + DequantOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R> + IndexingOps<R>,
    {
        let vocab_size = self.decoder.vocab_size();
        let mask = allow_only_mask::<R>(candidates, vocab_size, encoder_out.device())?;
        let logits = self.sot_logits(client, encoder_out, sot_token)?;
        greedy_pick_last(client, &logits, Some(&mask))
    }

    /// Returns `(token_id, logit)` pairs for each token in `candidates` after the single
    /// `<|startoftranscript|>` decoder step (same order as `candidates`).
    ///
    /// `candidates` must be non-empty and every id must lie inside the vocabulary.
    pub fn detect_language_logits<C>(
        &self,
        client: &C,
        encoder_out: &Tensor<R>,
        sot_token: u32,
        candidates: &[u32],
    ) -> Result<Vec<(u32, f32)>>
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
            + UnaryOps<R>
            + ConditionalOps<R>
            + IndexingOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + DequantOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R> + IndexingOps<R>,
    {
        if candidates.is_empty() {
            return Err(Error::ModelError {
                reason: "detect_language_logits needs at least one candidate id".into(),
            });
        }
        let vocab_size = self.decoder.vocab_size();
        for &id in candidates {
            if (id as usize) >= vocab_size {
                return Err(Error::ModelError {
                    reason: format!(
                        "candidate token id {id} is outside the {vocab_size}-entry vocabulary"
                    ),
                });
            }
        }

        let logits = self.sot_logits(client, encoder_out, sot_token)?;
        let shape = logits.shape();
        if shape.len() != 3 || shape[1] == 0 {
            return Err(Error::ModelError {
                reason: format!(
                    "detect_language_logits expects non-empty [B, T, vocab] logits, got {shape:?}"
                ),
            });
        }
        let last = logits.narrow(1, shape[1] - 1, 1).map_err(Error::Numr)?;
        let last_f32 = if last.dtype() == DType::F32 {
            last
        } else {
            client.cast(&last, DType::F32).map_err(Error::Numr)?
        };
        let host: Vec<f32> = last_f32.try_to_vec().map_err(Error::Numr)?;

        candidates
            .iter()
            .map(|&id| {
                let logit = host
                    .get(id as usize)
                    .copied()
                    .ok_or_else(|| Error::ModelError {
                        reason: format!(
                            "candidate token id {id} is outside the {}-entry logit vector",
                            host.len()
                        ),
                    })?;
                Ok((id, logit))
            })
            .collect()
    }

    fn sot_logits<C>(
        &self,
        client: &C,
        encoder_out: &Tensor<R>,
        sot_token: u32,
    ) -> Result<Tensor<R>>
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
            + UnaryOps<R>
            + ConditionalOps<R>
            + IndexingOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + DequantOps<R>
            + KvCacheOps<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + DequantOps<R> + MatmulOps<R> + IndexingOps<R>,
    {
        let batch = encoder_out.shape()[0];
        if batch != 1 {
            return Err(Error::ModelError {
                reason: format!("detect_language currently supports batch=1, got batch={batch}"),
            });
        }

        let mut cache = self.new_cache();
        let prefix = Tensor::<R>::from_slice(&[sot_token as i64], &[1, 1], encoder_out.device())?;
        self.decoder
            .forward_with_cache(client, &prefix, encoder_out, 0, &mut cache)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{VOCAB, cpu_setup, tiny_encoder_out, tiny_model};

    #[test]
    fn detect_language_logits_preserves_order_and_matches_detect_language() {
        let (client, device) = cpu_setup();
        let model = tiny_model(&device);
        let encoder_out = tiny_encoder_out(&device, 4, 17);
        let candidates = [7u32, 2, 10, 4];

        let scored = model
            .detect_language_logits(&client, &encoder_out, 0, &candidates)
            .expect("detect_language_logits");
        assert_eq!(scored.len(), candidates.len());
        let ids: Vec<u32> = scored.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, candidates);

        let mut best: Option<(u32, f32)> = None;
        for &(id, logit) in &scored {
            assert!(logit.is_finite());
            if best.is_none_or(|(_, best_logit)| logit > best_logit) {
                best = Some((id, logit));
            }
        }
        let argmax = best.expect("non-empty candidates").0;
        let picked = model
            .detect_language(&client, &encoder_out, 0, &candidates)
            .expect("detect_language");
        assert_eq!(argmax, picked);

        assert!(
            model
                .detect_language_logits(&client, &encoder_out, 0, &[])
                .is_err()
        );
        assert!(
            model
                .detect_language_logits(&client, &encoder_out, 0, &[VOCAB as u32])
                .is_err()
        );
    }
}
