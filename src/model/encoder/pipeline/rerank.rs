//! End-to-end cross-encoder reranking pipeline.

use super::super::config::{ArchFamily, DEFAULT_MAX_TOKENS_PER_FORWARD};
use super::super::model::pooling::pool_padded;
use super::super::model::{ClassifierHead, Encoder, EncoderClient, Pooling};
use super::batch::{padded_sub_batches, seq_len_bucket};
use crate::error::{Error, Result};
use crate::quant::traits::DequantOps;
use numr::dtype::DType;
use numr::ops::{IndexingOps, ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;
use splintr::{AnyTokenizer, PolicyError};

/// Single scored document returned by [`RerankerPipeline::rerank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankResult {
    /// Original index into the input `docs` slice.
    pub index: usize,
    /// Raw classifier logit before sigmoid.
    pub logit: f32,
    /// Relevance probability `1 / (1 + exp(-logit))`.
    pub score: f32,
}

/// Resolved pair-wrapping template for one `score_pairs` call.
enum PairTemplate {
    Policy { overhead: usize },
    XlmRoberta { bos: u32, eos: u32 },
}

impl PairTemplate {
    fn overhead(&self) -> usize {
        match self {
            Self::Policy { overhead } => *overhead,
            Self::XlmRoberta { .. } => 4, // <s> q </s></s> d </s>
        }
    }
}

/// Tokenized `(query, document)` pair ready for padded batching.
#[derive(Debug)]
struct EncodedPair {
    ids: Vec<u32>,
    token_types: Vec<i64>,
}

/// End-to-end cross-encoder reranking pipeline.
///
/// Encodes `(query, doc)` pairs jointly through an [`Encoder`] with
/// `Pooling::Cls`, projects the `[CLS]` hidden state through a
/// [`ClassifierHead`], and returns raw logits or sigmoid-scored rankings.
pub struct RerankerPipeline<R: Runtime> {
    pub(super) encoder: Encoder<R>,
    pub(super) head: ClassifierHead<R>,
    pub(super) tokenizer: AnyTokenizer,
    pub(super) device: R::Device,
}

impl<R: Runtime<DType = DType>> RerankerPipeline<R> {
    /// Create a reranking pipeline from an encoder, classifier head, tokenizer, and device.
    pub fn new(
        mut encoder: Encoder<R>,
        head: ClassifierHead<R>,
        tokenizer: AnyTokenizer,
        device: R::Device,
    ) -> Self {
        encoder.set_pooling(Pooling::Cls);
        Self {
            encoder,
            head,
            tokenizer,
            device,
        }
    }

    /// Score a single `(query, doc)` pair, returning the raw logit.
    pub fn score_pair<C>(&self, client: &C, query: &str, doc: &str) -> Result<f32>
    where
        C: EncoderClient<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + IndexingOps<R> + DequantOps<R>,
    {
        let scores = self.score_pairs(client, query, &[doc])?;
        scores.into_iter().next().ok_or_else(|| Error::ModelError {
            reason: "reranker returned empty logits for single pair".into(),
        })
    }

    /// Score a query against multiple documents, returning raw logits in input order.
    pub fn score_pairs<C>(&self, client: &C, query: &str, docs: &[&str]) -> Result<Vec<f32>>
    where
        C: EncoderClient<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + IndexingOps<R> + DequantOps<R>,
    {
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let cfg = self.encoder.config();
        let max_seq = cfg.max_position_embeddings;
        let template = self.resolve_pair_template()?;
        let use_token_types = self.use_token_types();
        let q_raw = self.tokenizer.encode_raw(query);
        let pairs: Vec<EncodedPair> = docs
            .iter()
            .map(|doc| {
                self.encode_pair_ids(
                    &template,
                    &q_raw,
                    &self.tokenizer.encode_raw(doc),
                    max_seq,
                    use_token_types,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let budget = cfg
            .max_tokens_per_forward
            .unwrap_or(DEFAULT_MAX_TOKENS_PER_FORWARD);
        let lens: Vec<usize> = pairs.iter().map(|p| p.ids.len()).collect();
        let mut logits = Vec::with_capacity(pairs.len());
        for range in padded_sub_batches(&lens, max_seq, budget) {
            logits.append(&mut self.score_padded_batch(client, &pairs[range])?);
        }
        Ok(logits)
    }

    /// Score and rank documents descending by sigmoid relevance score.
    ///
    /// Ties preserve input order (`index` ascending).
    pub fn rerank<C>(&self, client: &C, query: &str, docs: &[&str]) -> Result<Vec<RerankResult>>
    where
        C: EncoderClient<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + IndexingOps<R> + DequantOps<R>,
    {
        let logits = self.score_pairs(client, query, docs)?;
        let mut results: Vec<RerankResult> = logits
            .into_iter()
            .enumerate()
            .map(|(index, logit)| RerankResult {
                index,
                logit,
                score: sigmoid_f32(logit),
            })
            .collect();
        sort_rerank_results(&mut results);
        Ok(results)
    }

    fn use_token_types(&self) -> bool {
        self.encoder.config().arch_family != ArchFamily::XlmRoberta
            && self.encoder.token_type_table.is_some()
    }

    /// Resolve pair template overhead and fallback special token IDs once per batch.
    fn resolve_pair_template(&self) -> Result<PairTemplate> {
        let policy = self.tokenizer.policy();
        let arch = self.encoder.config().arch_family;

        match policy.apply_pair(&[], &[]) {
            Ok(empty) => Ok(PairTemplate::Policy {
                overhead: empty.len(),
            }),
            Err(PolicyError::NoPairTemplate) if arch == ArchFamily::XlmRoberta => {
                let bos = policy
                    .leading_special()
                    .or_else(|| policy.special_token_id("<s>"))
                    .ok_or_else(|| Error::ModelError {
                        reason: "XLM-RoBERTa tokenizer missing <s> BOS token".into(),
                    })?;
                let eos = policy
                    .eos_token_id()
                    .or_else(|| policy.special_token_id("</s>"))
                    .ok_or_else(|| Error::ModelError {
                        reason: "XLM-RoBERTa tokenizer missing </s> EOS token".into(),
                    })?;
                Ok(PairTemplate::XlmRoberta { bos, eos })
            }
            Err(PolicyError::NoPairTemplate) => Err(Error::ModelError {
                reason: "tokenizer defines no pair template for cross-encoder reranking".into(),
            }),
            Err(err) => Err(Error::ModelError {
                reason: format!("tokenizer pair template error: {err}"),
            }),
        }
    }

    /// Wrap and truncate `(q_ids, d_ids)` to fit `max_seq` while keeping special tokens intact.
    fn encode_pair_ids(
        &self,
        template: &PairTemplate,
        q_raw: &[u32],
        d_raw: &[u32],
        max_seq: usize,
        use_token_types: bool,
    ) -> Result<EncodedPair> {
        let overhead = template.overhead();
        if max_seq < overhead {
            return Err(Error::ModelError {
                reason: format!(
                    "max_position_embeddings ({max_seq}) is smaller than pair template overhead \
                     ({overhead})"
                ),
            });
        }
        let budget = max_seq - overhead;
        let (q_len, d_len) = truncate_pair_lengths(q_raw.len(), d_raw.len(), budget);
        let q = &q_raw[..q_len];
        let d = &d_raw[..d_len];

        let (ids, seg0_len) =
            match template {
                PairTemplate::Policy { .. } => {
                    let ids = self.tokenizer.policy().apply_pair(q, d).map_err(|err| {
                        Error::ModelError {
                            reason: format!("tokenizer pair template error: {err}"),
                        }
                    })?;
                    // BERT pair layout is `[CLS] q [SEP] d [SEP]`; segment 0 spans `[CLS] q [SEP]`.
                    let seg0_len = match self.encoder.config().arch_family {
                        ArchFamily::XlmRoberta => ids.len(),
                        _ => (q.len() + 2).min(ids.len()),
                    };
                    (ids, seg0_len)
                }
                PairTemplate::XlmRoberta { bos, eos } => {
                    let mut ids = Vec::with_capacity(q.len() + d.len() + 4);
                    ids.push(*bos);
                    ids.extend_from_slice(q);
                    ids.push(*eos);
                    ids.push(*eos);
                    ids.extend_from_slice(d);
                    ids.push(*eos);
                    let seg0_len = ids.len();
                    (ids, seg0_len)
                }
            };

        let token_types = if use_token_types {
            let mut tt = Vec::with_capacity(ids.len());
            tt.resize(seg0_len, 0i64);
            tt.resize(ids.len(), 1i64);
            tt
        } else {
            Vec::new()
        };

        Ok(EncodedPair { ids, token_types })
    }

    fn score_padded_batch<C>(&self, client: &C, pairs: &[EncodedPair]) -> Result<Vec<f32>>
    where
        C: EncoderClient<R>,
        R::Client: TensorOps<R> + ScalarOps<R> + IndexingOps<R> + DequantOps<R>,
    {
        let cfg = self.encoder.config();
        let raw_max = pairs.iter().map(|p| p.ids.len()).max().unwrap_or(0);
        if raw_max == 0 {
            return Ok(vec![0.0; pairs.len()]);
        }
        let max_len = seq_len_bucket(raw_max, cfg.max_position_embeddings);
        let batch_size = pairs.len();

        let use_token_types = self.use_token_types();
        let mut flat_ids = Vec::with_capacity(batch_size * max_len);
        let mut flat_mask = Vec::with_capacity(batch_size * max_len);
        let mut flat_types = if use_token_types {
            Vec::with_capacity(batch_size * max_len)
        } else {
            Vec::new()
        };
        for p in pairs {
            let real = p.ids.len();
            flat_ids.extend(p.ids.iter().map(|&t| i64::from(t)));
            flat_ids.extend(std::iter::repeat_n(cfg.padding_token_id, max_len - real));
            flat_mask.extend(std::iter::repeat_n(1.0f32, real));
            flat_mask.extend(std::iter::repeat_n(0.0f32, max_len - real));
            if use_token_types {
                flat_types.extend_from_slice(&p.token_types);
                flat_types.extend(std::iter::repeat_n(0i64, max_len - real));
            }
        }

        let input_ids = Tensor::<R>::from_slice(&flat_ids, &[batch_size, max_len], &self.device)?;
        let attention_mask =
            Tensor::<R>::from_slice(&flat_mask, &[batch_size, max_len], &self.device)?;
        let tt_tensor = if use_token_types {
            Some(Tensor::<R>::from_slice(
                &flat_types,
                &[batch_size, max_len],
                &self.device,
            )?)
        } else {
            None
        };

        let hidden = self.encoder.encode_inference_with_token_types(
            client,
            &input_ids,
            Some(&attention_mask),
            tt_tensor.as_ref(),
        )?;
        let cls = pool_padded(client, &hidden, Some(&attention_mask), Pooling::Cls, None)?;
        let logits = self.head.forward(client, &cls)?;
        Ok(logits.to_vec())
    }

    /// Returns a reference to the underlying encoder model.
    pub fn encoder(&self) -> &Encoder<R> {
        &self.encoder
    }

    /// Returns a reference to the tokenizer.
    pub fn tokenizer(&self) -> &AnyTokenizer {
        &self.tokenizer
    }
}

/// Truncate the longer sequence repeatedly until `q_len + d_len <= budget`.
fn truncate_pair_lengths(mut q_len: usize, mut d_len: usize, budget: usize) -> (usize, usize) {
    while q_len + d_len > budget {
        if q_len > d_len {
            q_len -= 1;
        } else {
            d_len -= 1;
        }
    }
    (q_len, d_len)
}

fn sort_rerank_results(results: &mut [RerankResult]) {
    results.sort_by(|a, b| {
        a.score
            .is_nan()
            .cmp(&b.score.is_nan())
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.index.cmp(&b.index))
    });
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::format::gguf::value::GgufValue;
    use crate::format::{GgufMetadata, extract_gguf_vocab};
    use crate::model::encoder::config::EncoderConfig;
    use crate::nn::Linear;
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;
    use splintr::Tokenize;

    fn bert_tokenizer() -> AnyTokenizer {
        let mut metadata = GgufMetadata::default();
        metadata.kv.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("bert".into()),
        );
        metadata.kv.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "q", "d", "x"]
                    .iter()
                    .map(|t| GgufValue::String((*t).to_string()))
                    .collect(),
            ),
        );
        let vocab = extract_gguf_vocab(&metadata).unwrap();
        splintr::from_gguf_vocab(vocab).unwrap()
    }

    fn xlmr_tokenizer() -> AnyTokenizer {
        let mut metadata = GgufMetadata::default();
        metadata.kv.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("t5".into()),
        );
        metadata.kv.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                ["<s>", "<pad>", "</s>", "<unk>", "▁q", "▁d", "▁x"]
                    .iter()
                    .map(|t| GgufValue::String((*t).to_string()))
                    .collect(),
            ),
        );
        metadata.kv.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(
                [3i32, 3, 3, 3, 1, 1, 1]
                    .iter()
                    .map(|&t| GgufValue::Int32(t))
                    .collect(),
            ),
        );
        metadata
            .kv
            .insert("tokenizer.ggml.bos_token_id".into(), GgufValue::Uint32(0));
        metadata
            .kv
            .insert("tokenizer.ggml.eos_token_id".into(), GgufValue::Uint32(2));
        metadata
            .kv
            .insert("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true));
        metadata
            .kv
            .insert("tokenizer.ggml.add_eos_token".into(), GgufValue::Bool(true));
        let vocab = extract_gguf_vocab(&metadata).unwrap();
        splintr::from_gguf_vocab(vocab).unwrap()
    }

    fn build_reranker(
        tokenizer: AnyTokenizer,
        arch_family: ArchFamily,
        max_pos: usize,
        with_token_types: bool,
    ) -> (RerankerPipeline<CpuRuntime>, numr::runtime::cpu::CpuClient) {
        let (client, device) = cpu_setup();
        let vocab = tokenizer.vocab_size();
        let hidden = 8usize;
        let config = EncoderConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
            max_position_embeddings: max_pos,
            arch_family,
            padding_token_id: if arch_family == ArchFamily::XlmRoberta {
                1
            } else {
                0
            },
            ..Default::default()
        };

        let mut word_emb = vec![0.0f32; vocab * hidden];
        for tok in 0..vocab {
            let s = ((tok % 7) + 1) as f32 * 0.07;
            for d in 0..hidden {
                word_emb[tok * hidden + d] = s * (d as f32 - 3.5);
            }
        }
        let mut pos_emb = vec![0.0f32; max_pos * hidden];
        for p in 0..max_pos {
            let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
            for d in 0..hidden {
                pos_emb[p * hidden + d] = sign * (p as f32 + 1.0) * 0.02 * (d as f32 - 3.0);
            }
        }

        let d = &device;
        let encoder = Encoder::from_weights(config, Pooling::Cls, |name| match name {
            "embeddings.word_embeddings.weight" => {
                Ok(Tensor::from_slice(&word_emb, &[vocab, hidden], d).unwrap())
            }
            "embeddings.position_embeddings.weight" => {
                Ok(Tensor::from_slice(&pos_emb, &[max_pos, hidden], d).unwrap())
            }
            "embeddings.token_type_embeddings.weight" if with_token_types => {
                let mut tt = vec![0.0f32; 2 * hidden];
                for i in 0..hidden {
                    tt[i] = 0.01 * i as f32;
                    tt[hidden + i] = -0.05 * i as f32;
                }
                Ok(Tensor::from_slice(&tt, &[2, hidden], d).unwrap())
            }
            "embeddings.layer_norm.weight" => {
                Ok(Tensor::from_slice(&[1.0f32; 8], &[8], d).unwrap())
            }
            "embeddings.layer_norm.bias" => Ok(Tensor::from_slice(&[0.0f32; 8], &[8], d).unwrap()),
            n if n.ends_with("query.weight")
                || n.ends_with("key.weight")
                || n.ends_with("value.weight")
                || n.ends_with("attention.output.dense.weight") =>
            {
                Ok(Tensor::from_slice(&vec![0.03f32; 8 * 8], &[8, 8], d).unwrap())
            }
            n if n.ends_with("bias") => {
                let len = if n.ends_with("intermediate.dense.bias") {
                    16
                } else {
                    8
                };
                Ok(Tensor::from_slice(&vec![0.0f32; len], &[len], d).unwrap())
            }
            n if n.ends_with("LayerNorm.weight") => {
                Ok(Tensor::from_slice(&[1.0f32; 8], &[8], d).unwrap())
            }
            n if n.ends_with("intermediate.dense.weight") => {
                Ok(Tensor::from_slice(&vec![0.02f32; 16 * 8], &[16, 8], d).unwrap())
            }
            n if n.ends_with("output.dense.weight") => {
                Ok(Tensor::from_slice(&vec![0.02f32; 8 * 16], &[8, 16], d).unwrap())
            }
            _ => Err(Error::ModelError {
                reason: format!("missing {name}"),
            }),
        })
        .unwrap();

        let out_w = Tensor::from_slice(&[0.3f32, -0.2, 0.5, 0.1, -0.4, 0.6, -0.1, 0.2], &[1, 8], d)
            .unwrap();
        let out_b = Tensor::from_slice(&[0.05f32], &[1], d).unwrap();
        let head = ClassifierHead::new(None, Linear::new(out_w, Some(out_b), false));
        (
            RerankerPipeline::new(encoder, head, tokenizer, device),
            client,
        )
    }

    #[test]
    fn bert_pair_wrapping_keeps_special_tokens_through_truncation() {
        let tok = bert_tokenizer();
        let cls = tok.special_token_id("[CLS]").unwrap();
        let sep = tok.special_token_id("[SEP]").unwrap();
        let (pipe, _client) = build_reranker(tok, ArchFamily::Bert, 12, true);

        let q = pipe.tokenizer().encode_raw("q q q q q q q q");
        let d = pipe.tokenizer().encode_raw("d d d d d d d d");
        let template = pipe.resolve_pair_template().unwrap();
        let pair = pipe.encode_pair_ids(&template, &q, &d, 12, true).unwrap();

        assert_eq!(pair.ids.len(), 12);
        assert_eq!(pair.ids[0], cls);
        assert_eq!(pair.ids[pair.ids.len() - 1], sep);
        assert_eq!(pair.ids.iter().filter(|&&id| id == sep).count(), 2);
        assert_eq!(pair.token_types.len(), 12);
        assert_eq!(pair.token_types[0], 0);
        assert_eq!(pair.token_types[11], 1);
    }

    #[test]
    fn xlmr_pair_wrapping_uses_double_eos_and_truncates() {
        let tok = xlmr_tokenizer();
        let bos = tok.special_token_id("<s>").unwrap();
        let eos = tok.special_token_id("</s>").unwrap();
        let (pipe, _client) = build_reranker(tok, ArchFamily::XlmRoberta, 12, false);

        let q = pipe.tokenizer().encode_raw("q q q q q q");
        let d = pipe.tokenizer().encode_raw("d d d d d d");
        let template = pipe.resolve_pair_template().unwrap();
        let pair = pipe.encode_pair_ids(&template, &q, &d, 12, false).unwrap();

        assert_eq!(pair.ids.len(), 12);
        assert_eq!(pair.ids[0], bos);
        assert_eq!(pair.ids[pair.ids.len() - 1], eos);
        assert!(pair.ids.windows(2).any(|w| w == [eos, eos]));
        assert_eq!(pair.ids.iter().filter(|&&id| id == eos).count(), 3);
        assert!(pair.token_types.is_empty());
    }

    #[test]
    fn max_seq_below_overhead_returns_model_error() {
        let tok = bert_tokenizer();
        let (pipe, _client) = build_reranker(tok, ArchFamily::Bert, 12, true);
        let template = pipe.resolve_pair_template().unwrap();
        let q = pipe.tokenizer().encode_raw("q");
        let d = pipe.tokenizer().encode_raw("d");
        let err = pipe
            .encode_pair_ids(&template, &q, &d, template.overhead() - 1, true)
            .unwrap_err();
        assert!(matches!(err, Error::ModelError { .. }));
        assert!(err.to_string().contains("pair template overhead"));
    }

    #[test]
    fn nan_scores_sort_last() {
        let mut results = vec![
            RerankResult {
                index: 0,
                logit: f32::NAN,
                score: f32::NAN,
            },
            RerankResult {
                index: 1,
                logit: 0.0,
                score: 0.5,
            },
            RerankResult {
                index: 2,
                logit: -100.0,
                score: 0.0,
            },
            RerankResult {
                index: 3,
                logit: 2.0,
                score: sigmoid_f32(2.0),
            },
            RerankResult {
                index: 4,
                logit: -f32::NAN,
                score: -f32::NAN,
            },
        ];
        sort_rerank_results(&mut results);
        let order: Vec<usize> = results.iter().map(|r| r.index).collect();
        assert_eq!(order, vec![3, 1, 2, 0, 4]);
    }

    #[test]
    fn score_pair_matches_score_pairs_and_rerank_sorts_desc() {
        let (pipe, client) = build_reranker(bert_tokenizer(), ArchFamily::Bert, 64, true);
        let docs = ["d", "d d d", "x"];
        let batch = pipe.score_pairs(&client, "q", &docs).unwrap();
        assert_eq!(batch.len(), docs.len());

        for (i, doc) in docs.iter().enumerate() {
            let single = pipe.score_pair(&client, "q", doc).unwrap();
            assert!(
                (single - batch[i]).abs() < 1e-5,
                "doc {i}: {single} vs {}",
                batch[i]
            );
        }

        let ranked = pipe.rerank(&client, "q", &docs).unwrap();
        assert_eq!(ranked.len(), docs.len());
        for w in ranked.windows(2) {
            assert!(w[0].score >= w[1].score);
            if w[0].score == w[1].score {
                assert!(w[0].index < w[1].index);
            }
        }
        for r in &ranked {
            let expected = 1.0 / (1.0 + (-r.logit).exp());
            assert!((r.score - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn empty_docs_returns_empty() {
        let (pipe, client) = build_reranker(bert_tokenizer(), ArchFamily::Bert, 64, true);
        assert!(pipe.score_pairs(&client, "q", &[]).unwrap().is_empty());
        assert!(pipe.rerank(&client, "q", &[]).unwrap().is_empty());
    }

    #[test]
    fn padded_batch_matches_solo_score() {
        let (pipe, client) = build_reranker(bert_tokenizer(), ArchFamily::Bert, 64, true);
        let solo = pipe.score_pair(&client, "q", "d").unwrap();
        let long_doc = "x ".repeat(20);
        let batch = pipe.score_pairs(&client, "q", &["d", &long_doc]).unwrap();
        assert!(
            (solo - batch[0]).abs() < 1e-5,
            "pad contamination: solo={solo}, batched={}",
            batch[0]
        );
    }
}
