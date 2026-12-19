//! Static token-embedding pipeline (Model2Vec / Potion).
//!
//! Computes text embeddings without transformer layers:
//! tokenize → drop configured/out-of-bounds IDs → gather rows from the
//! `[vocab_size, dim]` `embeddings` table → mean pool → optional L2 normalize.

use super::embed::{EmbedPrefixes, apply_prefix};
use crate::error::{Error, Result};
use crate::nn::VarMap;
use numr::dtype::DType;
use numr::ops::{IndexingOps, NormalizationOps, ReduceOps, TypeConversionOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use splintr::AnyTokenizer;
use std::path::Path;

const DEFAULT_EPS: f32 = 1e-12;
const DROP_TOKEN_CANDIDATES: [&str; 4] = ["[UNK]", "[PAD]", "<unk>", "<pad>"];

/// Configuration for [`StaticEmbeddingPipeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticEmbeddingConfig {
    /// Apply L2 normalization after mean pooling.
    pub normalize: bool,
    /// Token IDs ignored before lookup (for example `[UNK]` and `[PAD]`).
    pub drop_token_ids: Vec<u32>,
    /// Optional cap on kept tokens before lookup.
    pub max_tokens: Option<usize>,
    /// Lower bound on the L2 norm when `normalize` is enabled.
    pub eps: f32,
}

impl Default for StaticEmbeddingConfig {
    fn default() -> Self {
        Self {
            normalize: true,
            drop_token_ids: Vec::new(),
            max_tokens: None,
            eps: DEFAULT_EPS,
        }
    }
}

/// Optional subset of a Model2Vec `config.json`.
#[derive(Debug, serde::Deserialize)]
struct RawStaticConfig {
    normalize: Option<bool>,
}

/// Runtime- and dtype-agnostic static embedding pipeline.
///
/// Loads a `[vocab_size, dim]` `embeddings` matrix from `model.safetensors`,
/// a tokenizer from `tokenizer.json`, and optional `normalize` setting from
/// `config.json`.
pub struct StaticEmbeddingPipeline<R: Runtime> {
    embeddings: Tensor<R>,
    tokenizer: AnyTokenizer,
    device: R::Device,
    config: StaticEmbeddingConfig,
    prefixes: EmbedPrefixes,
}

impl<R: Runtime<DType = DType>> StaticEmbeddingPipeline<R> {
    /// Construct a pipeline from an in-memory `[vocab_size, dim]` table.
    pub fn new(
        embeddings: Tensor<R>,
        tokenizer: AnyTokenizer,
        device: R::Device,
        config: StaticEmbeddingConfig,
    ) -> Result<Self> {
        let shape = embeddings.shape();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Err(Error::ModelError {
                reason: format!(
                    "static embeddings must be a non-empty 2D [vocab_size, dim] tensor, got shape {shape:?}"
                ),
            });
        }
        if !embeddings.dtype().is_float() {
            return Err(Error::ModelError {
                reason: format!(
                    "static embeddings must have a floating dtype, got {:?}",
                    embeddings.dtype()
                ),
            });
        }
        if !config.eps.is_finite() || config.eps <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "config.eps",
                reason: format!(
                    "expected finite positive value, got {}; pass a value > 0.0",
                    config.eps
                ),
            });
        }

        Ok(Self {
            embeddings,
            tokenizer,
            device,
            config,
            prefixes: EmbedPrefixes::default(),
        })
    }

    /// Load a static embedding model directory containing `model.safetensors`,
    /// `tokenizer.json`, and optional `config.json`.
    pub fn from_dir(dir: impl AsRef<Path>, device: R::Device) -> Result<Self> {
        let dir = dir.as_ref();
        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer =
            splintr::from_json_path(&tokenizer_path).map_err(|e| Error::ModelError {
                reason: format!(
                    "failed to load tokenizer.json from {}: {e}",
                    tokenizer_path.display()
                ),
            })?;

        let weights_path = dir.join("model.safetensors");
        let mut varmap = VarMap::<R>::from_safetensors(&weights_path, &device)?;
        let embeddings_weight = varmap
            .remove("embeddings")
            .ok_or_else(|| Error::ModelError {
                reason: format!("missing 'embeddings' tensor in {}", weights_path.display()),
            })?;
        let embeddings = embeddings_weight.as_tensor()?.clone();

        let normalize = read_normalize_flag(&dir.join("config.json"))?.unwrap_or(true);
        let drop_token_ids = resolve_drop_token_ids(&tokenizer);

        let config = StaticEmbeddingConfig {
            normalize,
            drop_token_ids,
            max_tokens: None,
            eps: DEFAULT_EPS,
        };
        Self::new(embeddings, tokenizer, device, config)
    }

    /// Load a static embedding model directory and cast `embeddings` to `dtype`.
    pub fn from_dir_with_dtype<C>(
        dir: impl AsRef<Path>,
        client: &C,
        device: R::Device,
        dtype: DType,
    ) -> Result<Self>
    where
        C: TypeConversionOps<R>,
    {
        if !dtype.is_float() {
            return Err(Error::ModelError {
                reason: format!("target static embedding dtype must be floating, got {dtype:?}"),
            });
        }
        let mut pipeline = Self::from_dir(dir, device)?;
        if pipeline.embeddings.dtype() != dtype {
            pipeline.embeddings = client
                .cast(&pipeline.embeddings, dtype)
                .map_err(Error::Numr)?;
        }
        Ok(pipeline)
    }

    /// Replace the pipeline configuration.
    pub fn with_config(mut self, config: StaticEmbeddingConfig) -> Self {
        self.config = config;
        self
    }

    /// Override L2 normalization.
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.config.normalize = normalize;
        self
    }

    /// Replace query and passage prefixes.
    pub fn with_prefixes(mut self, prefixes: EmbedPrefixes) -> Self {
        self.prefixes = prefixes;
        self
    }

    /// Set the prefix prepended by [`Self::embed_query`] and [`Self::embed_queries`].
    pub fn with_query_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefixes.query = Some(prefix.into());
        self
    }

    /// Set the prefix prepended by [`Self::embed_passage`] and [`Self::embed_passages`].
    pub fn with_passage_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefixes.passage = Some(prefix.into());
        self
    }

    /// Return the active configuration.
    pub fn config(&self) -> &StaticEmbeddingConfig {
        &self.config
    }

    /// Return configured query and passage prefixes.
    pub fn prefixes(&self) -> &EmbedPrefixes {
        &self.prefixes
    }

    /// Return a reference to the tokenizer.
    pub fn tokenizer(&self) -> &AnyTokenizer {
        &self.tokenizer
    }

    /// Return a reference to the `[vocab_size, dim]` embedding matrix.
    pub fn embeddings(&self) -> &Tensor<R> {
        &self.embeddings
    }

    /// Number of rows in the embedding matrix.
    pub fn vocab_size(&self) -> usize {
        self.embeddings.shape()[0]
    }

    /// Embedding vector dimension.
    pub fn dim(&self) -> usize {
        self.embeddings.shape()[1]
    }

    /// Storage and compute dtype of the embedding matrix.
    pub fn dtype(&self) -> DType {
        self.embeddings.dtype()
    }

    /// Tokenize and filter IDs according to `config.drop_token_ids`, table
    /// bounds, and `config.max_tokens`.
    fn filter_token_ids(&self, raw_ids: Vec<u32>) -> Vec<i64> {
        let vocab_size = self.vocab_size();
        let iter = raw_ids
            .into_iter()
            .filter(|id| (*id as usize) < vocab_size && !self.config.drop_token_ids.contains(id))
            .map(i64::from);
        match self.config.max_tokens {
            Some(limit) => iter.take(limit).collect(),
            None => iter.collect(),
        }
    }

    /// Embed a single text into a `[1, dim]` tensor in `self.dtype()`.
    pub fn embed_tensor<C>(&self, client: &C, text: &str) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R> + IndexingOps<R> + ReduceOps<R> + NormalizationOps<R>,
    {
        let ids = self.filter_token_ids(self.tokenizer.encode_raw(text));
        if ids.is_empty() {
            return Tensor::<R>::zeros(&[1, self.dim()], self.dtype(), &self.device)
                .map_err(Error::Numr);
        }

        let idx = Tensor::<R>::from_slice(&ids, &[ids.len()], &self.device)?;
        let rows = client
            .embedding_lookup(&self.embeddings, &idx)
            .map_err(Error::Numr)?;
        let pooled = client.mean(&rows, &[0], true).map_err(Error::Numr)?;
        if self.config.normalize {
            client
                .l2_normalize(&pooled, -1, self.config.eps)
                .map_err(Error::Numr)
        } else {
            Ok(pooled)
        }
    }

    /// Embed a query string into a `[1, dim]` tensor in `self.dtype()`.
    pub fn embed_query_tensor<C>(&self, client: &C, query: &str) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R> + IndexingOps<R> + ReduceOps<R> + NormalizationOps<R>,
    {
        let text = apply_prefix(self.prefixes.query.as_deref(), query);
        self.embed_tensor(client, text.as_ref())
    }

    /// Embed a passage string into a `[1, dim]` tensor in `self.dtype()`.
    pub fn embed_passage_tensor<C>(&self, client: &C, passage: &str) -> Result<Tensor<R>>
    where
        C: RuntimeClient<R> + IndexingOps<R> + ReduceOps<R> + NormalizationOps<R>,
    {
        let text = apply_prefix(self.prefixes.passage.as_deref(), passage);
        self.embed_tensor(client, text.as_ref())
    }

    /// Embed a single text and return its vector as `Vec<f32>`.
    pub fn embed_text<C>(&self, client: &C, text: &str) -> Result<Vec<f32>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let tensor = self.embed_tensor(client, text)?;
        if tensor.dtype() == DType::F32 {
            Ok(tensor.to_vec())
        } else {
            Ok(client
                .cast(&tensor, DType::F32)
                .map_err(Error::Numr)?
                .to_vec())
        }
    }

    /// Embed a query string, prepending `prefixes.query` when configured.
    pub fn embed_query<C>(&self, client: &C, query: &str) -> Result<Vec<f32>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let text = apply_prefix(self.prefixes.query.as_deref(), query);
        self.embed_text(client, text.as_ref())
    }

    /// Embed a passage string, prepending `prefixes.passage` when configured.
    pub fn embed_passage<C>(&self, client: &C, passage: &str) -> Result<Vec<f32>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let text = apply_prefix(self.prefixes.passage.as_deref(), passage);
        self.embed_text(client, text.as_ref())
    }

    /// Embed multiple texts into one `Vec<f32>` per input.
    pub fn embed_texts<C>(&self, client: &C, texts: &[&str]) -> Result<Vec<Vec<f32>>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.embed_text(client, text)?);
        }
        Ok(out)
    }

    /// Embed multiple queries, prepending `prefixes.query` when configured.
    pub fn embed_queries<C>(&self, client: &C, queries: &[&str]) -> Result<Vec<Vec<f32>>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let mut out = Vec::with_capacity(queries.len());
        for query in queries {
            out.push(self.embed_query(client, query)?);
        }
        Ok(out)
    }

    /// Embed multiple passages, prepending `prefixes.passage` when configured.
    pub fn embed_passages<C>(&self, client: &C, passages: &[&str]) -> Result<Vec<Vec<f32>>>
    where
        C: RuntimeClient<R>
            + IndexingOps<R>
            + ReduceOps<R>
            + NormalizationOps<R>
            + TypeConversionOps<R>,
    {
        let mut out = Vec::with_capacity(passages.len());
        for passage in passages {
            out.push(self.embed_passage(client, passage)?);
        }
        Ok(out)
    }
}

fn read_normalize_flag(path: &Path) -> Result<Option<bool>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(Error::ModelError {
                reason: format!("failed to read {}: {e}", path.display()),
            });
        }
    };
    let cfg: RawStaticConfig = serde_json::from_str(&text).map_err(|e| Error::ModelError {
        reason: format!("failed to parse {}: {e}", path.display()),
    })?;
    Ok(cfg.normalize)
}

fn resolve_drop_token_ids(tokenizer: &AnyTokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    for token in DROP_TOKEN_CANDIDATES {
        if let Some(id) = tokenizer.special_token_id(token)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::gguf::value::GgufValue;
    use crate::format::{GgufMetadata, extract_gguf_vocab};
    use crate::test_utils::cpu_setup;
    use numr::runtime::cpu::CpuRuntime;

    fn test_tokenizer() -> AnyTokenizer {
        let mut metadata = GgufMetadata::default();
        metadata.kv.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("bert".into()),
        );
        metadata.kv.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "open", "save"]
                    .iter()
                    .map(|t| GgufValue::String((*t).to_string()))
                    .collect(),
            ),
        );
        let vocab = extract_gguf_vocab(&metadata).expect("extract vocab");
        splintr::from_gguf_vocab(vocab).expect("build tokenizer")
    }

    #[test]
    fn static_embed_mean_and_l2_normalize_exact() {
        let (client, device) = cpu_setup();
        let tok = test_tokenizer();
        // Vocab: 0=[PAD], 1=[UNK], 2=[CLS], 3=[SEP], 4="open", 5="save"
        let table: Vec<f32> = vec![
            9.0, 9.0, 9.0, 9.0, // [PAD]
            8.0, 8.0, 8.0, 8.0, // [UNK]
            0.0, 0.0, 0.0, 0.0, // [CLS]
            0.0, 0.0, 0.0, 0.0, // [SEP]
            3.0, 0.0, 0.0, 0.0, // open
            0.0, 4.0, 0.0, 0.0, // save
        ];
        let emb = Tensor::<CpuRuntime>::from_slice(&table, &[6, 4], &device).unwrap();
        let cfg = StaticEmbeddingConfig {
            normalize: false,
            drop_token_ids: resolve_drop_token_ids(&tok),
            max_tokens: None,
            eps: DEFAULT_EPS,
        };
        let pipe = StaticEmbeddingPipeline::new(emb, tok, device, cfg).unwrap();

        let mean = pipe.embed_text(&client, "open save").unwrap();
        let expected_mean = [1.5f32, 2.0, 0.0, 0.0];
        for (a, b) in mean.iter().zip(expected_mean) {
            assert!((a - b).abs() < 1e-6, "got {mean:?}");
        }

        let norm_pipe = pipe.with_normalize(true);
        let normed = norm_pipe.embed_text(&client, "open save").unwrap();
        let expected_norm = [0.6f32, 0.8, 0.0, 0.0];
        for (a, b) in normed.iter().zip(expected_norm) {
            assert!((a - b).abs() < 1e-6, "got {normed:?}");
        }
    }

    #[test]
    fn static_embed_empty_and_all_dropped_return_zero() {
        let (client, device) = cpu_setup();
        let tok = test_tokenizer();
        let table = vec![1.0f32; 6 * 3];
        let emb = Tensor::<CpuRuntime>::from_slice(&table, &[6, 3], &device).unwrap();
        let cfg = StaticEmbeddingConfig {
            normalize: true,
            drop_token_ids: vec![0, 1, 4],
            max_tokens: None,
            eps: DEFAULT_EPS,
        };
        let pipe = StaticEmbeddingPipeline::new(emb, tok, device, cfg).unwrap();

        assert_eq!(pipe.embed_text(&client, "").unwrap(), vec![0.0, 0.0, 0.0]);
        assert_eq!(
            pipe.embed_text(&client, "open").unwrap(),
            vec![0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn static_embed_filters_drop_ids_and_oob_ids() {
        let (_client, device) = cpu_setup();
        let tok = test_tokenizer();
        // Table has only 5 rows, so token id 5 ("save") is out of bounds.
        let table = vec![0.5f32; 5 * 2];
        let emb = Tensor::<CpuRuntime>::from_slice(&table, &[5, 2], &device).unwrap();
        let cfg = StaticEmbeddingConfig {
            normalize: true,
            drop_token_ids: vec![0, 1],
            max_tokens: None,
            eps: DEFAULT_EPS,
        };
        let pipe = StaticEmbeddingPipeline::new(emb, tok, device, cfg).unwrap();

        let kept = pipe.filter_token_ids(vec![0, 1, 4, 5, 99]);
        assert_eq!(kept, vec![4]);
    }

    #[test]
    fn static_embed_runs_in_f64() {
        let (client, device) = cpu_setup();
        let tok = test_tokenizer();
        let table: Vec<f64> = vec![
            0.0, 0.0, // [PAD]
            0.0, 0.0, // [UNK]
            0.0, 0.0, // [CLS]
            0.0, 0.0, // [SEP]
            3.0, 0.0, // open
            0.0, 4.0, // save
        ];
        let emb = Tensor::<CpuRuntime>::from_slice(&table, &[6, 2], &device).unwrap();
        let pipe = StaticEmbeddingPipeline::new(emb, tok, device, StaticEmbeddingConfig::default())
            .unwrap();

        let out = pipe.embed_tensor(&client, "open save").unwrap();
        assert_eq!(out.dtype(), DType::F64);
        assert_eq!(out.shape(), &[1, 2]);
        let vals: Vec<f64> = out.to_vec();
        assert!((vals[0] - 0.6).abs() < 1e-12, "got {vals:?}");
        assert!((vals[1] - 0.8).abs() < 1e-12, "got {vals:?}");
    }
}
