//! High-level text → embedding pipeline.
//!
//! Combines tokenization with encoder forward pass for one-call embedding.
//!
//! ```ignore
//! let pipeline = EmbeddingPipeline::new(encoder, tokenizer, device);
//! let embeddings = pipeline.embed_text(&client, "Hello world")?; // Vec<f32>
//! let batch = pipeline.embed_texts(&client, &["Hello", "World"])?; // Vec<Vec<f32>>
//! ```

pub(crate) mod batch;
mod embed;
mod load;
mod rerank;
mod rerank_load;
mod static_embed;
mod varlen;

pub use embed::{EmbedPrefixes, EmbeddingPipeline};
pub use rerank::{RerankResult, RerankerPipeline};
pub use static_embed::{StaticEmbeddingConfig, StaticEmbeddingPipeline};
