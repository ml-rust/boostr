//! Whisper: the encoder, the decoder, the full model, and the checkpoint loader.

pub mod whisper;
pub mod whisper_decoder;
pub mod whisper_loader;
pub mod whisper_model;

use crate::ops::KvCacheOps;
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use numr::ops::{
    ActivationOps, BinaryOps, ConditionalOps, ConvOps, IndexingOps, MatmulOps, NormalizationOps,
    ReduceOps, ScalarOps, ShapeOps, TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};

/// Client trait alias covering every op used across [`WhisperModel`]
/// (encoder, cached decoder, quantized projections, and KV cache).
pub trait WhisperClient<R: Runtime>:
    RuntimeClient<R>
    + TensorOps<R>
    + ScalarOps<R>
    + MatmulOps<R>
    + BinaryOps<R>
    + ActivationOps<R>
    + NormalizationOps<R>
    + ConvOps<R>
    + ReduceOps<R>
    + ShapeOps<R>
    + UnaryOps<R>
    + ConditionalOps<R>
    + IndexingOps<R>
    + TypeConversionOps<R>
    + QuantMatmulOps<R>
    + DequantOps<R>
    + KvCacheOps<R>
{
}

impl<R, C> WhisperClient<R> for C
where
    R: Runtime,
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
        + UnaryOps<R>
        + ConditionalOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + QuantMatmulOps<R>
        + DequantOps<R>
        + KvCacheOps<R>,
{
}

pub use whisper::WhisperEncoder;
pub use whisper_decoder::{
    CrossAttentionCapture, DecoderCache, DecoderLayerCache, WhisperDecoder, WhisperDecoderLayer,
};
pub use whisper_loader::WhisperCheckpoint;
pub use whisper_model::{CrossAttentionWeights, GenerateOptions, WhisperModel, alignment_matrix};
