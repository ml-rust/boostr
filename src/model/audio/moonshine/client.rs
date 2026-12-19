//! Client trait alias for the Moonshine v2 Streaming encoder/decoder stack.

use crate::ops::KvCacheOps;
use crate::quant::traits::{DequantOps, QuantMatmulOps};
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConditionalOps, ConvOps, IndexingOps, MatmulOps, NormalizationOps,
    ReduceOps, ScalarOps, ShapeOps, TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};

/// Client trait alias covering every op used across Moonshine v2 Streaming
/// (frontend, encoder, cached decoder, quantized projections, and KV cache).
pub trait MoonshineClient<R: Runtime<DType = DType>>:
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

impl<R, C> MoonshineClient<R> for C
where
    R: Runtime<DType = DType>,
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
