//! CUDA implementation of GatedDeltaNetOps
//!
//! `gdn_step` runs the fused kernel in `gdn_step` when the call fits it
//! (F32, one token, `S_k` in {32, 64, 128}) and delegates to impl_generic
//! otherwise. `gdn_step_from_conv` does the same with the kernel in
//! `gdn_step_from_conv`, which also absorbs the split, L2 norm, head tiling
//! and gate chain. `gdn_chunk_prefill` and `gdn_chunk_backward` delegate to
//! impl_generic: batched matmul, elementwise ops and numr's batched
//! triangular solve, all native on this backend.

use crate::error::Result;
use crate::ops::cuda::architecture::gdn_step::{gdn_step_fused, supports};
use crate::ops::cuda::architecture::gdn_step_from_conv::{
    causal_conv1d_silu_step_inplace_fused, gdn_step_from_conv_fused,
    gdn_step_from_conv_inplace_fused, supports_from_conv,
};
use crate::ops::impl_generic::architecture::gated_delta_net::{
    causal_conv1d_silu_step_inplace_impl, check_gdn_conv_shapes, check_gdn_shapes,
    gdn_chunk_backward_impl, gdn_chunk_prefill_impl, gdn_step_from_conv_impl,
    gdn_step_from_conv_inplace_impl, gdn_step_impl,
};
use crate::ops::traits::architecture::gated_delta_net::{GatedDeltaNetOps, GdnGrads};
use numr::dtype::DType;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

impl GatedDeltaNetOps<CudaRuntime> for CudaClient {
    fn gdn_step(
        &self,
        q: &Tensor<CudaRuntime>,
        k: &Tensor<CudaRuntime>,
        v: &Tensor<CudaRuntime>,
        g: &Tensor<CudaRuntime>,
        beta: &Tensor<CudaRuntime>,
        state: &Tensor<CudaRuntime>,
    ) -> Result<(Tensor<CudaRuntime>, Tensor<CudaRuntime>)> {
        let dims = check_gdn_shapes(q, k, v, g, beta, state)?;
        let one_dtype = [q, k, v, g, beta, state]
            .iter()
            .all(|t| t.dtype() == state.dtype());
        if one_dtype && supports(&dims, state.dtype()) {
            return gdn_step_fused(self, q, k, v, g, beta, state);
        }
        gdn_step_impl(self, q, k, v, g, beta, state)
    }

    fn gdn_chunk_prefill(
        &self,
        q: &Tensor<CudaRuntime>,
        k: &Tensor<CudaRuntime>,
        v: &Tensor<CudaRuntime>,
        g: &Tensor<CudaRuntime>,
        beta: &Tensor<CudaRuntime>,
        state: &Tensor<CudaRuntime>,
        segment_ids: Option<&Tensor<CudaRuntime>>,
        chunk_size: usize,
    ) -> Result<(Tensor<CudaRuntime>, Tensor<CudaRuntime>)> {
        gdn_chunk_prefill_impl(self, q, k, v, g, beta, state, segment_ids, chunk_size)
    }

    fn gdn_chunk_backward(
        &self,
        q: &Tensor<CudaRuntime>,
        k: &Tensor<CudaRuntime>,
        v: &Tensor<CudaRuntime>,
        g: &Tensor<CudaRuntime>,
        beta: &Tensor<CudaRuntime>,
        state: &Tensor<CudaRuntime>,
        segment_ids: Option<&Tensor<CudaRuntime>>,
        d_o: &Tensor<CudaRuntime>,
        d_state_final: Option<&Tensor<CudaRuntime>>,
        chunk_size: usize,
    ) -> Result<GdnGrads<CudaRuntime>> {
        gdn_chunk_backward_impl(
            self,
            q,
            k,
            v,
            g,
            beta,
            state,
            segment_ids,
            d_o,
            d_state_final,
            chunk_size,
        )
    }

    fn gdn_step_from_conv(
        &self,
        qkv: &Tensor<CudaRuntime>,
        alpha_raw: &Tensor<CudaRuntime>,
        beta_raw: &Tensor<CudaRuntime>,
        dt_bias: &Tensor<CudaRuntime>,
        ssm_a: &Tensor<CudaRuntime>,
        state: &Tensor<CudaRuntime>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<(Tensor<CudaRuntime>, Tensor<CudaRuntime>)> {
        let dims = check_gdn_conv_shapes(
            qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim,
        )?;
        let one_dtype = [qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state]
            .iter()
            .all(|t| t.dtype() == state.dtype());
        if one_dtype && supports_from_conv(&dims, state.dtype()) {
            return gdn_step_from_conv_fused(
                self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
            );
        }
        gdn_step_from_conv_impl(
            self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
        )
    }

    fn causal_conv1d_silu_step_inplace(
        &self,
        qkv: &Tensor<CudaRuntime>,
        conv_weight: &Tensor<CudaRuntime>,
        conv_state: &Tensor<CudaRuntime>,
    ) -> Result<Tensor<CudaRuntime>> {
        let all_f32 = qkv.dtype() == DType::F32
            && conv_weight.dtype() == DType::F32
            && conv_state.dtype() == DType::F32;
        if all_f32
            && qkv.ndim() == 3
            && qkv.shape()[1] == 1
            && conv_weight.ndim() == 3
            && conv_state.is_contiguous()
        {
            return causal_conv1d_silu_step_inplace_fused(self, qkv, conv_weight, conv_state);
        }
        causal_conv1d_silu_step_inplace_impl(self, qkv, conv_weight, conv_state)
    }

    fn gdn_step_from_conv_inplace(
        &self,
        qkv: &Tensor<CudaRuntime>,
        alpha_raw: &Tensor<CudaRuntime>,
        beta_raw: &Tensor<CudaRuntime>,
        dt_bias: &Tensor<CudaRuntime>,
        ssm_a: &Tensor<CudaRuntime>,
        state: &Tensor<CudaRuntime>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<Tensor<CudaRuntime>> {
        let dims = check_gdn_conv_shapes(
            qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim,
        )?;
        let one_dtype = [qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state]
            .iter()
            .all(|t| t.dtype() == state.dtype());
        if one_dtype && state.is_contiguous() && supports_from_conv(&dims, state.dtype()) {
            return gdn_step_from_conv_inplace_fused(
                self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
            );
        }
        gdn_step_from_conv_inplace_impl(
            self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
        )
    }
}
