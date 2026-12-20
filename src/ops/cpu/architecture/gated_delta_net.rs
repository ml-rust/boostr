//! CPU implementation of GatedDeltaNetOps
//!
//! Delegates to impl_generic: every path is batched matmul plus elementwise
//! ops. The chunked prefill and its backward add numr's batched triangular
//! solve. All of them are native on this backend.

use crate::error::Result;
use crate::ops::impl_generic::architecture::gated_delta_net::{
    causal_conv1d_silu_step_inplace_impl, gdn_chunk_backward_impl, gdn_chunk_prefill_impl,
    gdn_step_from_conv_impl, gdn_step_from_conv_inplace_impl, gdn_step_impl,
};
use crate::ops::traits::architecture::gated_delta_net::{GatedDeltaNetOps, GdnGrads};
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

impl GatedDeltaNetOps<CpuRuntime> for CpuClient {
    fn gdn_step(
        &self,
        q: &Tensor<CpuRuntime>,
        k: &Tensor<CpuRuntime>,
        v: &Tensor<CpuRuntime>,
        g: &Tensor<CpuRuntime>,
        beta: &Tensor<CpuRuntime>,
        state: &Tensor<CpuRuntime>,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        gdn_step_impl(self, q, k, v, g, beta, state)
    }

    fn gdn_chunk_prefill(
        &self,
        q: &Tensor<CpuRuntime>,
        k: &Tensor<CpuRuntime>,
        v: &Tensor<CpuRuntime>,
        g: &Tensor<CpuRuntime>,
        beta: &Tensor<CpuRuntime>,
        state: &Tensor<CpuRuntime>,
        segment_ids: Option<&Tensor<CpuRuntime>>,
        chunk_size: usize,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        gdn_chunk_prefill_impl(self, q, k, v, g, beta, state, segment_ids, chunk_size)
    }

    fn gdn_chunk_backward(
        &self,
        q: &Tensor<CpuRuntime>,
        k: &Tensor<CpuRuntime>,
        v: &Tensor<CpuRuntime>,
        g: &Tensor<CpuRuntime>,
        beta: &Tensor<CpuRuntime>,
        state: &Tensor<CpuRuntime>,
        segment_ids: Option<&Tensor<CpuRuntime>>,
        d_o: &Tensor<CpuRuntime>,
        d_state_final: Option<&Tensor<CpuRuntime>>,
        chunk_size: usize,
    ) -> Result<GdnGrads<CpuRuntime>> {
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
        qkv: &Tensor<CpuRuntime>,
        alpha_raw: &Tensor<CpuRuntime>,
        beta_raw: &Tensor<CpuRuntime>,
        dt_bias: &Tensor<CpuRuntime>,
        ssm_a: &Tensor<CpuRuntime>,
        state: &Tensor<CpuRuntime>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        gdn_step_from_conv_impl(
            self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
        )
    }

    fn causal_conv1d_silu_step_inplace(
        &self,
        qkv: &Tensor<CpuRuntime>,
        conv_weight: &Tensor<CpuRuntime>,
        conv_state: &Tensor<CpuRuntime>,
    ) -> Result<Tensor<CpuRuntime>> {
        causal_conv1d_silu_step_inplace_impl(self, qkv, conv_weight, conv_state)
    }

    fn gdn_step_from_conv_inplace(
        &self,
        qkv: &Tensor<CpuRuntime>,
        alpha_raw: &Tensor<CpuRuntime>,
        beta_raw: &Tensor<CpuRuntime>,
        dt_bias: &Tensor<CpuRuntime>,
        ssm_a: &Tensor<CpuRuntime>,
        state: &Tensor<CpuRuntime>,
        h_k: usize,
        key_dim: usize,
        value_dim: usize,
        eps: f32,
    ) -> Result<Tensor<CpuRuntime>> {
        gdn_step_from_conv_inplace_impl(
            self, qkv, alpha_raw, beta_raw, dt_bias, ssm_a, state, h_k, key_dim, value_dim, eps,
        )
    }
}
