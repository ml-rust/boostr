//! CUDA graph-mode decode step for [`GdnBlock`]: the `seq == 1` math of
//! [`GdnBlock::forward`], with the state carried in place.

#[cfg(feature = "cuda")]
use super::heads::group_heads;
#[cfg(feature = "cuda")]
use super::layer::GdnBlock;
#[cfg(feature = "cuda")]
use crate::error::{Error, Result};
#[cfg(feature = "cuda")]
use crate::inference::GdnState;
#[cfg(feature = "cuda")]
use crate::ops::traits::architecture::gated_delta_net::GatedDeltaNetOps;
#[cfg(feature = "cuda")]
use numr::autograd::Var;

#[cfg(feature = "cuda")]
impl GdnBlock<numr::runtime::cuda::CudaRuntime> {
    /// One decode step for graph capture and replay.
    ///
    /// Same math as [`forward`](Self::forward) with `seq == 1`. It updates
    /// `state.conv()` and `state.ssm()` in place through fused
    /// `causal_conv1d_silu_step_inplace` and `gdn_step_from_conv_inplace`
    /// kernels so both buffer addresses stay stable across replays without
    /// extra transposes, concatenations, or `copy_into` nodes.
    ///
    /// # Errors
    ///
    /// [`Error::ModelError`] when `x` is not `[batch, 1, hidden_size]` or
    /// `state` was built for another batch size; op errors propagate.
    pub fn forward_graph_mode(
        &self,
        client: &numr::runtime::cuda::CudaClient,
        x: &Var<numr::runtime::cuda::CudaRuntime>,
        state: &GdnState<numr::runtime::cuda::CudaRuntime>,
    ) -> Result<Var<numr::runtime::cuda::CudaRuntime>> {
        let shape = x.shape();
        if shape.len() != 3 || shape[1] != 1 {
            return Err(Error::ModelError {
                reason: format!("gdn graph mode: expected [batch, 1, hidden], got {shape:?}"),
            });
        }
        let cfg = &self.cfg;
        if shape[2] != cfg.hidden_size {
            return Err(Error::ModelError {
                reason: format!(
                    "gdn: expected [batch, seq, {}], got {shape:?}",
                    cfg.hidden_size
                ),
            });
        }
        let batch = shape[0];
        let state_batch = state.conv().shape().first().copied().unwrap_or(0);
        if state_batch != batch {
            return Err(Error::ModelError {
                reason: format!("gdn: state batch {state_batch} != input batch {batch}"),
            });
        }
        let (h_k, h_v, s) = (cfg.key_heads, cfg.value_heads, cfg.state_size);
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();

        let (qkv, z, alpha, beta_raw, ssm_a) = self.project_qkv_gate_alpha_beta(client, x)?;
        let conv_out = client.causal_conv1d_silu_step_inplace(
            qkv.tensor(),
            self.conv_weight.tensor(),
            state.conv(),
        )?;
        let o = client.gdn_step_from_conv_inplace(
            &conv_out,
            &alpha,
            &beta_raw,
            self.ssm_dt_bias.tensor(),
            &ssm_a,
            state.ssm(),
            h_k,
            key_dim,
            value_dim,
            cfg.rms_eps,
        )?;
        let z = z
            .tensor()
            .contiguous()?
            .reshape(&[batch, 1, h_v, s])
            .map_err(Error::Numr)?;
        let o = self
            .norm
            .forward(client, &Var::new(o, false), &Var::new(z, false))?;
        let o = o
            .tensor()
            .contiguous()?
            .reshape(&[batch, 1, value_dim])
            .map_err(Error::Numr)?;
        let o = if cfg.v_grouped {
            group_heads(&o, h_k, cfg.head_repeat(), s)?
        } else {
            o
        };
        self.ssm_out.forward(client, &Var::new(o, false))
    }
}
