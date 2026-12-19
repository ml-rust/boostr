//! Every GDN layer's state for one model.

use crate::error::{Error, Result};
use crate::inference::gdn_state::GdnState;
use crate::model::config::GdnConfig;
use numr::dtype::DType;
use numr::ops::BinaryOps;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Per-layer GDN states for a whole model, indexed by GDN layer index
/// (the position among the model's GDN layers, not the absolute layer index).
pub struct LayeredGdnState<R: Runtime> {
    pub(super) layers: Vec<GdnState<R>>,
}

impl<R: Runtime<DType = DType>> LayeredGdnState<R> {
    /// Zero states for `num_layers` GDN layers.
    pub fn zeros(
        num_layers: usize,
        cfg: &GdnConfig,
        batch: usize,
        dtype: DType,
        device: &R::Device,
    ) -> Result<Self> {
        let layers = (0..num_layers)
            .map(|_| GdnState::zeros(cfg, batch, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers })
    }

    /// Mutable state of GDN layer `idx`.
    pub fn layer_mut(&mut self, idx: usize) -> Option<&mut GdnState<R>> {
        self.layers.get_mut(idx)
    }

    /// State of GDN layer `idx`.
    pub fn layer(&self, idx: usize) -> Option<&GdnState<R>> {
        self.layers.get(idx)
    }

    /// GDN layer count.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Reset every layer in place; every buffer keeps its address.
    pub fn reset<C: BinaryOps<R>>(&mut self, client: &C) -> Result<()> {
        for layer in &mut self.layers {
            layer.reset(client)?;
        }
        Ok(())
    }

    /// Deep copy of every layer's `(conv, ssm)` state into fresh buffers.
    ///
    /// Preserves each layer's `initialized` flag so subsequent mutations on
    /// either state do not affect the other.
    pub fn clone_state<C: BinaryOps<R>>(&self, client: &C) -> Result<Self> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for src in &self.layers {
            let device = src.ssm.device();
            let conv = Tensor::<R>::zeros(src.conv.shape(), src.conv.dtype(), device)?;
            let ssm = Tensor::<R>::zeros(src.ssm.shape(), src.ssm.dtype(), device)?;
            client.copy_into(&conv, &src.conv).map_err(Error::Numr)?;
            client.copy_into(&ssm, &src.ssm).map_err(Error::Numr)?;
            layers.push(GdnState {
                conv,
                ssm,
                initialized: src.initialized,
            });
        }
        Ok(Self { layers })
    }

    /// Copy every layer's `(conv, ssm)` tensors and `initialized` flag from
    /// `src` into this state's existing buffers in place.
    ///
    /// Every buffer keeps its address, so a graph captured against this state
    /// stays valid across rollback.
    ///
    /// # Errors
    ///
    /// [`Error::InferenceError`] when `src` has a different layer count or a
    /// tensor shape differs from the destination buffer, or the copy fails.
    pub fn copy_from<C: BinaryOps<R>>(&mut self, client: &C, src: &Self) -> Result<()> {
        if self.layers.len() != src.layers.len() {
            return Err(Error::InferenceError {
                reason: format!(
                    "gdn state copy_from: got {} layers, destination has {}",
                    src.layers.len(),
                    self.layers.len()
                ),
            });
        }
        for (layer_idx, (dst, s)) in self.layers.iter().zip(&src.layers).enumerate() {
            for (name, new, stored) in [("conv", &s.conv, &dst.conv), ("ssm", &s.ssm, &dst.ssm)] {
                if new.shape() != stored.shape() {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "gdn state copy_from layer {layer_idx} {name}: got shape {:?}, destination is {:?}",
                            new.shape(),
                            stored.shape()
                        ),
                    });
                }
                if new.dtype() != stored.dtype() {
                    return Err(Error::InferenceError {
                        reason: format!(
                            "gdn state copy_from layer {layer_idx} {name}: got dtype {:?}, destination is {:?}",
                            new.dtype(),
                            stored.dtype()
                        ),
                    });
                }
            }
        }
        for (dst, s) in self.layers.iter_mut().zip(&src.layers) {
            dst.update_shared(client, &s.conv, &s.ssm)?;
            dst.initialized = s.initialized;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn cfg() -> GdnConfig {
        GdnConfig {
            hidden_size: 8,
            conv_kernel: 4,
            state_size: 4,
            key_heads: 2,
            value_heads: 4,
            inner_size: 16,
            rms_eps: 1e-6,
            chunk_size: 64,
            v_grouped: false,
        }
    }

    #[test]
    fn layered_indexing() {
        let device = CpuDevice::new();
        let layers =
            LayeredGdnState::<CpuRuntime>::zeros(3, &cfg(), 1, DType::F32, &device).unwrap();
        assert_eq!(layers.num_layers(), 3);
        assert!(layers.layer(2).is_some());
        assert!(layers.layer(3).is_none());
    }

    #[test]
    fn clone_state_preserves_values_and_isolates_mutations() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let mut src =
            LayeredGdnState::<CpuRuntime>::zeros(2, &cfg(), 1, DType::F32, &device).unwrap();
        let conv0 =
            Tensor::<CpuRuntime>::full_scalar(&[1, 32, 3], DType::F32, 2.5, &device).unwrap();
        let ssm0 =
            Tensor::<CpuRuntime>::full_scalar(&[1, 4, 4, 4], DType::F32, -1.25, &device).unwrap();
        src.layer_mut(0)
            .unwrap()
            .update(&client, &conv0, &ssm0)
            .unwrap();

        let snap = src.clone_state(&client).unwrap();
        assert_eq!(snap.num_layers(), 2);
        assert!(snap.layer(0).unwrap().is_initialized());
        assert!(!snap.layer(1).unwrap().is_initialized());
        assert_ne!(
            snap.layer(0).unwrap().conv().ptr(),
            src.layer(0).unwrap().conv().ptr()
        );
        assert_ne!(
            snap.layer(0).unwrap().ssm().ptr(),
            src.layer(0).unwrap().ssm().ptr()
        );
        assert_eq!(
            snap.layer(0).unwrap().conv().to_vec::<f32>(),
            conv0.to_vec::<f32>()
        );
        assert_eq!(
            snap.layer(0).unwrap().ssm().to_vec::<f32>(),
            ssm0.to_vec::<f32>()
        );

        let conv_mut =
            Tensor::<CpuRuntime>::full_scalar(&[1, 32, 3], DType::F32, 9.0, &device).unwrap();
        let ssm_mut =
            Tensor::<CpuRuntime>::full_scalar(&[1, 4, 4, 4], DType::F32, 8.0, &device).unwrap();
        src.layer_mut(0)
            .unwrap()
            .update(&client, &conv_mut, &ssm_mut)
            .unwrap();
        src.layer_mut(1)
            .unwrap()
            .update(&client, &conv_mut, &ssm_mut)
            .unwrap();

        assert_eq!(
            snap.layer(0).unwrap().conv().to_vec::<f32>(),
            conv0.to_vec::<f32>()
        );
        assert_eq!(
            snap.layer(0).unwrap().ssm().to_vec::<f32>(),
            ssm0.to_vec::<f32>()
        );
        assert!(!snap.layer(1).unwrap().is_initialized());
        assert!(
            snap.layer(1)
                .unwrap()
                .ssm()
                .to_vec::<f32>()
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn copy_from_restores_values_and_keeps_addresses() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let mut state =
            LayeredGdnState::<CpuRuntime>::zeros(2, &cfg(), 1, DType::F32, &device).unwrap();
        let conv0 =
            Tensor::<CpuRuntime>::full_scalar(&[1, 32, 3], DType::F32, 3.0, &device).unwrap();
        let ssm0 =
            Tensor::<CpuRuntime>::full_scalar(&[1, 4, 4, 4], DType::F32, -4.0, &device).unwrap();
        state
            .layer_mut(0)
            .unwrap()
            .update(&client, &conv0, &ssm0)
            .unwrap();

        let snap = state.clone_state(&client).unwrap();
        let conv0_ptr = state.layer(0).unwrap().conv().ptr();
        let ssm0_ptr = state.layer(0).unwrap().ssm().ptr();
        let conv1_ptr = state.layer(1).unwrap().conv().ptr();
        let ssm1_ptr = state.layer(1).unwrap().ssm().ptr();

        let dirty_c =
            Tensor::<CpuRuntime>::full_scalar(&[1, 32, 3], DType::F32, 7.0, &device).unwrap();
        let dirty_s =
            Tensor::<CpuRuntime>::full_scalar(&[1, 4, 4, 4], DType::F32, 6.0, &device).unwrap();
        state
            .layer_mut(0)
            .unwrap()
            .update(&client, &dirty_c, &dirty_s)
            .unwrap();
        state
            .layer_mut(1)
            .unwrap()
            .update(&client, &dirty_c, &dirty_s)
            .unwrap();

        state.copy_from(&client, &snap).unwrap();
        assert_eq!(state.layer(0).unwrap().conv().ptr(), conv0_ptr);
        assert_eq!(state.layer(0).unwrap().ssm().ptr(), ssm0_ptr);
        assert_eq!(state.layer(1).unwrap().conv().ptr(), conv1_ptr);
        assert_eq!(state.layer(1).unwrap().ssm().ptr(), ssm1_ptr);
        assert!(state.layer(0).unwrap().is_initialized());
        assert!(!state.layer(1).unwrap().is_initialized());
        assert_eq!(
            state.layer(0).unwrap().conv().to_vec::<f32>(),
            conv0.to_vec::<f32>()
        );
        assert_eq!(
            state.layer(0).unwrap().ssm().to_vec::<f32>(),
            ssm0.to_vec::<f32>()
        );
        assert!(
            state
                .layer(1)
                .unwrap()
                .ssm()
                .to_vec::<f32>()
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn copy_from_rejects_layer_count_mismatch() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let mut dst =
            LayeredGdnState::<CpuRuntime>::zeros(2, &cfg(), 1, DType::F32, &device).unwrap();
        let src = LayeredGdnState::<CpuRuntime>::zeros(1, &cfg(), 1, DType::F32, &device).unwrap();
        assert!(dst.copy_from(&client, &src).is_err());
    }
}
