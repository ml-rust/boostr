//! Activation send/recv helpers for pipeline parallelism.
//!
//! Wraps `comm_utils::send_tensor_with_metadata` / `recv_tensor_with_metadata`
//! with a tag scheme that distinguishes forward vs backward and micro-batch IDs.
//!
//! Tag scheme: 4 tags per micro-batch so metadata headers (`tag`) and data (`tag + 1`)
//! never collide:
//! - `base + mb_id * 4`: forward header
//! - `base + mb_id * 4 + 1`: forward data
//! - `base + mb_id * 4 + 2`: backward header
//! - `base + mb_id * 4 + 3`: backward data

use crate::distributed::comm_utils::{recv_tensor_with_metadata, send_tensor_with_metadata};
use crate::error::{Error, Result};
use numr::autograd::{Var, backward_wrt};
use numr::dtype::DType;
use numr::ops::{TensorOps, TypeConversionOps};
use numr::runtime::{Communicator, Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Compute the communication tag for a micro-batch activation transfer.
///
/// Forward header: `base + mb_id * 4` (data on `+ 1`).
/// Backward header: `base + mb_id * 4 + 2` (data on `+ 3`).
/// `base` allows interleaved schedules with virtual stages to avoid tag collisions.
fn activation_tag(mb_id: usize, is_backward: bool, base: u32) -> Result<u32> {
    let offset = mb_id
        .checked_mul(4)
        .and_then(|v| {
            if is_backward {
                v.checked_add(2)
            } else {
                Some(v)
            }
        })
        .ok_or_else(|| Error::DistributedError {
            reason: format!("micro-batch id {mb_id} overflows tag range"),
        })?;
    let tag = base.checked_add(u32::try_from(offset).map_err(|_| Error::DistributedError {
        reason: format!("tag overflow for mb_id={mb_id}"),
    })?);
    tag.ok_or_else(|| Error::DistributedError {
        reason: format!("tag overflow for mb_id={mb_id} base={base}"),
    })
}

/// Send an activation tensor to a destination pipeline stage.
///
/// Uses the metadata-tagged protocol from `comm_utils` (sends shape header + data).
pub fn send_activation<R: Runtime<DType = DType>>(
    comm: &dyn Communicator,
    tensor: &Tensor<R>,
    dest: usize,
    mb_id: usize,
    is_backward: bool,
) -> Result<()> {
    let tag = activation_tag(mb_id, is_backward, 0)?;
    send_tensor_with_metadata(comm, tensor, dest, tag)
}

/// Receive an activation tensor from a source pipeline stage.
///
/// Allocates a new tensor with the received shape and dtype on `device`.
pub fn recv_activation<R: Runtime<DType = DType>>(
    comm: &dyn Communicator,
    src: usize,
    mb_id: usize,
    is_backward: bool,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let tag = activation_tag(mb_id, is_backward, 0)?;
    recv_tensor_with_metadata::<R>(comm, src, tag, device)
}

/// Send with a base tag offset (for interleaved schedules with virtual stages).
pub fn send_activation_tagged<R: Runtime<DType = DType>>(
    comm: &dyn Communicator,
    tensor: &Tensor<R>,
    dest: usize,
    mb_id: usize,
    is_backward: bool,
    base_tag: u32,
) -> Result<()> {
    let tag = activation_tag(mb_id, is_backward, base_tag)?;
    send_tensor_with_metadata(comm, tensor, dest, tag)
}

/// Receive with a base tag offset (for interleaved schedules with virtual stages).
pub fn recv_activation_tagged<R: Runtime<DType = DType>>(
    comm: &dyn Communicator,
    src: usize,
    mb_id: usize,
    is_backward: bool,
    base_tag: u32,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let tag = activation_tag(mb_id, is_backward, base_tag)?;
    recv_tensor_with_metadata::<R>(comm, src, tag, device)
}

/// Compute loss on the last pipeline stage and return `d(loss)/d(output)`.
///
/// Extracts the saved forward output for `mb_id`, evaluates `loss_fn` on a
/// detached leaf carrying `output`'s tensor, records the scalar loss value,
/// and backpropagates only through `loss_fn` so `stage.backward` receives the
/// true gradient w.r.t. its output tensor.
pub(super) fn compute_loss_grad<R, C>(
    client: &C,
    forward_output: &mut Option<Var<R>>,
    mb_id: usize,
    loss_fn: Option<&super::schedule_1f1b::LossFn<'_, R>>,
    losses: &mut Vec<f64>,
    _device: &R::Device,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + TensorOps<R> + TypeConversionOps<R>,
{
    let output = forward_output
        .take()
        .ok_or_else(|| Error::DistributedError {
            reason: format!("no saved output for micro-batch {mb_id}"),
        })?;

    let loss_fn = loss_fn.ok_or_else(|| Error::DistributedError {
        reason: "last stage requires loss_fn".to_string(),
    })?;

    let leaf = Var::new(output.tensor().clone(), true);
    let loss_var = loss_fn(&leaf)?;
    if let Ok(v) = crate::readback::scalar_f32(client, loss_var.tensor()) {
        losses.push(v as f64);
    }

    let grads = backward_wrt(&loss_var, &[leaf.id()], client)?;
    grads
        .get(leaf.id())
        .cloned()
        .ok_or_else(|| Error::DistributedError {
            reason: format!("loss_fn produced no gradient w.r.t. output for micro-batch {mb_id}"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_activation_tag_forward() {
        assert_eq!(activation_tag(0, false, 0).unwrap(), 0);
        assert_eq!(activation_tag(1, false, 0).unwrap(), 4);
        assert_eq!(activation_tag(3, false, 0).unwrap(), 12);
    }

    #[test]
    fn test_activation_tag_backward() {
        assert_eq!(activation_tag(0, true, 0).unwrap(), 2);
        assert_eq!(activation_tag(1, true, 0).unwrap(), 6);
        assert_eq!(activation_tag(3, true, 0).unwrap(), 14);
    }

    #[test]
    fn test_activation_tag_with_base() {
        assert_eq!(activation_tag(0, false, 100).unwrap(), 100);
        assert_eq!(activation_tag(1, true, 100).unwrap(), 106);
    }
}
