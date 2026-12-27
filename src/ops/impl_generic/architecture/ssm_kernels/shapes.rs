//! Operand checks shared by every backend of the SSD chunk kernels.

use crate::error::{Error, Result};
use crate::ops::impl_generic::operands::{check_rank, check_shape, element_count};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Checks the inputs of `ssd_chunk_state`.
#[allow(non_snake_case)]
pub(super) fn check_chunk_state<R: Runtime>(
    x: &Tensor<R>,
    b: &Tensor<R>,
    dt: &Tensor<R>,
    dA_cumsum: &Tensor<R>,
) -> Result<()> {
    let (batch, seqlen, nheads) = check_heads_and_groups(x, b, "b")?;
    check_chunks(dA_cumsum, batch, nheads, None)?;
    check_shape(dt, "dt", dA_cumsum.shape())?;
    check_chunk_length(dA_cumsum, seqlen)
}

/// Checks the inputs of `ssd_state_passing`.
#[allow(non_snake_case)]
pub(crate) fn check_state_passing<R: Runtime>(
    states: &Tensor<R>,
    dA_cumsum: &Tensor<R>,
) -> Result<()> {
    check_rank(states, "states", 5)?;
    let s = states.shape();
    check_chunks(dA_cumsum, s[0], s[2], Some(s[1]))
}

/// Checks the inputs of `ssd_chunk_scan`.
#[allow(non_snake_case)]
pub(super) fn check_chunk_scan<R: Runtime>(
    x: &Tensor<R>,
    states: &Tensor<R>,
    c: &Tensor<R>,
    dA_cumsum: &Tensor<R>,
) -> Result<()> {
    let (batch, seqlen, nheads) = check_heads_and_groups(x, c, "c")?;
    check_rank(states, "states", 5)?;
    let nchunks = states.shape()[1];
    check_shape(
        states,
        "states",
        &[batch, nchunks, nheads, x.shape()[3], c.shape()[3]],
    )?;
    check_chunks(dA_cumsum, batch, nheads, Some(nchunks))?;
    check_chunk_length(dA_cumsum, seqlen)
}

/// `x` is `[batch, seqlen, nheads, headdim]` and `groups`
/// `[batch, seqlen, ngroups, dstate]`, with whole groups of heads.
fn check_heads_and_groups<R: Runtime>(
    x: &Tensor<R>,
    groups: &Tensor<R>,
    arg: &'static str,
) -> Result<(usize, usize, usize)> {
    check_rank(x, "x", 4)?;
    check_rank(groups, arg, 4)?;
    let (batch, seqlen, nheads) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let (ngroups, dstate) = (groups.shape()[2], groups.shape()[3]);
    check_shape(groups, arg, &[batch, seqlen, ngroups, dstate])?;
    if ngroups == 0 || !nheads.is_multiple_of(ngroups) {
        return Err(Error::InvalidArgument {
            arg,
            reason: format!("nheads {nheads} must be a multiple of a non-zero ngroups {ngroups}"),
        });
    }
    Ok((batch, seqlen, nheads))
}

/// `dA_cumsum` is `[batch, nheads, nchunks, chunk_size]` with a chunk of one
/// token or more.
#[allow(non_snake_case)]
fn check_chunks<R: Runtime>(
    dA_cumsum: &Tensor<R>,
    batch: usize,
    nheads: usize,
    nchunks: Option<usize>,
) -> Result<()> {
    const ARG: &str = "dA_cumsum";
    check_rank(dA_cumsum, ARG, 4)?;
    let shape = dA_cumsum.shape();
    let chunk_size = shape[3];
    check_shape(
        dA_cumsum,
        ARG,
        &[batch, nheads, nchunks.unwrap_or(shape[2]), chunk_size],
    )?;
    if chunk_size == 0 {
        return Err(Error::InvalidArgument {
            arg: ARG,
            reason: "chunk_size must be at least 1".into(),
        });
    }
    Ok(())
}

/// The chunks hold every token.
#[allow(non_snake_case)]
fn check_chunk_length<R: Runtime>(dA_cumsum: &Tensor<R>, seqlen: usize) -> Result<()> {
    let shape = dA_cumsum.shape();
    let held = element_count("dA_cumsum", &shape[2..])?;
    if held < seqlen {
        return Err(Error::InvalidArgument {
            arg: "dA_cumsum",
            reason: format!(
                "{} chunks of {} tokens hold {held}, but the sequence has {seqlen}",
                shape[2], shape[3]
            ),
        });
    }
    Ok(())
}
