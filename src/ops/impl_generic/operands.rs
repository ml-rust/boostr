//! Checks an operation makes of its operands before a kernel follows raw pointers.
//!
//! Many operations take their extents as numbers beside the tensors. A kernel
//! trusts those numbers, so one that does not fit the tensor reads or writes
//! memory the tensor does not own.

use crate::error::{Error, Result};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// The product of `dims`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] naming `arg` when it does not fit in `usize`.
pub(crate) fn element_count(arg: &'static str, dims: &[usize]) -> Result<usize> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(1usize, |count, &d| count.checked_mul(d))
        .ok_or_else(|| Error::InvalidArgument {
            arg,
            reason: format!("extents {dims:?} are too large to multiply"),
        })
}

/// `t` has exactly the shape `expected`.
pub(crate) fn check_shape<R: Runtime>(
    t: &Tensor<R>,
    arg: &'static str,
    expected: &[usize],
) -> Result<()> {
    if t.shape() == expected {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg,
        reason: format!("expected shape {expected:?}, got {:?}", t.shape()),
    })
}

/// `t` has `rank` axes. Its extents may be anything.
pub(crate) fn check_rank<R: Runtime>(t: &Tensor<R>, arg: &'static str, rank: usize) -> Result<()> {
    if t.ndim() == rank {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg,
        reason: format!("expected {rank}D, got shape {:?}", t.shape()),
    })
}

/// `t` lies packed in memory, so that a kernel may walk it from its pointer.
pub(crate) fn check_packed<R: Runtime>(t: &Tensor<R>, arg: &'static str) -> Result<()> {
    if t.is_contiguous() {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg,
        reason: format!(
            "expected a contiguous tensor, got shape {:?} with strides {:?}; call `contiguous` first",
            t.shape(),
            t.strides()
        ),
    })
}

/// `t` is packed and holds as many elements as `dims` say, in any shape.
pub(crate) fn check_elements<R: Runtime>(
    t: &Tensor<R>,
    arg: &'static str,
    dims: &[usize],
) -> Result<()> {
    check_element_count(t, arg, dims)?;
    check_packed(t, arg)
}

fn check_element_count<R: Runtime>(t: &Tensor<R>, arg: &'static str, dims: &[usize]) -> Result<()> {
    if t.numel() == element_count(arg, dims)? {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg,
        reason: format!(
            "expected the elements of {dims:?}, got shape {:?}",
            t.shape()
        ),
    })
}

/// `t` starts at the start of its buffer. WebGPU kernels bind a whole buffer
/// and have no offset to add.
#[cfg(feature = "wgpu")]
pub(crate) fn check_no_offset<R: Runtime>(t: &Tensor<R>, arg: &'static str) -> Result<()> {
    if t.offset() == 0 {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg,
        reason: format!(
            "expected a tensor that starts its buffer, got offset {}",
            t.offset()
        ),
    })
}

/// The elements of `t` on the host in row-major order, whatever its strides.
///
/// [`Tensor::to_vec`] panics on a transposed or sliced view.
pub(crate) fn host_vec<T: bytemuck::Pod, R: Runtime>(t: &Tensor<R>) -> Result<Vec<T>> {
    Ok(t.contiguous()?.try_to_vec()?)
}

/// [`host_vec`] of an operand that must hold the elements of `dims`.
pub(crate) fn host_elements<T: bytemuck::Pod, R: Runtime>(
    t: &Tensor<R>,
    arg: &'static str,
    dims: &[usize],
) -> Result<Vec<T>> {
    check_element_count(t, arg, dims)?;
    host_vec(t)
}

/// Checks `kv_cache_update` and one layer of its batched form.
///
/// The caches are written in place, so they must be packed. The new tokens may
/// be views: a backend makes them packed before it reads them.
pub(crate) fn check_kv_update<R: Runtime>(
    [k_cache, v_cache]: [&Tensor<R>; 2],
    [new_k, new_v]: [&Tensor<R>; 2],
    position: usize,
) -> Result<()> {
    check_rank(k_cache, "k_cache", 4)?;
    check_rank(new_k, "new_k", 4)?;
    let cache = k_cache.shape();
    let new_len = new_k.shape()[2];
    check_shape(v_cache, "v_cache", cache)?;
    check_shape(new_k, "new_k", &[cache[0], cache[1], new_len, cache[3]])?;
    check_shape(new_v, "new_v", new_k.shape())?;
    check_packed(k_cache, "k_cache")?;
    check_packed(v_cache, "v_cache")?;
    match position.checked_add(new_len) {
        Some(end) if end <= cache[2] => Ok(()),
        _ => Err(Error::InvalidArgument {
            arg: "position",
            reason: format!(
                "position {position} + new_len {new_len} > max_seq_len {}",
                cache[2]
            ),
        }),
    }
}

/// Checks the shapes of `reshape_and_cache`. The slots themselves are data.
pub(crate) fn check_reshape_and_cache<R: Runtime>(
    [key, value]: [&Tensor<R>; 2],
    [key_cache, value_cache]: [&Tensor<R>; 2],
    slot_mapping: &Tensor<R>,
    block_size: usize,
) -> Result<()> {
    check_rank(key, "key", 3)?;
    check_rank(key_cache, "key_cache", 4)?;
    let (tokens, heads, head_dim) = (key.shape()[0], key.shape()[1], key.shape()[2]);
    check_shape(value, "value", key.shape())?;
    check_shape(slot_mapping, "slot_mapping", &[tokens])?;
    check_shape(
        key_cache,
        "key_cache",
        &[key_cache.shape()[0], block_size, heads, head_dim],
    )?;
    check_shape(value_cache, "value_cache", key_cache.shape())?;
    if block_size == 0 {
        return Err(Error::InvalidArgument {
            arg: "block_size",
            reason: "must be at least 1".into(),
        });
    }
    check_packed(key_cache, "key_cache")?;
    check_packed(value_cache, "value_cache")
}

/// Checks the scores an ALiBi bias is added to in place.
pub(crate) fn check_alibi_scores<R: Runtime>(scores: &Tensor<R>, dims: [usize; 4]) -> Result<()> {
    check_elements(scores, "scores", &dims)
}

/// Two INT4 values share a byte, so a token must hold an even number of them.
pub(crate) fn check_even_head_dim(head_dim: usize) -> Result<()> {
    if head_dim.is_multiple_of(2) {
        return Ok(());
    }
    Err(Error::InvalidArgument {
        arg: "head_dim",
        reason: format!("INT4 packs two values in a byte, so head_dim {head_dim} must be even"),
    })
}

/// Queries are `[batch, num_heads, S_q, head_dim]`, keys and values
/// `[batch, num_kv_heads, S_k, head_dim]`, and each key head serves a whole
/// number of query heads.
pub(crate) fn check_qkv<R: Runtime>(
    [q, k, v]: [&Tensor<R>; 3],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    check_rank(q, "q", 4)?;
    check_rank(k, "k", 4)?;
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::InvalidArgument {
            arg: "num_kv_heads",
            reason: format!(
                "num_heads {num_heads} must be a multiple of a non-zero num_kv_heads {num_kv_heads}"
            ),
        });
    }
    let (batch, len_q, len_k) = (q.shape()[0], q.shape()[2], k.shape()[2]);
    check_shape(q, "q", &[batch, num_heads, len_q, head_dim])?;
    check_shape(k, "k", &[batch, num_kv_heads, len_k, head_dim])?;
    check_shape(v, "v", k.shape())
}

/// `kv_blocks` is `[num_blocks, block_size, num_kv_heads, head_dim]`.
pub(crate) fn check_paged_cache<R: Runtime>(
    kv_blocks: &Tensor<R>,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
) -> Result<()> {
    check_rank(kv_blocks, "kv_blocks", 4)?;
    let num_blocks = kv_blocks.shape()[0];
    check_shape(
        kv_blocks,
        "kv_blocks",
        &[num_blocks, block_size, num_kv_heads, head_dim],
    )
}

/// Reads the block table and checks every entry that `seq_len_k` tokens walk.
/// The entries past them are padding and may hold anything.
pub(crate) fn read_block_table<R: Runtime>(
    block_table: &Tensor<R>,
    batch_size: usize,
    seq_len_k: usize,
    block_size: usize,
    num_blocks: usize,
) -> Result<Vec<i32>> {
    let invalid = |reason: String| Error::InvalidArgument {
        arg: "block_table",
        reason,
    };
    check_rank(block_table, "block_table", 2)?;
    if block_size == 0 {
        return Err(Error::InvalidArgument {
            arg: "block_size",
            reason: "must be at least 1".into(),
        });
    }
    let used = seq_len_k.div_ceil(block_size);
    let (rows, columns) = (block_table.shape()[0], block_table.shape()[1]);
    if rows != batch_size || columns < used {
        return Err(invalid(format!(
            "expected {batch_size} rows of {used} blocks or more, got [{rows}, {columns}]"
        )));
    }
    let table = host_vec::<i32, _>(block_table)?;
    for b in 0..batch_size {
        for &block in &table[b * columns..b * columns + used] {
            if usize::try_from(block).map_or(true, |block| block >= num_blocks) {
                return Err(invalid(format!(
                    "row {b} names block {block}, but the cache holds {num_blocks}"
                )));
            }
        }
    }
    Ok(table)
}
