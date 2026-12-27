//! Pickle stream primitive readers and the value stack helpers.

use super::types::PValue;
use crate::error::{Error, Result};
use std::collections::HashMap;
use std::io::{Cursor, Read};

pub(super) fn pop(stack: &mut Vec<PValue>) -> Result<PValue> {
    stack.pop().ok_or_else(|| Error::ModelError {
        reason: "pickle stack underflow".into(),
    })
}

pub(super) fn read_exact(cur: &mut Cursor<&[u8]>, buf: &mut [u8]) -> Result<()> {
    cur.read_exact(buf).map_err(|e| Error::ModelError {
        reason: format!("truncated pickle: {e}"),
    })
}

/// Read exactly `len` bytes. `len` is checked against what the input still
/// holds before anything is allocated, so a corrupt length cannot request an
/// oversized buffer.
pub(super) fn read_bytes(cur: &mut Cursor<&[u8]>, len: usize) -> Result<Vec<u8>> {
    let remaining = cur
        .get_ref()
        .len()
        .saturating_sub(usize::try_from(cur.position()).unwrap_or(usize::MAX));
    if len > remaining {
        return Err(Error::ModelError {
            reason: format!("truncated pickle: {len} bytes declared, {remaining} left"),
        });
    }
    let mut buf = vec![0u8; len];
    read_exact(cur, &mut buf)?;
    Ok(buf)
}

pub(super) fn read_u16(cur: &mut Cursor<&[u8]>) -> Result<u16> {
    let mut b = [0u8; 2];
    read_exact(cur, &mut b)?;
    Ok(u16::from_le_bytes(b))
}

pub(super) fn read_u32(cur: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut b = [0u8; 4];
    read_exact(cur, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub(super) fn read_i32(cur: &mut Cursor<&[u8]>) -> Result<i32> {
    let mut b = [0u8; 4];
    read_exact(cur, &mut b)?;
    Ok(i32::from_le_bytes(b))
}

pub(super) fn read_u64(cur: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut b = [0u8; 8];
    read_exact(cur, &mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// A pickled integer of `len` little-endian bytes. One too large for `i64`, such
/// as an unsigned 64-bit seed, is kept as an opaque value.
pub(super) fn read_signed_long(cur: &mut Cursor<&[u8]>, len: usize) -> Result<PValue> {
    let buf = read_bytes(cur, len)?;
    let negative = buf.last().is_some_and(|b| b & 0x80 != 0);
    let mut full = [if negative { 0xff } else { 0x00 }; 8];
    let Some(low) = full.get_mut(..len) else {
        return Ok(PValue::Opaque("builtins".into(), "int".into()));
    };
    low.copy_from_slice(&buf);
    Ok(PValue::Int(i64::from_le_bytes(full)))
}

/// Everything pushed since the last MARK.
pub(super) fn pop_to_mark(
    stack: &mut Vec<PValue>,
    marks: &mut Vec<usize>,
    op: &str,
) -> Result<Vec<PValue>> {
    match marks.pop() {
        Some(mark) if mark <= stack.len() => Ok(stack.split_off(mark)),
        _ => Err(Error::ModelError {
            reason: format!("{op} opcode without MARK"),
        }),
    }
}

/// Add `pairs` to the dict on top of the stack. An object the reader does not
/// run ignores them.
pub(super) fn set_items(
    stack: &[PValue],
    pairs: impl Iterator<Item = (PValue, PValue)>,
) -> Result<()> {
    match stack.last() {
        Some(PValue::Dict(entries)) => entries.borrow_mut().extend(pairs),
        Some(PValue::Opaque(..)) => {}
        _ => {
            return Err(Error::ModelError {
                reason: "SETITEMS target is not a dict".into(),
            });
        }
    }
    Ok(())
}

/// Add `items` to the list on top of the stack. An object the reader does not
/// run ignores them.
pub(super) fn append(stack: &[PValue], items: Vec<PValue>) -> Result<()> {
    match stack.last() {
        Some(PValue::List(list)) => list.borrow_mut().extend(items),
        Some(PValue::Opaque(..)) => {}
        _ => {
            return Err(Error::ModelError {
                reason: "APPENDS target is not a list".into(),
            });
        }
    }
    Ok(())
}

pub(super) fn read_line(cur: &mut Cursor<&[u8]>) -> Result<String> {
    let mut out = Vec::new();
    loop {
        let mut b = [0u8; 1];
        read_exact(cur, &mut b)?;
        if b[0] == b'\n' {
            break;
        }
        out.push(b[0]);
    }
    from_utf8(out)
}

pub(super) fn from_utf8(bytes: Vec<u8>) -> Result<String> {
    String::from_utf8(bytes).map_err(|e| Error::ModelError {
        reason: format!("invalid utf-8 in pickle: {e}"),
    })
}

pub(super) fn memo_get(memo: &HashMap<u32, PValue>, idx: u32) -> Result<PValue> {
    memo.get(&idx).cloned().ok_or_else(|| Error::ModelError {
        reason: format!("memo miss: {idx}"),
    })
}
