//! Low-level binary reading helpers for the GGUF format.
//!
//! All functions in this module read from any `std::io::Read` source in
//! little-endian byte order, matching the GGUF binary specification.

use super::tensor_info::GgufTensorInfo;
use super::types::{GgmlType, GgufValueType};
use super::value::GgufValue;
use crate::error::{Error, Result};
use std::io::Read;

pub(super) const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
pub(super) const GGUF_DEFAULT_ALIGNMENT: usize = 32;

// ── Scalar primitives ──────────────────────────────────────────────

pub(super) fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(buf[0])
}

pub(super) fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(u16::from_le_bytes(buf))
}

pub(super) fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(u32::from_le_bytes(buf))
}

pub(super) fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(i32::from_le_bytes(buf))
}

pub(super) fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(u64::from_le_bytes(buf))
}

pub(super) fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(i64::from_le_bytes(buf))
}

pub(super) fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(f32::from_le_bytes(buf))
}

pub(super) fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| Error::ModelError {
        reason: format!("IO error: {e}"),
    })?;
    Ok(f64::from_le_bytes(buf))
}

// ── String / value / KV / tensor-info parsing ──────────────────────

/// Elements to reserve room for before any has been read. Lengths come from the
/// file, so a corrupt one must not size an allocation; past this the buffer
/// grows with what is really there.
const MAX_PREALLOC: u64 = 1 << 16;

/// How deep arrays may nest inside arrays. The reader recurses once per level.
const MAX_ARRAY_DEPTH: u32 = 16;

/// Dimensions a tensor may have. ggml itself stops at 4.
const MAX_DIMS: u32 = 8;

/// Read a count or length: 32 bits in GGUF v1, 64 bits since.
pub(super) fn read_len<R: Read>(r: &mut R, version: u32) -> Result<u64> {
    if version == 1 {
        read_u32(r).map(u64::from)
    } else {
        read_u64(r)
    }
}

pub(super) fn read_string<R: Read>(r: &mut R, version: u32) -> Result<String> {
    let len = read_len(r, version)?;
    let mut buf = Vec::with_capacity(len.min(MAX_PREALLOC) as usize);
    let read = r
        .take(len)
        .read_to_end(&mut buf)
        .map_err(|e| Error::ModelError {
            reason: format!("IO error: {e}"),
        })?;
    if read as u64 != len {
        return Err(Error::ModelError {
            reason: format!("a string of {len} bytes runs past the end of the file"),
        });
    }
    String::from_utf8(buf).map_err(|e| Error::ModelError {
        reason: format!("invalid UTF-8: {e}"),
    })
}

pub(super) fn read_value<R: Read>(r: &mut R, vt: GgufValueType, version: u32) -> Result<GgufValue> {
    read_value_at(r, vt, version, 0)
}

fn read_value_at<R: Read>(
    r: &mut R,
    vt: GgufValueType,
    version: u32,
    depth: u32,
) -> Result<GgufValue> {
    match vt {
        GgufValueType::Uint8 => Ok(GgufValue::Uint8(read_u8(r)?)),
        GgufValueType::Int8 => Ok(GgufValue::Int8(read_u8(r)? as i8)),
        GgufValueType::Uint16 => Ok(GgufValue::Uint16(read_u16(r)?)),
        GgufValueType::Int16 => Ok(GgufValue::Int16(read_u16(r)? as i16)),
        GgufValueType::Uint32 => Ok(GgufValue::Uint32(read_u32(r)?)),
        GgufValueType::Int32 => Ok(GgufValue::Int32(read_i32(r)?)),
        GgufValueType::Float32 => Ok(GgufValue::Float32(read_f32(r)?)),
        GgufValueType::Bool => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        GgufValueType::String => Ok(GgufValue::String(read_string(r, version)?)),
        GgufValueType::Array => {
            let elem_type = read_u32(r)?;
            let elem_type =
                GgufValueType::from_u32(elem_type).ok_or_else(|| Error::ModelError {
                    reason: format!("invalid array element type: {elem_type}"),
                })?;
            if depth >= MAX_ARRAY_DEPTH {
                return Err(Error::ModelError {
                    reason: format!("arrays nest deeper than {MAX_ARRAY_DEPTH} levels"),
                });
            }
            let len = read_len(r, version)?;
            let mut arr = Vec::with_capacity(len.min(MAX_PREALLOC) as usize);
            for _ in 0..len {
                arr.push(read_value_at(r, elem_type, version, depth + 1)?);
            }
            Ok(GgufValue::Array(arr))
        }
        GgufValueType::Uint64 => Ok(GgufValue::Uint64(read_u64(r)?)),
        GgufValueType::Int64 => Ok(GgufValue::Int64(read_i64(r)?)),
        GgufValueType::Float64 => Ok(GgufValue::Float64(read_f64(r)?)),
    }
}

pub(super) fn read_kv_pair<R: Read>(r: &mut R, version: u32) -> Result<(String, GgufValue)> {
    let key = read_string(r, version)?;
    let vt_raw = read_u32(r)?;
    let vt = GgufValueType::from_u32(vt_raw).ok_or_else(|| Error::ModelError {
        reason: format!("invalid value type: {vt_raw}"),
    })?;
    let value = read_value(r, vt, version)?;
    Ok((key, value))
}

pub(super) fn read_tensor_info<R: Read>(r: &mut R, version: u32) -> Result<GgufTensorInfo> {
    let name = read_string(r, version)?;
    let n_dims = read_u32(r)?;

    if n_dims > MAX_DIMS {
        return Err(Error::ModelError {
            reason: format!("tensor '{name}' has {n_dims} dimensions, more than {MAX_DIMS}"),
        });
    }
    let mut shape = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        let dim = read_len(r, version)?;
        let dim = usize::try_from(dim).map_err(|_| Error::ModelError {
            reason: format!("tensor '{name}' dimension {dim} exceeds usize::MAX"),
        })?;
        shape.push(dim);
    }

    let ggml_type_raw = read_u32(r)?;
    let ggml_type = GgmlType::from_u32(ggml_type_raw).ok_or_else(|| Error::ModelError {
        reason: format!("unsupported GGML type: {ggml_type_raw}"),
    })?;

    let offset = read_u64(r)?;

    let info = GgufTensorInfo {
        name,
        n_dims,
        shape,
        ggml_type,
        offset,
    };
    if info.checked_size_bytes().is_none() {
        return Err(Error::ModelError {
            reason: format!(
                "tensor '{}' has an impossible shape {:?}",
                info.name, info.shape
            ),
        });
    }
    Ok(info)
}

// ── Alignment helper ───────────────────────────────────────────────

pub(super) fn align_offset(offset: u64, alignment: usize) -> u64 {
    let a = alignment as u64;
    offset.div_ceil(a) * a
}
