//! GGUF metadata value types

/// GGUF metadata value (type-erased)
#[derive(Debug, Clone)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_string(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::Uint8(v) => Some(*v as u32),
            GgufValue::Uint16(v) => Some(*v as u32),
            GgufValue::Uint32(v) => Some(*v),
            // why: a writer that stores "no such token" as -1 must read back
            // as absent, not as id 4294967295.
            GgufValue::Int32(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Narrow accessor for `UINT8` payloads.
    ///
    /// Separate from [`as_u32`](Self::as_u32) because the callers differ: `u32`
    /// is read for counts and ids, where a widening cast is harmless, while
    /// `u8` is read for opaque byte blobs (`tokenizer.ggml.precompiled_charsmap`)
    /// that must survive verbatim. Anything wider than a byte is refused rather
    /// than truncated, so a mistyped array surfaces as `None` instead of silently
    /// corrupting the blob.
    pub fn as_u8(&self) -> Option<u8> {
        match self {
            GgufValue::Uint8(v) => Some(*v),
            GgufValue::Int8(v) => Some(*v as u8),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::Uint32(v) => Some(*v as u64),
            GgufValue::Uint64(v) => Some(*v),
            GgufValue::Int64(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            GgufValue::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Widening accessor for any signed or unsigned integer payload.
    ///
    /// Used for GGUF arrays (`prism.hadamard.sign_widths`/`sign_values`) that
    /// the writer stores as `INT32`, so callers do not have to special-case
    /// the exact stored width.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::Uint8(v) => Some(*v as i64),
            GgufValue::Int8(v) => Some(*v as i64),
            GgufValue::Uint16(v) => Some(*v as i64),
            GgufValue::Int16(v) => Some(*v as i64),
            GgufValue::Uint32(v) => Some(*v as i64),
            GgufValue::Int32(v) => Some(*v as i64),
            GgufValue::Uint64(v) => Some(*v as i64),
            GgufValue::Int64(v) => Some(*v),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_value_accessors() {
        let s = GgufValue::String("test".into());
        assert_eq!(s.as_string(), Some("test"));
        assert_eq!(s.as_u32(), None);

        let n = GgufValue::Uint32(42);
        assert_eq!(n.as_u32(), Some(42));
        assert_eq!(n.as_u64(), Some(42));
    }

    #[test]
    fn test_negative_int32_is_not_a_u32() {
        assert_eq!(GgufValue::Int32(-1).as_u32(), None);
        assert_eq!(GgufValue::Int32(7).as_u32(), Some(7));
    }
}
