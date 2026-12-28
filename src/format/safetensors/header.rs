//! SafeTensors header parsing, tensor metadata, and raw byte reads.

use crate::error::{Error, Result};
use numr::dtype::DType;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Information about a tensor in a SafeTensors file
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn size_bytes(&self) -> usize {
        self.data_end - self.data_start
    }
}

/// Where a [`SafeTensors`] reads tensor bytes from.
enum Source {
    /// An open file, read with seeks.
    File(File),
    /// A whole SafeTensors image held in memory.
    Memory(Vec<u8>),
}

/// SafeTensors reader over a file or an in-memory image.
pub struct SafeTensors {
    source: Source,
    data_offset: u64,
    pub(super) tensors: HashMap<String, TensorInfo>,
    metadata: HashMap<String, String>,
}

impl SafeTensors {
    /// Open and parse a SafeTensors file header
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path.as_ref()).map_err(|e| Error::ModelError {
            reason: format!("IO error: {e}"),
        })?;
        let file_size = file
            .metadata()
            .map_err(|e| Error::ModelError {
                reason: format!("IO error: {e}"),
            })?
            .len();

        // Read header size (8 bytes, little-endian u64)
        let mut buf = [0u8; 8];
        file.read_exact(&mut buf).map_err(|e| Error::ModelError {
            reason: format!("IO error reading header size: {e}"),
        })?;
        let header_size = u64::from_le_bytes(buf);

        const MAX_HEADER_SIZE: u64 = 100 * 1024 * 1024;
        if header_size > MAX_HEADER_SIZE {
            return Err(Error::ModelError {
                reason: format!(
                    "header size {header_size} exceeds 100 MB SafeTensors limit ({MAX_HEADER_SIZE} bytes)"
                ),
            });
        }
        if header_size > file_size - 8 {
            return Err(Error::ModelError {
                reason: format!("header size {header_size} exceeds file size {file_size}"),
            });
        }

        // Read and parse header JSON
        let mut header_buf = vec![0u8; header_size as usize];
        file.read_exact(&mut header_buf)
            .map_err(|e| Error::ModelError {
                reason: format!("IO error reading header: {e}"),
            })?;

        let (tensors, metadata) = parse_header(&header_buf)?;
        check_extents(&tensors, file_size - 8 - header_size)?;
        Ok(SafeTensors {
            source: Source::File(file),
            data_offset: 8 + header_size,
            tensors,
            metadata,
        })
    }

    /// Parse a SafeTensors image held in memory. Tensor reads copy out of
    /// `bytes`; the header's offsets are checked against its length.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let size_field: [u8; 8] =
            bytes
                .get(..8)
                .and_then(|b| b.try_into().ok())
                .ok_or_else(|| Error::ModelError {
                    reason: format!(
                        "SafeTensors image of {} bytes has no header size",
                        bytes.len()
                    ),
                })?;
        let header_size = u64::from_le_bytes(size_field);
        const MAX_HEADER_SIZE: u64 = 100 * 1024 * 1024;
        if header_size > MAX_HEADER_SIZE {
            return Err(Error::ModelError {
                reason: format!(
                    "header size {header_size} exceeds 100 MB SafeTensors limit ({MAX_HEADER_SIZE} bytes)"
                ),
            });
        }
        let header_end = usize::try_from(header_size)
            .ok()
            .and_then(|n| n.checked_add(8))
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| Error::ModelError {
                reason: format!(
                    "header size {header_size} exceeds image size {}",
                    bytes.len()
                ),
            })?;
        let (tensors, metadata) = parse_header(&bytes[8..header_end])?;
        check_extents(&tensors, (bytes.len() - header_end) as u64)?;
        Ok(SafeTensors {
            source: Source::Memory(bytes),
            data_offset: 8 + header_size,
            tensors,
            metadata,
        })
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| Error::ModelError {
            reason: format!("tensor not found: {name}"),
        })
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Read raw tensor data as bytes
    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::ModelError {
                reason: format!("tensor not found: {name}"),
            })?
            .clone();

        let abs_start = self.data_offset + info.data_start as u64;
        let size = info.size_bytes();

        match &mut self.source {
            Source::File(file) => {
                let mut buf = vec![0u8; size];
                file.seek(SeekFrom::Start(abs_start))
                    .map_err(|e| Error::ModelError {
                        reason: format!("IO seek error: {e}"),
                    })?;
                file.read_exact(&mut buf).map_err(|e| Error::ModelError {
                    reason: format!("IO read error: {e}"),
                })?;
                Ok(buf)
            }
            Source::Memory(bytes) => {
                let start = abs_start as usize;
                bytes
                    .get(start..start.saturating_add(size))
                    .map(<[u8]>::to_vec)
                    .ok_or_else(|| Error::ModelError {
                        reason: format!("tensor '{name}' lies outside the SafeTensors image"),
                    })
            }
        }
    }
}

/// Checks that every tensor lies inside the `data_len` bytes after the header
/// and holds exactly the bytes its shape and dtype need.
///
/// Loading trusts both: a shape larger than its data would read past the
/// tensor's buffer.
fn check_extents(tensors: &HashMap<String, TensorInfo>, data_len: u64) -> Result<()> {
    for info in tensors.values() {
        let (start, end) = (info.data_start, info.data_end);
        if start > end || end as u64 > data_len {
            return Err(Error::ModelError {
                reason: format!(
                    "tensor '{}' data_offsets [{start}, {end}] exceed the {data_len}-byte data \
                     section",
                    info.name
                ),
            });
        }
        let needed = info
            .shape
            .iter()
            .try_fold(info.dtype.size_in_bytes(), |bytes, &dim| {
                bytes.checked_mul(dim)
            });
        if needed != Some(end - start) {
            return Err(Error::ModelError {
                reason: format!(
                    "tensor '{}' of {:?} {:?} does not fit its {} bytes of data",
                    info.name,
                    info.dtype,
                    info.shape,
                    end - start
                ),
            });
        }
    }
    Ok(())
}

/// Tensor table and `__metadata__` of a SafeTensors JSON header.
type ParsedHeader = (HashMap<String, TensorInfo>, HashMap<String, String>);

/// Parse the JSON header that follows the 8-byte size field.
fn parse_header(header_buf: &[u8]) -> Result<ParsedHeader> {
    let header_str = std::str::from_utf8(header_buf).map_err(|e| Error::ModelError {
        reason: format!("invalid UTF-8 in header: {e}"),
    })?;

    let header: serde_json::Value =
        serde_json::from_str(header_str).map_err(|e| Error::ModelError {
            reason: format!("JSON parse error: {e}"),
        })?;

    let header_obj = header.as_object().ok_or_else(|| Error::ModelError {
        reason: "header is not a JSON object".into(),
    })?;

    let mut tensors = HashMap::new();
    let mut metadata = HashMap::new();

    for (key, value) in header_obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = value.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
        } else {
            let obj = value.as_object().ok_or_else(|| Error::ModelError {
                reason: format!("tensor '{key}' is not an object"),
            })?;

            let dtype_str =
                obj.get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| Error::ModelError {
                        reason: format!("tensor '{key}' missing dtype"),
                    })?;

            let dtype = parse_dtype(dtype_str)?;

            let shape: Vec<usize> = obj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::ModelError {
                    reason: format!("tensor '{key}' missing shape"),
                })?
                .iter()
                .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect::<Option<_>>()
                .ok_or_else(|| Error::ModelError {
                    reason: format!("tensor '{key}' has a shape that is not whole numbers"),
                })?;

            let offsets = obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::ModelError {
                    reason: format!("tensor '{key}' missing data_offsets"),
                })?;

            if offsets.len() != 2 {
                return Err(Error::ModelError {
                    reason: format!("tensor '{key}' data_offsets must have 2 elements"),
                });
            }

            let data_start = offsets[0].as_u64().ok_or_else(|| Error::ModelError {
                reason: format!("tensor '{key}' invalid data_offsets[0]"),
            })? as usize;

            let data_end = offsets[1].as_u64().ok_or_else(|| Error::ModelError {
                reason: format!("tensor '{key}' invalid data_offsets[1]"),
            })? as usize;

            tensors.insert(
                key.clone(),
                TensorInfo {
                    name: key.clone(),
                    dtype,
                    shape,
                    data_start,
                    data_end,
                },
            );
        }
    }

    Ok((tensors, metadata))
}

pub(super) fn parse_dtype(s: &str) -> Result<DType> {
    match s {
        "F32" | "f32" | "float32" => Ok(DType::F32),
        "F16" | "f16" | "float16" => Ok(DType::F16),
        "BF16" | "bf16" | "bfloat16" => Ok(DType::BF16),
        "F64" | "f64" | "float64" => Ok(DType::F64),
        "I32" | "i32" | "int32" => Ok(DType::I32),
        "I64" | "i64" | "int64" => Ok(DType::I64),
        "U32" | "u32" | "uint32" => Ok(DType::U32),
        "U64" | "u64" | "uint64" => Ok(DType::U64),
        "I16" | "i16" | "int16" => Ok(DType::I16),
        "U16" | "u16" | "uint16" => Ok(DType::U16),
        "I8" | "i8" | "int8" => Ok(DType::I8),
        // GPT-NeoX checkpoints store their causal-mask buffer as U8.
        "U8" | "u8" | "uint8" => Ok(DType::U8),
        "BOOL" | "bool" => Ok(DType::Bool),
        _ => Err(Error::ModelError {
            reason: format!("unsupported SafeTensors dtype: {s}"),
        }),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    pub(in super::super) fn create_test_file() -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();

        let header = serde_json::json!({
            "__metadata__": { "format": "pt" },
            "weight": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, 24]
            }
        });
        let header_str = header.to_string();
        let header_bytes = header_str.as_bytes();

        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();

        for f in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            file.write_all(&f.to_le_bytes()).unwrap();
        }
        file.flush().unwrap();
        file
    }

    #[test]
    fn test_open_and_metadata() {
        let f = create_test_file();
        let st = SafeTensors::open(f.path()).unwrap();
        assert_eq!(st.len(), 1);
        assert_eq!(st.metadata().get("format"), Some(&"pt".to_string()));
    }

    #[test]
    fn test_tensor_info() {
        let f = create_test_file();
        let st = SafeTensors::open(f.path()).unwrap();
        let info = st.tensor_info("weight").unwrap();
        assert_eq!(info.dtype, DType::F32);
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.numel(), 6);
        assert_eq!(info.size_bytes(), 24);
    }

    #[test]
    fn test_from_bytes_matches_open() {
        let f = create_test_file();
        let bytes = std::fs::read(f.path()).unwrap();
        let mut from_file = SafeTensors::open(f.path()).unwrap();
        let mut from_memory = SafeTensors::from_bytes(bytes).unwrap();
        assert_eq!(
            from_memory.metadata().get("format"),
            Some(&"pt".to_string())
        );
        assert_eq!(from_memory.tensor_info("weight").unwrap().shape, vec![2, 3]);
        assert_eq!(
            from_memory.read_tensor_bytes("weight").unwrap(),
            from_file.read_tensor_bytes("weight").unwrap()
        );
    }

    #[test]
    fn test_from_bytes_rejects_truncated_image() {
        let f = create_test_file();
        let mut bytes = std::fs::read(f.path()).unwrap();
        bytes.truncate(bytes.len() - 4);
        let msg = match SafeTensors::from_bytes(bytes) {
            Ok(_) => panic!("a truncated data section must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("weight"),
            "error should name the tensor: {msg}"
        );
        assert!(SafeTensors::from_bytes(vec![1, 2, 3]).is_err());
    }

    /// A file whose one F32 tensor `w` claims `shape` and `offsets` over eight
    /// bytes of data.
    fn claiming(shape: &str, offsets: &str) -> NamedTempFile {
        let header =
            format!(r#"{{"w":{{"dtype":"F32","shape":{shape},"data_offsets":{offsets}}}}}"#);
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&[0u8; 8]).unwrap();
        file.flush().unwrap();
        file
    }

    /// A tensor that is not exactly the bytes its shape needs, or that lies
    /// outside the file, is refused before anything loads it.
    #[test]
    fn a_tensor_that_does_not_fit_its_data_is_refused() {
        let good = claiming("[2]", "[0,8]");
        assert!(SafeTensors::open(good.path()).is_ok());
        for (shape, offsets) in [
            ("[1000]", "[0,8]"),
            ("[1]", "[0,8]"),
            ("[2]", "[8,0]"),
            ("[2]", "[8,16]"),
            ("[2]", "[0,18446744073709551615]"),
            ("[4611686018427387904,4]", "[0,0]"),
            ("[2,-1]", "[0,8]"),
            ("[2,1.5]", "[0,8]"),
        ] {
            let bad = claiming(shape, offsets);
            assert!(
                SafeTensors::open(bad.path()).is_err(),
                "opened: shape {shape}, offsets {offsets}"
            );
            let bytes = std::fs::read(bad.path()).unwrap();
            assert!(
                SafeTensors::from_bytes(bytes).is_err(),
                "read: shape {shape}, offsets {offsets}"
            );
        }
    }

    #[test]
    fn test_tensor_not_found() {
        let f = create_test_file();
        let st = SafeTensors::open(f.path()).unwrap();
        assert!(st.tensor_info("nonexistent").is_err());
    }

    /// An unsupported dtype string must fail with an `Err` naming the dtype,
    /// never a panic — checked at `SafeTensors::open`, where `parse_dtype` runs.
    #[test]
    fn test_load_tensor_unsupported_dtype_names_it() {
        let mut file = NamedTempFile::new().unwrap();
        let header = serde_json::json!({
            "w": { "dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, 1] }
        });
        let header_str = header.to_string();
        let header_bytes = header_str.as_bytes();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&[0u8]).unwrap();
        file.flush().unwrap();

        // `unwrap_err` would require `SafeTensors: Debug`; match instead of
        // widening the public type's derives just to satisfy a test.
        let msg = match SafeTensors::open(file.path()) {
            Ok(_) => panic!("expected an error naming the unsupported dtype"),
            Err(e) => e.to_string(),
        };
        assert!(
            msg.contains("F8_E4M3"),
            "error should name the dtype: {msg}"
        );
    }
}
