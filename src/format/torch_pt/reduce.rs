//! Interception of `torch` rebuild/dtype/storage callables and root flattening.
//!
//! These functions translate the pickle object graph into [`PtTensorMeta`]
//! without executing any Python — `REDUCE`/`BINPERSID` are intercepted for the
//! specific `torch` globals `torch.save` emits, and everything else becomes an
//! opaque placeholder or a parse error.

use super::types::{PValue, PtContents, PtScalar, PtTensorMeta};
use crate::error::{Error, Result};
use numr::dtype::DType;
use std::collections::HashMap;

pub(super) fn apply_reduce(func: PValue, args: Vec<PValue>) -> Result<PValue> {
    let (module, name) = match &func {
        PValue::Global(m, n) => (m.as_str(), n.as_str()),
        _ => {
            return Err(Error::ModelError {
                reason: format!("REDUCE called on non-Global: {func:?}"),
            });
        }
    };
    match (module, name) {
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            // Args: (storage_ref, storage_offset, size, stride, …). The
            // trailing `requires_grad` and `backward_hooks` are ignored.
            if args.len() < 4 {
                return Err(Error::ModelError {
                    reason: format!(
                        "torch._utils.{name} expects at least 4 args (storage, offset, size, \
                         stride), got {}; the .pt file is malformed",
                        args.len()
                    ),
                });
            }
            let storage_ref = args[0].clone();
            let storage_offset = as_usize(&args[1])?;
            let size = as_usize_tuple(&args[2])?;
            let strides = as_usize_tuple(&args[3])?;
            if strides.len() != size.len() {
                return Err(Error::ModelError {
                    reason: format!(
                        "torch._utils.{name}: stride {strides:?} has {} dims but size \
                         {size:?} has {}; the .pt file is malformed",
                        strides.len(),
                        size.len()
                    ),
                });
            }

            let (dtype, storage_id, numel) = match storage_ref {
                PValue::PersistentRef {
                    dtype,
                    storage_id,
                    numel,
                } => (dtype, storage_id, numel),
                other => {
                    return Err(Error::ModelError {
                        reason: format!("storage ref is not a persistent id: {other:?}"),
                    });
                }
            };

            Ok(PValue::Tensor(PtTensorMeta {
                dtype,
                shape: size,
                strides,
                storage_id,
                storage_offset,
                storage_numel: numel,
                storage_elem_size: dtype.size_in_bytes(),
            }))
        }
        // `args[0]` is the tensor the `nn.Parameter` wraps.
        ("torch._utils", "_rebuild_parameter" | "_rebuild_parameter_with_state") => {
            args.into_iter().next().ok_or_else(|| Error::ModelError {
                reason: format!("torch._utils.{name} without a tensor; the .pt file is malformed"),
            })
        }
        ("collections", "OrderedDict" | "defaultdict") => Ok(PValue::dict()),
        _ => Ok(PValue::Opaque(module.to_string(), name.to_string())),
    }
}

/// An instance of `class`, made without running it.
pub(super) fn new_object(class: PValue) -> Result<PValue> {
    match class {
        PValue::Global(module, name) => Ok(PValue::Opaque(module, name)),
        other => Err(Error::ModelError {
            reason: format!("NEWOBJ called on non-Global: {other:?}"),
        }),
    }
}

/// Give the object on top of the stack its pickled `state`.
///
/// An `argparse.Namespace` becomes the dict of its attributes, so that the
/// arguments saved with a checkpoint can be read. Any other state is dropped.
pub(super) fn build(stack: &mut [PValue], state: PValue) -> Result<()> {
    let object = stack.last_mut().ok_or_else(|| Error::ModelError {
        reason: "BUILD without an object on the stack".into(),
    })?;
    if let (PValue::Opaque(module, name), PValue::Dict(_)) = (&*object, &state)
        && module == "argparse"
        && name == "Namespace"
    {
        *object = state;
    }
    Ok(())
}

pub(super) fn resolve_persistent_id(pid: PValue) -> Result<PValue> {
    // Tuple: ("storage", dtype_global, storage_id, device, numel)
    let items = match pid {
        PValue::Tuple(t) => t,
        other => {
            return Err(Error::ModelError {
                reason: format!("persistent_load(pid) expects tuple, got {other:?}"),
            });
        }
    };
    if items.len() < 5 {
        return Err(Error::ModelError {
            reason: format!("storage persistent_id expects 5 items, got {}", items.len()),
        });
    }
    let kind = match &items[0] {
        PValue::Str(s) => s.clone(),
        _ => {
            return Err(Error::ModelError {
                reason: "persistent_id kind must be a string".into(),
            });
        }
    };
    if kind != "storage" {
        return Err(Error::ModelError {
            reason: format!("unsupported persistent_id kind: {kind}"),
        });
    }
    let dtype_global = &items[1];
    let storage_id = match &items[2] {
        PValue::Str(s) => s.clone(),
        _ => {
            return Err(Error::ModelError {
                reason: "storage_id must be a string".into(),
            });
        }
    };
    let numel = as_usize(&items[4])?;
    let dtype = dtype_from_global(dtype_global)?;
    Ok(PValue::PersistentRef {
        dtype,
        storage_id,
        numel,
    })
}

pub(super) fn dtype_from_global(v: &PValue) -> Result<DType> {
    let (module, name) = match v {
        PValue::Global(m, n) => (m.as_str(), n.as_str()),
        _ => {
            return Err(Error::ModelError {
                reason: format!("expected dtype global, got {v:?}"),
            });
        }
    };
    if module != "torch" {
        return Err(Error::ModelError {
            reason: format!("dtype module must be torch, got {module}"),
        });
    }
    match name {
        "FloatStorage" | "float32" => Ok(DType::F32),
        "DoubleStorage" | "float64" => Ok(DType::F64),
        "HalfStorage" | "float16" => Ok(DType::F16),
        "BFloat16Storage" | "bfloat16" => Ok(DType::BF16),
        "LongStorage" | "int64" => Ok(DType::I64),
        "IntStorage" | "int32" => Ok(DType::I32),
        "ShortStorage" | "int16" => Ok(DType::I16),
        "CharStorage" | "int8" => Ok(DType::I8),
        "ByteStorage" | "uint8" => Ok(DType::U8),
        "BoolStorage" | "bool" => Ok(DType::Bool),
        // `torch.save` writes a tensor's storage typed (`torch.HalfStorage`,
        // …). An `UntypedStorage` is a bare byte buffer with no element
        // type, so it cannot back a tensor read here.
        "UntypedStorage" => Err(Error::ModelError {
            reason: "storage torch.UntypedStorage has no element type, so no tensor can be \
                     read from it; re-save the tensors with torch.save"
                .into(),
        }),
        other => Err(Error::ModelError {
            reason: format!("unsupported torch dtype: torch.{other}"),
        }),
    }
}

pub(super) fn as_i64(v: &PValue) -> Result<i64> {
    match v {
        PValue::Int(i) => Ok(*i),
        PValue::Bool(b) => Ok(*b as i64),
        other => Err(Error::ModelError {
            reason: format!("expected int, got {other:?}"),
        }),
    }
}

/// A non-negative pickle int: a size, stride, offset or element count.
pub(super) fn as_usize(v: &PValue) -> Result<usize> {
    let i = as_i64(v)?;
    usize::try_from(i).map_err(|_| Error::ModelError {
        reason: format!("expected a non-negative size, stride or offset, got {i}"),
    })
}

pub(super) fn as_usize_tuple(v: &PValue) -> Result<Vec<usize>> {
    match v {
        PValue::Tuple(items) => items.iter().map(as_usize).collect(),
        PValue::List(items) => items.borrow().iter().map(as_usize).collect(),
        other => Err(Error::ModelError {
            reason: format!("expected shape tuple, got {other:?}"),
        }),
    }
}

pub(super) fn finalize_root(root: PValue) -> Result<PtContents> {
    let mut raw = HashMap::new();
    let mut raw_scalars = HashMap::new();
    match root {
        PValue::Tensor(meta) => {
            raw.insert(String::new(), meta);
        }
        PValue::Dict(_) => {
            // Recursively flatten nested dicts. Kokoro's
            // `kokoro-v1_0.pth` is `{top: {module: {sub: tensor, …}}, …}`.
            flatten_into("", &root, 0, &mut raw, &mut raw_scalars)?;
            if raw.is_empty() && raw_scalars.is_empty() {
                return Err(Error::ModelError {
                    reason: "dict contained no recognizable tensors or scalars".into(),
                });
            }
        }
        other => {
            return Err(Error::ModelError {
                reason: format!("unexpected pickle root: {other:?}"),
            });
        }
    }
    // Strip `module.` segments inserted by `torch.nn.DataParallel`. They can
    // appear anywhere in the path (top, second-level, rarely deeper) and
    // aren't semantically meaningful. Flattening is done first so the
    // transformation is a plain string operation on final keys.
    let tensors: HashMap<String, PtTensorMeta> = raw
        .into_iter()
        .map(|(k, v)| (strip_module_segments(&k), v))
        .collect();
    let scalars: HashMap<String, PtScalar> = raw_scalars
        .into_iter()
        .map(|(k, v)| (strip_module_segments(&k), v))
        .collect();
    Ok(PtContents { tensors, scalars })
}

/// Deepest nesting of dicts that is flattened. A dict may hold itself.
const MAX_DEPTH: usize = 64;

fn strip_module_segments(key: &str) -> String {
    key.split('.')
        .filter(|seg| *seg != "module")
        .collect::<Vec<_>>()
        .join(".")
}

/// Walk the pickle dict tree, appending `.`-separated key segments and
/// inserting tensor leaves into `out` and `bool`/`int`/`float`/`str` leaves
/// into `scalars`. `module.` stripping happens in [`finalize_root`] as a
/// post-pass.
fn flatten_into(
    prefix: &str,
    value: &PValue,
    depth: usize,
    out: &mut HashMap<String, PtTensorMeta>,
    scalars: &mut HashMap<String, PtScalar>,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::ModelError {
            reason: format!("dicts are nested deeper than {MAX_DEPTH}, at {prefix:?}"),
        });
    }
    let scalar = match value {
        PValue::Tensor(meta) => {
            out.insert(prefix.to_string(), meta.clone());
            return Ok(());
        }
        PValue::Dict(entries) => {
            for (k, v) in entries.borrow().iter() {
                let key = match k {
                    PValue::Str(s) => s.as_str(),
                    _ => continue,
                };
                let next_prefix = match prefix {
                    "" => key.to_string(),
                    p => format!("{p}.{key}"),
                };
                flatten_into(&next_prefix, v, depth + 1, out, scalars)?;
            }
            return Ok(());
        }
        PValue::Bool(b) => PtScalar::Bool(*b),
        PValue::Int(i) => PtScalar::Int(*i),
        PValue::Float(f) => PtScalar::Float(*f),
        PValue::Str(s) => PtScalar::Str(s.clone()),
        // List/tuple/opaque values are ignored.
        _ => return Ok(()),
    };
    if !prefix.is_empty() {
        scalars.insert(prefix.to_string(), scalar);
    }
    Ok(())
}
