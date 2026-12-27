//! Minimal pickle virtual machine covering the opcodes `torch.save` emits.

use super::reader::{
    append, from_utf8, memo_get, pop, pop_to_mark, read_bytes, read_exact, read_i32, read_line,
    read_signed_long, read_u16, read_u32, read_u64, set_items,
};
use super::reduce::{apply_reduce, build, finalize_root, new_object, resolve_persistent_id};
use super::types::{PValue, PtContents};
use crate::error::{Error, Result};
use std::collections::HashMap;
use std::io::{Cursor, Read};

pub(super) fn parse_pickle(bytes: &[u8]) -> Result<PtContents> {
    let mut cur = Cursor::new(bytes);
    let mut stack: Vec<PValue> = Vec::new();
    let mut memo: HashMap<u32, PValue> = HashMap::new();
    let mut marks: Vec<usize> = Vec::new();

    loop {
        let mut op = [0u8; 1];
        cur.read_exact(&mut op).map_err(|e| Error::ModelError {
            reason: format!("truncated pickle: {e}"),
        })?;
        match op[0] {
            0x80 => {
                // PROTO
                let mut v = [0u8; 1];
                read_exact(&mut cur, &mut v)?;
            }
            0x95 => {
                // FRAME
                let mut v = [0u8; 8];
                read_exact(&mut cur, &mut v)?;
            }
            b'}' => stack.push(PValue::dict()),
            b']' => stack.push(PValue::list(Vec::new())),
            b')' => stack.push(PValue::Tuple(Vec::new())),
            b'(' => marks.push(stack.len()),
            0x8c => {
                // SHORT_BINUNICODE
                let mut len = [0u8; 1];
                read_exact(&mut cur, &mut len)?;
                let mut buf = vec![0u8; len[0] as usize];
                read_exact(&mut cur, &mut buf)?;
                stack.push(PValue::Str(from_utf8(buf)?));
            }
            0x8d | b'X' => {
                // BINUNICODE8 (8-byte len) / BINUNICODE (4-byte len)
                let len = if op[0] == 0x8d {
                    read_u64(&mut cur)? as usize
                } else {
                    read_u32(&mut cur)? as usize
                };
                let buf = read_bytes(&mut cur, len)?;
                stack.push(PValue::Str(from_utf8(buf)?));
            }
            b'K' => {
                let mut v = [0u8; 1];
                read_exact(&mut cur, &mut v)?;
                stack.push(PValue::Int(v[0] as i64));
            }
            b'M' => {
                let v = read_u16(&mut cur)?;
                stack.push(PValue::Int(v as i64));
            }
            b'J' => {
                let v = read_i32(&mut cur)?;
                stack.push(PValue::Int(v as i64));
            }
            b'G' => {
                // BINFLOAT: 8-byte big-endian IEEE 754 double
                let mut v = [0u8; 8];
                read_exact(&mut cur, &mut v)?;
                stack.push(PValue::Float(f64::from_be_bytes(v)));
            }
            0x8a => {
                // LONG1: one-byte length, little-endian signed
                let mut len = [0u8; 1];
                read_exact(&mut cur, &mut len)?;
                stack.push(read_signed_long(&mut cur, len[0] as usize)?);
            }
            0x8b => {
                // LONG4: four-byte length
                let len = read_u32(&mut cur)? as usize;
                stack.push(read_signed_long(&mut cur, len)?);
            }
            0x85 => {
                // TUPLE1
                let a = pop(&mut stack)?;
                stack.push(PValue::Tuple(vec![a]));
            }
            0x86 => {
                // TUPLE2
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(PValue::Tuple(vec![a, b]));
            }
            0x87 => {
                // TUPLE3
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                stack.push(PValue::Tuple(vec![a, b, c]));
            }
            b't' => {
                let items = pop_to_mark(&mut stack, &mut marks, "TUPLE")?;
                stack.push(PValue::Tuple(items));
            }
            b'l' => {
                let items = pop_to_mark(&mut stack, &mut marks, "LIST")?;
                stack.push(PValue::list(items));
            }
            // SETITEMS
            b'u' => {
                let items = pop_to_mark(&mut stack, &mut marks, "SETITEMS")?;
                let mut iter = items.into_iter();
                let pairs = std::iter::from_fn(|| Some((iter.next()?, iter.next()?)));
                set_items(&stack, pairs)?;
            }
            // SETITEM
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                set_items(&stack, std::iter::once((k, v)))?;
            }
            // APPENDS, ADDITEMS
            b'e' | 0x90 => {
                let items = pop_to_mark(&mut stack, &mut marks, "APPENDS")?;
                append(&stack, items)?;
            }
            // APPEND: how Python writes a list of one item.
            b'a' => {
                let item = pop(&mut stack)?;
                append(&stack, vec![item])?;
            }
            // EMPTY_SET
            0x8f => stack.push(PValue::list(Vec::new())),
            // SHORT_BINBYTES, BINBYTES, BINBYTES8: no tensor or scalar is one.
            b'C' | b'B' | 0x8e => {
                let len = match op[0] {
                    b'C' => {
                        let mut len = [0u8; 1];
                        read_exact(&mut cur, &mut len)?;
                        usize::from(len[0])
                    }
                    b'B' => read_u32(&mut cur)? as usize,
                    _ => usize::try_from(read_u64(&mut cur)?).unwrap_or(usize::MAX),
                };
                read_bytes(&mut cur, len)?;
                stack.push(PValue::Opaque("builtins".into(), "bytes".into()));
            }
            // POP, POP_MARK
            b'0' => {
                pop(&mut stack)?;
            }
            b'1' => {
                pop_to_mark(&mut stack, &mut marks, "POP_MARK")?;
            }
            // NEWOBJ, NEWOBJ_EX: an instance of a class the reader does not run.
            0x81 | 0x92 => {
                pop(&mut stack)?;
                if op[0] == 0x92 {
                    pop(&mut stack)?;
                }
                let class = pop(&mut stack)?;
                stack.push(new_object(class)?);
            }
            b'c' => {
                // GLOBAL: two newline-terminated strings (module, qualname)
                let module = read_line(&mut cur)?;
                let name = read_line(&mut cur)?;
                stack.push(PValue::Global(module, name));
            }
            0x93 => {
                // STACK_GLOBAL
                let name = match pop(&mut stack)? {
                    PValue::Str(s) => s,
                    _ => {
                        return Err(Error::ModelError {
                            reason: "STACK_GLOBAL: name is not a string".into(),
                        });
                    }
                };
                let module = match pop(&mut stack)? {
                    PValue::Str(s) => s,
                    _ => {
                        return Err(Error::ModelError {
                            reason: "STACK_GLOBAL: module is not a string".into(),
                        });
                    }
                };
                stack.push(PValue::Global(module, name));
            }
            b'R' => {
                // REDUCE: args = pop; func = pop; call func(*args)
                let args = match pop(&mut stack)? {
                    PValue::Tuple(a) => a,
                    other => vec![other],
                };
                let func = pop(&mut stack)?;
                let result = apply_reduce(func, args)?;
                stack.push(result);
            }
            // BUILD
            b'b' => {
                let state = pop(&mut stack)?;
                build(&mut stack, state)?;
            }
            b'Q' => {
                // BINPERSID: pop(pid) and push persistent_load(pid).
                let pid = pop(&mut stack)?;
                stack.push(resolve_persistent_id(pid)?);
            }
            0x94 => {
                // MEMOIZE
                let top = stack.last().ok_or_else(|| Error::ModelError {
                    reason: "MEMOIZE with empty stack".into(),
                })?;
                memo.insert(memo.len() as u32, top.clone());
            }
            b'q' => {
                // BINPUT: 1-byte memo index
                let mut idx = [0u8; 1];
                read_exact(&mut cur, &mut idx)?;
                if let Some(top) = stack.last() {
                    memo.insert(idx[0] as u32, top.clone());
                }
            }
            b'r' => {
                // LONG_BINPUT: 4-byte memo index
                let idx = read_u32(&mut cur)?;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            b'h' => {
                let mut idx = [0u8; 1];
                read_exact(&mut cur, &mut idx)?;
                let v = memo_get(&memo, idx[0] as u32)?;
                stack.push(v);
            }
            b'j' => {
                let idx = read_u32(&mut cur)?;
                let v = memo_get(&memo, idx)?;
                stack.push(v);
            }
            0x89 => stack.push(PValue::Bool(false)),
            0x88 => stack.push(PValue::Bool(true)),
            b'N' => stack.push(PValue::None),
            b'.' => break, // STOP
            other => {
                return Err(Error::ModelError {
                    reason: format!("unsupported pickle opcode {:#04x}", other),
                });
            }
        }
    }

    let root = stack.pop().ok_or_else(|| Error::ModelError {
        reason: "pickle ended with empty stack".into(),
    })?;
    finalize_root(root)
}

#[cfg(test)]
mod tests {
    use super::super::api::load_tensor_pt;
    use super::super::reduce::{as_usize_tuple, dtype_from_global};
    use super::super::types::PtScalar;
    use super::*;
    use numr::dtype::DType;

    #[test]
    fn rejects_non_zip() {
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};
        let tmp = std::env::temp_dir().join("boostr_torch_pt_non_zip.pt");
        std::fs::write(&tmp, b"not a zip").unwrap();
        let device = CpuDevice::new();
        let res = load_tensor_pt::<CpuRuntime>(&tmp, None, &device);
        assert!(res.is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn rejects_missing_file() {
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};
        let device = CpuDevice::new();
        let res = load_tensor_pt::<CpuRuntime>("/nonexistent-kokoro-voice-xyz.pt", None, &device);
        assert!(res.is_err());
    }

    #[test]
    fn dtype_from_global_maps_common_torch_types() {
        let f32 = PValue::Global("torch".into(), "FloatStorage".into());
        assert_eq!(dtype_from_global(&f32).unwrap(), DType::F32);
        let f64 = PValue::Global("torch".into(), "DoubleStorage".into());
        assert_eq!(dtype_from_global(&f64).unwrap(), DType::F64);
        let bad = PValue::Global("torch".into(), "NewFangledStorage".into());
        assert!(dtype_from_global(&bad).is_err());
        let half = PValue::Global("torch".into(), "HalfStorage".into());
        assert_eq!(dtype_from_global(&half).unwrap(), DType::F16);
        let bf16 = PValue::Global("torch".into(), "BFloat16Storage".into());
        assert_eq!(dtype_from_global(&bf16).unwrap(), DType::BF16);
        let untyped = PValue::Global("torch".into(), "UntypedStorage".into());
        let e = dtype_from_global(&untyped).unwrap_err().to_string();
        assert!(e.contains("torch.UntypedStorage"), "{e}");
    }

    #[test]
    fn negative_sizes_are_an_error() {
        let shape = PValue::Tuple(vec![PValue::Int(2), PValue::Int(-1)]);
        assert!(as_usize_tuple(&shape).is_err());
    }

    #[test]
    fn as_usize_tuple_rejects_non_tuple() {
        assert!(as_usize_tuple(&PValue::Int(3)).is_err());
    }

    /// `{"t": 2.5, "n": 7, "on": True, "s": "fp32", "d": {"x": -0.125}}`
    /// at protocol 2: BINFLOAT values and nested scalars land in `scalars`.
    #[test]
    fn binfloat_and_nested_scalars_are_kept() {
        let mut p = vec![0x80, 2, b'}', b'(', 0x8c, 1, b't', b'G'];
        p.extend_from_slice(&2.5f64.to_be_bytes());
        p.extend_from_slice(&[0x8c, 1, b'n', b'K', 7, 0x8c, 2, b'o', b'n', 0x88]);
        p.extend_from_slice(&[0x8c, 1, b's', 0x8c, 4, b'f', b'p', b'3', b'2']);
        p.extend_from_slice(&[0x8c, 1, b'd', b'}', 0x8c, 1, b'x', b'G']);
        p.extend_from_slice(&(-0.125f64).to_be_bytes());
        p.extend_from_slice(b"su.");
        let contents = parse_pickle(&p).unwrap();
        assert!(contents.tensors.is_empty());
        let s = &contents.scalars;
        assert_eq!(s.get("t"), Some(&PtScalar::Float(2.5)));
        assert_eq!(s.get("n"), Some(&PtScalar::Int(7)));
        assert_eq!(s.get("on"), Some(&PtScalar::Bool(true)));
        assert_eq!(s.get("s"), Some(&PtScalar::Str("fp32".into())));
        assert_eq!(s.get("d.x"), Some(&PtScalar::Float(-0.125)));
    }

    /// A BINFLOAT with fewer than 8 payload bytes is an error, not a panic.
    #[test]
    fn truncated_binfloat_is_an_error() {
        let mut p = vec![0x80, 2, b'G'];
        p.extend_from_slice(&2.5f64.to_be_bytes()[..7]);
        let e = parse_pickle(&p).unwrap_err().to_string();
        assert!(e.contains("truncated pickle"), "{e}");
    }

    /// A string whose declared length exceeds what the input holds is
    /// refused before any buffer of that size is allocated.
    /// `{'a': [1], 'args': Namespace(lr=2), 'b': 3}` as Python writes it at
    /// protocol 2. A one-item list is an APPEND, a Namespace a NEWOBJ.
    #[test]
    fn a_list_of_one_and_a_namespace_are_read() {
        let mut p = b"\x80\x02}q\x00(X\x01\x00\x00\x00a]K\x01a".to_vec();
        p.extend_from_slice(b"X\x04\x00\x00\x00argscargparse\nNamespace\n)\x81}");
        p.extend_from_slice(b"X\x02\x00\x00\x00lrK\x02sbX\x01\x00\x00\x00bK\x03u.");
        let scalars = parse_pickle(&p).unwrap().scalars;
        assert_eq!(scalars.get("args.lr"), Some(&PtScalar::Int(2)));
        assert_eq!(scalars.get("b"), Some(&PtScalar::Int(3)));
    }

    /// `d = {'x': 1}; {'a': d, 'b': d}`: the second use of `d` is a memo lookup
    /// of a dict that was empty when it was memoized.
    #[test]
    fn a_dict_used_twice_keeps_its_items() {
        let p = b"\x80\x02}q\x00(X\x01\x00\x00\x00a}q\x01X\x01\x00\x00\x00xK\x01s\
                  X\x01\x00\x00\x00bh\x01u.";
        let scalars = parse_pickle(p).unwrap().scalars;
        assert_eq!(scalars.get("a.x"), Some(&PtScalar::Int(1)));
        assert_eq!(scalars.get("b.x"), Some(&PtScalar::Int(1)));
    }

    #[test]
    fn a_dict_that_holds_itself_is_an_error() {
        let p = b"\x80\x02}q\x00X\x01\x00\x00\x00ah\x00s.";
        assert!(parse_pickle(p).is_err());
    }

    #[test]
    fn oversized_declared_string_is_an_error() {
        let mut p = vec![0x80, 2, b'X'];
        p.extend_from_slice(&u32::MAX.to_le_bytes());
        p.extend_from_slice(b"ab");
        let e = parse_pickle(&p).unwrap_err().to_string();
        assert!(e.contains("truncated pickle"), "{e}");
        let mut q = vec![0x80, 4, 0x8d];
        q.extend_from_slice(&u64::MAX.to_le_bytes());
        let e = parse_pickle(&q).unwrap_err().to_string();
        assert!(e.contains("truncated pickle"), "{e}");
    }

    #[test]
    fn pickle_stack_underflow_is_an_error() {
        let mut stack: Vec<PValue> = Vec::new();
        assert!(pop(&mut stack).is_err());
    }
}
