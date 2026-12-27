//! Operations refuse operands that do not fit, and read views by their layout.
//!
//! Each refused call here once read or wrote outside its buffers, or stopped
//! the process.

use boostr::ops::traits::CalibrationOps;
use boostr::ops::traits::architecture::ssm_kernels::SsmKernelOps;
use boostr::ops::traits::{
    AlibiOps, AttnOutLayout, FlashAttentionOps, FusedOptimizerOps, Int4GroupSize, KvCacheOps,
    KvCacheQuantOps, MoEOps, PagedAttentionOps,
};
use numr::dtype::DType;
use numr::ops::{ScalarOps, ShapeOps, UtilityOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

type T = Tensor<CpuRuntime>;

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    (CpuRuntime::default_client(&device), device)
}

/// Distinct values, so that a wrong element shows.
fn ramp(shape: &[usize], device: &CpuDevice) -> T {
    let data: Vec<f32> = (0..shape.iter().product())
        .map(|i: usize| ((i * 37 % 101) as f32 - 50.0) * 0.02)
        .collect();
    T::from_slice(&data, shape, device).unwrap()
}

fn i32s(data: &[i32], device: &CpuDevice) -> T {
    T::from_slice(data, &[data.len()], device).unwrap()
}

/// The same values as `t`, in memory with its last two axes swapped.
fn as_view(t: &T) -> T {
    let view = t
        .transpose(-2, -1)
        .unwrap()
        .contiguous()
        .unwrap()
        .transpose(-2, -1)
        .unwrap();
    assert!(!view.is_contiguous());
    view
}

fn values(t: &T) -> Vec<f32> {
    t.contiguous().unwrap().to_vec::<f32>()
}

#[test]
fn kv_cache_update_refuses_what_does_not_fit() {
    let (client, device) = setup();
    let cache = || ramp(&[1, 2, 8, 4], &device);
    let new = ramp(&[1, 2, 3, 4], &device);
    let small = ramp(&[1, 2, 1, 4], &device);
    let (k, v) = (cache(), cache());

    assert!(client.kv_cache_update(&k, &small, &new, &new, 0).is_err());
    assert!(client.kv_cache_update(&k, &v, &new, &small, 0).is_err());
    assert!(client.kv_cache_update(&k, &v, &new, &new, 6).is_err());
    assert!(
        client
            .kv_cache_update(&k, &v, &new, &new, usize::MAX)
            .is_err()
    );
    // The cache is written in place, which a view cannot take.
    assert!(
        client
            .kv_cache_update(&as_view(&k), &v, &new, &new, 0)
            .is_err()
    );
    assert_eq!(values(&v), values(&cache()));
}

#[test]
fn kv_cache_update_reads_a_view_by_its_layout() {
    let (client, device) = setup();
    let new = ramp(&[2, 3, 2, 4], &device);
    let zeros = || T::zeros(&[2, 3, 8, 4], DType::F32, &device).unwrap();
    let (k, v) = (zeros(), zeros());
    client
        .kv_cache_update(&k, &v, &as_view(&new), &new, 5)
        .unwrap();
    assert_eq!(values(&k), values(&v));
    assert_eq!(values(&k.narrow(2, 5, 2).unwrap()), values(&new));
    assert!(
        values(&k.narrow(2, 0, 5).unwrap())
            .iter()
            .all(|x| *x == 0.0)
    );
    assert!(
        values(&k.narrow(2, 7, 1).unwrap())
            .iter()
            .all(|x| *x == 0.0)
    );
}

#[test]
fn a_batched_update_writes_nothing_when_one_layer_does_not_fit() {
    let (client, device) = setup();
    let zeros = || T::zeros(&[1, 2, 4, 4], DType::F32, &device).unwrap();
    let (k0, v0, k1) = (zeros(), zeros(), zeros());
    let short = T::zeros(&[1, 2, 2, 4], DType::F32, &device).unwrap();
    let new = ramp(&[1, 2, 1, 4], &device);
    let result = client.kv_cache_update_batched(
        &[&k0, &k1],
        &[&v0, &short],
        &[&new, &new],
        &[&new, &new],
        4,
        3,
    );
    assert!(result.is_err());
    assert!(values(&k0).iter().all(|x| *x == 0.0));
}

#[test]
fn block_moves_refuse_a_view() {
    let (client, device) = setup();
    let cache = ramp(&[4, 2, 2, 4], &device);
    let view = as_view(&cache);
    let map = i32s(&[0, 1], &device);
    assert!(client.copy_blocks(&view, &cache, &map, 2, 4, 2).is_err());
    assert!(client.swap_blocks(&cache, &view, &map, 2, 4, 2).is_err());
    assert!(client.copy_blocks(&cache, &cache, &map, 2, 4, 2).is_ok());
}

#[test]
fn reshape_and_cache_checks_its_shapes() {
    let (client, device) = setup();
    let tokens = ramp(&[3, 2, 4], &device);
    let cache = || T::zeros(&[2, 4, 2, 4], DType::F32, &device).unwrap();
    let (k, v) = (cache(), cache());
    let slots = i32s(&[0, 5, 7], &device);
    let small = T::zeros(&[1, 4, 2, 4], DType::F32, &device).unwrap();
    assert!(
        client
            .reshape_and_cache(&tokens, &tokens, &k, &small, &slots, 4)
            .is_err()
    );
    assert!(
        client
            .reshape_and_cache(&tokens, &tokens, &k, &v, &slots, 0)
            .is_err()
    );
    client
        .reshape_and_cache(&as_view(&tokens), &tokens, &k, &v, &slots, 4)
        .unwrap();
    assert_eq!(values(&k), values(&v));
    assert_eq!(
        values(&k.narrow(0, 1, 1).unwrap().narrow(1, 3, 1).unwrap()),
        values(&tokens.narrow(0, 2, 1).unwrap())
    );
}

#[test]
fn alibi_refuses_counts_larger_than_the_scores() {
    let (client, device) = setup();
    let scores = ramp(&[1, 2, 3, 3], &device);
    let before = values(&scores);
    assert!(client.alibi_add_bias(&scores, 1, 2, 3, 300).is_err());
    assert!(
        client
            .alibi_add_bias_causal(&scores, 1, 200, 3, 3, 0)
            .is_err()
    );
    assert!(
        client
            .alibi_add_bias(&as_view(&scores), 1, 2, 3, 3)
            .is_err()
    );
    assert_eq!(values(&scores), before);
}

#[test]
fn kv_quantisers_refuse_counts_that_do_not_match() {
    let (client, device) = setup();
    let x = ramp(&[4, 64], &device);
    let huge = usize::MAX / 2;
    assert!(client.quantize_kv_fp8_per_token(&x, huge, 64).is_err());
    assert!(client.quantize_kv_fp8_per_head(&x, 4, huge, 64).is_err());
    assert!(client.quantize_kv_int8(&x, 5, 64).is_err());
    let group = Int4GroupSize::Group32;
    assert!(client.quantize_kv_int4(&x, 4, huge, group).is_err());

    let plain = client.quantize_kv_int8(&x, 4, 64).unwrap();
    let view = client.quantize_kv_int8(&as_view(&x), 4, 64).unwrap();
    assert_eq!(plain.0.to_vec::<i8>(), view.0.to_vec::<i8>());
}

#[test]
fn single_token_attention_reads_a_view_by_its_layout() {
    let (client, device) = setup();
    let q = ramp(&[3, 2, 1, 4], &device);
    let kv = ramp(&[3, 2, 5, 4], &device);
    let run = |q: &T, kv: &T| {
        let (out, _) = client
            .flash_attention_fwd(
                q,
                kv,
                kv,
                2,
                2,
                4,
                false,
                0,
                None,
                None,
                AttnOutLayout::HeadMajor,
            )
            .unwrap();
        values(&out)
    };
    let want = run(&q, &kv);
    // Batch and heads swapped in memory, and a slice that starts late.
    let swapped = q
        .transpose(0, 1)
        .unwrap()
        .contiguous()
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert_eq!(run(&swapped, &kv), want);
    let late = client.cat(&[&kv, &kv], 0).unwrap().narrow(0, 3, 3).unwrap();
    assert_eq!(run(&q, &late), want);
    assert_eq!(run(&q, &as_view(&kv)), want);
}

#[test]
fn attention_refuses_head_counts_that_do_not_match() {
    let (client, device) = setup();
    let q = ramp(&[1, 4, 3, 8], &device);
    for (heads, kv_heads, dim) in [(4, 0, 8), (4, 3, 8), (8, 4, 8), (4, 4, 16)] {
        let result = client.flash_attention_fwd(
            &q,
            &q,
            &q,
            heads,
            kv_heads,
            dim,
            true,
            0,
            None,
            None,
            AttnOutLayout::HeadMajor,
        );
        assert!(result.is_err(), "{heads} {kv_heads} {dim}");
    }
}

#[test]
fn paged_attention_refuses_a_block_outside_the_cache() {
    let (client, device) = setup();
    let q = ramp(&[1, 2, 1, 4], &device);
    let blocks = ramp(&[3, 2, 2, 4], &device);
    let run = |table: &[i32], len: usize| {
        let table = T::from_slice(table, &[1, table.len()], &device).unwrap();
        client.paged_attention_fwd(
            &q, &blocks, &blocks, &table, 2, 2, 1, len, 4, 2, false, None,
        )
    };
    assert!(run(&[0, 3], 4).is_err());
    assert!(run(&[0, -1], 4).is_err());
    assert!(run(&[0, 1], 5).is_err());
    // An entry past the sequence is padding.
    assert!(run(&[2, -1], 2).is_ok());
}

#[test]
fn optimizers_take_views_and_refuse_mixed_types() {
    let (client, device) = setup();
    let (p, g) = (ramp(&[3, 4], &device), ramp(&[3, 4], &device));
    let zero = T::zeros(&[3, 4], DType::F32, &device).unwrap();
    let step =
        |p: &T, g: &T| client.fused_adamw_step(p, g, &zero, &zero, 0.1, 0.9, 0.99, 1e-8, 0.01, 0.1);
    let want = step(&p, &g).unwrap();
    let got = step(&as_view(&p), &as_view(&g)).unwrap();
    assert_eq!(values(&got.0), values(&want.0));
    let wide = T::zeros(&[3, 4], DType::F64, &device).unwrap();
    assert!(step(&p, &wide).is_err());
}

#[test]
fn expert_routing_refuses_ids_and_offsets_out_of_range() {
    let (client, device) = setup();
    let tokens = ramp(&[4, 3], &device);
    let ids = T::from_slice(&[0i32, 1, 2, 9], &[4, 1], &device).unwrap();
    assert!(client.moe_permute_tokens(&tokens, &ids, 3).is_err());
    assert!(
        client
            .moe_permute_tokens(&tokens, &ids, usize::MAX)
            .is_err()
    );
    let weights = ramp(&[2, 3, 5], &device);
    for offsets in [[0, 5, 4], [0, 2, 3], [1, 2, 4], [0, -1, 4]] {
        let offsets = i32s(&offsets, &device);
        assert!(
            client
                .moe_grouped_gemm(&tokens, &weights, &offsets)
                .is_err()
        );
    }
    let offsets = i32s(&[0, 3, 4], &device);
    assert!(client.moe_grouped_gemm(&tokens, &weights, &offsets).is_ok());
}

#[test]
fn state_space_chunks_must_cover_the_sequence() {
    let (client, device) = setup();
    let dt = ramp(&[1, 6, 2], &device);
    let a = ramp(&[2], &device);
    assert!(client.ssd_chunk_cumsum(&dt, &a, None, 0, true).is_err());
    let (dt, cumsum) = client.ssd_chunk_cumsum(&dt, &a, None, 4, true).unwrap();
    let x = ramp(&[1, 6, 2, 3], &device);
    let b = ramp(&[1, 6, 1, 5], &device);
    let states = client.ssd_chunk_state(&x, &b, &dt, &cumsum).unwrap();
    assert!(client.ssd_state_passing(&states, &cumsum).is_ok());

    let short = cumsum.narrow(2, 0, 1).unwrap();
    let short_dt = dt.narrow(2, 0, 1).unwrap();
    assert!(client.ssd_state_passing(&states, &short).is_err());
    assert!(client.ssd_chunk_state(&x, &b, &short_dt, &short).is_err());
    let no_groups = T::zeros(&[1, 6, 0, 5], DType::F32, &device).unwrap();
    assert!(
        client
            .ssd_chunk_scan(&x, &states, &no_groups, &cumsum, None)
            .is_err()
    );
}

/// Rounding to the nearest code is off by half a step at most. An identity
/// Hessian carries no error from one column to the next.
#[test]
fn gptq_keeps_every_weight_within_half_a_step() {
    let (client, device) = setup();
    let base = ramp(&[8, 32], &device);
    let identity = client.eye(32, None, DType::F32).unwrap();
    for offset in [0.0, 5.0, -5.0] {
        let weight = client.add_scalar(&base, offset).unwrap();
        for symmetric in [true, false] {
            for bits in [2, 4, 8] {
                let (q, scales, _) = client
                    .gptq_quantize_column(&weight, &identity, bits, 16, symmetric)
                    .unwrap();
                let (w, q, scales) = (values(&weight), values(&q), values(&scales));
                for (i, (w, q)) in w.iter().zip(&q).enumerate() {
                    let step = scales[i / 32 * 2 + i % 32 / 16];
                    assert!(
                        (w - q).abs() <= step * 0.501,
                        "offset {offset} symmetric {symmetric} bits {bits}: {w} became {q}, step {step}"
                    );
                }
            }
        }
    }
    for (bits, symmetric) in [(0, false), (1, true), (64, false)] {
        assert!(
            client
                .gptq_quantize_column(&base, &identity, bits, 16, symmetric)
                .is_err()
        );
    }
}
