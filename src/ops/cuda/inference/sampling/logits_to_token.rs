//! Fused logits-to-token kernel launch: penalties, then argmax or the
//! canonical filter and the id-order draw, in one block.

use super::args::check_penalty_args;
use crate::error::{Error, Result};
use crate::ops::cuda::inference::sampling_probs::{kernel_dtype_code, kernel_top_k, kernel_vocab};
use crate::ops::cuda::kernels::{self, LOGITS_TO_TOKEN_MODULE};
use crate::ops::impl_generic::inference::sampling::{
    SamplingLogitsShape, validate_sampling_logits, validate_scratch_vocab,
};
use crate::ops::traits::inference::sample_seed::SampleSeed;
use crate::ops::traits::inference::sampling_probs::FilterRule;
use crate::ops::traits::inference::sampling_scratch::SamplingScratch;
use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::LaunchConfig;
use numr::runtime::Device;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

/// `SamplingOps::logits_to_token_into` for `CudaClient`: writes the token
/// into `scratch.output`.
#[allow(clippy::too_many_arguments)]
pub(super) fn logits_to_token_into(
    client: &CudaClient,
    logits: &Tensor<CudaRuntime>,
    token_ids: &Tensor<CudaRuntime>,
    token_counts: &Tensor<CudaRuntime>,
    num_unique: usize,
    repeat_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    seed: Option<SampleSeed>,
    scratch: &SamplingScratch<CudaRuntime>,
) -> Result<()> {
    validate_sampling_logits(
        "logits_to_token",
        logits,
        SamplingLogitsShape::BatchSeqVocab,
    )?;
    let num_unique_i32 =
        check_penalty_args("logits_to_token", token_ids, token_counts, num_unique)?;
    let shape = logits.shape();
    let seq_len = shape[1];
    let vocab_size = shape[2];
    validate_scratch_vocab("logits_to_token", scratch, vocab_size)?;
    let dtype_code = kernel_dtype_code("logits_to_token", logits.dtype())?;
    let vocab_size_i32 = kernel_vocab("logits_to_token", vocab_size)?;
    // Temperature 0 is greedy argmax. Any other value runs the canonical filter.
    let rule = FilterRule {
        temperature,
        top_k,
        top_p,
        min_p,
    };
    if temperature != 0.0 {
        rule.check()?;
    }
    let top_k_i32 = kernel_top_k(&rule, vocab_size);

    let device_index = logits.device().id();

    let module =
        kernels::get_or_load_module(client.context(), device_index, LOGITS_TO_TOKEN_MODULE)?;

    let logits_ptr = logits.ptr();
    let probs_ptr = scratch.probs.ptr();
    let output_ptr = scratch.output.ptr();
    // The logits hold `seq_len * vocab_size` values, and `vocab_size` fits an i32.
    let seq_len_i32 = i32::try_from(seq_len)
        .ok()
        .filter(|s| s.checked_mul(vocab_size_i32).is_some())
        .ok_or_else(|| Error::InvalidArgument {
            arg: "logits",
            reason: format!(
                "logits_to_token: {seq_len} positions of {vocab_size} logits pass the kernel's \
                 i32 offset limit — pass only the last position"
            ),
        })?;

    // 2-stage multi-block warp-shuffle greedy argmax fast path.
    // Reuses `scratch.probs` for `g` partial f32 values followed by `g` partial i32 ids.
    if temperature == 0.0f32 && num_unique == 0 && vocab_size >= 512 {
        let g = vocab_size.div_ceil(1024).clamp(1, 128) as u32;
        debug_assert!(vocab_size >= 2 * g as usize);
        let g_i32 = g as i32;
        let partial_vals_ptr = probs_ptr;
        let partial_ids_ptr = probs_ptr + (g as u64) * 4;

        let stage1_func = kernels::get_kernel_function(&module, "logits_argmax_stage1_kernel")?;
        let stage2_func = kernels::get_kernel_function(&module, "logits_argmax_stage2_kernel")?;

        let stage1_cfg = LaunchConfig {
            grid_dim: (g, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let stage2_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        // SAFETY: `logits_argmax_stage1_kernel` takes `(logits_raw, partial_vals, partial_ids,
        // seq_len, vocab_size, dtype)`. `logits` is contiguous `[1, seq_len, vocab_size]` with
        // `seq_len * vocab_size` fitting `i32` and dtype matching `dtype_code`. `scratch.probs`
        // holds at least `vocab_size >= 2 * g` f32 elements (4-byte aligned), partitioned into
        // `g` f32 values at `partial_vals_ptr` and `g` i32 ids at `partial_ids_ptr`.
        unsafe {
            let mut builder = client.stream().launch_builder(&stage1_func);
            builder.arg(&logits_ptr);
            builder.arg(&partial_vals_ptr);
            builder.arg(&partial_ids_ptr);
            builder.arg(&seq_len_i32);
            builder.arg(&vocab_size_i32);
            builder.arg(&dtype_code);
            builder.launch(stage1_cfg).map_err(|e| Error::KernelError {
                reason: format!("logits_argmax_stage1_kernel launch failed: {:?}", e),
            })?;
        }

        // SAFETY: `logits_argmax_stage2_kernel` takes `(partial_vals, partial_ids, num_blocks,
        // output)`. `partial_vals_ptr` and `partial_ids_ptr` hold `g` entries written by stage 1
        // on the same stream, and `scratch.output` holds at least 1 i64 element.
        unsafe {
            let mut builder = client.stream().launch_builder(&stage2_func);
            builder.arg(&partial_vals_ptr);
            builder.arg(&partial_ids_ptr);
            builder.arg(&g_i32);
            builder.arg(&output_ptr);
            builder.launch(stage2_cfg).map_err(|e| Error::KernelError {
                reason: format!("logits_argmax_stage2_kernel launch failed: {:?}", e),
            })?;
        }

        return Ok(());
    }

    let func = kernels::get_kernel_function(&module, "logits_to_token_kernel")?;

    // Draw into scratch.random instead of allocating a fresh tensor
    // (only used for non-greedy, but always drawn to avoid branching on
    // host — the kernel ignores it when temperature == 0).
    scratch.draw_random(client, seed)?;

    let block_size = 1024u32;
    // Shared mem: block_size floats for reductions + block_size ints for argmax indices
    let shared_mem = (block_size as usize * 4 * 2) as u32;

    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: shared_mem,
    };

    let ids_ptr = token_ids.ptr();
    let counts_ptr = token_counts.ptr();
    let rand_ptr = scratch.random.ptr();

    // SAFETY: the seventeen args match `logits_to_token_kernel` in order and type: a
    // device pointer to the contiguous `[1, seq_len, vocab_size]` logits in the dtype
    // `dtype_code` names; `scratch.probs`, a contiguous `[vocab_size]` F32 buffer; the
    // contiguous I64 `token_ids` and I32 `token_counts`, each holding at least
    // `num_unique` entries (`check_penalty_args`); `scratch.output`, a contiguous `[1]`
    // I64 buffer; `seq_len`, `vocab_size` and `num_unique` as `int`; four `float`s;
    // `top_k` as `int`; two `float`s; `scratch.random`, a contiguous `[1]` F32 buffer;
    // `dtype_code` as `int`. `validate_scratch_vocab` checks the three scratch buffers.
    // `seq_len` and `vocab_size` are above 0 (`validate_sampling_logits`) and their
    // product fits an `int`, so the last row starts at `(seq_len - 1) * vocab_size`
    // inside the buffer. The kernel compares ids, never indexes by one. Shared memory
    // holds `block_size` floats and `block_size` ints, the size the kernel reads. The
    // buffers outlive the launch: numr frees and reuses device memory in order on this
    // stream.
    unsafe {
        let mut builder = client.stream().launch_builder(&func);
        builder.arg(&logits_ptr);
        builder.arg(&probs_ptr);
        builder.arg(&ids_ptr);
        builder.arg(&counts_ptr);
        builder.arg(&output_ptr);
        builder.arg(&seq_len_i32);
        builder.arg(&vocab_size_i32);
        builder.arg(&num_unique_i32);
        builder.arg(&repeat_penalty);
        builder.arg(&frequency_penalty);
        builder.arg(&presence_penalty);
        builder.arg(&temperature);
        builder.arg(&top_k_i32);
        builder.arg(&top_p);
        builder.arg(&min_p);
        builder.arg(&rand_ptr);
        builder.arg(&dtype_code);
        builder.launch(cfg).map_err(|e| Error::KernelError {
            reason: format!("logits_to_token_kernel launch failed: {:?}", e),
        })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        non_contiguous_batch_seq_vocab, non_contiguous_counts, non_contiguous_ids,
    };
    use crate::ops::traits::inference::sample_seed::SampleSeed;
    use crate::ops::traits::inference::sampling::SamplingOps;
    use crate::ops::traits::inference::sampling_scratch::SamplingScratch;
    use crate::test_utils::cuda_setup;
    use numr::runtime::cuda::CudaRuntime;
    use numr::tensor::Tensor;

    #[test]
    fn logits_to_token_rejects_non_contiguous_token_ids() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let data: Vec<f32> = vec![0.0, 1.0, 0.0, 2.0];
        let logits = Tensor::<CudaRuntime>::from_slice(&data, &[1, 1, 4], device).expect("logits");
        let token_ids = non_contiguous_ids(device);
        let token_counts =
            Tensor::<CudaRuntime>::from_slice(&[1i32, 1], &[2], device).expect("cnt");

        let err = client
            .logits_to_token(
                &logits,
                &token_ids,
                &token_counts,
                1,
                1.0,
                0.0,
                0.0,
                0.0,
                0,
                1.0,
                0.0,
                None,
            )
            .expect_err("non-contiguous token_ids must be rejected");
        assert!(format!("{err}").contains("token_ids"));
    }

    #[test]
    fn logits_to_token_rejects_non_contiguous_token_counts() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let data: Vec<f32> = vec![0.0, 1.0, 0.0, 2.0];
        let logits = Tensor::<CudaRuntime>::from_slice(&data, &[1, 1, 4], device).expect("logits");
        let token_ids = Tensor::<CudaRuntime>::from_slice(&[0i64, 1], &[2], device).expect("ids");
        let token_counts = non_contiguous_counts(device);

        let err = client
            .logits_to_token(
                &logits,
                &token_ids,
                &token_counts,
                1,
                1.0,
                0.0,
                0.0,
                0.0,
                0,
                1.0,
                0.0,
                None,
            )
            .expect_err("non-contiguous token_counts must be rejected");
        assert!(format!("{err}").contains("token_counts"));
    }

    #[test]
    fn logits_to_token_rejects_non_contiguous_logits() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let logits = non_contiguous_batch_seq_vocab(device);
        let token_ids = Tensor::<CudaRuntime>::from_slice(&[0i64], &[1], device).expect("ids");
        let token_counts = Tensor::<CudaRuntime>::from_slice(&[1i32], &[1], device).expect("cnt");

        let err = client
            .logits_to_token(
                &logits,
                &token_ids,
                &token_counts,
                0,
                1.0,
                0.0,
                0.0,
                0.0,
                0,
                1.0,
                0.0,
                None,
            )
            .expect_err("non-contiguous logits must be rejected");
        assert!(format!("{err}").contains("logits_to_token"));
    }

    /// A scratch reused across calls (same seed, same inputs) produces the
    /// same token as a fresh allocation per call — nothing leaks between
    /// calls through the shared probs/output buffers.
    #[test]
    fn a_reused_scratch_matches_fresh_allocation_per_call() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let data: Vec<f32> = vec![0.0, 1.0, 0.0, 2.0, 9.0, -1.0, 0.5, 3.0];
        let logits = Tensor::<CudaRuntime>::from_slice(&data, &[1, 2, 4], device).expect("logits");
        let token_ids = Tensor::<CudaRuntime>::from_slice(&[0i64], &[1], device).expect("ids");
        let token_counts = Tensor::<CudaRuntime>::from_slice(&[1i32], &[1], device).expect("cnt");
        let scratch = SamplingScratch::<CudaRuntime>::new(4, device).expect("scratch");

        for seed in [1u64, 2u64, 3u64] {
            let fresh = client
                .logits_to_token(
                    &logits,
                    &token_ids,
                    &token_counts,
                    1,
                    1.1,
                    0.1,
                    0.1,
                    0.7,
                    0,
                    1.0,
                    0.0,
                    Some(SampleSeed::new(seed, 0)),
                )
                .expect("fresh alloc path");
            client
                .logits_to_token_into(
                    &logits,
                    &token_ids,
                    &token_counts,
                    1,
                    1.1,
                    0.1,
                    0.1,
                    0.7,
                    0,
                    1.0,
                    0.0,
                    Some(SampleSeed::new(seed, 0)),
                    &scratch,
                )
                .expect("scratch path");
            let fresh_id: Vec<i64> = fresh.to_vec();
            let reused_id: Vec<i64> = scratch.output.to_vec();
            assert_eq!(reused_id, fresh_id);
        }
    }

    /// Two successive calls with the same seed and counter, through one
    /// reused scratch, draw the same random value and produce the same token both times —
    /// the first draw does not leak into or bias the second.
    #[test]
    fn same_seed_through_one_reused_scratch_repeats_the_token() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let data: Vec<f32> = vec![0.0, 1.0, 0.0, 2.0, 9.0, -1.0, 0.5, 3.0];
        let logits = Tensor::<CudaRuntime>::from_slice(&data, &[1, 2, 4], device).expect("logits");
        let token_ids = Tensor::<CudaRuntime>::from_slice(&[0i64], &[1], device).expect("ids");
        let token_counts = Tensor::<CudaRuntime>::from_slice(&[1i32], &[1], device).expect("cnt");
        let scratch = SamplingScratch::<CudaRuntime>::new(4, device).expect("scratch");

        client
            .logits_to_token_into(
                &logits,
                &token_ids,
                &token_counts,
                1,
                1.1,
                0.1,
                0.1,
                0.7,
                0,
                1.0,
                0.0,
                Some(SampleSeed::new(7, 0)),
                &scratch,
            )
            .expect("first scratch call");
        let first_id: Vec<i64> = scratch.output.to_vec();

        client
            .logits_to_token_into(
                &logits,
                &token_ids,
                &token_counts,
                1,
                1.1,
                0.1,
                0.1,
                0.7,
                0,
                1.0,
                0.0,
                Some(SampleSeed::new(7, 0)),
                &scratch,
            )
            .expect("second scratch call");
        let second_id: Vec<i64> = scratch.output.to_vec();

        assert_eq!(first_id, second_id);
    }

    #[test]
    fn greedy_fast_path_argmax_tie_break_and_all_nan() {
        let Some(cuda) = cuda_setup() else { return };
        let (client, device) = (&cuda.client, &cuda.device);
        let vocab_size = 1024usize;
        let token_ids = Tensor::<CudaRuntime>::from_slice(&[0i64], &[1], device).expect("ids");
        let token_counts = Tensor::<CudaRuntime>::from_slice(&[1i32], &[1], device).expect("cnt");
        let scratch = SamplingScratch::<CudaRuntime>::new(vocab_size, device).expect("scratch");

        let run_greedy = |data: &[f32]| -> i64 {
            let logits = Tensor::<CudaRuntime>::from_slice(data, &[1, 1, vocab_size], device)
                .expect("logits");
            client
                .logits_to_token_into(
                    &logits,
                    &token_ids,
                    &token_counts,
                    0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    1.0,
                    0.0,
                    None,
                    &scratch,
                )
                .expect("greedy fast path");
            let out: Vec<i64> = scratch.output.to_vec();
            out[0]
        };

        // Exact argmax
        let mut data = vec![-1.0f32; vocab_size];
        data[777] = 5.5;
        assert_eq!(run_greedy(&data), 777);

        // Lowest-id tie-break
        data[312] = 5.5;
        assert_eq!(run_greedy(&data), 312);

        // All-NaN falls back to token 0
        let all_nan = vec![f32::NAN; vocab_size];
        assert_eq!(run_greedy(&all_nan), 0);
    }
}
