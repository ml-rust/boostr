//! CPU implementation of ALiBi attention bias
//!
//! F32 only. There is no FP8 CPU compute path for this op — any other dtype
//! is refused rather than mis-computed by reinterpreting its bytes as f32.

use crate::error::{Error, Result};
use crate::ops::impl_generic::operands::check_alibi_scores;
use crate::ops::traits::AlibiOps;
use crate::ops::traits::position::alibi::alibi_slope;
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

fn check_f32(t: &Tensor<CpuRuntime>, arg: &'static str) -> Result<()> {
    if t.dtype() != DType::F32 {
        return Err(Error::InvalidArgument {
            arg,
            reason: format!("ALiBi bias ops on CPU are F32 only, got {:?}", t.dtype()),
        });
    }
    Ok(())
}

impl AlibiOps<CpuRuntime> for CpuClient {
    fn alibi_add_bias(
        &self,
        scores: &Tensor<CpuRuntime>,
        batch_size: usize,
        num_heads: usize,
        seq_len_q: usize,
        seq_len_k: usize,
    ) -> Result<()> {
        check_alibi_scores(scores, [batch_size, num_heads, seq_len_q, seq_len_k])?;
        check_f32(scores, "scores")?;
        let ptr = scores.ptr() as *mut f32;

        unsafe {
            for b in 0..batch_size {
                for h in 0..num_heads {
                    let slope = alibi_slope(h, num_heads);
                    for qi in 0..seq_len_q {
                        for ki in 0..seq_len_k {
                            let idx = ((b * num_heads + h) * seq_len_q + qi) * seq_len_k + ki;
                            let bias = -slope * (qi as f32 - ki as f32).abs();
                            *ptr.add(idx) += bias;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn alibi_add_bias_causal(
        &self,
        scores: &Tensor<CpuRuntime>,
        batch_size: usize,
        num_heads: usize,
        seq_len_q: usize,
        seq_len_k: usize,
        position: usize,
    ) -> Result<()> {
        check_alibi_scores(scores, [batch_size, num_heads, seq_len_q, seq_len_k])?;
        check_f32(scores, "scores")?;
        let ptr = scores.ptr() as *mut f32;

        unsafe {
            for b in 0..batch_size {
                for h in 0..num_heads {
                    let slope = alibi_slope(h, num_heads);
                    for qi in 0..seq_len_q {
                        let abs_qi = position.saturating_add(qi);
                        for ki in 0..seq_len_k {
                            let idx = ((b * num_heads + h) * seq_len_q + qi) * seq_len_k + ki;
                            if ki > abs_qi {
                                *ptr.add(idx) = f32::NEG_INFINITY;
                            } else {
                                let distance = (abs_qi - ki) as f32;
                                *ptr.add(idx) += -slope * distance;
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn alibi_attention_bwd(
        &self,
        grad_output: &Tensor<CpuRuntime>,
        probs: &Tensor<CpuRuntime>,
        q: &Tensor<CpuRuntime>,
        k: &Tensor<CpuRuntime>,
        v: &Tensor<CpuRuntime>,
        batch_size: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        super::alibi_bwd::alibi_attention_bwd_impl(
            self,
            grad_output,
            probs,
            q,
            k,
            v,
            batch_size,
            num_heads,
            head_dim,
            scale,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::cpu_setup;

    #[test]
    fn test_alibi_bias() {
        let (client, dev) = cpu_setup();
        let (b, h, sq, sk) = (1, 2, 3, 3);

        let data = vec![0.0f32; b * h * sq * sk];
        let scores = Tensor::<CpuRuntime>::from_slice(&data, &[b, h, sq, sk], &dev).unwrap();

        client.alibi_add_bias(&scores, b, h, sq, sk).unwrap();

        let result = scores.to_vec::<f32>();
        // 2 heads: slopes 2^-4 and 2^-8, as transformers builds them.
        let m0 = 2.0f32.powi(-4);
        assert!((result[0] - 0.0).abs() < 1e-6); // [0,0] bias = -m0*|0-0| = 0
        assert!((result[1] + m0).abs() < 1e-6); // [0,1] bias = -m0*|0-1|
        assert!((result[4] - 0.0).abs() < 1e-6); // [1,1] bias = -m0*|1-1| = 0
        // Head 1 starts at element 9: [0,2] bias = -2^-8 * 2.
        assert!((result[11] + 2.0 * 2.0f32.powi(-8)).abs() < 1e-7);
    }

    #[test]
    fn test_alibi_bias_causal() {
        let (client, dev) = cpu_setup();
        // 1 batch, 2 heads, 1 query token, 4 KV tokens, position=2
        let (b, h, sq, sk) = (1, 2, 1, 4);
        let position = 2;

        let data = vec![0.0f32; b * h * sq * sk];
        let scores = Tensor::<CpuRuntime>::from_slice(&data, &[b, h, sq, sk], &dev).unwrap();

        client
            .alibi_add_bias_causal(&scores, b, h, sq, sk, position)
            .unwrap();

        let result = scores.to_vec::<f32>();
        // Head 0: slope = 2^-4 for 2 heads, query at abs position 2
        // ki=0: bias = -2 * 2^-4
        // ki=1: bias = -1 * 2^-4
        // ki=2: bias = 0
        // ki=3: causal mask → -inf (3 > 2)
        let m0 = 2.0f32.powi(-4);
        assert!((result[0] + 2.0 * m0).abs() < 1e-6);
        assert!((result[1] + m0).abs() < 1e-6);
        assert!((result[2] - 0.0).abs() < 1e-6);
        assert!(result[3] == f32::NEG_INFINITY);
    }

    #[test]
    fn test_alibi_bias_rejects_non_f32() {
        let (client, dev) = cpu_setup();
        let (b, h, sq, sk) = (1, 2, 3, 3);

        let data = vec![0u8; b * h * sq * sk];
        let scores =
            Tensor::<CpuRuntime>::from_slice(&data, &[b, h, sq, sk], &dev).unwrap_or_else(|e| {
                panic!("build a non-F32 (U8) fixture for the dtype-rejection test: {e:?}")
            });

        let err = client
            .alibi_add_bias(&scores, b, h, sq, sk)
            .expect_err("alibi_add_bias must refuse a non-F32 dtype, not mis-compute it");
        assert!(
            matches!(err, Error::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );

        let err = client
            .alibi_add_bias_causal(&scores, b, h, sq, sk, 0)
            .expect_err("alibi_add_bias_causal must refuse a non-F32 dtype, not mis-compute it");
        assert!(
            matches!(err, Error::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
    }
}
