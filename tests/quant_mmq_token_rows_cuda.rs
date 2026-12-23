//! The token-batched K-quant and Q8_0 matmul against the single-token one.
//!
//! Both quantize the activation row to Q8_1 and dot it with the same weight
//! blocks, so row `r` of an M-row product is the M=1 product of row `r` up to
//! the order of a float sum. A format that falls back to the f32 GEMM past the
//! GEMV crossover skips the activation quantization and lands far outside it.
//!
//! Run with:
//!   cd boostr && cargo test --features cuda --test quant_mmq_token_rows_cuda

#![cfg(feature = "cuda")]

use boostr::quant::traits::QuantMatmulOps;
use boostr::quant::{QuantFormat, QuantTensor, QuantizeOps};
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::runtime::cuda::{CudaClient, CudaDevice, CudaRuntime};
use numr::tensor::Tensor;

/// Around the 16-row GEMV crossover, one 128-row token tile, and past it.
const TOKENS: [usize; 5] = [16, 17, 64, 129, 300];
/// One 64-column feature tile, and a last tile that is not full.
const WIDTHS: [usize; 2] = [64, 200];
const DEPTHS: [usize; 2] = [256, 2560];
/// Relative to the largest output of the product.
const TOL: f32 = 1e-5;

fn values(len: usize, step: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i % 977) as f32 * step).sin() + ((i / 977) as f32 * 0.17).cos() * 0.25)
        .collect()
}

fn check(format: QuantFormat) {
    let device = CudaDevice::new(0);
    let Ok(client) = CudaClient::new(device.clone()) else {
        eprintln!("CUDA not available, skipping");
        return;
    };
    let cpu_device = CpuDevice::new();
    let cpu = CpuClient::new(cpu_device.clone());
    for n in WIDTHS {
        for k in DEPTHS {
            let dense =
                Tensor::<CpuRuntime>::from_slice(&values(n * k, 0.031), &[n, k], &cpu_device)
                    .unwrap();
            let bytes = cpu.quantize(&dense, format).unwrap().to_bytes().unwrap();
            let weight =
                QuantTensor::<CudaRuntime>::from_bytes(&bytes, format, &[n, k], &device).unwrap();
            let rows = values(TOKENS[TOKENS.len() - 1] * k, 0.013);
            let product = |data: &[f32]| {
                let act =
                    Tensor::<CudaRuntime>::from_slice(data, &[data.len() / k, k], &device).unwrap();
                client.quant_matmul(&act, &weight).unwrap().to_vec::<f32>()
            };
            let alone: Vec<f32> = rows.chunks(k).flat_map(product).collect();
            for m in TOKENS {
                let got = product(&rows[..m * k]);
                let want = &alone[..m * n];
                let scale = want.iter().fold(0.0f32, |s, x| s.max(x.abs()));
                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (a - b).abs() <= TOL * scale,
                        "{} N={n} K={k} M={m}: row {} col {} is {a}, alone it is {b}",
                        format.name(),
                        i / n,
                        i % n
                    );
                }
            }
        }
    }
}

#[test]
fn q4_k_token_rows_match_the_single_token_product() {
    check(QuantFormat::Q4K);
}

#[test]
fn q5_k_token_rows_match_the_single_token_product() {
    check(QuantFormat::Q5K);
}

#[test]
fn q6_k_token_rows_match_the_single_token_product() {
    check(QuantFormat::Q6K);
}

#[test]
fn q8_0_token_rows_match_the_single_token_product() {
    check(QuantFormat::Q8_0);
}
