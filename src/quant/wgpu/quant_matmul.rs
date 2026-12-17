//! WebGPU implementation of QuantMatmulOps

use crate::error::{Error, Result};
use crate::quant::traits::QuantMatmulOps;
use crate::quant::{KernelContract, QuantFormat, QuantTensor};
use numr::dtype::DType;
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime, get_buffer};
use numr::tensor::Tensor;
use wgpu::BufferUsages;

use super::int4_gemm as int4_dispatch;
use super::shaders::quant_matmul as shader_gen;

/// The contract the WebGPU block-format shaders satisfy: dequantize a block
/// and dot it in f32, the simplest of `ggml-quants.c`'s activation paths.
const BLOCK_CONTRACT: KernelContract = KernelContract::ggml_reference("wgpu ggml block matmul");

/// Params struct matching WGSL MatmulParams
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatmulParams {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
}

impl QuantMatmulOps<WgpuRuntime> for WgpuClient {
    fn int4_gemm(
        &self,
        input: &Tensor<WgpuRuntime>,
        qweight: &Tensor<WgpuRuntime>,
        scales: &Tensor<WgpuRuntime>,
        zeros: &Tensor<WgpuRuntime>,
        group_size: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        if input.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!("int4_gemm input must be F32, got {:?}", input.dtype()),
            });
        }
        let in_shape = input.shape();
        let k = in_shape[in_shape.len() - 1];
        let m: usize = in_shape.iter().product::<usize>() / k;
        let n = qweight.shape()[1] * 8;
        let act_contig = input.contiguous()?;

        let mut out_shape = in_shape[..in_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<WgpuRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::dispatch_int4_gemm(
            self,
            &act_contig,
            qweight,
            scales,
            zeros,
            &output,
            m as u32,
            k as u32,
            n as u32,
            group_size as u32,
        )?;
        Ok(output)
    }

    fn int4_gemm_gptq(
        &self,
        input: &Tensor<WgpuRuntime>,
        qweight: &Tensor<WgpuRuntime>,
        qzeros: &Tensor<WgpuRuntime>,
        scales: &Tensor<WgpuRuntime>,
        g_idx: &Tensor<WgpuRuntime>,
    ) -> Result<Tensor<WgpuRuntime>> {
        if input.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!("int4_gemm_gptq input must be F32, got {:?}", input.dtype()),
            });
        }
        let in_shape = input.shape();
        let k = in_shape[in_shape.len() - 1];
        let m: usize = in_shape.iter().product::<usize>() / k;
        let n = qweight.shape()[1];
        let act_contig = input.contiguous()?;

        let mut out_shape = in_shape[..in_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<WgpuRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::dispatch_int4_gemm_gptq(
            self,
            &act_contig,
            qweight,
            qzeros,
            scales,
            g_idx,
            &output,
            m as u32,
            k as u32,
            n as u32,
        )?;
        Ok(output)
    }

    fn marlin_gemm(
        &self,
        input: &Tensor<WgpuRuntime>,
        weight: &Tensor<WgpuRuntime>,
        scales: &Tensor<WgpuRuntime>,
        zeros: &Tensor<WgpuRuntime>,
        group_size: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        if input.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!("marlin_gemm input must be F32, got {:?}", input.dtype()),
            });
        }
        let in_shape = input.shape();
        let k = in_shape[in_shape.len() - 1];
        let m: usize = in_shape.iter().product::<usize>() / k;
        let n = weight.shape()[1];
        let act_contig = input.contiguous()?;

        let mut out_shape = in_shape[..in_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<WgpuRuntime>::empty(&out_shape, DType::F32, input.device())?;
        int4_dispatch::dispatch_marlin_gemm(
            self,
            &act_contig,
            weight,
            scales,
            zeros,
            &output,
            m as u32,
            k as u32,
            n as u32,
            group_size as u32,
        )?;
        Ok(output)
    }

    fn quant_matmul(
        &self,
        activation: &Tensor<WgpuRuntime>,
        weight: &QuantTensor<WgpuRuntime>,
    ) -> Result<Tensor<WgpuRuntime>> {
        // Section 9: the weight's declared contract gates the shader before
        // any shape check, so a refusal names the contract and not a shape.
        weight.check_activation_contract(&BLOCK_CONTRACT)?;

        // Validate activation dtype
        if activation.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!(
                    "quant_matmul activation must be F32, got {:?}",
                    activation.dtype()
                ),
            });
        }

        // Validate weight is 2D: [N, K]
        let w_shape = weight.shape();
        if w_shape.len() != 2 {
            return Err(Error::QuantError {
                reason: format!("quant_matmul weight must be 2D [N, K], got {:?}", w_shape),
            });
        }
        let n = w_shape[0];
        let k = w_shape[1];

        // Validate activation shape: [..., K]
        let a_shape = activation.shape();
        if a_shape.is_empty() {
            return Err(Error::QuantError {
                reason: "quant_matmul activation must be at least 1D".into(),
            });
        }
        let a_k = a_shape[a_shape.len() - 1];
        if a_k != k {
            return Err(Error::QuantError {
                reason: format!(
                    "quant_matmul dimension mismatch: activation K={}, weight K={}",
                    a_k, k
                ),
            });
        }

        let (shader_source, entry_point) = match weight.format() {
            QuantFormat::Q4_0 => (
                shader_gen::generate_quant_matmul_q4_0_shader(),
                "quant_matmul_q4_0",
            ),
            QuantFormat::Q5_0 => (
                shader_gen::generate_quant_matmul_q5_0_shader(),
                "quant_matmul_q5_0",
            ),
            QuantFormat::Q8_0 => (
                shader_gen::generate_quant_matmul_q8_0_shader(),
                "quant_matmul_q8_0",
            ),
            QuantFormat::Q4K => (
                shader_gen::generate_quant_matmul_q4_k_shader(),
                "quant_matmul_q4_k",
            ),
            QuantFormat::Q5K => (
                shader_gen::generate_quant_matmul_q5_k_shader(),
                "quant_matmul_q5_k",
            ),
            QuantFormat::Q6K => (
                shader_gen::generate_quant_matmul_q6_k_shader(),
                "quant_matmul_q6_k",
            ),
            other => {
                return Err(Error::UnsupportedQuantFormat {
                    format: format!("{} (WebGPU quant_matmul not implemented)", other),
                });
            }
        };

        // Compute M from activation shape
        let total_elements: usize = a_shape.iter().product();
        let m = total_elements / k;

        // Ensure activation is contiguous
        let act_contig = activation.contiguous()?;

        // Get buffers
        let act_buf = get_buffer(act_contig.storage().ptr()).ok_or_else(|| Error::QuantError {
            reason: "activation buffer not found in WebGPU registry".into(),
        })?;
        let weight_buf = get_buffer(weight.storage().ptr()).ok_or_else(|| Error::QuantError {
            reason: "weight buffer not found in WebGPU registry".into(),
        })?;

        // Allocate output: [..., N]
        let mut out_shape = a_shape[..a_shape.len() - 1].to_vec();
        out_shape.push(n);
        let output = Tensor::<WgpuRuntime>::empty(&out_shape, DType::F32, activation.device())?;
        let output_buf = get_buffer(output.storage().ptr()).ok_or_else(|| Error::QuantError {
            reason: "output buffer not found in WebGPU registry".into(),
        })?;

        // Create params buffer
        let params = MatmulParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        };
        let params_buf = self.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("quant_matmul_params"),
            size: std::mem::size_of::<MatmulParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.wgpu_queue()
            .write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

        // Create pipeline
        let cache = self.pipeline_cache();
        let module = cache.get_or_create_module(entry_point, &shader_source);
        let layout = cache.get_or_create_layout(numr::runtime::wgpu::LayoutKey {
            num_storage_buffers: 3,
            num_uniform_buffers: 1,
            num_readonly_storage: 0,
        });
        let pipeline = cache.get_or_create_pipeline(entry_point, entry_point, &module, &layout);

        let bind_group =
            cache.create_bind_group(&layout, &[&act_buf, &weight_buf, &output_buf, &params_buf])?;

        // Dispatch 2D: ceil(N/16) x ceil(M/16)
        let mut encoder =
            self.wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("quant_matmul"),
                });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quant_matmul"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&bind_group), &[]);
            let wg_x = (n as u32).div_ceil(16);
            let wg_y = (m as u32).div_ceil(16);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        self.wgpu_queue().submit(std::iter::once(encoder.finish()));

        Ok(output)
    }

    fn quant_swiglu(
        &self,
        activation: &Tensor<WgpuRuntime>,
        gate_weight: &QuantTensor<WgpuRuntime>,
        up_weight: &QuantTensor<WgpuRuntime>,
    ) -> Result<Tensor<WgpuRuntime>> {
        // WebGPU fallback: separate matmuls + fused silu_mul
        let gate = self.quant_matmul(activation, gate_weight)?;
        let up = self.quant_matmul(activation, up_weight)?;
        use numr::ops::ActivationOps;
        self.silu_mul(&gate, &up).map_err(Error::Numr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::DequantOps;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
    use numr::runtime::wgpu::WgpuDevice;

    const D_BITS: [u16; 3] = [0x3C00, 0x3800, 0x4000];
    const M_BITS: [u16; 3] = [0x3400, 0x3C00, 0x3800];

    fn payload(i: usize, b: usize) -> u8 {
        ((i as u32)
            .wrapping_mul(31)
            .wrapping_add(b as u32 * 97)
            .wrapping_add(11)
            & 0xFF) as u8
    }

    fn q5_0_fixture(blocks: usize) -> Vec<u8> {
        let mut data = vec![0u8; blocks * 22];
        for (b, blk) in data.as_chunks_mut::<22>().0.iter_mut().enumerate() {
            blk[0..2].copy_from_slice(&D_BITS[b % 3].to_le_bytes());
            let qh: u32 = 0xA5C3_691Eu32.rotate_left((b as u32) * 7);
            blk[2..6].copy_from_slice(&qh.to_le_bytes());
            for j in 0..16 {
                let low = ((j * 3 + b + 1) % 16) as u8;
                let high = ((15 - j + b * 5) % 16) as u8;
                blk[6 + j] = low | (high << 4);
            }
        }
        data
    }

    fn q5k_fixture(blocks: usize) -> Vec<u8> {
        let mut data = vec![0u8; blocks * 176];
        for (b, blk) in data.as_chunks_mut::<176>().0.iter_mut().enumerate() {
            blk[0..2].copy_from_slice(&D_BITS[b % 3].to_le_bytes());
            blk[2..4].copy_from_slice(&M_BITS[b % 3].to_le_bytes());
            for i in 0..12 {
                blk[4 + i] = payload(i, b);
            }
            for i in 0..32 {
                blk[16 + i] = payload(i + 12, b);
            }
            for i in 0..128 {
                blk[48 + i] = payload(i + 44, b);
            }
        }
        data
    }

    fn assert_matmul_parity(format: QuantFormat, bytes: &[u8], m: usize, n: usize, k: usize) {
        let wgpu_device = WgpuDevice::new(0);
        let Ok(wgpu_client) = WgpuClient::new(wgpu_device.clone()) else {
            return;
        };

        let mut act: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.173).sin() * 0.5)
            .collect();
        act[7] = 300.0;

        let cpu_device = CpuDevice::new();
        let cpu_client = CpuClient::new(cpu_device.clone());
        let cpu_w = QuantTensor::<CpuRuntime>::from_bytes(bytes, format, &[n, k], &cpu_device)
            .expect("cpu weight");
        let weight = cpu_client
            .dequantize(&cpu_w, DType::F32)
            .expect("cpu dequantize")
            .to_vec::<f32>();

        let reference: Vec<f32> = (0..m * n)
            .map(|i| {
                let (row, col) = (i / n, i % n);
                (0..k)
                    .map(|j| f64::from(act[row * k + j]) * f64::from(weight[col * k + j]))
                    .sum::<f64>() as f32
            })
            .collect();

        let gpu_w = QuantTensor::<WgpuRuntime>::from_bytes(bytes, format, &[n, k], &wgpu_device)
            .expect("wgpu weight");
        let gpu_x = Tensor::<WgpuRuntime>::from_slice(&act, &[m, k], &wgpu_device).expect("wgpu x");
        let gpu = wgpu_client
            .quant_matmul(&gpu_x, &gpu_w)
            .expect("wgpu quant_matmul")
            .to_vec::<f32>();

        assert_eq!(gpu.len(), m * n);
        let peak = reference.iter().fold(0f32, |p, v| p.max(v.abs())).max(1e-6);
        let worst = reference
            .iter()
            .zip(&gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= 1e-4 * peak,
            "{format} m={m}: wgpu quant_matmul max error {worst} exceeds 1e-4 * {peak}"
        );
    }

    #[test]
    fn test_wgpu_quant_matmul_q5_0_parity() {
        // k = 96 (3 blocks/row) with n = 7 exercises both even and odd block alignments across rows.
        let (n, k) = (7, 96);
        let bytes = q5_0_fixture(n * k / 32);
        for m in [1, 5, 19] {
            assert_matmul_parity(QuantFormat::Q5_0, &bytes, m, n, k);
        }
    }

    #[test]
    fn test_wgpu_quant_matmul_q5_k_parity() {
        let (n, k) = (7, 512);
        let bytes = q5k_fixture(n * k / 256);
        for m in [1, 5, 19] {
            assert_matmul_parity(QuantFormat::Q5K, &bytes, m, n, k);
        }
    }
}
