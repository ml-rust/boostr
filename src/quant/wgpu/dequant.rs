//! WebGPU implementation of DequantOps

use crate::error::{Error, Result};
use crate::quant::traits::DequantOps;
use crate::quant::{QuantFormat, QuantTensor};
use numr::dtype::DType;
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime, get_buffer};
use numr::tensor::Tensor;
use wgpu::BufferUsages;

use super::nf4 as nf4_dispatch;
use super::shaders::dequant as shader_gen;

/// Params struct matching WGSL DequantParams
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DequantParams {
    num_blocks: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

impl DequantOps<WgpuRuntime> for WgpuClient {
    fn nf4_dequant(
        &self,
        nf4_data: &Tensor<WgpuRuntime>,
        absmax: &Tensor<WgpuRuntime>,
        blocksize: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        let num_bytes = nf4_data.numel();
        let n = num_bytes * 2;
        let output = Tensor::<WgpuRuntime>::empty(&[n], DType::F32, nf4_data.device())?;
        nf4_dispatch::dispatch_nf4_dequant(
            self,
            nf4_data,
            absmax,
            &output,
            num_bytes as u32,
            blocksize as u32,
        )?;
        Ok(output)
    }

    fn nf4_gemm(
        &self,
        input: &Tensor<WgpuRuntime>,
        nf4_weight: &Tensor<WgpuRuntime>,
        absmax: &Tensor<WgpuRuntime>,
        n_out: usize,
        k: usize,
        blocksize: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        if input.dtype() != DType::F32 {
            return Err(Error::QuantError {
                reason: format!("nf4_gemm input must be F32, got {:?}", input.dtype()),
            });
        }
        let in_shape = input.shape();
        let m: usize = in_shape.iter().product::<usize>() / k;
        let act_contig = input.contiguous()?;

        let mut out_shape = in_shape[..in_shape.len() - 1].to_vec();
        out_shape.push(n_out);
        let output = Tensor::<WgpuRuntime>::empty(&out_shape, DType::F32, input.device())?;
        nf4_dispatch::dispatch_nf4_gemm(
            self,
            &act_contig,
            nf4_weight,
            absmax,
            &output,
            m as u32,
            k as u32,
            n_out as u32,
            blocksize as u32,
        )?;
        Ok(output)
    }

    fn dequantize(
        &self,
        qt: &QuantTensor<WgpuRuntime>,
        target_dtype: DType,
    ) -> Result<Tensor<WgpuRuntime>> {
        if !matches!(target_dtype, DType::F32) {
            return Err(Error::QuantError {
                reason: format!(
                    "WebGPU dequantize target must be F32, got {:?}",
                    target_dtype
                ),
            });
        }

        let (shader_source, entry_point) = match qt.format() {
            QuantFormat::Q4_0 => (shader_gen::generate_dequant_q4_0_shader(), "dequant_q4_0"),
            QuantFormat::Q5_0 => (shader_gen::generate_dequant_q5_0_shader(), "dequant_q5_0"),
            QuantFormat::Q8_0 => (shader_gen::generate_dequant_q8_0_shader(), "dequant_q8_0"),
            QuantFormat::Q4K => (shader_gen::generate_dequant_q4_k_shader(), "dequant_q4_k"),
            QuantFormat::Q5K => (shader_gen::generate_dequant_q5_k_shader(), "dequant_q5_k"),
            QuantFormat::Q6K => (shader_gen::generate_dequant_q6_k_shader(), "dequant_q6_k"),
            // IQ/TQ formats currently lack WebGPU shaders
            QuantFormat::IQ4NL
            | QuantFormat::IQ4XS
            | QuantFormat::IQ2XXS
            | QuantFormat::IQ2XS
            | QuantFormat::IQ2S
            | QuantFormat::IQ3XXS
            | QuantFormat::IQ3S
            | QuantFormat::IQ1S
            | QuantFormat::IQ1M
            | QuantFormat::TQ1_0
            | QuantFormat::TQ2_0
            | QuantFormat::Q1_0
            | QuantFormat::Q2_0
            | QuantFormat::PQ2_0
            | QuantFormat::PTQ1_0 => {
                return Err(Error::UnsupportedQuantFormat {
                    format: format!(
                        "{}: no WebGPU shader available. Use CPU runtime for IQ/TQ/lowbit formats.",
                        qt.format()
                    ),
                });
            }
            other => {
                return Err(Error::UnsupportedQuantFormat {
                    format: format!("{} (WebGPU dequant not implemented)", other),
                });
            }
        };

        let num_blocks = qt.num_blocks();

        // Get input buffer from numr's buffer registry
        let input_buf = get_buffer(qt.storage().ptr()).ok_or_else(|| Error::QuantError {
            reason: "input buffer not found in WebGPU registry".into(),
        })?;

        // Allocate f32 output tensor
        let f32_out = Tensor::<WgpuRuntime>::empty(qt.shape(), DType::F32, qt.device())?;
        let output_buf = get_buffer(f32_out.storage().ptr()).ok_or_else(|| Error::QuantError {
            reason: "output buffer not found in WebGPU registry".into(),
        })?;

        // Create params buffer
        let params = DequantParams {
            num_blocks: num_blocks as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = self.wgpu_device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("dequant_params"),
            size: std::mem::size_of::<DequantParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.wgpu_queue()
            .write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

        // Create pipeline
        let cache = self.pipeline_cache();
        let module = cache.get_or_create_module(entry_point, &shader_source);
        let layout = cache.get_or_create_layout(numr::runtime::wgpu::LayoutKey {
            num_storage_buffers: 2,
            num_uniform_buffers: 1,
            num_readonly_storage: 0,
        });
        let pipeline = cache.get_or_create_pipeline(entry_point, entry_point, &module, &layout);

        let bind_group =
            cache.create_bind_group(&layout, &[&input_buf, &output_buf, &params_buf])?;

        // Dispatch
        let mut encoder =
            self.wgpu_device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dequant"),
                });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dequant"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&bind_group), &[]);
            let workgroups = (num_blocks as u32).div_ceil(256);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }

        self.wgpu_queue().submit(std::iter::once(encoder.finish()));

        Ok(f32_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn assert_dequant_parity(format: QuantFormat, bytes: &[u8], numel: usize) {
        let wgpu_device = WgpuDevice::new(0);
        let Ok(wgpu_client) = WgpuClient::new(wgpu_device.clone()) else {
            return;
        };

        let cpu_device = CpuDevice::new();
        let cpu_client = CpuClient::new(cpu_device.clone());
        let cpu_qt = QuantTensor::<CpuRuntime>::from_bytes(bytes, format, &[numel], &cpu_device)
            .expect("cpu QuantTensor");
        let cpu = cpu_client
            .dequantize(&cpu_qt, DType::F32)
            .expect("cpu dequantize")
            .to_vec::<f32>();

        let wgpu_qt = QuantTensor::<WgpuRuntime>::from_bytes(bytes, format, &[numel], &wgpu_device)
            .expect("wgpu QuantTensor");
        let gpu = wgpu_client
            .dequantize(&wgpu_qt, DType::F32)
            .expect("wgpu dequantize")
            .to_vec::<f32>();

        assert_eq!(gpu.len(), cpu.len());
        for (i, (a, b)) in cpu.iter().zip(&gpu).enumerate() {
            let tol = 1e-6 * (1.0 + a.abs().max(b.abs()));
            assert!(
                (*a - *b).abs() <= tol,
                "{format} elem {i}: cpu={a} wgpu={b}"
            );
        }
    }

    #[test]
    fn test_wgpu_dequant_q5_0_multi_block_parity() {
        // Test both odd (3) and even (4) block counts so even and odd block alignments are covered.
        for blocks in [3, 4] {
            let bytes = q5_0_fixture(blocks);
            assert_dequant_parity(QuantFormat::Q5_0, &bytes, blocks * 32);
        }
    }

    #[test]
    fn test_wgpu_dequant_q5_k_multi_block_parity() {
        let blocks = 3;
        let bytes = q5k_fixture(blocks);
        assert_dequant_parity(QuantFormat::Q5K, &bytes, blocks * 256);
    }
}
