//! Every fused optimizer step on CUDA and WebGPU must read a gradient through
//! its layout. The gradient of a transposed weight, such as a LoRA factor, is a
//! strided view; read as flat memory, each value reaches the wrong element.

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use boostr::FusedOptimizerOps;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

const ROWS: usize = 3;
const COLS: usize = 5;

/// One step of every optimizer with a transposed gradient: a name and the
/// updated values per output tensor.
fn steps<R>(device: &R::Device) -> Vec<(&'static str, Vec<f32>)>
where
    R: Runtime<DType = DType>,
    R::Client: FusedOptimizerOps<R>,
{
    let client = R::default_client(device);
    let ramp = |scale: f32| {
        (0..ROWS * COLS)
            .map(|i| scale * (i as f32 - 6.5))
            .collect::<Vec<_>>()
    };
    let shape = [ROWS, COLS];
    // A step may update its inputs in place, so each one gets its own.
    let param = || Tensor::<R>::from_slice(&ramp(0.3), &shape, device).expect("param");
    let state = || {
        let data: Vec<f32> = (0..ROWS * COLS).map(|i| 0.01 + 0.002 * i as f32).collect();
        Tensor::<R>::from_slice(&data, &shape, device).expect("state")
    };
    let grad = Tensor::<R>::from_slice(&ramp(0.1), &[COLS, ROWS], device)
        .expect("grad")
        .transpose(0, 1)
        .expect("transpose");
    assert_eq!(grad.shape(), &shape);
    assert!(
        !grad.is_contiguous(),
        "the case under test is a strided view"
    );

    let mut out = Vec::new();
    let mut keep = |name, tensors: &[&Tensor<R>]| {
        for t in tensors {
            out.push((name, t.contiguous().expect("contiguous").to_vec::<f32>()));
        }
    };

    let (p, m, v) = client
        .fused_adamw_step(
            &param(),
            &grad,
            &state(),
            &state(),
            0.02,
            0.9,
            0.999,
            1e-8,
            0.01,
            0.02,
        )
        .expect("adamw");
    keep("adamw", &[&p, &m, &v]);

    let (p1, p2, m1, m2, v1, v2) = (param(), param(), state(), state(), state(), state());
    let groups = [(&p1, &grad, &m1, &v1), (&p2, &grad, &m2, &v2)];
    let both = client
        .fused_multi_tensor_adamw(&groups, 0.02, 0.9, 0.999, 1e-8, 0.01, 0.02)
        .expect("multi-tensor adamw");
    assert_eq!(both.len(), 2);
    for (p, m, v) in &both {
        keep("multi-tensor adamw", &[p, m, v]);
    }

    let (p, buf) = client
        .fused_sgd_step(&param(), &grad, Some(&state()), 0.02, 0.9, 0.1, 0.01, true)
        .expect("sgd");
    keep("sgd", &[&p, &buf]);

    let (p, accum) = client
        .fused_adagrad_step(&param(), &grad, &state(), 0.02, 1e-8, 0.01)
        .expect("adagrad");
    keep("adagrad", &[&p, &accum]);

    let (update, m, v) = client
        .fused_lamb_step(
            &param(),
            &grad,
            &state(),
            &state(),
            0.9,
            0.999,
            1e-8,
            0.01,
            0.1,
            0.001,
        )
        .expect("lamb");
    keep("lamb", &[&update, &m, &v]);
    out
}

/// Compares the steps on `device` with the CPU's.
fn assert_steps_match<R>(device: &R::Device)
where
    R: Runtime<DType = DType>,
    R::Client: FusedOptimizerOps<R>,
{
    let want = steps::<CpuRuntime>(&CpuDevice::new());
    let got = steps::<R>(device);
    assert_eq!(got.len(), want.len());
    let mut wrong = Vec::new();
    for (k, ((name, g), (_, w))) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.len(), w.len(), "{name}");
        if g.iter()
            .zip(w)
            .any(|(g, w)| (g - w).abs() > 1e-5 * w.abs().max(1.0))
        {
            wrong.push(format!("{name} (output {k})\n  got  {g:?}\n  want {w:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "cuda")]
#[test]
fn a_transposed_gradient_updates_the_same_elements_on_cuda() {
    use numr::runtime::cuda::{CudaDevice, CudaRuntime, is_cuda_available};

    if !is_cuda_available() {
        eprintln!("CUDA feature enabled but runtime unavailable, skipping");
        return;
    }
    assert_steps_match::<CudaRuntime>(&CudaDevice::new(0));
}

#[cfg(feature = "wgpu")]
#[test]
fn a_transposed_gradient_updates_the_same_elements_on_wgpu() {
    use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};

    let device = WgpuDevice::new(0);
    if let Err(e) = WgpuClient::new(device.clone()) {
        eprintln!("wgpu feature enabled but no adapter, skipping: {e:?}");
        return;
    }
    assert_steps_match::<WgpuRuntime>(&device);
}

/// LAMB returns an update vector and leaves the parameter to the caller,
/// which still needs its norm and its values.
#[cfg(feature = "wgpu")]
#[test]
fn a_lamb_step_on_wgpu_leaves_the_parameter_alone() {
    use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuRuntime};

    let device = WgpuDevice::new(0);
    let client = match WgpuClient::new(device.clone()) {
        Ok(client) => client,
        Err(e) => {
            eprintln!("wgpu feature enabled but no adapter, skipping: {e:?}");
            return;
        }
    };
    let values = [3.0f32, -4.0, 5.0];
    let tensor =
        |data: &[f32]| Tensor::<WgpuRuntime>::from_slice(data, &[3], &device).expect("tensor");
    let (param, zeros) = (tensor(&values), || tensor(&[0.0; 3]));
    let (update, _, _) = client
        .fused_lamb_step(
            &param,
            &tensor(&[0.1, 0.2, 0.3]),
            &zeros(),
            &zeros(),
            0.9,
            0.999,
            1e-8,
            0.01,
            0.1,
            0.001,
        )
        .expect("lamb");
    assert_ne!(update.to_vec::<f32>(), values);
    assert_eq!(param.to_vec::<f32>(), values);
}
