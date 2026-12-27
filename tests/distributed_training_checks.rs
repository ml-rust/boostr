//! Deterministic tests for distributed training collectives and pipeline schedules.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use boostr::distributed::comm_utils::{recv_tensor_with_metadata, send_tensor_with_metadata};
use boostr::distributed::training::pipeline::{
    Schedule1F1B, ScheduleInterleaved1F1B, ScheduleZeroBubble, TrainablePipelineStage,
    ZeroBubbleStage, recv_activation, send_activation,
};
use boostr::distributed::{
    DistributedTrainer, FusedDistributedOptimizer, FusedOptimizerConfig, ZeroStage2, ZeroStage3,
};
use boostr::error::Result;
use boostr::optimizer::AdamWConfig;
use boostr::trainer::config::TrainingConfig;
use numr::autograd::{GradStore, Var};
use numr::dtype::DType;
use numr::error::Result as NumrResult;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Communicator, ReduceOp, Runtime};
use numr::tensor::{Tensor, TensorId};

type R = CpuRuntime;

type Mailbox = Arc<(
    Mutex<HashMap<(usize, usize, u32), VecDeque<Vec<u8>>>>,
    Condvar,
)>;
type RecordedFlags = Arc<Mutex<Vec<bool>>>;
type RecordedGrads = Arc<Mutex<Vec<Vec<f32>>>>;

/// Records collective calls and echoes buffers in place so single-process tests
/// can inspect call order, sizes, and tags.
#[derive(Default)]
struct RecordingComm {
    rank: usize,
    world_size: usize,
    all_reduce_counts: Mutex<Vec<usize>>,
    send_records: Mutex<Vec<(usize, u32, usize, DType)>>,
    recv_records: Mutex<Vec<(usize, u32, usize, DType)>>,
    mailbox: Mailbox,
}

impl RecordingComm {
    fn single_observer(rank: usize, world_size: usize) -> Arc<Self> {
        Arc::new(Self {
            rank,
            world_size,
            ..Default::default()
        })
    }

    fn pair() -> (Arc<Self>, Arc<Self>) {
        let mailbox = Arc::new((Mutex::new(HashMap::new()), Condvar::new()));
        let mk = |rank| {
            Arc::new(Self {
                rank,
                world_size: 2,
                mailbox: Arc::clone(&mailbox),
                ..Default::default()
            })
        };
        (mk(0), mk(1))
    }

    fn byte_len(count: usize, dtype: DType) -> usize {
        count * dtype.size_in_bytes()
    }
}

impl Communicator for RecordingComm {
    unsafe fn all_reduce(
        &self,
        _ptr: u64,
        count: usize,
        _dtype: DType,
        _op: ReduceOp,
    ) -> NumrResult<()> {
        self.all_reduce_counts.lock().unwrap().push(count);
        Ok(())
    }

    unsafe fn broadcast(
        &self,
        _ptr: u64,
        _count: usize,
        _dtype: DType,
        _root: usize,
    ) -> NumrResult<()> {
        Ok(())
    }

    unsafe fn all_gather(
        &self,
        _send: u64,
        _recv: u64,
        _count: usize,
        _dtype: DType,
    ) -> NumrResult<()> {
        Ok(())
    }

    unsafe fn reduce_scatter(
        &self,
        _send: u64,
        _recv: u64,
        _count: usize,
        _dtype: DType,
        _op: ReduceOp,
    ) -> NumrResult<()> {
        Ok(())
    }

    unsafe fn send(
        &self,
        ptr: u64,
        count: usize,
        dtype: DType,
        dest: usize,
        tag: u32,
    ) -> NumrResult<()> {
        let bytes = Self::byte_len(count, dtype);
        let payload = unsafe { std::slice::from_raw_parts(ptr as *const u8, bytes) }.to_vec();
        self.send_records
            .lock()
            .unwrap()
            .push((dest, tag, count, dtype));
        let (lock, cvar) = &*self.mailbox;
        lock.lock()
            .unwrap()
            .entry((self.rank, dest, tag))
            .or_default()
            .push_back(payload);
        cvar.notify_all();
        Ok(())
    }

    unsafe fn recv(
        &self,
        ptr: u64,
        count: usize,
        dtype: DType,
        src: usize,
        tag: u32,
    ) -> NumrResult<()> {
        let bytes = Self::byte_len(count, dtype);
        self.recv_records
            .lock()
            .unwrap()
            .push((src, tag, count, dtype));
        let (lock, cvar) = &*self.mailbox;
        let mut guard = lock.lock().unwrap();
        let payload = loop {
            if let Some(msg) = guard
                .get_mut(&(src, self.rank, tag))
                .and_then(VecDeque::pop_front)
            {
                break msg;
            }
            let (g, timeout) = cvar.wait_timeout(guard, Duration::from_secs(5)).unwrap();
            assert!(
                !timeout.timed_out(),
                "deadlock/tag mismatch waiting for src={src} dest={} tag={tag}",
                self.rank
            );
            guard = g;
        };
        drop(guard);
        assert_eq!(
            payload.len(),
            bytes,
            "send/recv byte count mismatch on tag {tag}"
        );
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr as *mut u8, bytes) };
        Ok(())
    }

    fn sync(&self) -> NumrResult<()> {
        Ok(())
    }

    fn barrier(&self) -> NumrResult<()> {
        Ok(())
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }
}

#[test]
fn zero_stages_preserve_caller_param_order() {
    let device = CpuDevice::new();
    let client = R::default_client(&device);

    // Build two params with distinct element counts and pass them in reverse TensorId order.
    let id_small = TensorId::new();
    let id_large = TensorId::new();
    let order = [id_large, id_small];

    let mut params = HashMap::new();
    params.insert(
        id_small,
        Tensor::<R>::ones(&[3], DType::F32, &device).unwrap(),
    );
    params.insert(
        id_large,
        Tensor::<R>::ones(&[7], DType::F32, &device).unwrap(),
    );

    // Only supply gradient for the smaller param; ordered all-reduce must zero-fill the missing one.
    let mut grads = GradStore::new();
    grads.insert(
        id_small,
        Tensor::<R>::ones(&[3], DType::F32, &device).unwrap(),
    );

    let comm2 = RecordingComm::single_observer(0, 2);
    let mut z2 = ZeroStage2::<R>::new(AdamWConfig::default(), comm2.clone(), &order);
    z2.step(&client, &mut params.clone(), &mut grads).unwrap();
    assert_eq!(*comm2.all_reduce_counts.lock().unwrap(), vec![7, 3]);

    let comm3 = RecordingComm::single_observer(0, 2);
    let mut z3 = ZeroStage3::<R>::new(AdamWConfig::default(), comm3.clone(), &params);
    assert_eq!(z3.param_owners().len(), 2);
    // ZeroStage3::step uses param_owners order (caller's HashMap iteration at new time).
    let expected: Vec<usize> = z3
        .param_owners()
        .iter()
        .map(|(id, _)| params[id].numel())
        .collect();
    let mut grads3 = GradStore::new();
    grads3.insert(
        id_small,
        Tensor::<R>::ones(&[3], DType::F32, &device).unwrap(),
    );
    z3.step(&client, &mut params, &mut grads3).unwrap();
    assert_eq!(*comm3.all_reduce_counts.lock().unwrap(), expected);
}

#[test]
fn fused_optimizer_and_trainer_step_ordered_use_flat_ordered_all_reduce() {
    let device = CpuDevice::new();
    let client = R::default_client(&device);
    let id1 = TensorId::new();
    let id2 = TensorId::new();
    let order = [id2, id1];

    let mut params = HashMap::new();
    params.insert(id1, Tensor::<R>::ones(&[4], DType::F32, &device).unwrap());
    params.insert(id2, Tensor::<R>::ones(&[5], DType::F32, &device).unwrap());
    let mut grads = GradStore::new();
    grads.insert(id1, Tensor::<R>::ones(&[4], DType::F32, &device).unwrap());
    grads.insert(id2, Tensor::<R>::ones(&[5], DType::F32, &device).unwrap());

    let comm = RecordingComm::single_observer(0, 2);
    let mut opt =
        FusedDistributedOptimizer::<R>::new(FusedOptimizerConfig::default(), comm.clone());
    opt.step_ordered(&client, &mut params.clone(), &mut grads, &order)
        .unwrap();
    // Flat buffer contains 4 + 5 elements + 2 presence flags = 11 f32s.
    assert_eq!(*comm.all_reduce_counts.lock().unwrap(), vec![11]);

    let comm_t = RecordingComm::single_observer(0, 2);
    let mut trainer =
        DistributedTrainer::<R>::new(TrainingConfig::default(), comm_t.clone()).unwrap();
    let mut grads_t = GradStore::new();
    grads_t.insert(id1, Tensor::<R>::ones(&[4], DType::F32, &device).unwrap());
    grads_t.insert(id2, Tensor::<R>::ones(&[5], DType::F32, &device).unwrap());
    let out = trainer
        .step_ordered(&client, &mut params, grads_t, 1.0, &order)
        .unwrap();
    assert!(out.is_some());
    assert_eq!(*comm_t.all_reduce_counts.lock().unwrap(), vec![11]);
}

#[test]
fn metadata_send_recv_uses_fixed_header_and_disjoint_activation_tags() {
    let device = CpuDevice::new();
    let (r0, r1) = RecordingComm::pair();

    for (tag, shape) in [
        (0u32, vec![4]),
        (4, vec![2, 3]),
        (8, vec![2, 3, 4]),
        (12, vec![1, 2, 3, 4]),
    ] {
        let data: Vec<f32> = (0..shape.iter().product())
            .map(|i| i as f32 + 0.5)
            .collect();
        let sent = Tensor::<R>::from_slice(&data, &shape, &device).unwrap();
        send_tensor_with_metadata(r0.as_ref(), &sent, 1, tag).unwrap();
        let got = recv_tensor_with_metadata::<R>(r1.as_ref(), 0, tag, &device).unwrap();
        assert_eq!(got.shape(), shape.as_slice());
        assert_eq!(got.to_vec::<f32>(), data);
    }

    for &(dest, tag, count, dtype) in r0.send_records.lock().unwrap().iter() {
        assert_eq!(dest, 1);
        if dtype == DType::U64 {
            assert_eq!(
                count, 10,
                "header send must always be 10 u64 words on tag {tag}"
            );
        }
    }

    // Multiple micro-batches forward + backward must use disjoint (header, data) tag pairs.
    let (p0, p1) = RecordingComm::pair();
    let t = Tensor::<R>::from_slice(&[1.0f32, 2.0], &[2], &device).unwrap();
    for mb in 0..4 {
        send_activation(p0.as_ref(), &t, 1, mb, false).unwrap();
        send_activation(p0.as_ref(), &t, 1, mb, true).unwrap();
        let _ = recv_activation::<R>(p1.as_ref(), 0, mb, false, &device).unwrap();
        let _ = recv_activation::<R>(p1.as_ref(), 0, mb, true, &device).unwrap();
    }
    let tags: Vec<u32> = p0
        .send_records
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.1)
        .collect();
    let unique: HashSet<u32> = tags.iter().copied().collect();
    assert_eq!(
        tags.len(),
        unique.len(),
        "activation header/data tags collided: {tags:?}"
    );
}

struct RecordingStage {
    seen_requires_grad: Arc<Mutex<Vec<bool>>>,
    seen_output_grads: Arc<Mutex<Vec<Vec<f32>>>>,
}

impl RecordingStage {
    fn new() -> (Self, RecordedFlags, RecordedGrads) {
        let req = Arc::new(Mutex::new(Vec::new()));
        let grads = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                seen_requires_grad: Arc::clone(&req),
                seen_output_grads: Arc::clone(&grads),
            },
            req,
            grads,
        )
    }
}

impl TrainablePipelineStage<R> for RecordingStage {
    fn forward(&mut self, input: Var<R>) -> Result<Var<R>> {
        self.seen_requires_grad
            .lock()
            .unwrap()
            .push(input.requires_grad());
        Ok(input)
    }

    fn backward(&mut self, _mb: usize, output_grad: Tensor<R>) -> Result<Tensor<R>> {
        self.seen_output_grads
            .lock()
            .unwrap()
            .push(output_grad.to_vec::<f32>());
        Ok(output_grad)
    }

    fn param_grads(&self) -> Result<Vec<(TensorId, Tensor<R>)>> {
        Ok(Vec::new())
    }

    fn num_saved(&self) -> usize {
        0
    }
}

impl ZeroBubbleStage<R> for RecordingStage {
    fn backward_input(&mut self, mb: usize, output_grad: Tensor<R>) -> Result<Tensor<R>> {
        self.backward(mb, output_grad)
    }

    fn backward_weights(&mut self, _mb: usize) -> Result<()> {
        Ok(())
    }
}

/// Verifies `compute_loss_grad` produces true `d(loss)/d(output)` and stage 0 has
/// `requires_grad = false` across 1F1B, interleaved 1F1B, and zero-bubble schedules.
#[test]
fn pipeline_schedules_compute_true_loss_grad_and_track_non_first_inputs() {
    let device = CpuDevice::new();
    let client = R::default_client(&device);
    let x = Tensor::<R>::from_slice(&[3.0f32, -5.0, 2.0], &[3], &device).unwrap();
    // loss(y) = sum(y * y) => d(loss)/dy = 2 * y = [6.0, -10.0, 4.0]
    let loss_fn = |y: &Var<R>| -> Result<Var<R>> {
        let sq = numr::autograd::var_mul(y, y, &client)?;
        Ok(numr::autograd::var_sum(&sq, &[0], false, &client)?)
    };

    // Schedule1F1B (single rank: both first and last)
    let (s1, req1, grads1) = RecordingStage::new();
    let comm1 = RecordingComm::single_observer(0, 1);
    let mut sched1 = Schedule1F1B::new(Box::new(s1), 1, comm1, device.clone()).unwrap();
    let out1 = sched1
        .run(&client, Some(vec![x.clone()]), Some(&loss_fn))
        .unwrap();
    assert_eq!(*req1.lock().unwrap(), vec![false]);
    assert_eq!(*grads1.lock().unwrap(), vec![vec![6.0, -10.0, 4.0]]);
    assert!((out1.losses[0] - 38.0).abs() < 1e-5);

    // ScheduleInterleaved1F1B (single rank, 2 virtual stages: stage 0 false, stage 1 true)
    let (v0, req_v0, grads_v0) = RecordingStage::new();
    let (v1, req_v1, grads_v1) = RecordingStage::new();
    let comm_i = RecordingComm::single_observer(0, 1);
    let mut sched_i =
        ScheduleInterleaved1F1B::new(vec![Box::new(v0), Box::new(v1)], 1, comm_i, device.clone())
            .unwrap();
    let out_i = sched_i
        .run(&client, Some(vec![x.clone()]), Some(&loss_fn))
        .unwrap();
    assert_eq!(*req_v0.lock().unwrap(), vec![false]);
    assert_eq!(*req_v1.lock().unwrap(), vec![true]);
    assert_eq!(*grads_v1.lock().unwrap(), vec![vec![6.0, -10.0, 4.0]]);
    assert_eq!(*grads_v0.lock().unwrap(), vec![vec![6.0, -10.0, 4.0]]);
    assert!((out_i.losses[0] - 38.0).abs() < 1e-5);

    // ScheduleZeroBubble (single rank)
    let (sz, req_z, grads_z) = RecordingStage::new();
    let comm_z = RecordingComm::single_observer(0, 1);
    let mut sched_z = ScheduleZeroBubble::new(Box::new(sz), 1, comm_z, device.clone()).unwrap();
    let out_z = sched_z.run(&client, Some(vec![x]), Some(&loss_fn)).unwrap();
    assert_eq!(*req_z.lock().unwrap(), vec![false]);
    assert_eq!(*grads_z.lock().unwrap(), vec![vec![6.0, -10.0, 4.0]]);
    assert!((out_z.losses[0] - 38.0).abs() < 1e-5);
}

#[test]
fn interleaved_1f1b_wraparound_tags_match_across_ranks() {
    let device = CpuDevice::new();
    let client = R::default_client(&device);
    let (r0, r1) = RecordingComm::pair();

    // Logical stage order: 0 (r0,v0) -> 1 (r1,v0) -> 2 (r0,v1) -> 3 (r1,v1)
    let (r0v0, r0_req0, r0_g0) = RecordingStage::new();
    let (r0v1, r0_req1, r0_g1) = RecordingStage::new();
    let (r1v0, r1_req0, r1_g0) = RecordingStage::new();
    let (r1v1, r1_req1, r1_g1) = RecordingStage::new();

    let mb0 = Tensor::<R>::from_slice(&[2.0f32, -3.0], &[2], &device).unwrap();
    let mb1 = Tensor::<R>::from_slice(&[4.0f32, -1.0], &[2], &device).unwrap();

    let d0 = device.clone();
    let c0 = client.clone();
    let h0 = std::thread::spawn(move || {
        let mut sched =
            ScheduleInterleaved1F1B::new(vec![Box::new(r0v0), Box::new(r0v1)], 2, r0, d0).unwrap();
        sched.run(&c0, Some(vec![mb0, mb1]), None).unwrap()
    });

    let d1 = device.clone();
    let c1 = client.clone();
    let h1 = std::thread::spawn(move || {
        let loss_fn = |y: &Var<R>| -> Result<Var<R>> {
            let sq = numr::autograd::var_mul(y, y, &c1)?;
            Ok(numr::autograd::var_sum(&sq, &[0], false, &c1)?)
        };
        let mut sched =
            ScheduleInterleaved1F1B::new(vec![Box::new(r1v0), Box::new(r1v1)], 2, r1, d1).unwrap();
        sched.run(&c1, None, Some(&loss_fn)).unwrap()
    });

    let out0 = h0.join().unwrap();
    let out1 = h1.join().unwrap();

    assert_eq!(*r0_req0.lock().unwrap(), vec![false, false]);
    assert_eq!(*r1_req0.lock().unwrap(), vec![true, true]);
    assert_eq!(*r0_req1.lock().unwrap(), vec![true, true]);
    assert_eq!(*r1_req1.lock().unwrap(), vec![true, true]);
    assert_eq!(out1.losses.len(), 2);
    assert!((out1.losses[0] - 13.0).abs() < 1e-5);
    assert!((out1.losses[1] - 17.0).abs() < 1e-5);
    let expected = vec![vec![4.0, -6.0], vec![8.0, -2.0]];
    assert_eq!(*r1_g1.lock().unwrap(), expected);
    assert_eq!(*r0_g1.lock().unwrap(), expected);
    assert_eq!(*r1_g0.lock().unwrap(), expected);
    assert_eq!(*r0_g0.lock().unwrap(), expected);
    assert_eq!(out0.input_grads.len(), 2);
}
