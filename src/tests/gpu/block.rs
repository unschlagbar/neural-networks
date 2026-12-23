/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> TrainingCache {
    TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}
use super::*;
use crate::cpu::block::{MLstmBlock as CpuMLstmBlock, SLstmBlock as CpuSLstmBlock};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::TrainingCache;
use crate::gpu::offload::Offload;
use crate::tensor::Tensor;

/// Absolute floor plus `rel * max|want|` — scaled by the whole tensor, **not** per
/// element: `dx[i]` sums many bf16-perturbed terms, so a small element (one made
/// small by cancellation) carries the same absolute error as a large one.
fn assert_close_rel(got: &[f32], want: &[f32], abs: f32, rel: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let scale = want.iter().fold(0.0, |m: f32, w| m.max(w.abs()));
    let bound = abs + rel * scale;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() < bound,
            "{what}[{i}]: gpu {g} vs cpu {w} (tolerance {bound:.2e}, scale {scale:.2e})"
        );
    }
}

#[allow(dead_code)]
fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_close_rel(got, want, tol, 0.0, what);
}

/// Tolerance for a parameter compared AFTER an Adam step, wider than [`rel`]: the
/// update divides by √v̂, so on a near-zero gradient a 1e-7 wobble lands as 1e-4.
fn step_rel(gpu: &Gpu) -> f32 {
    if gpu.matmul().bf16_enabled() || gpu.kernels.slab_bf16 {
        5e-2
    } else {
        0.0
    }
}

/// Tolerance against the all-fp32 CPU reference, 0 on the fp32 path. Three bf16
/// sources chain here, so it is a small multiple of one quantization. Growth with
/// T is pinned in `gpu::slstm`.
fn rel(gpu: &Gpu) -> f32 {
    if gpu.matmul().bf16_enabled() || gpu.kernels.slab_bf16 {
        2e-2
    } else {
        0.0
    }
}

/// GPU `Block<SLstm>` must match `cpu::SLstmBlock` for forward → backward →
/// AdamW-step from identical parameters.
#[test]
fn slstm_block_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, h, u) = (2, 4, 8, 12);

    let mut cpu = CpuSLstmBlock::new_slstm(h, u);
    let mut dev = Block::<SLstm>::from_cpu(&gpu, &cpu);

    let x = Tensor::random(&[b, t, h], 0.5);
    let g = Tensor::random(&[b, t, h], 1.0);

    // Forward
    let y_cpu = cpu.forward(&x);
    let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
    assert_close_rel(&y_dev.to_host(&gpu).data, &y_cpu.data, 3e-3, rel(&gpu), "y");

    // Backward
    let dx_cpu = cpu.backward(&g);
    let dx_dev = dev.backward_alloc(&gpu, &GTensor::from_host(&gpu, &g), &tc);
    assert_close_rel(
        &dx_dev.to_host(&gpu).data,
        &dx_cpu.data,
        3e-3,
        rel(&gpu),
        "dx",
    );

    // One AdamW step; compare a representative parameter from each path.
    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    cpu.step(&cfg);
    dev.step(&gpu, &cfg);
    assert_close_rel(
        &dev.lin_down.w.to_host(&gpu).data,
        &cpu.lin_down.w.data,
        3e-3,
        step_rel(&gpu),
        "lin_down.w",
    );
    assert_close_rel(
        &dev.pre_norm1.gamma.to_host(&gpu).data,
        &cpu.pre_norm1.gamma.data,
        3e-3,
        step_rel(&gpu),
        "pre_norm1.gamma",
    );
    assert_close_rel(
        &dev.cell.gate_w(&gpu, 0),
        &cpu.cell.wz.data,
        3e-3,
        step_rel(&gpu),
        "cell.wz",
    );
}

/// GPU `Block<MLstm>` (parallel-form cell) must match `cpu::MLstmBlock` (scalar
/// recurrence) for forward → backward → AdamW step from identical parameters.
#[test]
fn mlstm_block_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, h, u, heads, dqk) = (2, 5, 8, 12, 2, 4); // dhv = 4

    let mut cpu = CpuMLstmBlock::new_mlstm(h, u, heads, dqk);
    cpu.cell.wi = Tensor::random(&[h, heads], 0.3);
    cpu.cell.wf = Tensor::random(&[h, heads], 0.3);
    let mut dev = Block::<MLstm>::from_cpu(&gpu, &cpu);

    let x = Tensor::random(&[b, t, h], 0.5);
    let g = Tensor::random(&[b, t, h], 1.0);

    let y_cpu = cpu.forward(&x);
    let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
    assert_close_rel(&y_dev.to_host(&gpu).data, &y_cpu.data, 3e-3, rel(&gpu), "y");

    let dx_cpu = cpu.backward(&g);
    let dx_dev = dev.backward_alloc(&gpu, &GTensor::from_host(&gpu, &g), &tc);
    assert_close_rel(
        &dx_dev.to_host(&gpu).data,
        &dx_cpu.data,
        3e-3,
        rel(&gpu),
        "dx",
    );

    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    cpu.step(&cfg);
    dev.step(&gpu, &cfg);
    assert_close_rel(
        &dev.lin_down.w.to_host(&gpu).data,
        &cpu.lin_down.w.data,
        3e-3,
        step_rel(&gpu),
        "lin_down.w",
    );
    assert_close_rel(
        &dev.pre_norm1.gamma.to_host(&gpu).data,
        &cpu.pre_norm1.gamma.data,
        3e-3,
        step_rel(&gpu),
        "pre_norm1.gamma",
    );
}

/// Offload moves bytes and reorders no arithmetic, so this is **exact** — a
/// tolerance would hide the bugs it exists for (stale buffer, chunk out of order,
/// missing event).
#[test]
fn offload_matches_resident_exactly() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, h, u) = (2, 5, 8, 12);

    fn run<C: Cell, F: Fn() -> Block<C>>(
        gpu: &Gpu,
        tc: &TrainingCache,
        build: F,
        x: &Tensor,
        g: &Tensor,
        offload: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut dev = build();
        if offload {
            dev.set_offload(Some(Offload::shared(gpu, 0)));
        }
        let y = dev.forward_alloc(gpu, &GTensor::from_host(gpu, x), tc);
        let dx = dev.backward_alloc(gpu, &GTensor::from_host(gpu, g), tc);
        let dw_down = dev.lin_down.dw.to_host(gpu).data;
        let dw_gate = dev.lin_gate.dw.to_host(gpu).data;
        (y.to_host(gpu).data, dx.to_host(gpu).data, dw_down, dw_gate)
    }

    let x = Tensor::random(&[b, t, h], 0.5);
    let g = Tensor::random(&[b, t, h], 1.0);

    // sLSTM cell.
    let cpu_s = CpuSLstmBlock::new_slstm(h, u);
    let build_s = || Block::<SLstm>::from_cpu(&gpu, &cpu_s);
    let resident = run(&gpu, &tc, build_s, &x, &g, false);
    let parked = run(&gpu, &tc, build_s, &x, &g, true);
    assert_eq!(parked.0, resident.0, "sLSTM: y differs under offload");
    assert_eq!(parked.1, resident.1, "sLSTM: dx differs under offload");
    assert_eq!(
        parked.2, resident.2,
        "sLSTM: lin_down.dw differs under offload"
    );
    assert_eq!(
        parked.3, resident.3,
        "sLSTM: lin_gate.dw differs under offload"
    );

    // mLSTM cell.
    let mut cpu_m = CpuMLstmBlock::new_mlstm(h, u, 2, 4);
    cpu_m.cell.wi = Tensor::random(&[h, 2], 0.3);
    cpu_m.cell.wf = Tensor::random(&[h, 2], 0.3);
    let build_m = || Block::<MLstm>::from_cpu(&gpu, &cpu_m);
    let resident = run(&gpu, &tc, build_m, &x, &g, false);
    let parked = run(&gpu, &tc, build_m, &x, &g, true);
    assert_eq!(parked.0, resident.0, "mLSTM: y differs under offload");
    assert_eq!(parked.1, resident.1, "mLSTM: dx differs under offload");
    assert_eq!(
        parked.2, resident.2,
        "mLSTM: lin_down.dw differs under offload"
    );
    assert_eq!(
        parked.3, resident.3,
        "mLSTM: lin_gate.dw differs under offload"
    );
}

/// Several cycles at changing shapes: one cycle misses a frame that leaks across
/// steps — a slot reused at the wrong shape, or a copy racing the compute.
#[test]
fn offload_is_stable_across_steps_and_shapes() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (h, u) = (8, 12);
    let cpu = CpuSLstmBlock::new_slstm(h, u);
    let mut resident = Block::<SLstm>::from_cpu(&gpu, &cpu);
    let mut parked = Block::<SLstm>::from_cpu(&gpu, &cpu);
    parked.set_offload(Some(Offload::shared(&gpu, 0)));

    let mut cfg = AdamCfg::new(1e-3, 0.01);
    for step in 0..4 {
        let (b, t) = (1 + step % 2, 3 + step); // shapes vary per step
        let x = Tensor::random(&[b, t, h], 0.5);
        let g = Tensor::random(&[b, t, h], 1.0);
        let dx = GTensor::from_host(&gpu, &x);
        let dg = GTensor::from_host(&gpu, &g);

        let y_r = resident.forward_alloc(&gpu, &dx, &tc).to_host(&gpu).data;
        let y_p = parked.forward_alloc(&gpu, &dx, &tc).to_host(&gpu).data;
        assert_eq!(y_p, y_r, "step {step}: y diverged");

        let dxr = resident.backward_alloc(&gpu, &dg, &tc).to_host(&gpu).data;
        let dxp = parked.backward_alloc(&gpu, &dg, &tc).to_host(&gpu).data;
        assert_eq!(dxp, dxr, "step {step}: dx diverged");

        cfg.t += 1;
        resident.step(&gpu, &cfg);
        parked.step(&gpu, &cfg);
        assert_eq!(
            parked.lin_down.w.to_host(&gpu).data,
            resident.lin_down.w.to_host(&gpu).data,
            "step {step}: weights diverged after the optimizer step"
        );
    }
}

/// A **chunked** sweep, bit-exact under offload: several frames on the stack at
/// once, unwound in reverse, with the recurrent state carried across chunks.
fn chunked_offload_matches_resident<C: Cell>(gpu: &Gpu, build: impl Fn() -> Block<C>, name: &str) {
    let tc = test_cache(gpu);
    let (h, b, t) = (8, 1, 6);
    let mut resident = build();
    let mut parked = build();
    parked.set_offload(Some(Offload::shared(gpu, 0)));
    let mut rebuilt = build();
    rebuilt.set_offload(Some(Offload::shared(gpu, 0)));
    rebuilt.set_recompute_ffn(true);

    // Three chunks of one sequence: carry on, all forwards, then all backwards.
    let xs: Vec<Tensor> = (0..3).map(|_| Tensor::random(&[b, t, h], 0.5)).collect();
    let gs: Vec<Tensor> = (0..3).map(|_| Tensor::random(&[b, t, h], 1.0)).collect();

    let run = |dev: &mut Block<C>| {
        dev.set_carry(false);
        dev.reset_state(gpu);
        dev.set_carry(true);
        let mut ys = Vec::new();
        for x in &xs {
            let dx = GTensor::from_host(gpu, x);
            ys.push(dev.forward_alloc(gpu, &dx, &tc).to_host(gpu).data);
        }
        // Unwind right to left; the rightmost chunk starts with no incoming grad.
        dev.reset_bptt(gpu);
        let mut dxs = Vec::new();
        for g in gs.iter().rev() {
            let dg = GTensor::from_host(gpu, g);
            dxs.push(dev.backward_alloc(gpu, &dg, &tc).to_host(gpu).data);
        }
        let dw: Vec<Vec<f32>> = dev
            .param_slots()
            .iter()
            .map(|s| s.grad.to_host(gpu).data)
            .collect();
        (ys, dxs, dw)
    };

    let r = run(&mut resident);
    let p = run(&mut parked);
    assert_eq!(p.0, r.0, "chunked {name}: y differs under offload");
    assert_eq!(p.1, r.1, "chunked {name}: dx differs under offload");
    assert_eq!(p.2, r.2, "chunked {name}: a grad differs under offload");
    let q = run(&mut rebuilt);
    assert_eq!(q.0, r.0, "chunked {name}: y differs with the FFN rebuilt");
    assert_eq!(q.1, r.1, "chunked {name}: dx differs with the FFN rebuilt");
    assert_eq!(
        q.2, r.2,
        "chunked {name}: a grad differs with the FFN rebuilt"
    );
}

#[test]
fn slstm_chunked_offload_matches_resident_exactly() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let cpu = CpuSLstmBlock::new_slstm(8, 12);
    chunked_offload_matches_resident(&gpu, || Block::<SLstm>::from_cpu(&gpu, &cpu), "sLSTM");
}

#[test]
fn mlstm_chunked_offload_matches_resident_exactly() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let mut cpu = CpuMLstmBlock::new_mlstm(8, 12, 2, 4);
    cpu.cell.wi = Tensor::random(&[8, 2], 0.3);
    cpu.cell.wf = Tensor::random(&[8, 2], 0.3);
    // L = 2 puts three chunks in each call, so the rebuilt chunk states scan.
    let build = || {
        let mut blk = Block::<MLstm>::from_cpu(&gpu, &cpu);
        blk.cell.set_chunk(2);
        blk
    };
    chunked_offload_matches_resident(&gpu, build, "mLSTM");
}
