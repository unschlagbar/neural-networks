/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> TrainingCache {
    TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}
use super::*;
use crate::cpu::linear::Linear as CpuLinear;
use crate::cpu::optim::AdamCfg;

fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "index {i}: gpu {g} vs cpu {w}");
    }
}

/// Tolerance against the all-fp32 CPU reference, widened when this layer's
/// GEMMs run with bf16 operands. `gemm_bf16_matches_fp32_all_forms` in
/// `gpu::ops` is the tighter, more direct check on that path; this test's job is
/// the layer's *composition* (bias seeding, grad accumulation, the AdamW step),
/// which the wider bound still pins.
fn tol(gpu: &Gpu, base: f32) -> f32 {
    if ops::gemm_bf16_enabled(gpu) {
        base * 20.0
    } else {
        base
    }
}

/// Tolerance for a parameter compared AFTER an Adam step.
fn step_tol(gpu: &Gpu) -> f32 {
    if ops::gemm_bf16_enabled(gpu) {
        2e-3
    } else {
        1e-5
    }
}

/// `drop_saved_act` releases the narrowed *activations* and keeps the narrowed
/// weight — and the weight it keeps must still follow the optimizer.
#[test]
fn drop_saved_act_keeps_the_weight_and_still_follows_a_step() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    if !ops::gemm_bf16_enabled(&gpu) {
        return; // no weight cache to keep
    }
    let (b, i, o) = (4usize, 6usize, 5usize);
    let cpu = CpuLinear::new(i, o);
    let mut gl = Linear::from_parts(&gpu, &cpu.w, &cpu.b);
    gl.freeze_bias();
    let x = GTensor::from_host(&gpu, &Tensor::random(&[b, i], 0.5));
    let dy = GTensor::from_host(&gpu, &Tensor::random(&[b, o], 1.0));

    let _ = gl.forward_alloc(&gpu, &x);
    gl.drop_saved_act(&gpu);
    // The weight is [i, o] = 30 elements at 2 bytes; the activations are gone.
    assert_eq!(
        gl.retained_bytes().1,
        i * o * 2,
        "drop_saved_act kept something other than exactly the narrowed weight"
    );

    // ...and the survivor is still live, not frozen at its pre-step value.
    for t in 1..=3 {
        let before = gl.forward_alloc(&gpu, &x).to_host(&gpu).data;
        let _ = gl.backward_alloc(&gpu, &dy, &tc);
        let mut c = AdamCfg::new(1e-2, 0.0);
        c.t = t;
        gl.step(&gpu, &c);
        gl.drop_saved_act(&gpu);
        let after = gl.forward_alloc(&gpu, &x).to_host(&gpu).data;
        let changed = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            changed > 1e-5,
            "step {t}: the forward did not move — a weight kept across \
                 drop_saved_act went stale"
        );
    }
}

/// The bf16 weight cache must be dropped by every optimizer step.
#[test]
fn weight_cache_follows_optimizer_steps() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, i, o) = (4usize, 6usize, 5usize);
    let cpu = CpuLinear::new(i, o);
    let mut gl = Linear::from_parts(&gpu, &cpu.w, &cpu.b);
    gl.freeze_bias();
    let hx = Tensor::random(&[b, i], 0.5);
    let x = GTensor::from_host(&gpu, &hx);
    let hdy = Tensor::random(&[b, o], 1.0);
    let dy = GTensor::from_host(&gpu, &hdy);
    let cfg = AdamCfg::new(1e-2, 0.0);

    for t in 1..=3 {
        let before = gl.forward_alloc(&gpu, &x).to_host(&gpu).data;
        let w_before = gl.w.to_host(&gpu).data;

        let _ = gl.backward_alloc(&gpu, &dy, &tc);
        let mut c = cfg;
        c.t = t;
        gl.step(&gpu, &c);

        let w_after = gl.w.to_host(&gpu).data;
        let moved = w_before
            .iter()
            .zip(&w_after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-5, "step {t}: the optimizer did not move w");

        let after = gl.forward_alloc(&gpu, &x).to_host(&gpu).data;
        let changed = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            changed > 1e-5,
            "step {t}: w moved by {moved} but the forward output did not change — \
                 the bf16 weight cache was not invalidated"
        );
    }
}

/// GPU Linear must match the CPU `cpu::Linear` for a full
/// forward → backward → AdamW-step cycle, starting from identical weights.
#[test]
fn linear_matches_cpu_layer() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (batch, input, output) = (12, 7, 5);

    let w = Tensor::xavier(input, output);
    let b = Tensor::random(&[output], 0.1);
    let mut cpu = CpuLinear::from_parts(w.clone(), b.clone());
    let mut dev = Linear::from_parts(&gpu, &w, &b);

    let x = Tensor::random(&[batch, input], 1.0);
    let dy = Tensor::random(&[batch, output], 1.0);

    // Forward
    let y_cpu = cpu.forward(&x);
    let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x));
    assert_close(&y_dev.to_host(&gpu).data, &y_cpu.data, tol(&gpu, 1e-3));

    // Backward
    let dx_cpu = cpu.backward(&dy);
    let dx_dev = dev.backward_alloc(&gpu, &GTensor::from_host(&gpu, &dy), &tc);
    assert_close(&dx_dev.to_host(&gpu).data, &dx_cpu.data, tol(&gpu, 1e-3));
    assert_close(&dev.dw.to_host(&gpu).data, &cpu.dw.data, tol(&gpu, 1e-3));
    assert_close(&dev.db.to_host(&gpu).data, &cpu.db.data, 1e-3);

    // One AdamW step, then compare the updated parameters.
    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    cpu.step(&cfg);
    dev.step(&gpu, &cfg);
    assert_close(&dev.w.to_host(&gpu).data, &cpu.w.data, step_tol(&gpu));
    assert_close(&dev.b.to_host(&gpu).data, &cpu.b.data, step_tol(&gpu));
}

/// The shared-input path must be numerically identical to the saving one, and
/// must actually stop holding an `[N, in]` copy.
#[test]
fn forward_shared_matches_forward_and_saves_nothing() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (batch, input, output) = (12, 7, 5);
    let w = Tensor::xavier(input, output);
    let b = Tensor::random(&[output], 0.1);
    let x = GTensor::from_host(&gpu, &Tensor::random(&[batch, input], 1.0));
    let dy = GTensor::from_host(&gpu, &Tensor::random(&[batch, output], 1.0));

    let mut saving = Linear::from_parts(&gpu, &w, &b);
    let mut shared = Linear::from_parts(&gpu, &w, &b);

    let eq = |got: &[f32], want: &[f32], what: &str| {
        assert_eq!(
            got, want,
            "{what}: shared path diverged from the saving one"
        );
    };

    let y_saving = saving.forward_alloc(&gpu, &x);
    let mut y_shared = GTensor::uninit(&gpu, &[batch, output]);
    shared.forward_shared(&gpu, &x, &mut y_shared);
    eq(
        &y_shared.to_host(&gpu).data,
        &y_saving.to_host(&gpu).data,
        "y",
    );

    // The whole point: no retained input.
    assert!(shared.x.is_empty(), "forward_shared kept an [N, in] copy");
    assert!(!saving.x.is_empty(), "forward should keep its input");

    let dx_saving = saving.backward_alloc(&gpu, &dy, &tc);
    let mut dx_shared = GTensor::uninit(&gpu, &[batch, input]);
    shared.backward_with_x(&gpu, &x, &dy, &mut dx_shared, 0.0, &tc);

    eq(
        &dx_shared.to_host(&gpu).data,
        &dx_saving.to_host(&gpu).data,
        "dx",
    );
    eq(
        &shared.dw.to_host(&gpu).data,
        &saving.dw.to_host(&gpu).data,
        "dw",
    );

    eq(
        &shared.db.to_host(&gpu).data,
        &saving.db.to_host(&gpu).data,
        "db",
    );
}

/// `backward_with_x` over contiguous **row blocks** must sum to the whole-batch
/// backward: `dW = Xᵀ·dY` and `db = Σ_rows dY` both contract over the row axis and
/// accumulate at `beta = 1`, so splitting `N` is a reassociation. `dX = dY·Wᵀ`
/// writes at `beta = 0` but each block owns disjoint rows, so it stays correct.
#[test]
fn backward_in_row_blocks_matches_whole_batch() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (batch, input, output, blk) = (14, 7, 5, 4); // 14 = 3·4 + 2 (ragged)
    let w = Tensor::xavier(input, output);
    let b = Tensor::random(&[output], 0.1);
    let x_h = Tensor::random(&[batch, input], 1.0);
    let dy_h = Tensor::random(&[batch, output], 1.0);
    let x = GTensor::from_host(&gpu, &x_h);
    let dy = GTensor::from_host(&gpu, &dy_h);

    let mut whole = Linear::from_parts(&gpu, &w, &b);
    let mut blocked = Linear::from_parts(&gpu, &w, &b);

    let dx_whole = whole.backward_alloc_with_x(&gpu, &x, &dy, &tc);

    let mut dx_blocked = Vec::with_capacity(batch * input);
    for r0 in (0..batch).step_by(blk) {
        let rows = blk.min(batch - r0);
        let xb = Tensor::new(
            &[rows, input],
            x_h.data[r0 * input..(r0 + rows) * input].to_vec(),
        );
        let dyb = Tensor::new(
            &[rows, output],
            dy_h.data[r0 * output..(r0 + rows) * output].to_vec(),
        );
        let part = blocked.backward_alloc_with_x(
            &gpu,
            &GTensor::from_host(&gpu, &xb),
            &GTensor::from_host(&gpu, &dyb),
            &tc,
        );
        dx_blocked.extend_from_slice(&part.to_host(&gpu).data);
    }

    assert_close(&dx_blocked, &dx_whole.to_host(&gpu).data, 1e-5);
    assert_close(
        &blocked.dw.to_host(&gpu).data,
        &whole.dw.to_host(&gpu).data,
        1e-4,
    );
    assert_close(
        &blocked.db.to_host(&gpu).data,
        &whole.db.to_host(&gpu).data,
        1e-4,
    );
}
