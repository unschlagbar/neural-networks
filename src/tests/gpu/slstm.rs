/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> TrainingCache {
    TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}
use super::*;
use crate::gpu::arena::TrainingCache;
use crate::cpu::optim::AdamCfg;
use crate::cpu::slstm::SLstm as CpuSLstm;

impl SLstm {
    /// Gate `g`'s weights as the `[rows, H]` matrix the CPU cell holds, downloaded
    /// and unpacked. For parity tests, which compare per gate.
    pub(crate) fn gate_w(&self, gpu: &Gpu, g: usize) -> Vec<f32> {
        let m = &self.gate_matrices(gpu)[g];
        m.as_slice().to_vec()
    }

    /// Gate `g`'s bias `[H]`, sliced out of the fused `bcat`. Test companion to
    /// [`gate_w`](Self::gate_w).
    pub(crate) fn gate_b(&self, gpu: &Gpu, g: usize) -> Vec<f32> {
        let h = self.hidden;
        self.bcat.to_host(gpu).data[g * h..(g + 1) * h].to_vec()
    }

    /// Gate `g`'s weight gradient, unpacked from the fused `dwx`/`dwhr` into the
    /// `[rows, H]` layout the CPU cell's `dw*` use. Test-only.
    pub(crate) fn gate_dw(&self, gpu: &Gpu, g: usize) -> Vec<f32> {
        let (h, h4, inp) = (self.hidden, 4 * self.hidden, self.input);
        let rows = inp + h;
        let dwx = self.dwx.to_host(gpu).data;
        let dwhr = self.dwhr.to_host(gpu).data;
        let mut out = vec![0.0; rows * h];
        for r in 0..rows {
            let (src, sr) = if r < inp { (&dwx, r) } else { (&dwhr, r - inp) };
            let from = sr * h4 + g * h;
            out[r * h..(r + 1) * h].copy_from_slice(&src[from..from + h]);
        }
        out
    }

    /// Gate `g`'s bias gradient `[H]`. Test companion to [`gate_dw`](Self::gate_dw).
    pub(crate) fn gate_db(&self, gpu: &Gpu, g: usize) -> Vec<f32> {
        let h = self.hidden;
        self.dbcat.to_host(gpu).data[g * h..(g + 1) * h].to_vec()
    }

    /// Unpack the fused `wx`/`whr` back into the four `[rows, H]` gate matrices the
    /// CPU cell uses — the inverse of the pack in [`from_parts`](Self::from_parts).
    pub(crate) fn gate_matrices(&self, gpu: &Gpu) -> [iron_oxide::collections::Matrix; 4] {
        let (h, h4, inp) = (self.hidden, 4 * self.hidden, self.input);
        let rows = inp + h;
        let wx = self.wx.to_host(gpu).data;
        let whr = self.whr.to_host(gpu).data;
        std::array::from_fn(|g| {
            let mut m = vec![0.0; rows * h];
            for r in 0..rows {
                let (src, sr) = if r < inp { (&wx, r) } else { (&whr, r - inp) };
                let from = sr * h4 + g * h;
                m[r * h..(r + 1) * h].copy_from_slice(&src[from..from + h]);
            }
            iron_oxide::collections::Matrix::from_vec(m, rows, h)
        })
    }
}

/// GPU-vs-CPU tolerance, scaled for the slab storage dtype in use.
fn tol(gpu: &Gpu, base: f32) -> f32 {
    if gpu.kernels.slab_bf16 {
        base * 128.0
    } else {
        base
    }
}

/// Tolerance for a parameter compared AFTER an Adam step. Wider than [`tol`]:
/// `lr·ĝ/(√v̂+ε)` is scale-invariant in the gradient, so a near-zero-gradient
/// weight turns a ~1e-7 difference into ~1e-4.
fn step_tol(gpu: &Gpu, base: f32) -> f32 {
    if gpu.kernels.slab_bf16 {
        base * 16.0
    } else {
        base
    }
}

/// `tol` is absolute up to magnitude 1 and relative to the tensor's largest entry
/// beyond, since rounding error grows with the operands, not with each element.
fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() < tol * scale,
            "index {i}: gpu {g} vs cpu {w} (scale {scale})"
        );
    }
}

fn from_cpu(gpu: &Gpu, cpu: &CpuSLstm) -> SLstm {
    SLstm::from_parts(
        gpu,
        cpu.input_size,
        cpu.hidden_size,
        &cpu.wz,
        &cpu.wi,
        &cpu.wf,
        &cpu.wo,
        &cpu.bz,
        &cpu.bi,
        &cpu.bf,
        &cpu.bo,
        None,
    )
}

/// The CPU reference for a GPU cell: `cpu::SLstm` is the bare recurrence, while
/// the GPU cell now also owns the post-cell norm, so the comparison composes the
/// two by hand. γ starts at 1 on both sides (`from_cpu` above passes `None`).
struct CpuRef {
    cell: CpuSLstm,
    norm: crate::cpu::rms_norm::RmsNorm,
}

impl CpuRef {
    fn new(inp: usize, h: usize) -> Self {
        Self {
            cell: CpuSLstm::new(inp, h),
            norm: crate::cpu::rms_norm::RmsNorm::new(h),
        }
    }
    /// `cpu::RmsNorm` is strictly rank 2 (its GPU twin folds leading axes
    /// itself), so the `[B, T, H]` sequences are flattened around it here.
    fn flat(t: &Tensor) -> Tensor {
        let f = t.shape[t.rank - 1];
        t.reshape(&[t.len() / f, f])
    }
    fn forward(&mut self, x: &Tensor) -> Tensor {
        let y = self.cell.forward(x);
        let dims = y.dims().to_vec();
        self.norm.forward(&Self::flat(&y)).reshape(&dims)
    }
    fn backward(&mut self, dy: &Tensor) -> Tensor {
        let dims = dy.dims().to_vec();
        let d = self.norm.backward(&Self::flat(dy)).reshape(&dims);
        self.cell.backward(&d)
    }
    fn step(&mut self, cfg: &AdamCfg) {
        self.cell.step(cfg);
        self.norm.step(cfg);
    }
}

/// The whole-sequence GEMMs cache a bf16 copy of `Wx`, so every write to `Wx` must
/// invalidate it. A stale cache does not error and does not go non-finite — the
/// forward simply keeps reading the weight the optimizer has already moved past, so
/// the observable is that the output stops tracking `Wx`.
#[test]
fn wx_cache_follows_optimizer_steps() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, inp, h) = (2, 4, 5, 6);
    let mut cell = SLstm::new_rand(&gpu, inp, h);
    let x = GTensor::from_host(&gpu, &Tensor::random(&[b, t, inp], 0.5));

    for round in 1..=3 {
        let before = cell.forward_alloc(&gpu, &x, &tc).to_host(&gpu).data;

        let mut hw = cell.wx.to_host(&gpu);
        for (i, v) in hw.data.iter_mut().enumerate() {
            *v += 0.25 * ((i % 7) as f32 - 3.0) * round as f32;
        }
        cell.wx = GTensor::from_host(&gpu, &hw);
        // The write above is exactly what `params_mut` exists to guard.
        cell.params_mut();

        let after = cell.forward_alloc(&gpu, &x, &tc).to_host(&gpu).data;
        let changed = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            changed > 1e-4,
            "round {round}: Wx was overwritten but the output did not change — the \
                 bf16 weight cache was not invalidated"
        );
    }
}

/// GPU sLSTM must match `cpu::SLstm` (cell alone) for a full
/// forward → backward → AdamW-step cycle, from identical weights. Tolerance
/// is loose-ish because the two paths differ in float reduction order (cuBLAS
/// vs the CPU gemm), but the recurrence math is identical.
#[test]
fn slstm_matches_cpu_layer() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, inp, h) = (2, 5, 4, 6);

    let mut cpu = CpuRef::new(inp, h);
    let mut dev = from_cpu(&gpu, &cpu.cell);

    let x = Tensor::random(&[b, t, inp], 0.5);
    let g = Tensor::random(&[b, t, h], 1.0);

    // Forward
    let y_cpu = cpu.forward(&x);
    let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
    assert_close(&y_dev.to_host(&gpu).data, &y_cpu.data, tol(&gpu, 2e-3));

    // Backward
    let dx_cpu = cpu.backward(&g);
    let dx_dev = dev.backward_alloc(&gpu, &y_dev, &GTensor::from_host(&gpu, &g), &tc);
    assert_close(&dx_dev.to_host(&gpu).data, &dx_cpu.data, tol(&gpu, 2e-3));
    assert_close(&dev.gate_dw(&gpu, 0), &cpu.cell.dwz.data, tol(&gpu, 2e-3));
    assert_close(&dev.gate_dw(&gpu, 2), &cpu.cell.dwf.data, tol(&gpu, 2e-3));
    assert_close(&dev.gate_db(&gpu, 2), &cpu.cell.dbf.data, tol(&gpu, 2e-3));

    // One AdamW step, then compare the updated gate weights.
    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    cpu.step(&cfg);
    dev.step(&gpu, &cfg);
    assert_close(
        &dev.gate_w(&gpu, 0),
        &cpu.cell.wz.data,
        step_tol(&gpu, 2e-3),
    );
    assert_close(
        &dev.gate_w(&gpu, 2),
        &cpu.cell.wf.data,
        step_tol(&gpu, 2e-3),
    );
    assert_close(
        &dev.gate_b(&gpu, 2),
        &cpu.cell.bf.data,
        step_tol(&gpu, 2e-3),
    );
}

/// The same parity check at `T > FUSED_MIN_T`, so both time loops run as **one
/// cooperative launch** — the path `slstm_matches_cpu_layer` (T=5) never reaches.
#[test]
fn slstm_long_t_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    assert!(
        64 > FUSED_MIN_T,
        "this test must exercise the time-fused path"
    );
    let (b, t, inp, h) = (2, 64, 8, 12);

    let mut cpu = CpuRef::new(inp, h);
    let mut dev = from_cpu(&gpu, &cpu.cell);
    let mut cfg = AdamCfg::new(1e-3, 0.01);

    for pass in 0..2 {
        let x = Tensor::random(&[b, t, inp], 0.5);
        let g = Tensor::random(&[b, t, h], 1.0);

        let y_cpu = cpu.forward(&x);
        let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
        assert_close(&y_dev.to_host(&gpu).data, &y_cpu.data, tol(&gpu, 2e-3));

        let dx_cpu = cpu.backward(&g);
        let dx_dev = dev.backward_alloc(&gpu, &y_dev, &GTensor::from_host(&gpu, &g), &tc);
        assert_close(&dx_dev.to_host(&gpu).data, &dx_cpu.data, tol(&gpu, 2e-3));
        assert_close(&dev.gate_dw(&gpu, 0), &cpu.cell.dwz.data, tol(&gpu, 2e-3));
        assert_close(&dev.gate_dw(&gpu, 2), &cpu.cell.dwf.data, tol(&gpu, 2e-3));

        cfg.t = pass + 1;
        cpu.step(&cfg);
        dev.step(&gpu, &cfg);
        assert_close(
            &dev.gate_w(&gpu, 0),
            &cpu.cell.wz.data,
            step_tol(&gpu, 2e-3),
        );
    }
}

/// The cell's per-call buffers are *reused* whenever the shape matches and
/// reallocated when it does not, so a run of differently shaped windows walks
/// them through allocate/reuse/free repeatedly. This is the real training
/// pattern — windows never cross a document border, so every short document
/// yields a short window — and anything that survived a call it should not
/// (a stale slab, a scratch sized for the previous shape) shows up here.
#[test]
fn slstm_survives_shape_changes() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, inp, h) = (1, 64, 64);
    let mut cpu = CpuRef::new(inp, h);
    let mut dev = from_cpu(&gpu, &cpu.cell);

    let poison = |floats: usize| {
        let mut d = GTensor::uninit(&gpu, &[floats]);
        gpu.elem().fill(&mut d, 1e30);
    };

    for &t in &[256usize, 8, 256, 192, 5, 256] {
        let x = Tensor::random(&[b, t, inp], 0.5);
        let g = Tensor::random(&[b, t, h], 1.0);

        let y_cpu = cpu.forward(&x);
        let y_dev = dev.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
        assert_close(&y_dev.to_host(&gpu).data, &y_cpu.data, tol(&gpu, 2e-3));
        let dx_cpu = cpu.backward(&g);
        let dx_dev = dev.backward_alloc(&gpu, &y_dev, &GTensor::from_host(&gpu, &g), &tc);
        assert_close(&dx_dev.to_host(&gpu).data, &dx_cpu.data, tol(&gpu, 2e-3));

        poison(256 * 4 * h * b);
    }
}

/// A shape long enough to *ask* for the time-fused path but too wide for it must
/// still run, and run correctly.
#[test]
fn wide_batch_falls_back_to_the_per_step_loop() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, h) = (1088usize, 32usize, 32usize);
    let s = 1.0 / (h as f32).sqrt();
    let w: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random(&[2 * h, h], s * (1.0 + g as f32 * 0.05)))
        .collect();
    let bi: Vec<Tensor> = (0..4).map(|_g| Tensor::random(&[h], 0.2)).collect();
    let x = GTensor::from_host(&gpu, &Tensor::random(&[b, t, h], 0.5));

    let build = || {
        SLstm::from_parts(
            &gpu, h, h, &w[0], &w[1], &w[2], &w[3], &bi[0], &bi[1], &bi[2], &bi[3], None,
        )
    };
    // Default selection: asks for the fused path, gets told no, falls back.
    let got = build().forward_alloc(&gpu, &x, &tc).to_host(&gpu);
    // The path it lands on, pinned directly.
    let mut forced = build();
    forced.force_fused_time = Some(false);
    let want = forced.forward_alloc(&gpu, &x, &tc).to_host(&gpu);
    assert_eq!(
        got.data, want.data,
        "fallback must be the per-step loop exactly"
    );
    assert!(got.data.iter().all(|v| v.is_finite()), "non-finite output");
}

/// The time-fused forward (one cooperative launch for the whole T-loop) must
/// agree with the per-step path it replaces.
#[test]
fn slstm_fused_time_matches_per_step() {
    for b in [1usize, 64, 256] {
        fused_time_matches_per_step_at(b, 64);
    }
    fused_time_matches_per_step_at(1, 1024);
}

fn fused_time_matches_per_step_at(b: usize, h: usize) {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    if !gpu.kernels.has_coop {
        return; // cooperative kernels unavailable (no CUDA headers)
    }
    let t = 64usize;
    if gpu.slstm().fused_time_geometry(h, b).is_none()
        || gpu.slstm().fused_time_bwd_geometry(h, b).is_none()
    {
        return; // shape does not fit the fused path on this device
    }
    let s = 1.0 / (h as f32).sqrt();
    let w: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random(&[2 * h, h], s * (1.0 + g as f32 * 0.05)))
        .collect();
    let bi: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random(&[h], 0.2 + g as f32 * 0.01))
        .collect();
    let x = Tensor::random(&[b, t, h], 0.5);
    let dx = GTensor::from_host(&gpu, &x);

    let mut per_step = SLstm::from_parts(
        &gpu, h, h, &w[0], &w[1], &w[2], &w[3], &bi[0], &bi[1], &bi[2], &bi[3], None,
    );
    per_step.force_fused_time = Some(false);
    let y_per = per_step.forward_alloc(&gpu, &dx, &tc);
    let want = y_per.to_host(&gpu);

    let mut fused = SLstm::from_parts(
        &gpu, h, h, &w[0], &w[1], &w[2], &w[3], &bi[0], &bi[1], &bi[2], &bi[3], None,
    );
    fused.force_fused_time = Some(true);
    let y_fused = fused.forward_alloc(&gpu, &dx, &tc);
    let got = y_fused.to_host(&gpu);

    let rel_tol = 1e-2;
    assert_eq!(want.data.len(), got.data.len());
    for (i, (a, c)) in want.data.iter().zip(got.data.iter()).enumerate() {
        assert!(
            (a - c).abs() <= rel_tol * a.abs().max(1.0),
            "fused vs per-step forward diverged at {i} (B={b}, H={h}): {a} vs {c}"
        );
    }

    let gy = GTensor::from_host(&gpu, &Tensor::random(&[b, t, h], 0.7));
    let close_rel = |dead: f32, want: &[f32], got: &[f32], what: &str| {
        let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if scale < dead {
            return;
        }
        for (i, (a, c)) in want.iter().zip(got).enumerate() {
            assert!(
                (a - c).abs() <= rel_tol * scale,
                "{what} diverged at {i} (B={b}, H={h}): {a} vs {c} (scale {scale})"
            );
        }
    };
    let want_dx = per_step
        .backward_alloc(&gpu, &y_per, &gy, &tc)
        .to_host(&gpu);
    let got_dx = fused.backward_alloc(&gpu, &y_fused, &gy, &tc).to_host(&gpu);
    close_rel(0.0, &want_dx.data, &got_dx.data, "dx");
    let db_scale = (0..4)
        .flat_map(|gi| per_step.gate_db(&gpu, gi))
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    let dead = db_scale * 1e-3;
    for gi in 0..4 {
        // `dW` runs orders above the bias floor, so it is checked unconditionally.
        close_rel(
            0.0,
            &per_step.gate_dw(&gpu, gi),
            &fused.gate_dw(&gpu, gi),
            &format!("dW[{gi}]"),
        );
        close_rel(
            dead,
            &per_step.gate_db(&gpu, gi),
            &fused.gate_db(&gpu, gi),
            &format!("db[{gi}]"),
        );
    }
}

/// The batch-parallel fused forward (`SlstmKernels::batched_fwd`) must agree with the
/// per-step path it replaces.
#[test]
fn slstm_batched_matches_per_step() {
    for (b, t) in [(120usize, 16usize), (341, 5), (1024, 1), (682, 2), (64, 33)] {
        batched_matches_per_step_at(b, t, 256);
    }
}

fn batched_matches_per_step_at(b: usize, t: usize, h: usize) {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    if !gpu.kernels.has_coop || gpu.slstm().batched_geometry(h, b).is_none() {
        return;
    }
    let s = 1.0 / (h as f32).sqrt();
    let w: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random_seeded(&[2 * h, h], s * (1.0 + g as f32 * 0.05), 11 + g as u64))
        .collect();
    let bi: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random_seeded(&[h], 0.2 + g as f32 * 0.01, 31 + g as u64))
        .collect();
    let x = GTensor::from_host(&gpu, &Tensor::random_seeded(&[b, t, h], 0.5, 7));
    let gy = GTensor::from_host(&gpu, &Tensor::random_seeded(&[b, t, h], 0.7, 9));

    let build = |batched: bool| {
        let mut c = SLstm::from_parts(
            &gpu, h, h, &w[0], &w[1], &w[2], &w[3], &bi[0], &bi[1], &bi[2], &bi[3], None,
        );
        c.force_fused_time = Some(false);
        c.force_batched = Some(batched);
        c
    };
    let mut per_step = build(false);
    let y_per = per_step.forward_alloc(&gpu, &x, &tc);
    let want = y_per.to_host(&gpu);
    let mut batched = build(true);
    let y_bat = batched.forward_alloc(&gpu, &x, &tc);
    let got = y_bat.to_host(&gpu);

    let rel_tol = 1e-2;
    for (i, (a, c)) in want.data.iter().zip(got.data.iter()).enumerate() {
        assert!(
            (a - c).abs() <= rel_tol * a.abs().max(1.0),
            "batched vs per-step forward diverged at {i} (B={b}, T={t}): {a} vs {c}"
        );
    }

    let close_rel = |want: &[f32], got: &[f32], what: &str| {
        let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (i, (a, c)) in want.iter().zip(got).enumerate() {
            assert!(
                (a - c).abs() <= rel_tol * scale,
                "{what} diverged at {i} (B={b}, T={t}): {a} vs {c} (scale {scale})"
            );
        }
    };
    let want_dx = per_step
        .backward_alloc(&gpu, &y_per, &gy, &tc)
        .to_host(&gpu);
    let got_dx = batched.backward_alloc(&gpu, &y_bat, &gy, &tc).to_host(&gpu);
    close_rel(&want_dx.data, &got_dx.data, "dx");
    for gi in 0..4 {
        close_rel(
            &per_step.gate_dw(&gpu, gi),
            &batched.gate_dw(&gpu, gi),
            &format!("dW[{gi}]"),
        );
    }
}

/// The batched path must honour `carry` — the state a chunk hands the next one.
#[test]
fn slstm_batched_carry_matches_per_step() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, h, chunks) = (64usize, 256usize, [6usize, 10]);
    if !gpu.kernels.has_coop || gpu.slstm().batched_geometry(h, b).is_none() {
        return;
    }
    let t: usize = chunks.iter().sum();
    let sc = 1.0 / (h as f32).sqrt();
    let w: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random_seeded(&[2 * h, h], sc * (1.0 + g as f32 * 0.05), 41 + g as u64))
        .collect();
    let bi: Vec<Tensor> = (0..4)
        .map(|g| Tensor::random_seeded(&[h], 0.2, 61 + g as u64))
        .collect();
    let x = Tensor::random_seeded(&[b, t, h], 0.5, 13);
    let cut = |off: usize, len: usize| {
        let mut d = Vec::with_capacity(b * len * h);
        for r in 0..b {
            let s = (r * t + off) * h;
            d.extend_from_slice(&x.data[s..s + len * h]);
        }
        Tensor::new(&[b, len, h], d)
    };

    let sweep = |batched: bool| -> Vec<f32> {
        let mut cell = SLstm::from_parts(
            &gpu, h, h, &w[0], &w[1], &w[2], &w[3], &bi[0], &bi[1], &bi[2], &bi[3], None,
        );
        cell.force_fused_time = Some(false);
        cell.force_batched = Some(batched);
        cell.set_carry(true);
        cell.reset_state(&gpu);
        let mut y = Vec::with_capacity(b * t * h);
        let mut off = 0;
        for &len in &chunks {
            let xc = GTensor::from_host(&gpu, &cut(off, len));
            y.extend(cell.forward_alloc(&gpu, &xc, &tc).to_host(&gpu).data);
            off += len;
        }
        y
    };
    let (want, got) = (sweep(false), sweep(true));
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    for (i, (a, c)) in want.iter().zip(got.iter()).enumerate() {
        assert!(
            (a - c).abs() <= 1e-2 * scale,
            "carried forward diverged at {i}: {a} vs {c} (scale {scale})"
        );
    }
}

/// A chunked sweep with `carry` must reproduce the unchunked one.
#[test]
fn chunked_carry_matches_unchunked() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, inp, h) = (1, 8, 12);
    let chunks = [48usize, 48, 32]; // ragged: the last chunk is a different length
    let t: usize = chunks.iter().sum();

    let cpu = CpuSLstm::new(inp, h);
    let x = Tensor::random(&[b, t, inp], 0.5);
    let dy = Tensor::random(&[b, t, h], 1.0);

    // Reference: one call over the whole sequence.
    let mut whole = from_cpu(&gpu, &cpu);
    let y_whole_dev = whole.forward_alloc(&gpu, &GTensor::from_host(&gpu, &x), &tc);
    let y_whole = y_whole_dev.to_host(&gpu);
    let dx_whole = whole
        .backward_alloc(&gpu, &y_whole_dev, &GTensor::from_host(&gpu, &dy), &tc)
        .to_host(&gpu);

    // Chunked: same weights, same input, one call per chunk.
    let mut part = from_cpu(&gpu, &cpu);
    part.set_carry(true);
    part.reset_state(&gpu);

    let cut = |src: &Tensor, f: usize, off: usize, len: usize| {
        Tensor::new(&[b, len, f], src.data[off * f..(off + len) * f].to_vec())
    };

    let mut y_parts = Vec::with_capacity(t * h);
    let mut off = 0;
    for &c in &chunks {
        let xc = GTensor::from_host(&gpu, &cut(&x, inp, off, c));
        y_parts.extend(part.forward_alloc(&gpu, &xc, &tc).to_host(&gpu).data);
        off += c;
    }
    assert_close(&y_parts, &y_whole.data, 1e-4);

    let mut ends: Vec<usize> = Vec::with_capacity(chunks.len());
    let mut acc = 0;
    for &c in &chunks {
        ends.push(acc);
        acc += c;
    }
    part.zero_grad(&gpu);

    let mut dx_parts: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
    for (i, &c) in chunks.iter().enumerate().rev() {
        part.set_carry(true);
        part.reset_state(&gpu);
        let mut o = 0;
        for &pc in &chunks[..i] {
            let xp = GTensor::from_host(&gpu, &cut(&x, inp, o, pc));
            part.forward_alloc(&gpu, &xp, &tc);
            o += pc;
        }
        let xc = GTensor::from_host(&gpu, &cut(&x, inp, ends[i], c));
        let yc = part.forward_alloc(&gpu, &xc, &tc);

        if i + 1 == chunks.len() {
            part.reset_bptt(&gpu);
        }
        let dyc = GTensor::from_host(&gpu, &cut(&dy, h, ends[i], c));
        dx_parts.push(part.backward_alloc(&gpu, &yc, &dyc, &tc).to_host(&gpu).data);
    }
    dx_parts.reverse();
    let dx_flat: Vec<f32> = dx_parts.concat();
    assert_close(&dx_flat, &dx_whole.data, 1e-4);

    for gi in 0..4 {
        assert_close(&part.gate_dw(&gpu, gi), &whole.gate_dw(&gpu, gi), 1e-3);
        assert_close(&part.gate_db(&gpu, gi), &whole.gate_db(&gpu, gi), 1e-3);
    }
}

/// A reset row inside one call must split it into two independent sequences: the
/// outputs, the input gradient and the summed weight gradients of the whole call
/// equal those of the two halves run on their own, each from zero state — on the
/// time-fused loops and on the per-step one.
#[test]
fn document_reset_matches_separate_sequences() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for fused in [true, false] {
        reset_matches_split(&gpu, fused);
    }
}

fn reset_matches_split(gpu: &Gpu, fused: bool) {
    use cudarc::driver::DevicePtr;
    let tc = test_cache(gpu);
    let (b, inp, h, t, r) = (1, 8, 12, 80, 37);
    let cpu = CpuSLstm::new(inp, h);
    let x = Tensor::random(&[b, t, inp], 0.5);
    let dy = Tensor::random(&[b, t, h], 1.0);
    let cut = |src: &Tensor, f: usize, off: usize, len: usize| {
        GTensor::from_host(
            gpu,
            &Tensor::new(&[b, len, f], src.data[off * f..(off + len) * f].to_vec()),
        )
    };
    let cell = || {
        let mut c = from_cpu(gpu, &cpu);
        c.force_fused_time = Some(fused);
        c
    };

    let mask: Vec<i32> = (0..t).map(|i| i32::from(i == r)).collect();
    let mask = gpu.stream.clone_htod(&mask).expect("mask");
    let mut whole = cell();
    whole.set_resets(&Resets {
        rows: vec![r],
        mask: mask.device_ptr(&gpu.stream).0,
    });
    let yw = whole.forward_alloc(gpu, &GTensor::from_host(gpu, &x), &tc);
    let dxw = whole
        .backward_alloc(gpu, &yw, &GTensor::from_host(gpu, &dy), &tc)
        .to_host(gpu);

    let halves = [(0, r), (r, t - r)].map(|(off, len)| {
        let mut c = cell();
        let y = c.forward_alloc(gpu, &cut(&x, inp, off, len), &tc);
        let dx = c.backward_alloc(gpu, &y, &cut(&dy, h, off, len), &tc);
        (
            c,
            y.to_host(gpu).data.to_vec(),
            dx.to_host(gpu).data.to_vec(),
        )
    });
    let [(c0, y0, dx0), (c1, y1, dx1)] = &halves;
    assert_close(&yw.to_host(gpu).data, &[y0.as_slice(), y1].concat(), 1e-5);
    assert_close(&dxw.data, &[dx0.as_slice(), dx1].concat(), 1e-4);
    let add =
        |p: Vec<f32>, q: Vec<f32>| -> Vec<f32> { p.iter().zip(&q).map(|(a, b)| a + b).collect() };
    for gi in 0..4 {
        let dw = add(c0.gate_dw(gpu, gi), c1.gate_dw(gpu, gi));
        let db = add(c0.gate_db(gpu, gi), c1.gate_db(gpu, gi));
        assert_close(&whole.gate_dw(gpu, gi), &dw, 1e-3);
        assert_close(&whole.gate_db(gpu, gi), &db, 1e-3);
    }
}

/// The dispatch predicate is two-dimensional, and production depends on it landing
/// the right way for shapes the model actually runs. `T` alone is not enough: the
/// fused kernel's recurrent product is scalar and therefore linear in `B`, while the
/// per-step path's cuBLAS call is flat until its tensor-core tiles fill, so a wide
/// batch must NOT fuse (measured crossover B ~= 32).
#[test]
fn dispatch_picks_the_right_path_for_production_shapes() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let cell = SLstm::new_rand(&gpu, 6, 6);

    // Backbone: one sequence, a whole chunk of words. Fuses.
    assert!(
        cell.fuses_at(1, crate::config::BACKBONE_CHUNK),
        "backbone must fuse"
    );

    for t in 1..=(crate::config::MAX_WORD_BYTES + 1) {
        for b in [120, 227, 512, 1024, crate::config::GROUP_MAX_ROWS] {
            assert!(
                !cell.fuses_at(b, t),
                "encoder shape B={b} T={t} must not fuse"
            );
        }
    }

    // The batch axis alone decides it at a length that clears FUSED_MIN_T.
    assert!(cell.fuses_at(FUSED_MAX_B, 512), "B at the cap still fuses");
    assert!(
        !cell.fuses_at(FUSED_MAX_B + 1, 512),
        "one past the cap must not"
    );

    // The width the crossover was measured at: 8 column blocks.
    let enc = SLstm::new_rand(&gpu, 256, 256);
    for b in [120, 128, 186] {
        assert!(
            enc.batches_at(&gpu, b),
            "encoder group B={b} must take the batched path"
        );
    }
    for b in [292, 512, 1024, crate::config::GROUP_MAX_ROWS] {
        assert!(
            !enc.batches_at(&gpu, b),
            "B={b} re-reads too much to be worth it"
        );
    }
    assert!(
        !enc.batches_at(&gpu, SB_MIN_B - 1),
        "a batch that cannot fill an mma tile"
    );

    // Twice the width needs twice the column blocks, which halves the crossover.
    let wide = SLstm::new_rand(&gpu, 512, 512);
    assert!(
        wide.batches_at(&gpu, 96),
        "H=512 B=96 must take the batched path"
    );
    assert!(!wide.batches_at(&gpu, 120), "H=512 B=120 re-reads too much");
}
