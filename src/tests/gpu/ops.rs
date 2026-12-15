/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> super::super::arena::TrainingCache {
    super::super::arena::TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}
use super::*;
use crate::tensor::{Tensor, gemm};

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-3, "index {i}: gpu {g} vs cpu {w}");
    }
}

/// The block-per-row CE and chunk-ab backward must match their thread-per-row
/// twins. Masked rows are included: a masked row must zero its gradient row and
/// contribute no loss, which the block form does on a separate early-out path.
#[test]
fn block_ce_and_chunk_ab_bwd_match_thread_per_row() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for &(r, c) in &[(5usize, 9usize), (7, 32), (4, 260), (3, 700)] {
        let logits = {
            let d: Vec<f32> = (0..r * c)
                .map(|i| ((i as f32 * 0.31).cos()) * 4.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[r, c], d))
        };
        let targets: Vec<u32> = (0..r).map(|i| (i * 7 % c) as u32).collect();
        // Mask out every third row, so both branches are exercised.
        let mask: Vec<u32> = (0..r).map(|i| u32::from(i % 3 != 0)).collect();
        let dt = gpu.stream.clone_htod(&targets).expect("targets");
        let dm = gpu.stream.clone_htod(&mask).expect("mask");
        let inv = 0.25;

        let (tv, mv) = (dt.slice(..), dm.slice(..));
        let (_, fast) = masked_softmax_cross_entropy_u32(&gpu, &logits, &tv, &mv, inv);

        let (c_i, r_i) = (c as i32, r as i32);
        let mut slow = GTensor::uninit(&gpu, &[r, c]);
        let mut rl = gpu.stream.alloc_zeros::<f32>(r).expect("row_loss");
        let f = gpu.kernels.get("masked_softmax_ce");
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(&logits.buf)
            .arg(&tv)
            .arg(&mv)
            .arg(&mut slow.buf)
            .arg(&mut rl)
            .arg(&c_i)
            .arg(&inv)
            .arg(&r_i);
        unsafe { lb.launch(elem_cfg(&gpu, r as u32)) }.expect("slow ce");
        assert_close(&fast.to_host(&gpu).data, &slow.to_host(&gpu).data);
    }

    for &(bh, l) in &[(3usize, 8usize), (6, 64), (4, 256)] {
        let mk = |s: f32| {
            let d: Vec<f32> = (0..bh * l).map(|i| (i as f32 * 0.23 + s).sin()).collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, l], d))
        };
        let (db, da, b, a) = (mk(0.0), mk(1.0), mk(2.0), mk(3.0));
        let (mut dfc_f, mut dig_f) = (mk(4.0), mk(5.0));
        let (mut dfc_s, mut dig_s) = (mk(4.0), mk(5.0));

        mlstm_chunk_ab_bwd(&gpu, &db, &da, &b, &a, &mut dfc_f, &mut dig_f);

        let (li, bhl) = (l as i32, (bh * l) as i32);
        let f = gpu.kernels.get("mlstm_chunk_ab_bwd");
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(&db.buf)
            .arg(&da.buf)
            .arg(&b.buf)
            .arg(&a.buf)
            .arg(&mut dfc_s.buf)
            .arg(&mut dig_s.buf)
            .arg(&li)
            .arg(&bhl);
        unsafe { lb.launch(elem_cfg(&gpu, (bh * l) as u32)) }.expect("slow ab");

        assert_close(&dfc_f.to_host(&gpu).data, &dfc_s.to_host(&gpu).data);
        assert_close(&dig_f.to_host(&gpu).data, &dig_s.to_host(&gpu).data);
    }
}

/// The block-per-row gate scans must match the thread-per-row kernels exactly.
#[test]
fn block_scans_match_thread_per_row() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for &(bh, t) in &[(3usize, 7usize), (5, 32), (4, 100), (9, 256), (2, 1100)] {
        let mk = |seed: f32| {
            let data: Vec<f32> = (0..bh * t)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 3.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, t], data))
        };
        let f = mk(0.0);
        let dfc = mk(1.7);

        let fast_fc = cumsum_logsig(&gpu, &f).to_host(&gpu);
        let fast_df = revcumsum_dlogsig(&gpu, &dfc, &f).to_host(&gpu);

        // Same inputs through the thread-per-row kernels.
        let (ti, bhi) = (t as i32, bh as i32);
        let mut slow_fc = GTensor::uninit(&gpu, &[bh, t]);
        let func = gpu.kernels.get("cumsum_logsig");
        let mut lb = gpu.stream.launch_builder(&func);
        lb.arg(&f.buf).arg(&mut slow_fc.buf).arg(&ti).arg(&bhi);
        unsafe { lb.launch(elem_cfg(&gpu, bh as u32)) }.expect("slow cumsum");

        let mut slow_df = GTensor::uninit(&gpu, &[bh, t]);
        let func = gpu.kernels.get("revcumsum_dlogsig");
        let mut lb = gpu.stream.launch_builder(&func);
        lb.arg(&dfc.buf)
            .arg(&f.buf)
            .arg(&mut slow_df.buf)
            .arg(&ti)
            .arg(&bhi);
        unsafe { lb.launch(elem_cfg(&gpu, bh as u32)) }.expect("slow revcumsum");

        assert_close(&fast_fc.data, &slow_fc.to_host(&gpu).data);
        assert_close(&fast_df.data, &slow_df.to_host(&gpu).data);
    }
}

/// The batched slice/unslice must agree element-for-element with the per-tensor
/// kernels, including at differing row widths and a ragged final chunk.
///
#[test]
fn slice_batch_matches_per_tensor_slice() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (bh, t) = (6, 20);
    let widths = [4usize, 4, 7, 1, 3];
    let srcs: Vec<GTensor<f32>> = widths
        .iter()
        .enumerate()
        .map(|(k, &w)| {
            let data: Vec<f32> = (0..bh * t * w)
                .map(|i| (i as f32) * 0.25 + k as f32 * 1000.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, t, w], data))
        })
        .collect();
    let refs: Vec<(&GTensor<f32>, usize)> = srcs
        .iter()
        .zip(widths.iter())
        .map(|(x, &w)| (x, w))
        .collect();

    // A chunk that does not divide T, so the last one is ragged.
    for (c0, len) in [(0usize, 7usize), (7, 7), (14, 6)] {
        let batched = slice_t_batch(&gpu, &refs, bh, t, c0, len);
        for (i, x) in srcs.iter().enumerate() {
            let want = slice_t(&gpu, x, c0, len).to_host(&gpu);
            assert_close(&batched[i].to_host(&gpu).data, &want.data);
        }

        let mut got: Vec<GTensor<f32>> = widths
            .iter()
            .map(|&w| GTensor::zeros(&gpu, &[bh, t, w]))
            .collect();
        let mut want: Vec<GTensor<f32>> = widths
            .iter()
            .map(|&w| GTensor::zeros(&gpu, &[bh, t, w]))
            .collect();
        {
            let mut pairs: Vec<(&mut GTensor<f32>, &GTensor<f32>, usize)> = got
                .iter_mut()
                .zip(batched.iter())
                .zip(widths.iter())
                .map(|((d, s), &w)| (d, s, w))
                .collect();
            unslice_t_batch(&gpu, &mut pairs, bh, t, c0, len);
        }
        for (w, b) in want.iter_mut().zip(batched.iter()) {
            unslice_t(&gpu, w, b, c0);
        }
        for (g, w) in got.iter().zip(want.iter()) {
            assert_close(&g.to_host(&gpu).data, &w.to_host(&gpu).data);
        }
    }
}

/// The bf16 GEMM must agree with the fp32 one to bf16's precision, in all three
/// transpose forms — the operand swap and leading dimensions are hand-derived
/// per form, so a wrong `ld` would silently transpose or stride the result.
#[test]
fn gemm_bf16_matches_fp32_all_forms() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gemm_bf16_enabled(&gpu) {
        eprintln!("skipping: bf16 unavailable");
        return;
    }
    let (m, k, n) = (37usize, 53usize, 29usize);
    for form in [MmForm::Nn, MmForm::Nt, MmForm::Tn] {
        let (ad, bd) = match form {
            MmForm::Nn => ([m, k], [k, n]),
            MmForm::Nt => ([m, k], [n, k]),
            MmForm::Tn => ([k, m], [k, n]),
        };
        let a = Tensor::random(&ad, 1.0);
        let b = Tensor::random(&bd, 1.0);
        let (da, db) = (GTensor::from_host(&gpu, &a), GTensor::from_host(&gpu, &b));

        let mut want = GTensor::uninit(&gpu, &[m, n]);
        match form {
            MmForm::Nn => matmul_nn_into(&gpu, &da, &db, &mut want, 0.0),
            MmForm::Nt => matmul_nt_into(&gpu, &da, &db, &mut want, 0.0),
            MmForm::Tn => matmul_tn_into(&gpu, &da, &db, &mut want, 0.0),
        }
        let mut got = GTensor::uninit(&gpu, &[m, n]);
        GemmBf16::new().run(&gpu, form, &da, &db, &mut got, 0.0);

        let (w, g) = (want.to_host(&gpu).data, got.to_host(&gpu).data);
        let scale = w.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let bound = 4e-3 * scale * (k as f32).sqrt();
        for (i, (a, b)) in g.iter().zip(&w).enumerate() {
            assert!(
                (a - b).abs() < bound,
                "form {} elem {i}: bf16 {a} vs fp32 {b} (bound {bound:.2e})",
                match form {
                    MmForm::Nn => "NN",
                    MmForm::Nt => "NT",
                    MmForm::Tn => "TN",
                }
            );
        }
    }
}

/// The staging buffers must be REUSED across calls, not reallocated.
///
/// Pinned by device address: a steady or smaller shape keeps the allocation.
#[test]
fn gemm_bf16_staging_reuses_its_buffers() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gemm_bf16_enabled(&gpu) {
        return;
    }
    use cudarc::driver::DevicePtr;
    let mut g = GemmBf16::new();
    let addr = |g: &GemmBf16| {
        let l = g
            .lhs
            .as_ref()
            .expect("staged")
            .buf
            .device_ptr(&gpu.stream)
            .0;
        let r = g
            .rhs
            .as_ref()
            .expect("staged")
            .buf
            .device_ptr(&gpu.stream)
            .0;
        (l, r)
    };

    let a = GTensor::from_host(&gpu, &Tensor::random(&[64, 32], 1.0));
    let b = GTensor::from_host(&gpu, &Tensor::random(&[32, 16], 1.0));
    let mut c = GTensor::uninit(&gpu, &[64, 16]);
    g.run(&gpu, MmForm::Nn, &a, &b, &mut c, 0.0);
    let first = addr(&g);
    for _ in 0..5 {
        g.run(&gpu, MmForm::Nn, &a, &b, &mut c, 0.0);
        assert_eq!(
            first,
            addr(&g),
            "steady shape must reuse the staging buffers"
        );
    }

    let a2 = GTensor::from_host(&gpu, &Tensor::random(&[32, 32], 1.0));
    let mut c2 = GTensor::uninit(&gpu, &[32, 16]);
    g.run(&gpu, MmForm::Nn, &a2, &b, &mut c2, 0.0);
    assert_eq!(
        first,
        addr(&g),
        "a smaller shape must fit the existing buffers"
    );
}

/// `beta = 1` must accumulate into C rather than overwrite it — the weight
/// gradient form relies on this.
#[test]
fn gemm_bf16_accumulates_with_beta_one() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gemm_bf16_enabled(&gpu) {
        return;
    }
    let (m, k, n) = (8usize, 16usize, 4usize);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let (da, db) = (GTensor::from_host(&gpu, &a), GTensor::from_host(&gpu, &b));

    let mut once = GTensor::zeros(&gpu, &[m, n]);
    GemmBf16::new().run(&gpu, MmForm::Nn, &da, &db, &mut once, 0.0);
    let single = once.to_host(&gpu).data;

    let mut twice = GTensor::zeros(&gpu, &[m, n]);
    let mut g = GemmBf16::new();
    g.run(&gpu, MmForm::Nn, &da, &db, &mut twice, 0.0);
    g.run(&gpu, MmForm::Nn, &da, &db, &mut twice, 1.0);
    let doubled = twice.to_host(&gpu).data;

    for (i, (d, s)) in doubled.iter().zip(&single).enumerate() {
        assert!(
            (d - 2.0 * s).abs() < 1e-4 * s.abs().max(1.0),
            "beta=1 did not accumulate at {i}: {d} vs 2*{s}"
        );
    }
}

/// Tolerance is one bf16 rounding (~8 mantissa bits), not the fp32 path's.
#[test]
fn gemm_bf16_bias_matches_broadcast_plus_beta() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gemm_bf16_enabled(&gpu) {
        return;
    }
    let (m, k, n) = (16usize, 32usize, 8usize);
    let x = Tensor::random(&[m, k], 1.0);
    let w = Tensor::random(&[k, n], 1.0);
    let bias = Tensor::random(&[n], 1.0);
    let (dx, dw) = (GTensor::from_host(&gpu, &x), GTensor::from_host(&gpu, &w));
    let dbias = GTensor::from_host(&gpu, &bias);

    // Reference: seed the bias, accumulate the GEMM onto it in fp32.
    let mut want = GTensor::uninit(&gpu, &[m, n]);
    broadcast_row(&gpu, &mut want, &dbias);
    GemmBf16::new().run(&gpu, MmForm::Nn, &dx, &dw, &mut want, 1.0);
    let want = want.to_host(&gpu).data;

    // Lt: same operands, bias in the epilogue, bf16 output.
    let mut xb = super::super::GTensor::uninit(&gpu, &[m, k]);
    xb.store(&gpu, &dx);
    let mut wb = super::super::GTensor::uninit(&gpu, &[k, n]);
    wb.store(&gpu, &dw);
    let mut bb = super::super::GTensor::uninit(&gpu, &[n]);
    bb.store(&gpu, &dbias);
    let mut got_b = super::super::GTensor::uninit(&gpu, &[m, n]);
    matmul_bf16_bias_into(&gpu, &xb, &wb, &bb, &mut got_b);
    let mut wide = GTensor::uninit(&gpu, &[m, n]);
    got_b.load(&gpu, &mut wide);
    let got = wide.to_host(&gpu).data;

    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 2e-2 * w.abs().max(1.0),
            "Lt bias epilogue differs at {i}: {g} vs {w}"
        );
    }
}

/// `matmul_bf16_lt`'s three epilogues against the unfused path on the same bf16
/// operands: bias seeded then accumulated, a separate residual `C`, and the bias
/// gradient reduced inside the `dW` GEMM.
#[test]
fn matmul_bf16_lt_matches_unfused() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gemm_bf16_enabled(&gpu) {
        return;
    }
    let (m, k, n) = (72usize, 96usize, 40usize);
    let narrow = |t: &Tensor| {
        let d = GTensor::from_host(&gpu, t);
        let mut b = super::super::GTensor::uninit(&gpu, t.dims());
        b.store(&gpu, &d);
        b
    };
    let close = |got: &[f32], want: &[f32], what: &str| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                "{what} differs at {i}: {g} vs {w}"
            );
        }
    };
    let x = Tensor::random_seeded(&[m, k], 1.0, 0xA1);
    let w = Tensor::random_seeded(&[k, n], 1.0, 0xA2);
    let bias = Tensor::random_seeded(&[n], 1.0, 0xA3);
    let resid = Tensor::random_seeded(&[m, n], 1.0, 0xA4);
    let (xb, wb) = (narrow(&x), narrow(&w));
    let dbias = GTensor::from_host(&gpu, &bias);

    let mut want = GTensor::uninit(&gpu, &[m, n]);
    broadcast_row(&gpu, &mut want, &dbias);
    matmul_bf16_into(&gpu, MmForm::Nn, &xb, &wb, &mut want, 1.0);
    let mut got = GTensor::uninit(&gpu, &[m, n]);
    assert!(matmul_bf16_lt(
        &gpu,
        MmForm::Nn,
        &xb,
        &wb,
        None,
        &mut got,
        0.0,
        LtEpilogue::Bias(&dbias)
    ));
    close(&got.to_host(&gpu).data, &want.to_host(&gpu).data, "bias");

    let dresid = GTensor::from_host(&gpu, &resid);
    let want_r: Vec<f32> = want
        .to_host(&gpu)
        .data
        .iter()
        .zip(&resid.data)
        .map(|(a, r)| a + r)
        .collect();
    let mut got_r = GTensor::uninit(&gpu, &[m, n]);
    assert!(matmul_bf16_lt(
        &gpu,
        MmForm::Nn,
        &xb,
        &wb,
        Some(&dresid),
        &mut got_r,
        1.0,
        LtEpilogue::Bias(&dbias)
    ));
    close(&got_r.to_host(&gpu).data, &want_r, "bias + residual");

    // dW += Xᵀ·dY on top of a seeded dW, db = Σ_rows dY (written, not accumulated).
    let dy = Tensor::random_seeded(&[m, n], 1.0, 0xA5);
    let dyb = narrow(&dy);
    let dw0 = Tensor::random_seeded(&[k, n], 1.0, 0xA6);
    let mut want_dw = GTensor::from_host(&gpu, &dw0);
    matmul_bf16_into(&gpu, MmForm::Tn, &xb, &dyb, &mut want_dw, 1.0);
    let mut got_dw = GTensor::from_host(&gpu, &dw0);
    let mut db = GTensor::from_host(&gpu, &Tensor::random_seeded(&[n], 1.0, 0xA7));
    assert!(matmul_bf16_lt(
        &gpu,
        MmForm::Tn,
        &xb,
        &dyb,
        None,
        &mut got_dw,
        1.0,
        LtEpilogue::BgradA(&mut db)
    ));
    close(
        &got_dw.to_host(&gpu).data,
        &want_dw.to_host(&gpu).data,
        "dW",
    );
    let mut dy_wide = GTensor::uninit(&gpu, &[m, n]);
    dyb.load(&gpu, &mut dy_wide);
    let dyh = dy_wide.to_host(&gpu).data;
    let want_db: Vec<f32> = (0..n)
        .map(|j| (0..m).map(|i| dyh[i * n + j]).sum())
        .collect();
    close(&db.to_host(&gpu).data, &want_db, "db");
}

#[test]
fn gemm_nn_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let want = gemm::matmul(&a, &b);
    let got = matmul(
        &gpu,
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

#[test]
fn gemm_nt_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[n, k], 1.0);
    let want = gemm::matmul_nt(&a, &b);
    let got = matmul_nt(
        &gpu,
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

#[test]
fn gemm_tn_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[k, m], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let want = gemm::matmul_tn(&a, &b);
    let got = matmul_tn(
        &gpu,
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

/// Per-batch CPU reference for the three strided-batched GEMM forms, checked
/// against `tensor::gemm` looped over the batch axis.
#[test]
fn matmul_batched_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (batch, m, k, n) = (5, 7, 6, 4);

    // nn: [batch,m,k]·[batch,k,n]
    let a = Tensor::random(&[batch, m, k], 1.0);
    let b = Tensor::random(&[batch, k, n], 1.0);
    let mut want = Tensor::zeros(&[batch, m, n]);
    for g in 0..batch {
        let (ao, bo, co) = (g * m * k, g * k * n, g * m * n);
        gemm::gemm_nn(
            m,
            k,
            n,
            &a.data[ao..ao + m * k],
            &b.data[bo..bo + k * n],
            &mut want.data[co..co + m * n],
            0.0,
        );
    }
    let got = matmul_batched_nn(
        &gpu,
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);

    // nt: [batch,m,k]·[batch,n,k]ᵀ
    let bt = Tensor::random(&[batch, n, k], 1.0);
    let mut want_nt = Tensor::zeros(&[batch, m, n]);
    for g in 0..batch {
        let (ao, bo, co) = (g * m * k, g * n * k, g * m * n);
        gemm::gemm_nt(
            m,
            k,
            n,
            &a.data[ao..ao + m * k],
            &bt.data[bo..bo + n * k],
            &mut want_nt.data[co..co + m * n],
            0.0,
        );
    }
    let got_nt = matmul_batched_nt(
        &gpu,
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &bt),
    );
    assert_close(&got_nt.to_host(&gpu).data, &want_nt.data);

    // tn: [batch,k,m]ᵀ·[batch,k,n]
    let at = Tensor::random(&[batch, k, m], 1.0);
    let bn = Tensor::random(&[batch, k, n], 1.0);
    let mut want_tn = Tensor::zeros(&[batch, m, n]);
    for g in 0..batch {
        let (ao, bo, co) = (g * k * m, g * k * n, g * m * n);
        gemm::gemm_tn(
            m,
            k,
            n,
            &at.data[ao..ao + k * m],
            &bn.data[bo..bo + k * n],
            &mut want_tn.data[co..co + m * n],
            0.0,
        );
    }
    let got_tn = matmul_batched_tn(
        &gpu,
        &GTensor::from_host(&gpu, &at),
        &GTensor::from_host(&gpu, &bn),
    );
    assert_close(&got_tn.to_host(&gpu).data, &want_tn.data);
}

#[test]
fn scale_and_sigmoid_match_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let x = Tensor::random(&[6, 5], 2.0);
    // scale
    let s = 0.37;
    let mut want_scale = x.clone();
    for v in want_scale.data.iter_mut() {
        *v *= s;
    }
    let mut dx = GTensor::from_host(&gpu, &x);
    scale_(&gpu, &mut dx, s);
    assert_close(&dx.to_host(&gpu).data, &want_scale.data);
    // sigmoid (matches the cell's stable_sigmoid)
    let sig = |v: f32| {
        if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        }
    };
    let want_sig: Vec<f32> = x.data.iter().map(|&v| sig(v)).collect();
    let mut dx2 = GTensor::from_host(&gpu, &x);
    sigmoid_(&gpu, &mut dx2);
    assert_close(&dx2.to_host(&gpu).data, &want_sig);
}

#[test]
fn softcap_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use crate::cpu::ops as cpu;
    let cap = 30.0;
    let x = Tensor::random(&[9, 13], 50.0);
    let dy = Tensor::random(&[9, 13], 1.0);
    let y_cpu = cpu::softcap_forward(&x, cap);
    let dx_cpu = cpu::softcap_backward(&dy, &y_cpu, cap);
    let dx = GTensor::from_host(&gpu, &x);
    let y_gpu = softcap_forward(&gpu, &dx, cap);
    let dx_gpu = softcap_backward(&gpu, &GTensor::from_host(&gpu, &dy), &y_gpu, cap);
    assert_close(&y_gpu.to_host(&gpu).data, &y_cpu.data);
    assert_close(&dx_gpu.to_host(&gpu).data, &dx_cpu.data);
}

#[test]
fn linear_bias_helpers_match_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    use crate::cpu::ops as cpu;
    let (b, n) = (7, 5);
    let bias = Tensor::random(&[n], 1.0);
    let dy = Tensor::random(&[b, n], 1.0);
    // broadcast_row
    let mut out_cpu = Tensor::zeros(&[b, n]);
    cpu::broadcast_row(&mut out_cpu, &bias);
    let mut out_gpu = GTensor::zeros(&gpu, &[b, n]);
    broadcast_row(&gpu, &mut out_gpu, &GTensor::from_host(&gpu, &bias));
    assert_close(&out_gpu.to_host(&gpu).data, &out_cpu.data);
    // add_col_sum (start from a nonzero db to check accumulation)
    let mut db_cpu = Tensor::random(&[n], 1.0);
    let mut db_gpu = GTensor::from_host(&gpu, &db_cpu);
    cpu::add_col_sum(&mut db_cpu, &dy);
    add_col_sum(&gpu, &mut db_gpu, &GTensor::from_host(&gpu, &dy), &tc.temps);
    assert_close(&db_gpu.to_host(&gpu).data, &db_cpu.data);
}

/// `add_col_sum` bands its row axis across `blockIdx.y` above a row count, so the
/// shapes that matter are the wide, many-row ones a real layer sees — where the
/// band split is active, including a row count the bands do not divide evenly.
#[test]
fn add_col_sum_matches_cpu_at_layer_shapes() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    use crate::cpu::ops as cpu;
    for (rows, n) in [(512, 768), (2048, 768), (1, 768), (333, 257)] {
        let dy = Tensor::random(&[rows, n], 1.0);
        let mut db_cpu = Tensor::random(&[n], 1.0);
        let mut db_gpu = GTensor::from_host(&gpu, &db_cpu);
        cpu::add_col_sum(&mut db_cpu, &dy);
        add_col_sum(&gpu, &mut db_gpu, &GTensor::from_host(&gpu, &dy), &tc.temps);
        let got = db_gpu.to_host(&gpu).data;
        for (i, (g, w)) in got.iter().zip(&db_cpu.data).enumerate() {
            assert!(
                (g - w).abs() < 1e-3,
                "[{rows}x{n}] col {i}: gpu {g} vs cpu {w}"
            );
        }
    }
}

#[test]
fn embedding_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use crate::cpu::ops as cpu;
    let (vocab, dim) = (11, 6);
    let table = Tensor::random(&[vocab, dim], 1.0);
    let ids = [3usize, 0, 3, 7, 3]; // repeats -> exercises scatter atomics
    let gathered_cpu = cpu::embedding_gather(&table, &ids, dim);
    let gathered_gpu = embedding_gather(&gpu, &GTensor::from_host(&gpu, &table), &ids, dim);
    assert_close(&gathered_gpu.to_host(&gpu).data, &gathered_cpu.data);
    // scatter_add from the gathered grads
    let mut dt_cpu = Tensor::zeros(&[vocab, dim]);
    cpu::embedding_scatter_add(&mut dt_cpu, &ids, &gathered_cpu, dim);
    let mut dt_gpu = GTensor::zeros(&gpu, &[vocab, dim]);
    embedding_scatter_add(&gpu, &mut dt_gpu, &ids, &gathered_gpu, dim);
    assert_close(&dt_gpu.to_host(&gpu).data, &dt_cpu.data);
}

/// The RMSNorm kernels must match the CPU reference at a wide group (forward,
/// backward and `dgamma`), including widths that leave a ragged tail.
#[test]
fn rms_norm_block_kernel_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    use crate::cpu::ops as cpu;
    let eps = 1e-5;
    for &(b, f, group) in &[(7usize, 1024usize, 1024usize), (3, 512, 256), (5, 300, 300)] {
        assert!(group >= 128, "this test must exercise the block kernel");
        let x = Tensor::random(&[b, f], 1.0);
        let gamma = Tensor::random(&[f], 1.0);
        let dy = Tensor::random(&[b, f], 1.0);

        let fwd_cpu = cpu::rms_norm_forward(&x, &gamma, group, eps);
        let mut dg_cpu = Tensor::zeros(&[f]);
        let dx_cpu = cpu::rms_norm_backward(
            &dy,
            &fwd_cpu.x_hat,
            &fwd_cpu.inv_rms,
            &gamma,
            &mut dg_cpu,
            group,
        );

        let gamma_d = GTensor::from_host(&gpu, &gamma);
        let (out_gpu, fwd_gpu) =
            rms_norm_forward(&gpu, &GTensor::from_host(&gpu, &x), &gamma_d, group, eps);
        let mut dg_gpu = GTensor::zeros(&gpu, &[f]);
        let dx_gpu = rms_norm_backward(
            &gpu,
            &GTensor::from_host(&gpu, &dy),
            &fwd_gpu,
            &out_gpu,
            &gamma_d,
            &mut dg_gpu,
            group,
            &tc.temps,
        );

        let what = format!("b={b} f={f} group={group}");
        for (name, got, want) in [
            ("out", out_gpu.to_host(&gpu).data, fwd_cpu.out.data.clone()),
            ("dx", dx_gpu.to_host(&gpu).data, dx_cpu.data.clone()),
            ("dgamma", dg_gpu.to_host(&gpu).data, dg_cpu.data.clone()),
        ] {
            assert_eq!(got.len(), want.len(), "{what}: {name} length");
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() < 1e-4 * scale.max(1.0),
                    "{what}: {name}[{i}] gpu {g} vs cpu {w}"
                );
            }
        }
    }
}

#[test]
fn rms_norm_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    use crate::cpu::ops as cpu;
    let (b, f, group, eps) = (5, 12, 4, 1e-5); // head-wise case: 3 groups/row
    let x = Tensor::random(&[b, f], 1.0);
    let gamma = Tensor::random(&[f], 1.0);
    let dy = Tensor::random(&[b, f], 1.0);
    let fwd_cpu = cpu::rms_norm_forward(&x, &gamma, group, eps);
    let mut dg_cpu = Tensor::zeros(&[f]);
    let dx_cpu = cpu::rms_norm_backward(
        &dy,
        &fwd_cpu.x_hat,
        &fwd_cpu.inv_rms,
        &gamma,
        &mut dg_cpu,
        group,
    );

    let dgamma_t = GTensor::from_host(&gpu, &gamma);
    let (out_gpu, fwd_gpu) =
        rms_norm_forward(&gpu, &GTensor::from_host(&gpu, &x), &dgamma_t, group, eps);
    let mut dg_gpu = GTensor::zeros(&gpu, &[f]);
    let dx_gpu = rms_norm_backward(
        &gpu,
        &GTensor::from_host(&gpu, &dy),
        &fwd_gpu,
        &out_gpu,
        &dgamma_t,
        &mut dg_gpu,
        group,
        &tc.temps,
    );
    assert_close(&out_gpu.to_host(&gpu).data, &fwd_cpu.out.data);
    assert_close(&dx_gpu.to_host(&gpu).data, &dx_cpu.data);
    assert_close(&dg_gpu.to_host(&gpu).data, &dg_cpu.data);
}

#[test]
fn softmax_ce_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use crate::cpu::loss;
    let (b, c) = (6, 9);
    let logits = Tensor::random(&[b, c], 2.0);
    let targets = [0usize, 8, 3, 5, 1, 7];
    let (loss_cpu, d_cpu) = loss::softmax_cross_entropy(&logits, &targets);
    let (loss_gpu, d_gpu) =
        softmax_cross_entropy(&gpu, &GTensor::from_host(&gpu, &logits), &targets);
    assert!(
        (loss_cpu - loss_gpu).abs() < 1e-4,
        "loss {loss_cpu} vs {loss_gpu}"
    );
    assert_close(&d_gpu.to_host(&gpu).data, &d_cpu.data);
}

#[test]
fn adamw_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use crate::cpu::optim::{AdamCfg, AdamState};
    let n = 20;
    let param = Tensor::random(&[n], 1.0);
    let grad = Tensor::random(&[n], 1.0);
    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;

    let mut param_cpu = param.clone();
    let mut st = AdamState::new();
    st.step(&mut param_cpu.data, &grad.data, &cfg, true);

    let mut p_gpu = GTensor::from_host(&gpu, &param);
    let mut m = GTensor::zeros(&gpu, &[n]);
    let mut v = GTensor::zeros(&gpu, &[n]);
    adamw(
        &gpu,
        &mut p_gpu,
        &GTensor::from_host(&gpu, &grad),
        &mut m,
        &mut v,
        &cfg,
        true,
    );
    assert_close(&p_gpu.to_host(&gpu).data, &param_cpu.data);
}

/// The fused head-norm + o-gate pair against the unfused chain (`rms_norm_forward`,
/// `ogate_fwd`, `ogate_bwd`, `rms_norm_backward`) on the same inputs.
#[test]
fn headnorm_ogate_matches_unfused() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gpu.kernels.slab_bf16 {
        return;
    }
    let (rows, heads, dhv) = (96usize, 4usize, 40usize);
    let d = heads * dhv;
    let (stride, o_off) = (4 * d, 3 * d);
    let cache = super::super::temp::TempCache::new(&gpu, 1 << 18, 1 << 10, 1 << 10);
    let narrow = |t: &Tensor| {
        let f = GTensor::from_host(&gpu, t);
        let mut b = super::super::GTensor::<u16>::uninit(&gpu, t.dims());
        b.store(&gpu, &f);
        b
    };
    let ytil = SlabBuf::Bf16(narrow(&Tensor::random_seeded(&[rows, d], 1.0, 0xB1)));
    let xh = SlabBuf::Bf16(narrow(&Tensor::random_seeded(&[rows, stride], 2.0, 0xB2)));
    let g: Vec<f32> = Tensor::random_seeded(&[d], 0.4, 0xB3)
        .data
        .iter()
        .map(|v| 1.0 + v)
        .collect();
    let gamma = GTensor::from_host(&gpu, &Tensor::new(&[d], g));
    let dch = GTensor::from_host(&gpu, &Tensor::random_seeded(&[rows, d], 1.0, 0xB4));

    let mut x = GTensor::uninit(&gpu, &[rows, d]);
    let xw = ytil.as_f32(&gpu, &mut x);
    let mut yhat = GTensor::uninit(&gpu, &[rows, d]);
    let mut fwd = GpuRmsForward {
        inv_rms: GTensor::uninit(&gpu, &[rows * heads]),
    };
    rms_norm_forward_into(
        &gpu,
        xw,
        &gamma,
        dhv,
        crate::gpu::rms_norm::EPS,
        &mut yhat,
        &mut fwd,
    );
    let mut hc_old = SlabBuf::Bf16(super::super::GTensor::uninit(&gpu, &[rows, d]));
    ogate_fwd(&gpu, &xh, &yhat, &mut hc_old, o_off);
    let mut dxh_old = SlabBuf::from_f32(&gpu, GTensor::zeros(&gpu, &[rows, stride]));
    let mut d_yhat = GTensor::uninit(&gpu, &[rows, d]);
    ogate_bwd(&gpu, &dch, &xh, &yhat, &mut dxh_old, &mut d_yhat, o_off);
    let mut dg_old = GTensor::zeros(&gpu, &[d]);
    let mut dyt_old = GTensor::uninit(&gpu, &[rows, d]);
    rms_norm_backward_into(
        &gpu,
        &d_yhat,
        &fwd,
        WideOrSlab::F32(&yhat),
        &gamma,
        &mut dg_old,
        dhv,
        None,
        &mut dyt_old,
        &cache,
    );

    let mut inv = GTensor::uninit(&gpu, &[rows * heads]);
    let mut yhat_new = GTensor::uninit(&gpu, &[rows, d]);
    let mut hc_new = SlabBuf::Bf16(super::super::GTensor::uninit(&gpu, &[rows, d]));
    headnorm_ogate_fwd(
        &gpu,
        &ytil,
        &gamma,
        &xh,
        o_off,
        heads,
        crate::gpu::rms_norm::EPS,
        &mut inv,
        Some(&mut yhat_new),
        &mut hc_new,
    );
    let mut dxh_new = SlabBuf::from_f32(&gpu, GTensor::zeros(&gpu, &[rows, stride]));
    let mut dg_new = GTensor::zeros(&gpu, &[d]);
    let mut dyt_new = GTensor::uninit(&gpu, &[rows, d]);
    let mut dgp = GTensor::uninit(&gpu, &[rows, d]);
    headnorm_ogate_bwd(
        &gpu,
        &dch,
        &xh,
        &ytil,
        &inv,
        &gamma,
        &mut dg_new,
        o_off,
        heads,
        &mut dxh_new,
        &mut dyt_new,
        &mut dgp,
        None,
        &cache,
    );

    let widen_dxh = |s: &SlabBuf| {
        let mut t = GTensor::uninit(&gpu, &[rows, stride]);
        s.as_f32(&gpu, &mut t).to_host(&gpu).data
    };
    let widen = |s: &SlabBuf| {
        let mut t = GTensor::uninit(&gpu, &[rows, d]);
        s.as_f32(&gpu, &mut t).to_host(&gpu).data
    };
    let pairs = [
        (
            "inv_rms",
            fwd.inv_rms.to_host(&gpu).data,
            inv.to_host(&gpu).data,
        ),
        ("yhat", yhat.to_host(&gpu).data, yhat_new.to_host(&gpu).data),
        ("hconcat", widen(&hc_old), widen(&hc_new)),
        (
            "dxh",
            widen_dxh(&dxh_old),
            widen_dxh(&dxh_new),
        ),
        (
            "d_ytil",
            dyt_old.to_host(&gpu).data,
            dyt_new.to_host(&gpu).data,
        ),
        (
            "dgamma",
            dg_old.to_host(&gpu).data,
            dg_new.to_host(&gpu).data,
        ),
    ];
    for (name, old, new) in &pairs {
        let differ = old
            .iter()
            .zip(new)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // Relative to the tensor's scale: an element cancelled to near zero carries
        // the same absolute error as a large one.
        let scale = old.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let (mut worst, mut at) = (0.0f32, 0);
        for (i, (a, b)) in old.iter().zip(new).enumerate() {
            let rel = (a - b).abs() / scale;
            if rel > worst {
                (worst, at) = (rel, i);
            }
        }
        println!(
            "{name:<8} {differ:>5}/{:<5} differ  worst rel {worst:.2e} at {at}: {:.9e} vs {:.9e}  first: {:?} vs {:?}",
            old.len(),
            old[at],
            new[at],
            &old[..3],
            &new[..3]
        );
        assert!(
            worst <= 1e-5,
            "{name}: fused differs from unfused by {worst:e}"
        );
    }
}
