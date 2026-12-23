//! The GEMM paths against each other and the CPU.

use super::*;
use crate::gpu::GTensor;
use crate::tensor::{Tensor, gemm::Gemm};

/// The bf16 GEMM must agree with the fp32 one to bf16's precision, in all three
/// transpose forms — the operand swap and leading dimensions are hand-derived
/// per form, so a wrong `ld` would silently transpose or stride the result.
#[test]
fn gemm_bf16_matches_fp32_all_forms() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    if !gpu.matmul().bf16_enabled() {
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
            MmForm::Nn => gpu.matmul().nn_into(&da, &db, &mut want, 0.0),
            MmForm::Nt => gpu.matmul().nt_into(&da, &db, &mut want, 0.0),
            MmForm::Tn => gpu.matmul().tn_into(&da, &db, &mut want, 0.0),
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    if !gpu.matmul().bf16_enabled() {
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    if !gpu.matmul().bf16_enabled() {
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    if !gpu.matmul().bf16_enabled() {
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
    gpu.reduce().broadcast_row(&mut want, &dbias);
    GemmBf16::new().run(&gpu, MmForm::Nn, &dx, &dw, &mut want, 1.0);
    let want = want.to_host(&gpu).data;

    // Lt: same operands, bias in the epilogue, bf16 output.
    let mut xb = super::GTensor::uninit(&gpu, &[m, k]);
    xb.store(&gpu, &dx);
    let mut wb = super::GTensor::uninit(&gpu, &[k, n]);
    wb.store(&gpu, &dw);
    let mut bb = super::GTensor::uninit(&gpu, &[n]);
    bb.store(&gpu, &dbias);
    let mut got_b = super::GTensor::uninit(&gpu, &[m, n]);
    gpu.matmul().bf16_bias_into(&xb, &wb, &bb, &mut got_b);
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

/// `Matmul::bf16_lt`'s three epilogues against the unfused path on the same bf16
/// operands: bias seeded then accumulated, a separate residual `C`, and the bias
/// gradient reduced inside the `dW` GEMM.
#[test]
fn matmul_bf16_lt_matches_unfused() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    if !gpu.matmul().bf16_enabled() {
        return;
    }
    let (m, k, n) = (72usize, 96usize, 40usize);
    let narrow = |t: &Tensor| {
        let d = GTensor::from_host(&gpu, t);
        let mut b = super::GTensor::uninit(&gpu, t.dims());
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
    gpu.reduce().broadcast_row(&mut want, &dbias);
    gpu.matmul().bf16_into(MmForm::Nn, &xb, &wb, &mut want, 1.0);
    let mut got = GTensor::uninit(&gpu, &[m, n]);
    assert!(gpu.matmul().bf16_lt(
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
    assert!(gpu.matmul().bf16_lt(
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
    gpu.matmul()
        .bf16_into(MmForm::Tn, &xb, &dyb, &mut want_dw, 1.0);
    let mut got_dw = GTensor::from_host(&gpu, &dw0);
    let mut db = GTensor::from_host(&gpu, &Tensor::random_seeded(&[n], 1.0, 0xA7));
    assert!(gpu.matmul().bf16_lt(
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let want = a.matmul(&b);
    let got = gpu.matmul().nn(
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

#[test]
fn gemm_nt_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[n, k], 1.0);
    let want = a.matmul_nt(&b);
    let got = gpu.matmul().nt(
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

#[test]
fn gemm_tn_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (m, k, n) = (17, 23, 11);
    let a = Tensor::random(&[k, m], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let want = a.matmul_tn(&b);
    let got = gpu.matmul().tn(
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);
}

/// Per-batch CPU reference for the three strided-batched GEMM forms, checked
/// against `tensor::gemm` looped over the batch axis.
#[test]
fn matmul_batched_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (batch, m, k, n) = (5, 7, 6, 4);

    // nn: [batch,m,k]·[batch,k,n]
    let a = Tensor::random(&[batch, m, k], 1.0);
    let b = Tensor::random(&[batch, k, n], 1.0);
    let mut want = Tensor::zeros(&[batch, m, n]);
    for g in 0..batch {
        let (ao, bo, co) = (g * m * k, g * k * n, g * m * n);
        Gemm::new(m, k, n).nn(
            &a.data[ao..ao + m * k],
            &b.data[bo..bo + k * n],
            &mut want.data[co..co + m * n],
            0.0,
        );
    }
    let got = gpu.matmul().batched_nn(
        &GTensor::from_host(&gpu, &a),
        &GTensor::from_host(&gpu, &b),
    );
    assert_close(&got.to_host(&gpu).data, &want.data);

    // nt: [batch,m,k]·[batch,n,k]ᵀ
    let bt = Tensor::random(&[batch, n, k], 1.0);
    let mut want_nt = Tensor::zeros(&[batch, m, n]);
    for g in 0..batch {
        let (ao, bo, co) = (g * m * k, g * n * k, g * m * n);
        Gemm::new(m, k, n).nt(
            &a.data[ao..ao + m * k],
            &bt.data[bo..bo + n * k],
            &mut want_nt.data[co..co + m * n],
            0.0,
        );
    }
    let got_nt = gpu.matmul().batched_nt(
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
        Gemm::new(m, k, n).tn(
            &at.data[ao..ao + k * m],
            &bn.data[bo..bo + k * n],
            &mut want_tn.data[co..co + m * n],
            0.0,
        );
    }
    let got_tn = gpu.matmul().batched_tn(
        &GTensor::from_host(&gpu, &at),
        &GTensor::from_host(&gpu, &bn),
    );
    assert_close(&got_tn.to_host(&gpu).data, &want_tn.data);
}
