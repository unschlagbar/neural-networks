//! Elementwise, embedding, norm, loss and optimizer kernels against the CPU.

use super::*;
use crate::gpu::GTensor;
use crate::tensor::Tensor;

#[test]
fn scale_and_sigmoid_match_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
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
    gpu.elem().scale_(&mut dx, s);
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
    gpu.elem().sigmoid_(&mut dx2);
    assert_close(&dx2.to_host(&gpu).data, &want_sig);
}

#[test]
fn softcap_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cap = 30.0;
    let x = Tensor::random(&[9, 13], 50.0);
    let dy = Tensor::random(&[9, 13], 1.0);
    let y_cpu = x.softcap(cap);
    let dx_cpu = dy.softcap_backward(&y_cpu, cap);
    let dx = GTensor::from_host(&gpu, &x);
    let y_gpu = gpu.elem().softcap(&dx, cap);
    let dx_gpu = gpu.elem().softcap_bwd(&GTensor::from_host(&gpu, &dy), &y_gpu, cap);
    assert_close(&y_gpu.to_host(&gpu).data, &y_cpu.data);
    assert_close(&dx_gpu.to_host(&gpu).data, &dx_cpu.data);
}

#[test]
fn linear_bias_helpers_match_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, n) = (7, 5);
    let bias = Tensor::random(&[n], 1.0);
    let dy = Tensor::random(&[b, n], 1.0);
    // broadcast_row
    let mut out_cpu = Tensor::zeros(&[b, n]);
    out_cpu.broadcast_row(&bias);
    let mut out_gpu = GTensor::zeros(&gpu, &[b, n]);
    gpu.reduce()
        .broadcast_row(&mut out_gpu, &GTensor::from_host(&gpu, &bias));
    assert_close(&out_gpu.to_host(&gpu).data, &out_cpu.data);
    // add_col_sum (start from a nonzero db to check accumulation)
    let mut db_cpu = Tensor::random(&[n], 1.0);
    let mut db_gpu = GTensor::from_host(&gpu, &db_cpu);
    db_cpu.add_col_sum(&dy);
    gpu.reduce()
        .add_col_sum(&mut db_gpu, &GTensor::from_host(&gpu, &dy), &tc.temps);
    assert_close(&db_gpu.to_host(&gpu).data, &db_cpu.data);
}

/// `Reduce::add_col_sum` bands its row axis across `blockIdx.y` above a row count, so the
/// shapes that matter are the wide, many-row ones a real layer sees — where the
/// band split is active, including a row count the bands do not divide evenly.
#[test]
fn add_col_sum_matches_cpu_at_layer_shapes() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    for (rows, n) in [(512, 768), (2048, 768), (1, 768), (333, 257)] {
        let dy = Tensor::random(&[rows, n], 1.0);
        let mut db_cpu = Tensor::random(&[n], 1.0);
        let mut db_gpu = GTensor::from_host(&gpu, &db_cpu);
        db_cpu.add_col_sum(&dy);
        gpu.reduce()
            .add_col_sum(&mut db_gpu, &GTensor::from_host(&gpu, &dy), &tc.temps);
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (vocab, dim) = (11, 6);
    let table = Tensor::random(&[vocab, dim], 1.0);
    let ids = [3usize, 0, 3, 7, 3]; // repeats -> exercises scatter atomics
    let gathered_cpu = table.embedding_gather(&ids, dim);
    let gathered_gpu = gpu.embedding().gather(&GTensor::from_host(&gpu, &table), &ids, dim);
    assert_close(&gathered_gpu.to_host(&gpu).data, &gathered_cpu.data);
    // scatter_add from the gathered grads
    let mut dt_cpu = Tensor::zeros(&[vocab, dim]);
    dt_cpu.embedding_scatter_add(&ids, &gathered_cpu, dim);
    let mut dt_gpu = GTensor::zeros(&gpu, &[vocab, dim]);
    gpu.embedding().scatter_add(&mut dt_gpu, &ids, &gathered_gpu, dim);
    assert_close(&dt_gpu.to_host(&gpu).data, &dt_cpu.data);
}

/// The RMSNorm kernels must match the CPU reference at a wide group (forward,
/// backward and `dgamma`), including widths that leave a ragged tail.
#[test]
fn rms_norm_block_kernel_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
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

        let fwd_cpu = cpu::GroupRms {
            gamma: &gamma,
            group: group,
        }
        .forward(&x, eps);
        let mut dg_cpu = Tensor::zeros(&[f]);
        let dx_cpu = cpu::GroupRms {
            gamma: &gamma,
            group: group,
        }
        .backward(&dy, &fwd_cpu.x_hat, &fwd_cpu.inv_rms, &mut dg_cpu);

        let gamma_d = GTensor::from_host(&gpu, &gamma);
        let (out_gpu, fwd_gpu) =
            gpu.rms().forward(&GTensor::from_host(&gpu, &x), &gamma_d, group, eps);
        let mut dg_gpu = GTensor::zeros(&gpu, &[f]);
        let dx_gpu = gpu.rms().backward(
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    use crate::cpu::ops as cpu;
    let (b, f, group, eps) = (5, 12, 4, 1e-5); // head-wise case: 3 groups/row
    let x = Tensor::random(&[b, f], 1.0);
    let gamma = Tensor::random(&[f], 1.0);
    let dy = Tensor::random(&[b, f], 1.0);
    let fwd_cpu = cpu::GroupRms {
        gamma: &gamma,
        group: group,
    }
    .forward(&x, eps);
    let mut dg_cpu = Tensor::zeros(&[f]);
    let dx_cpu = cpu::GroupRms {
        gamma: &gamma,
        group: group,
    }
    .backward(&dy, &fwd_cpu.x_hat, &fwd_cpu.inv_rms, &mut dg_cpu);

    let dgamma_t = GTensor::from_host(&gpu, &gamma);
    let (out_gpu, fwd_gpu) =
        gpu.rms().forward(&GTensor::from_host(&gpu, &x), &dgamma_t, group, eps);
    let mut dg_gpu = GTensor::zeros(&gpu, &[f]);
    let dx_gpu = gpu.rms().backward(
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
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let (b, c) = (6, 9);
    let logits = Tensor::random(&[b, c], 2.0);
    let targets = [0usize, 8, 3, 5, 1, 7];
    let (loss_cpu, d_cpu) = logits.softmax_cross_entropy(&targets);
    let (loss_gpu, d_gpu) =
        gpu.ce().softmax_ce(&GTensor::from_host(&gpu, &logits), &targets);
    assert!(
        (loss_cpu - loss_gpu).abs() < 1e-4,
        "loss {loss_cpu} vs {loss_gpu}"
    );
    assert_close(&d_gpu.to_host(&gpu).data, &d_cpu.data);
}

#[test]
fn adamw_matches_cpu() {
    let Some(gpu) = crate::gpu::test_gpu() else {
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
    gpu.adamw().step(
        &mut p_gpu,
        &GTensor::from_host(&gpu, &grad),
        &mut m,
        &mut v,
        &cfg,
        true,
    );
    assert_close(&p_gpu.to_host(&gpu).data, &param_cpu.data);
}
