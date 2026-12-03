use super::*;
use crate::cpu::embedding::Embedding as CpuEmb;
use crate::cpu::linear::Linear as CpuLinear;
use crate::cpu::loss;
use crate::cpu::rms_norm::RmsNorm as CpuRms;
use crate::cpu::soft_cap::SoftCap as CpuSoftCap;

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "{what}[{i}]: gpu {g} vs cpu {w}");
    }
}

/// The whole GPU stack must match an identical CPU `cpu` stack for
/// loss → backward → one AdamW step, from the same initial weights.
#[test]
fn flat_stack_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (vocab, dim, hidden, _batch) = (17, 8, 12, 6);
    let cap = 30.0;

    // Shared initial parameters.
    let table = Tensor::random(&[vocab, dim], 0.1);
    let lin1_w = Tensor::xavier(dim, hidden);
    let lin1_b = Tensor::random(&[hidden], 0.1);
    let gamma = Tensor::random(&[hidden], 1.0);
    let head_w = Tensor::xavier(hidden, vocab);
    let head_b = Tensor::random(&[vocab], 0.1);

    let ids: Vec<usize> = vec![3, 1, 4, 1, 5, 9]
        .into_iter()
        .map(|v| v % vocab)
        .collect();
    let targets: Vec<usize> = vec![2, 7, 1, 8, 2, 8]
        .into_iter()
        .map(|v| v % vocab)
        .collect();

    // CPU reference stack (cpu layers), same init
    let mut c_emb = CpuEmb::new(vocab, dim);
    c_emb.table = table.clone();
    let mut c_lin1 = CpuLinear::from_parts(lin1_w.clone(), lin1_b.clone());
    let mut c_rms = CpuRms::new(hidden);
    c_rms.gamma = gamma.clone();
    let mut c_head = CpuLinear::from_parts(head_w.clone(), head_b.clone());
    let mut c_sc = CpuSoftCap::new(cap);

    let e = c_emb.forward(&ids);
    let h = c_lin1.forward(&e);
    let r = c_rms.forward(&h);
    let pre = c_head.forward(&r);
    let clogits = c_sc.forward(&pre);
    let (cpu_loss, dlog) = loss::softmax_cross_entropy(&clogits, &targets);
    let d_pre = c_sc.backward(&dlog);
    let d_r = c_head.backward(&d_pre);
    let d_h = c_rms.backward(&d_r);
    let d_e = c_lin1.backward(&d_h);
    c_emb.backward(&d_e);

    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    c_emb.step(&cfg);
    c_lin1.step(&cfg);
    c_rms.step(&cfg);
    c_head.step_wd(&cfg, false);

    // GPU stack, same init, one train step
    let mut dev = Flat::from_parts(
        &gpu, &table, &lin1_w, &lin1_b, &gamma, &head_w, &head_b, cap,
    );
    let gpu_loss = dev.train_step(&gpu, &ids, &targets, &cfg);

    let loss_tol = if ops::gemm_bf16_enabled(&gpu) {
        5e-3
    } else {
        1e-4
    };
    assert!(
        (cpu_loss - gpu_loss).abs() < loss_tol,
        "loss: cpu {cpu_loss} vs gpu {gpu_loss} (tolerance {loss_tol:.0e})"
    );
    let ptol = if ops::gemm_bf16_enabled(&gpu) {
        2e-3
    } else {
        1e-5
    };
    assert_close(
        &dev.table.to_host(&gpu).data,
        &c_emb.table.data,
        ptol,
        "table",
    );
    assert_close(
        &dev.lin1.w.to_host(&gpu).data,
        &c_lin1.w.data,
        ptol,
        "lin1.w",
    );
    assert_close(
        &dev.gamma.to_host(&gpu).data,
        &c_rms.gamma.data,
        ptol,
        "gamma",
    );
    assert_close(
        &dev.head.w.to_host(&gpu).data,
        &c_head.w.data,
        ptol,
        "head.w",
    );
}
