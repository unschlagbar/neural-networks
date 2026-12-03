use super::*;
use crate::cpu::loss;
use crate::cpu::{
    Embedding, Linear as CpuLinear, MLstmBlock, RmsNorm as CpuRms, SLstmBlock, SoftCap,
};
use crate::gpu::block::Block;
use crate::gpu::{mlstm::MLstm, slstm::SLstm};

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "{what}[{i}]: gpu {g} vs cpu {w}");
    }
}

/// The whole GPU LM — embedding, an sLSTM block **and** an mLSTM block, final
/// norm, capped head, fused CE — must match the identical CPU `cpu` stack for
/// loss → backward → one AdamW step. This is the Phase-D end-to-end check: it
/// exercises every ported kernel composed in the real architecture.
#[test]
fn lm_matches_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (vocab, hidden, up, heads, dqk) = (13, 8, 12, 2, 4);
    let (b, t) = (2, 5);
    let n = b * t;
    let cap = 30.0;

    // shared initial parameters
    let table = Tensor::random(&[vocab, hidden], 0.1);
    let gamma = Tensor::random(&[hidden], 1.0);
    let head_w = Tensor::xavier(hidden, vocab);
    let head_b = Tensor::random(&[vocab], 0.1);

    let mut c_emb = Embedding::new(vocab, hidden);
    c_emb.table = table.clone();
    let mut c_blk1 = SLstmBlock::new_slstm(hidden, up);
    let mut c_blk2 = MLstmBlock::new_mlstm(hidden, up, heads, dqk);
    // Non-trivial mLSTM gate weights (cpu::MLstm::new zero-inits wi/wf).
    c_blk2.cell.wi = Tensor::random(&[hidden, heads], 0.3);
    c_blk2.cell.wf = Tensor::random(&[hidden, heads], 0.3);
    let mut c_norm = CpuRms::new(hidden);
    c_norm.gamma = gamma.clone();
    let mut c_head = CpuLinear::from_parts(head_w.clone(), head_b.clone());
    let mut c_cap = SoftCap::new(cap);

    let ids: Vec<usize> = (0..n).map(|i| (i * 5 + 1) % vocab).collect();
    let targets: Vec<usize> = (0..n).map(|i| (i * 3 + 2) % vocab).collect();

    let blocks: Vec<Box<dyn BlockLike>> = vec![
        Box::new(Block::<SLstm>::from_cpu(&gpu, &c_blk1)),
        Box::new(Block::<MLstm>::from_cpu(&gpu, &c_blk2)),
    ];
    let mut dev = Lm::from_parts(&gpu, &table, blocks, &gamma, &head_w, &head_b, cap);

    // CPU reference: forward → loss → backward → step
    let e = c_emb.forward(&ids); // [N, H]
    let h1 = c_blk1.forward(&e.reshape(&[b, t, hidden]));
    let h2 = c_blk2.forward(&h1);
    let nrm = c_norm.forward(&h2.reshape(&[n, hidden]));
    let pre = c_head.forward(&nrm);
    let clogits = c_cap.forward(&pre);
    let (cpu_loss, dlog) = loss::softmax_cross_entropy(&clogits, &targets);

    let d_pre = c_cap.backward(&dlog);
    let d_nrm = c_head.backward(&d_pre);
    let d_flat = c_norm.backward(&d_nrm);
    let d_h1 = c_blk2.backward(&d_flat.reshape(&[b, t, hidden]));
    let d_e = c_blk1.backward(&d_h1);
    c_emb.backward(&d_e.reshape(&[n, hidden]));

    let mut cfg = AdamCfg::new(1e-3, 0.01);
    cfg.t = 1;
    c_emb.step(&cfg);
    c_blk1.step(&cfg);
    c_blk2.step(&cfg);
    c_norm.step(&cfg);
    c_head.step_wd(&cfg, false);

    // GPU: same init, one train step
    let gpu_loss = dev.train_step(&gpu, &ids, &targets, b, t, &cfg);

    let bf = ops::gemm_bf16_enabled(&gpu);
    let ltol = if bf { 5e-3 } else { 1e-3 };
    let ptol = if bf { 2e-2 } else { 3e-3 };
    assert!(
        (cpu_loss - gpu_loss).abs() < ltol,
        "loss: cpu {cpu_loss} vs gpu {gpu_loss} (tolerance {ltol:.0e})"
    );
    assert_close(
        &dev.table.to_host(&gpu).data,
        &c_emb.table.data,
        ptol,
        "table",
    );
    assert_close(
        &dev.norm.gamma.to_host(&gpu).data,
        &c_norm.gamma.data,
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
