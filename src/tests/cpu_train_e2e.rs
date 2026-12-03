use super::loss::softmax_cross_entropy;
use super::{AdamCfg, Embedding, Linear, SLstmBlock};
use crate::tensor::Tensor;

/// End-to-end: a real flat model — Embedding → sLSTM residual block →
/// Linear head — trained with AdamW on a next-token task, must drive the
/// loss down. Exercises the whole cpu stack (embedding gather, the block's
/// two residuals + recurrent cell + SwiGLU, fused CE, AdamW step) wired
/// together, with gradients flowing through every layer.
#[test]
fn flat_model_trains_with_adamw() {
    let (vocab, hidden, up) = (12usize, 32usize, 48usize);
    let (b, t) = (8usize, 16usize);
    let n = b * t;

    let mut emb = Embedding::new(vocab, hidden);
    let mut block = SLstmBlock::new_slstm(hidden, up);
    let mut head = Linear::new(hidden, vocab);

    let mut ids = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    for seq in 0..b {
        let mut cur = seq % vocab;
        for _ in 0..t {
            ids.push(cur);
            let next = (cur + 1) % vocab;
            targets.push(next);
            cur = next;
        }
    }

    let forward = |emb: &mut Embedding, block: &mut SLstmBlock, head: &mut Linear| -> Tensor {
        let e = emb.forward(&ids); // [N, H]
        let h = block.forward(&e.reshape(&[b, t, hidden])); // [B, T, H]
        head.forward(&h.reshape(&[n, hidden])) // [N, vocab]
    };

    let mut cfg = AdamCfg::new(5e-3, 0.0);
    let first = softmax_cross_entropy(&forward(&mut emb, &mut block, &mut head), &targets).0;

    for _ in 0..300 {
        let logits = forward(&mut emb, &mut block, &mut head);
        let (_loss, dlogits) = softmax_cross_entropy(&logits, &targets);
        let dh = head.backward(&dlogits); // [N, H]
        let de = block.backward(&dh.reshape(&[b, t, hidden])); // [B, T, H]
        emb.backward(&de.reshape(&[n, hidden]));

        cfg.t += 1;
        emb.step(&cfg);
        block.step(&cfg);
        head.step(&cfg);
    }

    let last = softmax_cross_entropy(&forward(&mut emb, &mut block, &mut head), &targets).0;
    assert!(
        last < first * 0.3,
        "loss did not fall enough: {first} -> {last}"
    );
    assert!(last < 0.3, "final loss too high: {last}");
}
