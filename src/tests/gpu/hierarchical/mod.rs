mod carry;
mod chunking;
mod distill;
mod eval;
mod packed;
mod train;

use super::*;
use crate::checkpoint::BlockKind;
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::ParamSlot;

/// The stage split must be a partition of the model, in the order the flat
/// enumeration reports. A slot that lands in two stages is stepped twice a step;
/// one that lands in none is never stepped at all and never has its gradient
/// cleared — and neither shows up as anything but slightly wrong training.
#[test]
fn the_stage_split_partitions_the_model() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let cfg = ModelCfg {
        vocab: 9,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 8,
        cap: 30.0,
    };
    let mut model = Hierarchical::new(&gpu, cfg);

    let lens =
        |slots: Vec<ParamSlot<'_>>| -> Vec<usize> { slots.iter().map(|s| s.param.len()).collect() };
    let StageSlots {
        encoder,
        backbone,
        decoder,
    } = model.param_slots_by_stage();
    let (enc, bb, dec) = (lens(encoder), lens(backbone), lens(decoder));
    for (name, stage) in [("encoder", &enc), ("backbone", &bb), ("decoder", &dec)] {
        assert!(!stage.is_empty(), "{name} owns no parameters");
    }

    let split: Vec<usize> = enc.iter().chain(&bb).chain(&dec).copied().collect();
    assert_eq!(split, lens(model.param_slots()));
}

/// A stage takes its own rate and decay off the schedule and nothing else: the
/// moments' betas and the step count bias correction reads are shared, so the
/// three stages stay on one curve.
#[test]
fn for_stage_changes_the_rate_and_the_decay_only() {
    let mut base = AdamCfg::new(1e-4, 0.03);
    base.t = 7;
    let scaled = base.for_stage(4.0, 0.01);
    assert_eq!(scaled.lr, 4e-4);
    assert_eq!(scaled.weight_decay, 0.01);
    assert_eq!(scaled.beta1, base.beta1);
    assert_eq!(scaled.beta2, base.beta2);
    assert_eq!(scaled.eps, base.eps);
    assert_eq!(scaled.clip, base.clip);
    assert_eq!(scaled.t, base.t);
}

/// `for_batch` keeps `β₂`'s window fixed in windows: the tuned batch keeps
/// `BETA2_BASE`, twice the batch squares it, and nothing else moves.
#[test]
fn for_batch_rescales_beta2_only() {
    use crate::config::{BETA2_BASE, BETA2_BASE_BATCH};
    let base = AdamCfg::new(1e-4, 0.03);
    assert_eq!(base.for_batch(BETA2_BASE_BATCH).beta2, BETA2_BASE);
    let doubled = base.for_batch(2 * BETA2_BASE_BATCH);
    assert!((doubled.beta2 - BETA2_BASE * BETA2_BASE).abs() < 1e-6);
    assert_eq!((doubled.lr, doubled.beta1, doubled.weight_decay), (base.lr, base.beta1, base.weight_decay));
}

/// The standard layout, or with `kron` every mLSTM swapped for a KronLSTM of the
/// same heads.
fn layout_of(cfg: &ModelCfg, kron: bool) -> Layout {
    let mut layout = Layout::standard(cfg);
    if kron {
        for b in layout
            .encoder
            .iter_mut()
            .chain(&mut layout.backbone)
            .chain(&mut layout.decoder)
        {
            if let BlockKind::MLstm { heads, .. } = *b {
                *b = BlockKind::KronLstm { heads };
            }
        }
    }
    layout
}
