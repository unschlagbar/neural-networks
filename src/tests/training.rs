use super::*;

/// A uniform distribution over 256 byte values costs exactly 8 bits per row.
/// With one `[W]` row per word those rows are extra cost spread over the same
/// bytes, so bpb must come out ABOVE 8 — the row mean alone would say 8.
#[test]
fn bpb_charges_marker_rows_against_bytes() {
    let mut s = TrainingState::new();
    let ln256 = 256f32.ln();
    // 4 words x 4 bytes = 16 bytes, 20 rows (4 markers).
    s.log_bpb(ln256, 20, 16, 4);
    let (bpb, word) = s.take_bpb().expect("accumulated");
    assert!((bpb - 8.0 * 20.0 / 16.0).abs() < 1e-4, "got {bpb}");
    // 20 rows of ln 256 nats over 4 words, the markers included.
    assert!((word - ln256 * 5.0).abs() < 1e-3, "got {word}");
    assert!(s.take_bpb().is_none(), "take must reset the accumulator");
}

/// Windows are weighted by their byte count, not averaged as per-window means.
#[test]
fn bpb_is_byte_weighted_across_windows() {
    let ln2 = std::f32::consts::LN_2;
    let mut s = TrainingState::new();
    s.log_bpb(ln2, 10, 10, 2); // 1 bpb over 10 bytes
    s.log_bpb(3.0 * ln2, 90, 90, 3); // 3 bpb over 90 bytes
    let (bpb, word) = s.take_bpb().expect("accumulated");
    // Pooled over the 5 words: (10 + 270) ln 2 / 5, not a mean of window means.
    assert!((word - 56.0 * ln2).abs() < 1e-4, "got {word}");
    // Byte-weighted: (10*1 + 90*3)/100 = 2.8, not the naive mean of 2.
    assert!((bpb - 2.8).abs() < 1e-4, "got {bpb}");
}

/// A window with no decoded bytes must not poison the average.
#[test]
fn bpb_ignores_empty_and_nonfinite_windows() {
    let mut s = TrainingState::new();
    s.log_bpb(1.0, 0, 0, 0);
    assert!(s.take_bpb().is_none());
    s.log_bpb(f32::NAN, 5, 5, 1);
    assert!(s.take_bpb().is_none());
}

/// The cosine decay starts at `lr` when the warmup ends, only falls, and lands
/// exactly on `decay_floor · lr` at `decay_end`.
#[test]
fn cosine_decay_ends_on_its_floor() {
    let mut s = TrainingState::new();
    s.lr = 1e-3;
    s.batch_size = 8;
    s.schedule.warmup_windows = 200;
    s.schedule.decay_end = 1000;
    s.schedule.decay_floor = 0.1;
    let mut lrs = Vec::new();
    for _ in 0..1000 {
        if let Some(lr) = s.step(0.0) {
            lrs.push((s.step, lr));
        }
    }
    let at = |w: usize| lrs.iter().find(|&&(s, _)| s == w).expect("a step there").1;
    assert!((at(200) - 1e-3).abs() < 1e-9, "warmup end: {}", at(200));
    let (last, lr) = *lrs.last().expect("steps ran");
    assert_eq!(last, 1000);
    assert!((lr - 1e-4).abs() < 1e-9, "final lr {lr}");
    let after: Vec<f32> = lrs.iter().filter(|&&(s, _)| s >= 200).map(|&(_, l)| l).collect();
    assert!(after.windows(2).all(|w| w[1] <= w[0]), "decay must not rise");
}
