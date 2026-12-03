use super::*;

fn seg(start: usize, end: usize) -> Segment {
    Segment { start, end }
}

#[test]
fn stem_reads_the_frames_ending_at_each_stride() {
    // stack 3, stride 2, 6 input frames → 3 outputs reading rows ending at 1, 3, 5.
    let ids = StemLayout {
        stack: 3,
        stride: 2,
    }
    .ids(2, 6, 99);
    assert_eq!(ids.len(), 2 * 3 * 3);
    assert_eq!(&ids[..9], &[99, 0, 1, 1, 2, 3, 3, 4, 5]);
    assert_eq!(&ids[9..12], &[99, 6, 7]);
}

#[test]
fn words_become_disjoint_segments() {
    let f = ENC_FRAME_S;
    let words = [
        (0.0, 2.5 * f),       // frame 2 reaches past the end: frames 0..=1
        (2.6 * f, 2.9 * f),   // shorter than a frame: just its first, frame 2
        (6.0 * f, 8.0 * f),   // ends exactly on a border: frames 6..=7
        (50.0 * f, 60.0 * f), // past the end
    ];
    let segs = WordSegments::from_word_times(&words, 10);
    assert_eq!(segs.0, vec![seg(0, 2), seg(2, 3), seg(6, 8)]);
    let timing = segs.timing();
    assert!(
        (timing[5] - 3f32.ln_1p()).abs() < 1e-6,
        "pause before the third word"
    );
}

#[test]
fn segment_rows_stop_at_the_word_end_and_pad() {
    let utts = vec![
        WordSegments(vec![seg(0, 2), seg(2, 5)]),
        WordSegments(vec![seg(1, 3)]),
    ];
    // utt 1's frames start at 6; row 12 is the pad.
    let rows = SegmentRows::new(&utts, 6, 8, true);
    assert_eq!(rows.steps, 4);
    assert_eq!(rows.ids, vec![0, 1, 12, 12, 2, 3, 4, 12, 7, 8, 12, 12]);
    assert_eq!(rows.last, vec![2, 7, 10]);

    let rows = SegmentRows::new(&utts, 6, 2, false);
    assert_eq!(rows.steps, 2);
    assert_eq!(
        rows.ids,
        vec![0, 1, 3, 4, 7, 8],
        "the last two frames of a long word"
    );
    assert_eq!(rows.last, vec![1, 3, 5]);
}

#[test]
fn boundary_targets_are_delayed_and_soft() {
    let bt = BoundaryTargets::new(&WordSegments(vec![seg(0, 4)]), 8, 2, 1); // ends at 3
    let at = |t: usize, d: usize| bt.targets[t * 3 + d];
    assert_eq!(at(3, 0), 1.0);
    assert_eq!(at(5, 2), 1.0);
    assert_eq!(at(4, 0), 0.5);
    assert_eq!(at(6, 2), 0.5);
    assert_eq!(at(7, 2), 0.0);
    assert_eq!(bt.weights[3 + 2], 0.0, "frame 1 − 2 precedes the utterance");
}

#[test]
fn bce_gradient_matches_finite_differences() {
    let z = [0.3, -1.2, 2.0, 0.0];
    let targets = BoundaryTargets {
        targets: vec![1.0, 0.0, 0.5, 1.0],
        weights: vec![1.0, 1.0, 1.0, 0.0],
    };
    let bce = Bce { pos_weight: 3.0 };
    let (_, g) = bce.loss_and_grad(&z, &targets);
    for i in 0..3 {
        let (mut zp, mut zm) = (z, z);
        zp[i] += 1e-3;
        zm[i] -= 1e-3;
        let fd = (bce.loss_and_grad(&zp, &targets).0 - bce.loss_and_grad(&zm, &targets).0) / 2e-3;
        assert!((fd - g[i]).abs() < 1e-3, "logit {i}: fd {fd} vs {}", g[i]);
    }
    assert_eq!(g[3], 0.0);
}

#[test]
fn count_aligner_places_exactly_the_given_number_of_ends() {
    let aligner = CountAligner {
        delay: 0,
        from_col: 0,
        off_peak: 0.0,
    };
    let scores = [-5.0, 3.0, -1.0, -4.0, 2.0, 1.5, -6.0];
    assert_eq!(aligner.align(&scores, 2), Some(vec![1, 4]));
    // A third word takes the best remaining frame after the second.
    assert_eq!(aligner.align(&scores, 3), Some(vec![1, 4, 5]));
    // Order is kept even where a later frame scores higher.
    assert_eq!(
        aligner.align(&[1.0, -9.0, -9.0, 5.0], 4),
        Some(vec![0, 1, 2, 3])
    );
    assert_eq!(aligner.align(&scores, 8), None);
}

#[test]
fn peak_decoder_takes_one_end_per_cluster() {
    let dec = PeakDecoder {
        delay: 0,
        threshold: 0.5,
        radius: 1,
    };
    // A soft cluster around frame 2, a lone end at 6, a sub-threshold peak at 8.
    let logits = [-5.0, 1.0, 2.0, 1.0, -5.0, -5.0, 3.0, -5.0, -0.5, -5.0];
    assert_eq!(dec.decide(&logits, 10), vec![2, 6]);
}

#[test]
fn duration_prior_spaces_ends_by_word_length() {
    let aligner = CountAligner {
        delay: 0,
        from_col: 0,
        off_peak: 0.0,
    };
    let prior = DurationPrior {
        sigma: 0.5,
        weight: 1.0,
        max_frames: 20,
    };
    let ends = aligner
        .align_durations(&[0.0; 12], &[2, 2, 6], prior, 1.0)
        .unwrap();
    assert_eq!([ends[1] - ends[0], ends[2] - ends[1]], [2, 6]);
}

#[test]
fn end_scores_average_the_delayed_columns() {
    // delay 1: frame e is read at (e, 0) and (e + 1, 1).
    let logits = [1.0, 0.0, 3.0, 5.0, 7.0, 9.0];
    let all = CountAligner {
        delay: 1,
        from_col: 0,
        off_peak: 0.0,
    }
    .end_scores(&logits, 3);
    assert_eq!(all, vec![3.0, 6.0, 7.0]);
    let latest = CountAligner {
        delay: 1,
        from_col: 1,
        off_peak: 0.0,
    }
    .end_scores(&logits, 3);
    assert_eq!(latest, vec![5.0, 9.0, 7.0]);
}

#[test]
fn count_loss_matches_targets_and_its_gradient() {
    let segs = WordSegments::from_ends(&[5, 14, 30]);
    let (n, delay, tol) = (40, 2, 1);
    let bt = BoundaryTargets::new(&segs, n, delay, tol);
    let count = CountLoss {
        tolerance: tol,
        weight: 1.0,
    };
    let cols = delay + 1;
    let mass: f32 = (0..n).map(|t| bt.targets[t * cols]).sum();
    assert!(
        (mass - 3.0 * count.per_word()).abs() < 1e-5,
        "targets carry {mass}"
    );

    let logits: Vec<f32> = (0..n * cols)
        .map(|i| ((i * 37) % 11) as f32 * 0.3 - 2.0)
        .collect();
    let mut grad = vec![0.0; logits.len()];
    let rel = count.add(&logits, cols, n, 3, 1.0, &mut grad);
    let loss = |l: &[f32]| {
        count
            .add(l, cols, n, 3, 0.0, &mut vec![0.0; l.len()])
            .powi(2)
    };
    let (i, h) = (7 * cols, 1e-3);
    let mut up = logits.clone();
    up[i] += h;
    let mut down = logits.clone();
    down[i] -= h;
    let fd = (loss(&up) - loss(&down)) / (2.0 * h);
    assert!(
        (fd - grad[i]).abs() < 1e-2 * fd.abs().max(1e-3),
        "fd {fd} vs {}",
        grad[i]
    );
    assert!(rel != 0.0);
    assert_eq!(grad[7 * cols + 1], 0.0, "only column 0");
}
