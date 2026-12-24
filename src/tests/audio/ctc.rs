use super::*;

#[test]
fn alphabet_round_trips() {
    let ids = CtcAlphabet::encode("I'm well").unwrap();
    assert_eq!(CtcAlphabet::decode(&ids), "i'm well");
    assert_eq!(CtcAlphabet::word_ends(&ids), vec![2, 7]);
    assert_eq!(CtcAlphabet::encode("$5"), None);
    let ids = CtcAlphabet::encode("Grüsse Ärger öl").unwrap();
    assert_eq!(CtcAlphabet::decode(&ids), "grüsse ärger öl");
    assert!(ids.iter().all(|&i| (i as usize) < CtcAlphabet::SIZE));
    assert_eq!(CtcAlphabet::encode("Grüße"), None);
}

#[test]
fn a_forced_path_costs_its_emissions() {
    // t == target length with no repeats: one path, the labels themselves.
    let ctc = Ctc { vocab: 4 };
    let logits = [0.5, 2.0, -1.0, 0.0, 1.0, -0.5, 0.3, 2.5];
    let (loss, _) = ctc.loss_and_grad(&logits, &[1, 3]).unwrap();
    let lsm = ctc.log_softmax(&logits);
    assert!((loss + lsm[1] + lsm[4 + 3]).abs() < 1e-5, "{loss}");
    // A repeat needs a blank between, which two steps do not have.
    assert!(ctc.loss_and_grad(&logits, &[2, 2]).is_none());
}

#[test]
fn gradient_matches_finite_differences() {
    let ctc = Ctc { vocab: 5 };
    let logits: Vec<f32> = (0..7 * 5)
        .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3)
        .collect();
    let target = [1, 3, 3, 2];
    let (_, g) = ctc.loss_and_grad(&logits, &target).unwrap();
    for i in 0..logits.len() {
        let (mut p, mut m) = (logits.clone(), logits.clone());
        p[i] += 1e-2;
        m[i] -= 1e-2;
        let fd = (ctc.loss_and_grad(&p, &target).unwrap().0
            - ctc.loss_and_grad(&m, &target).unwrap().0)
            / 2e-2;
        assert!((fd - g[i]).abs() < 2e-3, "logit {i}: fd {fd} vs {}", g[i]);
    }
}

#[test]
fn forced_alignment_follows_the_peaks() {
    let ctc = Ctc { vocab: 3 };
    // Label 1 peaks at steps 1-2, label 2 at step 4, a blank between.
    let mut logits = vec![0.0; 6 * 3];
    for (t, k) in [(0, 0), (1, 1), (2, 1), (3, 0), (4, 2), (5, 0)] {
        logits[t * 3 + k] = 5.0;
    }
    assert_eq!(ctc.align(&logits, &[1, 2]), Some(vec![2, 4]));
    // A repeated label must close on a blank before it starts again.
    assert_eq!(ctc.align(&logits, &[1, 1]).map(|l| l[0] < l[1]), Some(true));
    assert_eq!(ctc.align(&logits[..2 * 3], &[1, 1, 2]), None);
}

#[test]
fn greedy_merges_repeats_and_drops_blanks() {
    let ctc = Ctc { vocab: 3 };
    // argmax per step: 1 1 0 1 2 2 0
    let rows = [
        [0., 1., 0.],
        [0., 1., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0., 0., 1.],
        [1., 0., 0.],
    ];
    let logits: Vec<f32> = rows.concat();
    assert_eq!(ctc.greedy(&logits), vec![1, 1, 2]);
}

#[test]
fn edit_distance_counts_edits() {
    assert_eq!([1, 2, 3].edit_distance(&[1, 3]), 1);
    assert_eq!([].edit_distance(&[4, 4]), 2);
    assert_eq!([1, 2].edit_distance(&[2, 1]), 2);
}
