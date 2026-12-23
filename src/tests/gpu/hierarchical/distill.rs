//! Supplied embeddings and distillation from a teacher window.

use super::*;
use crate::tensor::Tensor;
use std::range::Range;

/// `encode_embeds` hands back what the window itself would encode, and a
/// student distilled from a teacher reading the very same input sees its
/// gradient scaled by `1 − α`: there `p_t = p_s`, so the soft target only
/// moves `y` towards the student's own prediction.
#[test]
fn encode_embeds_and_distillation_from_an_identical_teacher() {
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
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 9 },
        Range { start: 9, end: 11 },
    ];
    let mask = [false, true, true, true];

    let text = model.eval_window(&gpu, Window::new(&tokens, &words).mask(Some(&mask)));
    let embeds = model.encode_embeds(&gpu, &tokens, &words);
    let given = model.eval_window(
        &gpu,
        Window::new(&tokens, &words)
            .mask(Some(&mask))
            .given(Given::All(&embeds, None)),
    );
    assert_eq!(text, given, "encoded embeddings decode differently");

    let mut plain = GTensor::zeros(&gpu, &[4, 16]);
    model.train_window(
        &gpu,
        Window::new(&tokens, &words)
            .mask(Some(&mask))
            .given(Given::All(&embeds, Some(&mut plain))),
    );
    let alpha = 0.25;
    model.record_distill();
    model.eval_window(&gpu, Window::new(&tokens, &words).mask(Some(&mask)));
    let targets = model.take_distill();
    model.apply_distill(targets, alpha);
    let mut distilled = GTensor::zeros(&gpu, &[4, 16]);
    let loss = model.train_window(
        &gpu,
        Window::new(&tokens, &words)
            .mask(Some(&mask))
            .given(Given::All(&embeds, Some(&mut distilled))),
    );
    model.end_distill();
    assert_eq!(
        loss, text,
        "the reported loss is the CE against the transcript"
    );

    let (plain, distilled) = (plain.to_host(&gpu).data, distilled.to_host(&gpu).data);
    let norm = plain.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(norm > 0.0);
    let err = plain
        .iter()
        .zip(&distilled)
        .map(|(p, d)| (p * (1.0 - alpha) - d).powi(2))
        .sum::<f32>()
        .sqrt();
    assert!(
        err < 1e-2 * norm,
        "distilled gradient off by {err} (norm {norm})"
    );
}

/// A window distilled towards its own reading has no distance to it, and
/// for a perturbed input the gradient the state term sends back is a
/// descent direction: a small step along it brings the backbone's context
/// closer to the teacher's.
#[test]
fn state_distillation_pulls_the_backbone_context_towards_the_teacher() {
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
    let tokens = vec![1usize, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let words = vec![
        Range { start: 0, end: 3 },
        Range { start: 3, end: 5 },
        Range { start: 5, end: 8 },
        Range { start: 8, end: 9 },
        Range { start: 9, end: 11 },
    ];
    let embeds = model.encode_embeds(&gpu, &tokens, &words);
    model.record_state();
    model.eval_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::All(&embeds, None)),
    );
    let target = model.take_state();
    let copy = |t: &GTensor<f32>| {
        let mut c = GTensor::zeros(&gpu, t.dims());
        c.copy_from(&gpu, t);
        c
    };

    model.apply_state(copy(&target), 1.0);
    model.eval_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::All(&embeds, None)),
    );
    model.end_state();
    assert!(
        model.last_state_mse() < 1e-8,
        "own reading at {}",
        model.last_state_mse()
    );

    let base = embeds.to_host(&gpu).data;
    let student: Vec<f32> = base
        .iter()
        .enumerate()
        .map(|(i, x)| x + 0.5 * ((i as f32 * 0.37).sin()))
        .collect();
    let dims = embeds.dims().to_vec();
    let student_t = GTensor::from_host(&gpu, &Tensor::new(&dims, student.clone()));
    let mut d = GTensor::zeros(&gpu, &dims);
    model.apply_state(copy(&target), 1000.0);
    model.train_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::All(&student_t, Some(&mut d))),
    );
    model.end_state();
    let before = model.last_state_mse();
    assert!(before > 0.0);
    let d = d.to_host(&gpu).data;
    let norm = d.iter().map(|x| x * x).sum::<f32>().sqrt();
    let gap = student
        .iter()
        .zip(&base)
        .map(|(s, b)| (s - b).powi(2))
        .sum::<f32>()
        .sqrt();
    let step = 0.02 * gap / norm;
    let moved: Vec<f32> = student.iter().zip(&d).map(|(s, g)| s - step * g).collect();
    let moved = GTensor::from_host(&gpu, &Tensor::new(&dims, moved));
    model.apply_state(target, 1000.0);
    model.eval_window(
        &gpu,
        Window::new(&tokens, &words).given(Given::All(&moved, None)),
    );
    model.end_state();
    let after = model.last_state_mse();
    assert!(after < before, "state distance {before} -> {after}");
}
