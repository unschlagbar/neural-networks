use super::*;

const INPUT: usize = 3;
const HIDDEN: usize = 6;
const STEPS: usize = 9;

fn inputs() -> Vec<Vec<f64>> {
    (0..STEPS)
        .map(|t| (0..INPUT).map(|i| ((t * 5 + i * 3) as f64 * 0.7).sin()).collect())
        .collect()
}

/// dL/dh of unit `j` at step `t`.
fn upstream(t: usize, j: usize) -> f64 {
    ((t * 7 + j * 2) as f64 * 0.9).cos()
}

/// Forward from a zero state; every step's cache.
fn run(layer: &mut SLSTMLayer, x: &[Vec<f64>]) -> Vec<SLSTMCache> {
    NnLayer::reset_state(layer);
    x.iter()
        .map(|x| {
            let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let mut cache = layer.alloc_cache();
            layer.forward(&x, &mut cache);
            cache
        })
        .collect()
}

/// `h` of every step from the exact recurrence, in f64 and without the stabilizer `m`.
fn exact(layer: &SLSTMLayer, x: &[Vec<f64>]) -> Vec<[f64; HIDDEN]> {
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let (mut h, mut c, mut n) = ([0.0; HIDDEN], [0.0; HIDDEN], [0.0; HIDDEN]);
    x.iter()
        .map(|x| {
            let xh: Vec<f64> = x.iter().copied().chain(h).collect();
            let gate = |w: &Matrix, b: &[f32], j: usize| -> f64 {
                b[j] as f64 + xh.iter().enumerate().map(|(i, v)| v * w[i][j] as f64).sum::<f64>()
            };
            for j in 0..HIDDEN {
                let i = gate(&layer.wi, &layer.bi, j).exp();
                let f = sigmoid(gate(&layer.wf, &layer.bf, j));
                c[j] = f * c[j] + i * gate(&layer.wz, &layer.bz, j).tanh();
                n[j] = f * n[j] + i;
                h[j] = sigmoid(gate(&layer.wo, &layer.bo, j)) * c[j] / n[j];
            }
            h
        })
        .collect()
}

#[test]
fn forward_matches_the_exact_recurrence() {
    let mut layer = SLSTMLayer::new(INPUT, HIDDEN);
    let x = inputs();
    let caches = run(&mut layer, &x);
    for (cache, want) in caches.iter().zip(exact(&layer, &x)) {
        for (&got, want) in cache.h.iter().zip(want) {
            assert!((got as f64 - want).abs() < 3e-3, "{got} vs {want}");
        }
    }
}

/// Finite differences of the exact recurrence: the fast activations' own slope
/// ripples by about a percent, which the analytic gradient does not follow.
#[test]
fn backward_matches_the_exact_gradient_through_time() {
    let mut layer = SLSTMLayer::new(INPUT, HIDDEN);
    let x = inputs();
    let mut caches = run(&mut layer, &x);
    NnLayer::reset_bptt_state(&mut layer);
    for (t, cache) in caches.iter_mut().enumerate().rev() {
        let mut delta: Vec<f32> = (0..HIDDEN).map(|j| upstream(t, j) as f32).collect();
        layer.backward(&mut delta, cache);
    }

    let loss = |x: &[Vec<f64>]| -> f64 {
        exact(&layer, x)
            .iter()
            .enumerate()
            .flat_map(|(t, h)| h.iter().enumerate().map(move |(j, h)| h * upstream(t, j)))
            .sum()
    };
    let eps = 1e-5;
    let mut numeric = Vec::new();
    for t in 0..STEPS {
        for i in 0..INPUT {
            let (mut plus, mut minus) = (x.clone(), x.clone());
            plus[t][i] += eps;
            minus[t][i] -= eps;
            numeric.push((loss(&plus) - loss(&minus)) / (2.0 * eps));
        }
    }
    let scale = numeric.iter().fold(1.0, |m: f64, v| m.max(v.abs()));
    let analytic = caches.iter().flat_map(|c| &c.dconcat[..INPUT]);
    for (i, (&got, want)) in analytic.zip(&numeric).enumerate() {
        assert!(
            (got as f64 - want).abs() < 1e-2 * scale,
            "step {} input {}: {got} vs {want}",
            i / INPUT,
            i % INPUT
        );
    }
}
