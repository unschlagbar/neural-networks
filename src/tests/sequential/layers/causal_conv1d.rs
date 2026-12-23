use super::*;
use crate::data::bytes::ReadLe;
use rand::random_range;
use crate::tensor::activation::Activation;

fn swish(z: f32) -> f32 {
    z * z.sigmoid()
}

fn swish_grad(z: f32) -> f32 {
    let s = z.sigmoid();
    s * (1.0 + z * (1.0 - s))
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
}

/// Runs T steps forward and back through the layer and checks every
/// output and gradient against the conv written out from its definition.
fn check(channels: usize, kernel: usize, steps: usize) {
    let mut layer = CausalConv1dLayer::new(channels, kernel);
    layer
        .bias
        .iter_mut()
        .for_each(|b| *b = random_range(-0.5..0.5));
    let w = |k: usize, c: usize, l: &CausalConv1dLayer| l.weights[(k, c)];
    let xs: Vec<Vec<f32>> = (0..steps)
        .map(|_| (0..channels).map(|_| random_range(-1.0..1.0)).collect())
        .collect();
    let deltas: Vec<Vec<f32>> = (0..steps)
        .map(|_| (0..channels).map(|_| random_range(-1.0..1.0)).collect())
        .collect();
    let x = |t: isize, c: usize| if t < 0 { 0.0 } else { xs[t as usize][c] };

    let mut caches: Vec<CausalConv1dCache> = (0..steps)
        .map(|_| CausalConv1dCache {
            inputs: vec![0.0; kernel * channels].into(),
            pre_swish: vec![0.0; channels].into(),
            output: vec![0.0; channels].into(),
            dx: vec![0.0; channels].into(),
        })
        .collect();
    for (t, cache) in caches.iter_mut().enumerate() {
        layer.forward(&xs[t], cache);
    }
    for t in (0..steps).rev() {
        let mut d = deltas[t].clone();
        layer.backward(&mut d, &mut caches[t]);
    }

    let z: Vec<Vec<f32>> = (0..steps)
        .map(|t| {
            (0..channels)
                .map(|c| {
                    layer.bias[c]
                        + (0..kernel)
                            .map(|k| w(k, c, &layer) * x(t as isize - k as isize, c))
                            .sum::<f32>()
                })
                .collect()
        })
        .collect();
    let d_pre = |t: usize, c: usize| deltas[t][c] * swish_grad(z[t][c]);

    for t in 0..steps {
        for c in 0..channels {
            assert!(close(caches[t].output[c], swish(z[t][c])), "y[{t}][{c}]");
            let dx: f32 = (0..kernel)
                .filter(|k| t + k < steps)
                .map(|k| d_pre(t + k, c) * w(k, c, &layer))
                .sum();
            assert!(
                close(caches[t].dx[c], dx),
                "dx[{t}][{c}]: {} vs {dx}",
                caches[t].dx[c]
            );
        }
    }
    for c in 0..channels {
        let db: f32 = (0..steps).map(|t| d_pre(t, c)).sum();
        assert!(close(layer.db.vec()[c], db), "db[{c}]");
        for k in 0..kernel {
            let dw: f32 = (0..steps)
                .map(|t| d_pre(t, c) * x(t as isize - k as isize, c))
                .sum();
            assert!(close(layer.dw.matrix()[(k, c)], dw), "dw[{k}][{c}]");
        }
    }
}

#[test]
fn matches_the_definition() {
    for (channels, kernel) in [(1, 1), (7, 1), (7, 2), (13, 5), (128, 5)] {
        check(channels, kernel, 11);
    }
}

#[test]
fn save_load_keeps_weights_and_file_layout() {
    let layer = CausalConv1dLayer::new(6, 3);
    let mut buf = Vec::new();
    NnLayer::save(&layer, &mut buf).unwrap();
    let mut r = buf.as_slice();
    assert_eq!(r.read_u32().unwrap(), 3);
    let saved = r.read_matrix().unwrap();
    assert_eq!(
        (saved.rows(), saved.cols()),
        (6, 3),
        "file stays [channels, kernel]"
    );
    assert_eq!(saved[(4, 2)], layer.weights[(2, 4)]);
    let loaded =
        CausalConv1dLayer::from_loaded(6, 3, saved, r.read_f32_vec().unwrap().into());
    assert_eq!(loaded.weights.as_slice(), layer.weights.as_slice());
}
