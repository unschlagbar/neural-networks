use super::*;

const N_IN: usize = 5;
const N_OUT: usize = 4;
const INPUT: [f32; N_IN] = [-1.5, 0.3, 0.9, -0.2, 2.0];
const UPSTREAM: [f32; N_OUT] = [1.0, -2.0, 0.7, -0.6];

/// `Σ y·upstream` for the layer at `input`.
fn loss(layer: &SwiGluLayer, input: &[f32]) -> f32 {
    let mut cache = SwiGluCache::new(N_IN, N_OUT);
    layer.forward(input, &mut cache);
    cache.output.iter().zip(&UPSTREAM).map(|(y, u)| y * u).sum()
}

fn layer_with_biases() -> SwiGluLayer {
    let mut layer = SwiGluLayer::new(N_IN, N_OUT);
    for (i, b) in layer.biases.iter_mut().enumerate() {
        *b = 0.3 - 0.1 * i as f32;
    }
    layer
}

#[test]
fn forward_is_silu_gate_times_value() {
    let layer = layer_with_biases();
    let mut cache = SwiGluCache::new(N_IN, N_OUT);
    layer.forward(&INPUT, &mut cache);
    for j in 0..N_OUT {
        let pre = |col: usize| {
            layer.biases[col] + (0..N_IN).map(|i| INPUT[i] * layer.weights[i][col]).sum::<f32>()
        };
        let (g, v) = (pre(j), pre(N_OUT + j));
        let want = g / (1.0 + (-g).exp()) * v;
        assert!((cache.output[j] - want).abs() < 1e-3, "y[{j}] = {} vs {want}", cache.output[j]);
    }
}

#[test]
fn backward_matches_finite_differences() {
    let mut layer = layer_with_biases();
    let mut cache = SwiGluCache::new(N_IN, N_OUT);
    layer.forward(&INPUT, &mut cache);
    layer.backward(&UPSTREAM, &mut cache);

    let eps = 1e-2;
    for i in 0..N_IN {
        let (mut plus, mut minus) = (INPUT, INPUT);
        plus[i] += eps;
        minus[i] -= eps;
        let numeric = (loss(&layer, &plus) - loss(&layer, &minus)) / (2.0 * eps);
        assert!((cache.dx[i] - numeric).abs() < 1e-2, "dx[{i}] = {} vs {numeric}", cache.dx[i]);
    }

    // One weight and one bias of each half.
    for col in [1, N_OUT + 2] {
        let analytic = layer.grads.weights.matrix()[3][col];
        let w = layer.weights[3][col];
        layer.weights[3][col] = w + eps;
        let plus = loss(&layer, &INPUT);
        layer.weights[3][col] = w - eps;
        let minus = loss(&layer, &INPUT);
        layer.weights[3][col] = w;
        let numeric = (plus - minus) / (2.0 * eps);
        assert!((analytic - numeric).abs() < 1e-2, "dW[3][{col}] = {analytic} vs {numeric}");

        let analytic = layer.grads.biases.vec()[col];
        let b = layer.biases[col];
        layer.biases[col] = b + eps;
        let plus = loss(&layer, &INPUT);
        layer.biases[col] = b - eps;
        let minus = loss(&layer, &INPUT);
        layer.biases[col] = b;
        let numeric = (plus - minus) / (2.0 * eps);
        assert!((analytic - numeric).abs() < 1e-2, "db[{col}] = {analytic} vs {numeric}");
    }
}

#[test]
fn params_split_the_biases_into_gate_and_value() {
    let mut layer = SwiGluLayer::new(N_IN, N_OUT);
    let lens: Vec<usize> = layer.params_mut().iter().map(|p| p.len()).collect();
    assert_eq!(lens, [N_IN * 2 * N_OUT, N_OUT, N_OUT]);
}
