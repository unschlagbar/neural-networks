use super::*;

#[test]
fn backward_matches_finite_differences() {
    let cap = 30.0;
    let mut layer = SoftCapLayer::new(4, cap);
    let input = [-45.0, -3.0, 0.5, 60.0];
    let upstream = [1.0, -2.0, 0.7, 3.0];

    let mut cache = SoftCapCache::new(4);
    layer.forward(&input, &mut cache);
    for (i, &x) in input.iter().enumerate() {
        assert!(cache.output[i].abs() < cap);
        assert!((cache.output[i] - cap * (x / cap).tanh()).abs() < 1e-5);
    }

    let mut delta = upstream;
    layer.backward(&mut delta, &mut cache);

    let eps = 1e-2;
    for i in 0..4 {
        let mut plus = SoftCapCache::new(4);
        let mut minus = SoftCapCache::new(4);
        let mut x = input;
        x[i] += eps;
        layer.forward(&x, &mut plus);
        x[i] -= 2.0 * eps;
        layer.forward(&x, &mut minus);
        let numeric: f32 = (0..4)
            .map(|j| upstream[j] * (plus.output[j] - minus.output[j]) / (2.0 * eps))
            .sum();
        assert!(
            (cache.dx[i] - numeric).abs() < 1e-3,
            "dx[{i}] = {} vs numeric {numeric}",
            cache.dx[i],
        );
    }
}
