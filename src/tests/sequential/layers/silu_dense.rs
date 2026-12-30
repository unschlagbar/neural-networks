use super::*;

#[test]
fn backward_matches_finite_differences() {
    let (n_in, n_out) = (5, 7);
    let mut layer = SiluDenseLayer::new(n_in, n_out);
    let input = [-1.5, 0.3, 0.9, -0.2, 2.0];
    let upstream = [1.0, -2.0, 0.7, 0.4, -0.6, 1.3, -0.9];

    let mut cache = SiluDenseCache::new(n_in, n_out);
    layer.forward(&input, &mut cache);
    layer.backward(&mut upstream.clone(), &mut cache);

    let eps = 1e-2;
    let loss = |x: &[f32]| -> f32 {
        let mut cache = SiluDenseCache::new(n_in, n_out);
        layer.forward(x, &mut cache);
        cache.output.iter().zip(&upstream).map(|(y, u)| y * u).sum()
    };
    for i in 0..n_in {
        let (mut plus, mut minus) = (input, input);
        plus[i] += eps;
        minus[i] -= eps;
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps);
        assert!(
            (cache.dx[i] - numeric).abs() < 1e-2,
            "dx[{i}] = {} vs numeric {numeric}",
            cache.dx[i],
        );
    }
}
