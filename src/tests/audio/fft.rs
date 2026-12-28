use super::*;

#[test]
fn convolution_matches_the_direct_sum() {
    let a: Vec<f32> = (0..37).map(|i| ((i * 11) % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..9).map(|i| ((i * 5) % 4) as f32 * 0.5 - 0.7).collect();
    let got = Fft::new(64).convolve(&a, &b);
    assert_eq!(got.len(), a.len() + b.len() - 1);
    for (k, &g) in got.iter().enumerate() {
        let want: f32 = (0..b.len())
            .filter(|&j| j <= k && k - j < a.len())
            .map(|j| a[k - j] * b[j])
            .sum();
        assert!((g - want).abs() < 1e-3, "sample {k}: {g} vs {want}");
    }
}

#[test]
fn matches_the_direct_dft() {
    let n = 16;
    let x: Vec<f32> = (0..12).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
    let mut out = vec![0.0; n / 2 + 1];
    Fft::new(n).power(&x, &mut out);
    for (k, &got) in out.iter().enumerate() {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (t, &v) in x.iter().enumerate() {
            let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
            re += v as f64 * a.cos();
            im += v as f64 * a.sin();
        }
        let want = (re * re + im * im) as f32;
        assert!(
            (got - want).abs() < 1e-3 * want.max(1.0),
            "bin {k}: {got} vs {want}"
        );
    }
}

#[test]
fn inverse_real_undoes_spectrum() {
    let n = 32;
    let x: Vec<f32> = (0..n).map(|i| ((i * 13) % 9) as f32 - 4.0).collect();
    let mut fft = Fft::new(n);
    let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
    fft.spectrum(&x, &mut re, &mut im);
    let mut back = vec![0.0; n];
    fft.inverse_real(&re, &im, &mut back);
    for (k, (&a, &b)) in x.iter().zip(&back).enumerate() {
        assert!((a - b).abs() < 1e-4, "sample {k}: {a} vs {b}");
    }
}
