use super::*;

/// Largest `|fast − exact|` over ±40, `exact` in f64.
fn worst(fast: impl Fn(f32) -> f32, exact: impl Fn(f64) -> f64) -> f64 {
    (-40_000..=40_000)
        .map(|i| i as f32 / 1000.0)
        .map(|x| (fast(x) as f64 - exact(x as f64)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn fast_variants_stay_close_to_the_exact_functions() {
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let silu_prime = |x: f64| sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)));
    assert!(worst(|x| x.abs().exp_neg_fast(), |x| (-x.abs()).exp()) < 1e-4);
    assert!(worst(f32::sigmoid_fast, sigmoid) < 5e-4);
    assert!(worst(f32::tanh_fast, f64::tanh) < 1e-3);
    assert!(worst(f32::log_sigmoid_fast, |x| -(-x).exp().ln_1p()) < 1e-4);
    assert!(worst(f32::silu_fast, |x| x * sigmoid(x)) < 1e-3);
    assert!(worst(f32::silu_prime_fast, silu_prime) < 1e-3);
}

#[test]
fn fast_variants_are_exact_at_zero_and_in_the_tails() {
    assert_eq!(0.0.exp_neg_fast(), 1.0);
    assert_eq!(0.0.sigmoid_fast(), 0.5);
    assert_eq!(0.0.tanh_fast(), 0.0);
    for x in [200.0, 1e30, f32::INFINITY] {
        assert!(x.exp_neg_fast() < 1e-37);
        assert_eq!((x.sigmoid_fast(), (-x).sigmoid_fast()), (1.0, 0.0));
        assert_eq!((x.tanh_fast(), (-x).tanh_fast()), (1.0, -1.0));
    }
}

/// The sLSTM's first step evaluates it below 0 and drops the result.
#[test]
fn exp_neg_fast_does_not_panic_below_zero() {
    for x in [-0.5, -300.0, f32::NEG_INFINITY] {
        std::hint::black_box(x.exp_neg_fast());
    }
}

#[test]
fn fast_variants_keep_nan() {
    let x = f32::NAN;
    for y in [
        x.exp_neg_fast(),
        x.sigmoid_fast(),
        x.tanh_fast(),
        x.log_sigmoid_fast(),
        x.silu_fast(),
        x.silu_prime_fast(),
    ] {
        assert!(y.is_nan());
    }
}
