//! Scalar activations as methods on `f32`. Variants that round differently are
//! kept apart, so every caller computes exactly what it always did.
//!
//! The `_fast` variants build on `e⁻ˣ = 2⁻ᵏ · 2⁻ᶠ`: `k` goes straight into the
//! float's exponent, `2⁻ᶠ` is a cubic. They have no calls or branches, so loops
//! over them vectorize, and are off by less than 1e-3. NaN stays NaN.

pub trait Activation {
    /// Logistic sigmoid, stable: no `exp` overflow for large |x|.
    fn sigmoid(self) -> f32;
    /// `1 / (1 + e⁻ˣ)` as written.
    fn sigmoid_naive(self) -> f32;
    /// Stable `log σ(x)` through `ln(1 + eˣ)`.
    fn log_sigmoid(self) -> f32;
    /// Stable `log σ(x) = −softplus(−x)`, using `ln_1p` for accuracy near 0.
    fn log_sigmoid_1p(self) -> f32;
    /// SiLU / swish: `x · σ(x)`.
    fn silu(self) -> f32;
    /// Derivative of SiLU at the pre-activation `self`.
    fn silu_prime(self) -> f32;
    /// `ln(1 + eˣ)`, linear past 20.
    fn softplus(self) -> f32;
    /// Derivative of the sigmoid, given its output `self`: `y · (1 − y)`.
    fn sigmoid_prime_at(self) -> f32;
    /// Derivative of `tanh`, given its output `self`: `1 − y²`.
    fn tanh_prime_at(self) -> f32;
    /// `e⁻ˣ`, only for `x ≥ 0`.
    fn exp_neg_fast(self) -> f32;
    fn sigmoid_fast(self) -> f32;
    fn tanh_fast(self) -> f32;
    fn log_sigmoid_fast(self) -> f32;
    fn silu_fast(self) -> f32;
    fn silu_prime_fast(self) -> f32;
}

/// Least-squares polynomials on `0..=1`, lowest power first, exact at both ends.
const EXP2_NEG: [f32; 4] = [1.0, -0.6916441, 0.2312165, -0.0395725];
const LN_1P: [f32; 6] = [0.0, 1.0, -0.4956853, 0.2989054, -0.1456902, 0.0356173];
const RECIP_1P: [f32; 5] = [1.0, -0.9888707, 0.8796682, -0.5495632, 0.1587657];

#[inline(always)]
fn poly<const N: usize>(coefficients: [f32; N], x: f32) -> f32 {
    let mut y = coefficients[N - 1];
    for i in (0..N - 1).rev() {
        y = y.algebraic_mul(x).algebraic_add(coefficients[i]);
    }
    y
}

impl Activation for f32 {
    #[inline]
    fn sigmoid(self) -> f32 {
        if self >= 0.0 {
            self.sigmoid_naive()
        } else {
            let e = self.exp();
            e.algebraic_div(e.algebraic_add(1.0))
        }
    }

    #[inline]
    fn sigmoid_naive(self) -> f32 {
        (-self).exp().algebraic_add(1.0).recip()
    }

    #[inline]
    fn log_sigmoid(self) -> f32 {
        if self >= 0.0 {
            -(1.0 + (-self).exp()).ln()
        } else {
            self - (1.0 + self.exp()).ln()
        }
    }

    #[inline]
    fn log_sigmoid_1p(self) -> f32 {
        if self >= 0.0 {
            -(-self).exp().ln_1p()
        } else {
            self - self.exp().ln_1p()
        }
    }

    #[inline]
    fn silu(self) -> f32 {
        self.algebraic_mul(self.sigmoid())
    }

    #[inline]
    fn silu_prime(self) -> f32 {
        let s = self.sigmoid();
        s.algebraic_mul(self.algebraic_mul(1.0 - s).algebraic_add(1.0))
    }

    #[inline]
    fn softplus(self) -> f32 {
        if self > 20.0 {
            self
        } else {
            self.exp().ln_1p()
        }
    }

    #[inline]
    fn sigmoid_prime_at(self) -> f32 {
        self.algebraic_mul(1.0 - self)
    }

    #[inline]
    fn tanh_prime_at(self) -> f32 {
        (-self).algebraic_mul(self).algebraic_add(1.0)
    }
    #[inline(always)]
    fn exp_neg_fast(self) -> f32 {
        let t = self * std::f32::consts::LOG2_E;
        // Not `min`, which would turn NaN into 126.
        let t = if t > 126.0 { 126.0 } else { t };
        let k = t.floor();
        poly(EXP2_NEG, t - k) * f32::from_bits((127i32.wrapping_sub(k as i32) as u32) << 23)
    }

    #[inline(always)]
    fn sigmoid_fast(self) -> f32 {
        let y = poly(RECIP_1P, self.abs().exp_neg_fast());
        if self < 0.0 { 1.0 - y } else { y }
    }

    #[inline(always)]
    fn tanh_fast(self) -> f32 {
        let y = poly(RECIP_1P, (2.0 * self.abs()).exp_neg_fast());
        (2.0 * y - 1.0).copysign(self)
    }

    #[inline(always)]
    fn log_sigmoid_fast(self) -> f32 {
        self.min(0.0) - poly(LN_1P, self.abs().exp_neg_fast())
    }

    #[inline(always)]
    fn silu_fast(self) -> f32 {
        self * self.sigmoid_fast()
    }

    #[inline(always)]
    fn silu_prime_fast(self) -> f32 {
        let s = self.sigmoid_fast();
        s * (self * (1.0 - s) + 1.0)
    }
}

#[cfg(test)]
#[path = "../tests/tensor/activation.rs"]
mod tests;
