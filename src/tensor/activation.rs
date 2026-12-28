//! Scalar activations as methods on `f32`. Variants that round differently are
//! kept apart, so every caller computes exactly what it always did.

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
}
