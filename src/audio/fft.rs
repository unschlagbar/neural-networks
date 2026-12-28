//! Radix-2 FFT with twiddles and bit-reversal order computed once per length.

use std::f32::consts::PI;

pub struct Fft {
    n: usize,
    /// `exp(−2πik/n)` for `k < n/2`, as `(cos, sin)`.
    twiddles: Vec<(f32, f32)>,
    /// Bit-reversed index of every position.
    rev: Vec<u32>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "Fft: length {n} is not a power of two");
        let bits = n.trailing_zeros();
        Self {
            n,
            twiddles: (0..n / 2)
                .map(|k| {
                    let a = -2.0 * PI * k as f32 / n as f32;
                    (a.cos(), a.sin())
                })
                .collect(),
            rev: (0..n as u32)
                .map(|i| i.reverse_bits().checked_shr(32 - bits).unwrap_or(0))
                .collect(),
            re: vec![0.0; n],
            im: vec![0.0; n],
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// `|X_k|²` for `k = 0..=n/2` of `input` zero-padded to the transform length.
    pub fn power(&mut self, input: &[f32], out: &mut [f32]) {
        assert!(
            input.len() <= self.n,
            "Fft::power: input longer than the transform"
        );
        assert_eq!(
            out.len(),
            self.n / 2 + 1,
            "Fft::power: output is n/2 + 1 bins"
        );
        self.re[..input.len()].copy_from_slice(input);
        self.re[input.len()..].fill(0.0);
        self.im.fill(0.0);
        self.transform();
        for (k, p) in out.iter_mut().enumerate() {
            let (r, i) = (self.re[k], self.im[k]);
            *p = r.algebraic_mul(r).algebraic_add(i.algebraic_mul(i));
        }
    }

    /// `X_k` for `k = 0..=n/2` of `input` zero-padded to the transform length,
    /// into `re` and `im` (`n/2 + 1` each).
    pub fn spectrum(&mut self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
        assert!(input.len() <= self.n, "Fft::spectrum: input longer than the transform");
        let bins = self.n / 2 + 1;
        assert!(re.len() == bins && im.len() == bins, "Fft::spectrum: output is n/2 + 1 bins");
        self.re[..input.len()].copy_from_slice(input);
        self.re[input.len()..].fill(0.0);
        self.im.fill(0.0);
        self.transform();
        re.copy_from_slice(&self.re[..bins]);
        im.copy_from_slice(&self.im[..bins]);
    }

    /// The real signal (`n` samples) whose half spectrum is `re`/`im`
    /// (`n/2 + 1` bins): the inverse of [`spectrum`](Self::spectrum).
    pub fn inverse_real(&mut self, re: &[f32], im: &[f32], out: &mut [f32]) {
        let n = self.n;
        assert!(re.len() == n / 2 + 1 && im.len() == n / 2 + 1, "Fft::inverse_real: n/2 + 1 bins");
        assert_eq!(out.len(), n, "Fft::inverse_real: output is n samples");
        // The inverse as a forward transform of the conjugate of the full,
        // Hermitian spectrum.
        for k in 0..=n / 2 {
            self.re[k] = re[k];
            self.im[k] = -im[k];
        }
        for k in n / 2 + 1..n {
            self.re[k] = re[n - k];
            self.im[k] = im[n - k];
        }
        self.transform();
        for (o, &r) in out.iter_mut().zip(&self.re) {
            *o = r.algebraic_div(n as f32);
        }
    }

    /// The linear convolution of `a` and `b`, `a.len() + b.len() − 1` long;
    /// the transform must be at least that long. Both real inputs ride in one
    /// complex transform (`a + ib`), whose spectrum separates them by symmetry.
    pub fn convolve(&mut self, a: &[f32], b: &[f32]) -> Vec<f32> {
        let n = self.n;
        let len = a.len() + b.len() - 1;
        assert!(
            len <= n,
            "Fft::convolve: {len} samples need a longer transform than {n}"
        );
        self.re[..a.len()].copy_from_slice(a);
        self.re[a.len()..].fill(0.0);
        self.im[..b.len()].copy_from_slice(b);
        self.im[b.len()..].fill(0.0);
        self.transform();
        let mut prod = vec![(0.0f32, 0.0f32); n];
        for (k, p) in prod.iter_mut().enumerate() {
            let m = (n - k) % n;
            let (zr, zi, cr, ci) = (self.re[k], self.im[k], self.re[m], -self.im[m]);
            let (ar, ai) = (zr.algebraic_add(cr), zi.algebraic_add(ci));
            let (br, bi) = (zi.algebraic_sub(ci), cr.algebraic_sub(zr));
            // Each spectrum is half of its sum or difference.
            *p = (
                ar.algebraic_mul(br).algebraic_sub(ai.algebraic_mul(bi)).algebraic_mul(0.25),
                ar.algebraic_mul(bi).algebraic_add(ai.algebraic_mul(br)).algebraic_mul(0.25),
            );
        }
        // The inverse as a forward transform of the conjugate.
        for (k, &(r, i)) in prod.iter().enumerate() {
            self.re[k] = r;
            self.im[k] = -i;
        }
        self.transform();
        self.re[..len].iter().map(|&r| r.algebraic_div(n as f32)).collect()
    }

    /// In-place decimation-in-time transform of `re`/`im`.
    fn transform(&mut self) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i] as usize;
            if i < j {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let stride = n / (2 * half);
            for start in (0..n).step_by(2 * half) {
                for j in 0..half {
                    let (wr, wi) = self.twiddles[j * stride];
                    let (a, b) = (start + j, start + j + half);
                    let (ar, ai, br, bi) = (self.re[a], self.im[a], self.re[b], self.im[b]);
                    let vr = br.algebraic_mul(wr).algebraic_sub(bi.algebraic_mul(wi));
                    let vi = br.algebraic_mul(wi).algebraic_add(bi.algebraic_mul(wr));
                    self.re[b] = ar.algebraic_sub(vr);
                    self.im[b] = ai.algebraic_sub(vi);
                    self.re[a] = ar.algebraic_add(vr);
                    self.im[a] = ai.algebraic_add(vi);
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
#[path = "../tests/audio/fft.rs"]
mod tests;
