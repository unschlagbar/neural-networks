//! Softmax and sampling over a row of logits.

/// Softmax-based operations on a row of logits.
pub trait Logits {
    /// Softmax in place.
    fn softmax_in_place(&mut self);
    /// The softmax as a new heap allocation.
    fn softmax(&self) -> Box<[f32]>;
    /// Nucleus (top-p) sampling: temperature-scale the logits, softmax them, then
    /// sample from the smallest set of tokens whose cumulative probability reaches
    /// `top_p` (renormalized implicitly by drawing from `0..cum`).
    fn sample_top_p(&self, temperature: f32, top_p: f32) -> usize;
}

impl Logits for [f32] {
    fn softmax_in_place(&mut self) {
        let max = self.iter().fold(f32::NEG_INFINITY, |x, &y| x.max(y));
        let mut sum = 0.0;
        for v in self.iter_mut() {
            *v = (*v - max).exp();
            sum = v.algebraic_add(sum);
        }
        self.iter_mut().for_each(|v| *v = v.algebraic_div(sum));
    }

    fn softmax(&self) -> Box<[f32]> {
        let max = self.iter().fold(f32::NEG_INFINITY, |x, &y| x.max(y));
        let mut sum = 0.0;
        let mut out: Box<[f32]> = self
            .iter()
            .map(|&x| {
                let e = (x - max).exp();
                sum = e.algebraic_add(sum);
                e
            })
            .collect();
        out.iter_mut().for_each(|x| *x = x.algebraic_div(sum));
        out
    }

    fn sample_top_p(&self, temperature: f32, top_p: f32) -> usize {
        let scaled: Vec<f32> = self.iter().map(|&v| v / temperature.max(1e-8)).collect();
        let q = scaled.softmax();

        let mut idx: Vec<usize> = (0..q.len()).collect();
        idx.sort_unstable_by(|&a, &b| q[b].partial_cmp(&q[a]).unwrap());

        let mut cum = 0.0;
        let candidates: Vec<usize> = idx
            .iter()
            .copied()
            .take_while(|&i| {
                if cum >= top_p {
                    false
                } else {
                    cum += q[i];
                    true
                }
            })
            .collect();

        let r = rand::random_range(0.0..cum);
        let mut acc = 0.0;
        for &i in &candidates {
            acc += q[i];
            if acc >= r {
                return i;
            }
        }
        candidates[0]
    }
}
