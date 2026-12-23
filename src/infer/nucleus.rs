//! Sampling a token from logits.

use crate::tensor::FloatSlice;

/// Nucleus sampling at `temperature`; `temperature <= 0` is argmax.
#[derive(Debug, Clone, Copy)]
pub struct Nucleus {
    pub temperature: f32,
    pub top_p: f32,
}

impl Nucleus {
    pub fn new(temperature: f32, top_p: f32) -> Self {
        Self { temperature, top_p }
    }

    /// A token drawn from the smallest set of most likely ones whose mass
    /// reaches `top_p`.
    pub fn sample(&self, logits: &[f32]) -> usize {
        let Nucleus { temperature, top_p } = *self;
        let argmax = || {
            (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap()
        };
        if temperature <= 0.0 {
            return argmax();
        }
        let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let mut q: Vec<f32> = logits.iter().map(|&v| ((v - max) / temperature).exp()).collect();
        let total = q.sum();
        q.iter_mut().for_each(|v| *v /= total);

        let mut idx: Vec<usize> = (0..q.len()).collect();
        idx.sort_unstable_by(|&a, &b| q[b].total_cmp(&q[a]));
        let mut cum = 0.0;
        let mut kept = 0;
        while kept < idx.len() && cum < top_p {
            cum += q[idx[kept]];
            kept += 1;
        }
        let r = rand::random_range(0.0..cum);
        let mut acc = 0.0;
        for &i in &idx[..kept] {
            acc += q[i];
            if acc >= r {
                return i;
            }
        }
        idx[0]
    }
}
