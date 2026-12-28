//! Host side of flow matching: noise, flow times and their features.

use crate::audio::gauss::Gauss;

/// The head's inputs and target for a batch of patches.
pub struct Draw {
    /// `[per_row · n, patch]`: `(1 − t)·x₀ + t·x₁`.
    pub x_t: Vec<f32>,
    /// `[per_row · n, patch]`: `x₁ − x₀`.
    pub velocity: Vec<f32>,
    /// `[per_row · n, time_feats]`.
    pub time: Vec<f32>,
}

pub struct FlowDraws {
    gauss: Gauss,
    /// Draws of `(x₀, t)` per target patch.
    pub per_row: usize,
    /// Angular frequencies of the time features, geometric from 1 to 1000.
    freqs: Vec<f32>,
}

impl FlowDraws {
    pub fn new(seed: u64, per_row: usize, time_feats: usize) -> Self {
        let half = time_feats / 2;
        Self {
            gauss: Gauss::new(seed),
            per_row,
            freqs: (0..half).map(|i| 1000f32.powf(i as f32 / (half - 1).max(1) as f32)).collect(),
        }
    }

    /// `true` with probability `p`.
    pub fn coin(&mut self, p: f32) -> bool {
        use rand::RngExt;
        self.gauss.rng.random::<f32>() < p
    }

    /// `n` standard normal values times `scale`.
    pub fn noise(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.gauss.sample() * scale).collect()
    }

    /// `sin` and `cos` of `t` at every frequency.
    pub fn time_features(&self, t: f32) -> Vec<f32> {
        let mut out: Vec<f32> = self.freqs.iter().map(|f| (t * f).sin()).collect();
        out.extend(self.freqs.iter().map(|f| (t * f).cos()));
        out
    }

    /// `per_row` draws for each patch of `target` (`[n, patch]`), the copies
    /// one after another. Times are logit-normal (SD3, arXiv 2403.03206): most
    /// draws in the middle, where the velocity is hardest to predict.
    pub fn draw(&mut self, target: &[f32], patch: usize) -> Draw {
        let n = target.len() / patch;
        let rows = self.per_row * n;
        let feats = 2 * self.freqs.len();
        let mut d = Draw {
            x_t: Vec::with_capacity(rows * patch),
            velocity: Vec::with_capacity(rows * patch),
            time: Vec::with_capacity(rows * feats),
        };
        for _ in 0..self.per_row {
            for x1 in target.chunks_exact(patch) {
                let t = 1.0 / (1.0 + (-self.gauss.sample()).exp());
                for &v in x1 {
                    let x0 = self.gauss.sample();
                    d.x_t.push((1.0 - t) * x0 + t * v);
                    d.velocity.push(v - x0);
                }
                d.time.extend(self.time_features(t));
            }
        }
        d
    }
}
