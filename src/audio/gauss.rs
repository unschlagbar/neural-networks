//! A seeded source of standard normal values (Box-Muller).

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub struct Gauss {
    pub rng: StdRng,
}

impl Gauss {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn sample(&mut self) -> f32 {
        let u = self.rng.random::<f32>().max(1e-12);
        let v = self.rng.random::<f32>();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}
