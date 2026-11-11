// Resume state for SFT fine-tuning runs, stored in the checkpoint header.

use crate::checkpoint::{Cursor, Value};

/// Where an interrupted SFT run left off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SftProgress {
    /// Seed for the per-epoch shuffle, so resume walks the same permutation.
    pub seed: u64,
    /// 1-based epoch the run was in.
    pub epoch: usize,
    /// Examples already trained on within `epoch`.
    pub done: usize,
    /// Step the run started at; the LR warmup is counted from here.
    pub origin: usize,
    /// Number of examples the run loaded, to detect a changed dataset.
    pub examples: usize,
}

impl SftProgress {
    /// A fresh run starting at `step`: epoch 1, nothing done, with a newly drawn
    /// shuffle seed.
    pub fn fresh(examples: usize, step: usize) -> Self {
        Self {
            seed: rand::random::<u64>(),
            epoch: 1,
            done: 0,
            origin: step,
            examples,
        }
    }
}

impl Cursor for SftProgress {
    const NAME: &'static str = "sft";

    fn fields(&self) -> Vec<(&'static str, Value)> {
        vec![
            ("seed", Value::U64(self.seed)),
            ("epoch", Value::U64(self.epoch as u64)),
            ("done", Value::U64(self.done as u64)),
            ("origin", Value::U64(self.origin as u64)),
            ("examples", Value::U64(self.examples as u64)),
        ]
    }

    fn from_fields(get: &dyn Fn(&str) -> Option<Value>) -> Option<Self> {
        let n = |f: &str| get(f)?.as_usize();
        Some(Self {
            seed: get("seed")?.as_u64()?,
            epoch: n("epoch")?,
            done: n("done")?,
            origin: n("origin")?,
            examples: n("examples")?,
        })
    }
}

/// Decide the starting point for a run: either a validated resume from the
/// checkpoint's cursor, or a fresh run from `step`. `examples` is the size of the
/// freshly loaded SFT set; a mismatch falls back to a fresh run with a printed
/// reason (silently resuming into a changed dataset would skip the wrong examples).
pub fn resume_or_fresh(
    cursor: Option<&SftProgress>,
    examples: usize,
    step: usize,
    epochs: usize,
) -> SftProgress {
    let Some(&p) = cursor else {
        return SftProgress::fresh(examples, step);
    };
    if p.examples != examples {
        println!(
            "SFT resume: dataset changed ({} examples recorded, {examples} loaded) \
             — starting a fresh run.",
            p.examples
        );
        return SftProgress::fresh(examples, step);
    }
    if p.epoch > epochs {
        println!(
            "SFT resume: recorded epoch {} is past SFT_EPOCHS={epochs} — starting a fresh run.",
            p.epoch
        );
        return SftProgress::fresh(examples, step);
    }
    println!(
        "SFT resume: continuing epoch {} at example {}/{examples} (step {step}).",
        p.epoch, p.done
    );
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_progress() {
        let p = SftProgress {
            seed: 0xDEAD_BEEF_1234_5678,
            epoch: 3,
            done: 421,
            origin: 88_000,
            examples: 15_011,
        };
        let mut progress = crate::checkpoint::Progress::default();
        progress.set(&p);
        assert_eq!(progress.get::<SftProgress>(), Some(p));
    }

    /// A changed dataset size must not resume into the middle of a different
    /// permutation — it falls back to a fresh run.
    #[test]
    fn dataset_change_forces_fresh() {
        let p = SftProgress {
            seed: 7,
            epoch: 2,
            done: 10,
            origin: 40,
            examples: 500,
        };
        assert_eq!(resume_or_fresh(Some(&p), 500, 100, 3), p);
        let fresh = resume_or_fresh(Some(&p), 400, 100, 3);
        assert_eq!((fresh.epoch, fresh.done, fresh.origin), (1, 0, 100));
        let fresh = resume_or_fresh(None, 500, 100, 3);
        assert_eq!((fresh.epoch, fresh.done), (1, 0));
    }
}
