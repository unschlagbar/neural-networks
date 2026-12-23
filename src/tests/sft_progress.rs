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
    assert_eq!(SftProgress::resume(Some(&p), 500, 100, 3), p);
    let fresh = SftProgress::resume(Some(&p), 400, 100, 3);
    assert_eq!((fresh.epoch, fresh.done, fresh.origin), (1, 0, 100));
    let fresh = SftProgress::resume(None, 500, 100, 3);
    assert_eq!((fresh.epoch, fresh.done), (1, 0));
}
