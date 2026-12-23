//! Per-phase timing, off unless `GPU_PHASE=1`. It synchronizes around each phase, so
//! its numbers are for attribution only — never read a step time off a run with it on.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::gpu::Gpu;

/// Whether accumulation is currently live.
static RECORDING: AtomicBool = AtomicBool::new(false);

/// Nanoseconds accumulated per bucket. Index with [`Bucket`].
static NS: [AtomicU64; Bucket::COUNT] = [const { AtomicU64::new(0) }; Bucket::COUNT];

#[derive(Clone, Copy)]
pub enum Bucket {
    SlstmCellFwd = 0,
    SlstmCellBwd = 1,
    MlstmCellFwd = 2,
    MlstmCellBwd = 3,
    FfnFwd = 4,
    FfnBwd = 5,
    /// sLSTM sub-phases: `Copy` stages `x`/`dy`/`out` into the cell's buffers,
    /// `Gemm` is every whole-sequence matmul, `Loop` the serial T-loop.
    SlstmCopyFwd = 6,
    SlstmGemmFwd = 7,
    SlstmLoopFwd = 8,
    SlstmCopyBwd = 9,
    SlstmGemmBwd = 10,
    SlstmLoopBwd = 11,
    KronCellFwd = 12,
    KronCellBwd = 13,
}

impl Bucket {
    pub const COUNT: usize = 14;
    pub const ALL: [(Bucket, &'static str); Self::COUNT] = [
        (Bucket::SlstmCellFwd, "sLSTM cell"),
        (Bucket::SlstmCellBwd, "sLSTM cell"),
        (Bucket::MlstmCellFwd, "mLSTM cell"),
        (Bucket::MlstmCellBwd, "mLSTM cell"),
        (Bucket::FfnFwd, "SwiGLU FFN"),
        (Bucket::FfnBwd, "SwiGLU FFN"),
        (Bucket::SlstmCopyFwd, "sLSTM copies"),
        (Bucket::SlstmGemmFwd, "sLSTM gemm"),
        (Bucket::SlstmLoopFwd, "sLSTM T-loop"),
        (Bucket::SlstmCopyBwd, "sLSTM copies"),
        (Bucket::SlstmGemmBwd, "sLSTM gemm"),
        (Bucket::SlstmLoopBwd, "sLSTM T-loop"),
        (Bucket::KronCellFwd, "KronLSTM cell"),
        (Bucket::KronCellBwd, "KronLSTM cell"),
    ];

    /// Whether `GPU_PHASE=1` turned phase timing on.
    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("GPU_PHASE").as_deref() == Ok("1"))
    }

    /// Start or stop accumulating, so a caller can skip warmup iterations.
    pub fn set_recording(on: bool) {
        RECORDING.store(on, Ordering::Relaxed);
    }

    /// Clear every bucket.
    pub fn reset_all() {
        for a in &NS {
            a.store(0, Ordering::Relaxed);
        }
    }

    /// Attribute `ns` to this bucket while recording.
    pub fn add(self, ns: u64) {
        if RECORDING.load(Ordering::Relaxed) {
            NS[self as usize].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// Nanoseconds accumulated in this bucket.
    pub fn get(self) -> u64 {
        NS[self as usize].load(Ordering::Relaxed)
    }

    /// Time `f`, attributing it to this bucket. Synchronizes on both sides, so the measured
    /// span is real device time rather than submission time.
    pub fn timed<R>(self, gpu: &Gpu, f: impl FnOnce() -> R) -> R {
        if !Self::enabled() {
            return f();
        }
        gpu.stream.synchronize().expect("sync");
        let t0 = std::time::Instant::now();
        let r = f();
        gpu.stream.synchronize().expect("sync");
        self.add(t0.elapsed().as_nanos() as u64);
        r
    }
}
