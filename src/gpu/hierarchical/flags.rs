//! Diagnostic switches read from the environment, and the per-phase timer they turn on.

use super::Hierarchical;
use crate::gpu::{GTensor, Gpu};
use std::range::Range;
use std::time::{Duration, Instant};

/// Per-phase stopwatch for a window, silent unless `GPU_PROF` or `GPU_MEM` is set.
///
/// Each [`mark`](PhaseTimer::mark) syncs the stream, so it must stay off in a real run.
pub(super) struct PhaseTimer {
    pub(super) prof: bool,
    pub(super) mem: bool,
    pub(super) t0: Instant,
    /// Spans that occur more than once per window (the decoder runs one length group
    /// at a time, forward and backward interleaved), summed and printed once.
    pub(super) acc: Vec<(&'static str, Duration)>,
}

impl PhaseTimer {
    pub(super) fn new(flags: &Flags) -> Self {
        Self {
            prof: flags.prof,
            mem: flags.mem,
            t0: Instant::now(),
            acc: Vec::new(),
        }
    }

    /// Restart the clock at the top of a window.
    pub(super) fn reset(&mut self) {
        self.t0 = Instant::now();
    }

    /// Attribute the span since the last mark to `name` without printing it yet.
    pub(super) fn accum(&mut self, gpu: &Gpu, name: &'static str) {
        if !(self.prof || self.mem) {
            return;
        }
        gpu.stream.synchronize().expect("sync");
        let dt = self.t0.elapsed();
        match self.acc.iter_mut().find(|(n, _)| *n == name) {
            Some((_, d)) => *d += dt,
            None => self.acc.push((name, dt)),
        }
        self.t0 = Instant::now();
    }

    /// Print and clear everything [`accum`](Self::accum) has collected.
    pub(super) fn flush(&mut self) {
        for (name, dt) in std::mem::take(&mut self.acc) {
            println!("  {name:<22} {dt:>8.1?}");
        }
    }

    pub(super) fn mark(&mut self, gpu: &Gpu, name: &str) {
        if !(self.prof || self.mem) {
            return;
        }
        gpu.stream.synchronize().expect("sync");
        let mut line = format!("  {name:<22} {:>8.1?}", self.t0.elapsed());
        if self.mem {
            let (free, total) = cudarc::driver::result::mem_get_info().expect("mem_get_info");
            line.push_str(&format!(
                "  |  driver {:>6.0} MB  live {:>6.0} MB",
                (total - free) as f64 / 1e6,
                gpu.pool_used_mb().unwrap_or(f64::NAN)
            ));
        }
        println!("{line}");
        self.t0 = Instant::now();
    }
}

/// Diagnostic switches from the environment, and the offload setting.
#[derive(Clone, Copy, Default)]
pub(super) struct Flags {
    /// `GPU_PROF=1` — per-phase timings (each mark syncs the stream).
    pub(super) prof: bool,
    /// `GPU_MEM=1` — device memory in use after each phase.
    pub(super) mem: bool,
    /// Park the backbone's saved activations in host memory between forward and
    /// backward, trading (overlapped) PCIe for device memory. Evaluation turns it
    /// off with [`Hierarchical::set_offload`].
    pub(super) offload: bool,
    /// `GPU_HASH=1` — bit-exact checksums of the stage outputs (see [`Flags::hash`]).
    pub(super) hash: bool,
}

impl Flags {
    pub(super) fn from_env() -> Self {
        Self {
            prof: std::env::var("GPU_PROF").is_ok(),
            mem: std::env::var("GPU_MEM").is_ok(),
            offload: true,
            hash: std::env::var("GPU_HASH").is_ok(),
        }
    }

    /// Print a bit-exact checksum of `t` under `GPU_HASH`. Hashes the raw bits, so a
    /// one-ULP difference shows. Blocking D2H, debug only.
    pub(super) fn hash(&self, gpu: &Gpu, name: &str, t: &GTensor<f32>) {
        if !self.hash {
            return;
        }
        let h = t.to_host(gpu);
        let mut acc = 0xcbf29ce484222325u64;
        for v in h.data.iter() {
            acc = (acc ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        let sum: f64 = h.data.iter().map(|&v| v as f64).sum();
        println!(
            "  #{name:<10} {acc:#018x}  n={:<8} sum={sum:+.9e}",
            h.data.len()
        );
    }
}

impl Hierarchical {
    /// Print the window's actual shape under `GPU_MEM`.
    pub(super) fn log_window_shape(&self, tokens: &[usize], words: &[Range<usize>]) {
        let mut hist = [0usize; crate::config::MAX_WORD_BYTES + 2];
        for w in words.iter() {
            hist[(w.end - w.start).min(hist.len() - 1)] += 1;
        }
        let widest = hist.iter().rposition(|&c| c > 0).unwrap_or(0);
        let lengths = hist.iter().filter(|&&c| c > 0).count();
        println!(
            "  window: {} words, {} tokens, longest {widest}, {lengths} lengths",
            words.len(),
            tokens.len()
        );
    }
}
