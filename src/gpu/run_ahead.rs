//! A bound on how far the host queues work ahead of the device.
//!
//! When the host outruns the device, the driver's launch queue fills and every further
//! `cuLaunchKernel` / `cuGraphLaunch` waits for room by spinning on `sched_yield`. The
//! context's blocking-sync flag does not reach that wait, so an unbounded run keeps one
//! CPU core busy for most of every window. Waiting on an event created with
//! `CU_EVENT_BLOCKING_SYNC` parks the thread instead.
//!
//! Each mark waits for the previous one, so the host is never more than two marks
//! ahead. Marks sit where at least ~8 ms of device work is still queued behind the
//! awaited one: waking a parked thread costs up to a millisecond (deep C-state exit).
use cudarc::driver::CudaEvent;

use super::Gpu;

/// Decoder groups between two marks: one group is ~2.6 ms of device work, and the host
/// prepares groups nearly as fast as the device runs them, so a wake-up per group
/// would land on the critical path.
const GROUPS_PER_MARK: usize = 4;

pub struct RunAhead {
    last: CudaEvent,
}

impl RunAhead {
    pub fn new(gpu: &Gpu) -> Self {
        let last = gpu
            .context
            .new_event(Gpu::HOST_WAIT_EVENT)
            .expect("run-ahead: event");
        Self { last }
    }

    /// Wait until the device reaches the previous mark, then mark the work queued so
    /// far. Never call inside a stream capture.
    pub fn mark(&mut self, gpu: &Gpu) {
        debug_assert!(!super::graph::Graphs::capturing(), "run-ahead: mark inside a capture");
        // An event that was never recorded is complete.
        self.last.synchronize().expect("run-ahead: wait");
        self.last.record(&gpu.stream).expect("run-ahead: record");
    }

    /// [`mark`](Self::mark) after every [`GROUPS_PER_MARK`]-th decoder group; `g` is
    /// the index of the group just queued.
    pub fn group_queued(&mut self, gpu: &Gpu, g: usize) {
        if (g + 1) % GROUPS_PER_MARK == 0 {
            self.mark(gpu);
        }
    }
}
