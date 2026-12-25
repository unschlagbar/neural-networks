//! CUDA-graph replay of the encoder and decoder stack passes and of the backbone
//! sweep. A pass's launches are fixed by its key: its shape, the addresses it is
//! handed, and the host-side flags that pick its kernels (`Block::sweep_parts`).
//! Everything else it touches lives in buffers that outlast the pass.
//!
//! A graph holds raw device addresses, so it is valid exactly as long as nothing it
//! addresses has been freed. Every device free on the training path is counted
//! ([`Graphs::freed`]), and a [`Graphs`] drops all its graphs whenever the count moved. A
//! warm training window frees nothing, so graphs replay from the second window on.
//! The bf16 weight caches a replay reads are restaged by the caller whenever a
//! weight changed.
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::sys;

use super::Gpu;

/// Keys a [`Graphs`] keeps; past it the least recently used go. A stack has one key
/// per pass and rectangle, ~250 rectangles times 2 passes.
const MAX_SLOTS: usize = 1024;

/// What the code around a block call is doing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Sweep {
    /// Running its launches, eagerly or under capture.
    Off,
    /// Its graph was launched: block calls only advance their host-side state.
    Dry,
}

impl Sweep {
    /// The calling thread's sweep state.
    pub fn current() -> Self {
        SWEEP.with(|s| s.get())
    }

    fn set(self) {
        SWEEP.with(|c| c.set(self));
    }
}

static FREES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static SWEEP: std::cell::Cell<Sweep> = const { std::cell::Cell::new(Sweep::Off) };
    /// A capture is open on this thread.
    static CAPTURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The open capture allocated: its graph would allocate on every launch.
    static DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What one pass does.
pub enum Plan {
    /// Run its launches.
    Eager,
    /// Run its launches under capture and keep the graph.
    Capture(u64),
    /// Launch the stored graph; the pass only advances host-side state.
    Replay(u64),
}

/// Outcomes of the passes planned so far.
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub eager: usize,
    pub captured: usize,
    pub replayed: usize,
    /// Captures that allocated, run once and not kept.
    pub dirty: usize,
    /// Times every graph was dropped because memory was freed.
    pub dropped: usize,
}

struct Slot {
    exec: Option<Exec>,
    /// Plans of this key since it was last dropped.
    seen: usize,
    /// The window this key was last planned in.
    last: u64,
}

/// The graphs of one kind of pass, by key.
#[derive(Default)]
pub struct Graphs {
    slots: HashMap<u64, Slot>,
    /// [`frees`](Self::frees) when the stored graphs were captured.
    epoch: u64,
    window: u64,
    stats: Stats,
}

impl Graphs {
    /// With `NN_NO_GRAPHS` set every pass runs eagerly. A graphed run must match it bit
    /// for bit; a difference means a replay read a stale address or argument.
    pub fn disabled() -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OFF.get_or_init(|| std::env::var_os("NN_NO_GRAPHS").is_some())
    }

    /// A capture is open on this thread.
    pub fn capturing() -> bool {
        CAPTURING.with(|c| c.get())
    }

    /// Count a device free: every stored graph may address the freed memory.
    pub fn freed() {
        FREES.fetch_add(1, Ordering::Relaxed);
    }

    /// Device frees since the start.
    pub fn frees() -> u64 {
        FREES.load(Ordering::Relaxed)
    }

    /// Call before every device allocation.
    pub fn before_alloc() {
        assert!(Sweep::current() != Sweep::Dry, "graph: allocation in a replayed call");
        if CAPTURING.with(|c| c.get()) {
            DIRTY.with(|d| d.set(true));
        }
    }

    /// Start a window: drop the least recently used keys past [`MAX_SLOTS`].
    pub fn window_start(&mut self) {
        self.window += 1;
        while self.slots.len() > MAX_SLOTS {
            let oldest = *self.slots.iter().min_by_key(|(_, s)| s.last).expect("non-empty").0;
            self.slots.remove(&oldest);
        }
    }

    /// The plan for a pass whose launches are fixed by `parts`. A key's first pass
    /// runs eagerly: it may still create the buffers later passes reuse.
    pub fn plan(&mut self, parts: &[u64]) -> Plan {
        if Self::disabled() {
            self.stats.eager += 1;
            return Plan::Eager;
        }
        if Self::frees() != self.epoch {
            if !self.slots.is_empty() {
                self.stats.dropped += 1;
            }
            self.slots.clear();
            self.epoch = Self::frees();
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        parts.hash(&mut h);
        let key = h.finish();
        let slot = self.slots.entry(key).or_insert(Slot { exec: None, seen: 0, last: 0 });
        slot.seen += 1;
        slot.last = self.window;
        if slot.exec.is_some() {
            self.stats.replayed += 1;
            Plan::Replay(key)
        } else if slot.seen == 1 {
            self.stats.eager += 1;
            Plan::Eager
        } else {
            self.stats.captured += 1;
            Plan::Capture(key)
        }
    }

    /// Run one pass under `plan`. `body` issues its launches; after a replay it runs
    /// with [`Sweep::Dry`] and only advances host-side state.
    pub fn run(&mut self, gpu: &Gpu, plan: Plan, body: impl FnOnce()) {
        match plan {
            Plan::Eager => body(),
            Plan::Capture(key) => {
                let epoch = Self::frees();
                Exec::begin_capture(gpu);
                body();
                let exec = Exec::end_capture(gpu);
                exec.launch(gpu);
                // A free inside the pass may already have moved something it addressed.
                if DIRTY.with(|d| d.replace(false)) || Self::frees() != epoch {
                    self.stats.dirty += 1;
                } else if let Some(slot) = self.slots.get_mut(&key) {
                    slot.exec = Some(exec);
                }
            }
            Plan::Replay(key) => {
                let slot = self.slots.get(&key).expect("graph: replay of an unknown key");
                slot.exec.as_ref().expect("graph: replay without a capture").launch(gpu);
                Sweep::Dry.set();
                body();
                Sweep::Off.set();
            }
        }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
}

/// An instantiated graph.
struct Exec(sys::CUgraphExec);

impl Drop for Exec {
    fn drop(&mut self) {
        // SAFETY: instantiated by `end_capture` and destroyed only here.
        unsafe { sys::cuGraphExecDestroy(self.0) };
    }
}

impl Exec {
    fn launch(&self, gpu: &Gpu) {
        let launch = || unsafe { sys::cuGraphLaunch(self.0, gpu.stream.cu_stream()) };
        let r = Self::retry_oom(gpu, launch);
        Self::check(r, "launch");
    }

    /// Run `f`; if it runs out of device memory, hand the pool's cached free memory
    /// back to the driver and run it once more. A graph's instantiation and first
    /// launch take memory outside the stream-ordered pool, and the pool keeps what it
    /// once held (`MemPool::keep_cached`), so late in a run that memory may all be the
    /// pool's.
    fn retry_oom(gpu: &Gpu, mut f: impl FnMut() -> sys::CUresult) -> sys::CUresult {
        let r = f();
        if r != sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
            return r;
        }
        eprintln!("graph: out of memory outside the pool; trimming the pool and retrying");
        gpu.trim_pool();
        f()
    }

    fn check(r: sys::CUresult, what: &str) {
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "graph: {what}: {r:?}");
    }

    /// Open a capture on the stream; the launches until
    /// [`end_capture`](Self::end_capture) become the graph.
    fn begin_capture(gpu: &Gpu) {
        let r = unsafe {
            sys::cuStreamBeginCapture_v2(
                gpu.stream.cu_stream(),
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            )
        };
        Self::check(r, "begin capture");
        CAPTURING.with(|c| c.set(true));
        DIRTY.with(|d| d.set(false));
    }

    /// End the capture begun by [`begin_capture`](Self::begin_capture) and
    /// instantiate it.
    fn end_capture(gpu: &Gpu) -> Self {
        CAPTURING.with(|c| c.set(false));
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(gpu.stream.cu_stream(), &mut graph) };
        Self::check(r, "end capture");
        assert!(!graph.is_null(), "graph: capture produced no graph");
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let instantiate = || unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        let r = Self::retry_oom(gpu, instantiate);
        // SAFETY: the instantiated graph keeps no reference to its template.
        unsafe { sys::cuGraphDestroy(graph) };
        Self::check(r, "instantiate");
        Exec(exec)
    }
}
