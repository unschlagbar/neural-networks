//! CUDA-graph replay of the offloaded backbone blocks' calls. A block call is ~30
//! launches whose kernels and arguments repeat exactly from one window to the next
//! (same shapes, fixed arena/slot/frame addresses, resets read from a device mask), so
//! after warmup each `(phase, call ordinal, buffers)` key is captured, checked against a
//! second capture, and from then on replayed with one `cuGraphLaunch` instead of running
//! the host side at all. Every [`VERIFY_EVERY`]-th use captures again and compares.
//! A key is instantiated once: a capture that hashes the same launches the existing
//! graph, so no device memory is taken after warmup (a graph's first launch allocates
//! outside the memory pool, and late in a run the pool may hold all of it).
//! The encoder and decoder stack passes go through [`StackGraphs`] instead.
//! `GPU_NO_GRAPHS=1` turns it off.
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use cudarc::driver::sys;

use super::Gpu;

/// Replays between two verifying captures of the same key.
const VERIFY_EVERY: usize = 64;

/// Keys one block keeps at most; past it the least recently used go first. A block
/// has about ten in steady state.
const MAX_SLOTS: usize = 32;

/// Captures with an allocation inside after which a key stays eager.
const MAX_UNCLEAN: u8 = 2;

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GPU_NO_GRAPHS").is_err())
}

/// What the backbone sweep around a block call is doing. A whole sweep is one graph
/// (see `Hierarchical`); its block calls then neither plan graphs of their own nor,
/// when it replays, launch anything.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Sweep {
    /// No sweep graph: block calls plan their own.
    Off,
    /// The sweep is being captured: block calls run their host side.
    Capturing,
    /// The sweep's graph was launched: block calls only advance their host-side state.
    Dry,
}

thread_local! {
    static SWEEP: std::cell::Cell<Sweep> = const { std::cell::Cell::new(Sweep::Off) };
    /// A [`StackGraphs`] capture is open on this thread.
    static STACK_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Call before every device allocation. Every buffer a stack pass uses is allocated
/// before its first graph (`Hierarchical::reserve_stacks`), so one allocated inside a
/// pass may move under a stored graph: stack graphs go off for good. An open capture
/// is ended here, since allocating inside one is an error, and what it recorded so far
/// is launched; the rest of the pass runs eagerly.
pub fn before_alloc(gpu: &Gpu) {
    assert!(sweep() != Sweep::Dry, "graph: allocation in a replayed call");
    if IN_STACK.with(|s| s.get()) && !STACKS_OFF.with(|o| o.replace(true)) {
        eprintln!(
            "graph: an encoder/decoder stack pass allocated after reserve_stacks; \
             its graphs are off from here on"
        );
    }
    if STACK_OPEN.with(|o| o.replace(false)) {
        end_capture(gpu).instantiate(gpu).launch(gpu);
    }
}

pub fn sweep() -> Sweep {
    SWEEP.with(|s| s.get())
}

pub fn set_sweep(s: Sweep) {
    SWEEP.with(|c| c.set(s));
}

/// Run `f`; if it runs out of device memory, hand the pool's cached free memory back
/// to the driver and run it once more. A graph's instantiation and first launch take
/// memory outside the stream-ordered pool, and the pool keeps what it once held
/// (`keep_pool_cached`), so late in a run that memory may all be the pool's.
fn retry_oom(gpu: &Gpu, mut f: impl FnMut() -> sys::CUresult) -> sys::CUresult {
    let r = f();
    if r != sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        return r;
    }
    eprintln!("graph: out of memory outside the pool; trimming the pool and retrying");
    super::trim_pool(gpu);
    f()
}

fn check(r: sys::CUresult, what: &str) {
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "graph: {what}: {r:?}");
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
        let r = retry_oom(gpu, || unsafe { sys::cuGraphLaunch(self.0, gpu.stream.cu_stream()) });
        check(r, "launch");
    }
}

#[derive(Default)]
struct Slot {
    /// The last capture, instantiated.
    exec: Option<Exec>,
    /// Node hash of the last capture, known padding bytes zeroed.
    hash: u64,
    /// The last capture's nodes, to tell a real change from padding.
    nodes: Vec<Node>,
    /// Two consecutive captures matched.
    verified: bool,
    replays: usize,
    /// Calls seen, for the warmup.
    seen: usize,
    /// The window this key was last planned in.
    last: u64,
    /// Captures that allocated inside the call.
    unclean: u8,
}

/// What the next call of a key does.
pub enum Plan {
    /// Run the host side normally.
    Eager,
    /// Run the host side under stream capture, then [`GraphCache::captured`].
    Capture(u64),
    /// Launch the stored graph instead: [`GraphCache::replay`].
    Replay(u64),
}

/// One block's captured calls.
#[derive(Default)]
pub struct GraphCache {
    slots: HashMap<u64, Slot>,
    /// Calls this window per phase (forward, backward).
    ordinal: [usize; 2],
    /// Weight-cache generation at this block's last host-side forward.
    staged: Option<u64>,
    /// Windows started, for the least-recently-used order.
    window: u64,
}

impl GraphCache {
    /// Number the next window's calls from zero again.
    pub fn window_start(&mut self) {
        self.ordinal = [0, 0];
        self.window += 1;
        while self.slots.len() > MAX_SLOTS {
            let oldest = *self.slots.iter().min_by_key(|(_, s)| s.last).expect("non-empty").0;
            self.slots.remove(&oldest);
        }
    }

    /// Count a call that runs eagerly without asking for a plan, so the ordinals of the
    /// calls after it stay what they are in a full window.
    pub fn skip(&mut self, backward: bool) {
        self.ordinal[usize::from(backward)] += 1;
    }

    /// The plan for this call. `parts` are everything the call's launches depend on
    /// besides the call ordinal; `weight_gen` is the block's weight-cache generation,
    /// which forces a host-side forward (it restages) whenever it moved.
    pub fn plan(&mut self, backward: bool, parts: &[u64], weight_gen: u64) -> Plan {
        let ord = self.ordinal[usize::from(backward)];
        self.ordinal[usize::from(backward)] += 1;
        if !enabled() {
            return Plan::Eager;
        }
        if !backward && self.staged != Some(weight_gen) {
            self.staged = Some(weight_gen);
            return Plan::Eager;
        }
        if self.staged != Some(weight_gen) {
            return Plan::Eager;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (backward, ord, parts).hash(&mut h);
        let key = h.finish();
        let slot = self.slots.entry(key).or_default();
        slot.seen += 1;
        slot.last = self.window;
        // First sight: buffers are still being created on first use.
        if slot.seen == 1 || slot.unclean >= MAX_UNCLEAN {
            return Plan::Eager;
        }
        if slot.verified && slot.exec.is_some() && slot.replays % VERIFY_EVERY != VERIFY_EVERY - 1 {
            return Plan::Replay(key);
        }
        Plan::Capture(key)
    }

    /// Launch the stored graph of `key`.
    pub fn replay(&mut self, gpu: &Gpu, key: u64) {
        let slot = self.slots.get_mut(&key).expect("graph: replay of an unknown key");
        slot.replays += 1;
        slot.exec.as_ref().expect("graph: replay without a capture").launch(gpu);
    }

    /// End the capture of `key`, run it, and keep it for replay once it matches the
    /// previous capture.
    pub fn captured(&mut self, gpu: &Gpu, key: u64) {
        let slot = self.slots.get_mut(&key).expect("graph: capture of an unknown key");
        slot.captured(gpu);
    }
}

/// Stack-pass keys kept; past it the least recently used go. A key is one pass at one
/// rectangle, and `word_groups::rectangles` has ~250 of them, times 4 passes.
const STACK_SLOTS: usize = 1024;

/// Replays of a stack pass between two verifying captures.
const STACK_VERIFY_EVERY: usize = 256;

/// Graphs of the encoder and decoder stack passes, replayed like the backbone's. A
/// group's rectangle has one of a fixed set of shapes per word length (see
/// `word_groups`), so a pass at one shape repeats exactly from group to group and
/// window to window. What makes a replay valid besides its key: every buffer the pass
/// uses exists before its first graph and never moves (`Hierarchical::reserve_stacks`;
/// [`before_alloc`] turns stack graphs off otherwise), and the bf16 weight caches are
/// restaged before a pass whenever a weight changed (`Hierarchical::run_stack`).
#[derive(Default)]
pub struct StackGraphs {
    slots: HashMap<u64, Slot>,
    window: u64,
    stats: StackStats,
}

/// Outcomes of stack-pass calls since the start.
#[derive(Default, Clone, Copy, Debug)]
pub struct StackStats {
    pub eager: usize,
    pub captured: usize,
    pub replayed: usize,
    /// Captures an allocation ended early.
    pub broken: usize,
}

thread_local! {
    /// A stack pass is running on this thread.
    static IN_STACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A stack pass allocated: see [`before_alloc`].
    static STACKS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl StackGraphs {
    /// Number the next window for the least-recently-used order, dropping the oldest
    /// keys past [`STACK_SLOTS`].
    pub fn window_start(&mut self) {
        self.window += 1;
        while self.slots.len() > STACK_SLOTS {
            let oldest = *self.slots.iter().min_by_key(|(_, s)| s.last).expect("non-empty").0;
            self.slots.remove(&oldest);
        }
    }

    /// The plan for one pass. `parts` are everything its launches depend on.
    pub fn plan(&mut self, backward: bool, parts: &[u64]) -> Plan {
        if !enabled() || sweep() != Sweep::Off || STACKS_OFF.with(|o| o.get()) {
            self.stats.eager += 1;
            return Plan::Eager;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (backward, parts).hash(&mut h);
        let key = h.finish();
        let slot = self.slots.entry(key).or_default();
        slot.seen += 1;
        slot.last = self.window;
        // First sight runs eagerly, like every other key's.
        if slot.seen == 1 || slot.unclean >= MAX_UNCLEAN {
            self.stats.eager += 1;
            return Plan::Eager;
        }
        if slot.verified
            && slot.exec.is_some()
            && slot.replays % STACK_VERIFY_EVERY != STACK_VERIFY_EVERY - 1
        {
            self.stats.replayed += 1;
            return Plan::Replay(key);
        }
        self.stats.captured += 1;
        Plan::Capture(key)
    }

    /// Run one stack pass under `plan`: `body` issues its launches, or with
    /// [`Sweep::Dry`] only advances the blocks' host-side state after a replay.
    pub fn run(&mut self, gpu: &Gpu, plan: Plan, body: impl FnOnce()) {
        IN_STACK.with(|s| s.set(true));
        match plan {
            Plan::Eager => body(),
            Plan::Capture(key) => {
                set_sweep(Sweep::Capturing);
                begin_capture(gpu);
                STACK_OPEN.with(|o| o.set(true));
                body();
                set_sweep(Sweep::Off);
                if STACK_OPEN.with(|o| o.replace(false)) {
                    let slot = self.slots.get_mut(&key).expect("graph: capture of an unknown key");
                    slot.captured(gpu);
                } else {
                    self.stats.broken += 1;
                }
            }
            Plan::Replay(key) => {
                let slot = self.slots.get_mut(&key).expect("graph: replay of an unknown key");
                slot.replays += 1;
                slot.exec.as_ref().expect("graph: replay without a capture").launch(gpu);
                set_sweep(Sweep::Dry);
                body();
                set_sweep(Sweep::Off);
            }
        }
        IN_STACK.with(|s| s.set(false));
    }

    pub fn stats(&self) -> StackStats {
        self.stats
    }
}

impl Slot {
    /// End the capture of this slot's key, run it, and keep it for replay once it
    /// matches the previous capture.
    fn captured(&mut self, gpu: &Gpu) {
        let graph = end_capture(gpu);
        // SAFETY: `graph` is the capture just ended, destroyed below.
        let (nodes, clean) = unsafe { read_graph(graph.0) };
        let mut hash = masked_hash(&nodes);
        if clean && hash != self.hash && self.exec.is_some() && learn_padding(&self.nodes, &nodes) {
            hash = masked_hash(&nodes);
            self.hash = masked_hash(&self.nodes);
        }
        self.nodes = nodes;
        if clean && self.hash == hash && let Some(exec) = &self.exec {
            exec.launch(gpu);
            self.verified = true;
            self.replays += 1;
            return;
        }
        let exec = graph.instantiate(gpu);
        exec.launch(gpu);
        if !clean {
            self.unclean += 1;
            self.exec = None;
            self.verified = false;
            self.hash = 0;
            return;
        }
        if self.verified {
            eprintln!("graph: a verified call changed between captures; re-verifying");
        }
        self.verified = false;
        self.hash = hash;
        self.replays += 1;
        self.exec = Some(exec);
    }
}

pub fn begin_capture(gpu: &Gpu) {
    let r = unsafe {
        sys::cuStreamBeginCapture_v2(
            gpu.stream.cu_stream(),
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
        )
    };
    check(r, "begin capture");
}

/// A captured, not yet instantiated graph.
struct Captured(sys::CUgraph);

impl Drop for Captured {
    fn drop(&mut self) {
        // SAFETY: produced by `end_capture` and destroyed only here.
        unsafe { sys::cuGraphDestroy(self.0) };
    }
}

impl Captured {
    fn instantiate(&self, gpu: &Gpu) -> Exec {
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r = retry_oom(gpu, || unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, self.0, 0) });
        check(r, "instantiate");
        Exec(exec)
    }
}

/// End the capture begun by [`begin_capture`].
fn end_capture(gpu: &Gpu) -> Captured {
    let mut graph: sys::CUgraph = std::ptr::null_mut();
    check(unsafe { sys::cuStreamEndCapture(gpu.stream.cu_stream(), &mut graph) }, "end capture");
    assert!(!graph.is_null(), "graph: capture produced no graph");
    Captured(graph)
}

/// One graph node as the verification compares it.
#[derive(Clone, PartialEq, Eq)]
struct Node {
    /// Node type, and for a kernel its function, grid, block and shared memory; for a
    /// memset or memcpy every parameter.
    head: Vec<u64>,
    /// A kernel's function, `0` for other nodes.
    func: usize,
    /// A kernel's argument bytes, in parameter order.
    args: Vec<u8>,
}

thread_local! {
    /// Per kernel function, the argument bytes known to be struct padding: bytes the
    /// kernel never reads, which cuBLAS leaves uninitialized, so they differ between
    /// two otherwise identical launches.
    static PADDING: std::cell::RefCell<HashMap<usize, Vec<usize>>> = std::cell::RefCell::new(HashMap::new());
}

/// Every node of `graph` in node order, and whether there is no allocation or free
/// node among them.
unsafe fn read_graph(graph: sys::CUgraph) -> (Vec<Node>, bool) {
    let mut n: usize = 0;
    check(unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut n) }, "node count");
    let mut handles = vec![std::ptr::null_mut(); n];
    check(unsafe { sys::cuGraphGetNodes(graph, handles.as_mut_ptr(), &mut n) }, "nodes");
    let mut clean = true;
    let nodes = handles
        .iter()
        .map(|&node| {
            let mut ty = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            check(unsafe { sys::cuGraphNodeGetType(node, &mut ty) }, "node type");
            let mut out = Node { head: vec![ty as u64], func: 0, args: Vec::new() };
            match ty {
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => unsafe { read_kernel(node, &mut out) },
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMSET => {
                    let mut p: sys::CUDA_MEMSET_NODE_PARAMS = unsafe { std::mem::zeroed() };
                    check(unsafe { sys::cuGraphMemsetNodeGetParams(node, &mut p) }, "memset params");
                    out.head.extend([p.dst, p.value as u64, p.elementSize as u64]);
                    out.head.extend([p.width as u64, p.height as u64, p.pitch as u64]);
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY => {
                    // Its enum fields have no zero value; the driver fills every field.
                    let mut p = std::mem::MaybeUninit::<sys::CUDA_MEMCPY3D>::uninit();
                    check(unsafe { sys::cuGraphMemcpyNodeGetParams(node, p.as_mut_ptr()) }, "memcpy params");
                    let p = unsafe { p.assume_init() };
                    out.head.extend([p.srcHost as u64, p.srcDevice, p.dstHost as u64, p.dstDevice]);
                    out.head.extend([p.srcMemoryType as u64, p.dstMemoryType as u64]);
                    out.head.extend([p.WidthInBytes as u64, p.Height as u64, p.Depth as u64]);
                }
                sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_ALLOC
                | sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_FREE => clean = false,
                _ => {}
            }
            out
        })
        .collect();
    (nodes, clean)
}

unsafe fn read_kernel(node: sys::CUgraphNode, out: &mut Node) {
    let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
    check(unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut p) }, "kernel params");
    out.func = p.func as usize;
    out.head.extend([p.func as u64, p.gridDimX as u64, p.gridDimY as u64, p.gridDimZ as u64]);
    out.head.extend([p.blockDimX as u64, p.blockDimY as u64, p.blockDimZ as u64, p.sharedMemBytes as u64]);
    if p.kernelParams.is_null() {
        if !p.extra.is_null() {
            out.args.extend_from_slice(unsafe { extra_buffer(p.extra) });
        }
        return;
    }
    for i in 0.. {
        let (mut off, mut size) = (0usize, 0usize);
        if unsafe { sys::cuFuncGetParamInfo(p.func, i, &mut off, &mut size) } != sys::CUresult::CUDA_SUCCESS {
            break;
        }
        let arg = unsafe { *p.kernelParams.add(i) } as *const u8;
        out.args.extend_from_slice(unsafe { std::slice::from_raw_parts(arg, size) });
    }
}

/// Hash of `nodes` with every known padding byte read as zero.
fn masked_hash(nodes: &[Node]) -> u64 {
    PADDING.with(|pad| {
        let pad = pad.borrow();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for node in nodes {
            node.head.hash(&mut h);
            match pad.get(&node.func) {
                Some(skip) => {
                    let mut args = node.args.clone();
                    let n = args.len();
                    for &i in skip.iter().filter(|&&i| i < n) {
                        args[i] = 0;
                    }
                    args.hash(&mut h);
                }
                None => node.args.hash(&mut h),
            }
        }
        h.finish()
    })
}

/// Whether `old` and `new` differ only in struct padding of library kernels, learning
/// those bytes if so. Padding is accepted only where it can be nothing else: inside a
/// cuBLAS/CUTLASS kernel (a C++ name; ours are `extern "C"`), confined to the upper
/// half of one 8-byte-aligned word per node, with every other byte of every node equal.
/// A changed pointer or size differs in its low bytes, and a changed launch sequence
/// differs in its nodes, so neither passes.
fn learn_padding(old: &[Node], new: &[Node]) -> bool {
    if old.len() != new.len() {
        return false;
    }
    let mut learned = Vec::new();
    for (a, b) in old.iter().zip(new) {
        if a.head != b.head || a.args.len() != b.args.len() {
            return false;
        }
        let diff: Vec<usize> = (0..a.args.len()).filter(|&i| a.args[i] != b.args[i]).collect();
        let Some(&first) = diff.first() else { continue };
        let word = first / 8 * 8 + 4;
        if first < word || diff.iter().any(|&i| i < word || i >= word + 4) {
            return false;
        }
        // SAFETY: `func` is a live function handle from the capture.
        let name = unsafe { func_name(a.func) };
        if !name.starts_with("_Z") {
            return false;
        }
        learned.push((a.func, word, name));
    }
    if learned.is_empty() {
        return false;
    }
    PADDING.with(|pad| {
        let mut pad = pad.borrow_mut();
        for (func, word, name) in learned {
            let skip = pad.entry(func).or_default();
            if !skip.contains(&word) {
                eprintln!("graph: ignoring padding bytes {word}..{} of {name}", word + 4);
                skip.extend(word..word + 4);
            }
        }
    });
    true
}

unsafe fn func_name(func: usize) -> String {
    let mut name: *const std::ffi::c_char = std::ptr::null();
    unsafe { sys::cuFuncGetName(&mut name, func as sys::CUfunction) };
    if name.is_null() {
        return String::new();
    }
    unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().chars().take(80).collect()
}

/// The argument buffer of a kernel launched through `extra` (`CU_LAUNCH_PARAM_BUFFER_*`).
unsafe fn extra_buffer(extra: *mut *mut std::ffi::c_void) -> &'static [u8] {
    let (mut ptr, mut size) = (std::ptr::null::<u8>(), 0usize);
    let mut i = 0;
    loop {
        match unsafe { *extra.add(i) } as usize {
            0 => break,
            1 => ptr = unsafe { *extra.add(i + 1) } as *const u8,
            2 => size = unsafe { *(*extra.add(i + 1) as *const usize) },
            _ => {}
        }
        i += 2;
    }
    if ptr.is_null() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr, size) }
}

