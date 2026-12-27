//! One contiguous device allocation holding every parameter of a model.

use std::io::{self, Read, Write};

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use super::temp::TempCache;
use super::{GTensor, Gpu};
use crate::checkpoint::ArenaExtent;
use crate::cpu::optim::AdamCfg;

/// Moment bytes staged through host memory per copy when saving or loading.
const MOMENT_CHUNK: usize = 64 << 20;

/// How the optimizer treats a parameter.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum ParamKind {
    Decay,
    NoDecay,
    /// Never stepped, though its gradient is still accumulated and cleared: the
    /// decoder's logit head keeps a bias at its zero init so it stays equivalent to
    /// the `LinearNoBias` it exports as.
    Frozen,
}

/// One parameter with the three tensors AdamW keeps alongside it.
pub struct ParamSlot<'a> {
    pub param: &'a mut GTensor<f32>,
    pub grad: &'a mut GTensor<f32>,
    pub m: &'a mut GTensor<f32>,
    pub v: &'a mut GTensor<f32>,
    pub kind: ParamKind,
}

impl<'a> ParamSlot<'a> {
    pub fn new(
        param: &'a mut GTensor<f32>,
        grad: &'a mut GTensor<f32>,
        m: &'a mut GTensor<f32>,
        v: &'a mut GTensor<f32>,
        kind: ParamKind,
    ) -> Self {
        Self {
            param,
            grad,
            m,
            v,
            kind,
        }
    }

    /// The slot's tensors by arena buffer: 0 parameter, 1 gradient, 2 `m`, 3 `v`.
    fn role_mut(&mut self, role: usize) -> &mut GTensor<f32> {
        match role {
            0 => self.param,
            1 => self.grad,
            2 => self.m,
            _ => self.v,
        }
    }

    /// Step each slot with its own launch, clearing the gradients.
    pub fn step_all(gpu: &Gpu, slots: &mut [ParamSlot<'_>], cfg: &AdamCfg) {
        for s in slots {
            if s.kind != ParamKind::Frozen {
                if s.m.is_empty() {
                    let dims = s.param.dims().to_vec();
                    *s.m = GTensor::zeros(gpu, &dims);
                    *s.v = GTensor::zeros(gpu, &dims);
                }
                gpu.adamw().step(
                    s.param,
                    s.grad,
                    s.m,
                    s.v,
                    cfg,
                    s.kind == ParamKind::Decay,
                );
            }
            s.grad.zero_(gpu);
        }
    }
}

/// Fold `words` into a hash, order-sensitive (FNV-1a over 64-bit words with a
/// final avalanche per word, so a single flipped bit anywhere changes the result).
pub trait FoldWords {
    fn fold_words(&mut self, words: impl Iterator<Item = u64>);
}

impl FoldWords for u64 {
    fn fold_words(&mut self, words: impl Iterator<Item = u64>) {
        for w in words {
            let mut z = w ^ (w >> 29);
            z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            *self = (*self ^ z).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
}

impl GTensor<f32> {
    /// A tensor whose storage the arena provides: a layer's AdamW moments before
    /// it is bound, and its gradient once `bind` has released it.
    pub fn unbacked(gpu: &Gpu) -> Self {
        Self::zeros(gpu, &[0])
    }
}

/// Elements sharing one quantization scale. Must match `ADAM_QBLOCK` in `common.cu`.
pub const QBLOCK: usize = 2048;
/// Threads per quantization range. Must match `ADAM_QTHREADS` in `common.cu`.
const QTHREADS: u32 = 256;

/// The two AdamW moments: one byte per parameter each, plus an fp32 absmax per
/// [`QBLOCK`] elements, plus the two shared 256-entry maps
/// ([`dynamic_map`](Self::dynamic_map)). Sized to `step_end` — a frozen parameter
/// is never stepped, so it carries no moment.
struct Moments {
    m: CudaSlice<u8>,
    v: CudaSlice<u8>,
    m_scale: CudaSlice<f32>,
    v_scale: CudaSlice<f32>,
    signed_map: CudaSlice<f32>,
    unsigned_map: CudaSlice<f32>,
}

impl Moments {
    /// The 256 magnitudes an 8-bit moment code stands for, as fractions of its range's
    /// absmax.
    fn dynamic_map(signed: bool) -> Vec<f32> {
        const DECADES: i32 = 7;
        let mut mags = Vec::new();
        for i in 0..DECADES {
            let levels = 1usize << if signed { i } else { i + 1 };
            let decade = 10f32.powi(i - (DECADES - 1));
            for j in 0..levels {
                let lo = 0.1 + 0.9 * j as f32 / levels as f32;
                let hi = 0.1 + 0.9 * (j + 1) as f32 / levels as f32;
                mags.push(decade * 0.5 * (lo + hi));
            }
        }
        *mags.last_mut().unwrap() = 1.0;

        let mut map = Vec::with_capacity(256);
        if signed {
            map.extend(mags.iter().rev().map(|m| -m));
        }
        map.push(0.0);
        map.extend_from_slice(&mags);
        while map.len() < 256 {
            map.push(1.0);
        }
        assert_eq!(map.len(), 256, "the map must fill a byte exactly");
        map
    }

    /// [`dynamic_map`](Self::dynamic_map) on the device.
    fn upload_map(gpu: &Gpu, signed: bool) -> CudaSlice<f32> {
        gpu.stream
            .clone_htod(&Self::dynamic_map(signed))
            .expect("quantization map upload")
    }

    /// Launch shape of the quantized kernels: one block per [`QBLOCK`] elements.
    fn launch_cfg(n: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (n.div_ceil(QBLOCK) as u32, 1, 1),
            block_dim: (QTHREADS, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// Every parameter of a model, packed into parallel allocations.
pub struct ParamArena {
    param: CudaSlice<f32>,
    grad: CudaSlice<f32>,
    moments: Moments,
    /// Storage for the moment tensors, which are bytes and so have no fp32 form to be
    /// a window into. One element, shared by every slot: after `bind` a layer's
    /// `m`/`v` are shaped `[1]`, so a stray use fails a shape check instead of
    /// writing somewhere real. Nothing reads them — `params_mut` and `grads` do not,
    /// and a bound model steps the arena rather than its slots.
    #[allow(dead_code, reason = "held to keep the allocation the slots view alive")]
    dummy: CudaSlice<f32>,
    /// A device `1.0`, the gradient factor of a step no norm clip ran before.
    one: CudaSlice<f32>,
    /// Elements before this are weight-decayed.
    decay_end: usize,
    /// Elements before this are stepped; the rest are frozen.
    step_end: usize,
}

/// Captured graphs address the parameters and gradients, so dropping an arena drops
/// them too.
impl Drop for ParamArena {
    fn drop(&mut self) {
        super::graph::Graphs::freed();
    }
}

impl ParamArena {
    /// Move every slot into the arena, leaving each layer holding windows into it.
    pub fn bind(gpu: &Gpu, slots: Vec<ParamSlot<'_>>) -> Self {
        Self::bind_with(gpu, slots, true)
    }

    /// [`bind`](Self::bind) for a model that only runs forward: the parameters
    /// alone. Every slot is frozen, its gradient stays unbacked and no moment is
    /// allocated, so a stray backward fails a shape check instead of writing.
    pub fn bind_frozen(gpu: &Gpu, slots: Vec<ParamSlot<'_>>) -> Self {
        Self::bind_with(gpu, slots, false)
    }

    fn bind_with(gpu: &Gpu, mut slots: Vec<ParamSlot<'_>>, train: bool) -> Self {
        for s in slots.iter() {
            let n = s.param.len();
            for t in [&s.grad, &s.m, &s.v] {
                assert!(
                    t.len() == n || t.is_empty(),
                    "slot tensor length != parameter length"
                );
            }
        }
        // Stable sort: the layout is a function of the traversal order alone.
        slots.sort_by_key(|s| s.kind);
        let layout = ArenaLayout::of(&slots);
        assert!(layout.total > 0, "ParamArena::bind on a model with no parameters");
        let (decay_end, step_end) = match train {
            true => (layout.decay_end, layout.step_end),
            false => (0, 0),
        };

        for s in slots.iter_mut() {
            *s.grad = GTensor::unbacked(gpu);
        }
        let param = Self::pack(gpu, &mut slots, &layout, 0);
        gpu.trim_pool();
        let grad = match train {
            true => Self::pack(gpu, &mut slots, &layout, 1),
            false => gpu.stream.alloc_zeros::<f32>(1).expect("param arena alloc"),
        };
        // SAFETY: written before any read — every slot is repointed into it below.
        let dummy = unsafe { gpu.stream.alloc::<f32>(1) }.expect("arena dummy alloc");
        let signed_map = Moments::upload_map(gpu, true);
        let unsigned_map = Moments::upload_map(gpu, false);
        let (m, m_scale) = Self::pack_q8(gpu, &mut slots, &layout, step_end, 2, &signed_map, &dummy);
        let (v, v_scale) = Self::pack_q8(gpu, &mut slots, &layout, step_end, 3, &unsigned_map, &dummy);
        let moments = Moments {
            m,
            v,
            m_scale,
            v_scale,
            signed_map,
            unsigned_map,
        };
        let one = gpu.stream.clone_htod(&[1.0]).expect("arena unit scale");
        Self {
            param,
            grad,
            moments,
            dummy,
            one,
            decay_end,
            step_end,
        }
    }

    /// One AdamW step over every parameter, then clear every gradient.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        self.step_scaled(gpu, cfg, None);
    }

    /// [`step`](Self::step) with every gradient first multiplied by a factor that
    /// lives on the device — a [`GradNorm`] clip, read without a host round-trip.
    pub fn step_scaled(&mut self, gpu: &Gpu, cfg: &AdamCfg, norm: Option<&GradNorm>) {
        let bc1 = 1.0 - cfg.beta1.powi(cfg.t as i32);
        let bc2 = 1.0 - cfg.beta2.powi(cfg.t as i32);
        let (lr, b1, b2, eps, wd) = (cfg.lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
        let clip = cfg.clip;
        let (decay_end, n) = (self.decay_end as i32, self.step_end as i32);
        let seed = cfg.t as u32;
        let Moments {
            m,
            v,
            m_scale,
            v_scale,
            signed_map,
            unsigned_map,
        } = &mut self.moments;
        let gscale = norm.map_or(&self.one, |c| &c.out);
        let f = gpu.kernels.get("adamw_arena_q8");
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(&mut self.param)
            .arg(&self.grad)
            .arg(gscale)
            .arg(m)
            .arg(v)
            .arg(m_scale)
            .arg(v_scale)
            .arg(signed_map)
            .arg(unsigned_map)
            .arg(&lr)
            .arg(&b1)
            .arg(&b2)
            .arg(&eps)
            .arg(&wd)
            .arg(&bc1)
            .arg(&bc2)
            .arg(&clip)
            .arg(&decay_end)
            .arg(&n)
            .arg(&seed);
        unsafe { lb.launch(Moments::launch_cfg(self.step_end)) }.expect("adamw_arena_q8");
        self.zero_grad(gpu);
    }

    /// Device bytes the whole arena holds.
    pub fn bytes(&self) -> usize {
        (self.param.len() + self.grad.len()) * 4 + self.moment_bytes()
    }

    /// Device bytes the moments hold, for the memory report.
    pub fn moment_bytes(&self) -> usize {
        let Moments {
            m,
            v,
            m_scale,
            v_scale,
            ..
        } = &self.moments;
        m.len() + v.len() + (m_scale.len() + v_scale.len()) * 4
    }

    /// The extent the optimizer trailer records, so a load can refuse moments that
    /// belong to a different parameter order.
    pub fn extent(&self) -> ArenaExtent {
        ArenaExtent {
            decay_end: self.decay_end as u64,
            step_end: self.step_end as u64,
        }
    }

    /// Write the raw quantized moments: `m` and `v` bytes, then the `m` and `v`
    /// scales as little-endian f32, each `step_end` elements long.
    pub fn write_moments(&self, gpu: &Gpu, w: &mut impl Write) -> io::Result<()> {
        let n = self.step_end;
        let blocks = n.div_ceil(QBLOCK);
        let Moments { m, v, m_scale, v_scale, .. } = &self.moments;
        for q in [m, v] {
            for at in (0..n).step_by(MOMENT_CHUNK) {
                let end = (at + MOMENT_CHUNK).min(n);
                let host = gpu.stream.clone_dtoh(&q.slice(at..end)).expect("moment D2H");
                w.write_all(&host)?;
            }
        }
        for s in [m_scale, v_scale] {
            let host = gpu.stream.clone_dtoh(&s.slice(..blocks)).expect("moment scale D2H");
            let bytes: Vec<u8> = host.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes)?;
        }
        Ok(())
    }

    /// Fold the parameters and the quantized moments, bit for bit, into `h`.
    pub fn hash_state(&self, gpu: &Gpu, h: &mut u64) {
        let Moments { m, v, m_scale, v_scale, .. } = &self.moments;
        let n = self.param.len();
        for at in (0..n).step_by(MOMENT_CHUNK / 4) {
            let host = gpu.stream.clone_dtoh(&self.param.slice(at..(at + MOMENT_CHUNK / 4).min(n)));
            h.fold_words(host.expect("param D2H").iter().map(|x| x.to_bits() as u64));
        }
        for q in [m, v] {
            let n = q.len();
            for at in (0..n).step_by(MOMENT_CHUNK) {
                let host = gpu.stream.clone_dtoh(&q.slice(at..(at + MOMENT_CHUNK).min(n)));
                let host = host.expect("moment D2H");
                h.fold_words(host.chunks(8).map(|c| c.iter().fold(0u64, |a, &b| a << 8 | b as u64)));
            }
        }
        for s in [m_scale, v_scale] {
            let host = gpu.stream.clone_dtoh(s).expect("moment scale D2H");
            h.fold_words(host.iter().map(|x| x.to_bits() as u64));
        }
    }

    /// Overwrite the moments with what [`write_moments`](Self::write_moments) wrote
    /// for an arena of the same [`extent`](Self::extent). On an error the moments are
    /// left partly written; [`reset_moments`](Self::reset_moments) restores a clean start.
    pub fn read_moments(&mut self, gpu: &Gpu, r: &mut impl Read) -> io::Result<()> {
        let n = self.step_end;
        let blocks = n.div_ceil(QBLOCK);
        let Moments { m, v, m_scale, v_scale, .. } = &mut self.moments;
        let mut host = vec![0u8; MOMENT_CHUNK.min(n)];
        for q in [m, v] {
            for at in (0..n).step_by(MOMENT_CHUNK) {
                let end = (at + MOMENT_CHUNK).min(n);
                let h = &mut host[..end - at];
                r.read_exact(h)?;
                gpu.stream
                    .memcpy_htod(&*h, &mut q.slice_mut(at..end))
                    .expect("moment H2D");
            }
        }
        let mut bytes = vec![0u8; blocks * 4];
        for s in [m_scale, v_scale] {
            r.read_exact(&mut bytes)?;
            let host: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            gpu.stream
                .memcpy_htod(&host, &mut s.slice_mut(..blocks))
                .expect("moment scale H2D");
        }
        Ok(())
    }

    /// Zero both moments, as a fresh run starts them.
    pub fn reset_moments(&mut self, gpu: &Gpu) {
        let Moments { m, v, m_scale, v_scale, .. } = &mut self.moments;
        for s in [m_scale, v_scale] {
            gpu.stream.memset_zeros(s).expect("zero moment scales");
        }
        for q in [m, v] {
            gpu.stream.memset_zeros(q).expect("zero moments");
        }
    }

    /// Clear every gradient, frozen parameters included.
    pub fn zero_grad(&mut self, gpu: &Gpu) {
        gpu.stream
            .memset_zeros(&mut self.grad)
            .expect("zero param arena grads");
    }
}

/// Global-norm gradient clipping across several arenas: one L2 norm over every
/// stepped gradient, and the factor `min(1, max_norm / norm)` that
/// [`ParamArena::step_scaled`] multiplies them all by. Unlike the per-element clip
/// this keeps the update's direction and only shrinks its length.
pub struct GradNorm {
    /// `NORM_BLOCKS` partial sums of squares per arena.
    partials: CudaSlice<f32>,
    /// `[factor, norm]`; the kernel reads the factor through this pointer.
    out: CudaSlice<f32>,
    arenas: usize,
}

/// Blocks per arena in the sum-of-squares pass. Fixed, so the partials buffer and the
/// order of the final sum do not depend on the arena sizes.
const NORM_BLOCKS: usize = 512;
/// Matches `NORM_THREADS` in `common.cu`.
const NORM_THREADS: u32 = 256;

impl GradNorm {
    pub fn new(gpu: &Gpu, arenas: usize) -> Self {
        Self {
            partials: gpu
                .stream
                .alloc_zeros::<f32>(arenas * NORM_BLOCKS)
                .expect("grad norm partials"),
            out: gpu.stream.clone_htod(&[1.0, 0.0]).expect("grad norm out"),
            arenas,
        }
    }

    /// Measure the norm of `arenas`' gradients and set the factor that clips it to
    /// `max_norm`. `f32::INFINITY` measures without clipping.
    pub fn clip(&mut self, gpu: &Gpu, arenas: &[&ParamArena], max_norm: f32) {
        assert_eq!(arenas.len(), self.arenas, "GradNorm built for another arena count");
        let part = gpu.kernels.get("grad_sumsq_part");
        for (i, a) in arenas.iter().enumerate() {
            let (n, off) = (a.step_end as i32, (i * NORM_BLOCKS) as i32);
            let mut lb = gpu.stream.launch_builder(&part);
            lb.arg(&a.grad).arg(&n).arg(&mut self.partials).arg(&off);
            let cfg = LaunchConfig {
                grid_dim: (NORM_BLOCKS as u32, 1, 1),
                block_dim: (NORM_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { lb.launch(cfg) }.expect("grad_sumsq_part");
        }
        let fold = gpu.kernels.get("grad_clip_scale");
        let count = (arenas.len() * NORM_BLOCKS) as i32;
        let mut lb = gpu.stream.launch_builder(&fold);
        lb.arg(&self.partials)
            .arg(&count)
            .arg(&max_norm)
            .arg(&mut self.out);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (NORM_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("grad_clip_scale");
    }

    /// The norm the last [`clip`](Self::clip) measured, before clipping. Synchronizes.
    pub fn norm(&self, gpu: &Gpu) -> f32 {
        let out = gpu.stream.clone_dtoh(&self.out).expect("grad norm readback");
        out[1]
    }
}

/// Where each slot's tensor sits in the arena buffers. Every tensor starts on a
/// [`QBLOCK`] boundary, so no 8-bit moment range spans two tensors: each is quantized
/// against its own absmax, not a neighbour's. The gaps are zero in every buffer and
/// stay zero under AdamW (no gradient, so no moment and no step, and decay of 0).
struct ArenaLayout {
    /// Element offset of each slot's tensor, in slot order.
    offsets: Vec<usize>,
    /// Where the first slot that is not weight-decayed starts.
    decay_end: usize,
    /// Where the first frozen slot starts.
    step_end: usize,
    /// Elements every buffer holds.
    total: usize,
}

impl ArenaLayout {
    /// The layout of `slots`, already sorted by kind.
    fn of(slots: &[ParamSlot<'_>]) -> Self {
        let mut offsets = Vec::with_capacity(slots.len());
        let mut end: usize = 0;
        let (mut decay_end, mut step_end) = (None, None);
        for s in slots {
            let at = end.next_multiple_of(QBLOCK);
            if s.kind != ParamKind::Decay {
                decay_end.get_or_insert(at);
            }
            if s.kind == ParamKind::Frozen {
                step_end.get_or_insert(at);
            }
            offsets.push(at);
            end = at + s.param.len();
        }
        Self {
            offsets,
            decay_end: decay_end.unwrap_or(end),
            step_end: step_end.unwrap_or(end),
            total: end,
        }
    }
}

/// Streams one moment role, in arena order, into its byte arena: elements are staged
/// as f32 and each full window quantized in one launch.
struct MomentStager<'g> {
    gpu: &'g Gpu,
    map: &'g CudaSlice<f32>,
    q: CudaSlice<u8>,
    scale: CudaSlice<f32>,
    stage: CudaSlice<f32>,
    /// Arena offset of `stage[0]`.
    base: usize,
    filled: usize,
    /// Elements the byte arena holds.
    upto: usize,
}

impl<'g> MomentStager<'g> {
    /// Staging window, 8 MB of f32. A whole number of quantization ranges, so a
    /// window boundary is never a range boundary.
    const STAGE: usize = 1 << 21;

    fn new(gpu: &'g Gpu, map: &'g CudaSlice<f32>, upto: usize) -> Self {
        // SAFETY: every element below `upto` is written by the quantize launches; the
        // partial tail of the last range is never read (the kernel bounds on `n`).
        let q = unsafe { gpu.stream.alloc::<u8>(upto.max(1)) }.expect("moment arena alloc");
        let scale = gpu
            .stream
            .alloc_zeros::<f32>(upto.div_ceil(QBLOCK).max(1))
            .expect("moment scale alloc");
        // SAFETY: only the `filled` prefix each launch reads is ever copied into.
        let stage = unsafe { gpu.stream.alloc::<f32>(upto.clamp(1, Self::STAGE)) }
            .expect("moment staging alloc");
        Self {
            gpu,
            map,
            q,
            scale,
            stage,
            base: 0,
            filled: 0,
            upto,
        }
    }

    /// Arena offset of the next element.
    fn pos(&self) -> usize {
        self.base + self.filled
    }

    /// Append `len` elements: the start of `src`, or zeros without one.
    fn push(&mut self, src: Option<&GTensor<f32>>, len: usize) {
        let mut done = 0;
        while done < len {
            let take = (self.stage.len() - self.filled).min(len - done);
            let mut dst = self.stage.slice_mut(self.filled..self.filled + take);
            match src {
                Some(t) => self.gpu.stream.memcpy_dtod(&t.buf.slice(done..done + take), &mut dst),
                None => self.gpu.stream.memset_zeros(&mut dst),
            }
            .expect("moment staging copy");
            self.filled += take;
            done += take;
            if self.filled == self.stage.len() {
                self.flush();
            }
        }
    }

    fn flush(&mut self) {
        let f = self.gpu.kernels.get("quantize_blockwise");
        let (base, filled) = (self.base, self.filled);
        let n = filled as i32;
        let mut qw = self.q.slice_mut(base..base + filled);
        let mut sw = self.scale.slice_mut(base / QBLOCK..(base + filled).div_ceil(QBLOCK));
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&self.stage).arg(&mut qw).arg(&mut sw).arg(self.map).arg(&n);
        unsafe { lb.launch(Moments::launch_cfg(filled)) }.expect("quantize_blockwise");
        self.base += filled;
        self.filled = 0;
    }

    /// Zero-fill to `upto`, quantize what is staged, and hand back the bytes and scales.
    fn finish(mut self) -> (CudaSlice<u8>, CudaSlice<f32>) {
        self.push(None, self.upto - self.pos());
        if self.filled > 0 {
            self.flush();
        }
        assert_eq!(self.base, self.upto, "packed {} moment elements, expected {}", self.base, self.upto);
        (self.q, self.scale)
    }
}

impl ParamArena {
    /// Allocate one arena buffer and move every slot's tensor for `role` into it at
    /// its [`ArenaLayout`] offset. Each tensor is copied and then re-pointed at its
    /// window, which drops the allocation it came from.
    fn pack(
        gpu: &Gpu,
        slots: &mut [ParamSlot<'_>],
        layout: &ArenaLayout,
        role: usize,
    ) -> CudaSlice<f32> {
        let mut base = gpu
            .stream
            .alloc_zeros::<f32>(layout.total)
            .expect("param arena alloc");
        for (s, &off) in slots.iter_mut().zip(&layout.offsets) {
            let n = s.param.len();
            let dims = s.param.dims().to_vec();
            let t = s.role_mut(role);
            if !t.is_empty() {
                gpu.stream
                    .memcpy_dtod(&t.buf.slice(..n), &mut base.slice_mut(off..off + n))
                    .expect("arena copy");
            }
            *t = GTensor::view(gpu, &base, off, &dims);
        }
        base
    }

    /// Quantize every slot's tensor for `role` below `upto` into one byte-per-element
    /// arena at its [`ArenaLayout`] offset, and repoint the tensor at the shared dummy.
    fn pack_q8(
        gpu: &Gpu,
        slots: &mut [ParamSlot<'_>],
        layout: &ArenaLayout,
        upto: usize,
        role: usize,
        map: &CudaSlice<f32>,
        dummy: &CudaSlice<f32>,
    ) -> (CudaSlice<u8>, CudaSlice<f32>) {
        let mut stager = MomentStager::new(gpu, map, upto);
        for (s, &off) in slots.iter_mut().zip(&layout.offsets) {
            let n = s.param.len();
            let t = s.role_mut(role);
            if off < upto {
                stager.push(None, off - stager.pos());
                // Unmaterialized: the moment is at its zero init.
                stager.push((!t.is_empty()).then_some(&*t), n);
            }
            // Drops the tensor's own allocation, which the staged copy has consumed.
            *t = GTensor::view(gpu, dummy, 0, &[1]);
        }
        stager.finish()
    }
}

/// Everything a window's forward and backward borrow rather than allocate.
pub struct TrainingCache {
    /// Scratch slots for every temporary, of every stage, in both directions.
    pub temps: TempCache,
}

impl TrainingCache {
    /// Allocate the window scratch for a model whose widest temporary is `elems`
    /// `f32`s — see [`temp::TempCache::widest`](TempCache::widest).
    pub fn new(gpu: &Gpu, elems: usize, small_elems: usize, chunk_elems: usize) -> Self {
        Self {
            temps: TempCache::new(gpu, elems, small_elems, chunk_elems),
        }
    }

    /// A cache for a single stack of `rows` × `hidden`, for a one-shot call site or
    /// a test that runs a layer on its own rather than as part of a model.
    pub fn for_shape(gpu: &Gpu, rows: usize, hidden: usize) -> Self {
        Self::new(
            gpu,
            TempCache::widest(rows, hidden, 1, hidden, 0),
            TempCache::widest_small(rows, hidden),
            TempCache::widest_chunk(rows, rows, 1, hidden, hidden, 1),
        )
    }

    /// Device bytes held for the whole run.
    pub fn bytes(&self) -> usize {
        self.temps.bytes()
    }
}

#[cfg(test)]
#[path = "../tests/gpu/arena.rs"]
mod tests;
