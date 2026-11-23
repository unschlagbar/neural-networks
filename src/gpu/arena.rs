//! One contiguous device allocation holding every parameter of a model.

use std::io::{self, Read, Write};

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use super::temp::TempCache;
use super::{GTensor, Gpu, ops};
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
}

/// A tensor whose storage the arena provides: a layer's AdamW moments before it is
/// bound, and its gradient once `bind` has released it.
pub fn unbacked(gpu: &Gpu) -> GTensor<f32> {
    GTensor::zeros(gpu, &[0])
}

/// Step each slot with its own launch, clearing the gradients.
pub fn step_slots(gpu: &Gpu, slots: &mut [ParamSlot<'_>], cfg: &AdamCfg) {
    for s in slots {
        if s.kind != ParamKind::Frozen {
            if s.m.is_empty() {
                let dims = s.param.dims().to_vec();
                *s.m = GTensor::zeros(gpu, &dims);
                *s.v = GTensor::zeros(gpu, &dims);
            }
            ops::adamw(
                gpu,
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

/// Elements sharing one quantization scale. Must match `ADAM_QBLOCK` in `common.cu`.
pub const QBLOCK: usize = 2048;
/// Threads per quantization range. Must match `ADAM_QTHREADS` in `common.cu`.
const QTHREADS: u32 = 256;

/// The 256 magnitudes an 8-bit moment code stands for, as fractions of its range's
/// absmax.
pub fn dynamic_map(signed: bool) -> Vec<f32> {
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

/// The two AdamW moments: one byte per parameter each, plus an fp32 absmax per
/// [`QBLOCK`] elements, plus the two shared 256-entry [`dynamic_map`]s. Sized to
/// `step_end` — a frozen parameter is never stepped, so it carries no moment.
struct Moments {
    m: CudaSlice<u8>,
    v: CudaSlice<u8>,
    m_scale: CudaSlice<f32>,
    v_scale: CudaSlice<f32>,
    signed_map: CudaSlice<f32>,
    unsigned_map: CudaSlice<f32>,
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
        let count = |k: ParamKind| -> usize {
            slots
                .iter()
                .filter(|s| s.kind == k)
                .map(|s| s.param.len())
                .sum()
        };
        let total = count(ParamKind::Decay) + count(ParamKind::NoDecay) + count(ParamKind::Frozen);
        let (decay_end, step_end) = match train {
            true => {
                let decay_end = count(ParamKind::Decay);
                (decay_end, decay_end + count(ParamKind::NoDecay))
            }
            false => (0, 0),
        };
        assert!(total > 0, "ParamArena::bind on a model with no parameters");

        for s in slots.iter_mut() {
            *s.grad = unbacked(gpu);
        }
        let param = pack(gpu, &mut slots, total, 0);
        super::trim_pool(gpu);
        let grad = match train {
            true => pack(gpu, &mut slots, total, 1),
            false => gpu.stream.alloc_zeros::<f32>(1).expect("param arena alloc"),
        };
        // SAFETY: written before any read — every slot is repointed into it below.
        let dummy = unsafe { gpu.stream.alloc::<f32>(1) }.expect("arena dummy alloc");
        let signed_map = upload_map(gpu, true);
        let unsigned_map = upload_map(gpu, false);
        let (m, m_scale) = pack_q8(gpu, &mut slots, step_end, 2, &signed_map, &dummy);
        let (v, v_scale) = pack_q8(gpu, &mut slots, step_end, 3, &unsigned_map, &dummy);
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
        unsafe { lb.launch(qblock_cfg(self.step_end)) }.expect("adamw_arena_q8");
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

/// Allocate one arena buffer and move every slot's tensor for `role` into it, in
/// slot order. Each tensor is copied and then re-pointed at its window, which drops
/// the allocation it came from.
fn pack(gpu: &Gpu, slots: &mut [ParamSlot<'_>], total: usize, role: usize) -> CudaSlice<f32> {
    let mut base = if role == 0 {
        // SAFETY: every element is written by the copies below before any read.
        unsafe { gpu.stream.alloc::<f32>(total) }.expect("param arena alloc")
    } else {
        gpu.stream
            .alloc_zeros::<f32>(total)
            .expect("param arena alloc")
    };
    let mut off = 0;
    for s in slots.iter_mut() {
        let n = s.param.len();
        let dims = s.param.dims().to_vec();
        let t = s.role_mut(role);
        if !t.is_empty() {
            gpu.stream
                .memcpy_dtod(&t.buf.slice(..n), &mut base.slice_mut(off..off + n))
                .expect("arena copy");
        }
        *t = GTensor::view(gpu, &base, off, &dims);
        off += n;
    }
    base
}

/// Launch shape of the quantized kernels: one block per [`QBLOCK`] elements.
fn qblock_cfg(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(QBLOCK) as u32, 1, 1),
        block_dim: (QTHREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn upload_map(gpu: &Gpu, signed: bool) -> CudaSlice<f32> {
    gpu.stream
        .clone_htod(&dynamic_map(signed))
        .expect("quantization map upload")
}

/// Quantize every slot's tensor for `role` into one byte-per-element arena, in slot
/// order, and repoint the tensor at the shared dummy.
fn pack_q8(
    gpu: &Gpu,
    slots: &mut [ParamSlot<'_>],
    upto: usize,
    role: usize,
    map: &CudaSlice<f32>,
    dummy: &CudaSlice<f32>,
) -> (CudaSlice<u8>, CudaSlice<f32>) {
    /// Staging window, 8 MB of f32. A whole number of quantization ranges, so a
    /// window boundary is never a range boundary.
    const STAGE: usize = 1 << 21;

    // SAFETY: every element below `upto` is written by the quantize launches; the
    // partial tail of the last range is never read (the kernel bounds on `n`).
    let mut q = unsafe { gpu.stream.alloc::<u8>(upto.max(1)) }.expect("moment arena alloc");
    let mut scale = gpu
        .stream
        .alloc_zeros::<f32>(upto.div_ceil(QBLOCK).max(1))
        .expect("moment scale alloc");
    let stage_len = upto.clamp(1, STAGE);
    // SAFETY: only the `filled` prefix each launch reads is ever copied into.
    let mut stage = unsafe { gpu.stream.alloc::<f32>(stage_len) }.expect("moment staging alloc");

    let mut base = 0; // arena element offset of stage[0]
    let mut filled = 0;
    let flush = |gpu: &Gpu,
                 stage: &CudaSlice<f32>,
                 q: &mut CudaSlice<u8>,
                 scale: &mut CudaSlice<f32>,
                 base: usize,
                 filled: usize| {
        let f = gpu.kernels.get("quantize_blockwise");
        let n = filled as i32;
        let mut qw = q.slice_mut(base..base + filled);
        let mut sw = scale.slice_mut(base / QBLOCK..(base + filled).div_ceil(QBLOCK));
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(stage).arg(&mut qw).arg(&mut sw).arg(map).arg(&n);
        unsafe { lb.launch(qblock_cfg(filled)) }.expect("quantize_blockwise");
    };

    for s in slots.iter_mut() {
        let n = s.param.len();
        let t = s.role_mut(role);
        if base + filled < upto {
            let mut done = 0;
            while done < n {
                let take = (stage_len - filled).min(n - done);
                let mut dst = stage.slice_mut(filled..filled + take);
                if t.is_empty() {
                    // Unmaterialized: the moment is at its zero init.
                    gpu.stream.memset_zeros(&mut dst)
                } else {
                    gpu.stream
                        .memcpy_dtod(&t.buf.slice(done..done + take), &mut dst)
                }
                .expect("moment staging copy");
                filled += take;
                done += take;
                if filled == stage_len {
                    flush(gpu, &stage, &mut q, &mut scale, base, filled);
                    base += filled;
                    filled = 0;
                }
            }
        }
        // Drops the tensor's own allocation, which the staged copy has consumed.
        *t = GTensor::view(gpu, dummy, 0, &[1]);
    }
    if filled > 0 {
        flush(gpu, &stage, &mut q, &mut scale, base, filled);
        base += filled;
    }
    assert_eq!(base, upto, "packed {base} moment elements, expected {upto}");
    (q, scale)
}

/// Everything a window's forward and backward borrow rather than allocate.
pub struct TrainingCache {
    /// Scratch slots for every temporary, of every stage, in both directions.
    pub temps: TempCache,
}

impl TrainingCache {
    /// Allocate the window scratch for a model whose widest temporary is `elems`
    /// `f32`s — see [`temp::widest`](super::temp::widest).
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
            super::temp::widest(rows, hidden, 1, hidden, 0),
            super::temp::widest_small(rows, hidden),
            super::temp::widest_chunk(rows, rows, 1, hidden, hidden, 1),
        )
    }

    /// Device bytes held for the whole run.
    pub fn bytes(&self) -> usize {
        self.temps.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    /// One arena-wide AdamW must leave parameters, moments and gradients exactly
    /// where the per-tensor `adamw` leaves them, and must lay the parameters out
    /// contiguously in kind order.
    #[test]
    fn arena_step_matches_per_tensor_step() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let sizes = [1usize, 17, 256, 1000, 4096];
        let kinds = [
            ParamKind::Decay,
            ParamKind::NoDecay,
            ParamKind::Decay,
            ParamKind::Frozen,
            ParamKind::NoDecay,
        ];
        let mk = |seed: f32, n: usize| {
            let d: Vec<f32> = (0..n).map(|i| (i as f32 * 0.19 + seed).sin()).collect();
            GTensor::from_host(&gpu, &Tensor::new(&[n], d))
        };
        let mk_v = |seed: f32, n: usize| {
            let d: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.19 + seed).sin()).abs())
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[n], d))
        };
        let cfg = AdamCfg {
            t: 3,
            ..AdamCfg::new(0.5, 0.5)
        };

        // Two identical sets of (param, grad, m, v).
        let build = || -> Vec<[GTensor<f32>; 4]> {
            sizes
                .iter()
                .enumerate()
                .map(|(k, &n)| {
                    let k = k as f32;
                    [
                        mk(k, n),
                        mk(k + 10.0, n),
                        mk(k + 20.0, n),
                        mk_v(k + 30.0, n),
                    ]
                })
                .collect()
        };
        let mut eager = build();
        let mut packed = build();

        fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
            ts.iter_mut()
                .zip(kinds)
                .map(|(t, &kind)| {
                    let [p, g, m, v] = t;
                    ParamSlot::new(p, g, m, v, kind)
                })
                .collect()
        }

        let seed: Vec<Vec<f32>> = eager.iter().map(|t| t[1].to_host(&gpu).data).collect();
        let start: Vec<Vec<f32>> = packed.iter().map(|t| t[0].to_host(&gpu).data).collect();
        step_slots(&gpu, &mut slots(&mut eager, &kinds), &cfg);
        let mut arena = ParamArena::bind(&gpu, slots(&mut packed, &kinds));
        for (t, g) in packed.iter_mut().zip(&seed) {
            let n = g.len();
            t[1].copy_from(
                &gpu,
                &GTensor::from_host(&gpu, &Tensor::new(&[n], g.clone())),
            );
        }
        arena.step(&gpu, &cfg);

        let close = |a: &[f32], b: &[f32], what: &str| {
            assert_eq!(a.len(), b.len(), "{what}: length mismatch");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() < 0.05, "{what}[{i}]: eager {x} vs arena {y}");
            }
        };
        for (i, (e, a)) in eager.iter().zip(&packed).enumerate() {
            for (j, what) in ["param", "grad"].iter().enumerate() {
                close(
                    &e[j].to_host(&gpu).data,
                    &a[j].to_host(&gpu).data,
                    &format!("tensor {i} {what}"),
                );
            }
            let g = a[1].to_host(&gpu).data;
            assert!(g.iter().all(|&x| x == 0.0), "tensor {i}: grad not cleared");
            if kinds[i] == ParamKind::Frozen {
                assert_eq!(a[0].to_host(&gpu).data, start[i], "frozen tensor {i} moved");
            }
        }

        // Contiguous and in kind order, which is what makes the step one launch.
        let addr = |t: &GTensor<f32>| {
            use cudarc::driver::DevicePtr;
            t.buf.device_ptr(&gpu.stream).0
        };
        let mut order: Vec<usize> = (0..packed.len()).collect();
        order.sort_by_key(|&i| kinds[i]);
        let mut want = addr(&packed[order[0]][0]);
        for &i in &order {
            assert_eq!(addr(&packed[i][0]), want, "parameter {i} is out of place");
            want += (sizes[i] * std::mem::size_of::<f32>()) as u64;
        }
    }
    /// The quantization map has to fill a byte, stay sorted for the kernel's binary
    /// search, and carry the two values a moment arena needs exactly: 0 (a fresh or
    /// dead range) and 1 (the range absmax itself).
    #[test]
    fn unbacked_moments_step_like_zeroed_ones() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let sizes = [1usize, 17, 4096, 5000];
        let kinds = [
            ParamKind::Decay,
            ParamKind::NoDecay,
            ParamKind::Decay,
            ParamKind::NoDecay,
        ];
        let cfg = AdamCfg {
            t: 1,
            ..AdamCfg::new(0.5, 0.5)
        };
        let build = |lazy: bool| -> Vec<[GTensor<f32>; 4]> {
            sizes
                .iter()
                .enumerate()
                .map(|(k, &n)| {
                    let d = |seed: f32| {
                        let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.19 + seed).sin()).collect();
                        GTensor::from_host(&gpu, &Tensor::new(&[n], v))
                    };
                    let moment = || {
                        if lazy {
                            unbacked(&gpu)
                        } else {
                            GTensor::zeros(&gpu, &[n])
                        }
                    };
                    [d(k as f32), d(k as f32 + 10.0), moment(), moment()]
                })
                .collect()
        };
        fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
            ts.iter_mut()
                .zip(kinds)
                .map(|(t, &kind)| {
                    let [p, g, m, v] = t;
                    ParamSlot::new(p, g, m, v, kind)
                })
                .collect()
        }

        let (mut zeroed, mut lazy) = (build(false), build(true));
        let mut a = ParamArena::bind(&gpu, slots(&mut zeroed, &kinds));
        let mut b = ParamArena::bind(&gpu, slots(&mut lazy, &kinds));
        for (z, l) in zeroed.iter_mut().zip(&mut lazy) {
            let n = z[0].len();
            let g: Vec<f32> = (0..n).map(|i| (i as f32 * 0.23).sin()).collect();
            let src = GTensor::from_host(&gpu, &Tensor::new(&[n], g));
            z[1].copy_from(&gpu, &src);
            l[1].copy_from(&gpu, &src);
        }
        for t in 1..=2 {
            let cfg = AdamCfg { t, ..cfg };
            a.step(&gpu, &cfg);
            b.step(&gpu, &cfg);
        }
        for (i, (z, l)) in zeroed.iter().zip(&lazy).enumerate() {
            let (z, l) = (z[0].to_host(&gpu).data, l[0].to_host(&gpu).data);
            for (j, (x, y)) in z.iter().zip(&l).enumerate() {
                assert_eq!(x, y, "tensor {i}[{j}]");
            }
        }
    }

    #[test]
    fn dynamic_map_fills_the_byte() {
        for signed in [true, false] {
            let map = dynamic_map(signed);
            assert_eq!(map.len(), 256);
            for w in map.windows(2) {
                assert!(w[0] <= w[1], "map is not sorted: {} then {}", w[0], w[1]);
            }
            assert!(map.contains(&0.0), "no code for zero");
            assert_eq!(*map.last().unwrap(), 1.0, "the top code is not the absmax");
            assert_eq!(map[0], if signed { -1.0 } else { 0.0 });
            if signed {
                for (a, b) in map.iter().zip(map[..255].iter().rev()) {
                    assert_eq!(*a, -b, "map is not symmetric about zero");
                }
            }
            let gap = map
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(0.0, |a: f32, b| a.max(b));
            assert!(gap / 2.0 < 0.011, "worst absolute error {}", gap / 2.0);
            let smallest = map.iter().cloned().find(|&x| x > 0.0).unwrap();
            assert!(smallest < 1e-6, "smallest positive code is {smallest}");
        }
    }

    /// Binding an arena must carry the moments it was handed, across the staging
    /// window the fp32 form is copied through (`pack_q8`) and across the scale-range
    /// borders inside it.
    #[test]
    fn q8_bind_carries_the_moments() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let sizes = [2_100_000usize, 1000];
        let m_at = |i: usize| (i as f32 * 0.017).sin();
        let v_at = |i: usize| 1.0 + 0.5 * (i as f32 * 0.011).cos();
        let build = || -> Vec<[GTensor<f32>; 4]> {
            sizes
                .iter()
                .map(|&n| {
                    let mk = |f: &dyn Fn(usize) -> f32| {
                        GTensor::from_host(&gpu, &Tensor::new(&[n], (0..n).map(f).collect()))
                    };
                    [mk(&|_| 0.0), mk(&|_| 0.0), mk(&m_at), mk(&v_at)]
                })
                .collect()
        };
        fn slots(ts: &mut [[GTensor<f32>; 4]]) -> Vec<ParamSlot<'_>> {
            ts.iter_mut()
                .map(|t| {
                    let [p, g, m, v] = t;
                    ParamSlot::new(p, g, m, v, ParamKind::Decay)
                })
                .collect()
        }
        let cfg = AdamCfg {
            t: 10_000,
            eps: 1e-8,
            ..AdamCfg::new(1.0, 0.0)
        };

        let mut fp32 = build();
        let mut q8 = build();
        step_slots(&gpu, &mut slots(&mut fp32), &cfg);
        let mut b = ParamArena::bind(&gpu, slots(&mut q8));
        b.step(&gpu, &cfg);

        let mut worst = 0.0f32;
        let mut moved = 0.0f32;
        for (x, y) in fp32.iter().zip(&q8) {
            let (want, got) = (x[0].to_host(&gpu).data, y[0].to_host(&gpu).data);
            for (w, g) in want.iter().zip(&got) {
                worst = worst.max((w - g).abs());
                moved = moved.max(w.abs());
            }
        }
        assert!(moved > 0.5, "the reference step barely moved ({moved})");
        assert!(worst < 0.05, "quantized step is {worst} off the fp32 step");
    }

    /// An element far below its range's absmax must not step further than fp32 AdamW
    /// steps it: a live `v` below the smallest code is stored as that code, never 0.
    #[test]
    fn small_moments_never_step_further_than_fp32() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let n = QBLOCK;
        let start: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin()).collect();
        let grad: Vec<f32> = (0..n).map(|i| if i == 0 { 1.0 } else { 1e-4 }).collect();
        let build = |lazy: bool| {
            let moment = || {
                if lazy {
                    unbacked(&gpu)
                } else {
                    GTensor::zeros(&gpu, &[n])
                }
            };
            [
                GTensor::from_host(&gpu, &Tensor::new(&[n], start.clone())),
                GTensor::zeros(&gpu, &[n]),
                moment(),
                moment(),
            ]
        };
        let (mut q8, mut fp32) = (build(true), build(false));
        let [p, g, m, v] = &mut q8;
        let mut arena =
            ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)]);
        let src = GTensor::from_host(&gpu, &Tensor::new(&[n], grad));
        let mut cfg = AdamCfg::new(1e-3, 0.0);
        cfg.t = 5000;
        for _ in 0..4 {
            cfg.t += 1;
            q8[1].copy_from(&gpu, &src);
            fp32[1].copy_from(&gpu, &src);
            arena.step(&gpu, &cfg);
            let [p, g, m, v] = &mut fp32;
            step_slots(
                &gpu,
                &mut [ParamSlot::new(p, g, m, v, ParamKind::NoDecay)],
                &cfg,
            );
        }
        let (a, b) = (q8[0].to_host(&gpu).data, fp32[0].to_host(&gpu).data);
        for i in 0..n {
            let (dq, df) = ((a[i] - start[i]).abs(), (b[i] - start[i]).abs());
            assert!(
                dq <= df * 1.05 + 1e-7,
                "element {i}: q8 moved {dq}, fp32 {df}"
            );
        }
    }

    /// Over thousands of steps a quantized `v` must keep tracking the fp32 one. With
    /// beta2 = 0.999 one step moves `v` by at most 0.1%, far below a code's spacing,
    /// so a biased rounding of `v` freezes it at its running maximum relative to the
    /// range absmax and every non-max element steps several times too short.
    #[test]
    fn q8_v_tracks_fp32_over_a_long_run() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let n = QBLOCK;
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut uniform = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        };
        let mut normal = move || {
            let (a, b) = (uniform(), uniform());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        };
        // Log-normal per-element gradient scales and a mean, so the displacement is
        // drift rather than a random walk.
        let sig: Vec<f32> = (0..n).map(|_| normal().exp()).collect();
        let zeros = || GTensor::zeros(&gpu, &[n]);
        let mut q8 = [zeros(), zeros(), zeros(), zeros()];
        let mut fp32 = [zeros(), zeros(), zeros(), zeros()];
        let [p, g, m, v] = &mut q8;
        let mut arena =
            ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)]);
        // Small enough that the parameters cannot feed back into anything.
        let mut cfg = AdamCfg::new(1e-6, 0.0);
        cfg.clip = f32::INFINITY;
        for step in 0..3000 {
            let grad: Vec<f32> = sig.iter().map(|s| s * (0.5 + normal())).collect();
            let src = GTensor::from_host(&gpu, &Tensor::new(&[n], grad));
            q8[1].copy_from(&gpu, &src);
            fp32[1].copy_from(&gpu, &src);
            cfg.t = step + 1;
            arena.step(&gpu, &cfg);
            let [p, g, m, v] = &mut fp32;
            step_slots(
                &gpu,
                &mut [ParamSlot::new(p, g, m, v, ParamKind::NoDecay)],
                &cfg,
            );
        }
        let (a, b) = (q8[0].to_host(&gpu).data, fp32[0].to_host(&gpu).data);
        let mut ratio: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x / y).collect();
        ratio.sort_by(f32::total_cmp);
        let median = ratio[n / 2];
        assert!(
            (0.9..1.1).contains(&median),
            "q8 displacement is {median}x the fp32 one (median over the range)"
        );
    }

    /// What the 8-bit moments actually cost, over a run rather than a step: the two
    /// arenas see the same gradients and must stay together.
    #[test]
    fn q8_moments_track_the_fp32_reference() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let sizes = [4097usize, 2048, 1, 5000, 33];
        let kinds = [
            ParamKind::Decay,
            ParamKind::NoDecay,
            ParamKind::Decay,
            ParamKind::NoDecay,
            ParamKind::Frozen,
        ];
        let build = || -> Vec<[GTensor<f32>; 4]> {
            sizes
                .iter()
                .enumerate()
                .map(|(k, &n)| {
                    let p: Vec<f32> = (0..n).map(|i| ((i + k) as f32 * 0.03).sin()).collect();
                    let z = || GTensor::from_host(&gpu, &Tensor::new(&[n], vec![0.0; n]));
                    [
                        GTensor::from_host(&gpu, &Tensor::new(&[n], p)),
                        z(),
                        z(),
                        z(),
                    ]
                })
                .collect()
        };
        fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
            ts.iter_mut()
                .zip(kinds)
                .map(|(t, &kind)| {
                    let [p, g, m, v] = t;
                    ParamSlot::new(p, g, m, v, kind)
                })
                .collect()
        }
        let grad = |step: usize, k: usize, i: usize| -> f32 {
            let phase = (i as f32 * 0.07 + k as f32 + step as f32 * 0.9).sin();
            phase * 10f32.powi((step % 4) as i32 - 2)
        };

        let start = build();
        let mut fp32 = build();
        let mut q8 = build();
        let mut b = ParamArena::bind(&gpu, slots(&mut q8, &kinds));
        let mut cfg = AdamCfg::new(1e-3, 0.01);
        let steps = 20;
        for step in 0..steps {
            for (k, &n) in sizes.iter().enumerate() {
                let g: Vec<f32> = (0..n).map(|i| grad(step, k, i)).collect();
                let src = GTensor::from_host(&gpu, &Tensor::new(&[n], g));
                fp32[k][1].copy_from(&gpu, &src);
                q8[k][1].copy_from(&gpu, &src);
            }
            cfg.t = step as u64 + 1;
            step_slots(&gpu, &mut slots(&mut fp32, &kinds), &cfg);
            b.step(&gpu, &cfg);
        }

        let (mut drift, mut travel, mut n) = (0.0f64, 0.0f64, 0usize);
        for k in 0..sizes.len() {
            let s = start[k][0].to_host(&gpu).data;
            let x = fp32[k][0].to_host(&gpu).data;
            let y = q8[k][0].to_host(&gpu).data;
            for i in 0..s.len() {
                drift += ((x[i] - y[i]) as f64).powi(2);
                travel += ((x[i] - s[i]) as f64).powi(2);
                n += 1;
            }
        }
        let (drift, travel) = ((drift / n as f64).sqrt(), (travel / n as f64).sqrt());
        assert!(
            travel > 0.1 * steps as f64 * cfg.lr as f64,
            "the reference run barely moved ({travel})"
        );
        assert!(
            drift < 0.05 * travel,
            "8-bit moments drifted {drift} rms against a displacement of {travel}"
        );
    }

    /// The gradient clip must bite on the device exactly where the CPU reference
    /// clips, and `clip = INFINITY` must leave the update untouched. Gradients here
    /// straddle the bound in both directions — a kernel that dropped the clip agrees
    /// with the reference only on the interior elements.
    #[test]
    fn arena_step_clips_gradients_like_the_cpu() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        use crate::cpu::optim::AdamState;

        let n = 512;
        let param: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).sin()).collect();
        // Spread well past ±clip on both sides.
        let grad: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 40.0).collect();
        assert!(grad.iter().any(|g| *g > 5.0) && grad.iter().any(|g| *g < -5.0));

        for clip in [5.0, f32::INFINITY] {
            let cfg = AdamCfg {
                clip,
                t: 1,
                ..AdamCfg::new(0.5, 0.0)
            };
            let mut want = param.clone();
            AdamState::new().step(&mut want, &grad, &cfg, false);

            let mk = |d: &[f32]| GTensor::from_host(&gpu, &Tensor::new(&[n], d.to_vec()));
            let mut t = [mk(&param), mk(&grad), mk(&vec![0.0; n]), mk(&vec![0.0; n])];
            let mut arena = {
                let [p, g, m, v] = &mut t;
                ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)])
            };
            // `bind` clears the gradients: seed through the arena's own buffer.
            t[1].copy_from(&gpu, &mk(&grad));
            arena.step(&gpu, &cfg);
            let got = t[0].to_host(&gpu).data;
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() < 0.02,
                    "clip {clip}, element {i} (grad {}): gpu {a} vs cpu {b}",
                    grad[i]
                );
            }
        }
    }

    /// The global norm spans every arena it is given and skips frozen gradients, and a
    /// clipped step is bit-for-bit the step those gradients would take pre-scaled by
    /// the factor on the host. Two arenas of uneven size, so a norm that read one
    /// arena, or that included the frozen tail, gives a different number.
    #[test]
    fn grad_norm_clip_scales_the_whole_update() {
        let Some(gpu) = super::super::test_gpu() else {
            return;
        };
        let sizes = [3000, 700];
        let frozen = 300;
        let grads: Vec<Vec<f32>> = sizes
            .iter()
            .enumerate()
            .map(|(a, &n)| (0..n).map(|i| ((i + 7 * a) as f32 * 0.13).sin()).collect())
            .collect();
        let frozen_grad = vec![50.0; frozen];
        let mk = |d: &[f32]| GTensor::from_host(&gpu, &Tensor::new(&[d.len()], d.to_vec()));
        let start = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.05).cos()).collect() };

        // Each arena: its stepped tensor, plus a frozen one in the first.
        let build = || -> Vec<Vec<[GTensor<f32>; 4]>> {
            sizes
                .iter()
                .enumerate()
                .map(|(a, &n)| {
                    let mut ts = vec![[mk(&start(n)), mk(&vec![0.0; n]), unbacked(&gpu), unbacked(&gpu)]];
                    if a == 0 {
                        ts.push([mk(&start(frozen)), mk(&vec![0.0; frozen]), unbacked(&gpu), unbacked(&gpu)]);
                    }
                    ts
                })
                .collect()
        };
        let bind = |ts: &mut Vec<[GTensor<f32>; 4]>| {
            let slots = ts
                .iter_mut()
                .enumerate()
                .map(|(i, [p, g, m, v])| {
                    let kind = if i == 0 { ParamKind::NoDecay } else { ParamKind::Frozen };
                    ParamSlot::new(p, g, m, v, kind)
                })
                .collect();
            ParamArena::bind(&gpu, slots)
        };
        let (mut clipped, mut twin) = (build(), build());
        let mut a_clip: Vec<ParamArena> = clipped.iter_mut().map(bind).collect();
        let mut a_twin: Vec<ParamArena> = twin.iter_mut().map(bind).collect();

        let want: f32 = grads.iter().flatten().map(|g| g * g).sum::<f32>().sqrt();
        let mut norm = GradNorm::new(&gpu, 2);
        let seed = |ts: &mut Vec<Vec<[GTensor<f32>; 4]>>, scale: f32| {
            for (a, g) in grads.iter().enumerate() {
                let g: Vec<f32> = g.iter().map(|x| x * scale).collect();
                ts[a][0][1].copy_from(&gpu, &mk(&g));
            }
            ts[0][1][1].copy_from(&gpu, &mk(&frozen_grad));
        };

        seed(&mut clipped, 1.0);
        norm.clip(&gpu, &[&a_clip[0], &a_clip[1]], f32::INFINITY);
        let out = gpu.stream.clone_dtoh(&norm.out).unwrap();
        assert!((out[1] - want).abs() < want * 1e-5, "norm {} vs {want}", out[1]);
        assert_eq!(out[0], 1.0, "an infinite max_norm must not scale");

        norm.clip(&gpu, &[&a_clip[0], &a_clip[1]], want / 4.0);
        let factor = gpu.stream.clone_dtoh(&norm.out).unwrap()[0];
        assert!((factor - 0.25).abs() < 1e-5, "factor {factor}");

        seed(&mut twin, factor);
        let cfg = AdamCfg {
            t: 1,
            ..AdamCfg::new(1e-2, 0.0)
        };
        for (c, t) in a_clip.iter_mut().zip(a_twin.iter_mut()) {
            c.step_scaled(&gpu, &cfg, Some(&norm));
            t.step(&gpu, &cfg);
        }
        for a in 0..sizes.len() {
            let (got, exp) = (clipped[a][0][0].to_host(&gpu).data, twin[a][0][0].to_host(&gpu).data);
            assert_eq!(got, exp, "arena {a}: clipped step differs from the pre-scaled one");
            assert_ne!(got, start(sizes[a]), "arena {a} did not step");
        }
    }
}
