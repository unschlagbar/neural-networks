//! Column sums (bias gradients), row broadcasts and row dot products.

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use crate::gpu::ops::*;

use crate::gpu::{GTensor, Gpu};

/// Column sums, row broadcasts and row dot products on one device.
#[derive(Clone, Copy)]
pub struct Reduce<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn reduce(&self) -> Reduce<'_> {
        Reduce { gpu: self }
    }
}

/// An operand that may be stored fp32 or narrow, borrowed for one launch.
///
/// Lets one launcher serve both widths of e.g. RMSNorm's output.
#[derive(Clone, Copy)]
pub enum WideOrSlab<'a> {
    F32(&'a GTensor<f32>),
    Slab(&'a SlabBuf),
}

impl<'a> WideOrSlab<'a> {
    pub fn as_2d(&self) -> (usize, usize) {
        match self {
            WideOrSlab::F32(t) => t.as_2d(),
            WideOrSlab::Slab(SlabBuf::F32(t)) => t.as_2d(),
            WideOrSlab::Slab(SlabBuf::Bf16(t)) => t.as_2d(),
        }
    }

    /// Pick between a kernel's fp32 and `_slab` entry points.
    ///
    pub(crate) fn pick(&self, wide: &'static str, narrow: &'static str) -> &'static str {
        match self {
            WideOrSlab::Slab(SlabBuf::Bf16(_)) => narrow,
            _ => wide,
        }
    }

    /// Device address, for a kernel parameter whose width the kernel name decides.
    fn addr(&self, gpu: &Gpu) -> u64 {
        match self {
            WideOrSlab::F32(t) => gpu.rms().addr_or_null(Some(*t)),
            WideOrSlab::Slab(SlabBuf::F32(t)) => gpu.rms().addr_or_null(Some(t)),
            WideOrSlab::Slab(SlabBuf::Bf16(t)) => gpu.rms().addr_or_null(Some(t)),
        }
    }
}

/// Push a [`WideOrSlab`] as the next kernel argument.
macro_rules! push_wos {
    ($lb:expr, $v:expr) => {
        match $v {
            $crate::gpu::ops::WideOrSlab::F32(t) => $lb.arg(&t.buf),
            $crate::gpu::ops::WideOrSlab::Slab($crate::gpu::ops::SlabBuf::F32(t)) => {
                $lb.arg(&t.buf)
            }
            $crate::gpu::ops::WideOrSlab::Slab($crate::gpu::ops::SlabBuf::Bf16(t)) => {
                $lb.arg(&t.buf)
            }
        }
    };
}

pub(crate) use push_wos;

/// The operands of one `col_sum` launch, as device addresses (null when absent).
pub(crate) struct ColSumOps {
    dy: u64,
    mul: u64,
    use_mul: i32,
    div: u64,
    use_div: i32,
    /// Only the `_narrow` kernels take this argument.
    nout: Option<u64>,
}

/// Column tiles one banded `col_sum` launch may have: the length of
/// [`Gpu::col_sum_tickets`](crate::gpu::Gpu::col_sum_tickets). 32 columns per tile.
pub const COL_SUM_TICKETS: usize = 4096;

impl Reduce<'_> {
    /// Copy `bias` (`[N]`) into every row of `out` (`[rows, N]`).
    pub fn broadcast_row(&self, out: &mut GTensor<f32>, bias: &GTensor<f32>) {
        let (rows, n) = (out.rows(), out.cols());
        let (rows_i, n_i) = (rows as i32, n as i32);
        let f = self.gpu.kernels.get("broadcast_row");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf).arg(&bias.buf).arg(&rows_i).arg(&n_i);
        let threads = n.clamp(32, 256).next_power_of_two().min(1024) as u32;
        let blocks = rows.clamp(1, 65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("broadcast_row");
    }

    /// [`Self::broadcast_row`] with a residual folded in: `out = resid + bias`, so a projection
    /// feeding a residual seeds its output with the sum and the trailing add needs no
    /// kernel. `resid` and `out` may not alias.
    pub fn broadcast_row_resid(
        &self,
        out: &mut GTensor<f32>,
        resid: &GTensor<f32>,
        bias: &GTensor<f32>,
    ) {
        let (rows, n) = (out.rows(), out.cols());
        assert_eq!(
            resid.dims(),
            out.dims(),
            "broadcast_row_resid — residual shape"
        );
        assert_eq!(bias.len(), n, "broadcast_row_resid — bias width");
        let (rows_i, n_i) = (rows as i32, n as i32);
        let f = self.gpu.kernels.get("broadcast_row_resid");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf)
            .arg(&resid.buf)
            .arg(&bias.buf)
            .arg(&rows_i)
            .arg(&n_i);
        let threads = n.clamp(32, 256).next_power_of_two().min(1024) as u32;
        let blocks = rows.clamp(1, 65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }.expect("broadcast_row_resid");
    }

    /// Accumulate the column sum of `dy` (`[rows, N]`) into `db` (`[N]`) — the bias
    /// gradient.
    pub fn add_col_sum(
        &self,
        db: &mut GTensor<f32>,
        dy: &GTensor<f32>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        self.col_sum_into(db, WideOrSlab::F32(dy), None, None, cache, None);
    }

    /// [`Self::add_col_sum`] that also writes `dy` narrowed to bf16 into `out`, in the same pass
    /// over `dy` (bit-identical to [`GTensor::store`](crate::gpu::GTensor::store)).
    pub fn add_col_sum_narrow(
        &self,
        db: &mut GTensor<f32>,
        dy: &GTensor<f32>,
        out: &mut crate::gpu::GTensor<u16>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        use cudarc::driver::DevicePtrMut;
        assert_eq!(out.len(), dy.len(), "add_col_sum_narrow: output size");
        let (p, _rec) = out.buf.device_ptr_mut(&self.gpu.stream);
        self.col_sum_into(db, WideOrSlab::F32(dy), None, None, cache, Some(p));
    }

    /// [`Self::add_col_sum`] over a `dy` stored at either width.
    pub fn add_col_sum_slab(
        &self,
        db: &mut GTensor<f32>,
        dy: &SlabBuf,
        cache: &crate::gpu::temp::TempCache,
    ) {
        self.col_sum_into(db, WideOrSlab::Slab(dy), None, None, cache, None);
    }

    /// [`Self::add_col_sum`] over the elementwise product `dy ⊙ mul` — RMSNorm's `dgamma`,
    /// which is the same reduction with one more operand.
    pub fn add_col_sum_mul(
        &self,
        db: &mut GTensor<f32>,
        dy: &GTensor<f32>,
        mul: &GTensor<f32>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        assert_eq!(dy.len(), mul.len(), "add_col_sum_mul: operand sizes");
        self.col_sum_into(
            db,
            WideOrSlab::F32(dy),
            Some(WideOrSlab::F32(mul)),
            None,
            cache,
            None,
        );
    }

    /// [`Self::add_col_sum_mul`] with each column divided by `div[o]` after the reduction.
    pub fn add_col_sum_mul_div(
        &self,
        db: &mut GTensor<f32>,
        dy: &GTensor<f32>,
        mul: WideOrSlab<'_>,
        div: &GTensor<f32>,
        cache: &crate::gpu::temp::TempCache,
    ) {
        assert_eq!(
            dy.as_2d(),
            mul.as_2d(),
            "add_col_sum_mul_div: operand shapes"
        );
        assert_eq!(db.len(), div.len(), "add_col_sum_mul_div: divisor width");
        self.col_sum_into(db, WideOrSlab::F32(dy), Some(mul), Some(div), cache, None);
    }

    /// `db[o] += Σ_r dy[r, o]` (times `mul[r, o]` if given), **deterministically**.
    pub(crate) fn col_sum_into(
        &self,
        db: &mut GTensor<f32>,
        dy: WideOrSlab<'_>,
        mul: Option<WideOrSlab<'_>>,
        div: Option<&GTensor<f32>>,
        cache: &crate::gpu::temp::TempCache,
        // Device address of a bf16 copy of an fp32 `dy` to write alongside.
        nout: Option<u64>,
    ) {
        // `as_2d`, not `rows()`/`cols()`: RMSNorm hands this a `[B, T, d]` activation.
        let (rows, n) = dy.as_2d();
        assert_eq!(db.len(), n, "col_sum: db width");
        let (rows_i, n_i) = (rows as i32, n as i32);
        const THREADS: usize = 512;
        let bx = n.next_power_of_two().clamp(1, 32);
        let by = (THREADS / bx).min(rows.next_power_of_two()).max(1);
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(bx) as u32, 1, 1),
            block_dim: (bx as u32, by as u32, 1),
            shared_mem_bytes: (bx * by * std::mem::size_of::<f32>()) as u32,
        };
        // The kernel reads `Elementwise::mul` and `div` only under their flags, so an absent one is null.
        let names = match (dy, mul) {
            _ if nout.is_some() => {
                assert!(
                    mul.is_none() && div.is_none() && matches!(dy, WideOrSlab::F32(_)),
                    "col_sum: only a plain fp32 dy is narrowed"
                );
                ("add_col_sum_narrow", "col_sum_part_narrow")
            }
            (WideOrSlab::Slab(SlabBuf::Bf16(_)), None) => {
                ("add_col_sum_dy_slab", "col_sum_part_dy_slab")
            }
            (WideOrSlab::Slab(SlabBuf::Bf16(_)), Some(_)) => {
                panic!("col_sum: a narrow dy takes no second operand")
            }
            (_, Some(m)) => (
                m.pick("add_col_sum", "add_col_sum_slab"),
                m.pick("col_sum_part", "col_sum_part_slab"),
            ),
            (_, None) => ("add_col_sum", "col_sum_part"),
        };
        let ops = ColSumOps {
            dy: dy.addr(self.gpu),
            mul: mul.map_or(0, |m| m.addr(self.gpu)),
            use_mul: mul.is_some() as i32,
            div: self.gpu.rms().addr_or_null(div),
            use_div: div.is_some() as i32,
            nout,
        };

        let bands = self.col_sum_bands(rows, by, cfg.grid_dim.0 as usize);
        if bands > 1 {
            self.col_sum_banded(db, names.1, &ops, rows, n, bx, by, cfg, bands, cache);
            return;
        }
        let f = self.gpu.kernels.get(names.0);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut db.buf)
            .arg(&ops.dy)
            .arg(&ops.mul)
            .arg(&ops.use_mul)
            .arg(&ops.div)
            .arg(&ops.use_div)
            .arg(&rows_i)
            .arg(&n_i);
        if let Some(p) = &ops.nout {
            lb.arg(p);
        }
        unsafe { lb.launch(cfg) }.expect("add_col_sum");
    }

    /// How many row bands to cut the reduction into — see `col_sum_part`.
    pub(crate) fn col_sum_bands(&self, rows: usize, by: usize, grid_x: usize) -> usize {
        const ROWS_PER_THREAD: usize = 4;
        let want = (4 * self.gpu.sm_count).div_ceil(grid_x.max(1));
        let afford = rows / (by * ROWS_PER_THREAD).max(1);
        want.min(afford).max(1)
    }

    /// [`Self::col_sum_into`] over `bands` row bands: a partial per band, then a fold.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn col_sum_banded(
        &self,
        db: &mut GTensor<f32>,
        name: &'static str,
        ops: &ColSumOps,
        rows: usize,
        n: usize,
        bx: usize,
        by: usize,
        cfg: LaunchConfig,
        bands: usize,
        cache: &crate::gpu::temp::TempCache,
    ) {
        let (rows_i, n_i) = (rows as i32, n as i32);
        let band_i = rows.div_ceil(bands) as i32;
        assert!(
            cfg.grid_dim.0 as usize <= COL_SUM_TICKETS,
            "col_sum: {n} columns exceed the ticket buffer"
        );
        let mut part = cache.get::<f32>(self.gpu, &[bands, n]);
        let f = self.gpu.kernels.get(name);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut db.buf)
            .arg(&mut part.buf)
            .arg(&ops.dy)
            .arg(&ops.mul)
            .arg(&ops.use_mul)
            .arg(&ops.div)
            .arg(&ops.use_div)
            .arg(&*self.gpu.col_sum_tickets)
            .arg(&rows_i)
            .arg(&n_i)
            .arg(&band_i);
        if let Some(p) = &ops.nout {
            lb.arg(p);
        }
        let part_cfg = LaunchConfig {
            grid_dim: (cfg.grid_dim.0, bands as u32, 1),
            block_dim: (bx as u32, by as u32, 1),
            shared_mem_bytes: cfg.shared_mem_bytes,
        };
        unsafe { lb.launch(part_cfg) }.expect("col_sum_part");
    }

    /// `out[r] += Σ_w x[r,w]·y[r,w]` for `[R, W]` operands (`out` is `[R]`).
    pub fn row_dot_add(
        &self,
        out: &mut GTensor<f32>,
        x: &GTensor<f32>,
        y: &GTensor<f32>,
        w: usize,
    ) {
        let r = out.len();
        assert_eq!(x.len(), r * w, "row_dot_add: x length mismatch");
        assert_eq!(y.len(), r * w, "row_dot_add: y length mismatch");
        let (wi, ri) = (w as i32, r as i32);
        let f = self.gpu.kernels.get("row_dot_add");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf)
            .arg(&x.buf)
            .arg(&y.buf)
            .arg(&wi)
            .arg(&ri);
        unsafe { lb.launch(CrossEntropy::row_block_cfg(r, w)) }.expect("row_dot_add");
    }

    /// `out[g] += Σ_e x[g,e]·y[g,e]` for `[G, E]` operands (`out` is `[G]`) — the
    /// per-head reduction behind `dg`.
    pub fn group_dot_add(&self, out: &mut GTensor<f32>, x: &GTensor<f32>, y: &GTensor<f32>) {
        let g = out.len();
        let e = x.len() / g;
        assert_eq!(x.len(), y.len(), "group_dot_add: x/y length mismatch");
        assert_eq!(
            x.len(),
            g * e,
            "group_dot_add: not divisible by group count"
        );
        let (ei, gi) = (e as i32, g as i32);
        let f = self.gpu.kernels.get("group_dot_add");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf)
            .arg(&x.buf)
            .arg(&y.buf)
            .arg(&ei)
            .arg(&gi);
        unsafe { lb.launch(CrossEntropy::row_block_cfg(g, e)) }.expect("group_dot_add");
    }

    /// `*dst += inv · Σ src[..n]`, entirely on the device.
    pub(crate) fn sum_into(
        &self,
        src: &CudaSlice<f32>,
        n: usize,
        inv: f32,
        dst: &mut CudaSlice<f32>,
    ) {
        let n_i = n as i32;
        let f = self.gpu.kernels.get("sum_accum");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(src).arg(dst).arg(&n_i).arg(&inv);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        unsafe { lb.launch(cfg) }.expect("sum_accum");
    }
}
