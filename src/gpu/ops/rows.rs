//! Row movement: time slices of `[B, T, ·]` tensors, row scatter, routing and packing.

use cudarc::driver::{CudaView, PushKernelArg};

use crate::gpu::{GTensor, Gpu};

/// Row movement on one device: time slices, scatter, routing and packing.
#[derive(Clone, Copy)]
pub struct Rows<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn rows(&self) -> Rows<'_> {
        Rows { gpu: self }
    }
}

/// Most tensors one batched slice/unslice launch can carry. Must match
/// `SLICE_BATCH_MAX` in `mlstm_ops.cu`.
pub const SLICE_BATCH_MAX: usize = 8;

/// Kernel-argument twin of `SliceBatch` in `mlstm_ops.cu`. Passed by value, so the
/// field order and types must match the `.cu` definition exactly.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SliceBatchArg {
    src: [u64; SLICE_BATCH_MAX],
    dst: [u64; SLICE_BATCH_MAX],
    w: [i32; SLICE_BATCH_MAX],
    off: [i32; SLICE_BATCH_MAX + 1],
    n: i32,
}

// SAFETY: a plain-old-data struct of pointers and integers, passed by value as a

// kernel argument exactly as `cudarc` does for the scalar types.

unsafe impl cudarc::driver::DeviceRepr for SliceBatchArg {}

impl Rows<'_> {
    /// [`Self::slice_t`] with the `[BH, T, W]` interpretation given explicitly, so a rank-2
    /// `[BH, T]` tensor can be sliced as `[BH, T, 1]` without being reshaped.
    pub fn slice_t_as(
        &self,
        x: &GTensor<f32>,
        bh: usize,
        t: usize,
        w: usize,
        c0: usize,
        len: usize,
    ) -> GTensor<f32> {
        assert_eq!(
            bh * t * w,
            x.len(),
            "slice_t_as: dims do not cover the tensor"
        );
        self.slice_t_inner(x, bh, t, w, c0, len)
    }

    /// Extract the T-range `[c0, c0+len)` of a head-major `[BH, T, W]` tensor.
    pub fn slice_t(&self, x: &GTensor<f32>, c0: usize, len: usize) -> GTensor<f32> {
        let (bh, t, w) = (x.shape[0], x.shape[1], x.shape[2]);
        self.slice_t_inner(x, bh, t, w, c0, len)
    }

    pub(crate) fn slice_t_inner(
        &self,
        x: &GTensor<f32>,
        bh: usize,
        t: usize,
        w: usize,
        c0: usize,
        len: usize,
    ) -> GTensor<f32> {
        assert!(
            c0 + len <= t,
            "slice_t: chunk [{c0}, {}) out of range T={t}",
            c0 + len
        );
        let mut out = GTensor::uninit(self.gpu, &[bh, len, w]);
        let total = bh * len * w;
        let (ti, li, c0i, wi, total_i) = (t as i32, len as i32, c0 as i32, w as i32, total as i32);
        let f = self.gpu.kernels.get("slice_t");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&x.buf)
            .arg(&mut out.buf)
            .arg(&ti)
            .arg(&li)
            .arg(&c0i)
            .arg(&wi)
            .arg(&total_i);
        unsafe { lb.launch(self.gpu.elem_cfg(total as u32)) }.expect("slice_t");
        out
    }

    /// Slice the same T-range out of several tensors in one launch.
    pub fn slice_t_batch(
        &self,
        srcs: &[(&GTensor<f32>, usize)],
        bh: usize,
        t: usize,
        c0: usize,
        len: usize,
    ) -> Vec<GTensor<f32>> {
        assert!(
            srcs.len() <= SLICE_BATCH_MAX,
            "slice_t_batch: {} tensors exceeds SLICE_BATCH_MAX",
            srcs.len()
        );
        assert!(
            c0 + len <= t,
            "slice_t_batch: chunk [{c0}, {}) out of range T={t}",
            c0 + len
        );

        let mut outs: Vec<GTensor<f32>> = srcs
            .iter()
            .map(|&(_, w)| GTensor::uninit(self.gpu, &[bh, len, w]))
            .collect();
        let mut a = SliceBatchArg {
            src: [0; SLICE_BATCH_MAX],
            dst: [0; SLICE_BATCH_MAX],
            w: [0; SLICE_BATCH_MAX],
            off: [0; SLICE_BATCH_MAX + 1],
            n: srcs.len() as i32,
        };
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        let mut total = 0usize;
        {
            let mut guards = Vec::with_capacity(srcs.len() * 2);
            for (i, (&(x, w), out)) in srcs.iter().zip(outs.iter_mut()).enumerate() {
                assert_eq!(
                    bh * t * w,
                    x.len(),
                    "slice_t_batch: dims do not cover the tensor"
                );
                let (ps, gs) = x.buf.device_ptr(&self.gpu.stream);
                let (pd, gd) = out.buf.device_ptr_mut(&self.gpu.stream);
                a.src[i] = ps;
                a.dst[i] = pd;
                guards.push(gs);
                guards.push(gd);
                a.w[i] = w as i32;
                a.off[i] = total as i32;
                total += bh * len * w;
            }
            a.off[srcs.len()] = total as i32;

            let (ti, li, c0i, total_i) = (t as i32, len as i32, c0 as i32, total as i32);
            let f = self.gpu.kernels.get("slice_t_batch");
            let mut lb = self.gpu.stream.launch_builder(&f);
            lb.arg(&a).arg(&ti).arg(&li).arg(&c0i).arg(&total_i);
            unsafe { lb.launch(self.gpu.elem_cfg(total as u32)) }.expect("slice_t_batch");
        }
        outs
    }

    /// Write several chunks back into their full tensors in one launch — the
    /// [`Self::slice_t_batch`] inverse. Each entry is `(dst, src, W)`, with `W` explicit for
    /// the same reason as in `Self::slice_t_batch`: a source may be rank-2.
    pub fn unslice_t_batch(
        &self,
        pairs: &mut [(&mut GTensor<f32>, &GTensor<f32>, usize)],
        bh: usize,
        t: usize,
        c0: usize,
        len: usize,
    ) {
        assert!(
            pairs.len() <= SLICE_BATCH_MAX,
            "unslice_t_batch: {} tensors exceeds SLICE_BATCH_MAX",
            pairs.len()
        );
        assert!(
            c0 + len <= t,
            "unslice_t_batch: chunk [{c0}, {}) out of range T={t}",
            c0 + len
        );

        let mut a = SliceBatchArg {
            src: [0; SLICE_BATCH_MAX],
            dst: [0; SLICE_BATCH_MAX],
            w: [0; SLICE_BATCH_MAX],
            off: [0; SLICE_BATCH_MAX + 1],
            n: pairs.len() as i32,
        };
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        let n_pairs = pairs.len();
        let mut guards = Vec::with_capacity(n_pairs * 2);
        let mut total = 0usize;
        for (i, (dst, src, w)) in pairs.iter_mut().enumerate() {
            let w = *w;
            assert_eq!(
                bh * t * w,
                dst.len(),
                "unslice_t_batch: dims do not cover the destination"
            );
            assert_eq!(
                src.len(),
                bh * len * w,
                "unslice_t_batch: source size mismatch"
            );
            let (ps, gs) = src.buf.device_ptr(&self.gpu.stream);
            let (pd, gd) = dst.buf.device_ptr_mut(&self.gpu.stream);
            a.src[i] = ps;
            a.dst[i] = pd;
            guards.push(gs);
            guards.push(gd);
            a.w[i] = w as i32;
            a.off[i] = total as i32;
            total += bh * len * w;
        }
        a.off[n_pairs] = total as i32;

        let (ti, li, c0i, total_i) = (t as i32, len as i32, c0 as i32, total as i32);
        let f = self.gpu.kernels.get("unslice_t_batch");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&a).arg(&ti).arg(&li).arg(&c0i).arg(&total_i);
        unsafe { lb.launch(self.gpu.elem_cfg(total as u32)) }.expect("unslice_t_batch");
    }

    /// Write `src` `[BH, len, W]` back into the T-range `[c0, c0+len)` of `dst`
    /// `[BH, T, W]`. Chunks partition T, so this is a store, not an accumulate.
    pub fn unslice_t_as(&self, dst: &mut GTensor<f32>, src: &GTensor<f32>, len: usize, c0: usize) {
        let (bh, t, w) = (dst.shape[0], dst.shape[1], dst.shape[2]);
        self.unslice_t_inner(dst, src, bh, t, w, len, c0);
    }

    pub fn unslice_t(&self, dst: &mut GTensor<f32>, src: &GTensor<f32>, c0: usize) {
        let (bh, t, w) = (dst.shape[0], dst.shape[1], dst.shape[2]);
        let len = src.shape[1];
        self.unslice_t_inner(dst, src, bh, t, w, len, c0);
    }

    pub(crate) fn unslice_t_inner(
        &self,
        dst: &mut GTensor<f32>,
        src: &GTensor<f32>,
        bh: usize,
        t: usize,
        w: usize,
        len: usize,
        c0: usize,
    ) {
        assert!(
            c0 + len <= t,
            "unslice_t: chunk [{c0}, {}) out of range T={t}",
            c0 + len
        );
        let total = bh * len * w;
        let (ti, li, c0i, wi, total_i) = (t as i32, len as i32, c0 as i32, w as i32, total as i32);
        let f = self.gpu.kernels.get("unslice_t");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut dst.buf)
            .arg(&src.buf)
            .arg(&ti)
            .arg(&li)
            .arg(&c0i)
            .arg(&wi)
            .arg(&total_i);
        unsafe { lb.launch(self.gpu.elem_cfg(total as u32)) }.expect("unslice_t");
    }

    /// Copy rows of `src` into arbitrary rows of `dst`: `dst[row_ids[i]] = src[i]`.
    /// The inverse (pulling those rows back out) is [`Embedding::gather`](crate::gpu::ops::Embedding::gather) with the same
    /// row ids, treating the matrix as the "table".
    pub fn scatter(&self, dst: &mut GTensor<f32>, src: &GTensor<f32>, row_ids: &[usize]) {
        assert_eq!(
            src.rows(),
            row_ids.len(),
            "scatter_rows: row_ids len != src rows"
        );
        self.scatter_u32(
            dst,
            src,
            &self.gpu.embedding().upload_ids(row_ids).slice(..),
        );
    }

    /// [`Self::scatter`] against row ids already resident on the device. The row
    /// count comes from `src`, so the id buffer may be a larger reused allocation.
    pub fn scatter_u32(&self, dst: &mut GTensor<f32>, src: &GTensor<f32>, ids: &CudaView<'_, u32>) {
        let dim = src.cols();
        let rows = src.rows();
        let (dim_i, rows_i) = (dim as i32, rows as i32);
        let f = self.gpu.kernels.get("scatter_rows");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut dst.buf)
            .arg(&src.buf)
            .arg(ids)
            .arg(&dim_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * dim) as u32)) }.expect("scatter_rows");
    }

    /// `dst[dst_ids[i]] = src[src_ids[i]]` for `rows` rows of `dim` floats — a gather and a
    /// scatter in one pass, with no temporary between them.
    pub fn route_u32(
        &self,
        dst: &mut GTensor<f32>,
        src: &GTensor<f32>,
        src_ids: &CudaView<'_, u32>,
        dst_ids: &CudaView<'_, u32>,
        rows: usize,
    ) {
        let dim = src.cols();
        assert_eq!(dim, dst.cols(), "route_rows: width {dim} != {}", dst.cols());
        let (dim_i, rows_i) = (dim as i32, rows as i32);
        let f = self.gpu.kernels.get("route_rows");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut dst.buf)
            .arg(&src.buf)
            .arg(src_ids)
            .arg(dst_ids)
            .arg(&dim_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * dim) as u32)) }.expect("route_rows");
    }

    /// `dst[ids[i]] = src[i * stride + offset]` — the rectangle-to-window half of a
    /// readout. A group holds one word length, so the rectangle side needs no id table.
    pub fn pack_u32(
        &self,
        dst: &mut GTensor<f32>,
        src: &GTensor<f32>,
        ids: &cudarc::driver::CudaView<'_, u32>,
        stride: usize,
        offset: usize,
        rows: usize,
    ) {
        self.strided("pack_rows", dst, src, ids, stride, offset, rows);
    }

    /// `dst[i * stride + offset] = src[ids[i]]` — the window-to-rectangle direction of
    /// [`Self::pack_u32`].
    pub fn unpack_u32(
        &self,
        dst: &mut GTensor<f32>,
        src: &GTensor<f32>,
        ids: &cudarc::driver::CudaView<'_, u32>,
        stride: usize,
        offset: usize,
        rows: usize,
    ) {
        self.strided("unpack_rows", dst, src, ids, stride, offset, rows);
    }

    /// Both strided readouts take the same arguments and differ only in which side the
    /// id table addresses, so the launch is written once.
    pub(crate) fn strided(
        &self,
        kernel: &str,
        dst: &mut GTensor<f32>,
        src: &GTensor<f32>,
        ids: &cudarc::driver::CudaView<'_, u32>,
        stride: usize,
        offset: usize,
        rows: usize,
    ) {
        let dim = src.cols();
        assert_eq!(dim, dst.cols(), "{kernel}: width {dim} != {}", dst.cols());
        assert!(
            offset < stride,
            "{kernel}: offset {offset} outside stride {stride}"
        );
        let (stride_i, offset_i) = (stride as i32, offset as i32);
        let (dim_i, rows_i) = (dim as i32, rows as i32);
        let f = self.gpu.kernels.get(kernel);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut dst.buf)
            .arg(&src.buf)
            .arg(ids)
            .arg(&stride_i)
            .arg(&offset_i)
            .arg(&dim_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * dim) as u32)) }.expect("strided rows");
    }
}
