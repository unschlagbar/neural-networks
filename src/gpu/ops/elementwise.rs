//! Elementwise kernels: scale, sigmoid, soft cap, add, multiply, fills.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::{GTensor, Gpu};

/// Elementwise kernels on one device.
#[derive(Clone, Copy)]
pub struct Elementwise<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn elem(&self) -> Elementwise<'_> {
        Elementwise { gpu: self }
    }
}

impl Elementwise<'_> {
    /// In-place scale: `x *= s`. The mLSTM k-projection's `1/√dqk`.
    pub fn scale_(&self, x: &mut GTensor<f32>, s: f32) {
        let n = x.len();
        let n_i = n as i32;
        let f = self.gpu.kernels.get("scale_inplace");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut x.buf).arg(&s).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("scale_inplace");
    }

    /// In-place numerically-stable sigmoid. The mLSTM o-gate projection.
    pub fn sigmoid_(&self, x: &mut GTensor<f32>) {
        let n = x.len();
        let n_i = n as i32;
        let f = self.gpu.kernels.get("sigmoid_inplace");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut x.buf).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("sigmoid_inplace");
    }

    /// SoftCap forward: `y = cap · tanh(x / cap)`.
    pub fn softcap(&self, x: &GTensor<f32>, cap: f32) -> GTensor<f32> {
        let mut y = GTensor::uninit(self.gpu, x.dims());
        self.softcap_into(x, &mut y, cap);
        y
    }

    /// [`Self::softcap`] into a caller-owned `y` of `x`'s shape.
    pub fn softcap_into(&self, x: &GTensor<f32>, y: &mut GTensor<f32>, cap: f32) {
        assert_eq!(y.dims(), x.dims(), "softcap_forward: output shape");
        let n = x.len();
        let n_i = n as i32;
        let f = self.gpu.kernels.get("softcap_forward");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&x.buf).arg(&mut y.buf).arg(&cap).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("softcap_forward");
    }

    /// SoftCap backward: `dx = dy · (1 − (y/cap)²)`, using the saved output `y`.
    pub fn softcap_bwd(&self, dy: &GTensor<f32>, y: &GTensor<f32>, cap: f32) -> GTensor<f32> {
        let mut dx = GTensor::uninit(self.gpu, dy.dims());
        self.softcap_bwd_into(dy, y, &mut dx, cap);
        dx
    }

    /// [`Self::softcap_bwd`] into a caller-owned `dx` of `dy`'s shape.
    pub fn softcap_bwd_into(
        &self,
        dy: &GTensor<f32>,
        y: &GTensor<f32>,
        dx: &mut GTensor<f32>,
        cap: f32,
    ) {
        assert_eq!(dx.dims(), dy.dims(), "softcap_backward: output shape");
        let n = dy.len();
        let n_i = n as i32;
        let f = self.gpu.kernels.get("softcap_backward");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dy.buf)
            .arg(&y.buf)
            .arg(&mut dx.buf)
            .arg(&cap)
            .arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("softcap_backward");
    }

    /// Fill `t` with a constant.
    pub fn fill(&self, t: &mut GTensor<f32>, v: f32) {
        let n = t.len();
        let n_i = n as i32;
        let f = self.gpu.kernels.get("fill_const");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut t.buf).arg(&v).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("fill_const");
    }

    /// Set columns `off..off + n` of each listed row of the row-major `t` (row stride `ld`)
    /// to `v`.
    pub fn fill_rows(
        &self,
        t: &mut GTensor<f32>,
        rows: &[usize],
        ld: usize,
        off: usize,
        n: usize,
        v: f32,
    ) {
        assert!(
            off + n <= ld,
            "fill_rows: columns {off}+{n} past the row of {ld}"
        );
        let f = self.gpu.kernels.get("fill_rows");
        for part in rows.chunks(8) {
            assert!(
                part.iter().all(|&r| (r + 1) * ld <= t.capacity()),
                "fill_rows: row past the tensor"
            );
            let mut r = [0i32; 8];
            for (d, &s) in r.iter_mut().zip(part) {
                *d = s as i32;
            }
            let (count, ld_i, off_i, n_i) = (part.len() as i32, ld as i32, off as i32, n as i32);
            let mut lb = self.gpu.stream.launch_builder(&f);
            lb.arg(&mut t.buf);
            for x in &r {
                lb.arg(x);
            }
            lb.arg(&count).arg(&ld_i).arg(&off_i).arg(&n_i).arg(&v);
            let cfg = LaunchConfig {
                grid_dim: (part.len() as u32, 1, 1),
                block_dim: (n.next_multiple_of(32).min(256) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { lb.launch(cfg) }.expect("fill_rows");
        }
    }

    /// [`Self::fill_rows`] for the rows of `t` (`[rows, ld]`) where the device `i32[rows]` at
    /// `mask` is non-zero.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_rows_mask(
        &self,
        t: &mut GTensor<f32>,
        mask: u64,
        rows: usize,
        ld: usize,
        off: usize,
        n: usize,
        v: f32,
    ) {
        assert!(mask != 0, "fill_rows_mask: no mask");
        assert!(
            off + n <= ld && rows * ld <= t.capacity(),
            "fill_rows_mask: shape"
        );
        let f = self.gpu.kernels.get("fill_rows_mask");
        let (rows_i, ld_i, off_i, n_i) = (rows as i32, ld as i32, off as i32, n as i32);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut t.buf)
            .arg(&mask)
            .arg(&rows_i)
            .arg(&ld_i)
            .arg(&off_i)
            .arg(&n_i)
            .arg(&v);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * n) as u32)) }.expect("fill_rows_mask");
    }

    /// Set `n` elements of `t`, starting at element `at`, to `value`: one stream-ordered
    /// 32-bit memset, no kernel.
    pub fn fill_range(&self, t: &mut GTensor<f32>, at: usize, n: usize, value: f32) {
        use cudarc::driver::DevicePtrMut;
        assert!(
            at + n <= t.capacity(),
            "fill_f32: {at}+{n} past {}",
            t.capacity()
        );
        let (p, _rec) = t.buf.device_ptr_mut(&self.gpu.stream);
        // SAFETY: the range was checked against the allocation above.
        unsafe { self.memset_d32(p + (at * size_of::<f32>()) as u64, n, value.to_bits()) };
    }

    /// Set `n` 32-bit words at device address `addr` to `bits`, ordered on the compute
    /// stream.
    ///
    /// # Safety
    /// `addr .. addr + 4n` must lie inside one live device allocation.
    pub unsafe fn memset_d32(&self, addr: u64, n: usize, bits: u32) {
        // SAFETY: the caller vouches for the range.
        let r = unsafe {
            cudarc::driver::sys::cuMemsetD32Async(addr, bits, n, self.gpu.stream.cu_stream())
        };
        assert_eq!(
            r,
            cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "memset_d32: {r:?}"
        );
    }

    /// Elementwise `out = a + b` (fresh allocation). Used for residual adds and the
    /// grad accumulations that are plain sums.
    pub fn add(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let mut out = GTensor::uninit(self.gpu, a.dims());
        self.add_into(a, b, &mut out);
        out
    }

    /// In-place `acc += b`.
    pub fn add_assign(&self, acc: &mut GTensor<f32>, b: &GTensor<f32>) {
        let n = acc.len();
        assert_eq!(n, b.len(), "add_assign: length mismatch");
        let n_i = n as i32;
        let f = self.gpu.kernels.get("add_assign");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut acc.buf).arg(&b.buf).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("add_assign");
    }

    /// Elementwise `out = a + b` into a caller-owned buffer. `out` may alias `a` or `b` (the kernel reads element `i` before writing it).
    pub fn add_into(&self, a: &GTensor<f32>, b: &GTensor<f32>, out: &mut GTensor<f32>) {
        let n = a.len();
        assert_eq!(n, b.len(), "add: length mismatch");
        assert_eq!(n, out.len(), "add: output length mismatch");
        let n_i = n as i32;
        let f = self.gpu.kernels.get("add");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf).arg(&a.buf).arg(&b.buf).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("add");
    }

    /// Elementwise product `out = a ⊙ b` (fresh allocation).
    pub fn mul(&self, a: &GTensor<f32>, b: &GTensor<f32>) -> GTensor<f32> {
        let mut out = GTensor::uninit(self.gpu, a.dims());
        self.mul_into(a, b, &mut out);
        out
    }

    pub fn mul_into(&self, a: &GTensor<f32>, b: &GTensor<f32>, out: &mut GTensor<f32>) {
        let n = a.len();
        assert_eq!(n, b.len(), "mul: length mismatch");
        assert_eq!(n, out.len(), "mul: output length mismatch");
        let n_i = n as i32;
        let f = self.gpu.kernels.get("mul");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut out.buf).arg(&a.buf).arg(&b.buf).arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("mul");
    }
}
