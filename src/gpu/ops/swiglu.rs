//! SwiGLU forward and backward.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::gpu::ops::*;

use crate::gpu::{GTensor, Gpu};

/// SwiGLU kernels on one device.
#[derive(Clone, Copy)]
pub struct Swiglu<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn swiglu(&self) -> Swiglu<'_> {
        Swiglu { gpu: self }
    }
}

impl Swiglu<'_> {
    /// SwiGLU forward: returns `mixed = SiLU(gate_pre) ⊙ value`.
    pub fn forward(&self, gate_pre: &GTensor<f32>, value: &GTensor<f32>) -> GTensor<f32> {
        let mut mixed = GTensor::uninit(self.gpu, gate_pre.dims());
        self.forward_into(gate_pre, value, &mut mixed);
        mixed
    }

    /// SwiGLU forward into a caller-owned `mixed` — the no-allocation form of
    /// [`Self::forward`].
    pub fn forward_into(
        &self,
        gate_pre: &GTensor<f32>,
        value: &GTensor<f32>,
        mixed: &mut GTensor<f32>,
    ) {
        let n = gate_pre.len();
        assert_eq!(n, value.len(), "swiglu_forward: length mismatch");
        assert_eq!(n, mixed.len(), "swiglu_forward: mixed length mismatch");
        let n_i = n as i32;
        let f = self.gpu.kernels.get("swiglu_forward");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&gate_pre.buf)
            .arg(&value.buf)
            .arg(&mut mixed.buf)
            .arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("swiglu_forward");
    }

    /// [`Self::forward_into`] over slabs: `gate_pre` and `value` as the projections
    /// wrote them, `mixed` at the width `lin_down`'s GEMMs read.
    pub fn forward_slab(&self, gate_pre: &SlabBuf, value: &SlabBuf, mixed: &mut SlabBuf) {
        let n = gate_pre.dims().iter().product::<usize>();
        let n_i = n as i32;
        match (gate_pre, value, mixed) {
            (SlabBuf::F32(g), SlabBuf::F32(v), SlabBuf::F32(m)) => self.forward_into(g, v, m),
            (SlabBuf::F32(g), SlabBuf::F32(v), SlabBuf::Bf16(m)) => {
                assert_eq!(n, v.len(), "swiglu_forward_slab: length mismatch");
                assert_eq!(n, m.len(), "swiglu_forward_slab: mixed length mismatch");
                let f = self.gpu.kernels.get("swiglu_forward_slab");
                let mut lb = self.gpu.stream.launch_builder(&f);
                lb.arg(&g.buf).arg(&v.buf).arg(&mut m.buf).arg(&n_i);
                unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("swiglu_forward_slab");
            }
            (SlabBuf::Bf16(g), SlabBuf::Bf16(v), SlabBuf::Bf16(m)) => {
                assert_eq!(n, v.len(), "swiglu_forward_slab: length mismatch");
                assert_eq!(n, m.len(), "swiglu_forward_slab: mixed length mismatch");
                let f = self.gpu.kernels.get("swiglu_forward_ss");
                let mut lb = self.gpu.stream.launch_builder(&f);
                lb.arg(&g.buf).arg(&v.buf).arg(&mut m.buf).arg(&n_i);
                // Four elements per thread.
                unsafe { lb.launch(self.gpu.elem_cfg(n.div_ceil(4) as u32)) }
                    .expect("swiglu_forward_ss");
            }
            _ => panic!("swiglu_forward_slab: unsupported mix of widths"),
        }
    }

    /// SwiGLU backward: from `d_mixed` and the saved `value`/`gate_pre`, returns
    /// `(d_gate, d_value)`.
    pub fn backward(
        &self,
        d_mixed: &GTensor<f32>,
        value: &GTensor<f32>,
        gate_pre: &GTensor<f32>,
    ) -> (GTensor<f32>, GTensor<f32>) {
        let mut d_gate = GTensor::uninit(self.gpu, d_mixed.dims());
        let mut d_value = GTensor::uninit(self.gpu, d_mixed.dims());
        self.backward_into(d_mixed, value, gate_pre, &mut d_gate, &mut d_value);
        (d_gate, d_value)
    }

    /// SwiGLU backward into caller-owned buffers — the no-allocation form of
    /// [`Self::backward`].
    pub fn backward_into(
        &self,
        d_mixed: &GTensor<f32>,
        value: &GTensor<f32>,
        gate_pre: &GTensor<f32>,
        d_gate: &mut GTensor<f32>,
        d_value: &mut GTensor<f32>,
    ) {
        let n = d_mixed.len();
        assert_eq!(n, d_gate.len(), "swiglu_backward: d_gate length mismatch");
        assert_eq!(n, d_value.len(), "swiglu_backward: d_value length mismatch");
        let n_i = n as i32;
        let f = self.gpu.kernels.get("swiglu_backward");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&d_mixed.buf)
            .arg(&value.buf)
            .arg(&gate_pre.buf)
            .arg(&mut d_gate.buf)
            .arg(&mut d_value.buf)
            .arg(&n_i);
        unsafe { lb.launch(self.gpu.elem_cfg(n as u32)) }.expect("swiglu_backward");
    }

    /// [`Self::backward_into`] writing both deltas as slabs — narrow when they are bf16,
    /// for projections whose GEMMs and bias sums then read them without a cast.
    pub fn backward_into_slab(
        &self,
        d_mixed: &GTensor<f32>,
        value: &SlabBuf,
        gate_pre: &SlabBuf,
        d_gate: &mut SlabBuf,
        d_value: &mut SlabBuf,
    ) {
        let n = d_mixed.len();
        let n_i = n as i32;
        let (name, dg, dv) = match (value, gate_pre, d_gate, d_value) {
            (SlabBuf::F32(v), SlabBuf::F32(g), SlabBuf::F32(dg), SlabBuf::F32(dv)) => {
                return self.backward_into(d_mixed, v, g, dg, dv);
            }
            (SlabBuf::F32(_), SlabBuf::F32(_), SlabBuf::Bf16(dg), SlabBuf::Bf16(dv)) => {
                ("swiglu_backward_slab", dg, dv)
            }
            (SlabBuf::Bf16(_), SlabBuf::Bf16(_), SlabBuf::Bf16(dg), SlabBuf::Bf16(dv)) => {
                ("swiglu_backward_ss", dg, dv)
            }
            _ => panic!("swiglu_backward: unsupported mix of widths"),
        };
        assert!(
            self.gpu.kernels.slab_bf16,
            "swiglu_backward: bf16 deltas need bf16 slab kernels"
        );
        assert_eq!(n, dg.len(), "swiglu_backward: d_gate length mismatch");
        assert_eq!(n, dv.len(), "swiglu_backward: d_value length mismatch");
        let f = self.gpu.kernels.get(name);
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&d_mixed.buf);
        match value {
            SlabBuf::F32(v) => lb.arg(&v.buf),
            SlabBuf::Bf16(v) => lb.arg(&v.buf),
        };
        match gate_pre {
            SlabBuf::F32(g) => lb.arg(&g.buf),
            SlabBuf::Bf16(g) => lb.arg(&g.buf),
        };
        lb.arg(&mut dg.buf).arg(&mut dv.buf).arg(&n_i);
        // `swiglu_backward_ss` takes four elements per thread.
        let threads = if name == "swiglu_backward_ss" {
            n.div_ceil(4)
        } else {
            n
        };
        unsafe { lb.launch(self.gpu.elem_cfg(threads as u32)) }.expect(name);
    }

    /// [`Self::backward_into_slab`] for all-bf16 slabs that also adds the column sums of
    /// `d_gate` and `d_value` into `db_gate` and `db_value`, bit-identical to
    /// [`Reduce::add_col_sum_slab`] over each. `None` (nothing launched) for any other widths.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_colsum(
        &self,
        d_mixed: &SlabBuf,
        value: &SlabBuf,
        gate_pre: &SlabBuf,
        d_gate: &mut SlabBuf,
        d_value: &mut SlabBuf,
        db_gate: &mut GTensor<f32>,
        db_value: &mut GTensor<f32>,
        cache: &crate::gpu::temp::TempCache,
    ) -> Option<()> {
        let (
            SlabBuf::Bf16(dm),
            SlabBuf::Bf16(v),
            SlabBuf::Bf16(g),
            SlabBuf::Bf16(dg),
            SlabBuf::Bf16(dv),
        ) = (d_mixed, value, gate_pre, d_gate, d_value)
        else {
            return None;
        };
        if !self.gpu.kernels.slab_bf16 {
            return None;
        }
        let (rows, n) = (dm.dims()[0], dm.dims()[1]);
        assert!(
            [v.len(), g.len(), dg.len(), dv.len()]
                .iter()
                .all(|&l| l == rows * n),
            "swiglu_backward_colsum: slab sizes"
        );
        assert_eq!(
            (db_gate.len(), db_value.len()),
            (n, n),
            "swiglu_backward_colsum: bias widths"
        );
        // `Reduce::col_sum_into`'s geometry and band count, which the bit-for-bit match relies on.
        const THREADS: usize = 512;
        let bx = n.next_power_of_two().clamp(1, 32);
        let by = (THREADS / bx).min(rows.next_power_of_two()).max(1);
        // Bands as `Reduce::col_sum_into` cuts them (from its one-column-per-thread grid); the
        // kernel then covers four columns per thread.
        let bands = self.gpu.reduce().col_sum_bands(rows, by, n.div_ceil(bx));
        let grid_x = n.div_ceil(4 * bx);
        assert!(
            grid_x <= COL_SUM_TICKETS,
            "swiglu_backward_colsum: {n} columns exceed the tickets"
        );
        let (rows_i, n_i, band_i) = (rows as i32, n as i32, rows.div_ceil(bands) as i32);
        let mut part = cache.get::<f32>(self.gpu, &[2 * bands, n]);
        let f = self.gpu.kernels.get("swiglu_backward_colsum");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&dm.buf)
            .arg(&v.buf)
            .arg(&g.buf)
            .arg(&mut dg.buf)
            .arg(&mut dv.buf)
            .arg(&mut db_gate.buf)
            .arg(&mut db_value.buf)
            .arg(&mut part.buf)
            .arg(&*self.gpu.col_sum_tickets)
            .arg(&rows_i)
            .arg(&n_i)
            .arg(&band_i);
        let cfg = LaunchConfig {
            grid_dim: (grid_x as u32, bands as u32, 1),
            block_dim: (bx as u32, by as u32, 1),
            shared_mem_bytes: (8 * bx * by * std::mem::size_of::<f32>()) as u32,
        };
        unsafe { lb.launch(cfg) }.expect("swiglu_backward_colsum");
        Some(())
    }
}
