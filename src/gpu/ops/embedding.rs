//! Embedding gather and scatter-add.

use cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};

use crate::gpu::{GTensor, Gpu};

/// Embedding gather and scatter on one device.
#[derive(Clone, Copy)]
pub struct Embedding<'g> {
    pub(crate) gpu: &'g Gpu,
}

impl Gpu {
    pub fn embedding(&self) -> Embedding<'_> {
        Embedding { gpu: self }
    }
}

impl Embedding<'_> {
    /// Upload host indices as the `u32` the gather / scatter / CE kernels take. Hot
    /// paths build `u32` ids up front and call the `*_u32` entry points instead.
    pub(crate) fn upload_ids(&self, ids: &[usize]) -> CudaSlice<u32> {
        let u: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.upload_ids_u32(&u)
    }

    /// Upload an already-narrowed id slice.
    pub fn upload_ids_u32(&self, ids: &[u32]) -> CudaSlice<u32> {
        self.gpu.stream.clone_htod(ids).expect("upload ids")
    }

    /// Gather rows of `table` (`[vocab, dim]`) by `ids` into a `[ids.len(), dim]`
    /// tensor.
    pub fn gather(&self, table: &GTensor<f32>, ids: &[usize], dim: usize) -> GTensor<f32> {
        self.gather_u32(table, &self.upload_ids(ids).slice(..), ids.len(), dim)
    }

    /// [`Self::gather`] against ids already resident on the device. `rows` is
    /// the id count, which the caller knows and a `CudaSlice` may over-allocate.
    pub fn gather_u32(
        &self,
        table: &GTensor<f32>,
        dids: &CudaView<'_, u32>,
        rows: usize,
        dim: usize,
    ) -> GTensor<f32> {
        let mut out = GTensor::uninit(self.gpu, &[rows, dim]);
        self.gather_u32_into(&mut out, table, dids, rows, dim);
        out
    }

    /// [`Self::gather_u32`] into a caller-owned `out`, which must already be at
    /// least `[rows, dim]`. Lets a reused buffer take the gather instead of a fresh
    /// allocation per call.
    pub fn gather_u32_into(
        &self,
        out: &mut GTensor<f32>,
        table: &GTensor<f32>,
        dids: &CudaView<'_, u32>,
        rows: usize,
        dim: usize,
    ) {
        assert!(
            rows * dim <= out.capacity(),
            "embedding_gather: {rows}x{dim} exceeds the {} allocated",
            out.capacity()
        );
        let (dim_i, rows_i) = (dim as i32, rows as i32);
        let f = self.gpu.kernels.get("embedding_gather");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&table.buf)
            .arg(dids)
            .arg(&mut out.buf)
            .arg(&dim_i)
            .arg(&rows_i);
        unsafe { lb.launch(self.gpu.elem_cfg((rows * dim) as u32)) }.expect("embedding_gather");
    }

    /// Scatter-add: `dtable[ids[r]] += dy[r]`, deterministically (ids may repeat).
    pub fn scatter_add(
        &self,
        dtable: &mut GTensor<f32>,
        ids: &[usize],
        dy: &GTensor<f32>,
        dim: usize,
    ) {
        self.scatter_add_u32(
            dtable,
            &self.upload_ids(ids).slice(..),
            ids.len(),
            dy,
            dim,
            &mut crate::gpu::Buf::new(),
        );
    }

    /// [`Self::scatter_add`] against ids already resident on the device.
    /// `part` holds the per-slice partial tables when the rows are split across slices;
    /// it grows to fit and is kept by the caller.
    pub fn scatter_add_u32(
        &self,
        dtable: &mut GTensor<f32>,
        dids: &CudaView<'_, u32>,
        rows: usize,
        dy: &GTensor<f32>,
        dim: usize,
        part: &mut crate::gpu::Buf,
    ) {
        let vocab = dtable.len() / dim;
        assert_eq!(
            vocab * dim,
            dtable.len(),
            "embedding_scatter_add: table shape"
        );
        const ROWS_PER_SLICE: usize = 256;
        const MAX_SLICES: usize = 16;
        const BLOCK: usize = 64;
        let slices = rows.div_ceil(ROWS_PER_SLICE).clamp(1, MAX_SLICES);
        // Sized for MAX_SLICES on first use, so a later, longer call does not reallocate.
        let mut part = (slices > 1).then(|| {
            let p = part.get_grown(self.gpu, &[MAX_SLICES, vocab, dim]);
            p.shrink_to(&[slices, vocab, dim]);
            p.zero_(self.gpu);
            p
        });
        let (dim_i, rows_i) = (dim as i32, rows as i32);
        let (vocab_i, slices_i) = (vocab as i32, slices as i32);
        let cfg = LaunchConfig {
            grid_dim: (dim.div_ceil(BLOCK) as u32, slices as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let target: &mut GTensor<f32> = match part.as_deref_mut() {
                Some(p) => p,
                None => dtable,
            };
            let f = self.gpu.kernels.get("embedding_scatter_add");
            let mut lb = self.gpu.stream.launch_builder(&f);
            lb.arg(&mut target.buf)
                .arg(dids)
                .arg(&dy.buf)
                .arg(&dim_i)
                .arg(&rows_i)
                .arg(&vocab_i)
                .arg(&slices_i);
            unsafe { lb.launch(cfg) }.expect("embedding_scatter_add");
        }
        let Some(part) = part else { return };
        let n_i = (vocab * dim) as i32;
        let f = self.gpu.kernels.get("embedding_scatter_merge");
        let mut lb = self.gpu.stream.launch_builder(&f);
        lb.arg(&mut dtable.buf)
            .arg(&part.buf)
            .arg(&n_i)
            .arg(&slices_i);
        unsafe { lb.launch(self.gpu.elem_cfg((vocab * dim) as u32)) }
            .expect("embedding_scatter_merge");
    }
}
