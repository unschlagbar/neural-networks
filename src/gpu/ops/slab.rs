//! Slabs: activations held at fp32 or bf16 width.

use crate::gpu::{GTensor, Gpu};

/// A saved slab whose element width follows the compiled kernels: bf16 when they
/// were built with `-DSLAB_BF16`, fp32 otherwise.
pub enum SlabBuf {
    F32(GTensor<f32>),
    Bf16(crate::gpu::GTensor<u16>),
}

/// A slab view over a borrowed `temps` slot: from [`SlabBuf::at_width`] (the
/// converted copy, when one was needed) or [`SlabAt::temp`] (uninitialized).
pub struct SlabAt<'c> {
    pub x: SlabBuf,
    _narrow: Option<crate::gpu::temp::Temp<'c, u16>>,
    _wide: Option<crate::gpu::temp::Temp<'c, f32>>,
}

impl<'c> SlabAt<'c> {
    /// An uninitialized `dims` slab at the chosen width, borrowed from `temps`.
    pub fn temp(
        gpu: &Gpu,
        temps: &'c crate::gpu::temp::TempCache,
        dims: &[usize],
        bf16: bool,
    ) -> Self {
        if bf16 {
            let t = temps.get::<u16>(gpu, dims);
            SlabAt {
                x: SlabBuf::Bf16(crate::gpu::GTensor::view(gpu, &t.buf, 0, dims)),
                _narrow: Some(t),
                _wide: None,
            }
        } else {
            let t = temps.get::<f32>(gpu, dims);
            SlabAt {
                x: SlabBuf::F32(GTensor::view(gpu, &t.buf, 0, dims)),
                _narrow: None,
                _wide: Some(t),
            }
        }
    }
}

impl SlabBuf {
    /// An uninitialized slab at an explicitly chosen width.
    pub fn new_width(gpu: &Gpu, dims: &[usize], bf16: bool) -> Self {
        if bf16 {
            SlabBuf::Bf16(crate::gpu::GTensor::uninit(gpu, dims))
        } else {
            SlabBuf::F32(GTensor::uninit(gpu, dims))
        }
    }

    /// An uninitialized slab at the width the kernels expect.
    pub fn new(gpu: &Gpu, dims: &[usize]) -> Self {
        if gpu.kernels.slab_bf16 {
            SlabBuf::Bf16(crate::gpu::GTensor::uninit(gpu, dims))
        } else {
            SlabBuf::F32(GTensor::uninit(gpu, dims))
        }
    }

    /// Take ownership of an fp32 tensor as a slab, narrowing it when the kernels
    /// were built for bf16.
    pub fn from_f32(gpu: &Gpu, t: GTensor<f32>) -> Self {
        if !gpu.kernels.slab_bf16 {
            return SlabBuf::F32(t);
        }
        let mut b = crate::gpu::GTensor::uninit(gpu, t.dims());
        b.store(gpu, &t);
        SlabBuf::Bf16(b)
    }

    /// An fp32 view of this slab, for a consumer that cannot read bf16 — chiefly
    /// cuBLAS, which has no bf16 operand on these GEMMs.
    pub fn as_f32<'a>(&'a self, gpu: &Gpu, scratch: &'a mut GTensor<f32>) -> &'a GTensor<f32> {
        match self {
            SlabBuf::F32(t) => t,
            SlabBuf::Bf16(b) => {
                b.load(gpu, scratch);
                scratch
            }
        }
    }

    pub fn dims(&self) -> &[usize] {
        match self {
            SlabBuf::F32(t) => t.dims(),
            SlabBuf::Bf16(t) => t.dims(),
        }
    }

    pub fn capacity(&self) -> usize {
        match self {
            SlabBuf::F32(t) => t.capacity(),
            SlabBuf::Bf16(t) => t.capacity(),
        }
    }

    /// Device bytes held, at this slab's actual element width. Diagnostic.
    pub fn retained_bytes(&self) -> usize {
        match self {
            SlabBuf::F32(t) => t.capacity() * 4,
            SlabBuf::Bf16(t) => t.capacity() * 2,
        }
    }

    pub fn shrink_to(&mut self, dims: &[usize]) {
        match self {
            SlabBuf::F32(t) => t.shrink_to(dims),
            SlabBuf::Bf16(t) => t.shrink_to(dims),
        }
    }

    /// Present this slab at `dims`, reallocating only when the current buffer is too
    /// small — the [`SlabBuf`] twin of `Buf::get`.
    pub fn fit(&mut self, gpu: &Gpu, dims: &[usize]) {
        let n: usize = dims.iter().product();
        if self.capacity() >= n {
            self.shrink_to(dims);
        } else {
            *self = SlabBuf::new(gpu, dims);
        }
    }

    /// This slab as a GEMM with `bf16` operands reads it: a view of itself when the
    /// width already matches, otherwise converted into a borrowed `temps` slot. The
    /// result must not outlive `self`.
    pub fn at_width<'c>(
        &self,
        gpu: &Gpu,
        bf16: bool,
        temps: &'c crate::gpu::temp::TempCache,
    ) -> SlabAt<'c> {
        let dims = self.dims().to_vec();
        match (self, bf16) {
            (SlabBuf::F32(t), true) => {
                let mut nb = temps.get::<u16>(gpu, &dims);
                nb.store(gpu, t);
                SlabAt {
                    x: SlabBuf::Bf16(crate::gpu::GTensor::view(gpu, &nb.buf, 0, &dims)),
                    _narrow: Some(nb),
                    _wide: None,
                }
            }
            (SlabBuf::Bf16(_), false) => {
                let mut wide = temps.get::<f32>(gpu, &dims);
                self.as_f32(gpu, &mut wide);
                SlabAt {
                    x: SlabBuf::F32(GTensor::view(gpu, &wide.buf, 0, &dims)),
                    _narrow: None,
                    _wide: Some(wide),
                }
            }
            _ => SlabAt {
                x: self.view(gpu, &dims),
                _narrow: None,
                _wide: None,
            },
        }
    }

    /// A non-owning view of this slab's leading elements at `dims`, at its width. The
    /// view must not outlive `self`.
    pub fn view(&self, gpu: &Gpu, dims: &[usize]) -> SlabBuf {
        match self {
            SlabBuf::F32(t) => SlabBuf::F32(GTensor::view(gpu, &t.buf, 0, dims)),
            SlabBuf::Bf16(t) => SlabBuf::Bf16(crate::gpu::GTensor::view(gpu, &t.buf, 0, dims)),
        }
    }

    /// Fill from an fp32 tensor of this slab's shape — a narrowing cast on the bf16
    /// path, a device-to-device copy on the fp32 one.
    pub fn store(&mut self, gpu: &Gpu, src: &GTensor<f32>) {
        let n = self.dims().iter().product::<usize>();
        assert!(n <= src.capacity(), "SlabBuf::store: source is too small");
        match self {
            SlabBuf::Bf16(t) => t.store(gpu, src),
            SlabBuf::F32(t) => gpu
                .stream
                .memcpy_dtod(&src.buf.slice(..n), &mut t.buf.slice_mut(..n))
                .expect("SlabBuf::store"),
        }
    }
}

/// Push a slab as a kernel argument at whichever width it holds.
macro_rules! push_slab {
    ($lb:expr, $slab:expr) => {
        match &mut $slab {
            $crate::gpu::ops::SlabBuf::F32(t) => $lb.arg(&mut t.buf),
            $crate::gpu::ops::SlabBuf::Bf16(t) => $lb.arg(&mut t.buf),
        }
    };
}
pub(crate) use push_slab;

/// [`push_slab`] for a slab the kernel only reads.
macro_rules! push_slab_ref {
    ($lb:expr, $slab:expr) => {
        match &$slab {
            $crate::gpu::ops::SlabBuf::F32(t) => $lb.arg(&t.buf),
            $crate::gpu::ops::SlabBuf::Bf16(t) => $lb.arg(&t.buf),
        }
    };
}
pub(crate) use push_slab_ref;
