//! bf16 **storage** for saved activations.

use cudarc::driver::PushKernelArg;

use super::{GTensor, Gpu};

impl Gpu {
    /// Whether bf16 storage is usable on this `Gpu`: the cast kernels compiled. Every
    /// allocation site goes through this.
    pub fn bf16_storage(&self) -> bool {
        self.kernels.has_bf16
    }
}

/// The bf16 storage width: `u16`, because that is what bf16 occupies and Rust has no
/// native type for it — nothing on the host interprets these bits, they only travel
/// between the cast kernels and the consumers. Shape handling, pooling and arena
/// windows are inherited from the generic [`GTensor`]; only the two casts below are
/// specific to this width.
impl GTensor<u16> {
    /// Narrow `src` into this tensor (fp32 -> bf16, round-to-nearest-even).
    pub fn store(&mut self, gpu: &Gpu, src: &GTensor<f32>) {
        let n = src.len();
        assert!(
            n <= self.capacity(),
            "store: {n} elements into a {} buffer",
            self.capacity()
        );
        let f = gpu.kernels.get("cast_f32_to_bf16");
        let n_i32 = n as i32;
        let mut b = gpu.stream.launch_builder(&f);
        b.arg(&src.buf).arg(&mut self.buf).arg(&n_i32);
        unsafe { b.launch(gpu.elem_cfg(n.div_ceil(4) as u32)) }
            .expect("cast to bf16");
    }

    /// Widen this tensor into `dst` (bf16 -> fp32, exact: every bf16 value is a
    /// representable fp32). `dst` is presented at this tensor's shape.
    pub fn load(&self, gpu: &Gpu, dst: &mut GTensor<f32>) {
        let n = self.len();
        assert!(
            n <= dst.capacity(),
            "load: {n} elements into a {} buffer",
            dst.capacity()
        );
        dst.shrink_to(self.dims());
        let f = gpu.kernels.get("cast_bf16_to_f32");
        let n_i32 = n as i32;
        let mut b = gpu.stream.launch_builder(&f);
        b.arg(&self.buf).arg(&mut dst.buf).arg(&n_i32);
        unsafe { b.launch(gpu.elem_cfg(n.div_ceil(4) as u32)) }
            .expect("cast from bf16");
    }
}

/// A saved activation slab, held as bf16 when that is available and fp32 when it
/// is not.
pub enum Slab {
    F32(GTensor<f32>),
    Bf16(GTensor<u16>),
}

impl Slab {
    /// An uninitialized slab of the given shape, bf16 where available.
    pub fn new(gpu: &Gpu, dims: &[usize]) -> Self {
        if gpu.bf16_storage() {
            Slab::Bf16(GTensor::uninit(gpu, dims))
        } else {
            Slab::F32(GTensor::uninit(gpu, dims))
        }
    }

    /// Elements the slab currently presents.
    pub fn len(&self) -> usize {
        match self {
            Slab::F32(t) => t.len(),
            Slab::Bf16(t) => t.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dims(&self) -> &[usize] {
        match self {
            Slab::F32(t) => t.dims(),
            Slab::Bf16(t) => t.dims(),
        }
    }

    /// Elements allocated, for reuse checks.
    pub fn capacity(&self) -> usize {
        match self {
            Slab::F32(t) => t.capacity(),
            Slab::Bf16(t) => t.capacity(),
        }
    }

    /// Present the slab at `dims` (must fit the allocation), so a steady-state loop
    /// reuses one buffer across the varying window shapes.
    pub fn shrink_to(&mut self, dims: &[usize]) {
        match self {
            Slab::F32(t) => t.shrink_to(dims),
            Slab::Bf16(t) => t.shrink_to(dims),
        }
    }

    /// Bytes this slab occupies — what the whole exercise is about.
    pub fn bytes(&self) -> usize {
        match self {
            Slab::F32(t) => t.capacity() * 4,
            Slab::Bf16(t) => t.capacity() * 2,
        }
    }

    /// Narrow `src` into this slab. For the fp32 variant this is a device copy; for
    /// bf16 it is the cast kernel.
    pub fn store(&mut self, gpu: &Gpu, src: &GTensor<f32>) {
        match self {
            Slab::F32(t) => t.copy_from(gpu, src),
            Slab::Bf16(t) => t.store(gpu, src),
        }
    }

    /// True when reading requires widening into scratch — i.e. the bf16 variant.
    pub fn needs_widen(&self) -> bool {
        matches!(self, Slab::Bf16(_))
    }

    /// An fp32 view of this slab.
    pub fn get<'a>(&'a self, gpu: &Gpu, scratch: &'a mut GTensor<f32>) -> &'a GTensor<f32> {
        match self {
            Slab::F32(t) => t,
            Slab::Bf16(t) => {
                t.load(gpu, scratch);
                scratch
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/gpu/bf16.rs"]
mod tests;
