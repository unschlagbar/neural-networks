//! The buffers each chunk launch of [`KronKernels`](super::KronKernels) reads and
//! writes, named.

#[cfg(doc)]
use super::{KronKernels, KronShape};
use cudarc::driver::DevicePtr;

use crate::gpu::ops::SlabBuf;
use crate::gpu::temp::{Temp, TempCache};
use crate::gpu::{GTensor, Gpu};

/// The per-row projections the chunk kernels read: `q ‖ k ‖ v ‖ o` (`xh`), the
/// inverse norms of q, k, v, the log decay `g` and the `β ‖ c` logits.
#[derive(Clone, Copy)]
pub struct KronProj<'a> {
    pub xh: &'a GTensor<f32>,
    pub invn: &'a GTensor<f32>,
    pub g: &'a GTensor<f32>,
    pub bc: &'a GTensor<f32>,
}

/// What the chunk prep packs for the scans: the unit q, k, v with the in-chunk
/// cumulative decay ([`KronShape::pack_len`]) and the decayed keys and queries
/// ([`KronShape::epk_len`]).
#[derive(Clone, Copy)]
pub struct KronPack<'a> {
    pub pack: &'a GTensor<f32>,
    pub epk: &'a GTensor<f32>,
}

/// The state a call enters with (`[BH, dh, dh]`) and the saved chunk-entry states
/// past the first ([`KronShape::saved_states`]); `None` where there is none.
#[derive(Clone, Copy, Default)]
pub struct KronStates<'a> {
    pub entry: Option<&'a GTensor<f32>>,
    pub chunks: Option<&'a GTensor<f32>>,
}

/// State gradients of the backward: wrt the call's final state from the call to its
/// right (`incoming`), wrt the state it entered with (`entry`, written) and wrt every
/// chunk's final state (`chunks`). `incoming` and `entry` are distinct buffers.
#[derive(Clone, Copy, Default)]
pub struct KronDStates<'a> {
    pub incoming: Option<&'a GTensor<f32>>,
    pub entry: Option<&'a GTensor<f32>>,
    pub chunks: Option<&'a GTensor<f32>>,
}

/// The readout before the head norm, the norm's `γ`, and `xh` for the `o` gate.
#[derive(Clone, Copy)]
pub struct KronReadout<'a> {
    pub ytil: &'a GTensor<f32>,
    pub gamma: &'a GTensor<f32>,
    pub xh: &'a GTensor<f32>,
}

/// The forward recurrence after [`KronKernels::chunk_prep`]: `u` and `p` (`[BH, T]`,
/// kept for the backward), the chunk-entry states into `states.chunks`, the readout
/// `ytil`, the final state into `s_final` when given, and with `out` also
/// [`KronKernels::out_fwd`]'s `hc`.
pub struct ScanFwd<'a, 'c> {
    pub proj: KronProj<'a>,
    pub pack: KronPack<'a>,
    pub mats: &'a GTensor<f32>,
    pub tinv: &'a GTensor<f32>,
    pub states: KronStates<'a>,
    pub s_final: Option<&'a GTensor<f32>>,
    pub u: &'a mut GTensor<f32>,
    pub p: &'a mut GTensor<f32>,
    pub ytil: &'a mut GTensor<f32>,
    /// `γ` and the `hc` to write.
    pub out: Option<(&'a GTensor<f32>, &'a mut HcBuf<'c>)>,
}

/// What the backward builds before the recurrence: `pack`, Vd (`vd`,
/// [`KronShape::tinv_len`]) and the readout's share of du (`dul`,
/// [`KronShape::steps`]), from the forward's `mats` or, given `rebuild` (where the
/// inverses go), building them again along with the pack.
pub struct ChunkPrepBwd<'a> {
    pub proj: KronProj<'a>,
    pub dytil: &'a GTensor<f32>,
    pub mats: &'a mut GTensor<f32>,
    pub rebuild: Option<&'a mut GTensor<f32>>,
    pub pack: &'a mut GTensor<f32>,
    pub epk: &'a mut GTensor<f32>,
    pub vd: &'a mut GTensor<f32>,
    pub dul: &'a mut GTensor<f32>,
}

/// The forward scan again in the backward, for the chunk-entry states a frame left
/// out (see [`KronKernels::has_state_rebuild`](super::KronKernels::has_state_rebuild)):
/// from the backward's pack and `tinv` into `states.chunks`, its `u` and `p` into
/// scratch.
pub struct ScanStates<'a> {
    pub proj: KronProj<'a>,
    pub pack: KronPack<'a>,
    pub tinv: &'a GTensor<f32>,
    pub states: KronStates<'a>,
    pub u: &'a mut GTensor<f32>,
    pub p: &'a mut GTensor<f32>,
}

/// The backward scan, after [`ChunkPrepBwd`] made `dul`: the state gradients into
/// `ds.entry` and `ds.chunks`, and `dr` ([`KronShape::steps`]). `tinv` is the
/// forward's. It is the last reader of `epk` and `tinv`.
pub struct ScanBwd<'a> {
    pub proj: KronProj<'a>,
    pub pack: KronPack<'a>,
    pub tinv: &'a GTensor<f32>,
    pub dul: &'a GTensor<f32>,
    pub dytil: &'a GTensor<f32>,
    pub ds: KronDStates<'a>,
    pub dr: &'a mut GTensor<f32>,
}

/// What a scan hands the kernel that must come straight after it ([`PostBwd`] after
/// [`KronKernels::scan_bwd`], [`EntryProds`] after [`KronKernels::scan_states`]): the
/// chunk tickets it raises, or 0 when it runs without them. Until that kernel is done
/// the scan may still be reading its inputs.
#[must_use]
pub struct ScanTickets(pub(super) u64);

/// The products of each chunk's entry state [`PostBwd`] reads, into
/// `ep [3, B·H, T, dh]`: `dytil` and the v and γ ⊙ k rows of the backward's pack by
/// the state. With tickets in `after` it runs beside the scan that rebuilds the
/// states.
pub struct EntryProds<'a> {
    pub pack: KronPack<'a>,
    pub dytil: &'a GTensor<f32>,
    pub states: KronStates<'a>,
    pub ep: &'a mut GTensor<f32>,
    pub after: ScanTickets,
}

/// The rest of the backward of the recurrence and of [`KronKernels::prep_fwd`], after
/// [`ScanBwd`]: `dxh`'s q/k/v columns wrt the raw projections (the o columns are left
/// alone), `dg` wrt `fpre`, `dbc` wrt the β and c logits and each row's share of the
/// `a_log` gradient into `da [rows, H]`. `mats` is the forward's, `vd` and `pack`
/// from [`ChunkPrepBwd`], `ep` from [`EntryProds`]. With `dxo` the final `dxh` goes
/// into that bf16 copy.
pub struct PostBwd<'a> {
    pub proj: KronProj<'a>,
    pub pack: KronPack<'a>,
    pub mats: &'a GTensor<f32>,
    pub vd: &'a GTensor<f32>,
    pub ep: &'a GTensor<f32>,
    pub states: KronStates<'a>,
    pub u: &'a GTensor<f32>,
    pub p: &'a GTensor<f32>,
    pub dr: &'a GTensor<f32>,
    pub dytil: &'a GTensor<f32>,
    pub ds: KronDStates<'a>,
    pub a_log: &'a GTensor<f32>,
    pub dxh: &'a mut GTensor<f32>,
    pub dxo: Option<&'a GTensor<u16>>,
    pub dg: &'a mut GTensor<f32>,
    pub dbc: &'a mut GTensor<f32>,
    pub da: &'a mut GTensor<f32>,
    pub after: ScanTickets,
}

/// `hc`, the readout `lin_out` projects, at the width that layer reads: bf16 for a
/// bf16 layer, so the kernels write what its GEMM takes and nothing casts it.
pub struct HcBuf<'c> {
    f32: Option<Temp<'c, f32>>,
    bf16: Option<Temp<'c, u16>>,
    dims: [usize; 2],
}

impl<'c> HcBuf<'c> {
    pub fn new(gpu: &Gpu, temps: &'c TempCache, rows: usize, d: usize, bf16: bool) -> Self {
        let dims = [rows, d];
        Self {
            f32: (!bf16).then(|| temps.get::<f32>(gpu, &dims)),
            bf16: bf16.then(|| temps.get::<u16>(gpu, &dims)),
            dims,
        }
    }

    /// Its address and whether it is bf16, as the kernels take them.
    pub(super) fn raw(&self, gpu: &Gpu) -> (u64, i32) {
        match (&self.f32, &self.bf16) {
            (Some(t), _) => (t.buf.device_ptr(&gpu.stream).0, 0),
            (_, Some(t)) => (t.buf.device_ptr(&gpu.stream).0, 1),
            _ => unreachable!("HcBuf holds one of the two"),
        }
    }

    /// A view for the GEMM.
    pub fn slab(&self, gpu: &Gpu) -> SlabBuf {
        match (&self.f32, &self.bf16) {
            (Some(t), _) => SlabBuf::F32(GTensor::view(gpu, &t.buf, 0, &self.dims)),
            (_, Some(t)) => SlabBuf::Bf16(GTensor::view(gpu, &t.buf, 0, &self.dims)),
            _ => unreachable!("HcBuf holds one of the two"),
        }
    }
}
