use super::{KronLstm, KronShape};
use crate::gpu::arena::TrainingCache;
use crate::gpu::linear::Linear;
use crate::gpu::offload::Frame;
use crate::gpu::temp::Temp;
use crate::gpu::{GTensor, Gpu};

/// What a forward saves for its backward, carved from a frame — see [`KronLstm::carve`].
/// The `Option`s are `None` when the cell recomputes them (see
/// [`KronLstm::set_recompute`]).
pub struct KronSaved {
    /// `q ‖ k ‖ v ‖ o`, `[rows, 4d]`.
    pub(super) xh: Option<GTensor<f32>>,
    /// `β ‖ c` logits, `[rows, 2H]`.
    pub(super) bc: GTensor<f32>,
    /// `f1`'s output, `[rows, dh]`.
    pub(super) flow: GTensor<f32>,
    /// `f2`'s output, the softplus argument, `[rows, d]`.
    pub(super) fpre: Option<GTensor<f32>>,
    /// Inverse norms of q, k, v, `[rows, 3H]`.
    pub(super) invn: GTensor<f32>,
    /// The recurrence's readout before the head norm, `[rows, d]`.
    pub(super) ytil: GTensor<f32>,
    /// Each step's write coefficient and its read of the chunk's entering state,
    /// `[BH, T]`.
    pub(super) u: GTensor<f32>,
    pub(super) p: GTensor<f32>,
    /// Chunk-entry states past the first, unless the backward scans for them again
    /// (see [`KronLstm::rebuilds_states`]).
    pub(super) states: Option<GTensor<f32>>,
    /// The state the call started from, when it continues a previous one.
    pub(super) s_entry: Option<GTensor<f32>>,
    /// The pair matrices Aq, Ak, Vv and the inverses of every chunk.
    pub(super) mats: Option<GTensor<f32>>,
    pub(super) tinv: Option<GTensor<f32>>,
}

impl KronSaved {
    /// `fpre` as a pool temporary, from the saved `f1` output, when the frame left it
    /// out; `None` when the frame has it.
    pub(super) fn rebuild_fpre<'c>(
        &self,
        lin_f2: &mut Linear,
        gpu: &Gpu,
        d: usize,
        cache: &'c TrainingCache,
    ) -> Option<Temp<'c, f32>> {
        self.fpre.is_none().then(|| {
            let mut t = cache.temps.get::<f32>(gpu, &[self.flow.rows(), d]);
            lin_f2.forward_shared(gpu, &self.flow, &mut t);
            t
        })
    }
}

/// Pool temporaries for what a frame left out, held while a forward or backward
/// reads them.
pub(super) struct KronScratch<'c> {
    pub(super) xh: Option<Temp<'c, f32>>,
    pub(super) mats: Option<Temp<'c, f32>>,
    pub(super) tinv: Option<Temp<'c, f32>>,
}

impl KronLstm {
    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one
    /// order its forward and backward share.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> KronSaved {
        let s = self.shape(b, t);
        let rows = s.rows();
        let (d, h) = (self.d, self.heads);
        let keep = !self.recompute;
        KronSaved {
            xh: keep.then(|| f.f32(gpu, &[rows, 4 * d])),
            bc: f.f32(gpu, &[rows, 2 * h]),
            flow: f.f32(gpu, &[rows, self.dh]),
            fpre: keep.then(|| f.f32(gpu, &[rows, d])),
            invn: f.f32(gpu, &[rows, 3 * h]),
            ytil: f.f32(gpu, &[rows, d]),
            u: f.f32(gpu, &[s.steps()]),
            p: f.f32(gpu, &[s.steps()]),
            states: (s.saved_states() > 0 && !self.rebuilds_states(gpu))
                .then(|| f.f32(gpu, &[s.saved_states()])),
            s_entry: self.carry.then(|| f.f32(gpu, &[s.bh() * s.state()])),
            mats: keep.then(|| f.f32(gpu, &[s.mats_len()])),
            tinv: keep.then(|| f.f32(gpu, &[s.tinv_len()])),
        }
    }

    /// Whether the frame leaves the chunk states out for the backward to scan for
    /// again: with `recompute`, where the cluster scan runs. They are most of an
    /// offloaded frame at wide heads, and the scan costs less than their transfers.
    pub(super) fn rebuilds_states(&self, gpu: &Gpu) -> bool {
        self.recompute && super::KronKernels::has_state_rebuild(gpu)
    }

    /// Pool temporaries for the tensors `sv` leaves out, but for `fpre`.
    pub(super) fn scratch<'c>(
        &self,
        gpu: &Gpu,
        sv: &KronSaved,
        s: KronShape,
        cache: &'c TrainingCache,
    ) -> KronScratch<'c> {
        let get =
            |missing: bool, dims: &[usize]| missing.then(|| cache.temps.get::<f32>(gpu, dims));
        let rows = s.rows();
        KronScratch {
            xh: get(sv.xh.is_none(), &[rows, 4 * self.d]),
            mats: get(sv.mats.is_none(), &[s.mats_len()]),
            tinv: get(sv.tinv.is_none(), &[s.tinv_len()]),
        }
    }
}
