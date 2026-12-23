//! What an sLSTM forward saves for its backward, carved from a frame.

pub use step::SlstmSlabs;
use crate::gpu::offload::Frame;
use crate::gpu::ops::{GpuRmsForward, SlabBuf};
use crate::gpu::{GTensor, Gpu};
use super::{SLstm, step};

/// What a forward saves for its backward, carved from a frame — see [`SLstm::carve`].
pub struct SlstmSaved {
    /// The gate buffer `[B, T, 4H]`: pre-activations in forward, and the gate deltas
    /// backward writes over them.
    pub(super) g: GTensor<f32>,
    pub(super) slabs: SlstmSlabs,
    pub(super) post: GpuRmsForward,
}

impl SLstm {
    /// This cell's saved tensors for a `[B, T, ·]` call, carved from `f` in the one order
    /// its forward and backward share. fp32 for the stabilizer-carrying slabs,
    /// kernel-matched width for the plain activations — see `SlstmSlabs` and `gpu::bf16`.
    pub fn carve(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> SlstmSaved {
        let (h, n) = (self.hidden, b * t);
        let sl = gpu.kernels.slab_bf16;
        SlstmSaved {
            g: f.f32(gpu, &[b, t, 4 * h]),
            slabs: SlstmSlabs {
                // `c_entry`/`n_entry` hold one timestep, not the sweep.
                c_entry: f.slab(gpu, &[b, h], false),
                n_entry: f.slab(gpu, &[b, h], false),
                i_prime: f.slab(gpu, &[b, t, h], false),
                f_prime: f.slab(gpu, &[b, t, h], false),
                c: f.slab(gpu, &[b, t, h], false),
                n: f.slab(gpu, &[b, t, h], false),
                zt: f.slab(gpu, &[b, t, h], sl),
                ot: f.slab(gpu, &[b, t, h], sl),
                h_prev: f.slab(gpu, &[b, t, h], sl),
            },
            post: self.post_norm.carve(gpu, f, n),
        }
    }

    /// The input a standalone [`forward`](Self::forward) keeps for its backward, carved
    /// after the cell's own tensors, at the width the GEMMs read it. In a
    /// [`Block`](super::block::Block) the block's `norm1_out` plays this part.
    pub(super) fn carve_x(&self, gpu: &Gpu, f: &mut Frame, b: usize, t: usize) -> SlabBuf {
        f.slab(gpu, &[b, t, self.input], self.bf16)
    }
}
