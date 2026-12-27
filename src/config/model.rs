//! Language-model architecture: widths, blocks, heads and the chunking of the
//! sweeps.

// Model dimensions

pub const CHAR_HIDDEN: usize = 512;
pub const OUT_HIDDEN: usize = 512;
pub const WORD_HIDDEN: usize = 1280;

/// SwiGLU inner width: the `8·hidden/3` paper default rounded up to a multiple
/// of 64, keeping every up/down projection GEMM tile-aligned.
#[inline]
pub fn up_of(hidden: usize) -> usize {
    let up = hidden * 8 / 3;
    up.div_ceil(64).max(1) * 64
}

/// Output-logit soft cap (xLSTM-7B uses 30): logits = cap · tanh(z / cap).
/// Removes the CE incentive for unbounded head growth on the no-decay Adam path.
pub const LOGIT_SOFTCAP: f32 = 30.0;

/// Number of backbone blocks in the hierarchical word model.
pub const WORD_BLOCKS: usize = 46;
/// Backbone heads; a KronLSTM head is at most `gpu::kron::KRON_MAX_DH` (160) wide.
pub const WORD_HEADS: usize = 8;
/// GPU pretraining builds the backbone from KronLSTM blocks instead of mLSTM.
pub const KRON_BACKBONE: bool = true;

/// Carry the backbone's recurrent state from one window into the next. Windows are
/// cut from one packed stream, so every window but a chunk's first continues the one
/// before it and the whole chunk is autoregressed as a single sequence, with the
/// state zeroed only where a document begins. The state crosses a window border, the
/// gradient does not — truncated BPTT, exactly what already happens at a
/// `BACKBONE_CHUNK` border inside a window.
pub const CARRY_WINDOW_STATE: bool = true;

/// Backbone sweep chunk length in words (`0` = one whole-sequence sweep), which
/// bounds resident activations at O(chunk) instead of O(words). Kept above the
/// sLSTM's `FUSED_MIN_T` (32) so a chunk still runs time-fused.
pub const BACKBONE_CHUNK: usize = 512 * 4;

/// Encoder/decoder chunk in rows (`words × tmax`): a length's words run in chunks of
/// this many rows, the last one padded (see `word_groups`). `0` = one group per length.
pub const GROUP_MAX_ROWS: usize = 4096;

/// GPU mLSTM chunk length `L` for the chunkwise formulation (`0` = L = 1).
pub const MLSTM_CHUNK: usize = 256;

/// Read the word embedding `e_w` at an appended `[W]` step, where the state
/// knows the word is complete. `false` evaluates checkpoints trained without it.
pub const ENC_W_EOS: bool = true;
