//! Device-resident hierarchical (HAT-style) model — GPU counterpart of
//! [`cpu::hierarchical::Hierarchical`](crate::cpu::hierarchical::Hierarchical).

mod backbone;
mod build;
mod decoder;
mod distill;
mod encoder;
mod flags;
mod inspect;
mod memory;
mod optim;
mod save;
mod scratch;
mod stack;
mod sweep;
mod window;

use super::offload::SharedOffload;
use super::run_ahead::RunAhead;
use super::word_groups::GroupIds;
use super::{GTensor, Gpu, linear::Linear, rms_norm::RmsNorm};
pub use crate::checkpoint::ModelCfg;
use crate::checkpoint::{self, Layout, Seen};
use crate::config::{GROUP_MAX_ROWS, WORDS_PER_SEQ};
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::BlockLike;
use cudarc::driver::CudaSlice;
pub use decoder::WordScore;
use distill::{Distill, StateDistill};
use flags::{Flags, PhaseTimer};
use optim::StageArenas;
pub use optim::StageSlots;
use scratch::{BackboneBufs, Scratch};
use stack::StackState;
pub use window::{Given, Window};

/// Backbone blocks that rebuild their FFN projections in backward (two GEMMs) instead
/// of offloading them. The forward waits on frame D2H; this many blocks' worth of
/// `gate_pre` + `value` is about what it exceeds its kernels by at s12.
use super::graph;

/// Per-word encoder, `e_w` read out at the `[W]` step.
pub struct WordEncoder {
    pub blocks: Vec<Box<dyn BlockLike>>,
}

pub struct Hierarchical {
    pub cfg: ModelCfg,
    /// The cell of every block; what a checkpoint needs beyond `cfg` to rebuild it.
    pub layout: Layout,

    // Tied char table (encoder input + decoder char slots) + grad/moments.
    pub table: GTensor<f32>,
    dtable: GTensor<f32>,
    m_tbl: GTensor<f32>,
    v_tbl: GTensor<f32>,

    pub encoder: WordEncoder,

    /// Backbone chunk length for this model, overriding [`config::BACKBONE_CHUNK`].
    bb_chunk: Option<usize>,
    /// Encoder/decoder group row cap for this model, overriding
    /// [`config::GROUP_MAX_ROWS`]. `Some(0)` disables the cap. Per-instance for the
    /// same reason as `bb_chunk`: the suite runs threads in one process.
    group_cap: Option<usize>,
    pub bb_front: Linear,                   // HC → WH
    pub bb_blocks: Vec<Box<dyn BlockLike>>, // WH
    pub bb_back: Linear,                    // WH → HC (context)

    pub dec_blocks: Vec<Box<dyn BlockLike>>, // HC
    pub dec_norm: RmsNorm,                   // HC — the only stage-level norm
    pub dec_head: Linear,                    // HC → vocab

    /// Every parameter, gradient and AdamW moment, with each layer above holding
    /// windows into contiguous allocations so every parameter has a fixed device
    /// address. `None` only while a constructor is still assembling the stack — see
    /// [`bind_params`](Self::bind_params) and [`super::arena`].
    arenas: Option<StageArenas>,

    /// Optimizer step count, persisted with the checkpoint so training resumes.
    pub step_count: usize,
    /// The AdamW `t` the moments were last stepped at; 0 while they are empty.
    pub adam_t: u64,
    /// Cumulative chars/words this model has trained on (see `format::Seen`).
    /// Advanced by the training loops, persisted in the checkpoint.
    pub seen: Seen,
    /// Where the training runs stand in their data; saved in the header.
    pub progress: checkpoint::Progress,

    /// Debug/benchmark switches, read from the environment once at construction
    /// rather than per window — `std::env::var` takes a process-wide lock and
    /// allocates, and a window would otherwise pay for four of them.
    flags: Flags,

    /// Per-phase wall-clock timer, reset at the top of every window.
    timer: PhaseTimer,
    /// Reused host-side word grouping (see [`Scratch`]). Taken for the duration of a
    /// window so the stage methods can borrow it beside `&mut self`.
    scratch: Option<Scratch>,
    /// Window scratch, owned by the model so its slots survive across windows.
    cache: Option<TrainingCache>,
    /// Staging for the per-group index lists, so each group's ids go up in one
    /// pinned async transfer rather than one blocking transfer per list.
    ids: GroupIds,
    /// Parks the host instead of letting it spin on a full launch queue.
    run_ahead: RunAhead,
    /// Device accumulator for the decode loss, summed across the window's groups and
    /// read back once at the end of the step (a per-group read would block).
    loss_acc: Option<CudaSlice<f32>>,
    /// The decode loss, downloaded asynchronously, and the event its copy records.
    loss_host: Option<cudarc::driver::PinnedHostSlice<f32>>,
    loss_ready: Option<cudarc::driver::CudaEvent>,
    /// Mean NLL per decoded word of the last window — the same quantity the CPU
    /// path logs as `word_loss`. Derived from the window's row loss on the host,
    /// so it costs no extra device work.
    last_word_loss: f32,
    /// Decoder rows the last window's loss was averaged over (chars plus one `[W]`
    /// per scored word). The divisor behind `last_word_loss`, exposed so a caller
    /// can recover the window's total NLL under SFT masking too.
    last_rows: usize,
    /// Words those rows belong to: each scored word is its tokens plus one `[W]` row.
    last_scored_words: usize,

    /// Keep the backbone's recurrent state across windows. Off by default: only a
    /// caller that feeds windows in corpus order can say which of them continue (see
    /// [`set_continues`](Self::set_continues)).
    stateful: bool,
    /// The window about to run resumes the previous one. Consumed and cleared by
    /// `backbone_forward`, so a caller that forgets to set it starts from zero rather
    /// than silently inheriting a stale document's state.
    continues: bool,

    /// Where the documents inside the next window start, as word indices. Set per
    /// window by [`set_doc_starts`](Self::set_doc_starts) and consumed by it.
    doc_starts: Vec<usize>,

    /// Distillation targets passed from a teacher window to a student window. See
    /// [`record_distill`](Self::record_distill).
    distill: Distill,
    state_distill: StateDistill,
    /// Per-word scores collected by [`score_words`](Self::score_words) while it runs.
    probe: Option<Vec<WordScore>>,
    /// `mean_w ‖o_w − o_t,w‖² / mean_w ‖o_t,w‖²` in the last window run under
    /// [`apply_state`](Self::apply_state).
    last_state_mse: f32,

    /// The backbone's frames between forward and backward, shared by every backbone
    /// block: `None` with offload off. See [`enable_backbone_offload`](Self::enable_backbone_offload).
    offload: Option<SharedOffload>,
    /// The backbone sweep's own buffers. Taken for the duration of a window.
    bb_bufs: BackboneBufs,
    /// `i32[WORDS_PER_SEQ]`, 1 at every word where a document starts inside the
    /// current window, and its device address — what a span's [`Resets`] point into.
    /// Built at the first window with a border.
    reset_mask: Option<(CudaSlice<i32>, u64)>,
    /// The backbone's forward and backward sweeps, each one graph. See
    /// [`sweep_plan`](Self::sweep_plan).
    sweep_graphs: graph::Graphs,
    /// Span lengths of the widest sweep seen: the only one graphed.
    sweep_shape: Vec<usize>,
    /// Weight-cache generation the backbone's bf16 caches were last restaged at.
    bb_restaged: Option<u64>,
    /// The encoder's and the decoder's stack-pass graphs. See [`run_stack`](Self::run_stack).
    enc_stack: StackState,
    dec_stack: StackState,
}

impl Hierarchical {
    /// Rows of the longest span the backbone sweeps: one chunk, or the whole window
    /// when unchunked.
    fn bb_rows_max(&self) -> usize {
        self.bb_chunk_len(WORDS_PER_SEQ)
    }

    /// Backbone chunk length for a `words`-word window: this model's override, else
    /// [`config::BACKBONE_CHUNK`], where 0 (or a chunk past the window) is one chunk,
    /// the unchunked path.
    fn bb_chunk_len(&self, words: usize) -> usize {
        let chunk = match (self.bb_chunk, crate::config::BACKBONE_CHUNK) {
            (Some(c), _) => c,
            (None, 0) => return words,
            (None, c) => c,
        };
        chunk.min(words).max(1)
    }

    /// Forward + backward over one window; accumulates all grads and returns the
    /// mean decode cross-entropy. `tokens` are char ids; `words` are `(start,
    /// end)` char ranges. Word 0 is encode-only; words 1..n are decoded.
    pub fn last_word_loss(&self) -> f32 {
        self.last_word_loss
    }

    /// Decoder rows the last window's returned loss was averaged over. Multiplying
    /// the two recovers the window's total NLL in nats.
    pub fn last_rows(&self) -> usize {
        self.last_rows
    }

    /// Tokens of the words the last window scored — its scored rows minus their
    /// `[W]` rows. The text those nats were paid for: masked words (border words,
    /// SFT prompts) are not in it.
    pub fn last_scored_tokens(&self) -> usize {
        self.last_rows - self.last_scored_words
    }

    /// Words the last window scored: the divisor behind `last_word_loss`.
    pub fn last_scored_words(&self) -> usize {
        self.last_scored_words
    }

    /// Carry the backbone state from one window into the next (truncated BPTT over a
    /// whole document). The state crosses the border, the gradient does not.
    pub fn set_stateful(&mut self, on: bool) {
        self.stateful = on;
    }

    pub fn is_stateful(&self) -> bool {
        self.stateful
    }

    /// Declare that the next window continues the one just run, at the very word it
    /// stopped at. Ignored unless [`set_stateful`](Self::set_stateful) is on, and
    /// cleared by the window it applies to.
    pub fn set_continues(&mut self, continues: bool) {
        self.continues = continues;
    }

    /// Declare where the documents packed into the next window begin, as indices into
    /// its `words` (see [`WordBatch::doc_starts`](crate::data::batches::WordBatch)). The
    /// backbone starts from zero state at each of them, and the two words at each
    /// border carry no loss: the document's first word, whose only available context
    /// is the document before it, and the `<END>` closing that document, which is
    /// there to mark the reset rather than to be predicted. Consumed by the window it
    /// applies to.
    pub fn set_doc_starts(&mut self, starts: &[usize]) {
        self.doc_starts.clear();
        self.doc_starts.extend_from_slice(starts);
    }

    /// Declare that no backward will follow the backbone's forwards (evaluation), so
    /// a chunked sweep keeps no frames beyond the chunk being run. A resident
    /// backbone's blocks then share one frame, since each is done with it when its
    /// forward ends; turning it off gives each block its own again.
    pub fn set_forward_only(&mut self, on: bool) {
        let resident = self.offload.is_none();
        let shared = crate::gpu::SharedFrames::default();
        for blk in self.bb_blocks.iter_mut() {
            blk.set_forward_only(on);
            if resident && on {
                blk.share_frames(shared.clone());
            } else if resident {
                blk.set_offload(None);
            }
        }
    }

    /// The backbone's carried state, moved out: the next window starts from zero
    /// whatever `continues` says, and [`restore_carried`](Self::restore_carried)
    /// puts this back, so a window from another sequence can run in between.
    pub fn stash_carried(&mut self, gpu: &Gpu) -> Vec<super::block::CarriedState> {
        self.bb_blocks
            .iter_mut()
            .map(|b| b.take_carried(gpu))
            .collect()
    }

    pub fn restore_carried(&mut self, state: Vec<super::block::CarriedState>) {
        for (b, s) in self.bb_blocks.iter_mut().zip(state) {
            b.put_carried(s);
        }
    }

    /// Largest rectangle this model allows before a length run is split.
    fn group_cap(&self) -> usize {
        self.group_cap.unwrap_or(GROUP_MAX_ROWS)
    }

    /// Override the backbone chunk length for this model. `None` uses
    /// [`config::BACKBONE_CHUNK`]; a value >= the window's word count is the unchunked
    /// path. Per-instance rather than an env var so callers do not race each other.
    pub fn set_bb_chunk(&mut self, chunk: Option<usize>) {
        self.bb_chunk = chunk;
    }

    /// Override the encoder/decoder group row cap. `None` uses
    /// [`config::GROUP_MAX_ROWS`]; `Some(0)` disables the cap.
    pub fn set_group_cap(&mut self, cap: Option<usize>) {
        self.group_cap = cap;
    }

    // checkpointing
}

#[cfg(test)]
#[path = "../../tests/gpu/hierarchical/mod.rs"]
mod tests;
