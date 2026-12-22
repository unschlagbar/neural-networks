//! Device-resident hierarchical (HAT-style) model — GPU counterpart of
//! [`cpu::hierarchical::Hierarchical`](crate::cpu::hierarchical::Hierarchical).

use std::range::Range;
use std::time::{Duration, Instant};
use std::{io, mem};

use cudarc::driver::CudaSlice;

use super::arena::{GradNorm, ParamArena, ParamKind, ParamSlot};
use super::block::{Block, Resets, dev_addr};
use super::offload::{Offload, RING_SLOTS, SharedOffload, align_up};

/// Backbone blocks that rebuild their FFN projections in backward (two GEMMs) instead
/// of offloading them. The forward waits on frame D2H; this many blocks' worth of
/// `gate_pre` + `value` is about what it exceeds its kernels by at s12.
use super::graph;
use super::temp;
use super::word_groups::{
    DecGroup, DecoderGroups, EncoderGroups, GroupIds, max_group_rows, rectangles,
};
use super::{
    Buf, GTensor, Gpu, kron::KronLstm, linear::Linear, mlstm::MLstm, ops, rms_norm::RmsNorm,
    slstm::SLstm,
};
use crate::checkpoint::{self, BlockKind, Layout, Seen};
use crate::config::{
    BACKBONE_WEIGHT_DECAY, DECODER_LR_SCALE, DECODER_WEIGHT_DECAY, ENCODER_LR_SCALE,
    ENCODER_WEIGHT_DECAY, GROUP_MAX_ROWS, WORDS_PER_SEQ,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::BlockLike;
use crate::tensor::Tensor;

pub use crate::checkpoint::ModelCfg;

const FFN_RECOMPUTE_BLOCKS: usize = 12;

/// The three stages' optimizer state, one [`ParamArena`] each.
struct StageArenas {
    encoder: ParamArena,
    backbone: ParamArena,
    decoder: ParamArena,
    /// One norm across all three stages, so the clip sees the whole update.
    norm: GradNorm,
    /// Whether `norm` holds a factor measured since the last step.
    clip_pending: bool,
}

impl StageArenas {
    /// The three, named, for the memory report.
    fn stages(&self) -> [(&'static str, &ParamArena); 3] {
        [
            ("encoder", &self.encoder),
            ("backbone", &self.backbone),
            ("decoder", &self.decoder),
        ]
    }
}

/// This model's parameters split by the stage that owns them.
pub struct StageSlots<'a> {
    pub encoder: Vec<ParamSlot<'a>>,
    pub backbone: Vec<ParamSlot<'a>>,
    pub decoder: Vec<ParamSlot<'a>>,
}

/// `cfg` with one stage's learning rate and weight decay. Everything else — the
/// betas, the clip, and the step count bias correction reads — belongs to the
/// schedule and is shared, so the three stages stay on one curve and differ only
/// by a factor.
fn stage_cfg(cfg: &AdamCfg, lr_scale: f32, weight_decay: f32) -> AdamCfg {
    AdamCfg {
        lr: cfg.lr * lr_scale,
        weight_decay,
        ..*cfg
    }
}

/// SwiGLU inner width, derived per block from its own hidden width, exactly as
/// `SequentialBuilder::{slstm,mlstm}_block` does. It therefore differs between
/// stages (e.g. 128 → 320, 384 → 1024).
#[inline]
pub fn up_of(hidden: usize) -> usize {
    crate::config::up_of(hidden)
}

/// Per-word encoder, `e_w` read out at the `[W]` step.
pub struct WordEncoder {
    pub blocks: Vec<Box<dyn BlockLike>>,
}

/// A residual block of `kind` at `width`, randomly initialized. `resid` scales the
/// mLSTM's and KronLSTM's output projection and the block's down projection (the
/// backbone's depth-scaled init); the sLSTM cell has no such scale.
fn new_block(gpu: &Gpu, kind: BlockKind, width: usize, resid: Option<f32>) -> Box<dyn BlockLike> {
    let up = up_of(width);
    match (kind, resid) {
        (BlockKind::SLstm, _) => Box::new(Block::from_cell(
            gpu,
            width,
            up,
            SLstm::new_rand(gpu, width, width),
        )),
        (BlockKind::MLstm { heads, dqk }, None) => Box::new(Block::from_cell(
            gpu,
            width,
            up,
            MLstm::new_rand(gpu, width, width, heads, dqk),
        )),
        (BlockKind::KronLstm { heads }, resid) => {
            let scale = resid.unwrap_or(1.0);
            Box::new(Block::from_cell_scaled(
                gpu,
                width,
                up,
                KronLstm::new_rand(gpu, width, width, heads, scale),
                scale,
            ))
        }
        (BlockKind::MLstm { heads, dqk }, Some(scale)) => {
            let mut cell = crate::cpu::MLstm::new(width, width, heads, dqk);
            cell.w_out.data.iter_mut().for_each(|w| *w *= scale);
            Box::new(Block::from_cell_scaled(
                gpu,
                width,
                up,
                MLstm::from_cpu(gpu, &cell),
                scale,
            ))
        }
    }
}

/// Backbone chunk length for a `words`-word window, or `words` (one chunk, the
/// unchunked path) when chunking is off or the window already fits in one.
fn backbone_chunk(words: usize) -> usize {
    match crate::config::BACKBONE_CHUNK {
        0 => words,
        c => c.min(words).max(1),
    }
}

/// `[(start, len), ...]` covering `n` rows in near-equal pieces of at most `chunk`.
fn chunk_spans(n: usize, chunk: usize) -> Vec<(usize, usize)> {
    if chunk >= n {
        return vec![(0, n)];
    }
    let pieces = n.div_ceil(chunk);
    let base = n / pieces;
    let extra = n % pieces; // the first `extra` pieces take one more row
    let mut out = Vec::with_capacity(pieces);
    let mut c0 = 0;
    for i in 0..pieces {
        let len = base + usize::from(i < extra);
        out.push((c0, len));
        c0 += len;
    }
    debug_assert_eq!(c0, n, "chunk_spans: pieces do not tile the rows");
    out
}

/// One span of the backbone sweep: `len` word steps starting at word `c0`, cut at a
/// `BACKBONE_CHUNK` border that the recurrence carries straight across.
#[derive(Clone, Debug)]
struct BbSpan {
    c0: usize,
    len: usize,
    /// Rows, local to the span, where a packed document begins.
    resets: Vec<usize>,
}

/// Upload slots of an encoder group, in the order [`Hierarchical::encoder_forward`]
/// packs them.
mod enc_id {
    pub const IDS: usize = 0;
    pub const WORDS: usize = 1;
}

/// Upload slots of a decoder group, in the order [`Hierarchical::decode_groups`] packs
/// them.
mod dec_id {
    pub const WORDS: usize = 0;
    pub const CHAR_ROWS: usize = 1;
    pub const CHAR_IDS: usize = 2;
    pub const TARGETS: usize = 3;
    pub const MASK: usize = 4;
}

/// The replay state of one stack, the encoder's or the decoder's.
#[derive(Default)]
struct StackState {
    graphs: graph::Graphs,
    /// Whether [`Hierarchical::reserve_stacks`] ran the forward and the backward.
    reserved: [bool; 2],
    /// Weight-cache generation the stack's bf16 caches were last restaged at.
    restaged: Option<u64>,
}

/// The encoder and decoder stack passes, each graphed per rectangle.
#[derive(Clone, Copy)]
enum Stack {
    EncForward,
    EncBackward,
    DecForward,
    DecBackward,
}

/// Per-window state the model keeps across windows: the word grouping (see
/// [`super::word_groups`]) and the encoder's output buffer.
struct Scratch {
    enc: EncoderGroups,
    dec: DecoderGroups,
    /// Every word's encoder output, one row per word — allocated at the largest window
    /// (`WORDS_PER_SEQ`) and presented at the current one's `dw`. Rewritten in full
    /// each window, so it is never cleared between them.
    word_embeds: GTensor<f32>,
    /// The encoder stack's ping-pong pair for the group currently running: one holds
    /// the block's input, the other its output, and they swap after every block.
    enc_rect: [GTensor<f32>; 2],
    head: DecHead,
    /// The backbone context's gradient, `[WORDS_PER_SEQ, HC]`. Lent to the window
    /// that computes it and handed back after the backbone backward.
    d_o: Option<GTensor<f32>>,
    /// Per-slice partial tables of the char-table gradient scatter.
    scatter_part: Buf,
}

/// The decoder head of the group being decoded, each at the widest group's rows.
struct DecHead {
    /// `dec_norm`'s output: the head's input and the norm's own `y`.
    hdn: GTensor<f32>,
    /// `hdn`'s gradient, then the gathered char-row gradient.
    d_hdn: GTensor<f32>,
    /// The head's logits before the softcap, then their gradient.
    raw: GTensor<f32>,
    capped: GTensor<f32>,
    d_capped: GTensor<f32>,
    row_loss: GTensor<f32>,
}

impl Scratch {
    fn new(gpu: &Gpu, hc: usize, vocab: usize, group_cap: usize) -> Self {
        let rows = max_group_rows(group_cap);
        let rect = [rows, hc];
        // Uninit: a window writes every row it presents before reading one.
        let t = |dims: &[usize]| GTensor::uninit(gpu, dims);
        Self {
            enc: EncoderGroups::new(),
            dec: DecoderGroups::new(),
            word_embeds: t(&[WORDS_PER_SEQ, hc]),
            enc_rect: [t(&rect), t(&rect)],
            head: DecHead {
                hdn: t(&rect),
                d_hdn: t(&rect),
                raw: t(&[rows, vocab]),
                capped: t(&[rows, vocab]),
                d_capped: t(&[rows, vocab]),
                row_loss: t(&[rows]),
            },
            d_o: Some(t(&[WORDS_PER_SEQ, hc])),
            scatter_part: Buf::new(),
        }
    }

    /// Device bytes this holds for the whole run, independent of the window.
    fn fixed_bytes(&self) -> usize {
        let h = &self.head;
        [
            &self.word_embeds,
            &self.enc_rect[0],
            &self.enc_rect[1],
            &h.hdn,
            &h.d_hdn,
            &h.raw,
            &h.capped,
            &h.d_capped,
            &h.row_loss,
        ]
        .into_iter()
        .chain(&self.d_o)
        .map(|t| t.capacity() * size_of::<f32>())
        .sum()
    }

    /// Present both halves of the encoder pair at one group's rectangle.
    fn fit_rect(&mut self, dims: &[usize]) {
        for t in self.enc_rect.iter_mut() {
            t.shrink_to(dims);
        }
    }

    /// `(live, spare)` — two `&mut` into the same array need a split, so it is done
    /// once here rather than at every call site.
    fn rect_pair(&mut self) -> (&mut GTensor<f32>, &mut GTensor<f32>) {
        let (live, spare) = self.enc_rect.split_at_mut(1);
        (&mut live[0], &mut spare[0])
    }
}

/// Per-phase stopwatch for a window, silent unless `GPU_PROF` or `GPU_MEM` is set.
///
/// Each [`mark`](PhaseTimer::mark) syncs the stream, so it must stay off in a real run.
struct PhaseTimer {
    prof: bool,
    mem: bool,
    t0: Instant,
    /// Spans that occur more than once per window (the decoder runs one length group
    /// at a time, forward and backward interleaved), summed and printed once.
    acc: Vec<(&'static str, Duration)>,
}

impl PhaseTimer {
    fn new(flags: &Flags) -> Self {
        Self {
            prof: flags.prof,
            mem: flags.mem,
            t0: Instant::now(),
            acc: Vec::new(),
        }
    }

    /// Restart the clock at the top of a window.
    fn reset(&mut self) {
        self.t0 = Instant::now();
    }

    /// Attribute the span since the last mark to `name` without printing it yet.
    fn accum(&mut self, gpu: &Gpu, name: &'static str) {
        if !(self.prof || self.mem) {
            return;
        }
        gpu.stream.synchronize().expect("sync");
        let dt = self.t0.elapsed();
        match self.acc.iter_mut().find(|(n, _)| *n == name) {
            Some((_, d)) => *d += dt,
            None => self.acc.push((name, dt)),
        }
        self.t0 = Instant::now();
    }

    /// Print and clear everything [`accum`](Self::accum) has collected.
    fn flush(&mut self) {
        for (name, dt) in std::mem::take(&mut self.acc) {
            println!("  {name:<22} {dt:>8.1?}");
        }
    }

    fn mark(&mut self, gpu: &Gpu, name: &str) {
        if !(self.prof || self.mem) {
            return;
        }
        gpu.stream.synchronize().expect("sync");
        let mut line = format!("  {name:<22} {:>8.1?}", self.t0.elapsed());
        if self.mem {
            let (free, total) = cudarc::driver::result::mem_get_info().expect("mem_get_info");
            line.push_str(&format!(
                "  |  driver {:>6.0} MB  live {:>6.0} MB",
                (total - free) as f64 / 1e6,
                super::pool_used_mb().unwrap_or(f64::NAN)
            ));
        }
        println!("{line}");
        self.t0 = Instant::now();
    }
}

/// The backbone sweep's own buffers, owned by the model so a window allocates none of
/// them: each is reused while it fits (see [`Buf`]).
#[derive(Default)]
struct BackboneBufs {
    /// `[dw, WH]` — `bb_front`'s output, the first block's input.
    bb_in: Buf,
    /// `[dw, WH]` — the last block's output, written one chunk's rows at a time.
    /// `bb_back`'s input, which its backward reads again for `dW`.
    bb_out: Buf,
    /// `[dw, HC]` — the context handed to the decoder.
    o: Buf,
    /// `[1, len, WH]` — the pair the blocks between the first and the last alternate
    /// between, in both directions.
    hb: [Buf; 2],
    /// `[dw, WH]` — the gradient at the last block's output.
    d_bb_out: Buf,
    /// `[dw, WH]` — the gradient at the first block's input.
    d_bb_in: Buf,
    /// `[dw, HC]` — the gradient at the word embeddings, for the encoder backward.
    d_embeds: Buf,
}

/// The backbone forward's outputs, handed to the decoder and then to the backward.
struct BackboneFwd {
    /// Chunk spans over the word axis; a single full-length span when unchunked.
    spans: Vec<BbSpan>,
    /// Rows of the largest chunk — what the backbone's pool has to hold.
    rows_max: usize,
    bufs: BackboneBufs,
}

impl BackboneFwd {
    /// `[dw, HC]` context, one row per word — the decoder's slot-0 injection.
    fn o(&self) -> &GTensor<f32> {
        self.bufs.o.expect("backbone forward wrote o")
    }
}

/// Backbone input supplied from outside the text encoder.
pub enum Given<'a> {
    /// Every row (`[words − 1, HC]`), replacing the encoder; the second tensor,
    /// when there is a backward, receives the gradient with respect to it.
    All(&'a GTensor<f32>, Option<&'a mut GTensor<f32>>),
    /// The rows `rows` (word indices, each below `words − 1`) from `embeds`,
    /// the rest from the encoder; `d` receives their gradient and the encoder
    /// trains on the others.
    Rows {
        embeds: &'a GTensor<f32>,
        rows: &'a [usize],
        d: &'a mut GTensor<f32>,
    },
}

/// Where the gradient of the backbone's input goes.
enum Back<'a> {
    Encoder,
    Out(Option<&'a mut GTensor<f32>>),
    Split(&'a [usize], &'a mut GTensor<f32>),
}

/// One word scored by [`Hierarchical::score_words`].
#[derive(Clone, Copy, Debug)]
pub struct WordScore {
    /// Index into the window's `words`.
    pub word: usize,
    /// Nats over the word's chars and its closing `[W]`.
    pub nll: f64,
    /// Every one of those rows has its target as the arg-max: greedy decoding
    /// spells exactly this word and ends it.
    pub greedy: bool,
    /// `nll` and `greedy` with the closing row also accepting `' '`: the word ends
    /// here, with or without a space after it. Whitespace attaches to the word
    /// before it, so this is the score of a word whose follower is unknown.
    pub nll_open: f64,
    pub greedy_open: bool,
}

/// Score the masked-in words of one decoder group from its softcapped
/// `[rows, vocab]` logits, in f64 so a tiny target probability keeps its digits.
fn score_group(grp: &DecGroup, logits: &[f32], out: &mut Vec<WordScore>) {
    let rows = grp.n_words() * grp.tmax;
    let vocab = logits.len() / rows.max(1);
    let space = usize::from(b' ');
    for (i, &w) in grp.words.iter().enumerate() {
        let (mut nll, mut greedy, mut last) = (0.0, true, None);
        for r in i * grp.tmax..(i + 1) * grp.tmax {
            if grp.mask[r] == 0 {
                continue;
            }
            let row = &logits[r * vocab..(r + 1) * vocab];
            let t = row[grp.targets[r] as usize];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
            let row_nll = f64::from(max - t) + sum.ln();
            last = Some((row, row_nll, max, sum, greedy));
            nll += row_nll;
            greedy &= t >= max;
        }
        if let Some((row, row_nll, max, sum, greedy_before)) = last {
            let s = row[space];
            let p_space = f64::from(s - max).exp() / sum;
            let nll_open = nll - row_nll - ((-row_nll).exp() + p_space).ln();
            let greedy_open = greedy || (greedy_before && s >= max);
            out.push(WordScore {
                word: w as usize + 1,
                nll,
                greedy,
                nll_open,
                greedy_open,
            });
        }
    }
}

/// Soft decoder targets carried from one window to another of the same tokens,
/// words and loss mask, which therefore decode in the same length groups.
enum Distill {
    Off,
    /// Each group's CE gradient on the teacher's logits, `inv · mask · (p_t − y)`.
    Record(Vec<GTensor<f32>>),
    /// Recorded gradients, in group order, and the weight `α` on the teacher.
    Apply(std::collections::VecDeque<GTensor<f32>>, f32),
}

/// The backbone's per-word context (`[dw, HC]`, what the decoder is given)
/// carried from a teacher window to a student window of the same words.
enum StateDistill {
    Off,
    Record(Option<GTensor<f32>>),
    /// The teacher's context and the weight `β` of
    /// `β/2 · mean_w ‖o_w − o_t,w‖² / mean_w ‖o_t,w‖²`.
    Apply(GTensor<f32>, f32),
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

/// Bit-exact checksum of a device tensor, printed when `GPU_HASH` is set.
///
/// Hashes the raw bits, so a one-ULP difference shows. Blocking D2H, debug only.
fn hash_dbg(gpu: &Gpu, name: &str, t: &GTensor<f32>) {
    if std::env::var("GPU_HASH").is_err() {
        return;
    }
    let h = t.to_host(gpu);
    let mut acc = 0xcbf29ce484222325u64;
    for v in h.data.iter() {
        acc = (acc ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
    }
    let sum: f64 = h.data.iter().map(|&v| v as f64).sum();
    println!(
        "  #{name:<10} {acc:#018x}  n={:<8} sum={sum:+.9e}",
        h.data.len()
    );
}

/// Diagnostic switches from the environment, and the offload setting.
#[derive(Clone, Copy, Default)]
struct Flags {
    /// `GPU_PROF=1` — per-phase timings (each mark syncs the stream).
    prof: bool,
    /// `GPU_MEM=1` — device memory in use after each phase.
    mem: bool,
    /// Park the backbone's saved activations in host memory between forward and
    /// backward, trading (overlapped) PCIe for device memory. Evaluation turns it
    /// off with [`Hierarchical::set_offload`].
    offload: bool,
}

impl Flags {
    fn from_env() -> Self {
        Self {
            prof: std::env::var("GPU_PROF").is_ok(),
            mem: std::env::var("GPU_MEM").is_ok(),
            offload: true,
        }
    }
}

/// The weight-bearing layers of a [`Hierarchical`], before the model is assembled
/// around them.
struct Parts {
    table: GTensor<f32>,
    enc_blocks: Vec<Box<dyn BlockLike>>,
    bb_front: Linear,
    bb_blocks: Vec<Box<dyn BlockLike>>,
    bb_back: Linear,
    dec_blocks: Vec<Box<dyn BlockLike>>,
    dec_norm: RmsNorm,
    dec_head: Linear,
}

impl Parts {
    fn random(gpu: &Gpu, cfg: &ModelCfg, layout: &Layout) -> Self {
        let resid_scale = 1.0 / ((2 * cfg.bb_blocks) as f32).sqrt();
        let stage =
            |kinds: &[BlockKind], width: usize, resid: Option<f32>| -> Vec<Box<dyn BlockLike>> {
                kinds
                    .iter()
                    .map(|&k| new_block(gpu, k, width, resid))
                    .collect()
            };
        let bb_blocks = stage(&layout.backbone, cfg.wh, Some(resid_scale));
        let dec_blocks = stage(&layout.decoder, cfg.hc, None);
        Self {
            table: GTensor::from_host(gpu, &Tensor::random(&[cfg.vocab, cfg.hc], 0.02)),
            enc_blocks: stage(&layout.encoder, cfg.hc, None),
            bb_front: Linear::new_rand(gpu, cfg.hc, cfg.wh),
            bb_blocks,
            bb_back: Linear::new_rand(gpu, cfg.wh, cfg.hc),
            dec_blocks,
            dec_norm: RmsNorm::new(gpu, cfg.hc),
            dec_head: {
                let mut h = Linear::new_rand(gpu, cfg.hc, cfg.vocab);
                h.set_fp32();
                head_optimizer_convention(&mut h);
                h
            },
        }
    }
}

impl Hierarchical {
    /// A new model in the [standard](Layout::standard) layout.
    pub fn new(gpu: &Gpu, cfg: ModelCfg) -> Self {
        Self::with_layout(gpu, cfg, Layout::standard(&cfg))
    }

    pub fn with_layout(gpu: &Gpu, cfg: ModelCfg, layout: Layout) -> Self {
        Self::with_layout_bound(gpu, cfg, layout, true)
    }

    /// `train == false` binds the parameters alone (see [`ParamArena::bind_frozen`]).
    fn with_layout_bound(gpu: &Gpu, cfg: ModelCfg, layout: Layout, train: bool) -> Self {
        if let Err(e) = layout.check(&cfg) {
            panic!("layout does not fit {cfg:?}: {e}");
        }
        let parts = Parts::random(gpu, &cfg, &layout);
        let mut model = Self::unbound(gpu, cfg, layout, parts);
        model.bind_params(gpu, train);
        model
    }

    /// The model around `parts`, with its parameters still in per-tensor allocations.
    fn unbound(gpu: &Gpu, cfg: ModelCfg, layout: Layout, parts: Parts) -> Self {
        let Parts {
            table,
            enc_blocks,
            bb_front,
            bb_blocks,
            bb_back,
            dec_blocks,
            dec_norm,
            dec_head,
        } = parts;
        let flags = Flags::from_env();
        let (mut enc_blocks, mut dec_blocks) = (enc_blocks, dec_blocks);
        // The encoder and decoder run one after the other, never interleaved, so the
        // i-th block of each can keep its frame in the same memory.
        for (e, d) in enc_blocks.iter_mut().zip(dec_blocks.iter_mut()) {
            let frames = super::SharedFrames::default();
            e.share_frames(frames.clone());
            d.share_frames(frames);
        }
        let mut model = Self {
            cfg,
            layout,
            table,
            dtable: GTensor::zeros(gpu, &[cfg.vocab, cfg.hc]),
            m_tbl: super::arena::unbacked(gpu),
            v_tbl: super::arena::unbacked(gpu),
            encoder: WordEncoder { blocks: enc_blocks },
            bb_chunk: None,
            group_cap: None,
            bb_front,
            bb_blocks,
            bb_back,
            dec_blocks,
            dec_norm,
            dec_head,
            arenas: None,
            step_count: 0,
            adam_t: 0,
            seen: Seen::default(),
            progress: checkpoint::Progress::default(),
            timer: PhaseTimer::new(&flags),
            flags,
            scratch: None,
            cache: None,
            ids: GroupIds::new(gpu),
            loss_acc: None,
            loss_host: None,
            loss_ready: None,
            last_word_loss: 0.0,
            last_rows: 0,
            last_scored_words: 0,
            stateful: false,
            continues: false,
            doc_starts: Vec::new(),
            distill: Distill::Off,
            state_distill: StateDistill::Off,
            probe: None,
            last_state_mse: 0.0,
            offload: None,
            bb_bufs: BackboneBufs::default(),
            reset_mask: None,
            sweep_graphs: graph::Graphs::default(),
            sweep_shape: Vec::new(),
            bb_restaged: None,
            enc_stack: StackState::default(),
            dec_stack: StackState::default(),
        };
        model.enable_backbone_offload(gpu);
        model
    }

    /// Pack every parameter into its stage's [`ParamArena`], leaving the layers
    /// holding windows into them.
    fn bind_params(&mut self, gpu: &Gpu, train: bool) {
        let StageSlots {
            encoder,
            backbone,
            decoder,
        } = self.param_slots_by_stage();
        let bind = |slots| match train {
            true => ParamArena::bind(gpu, slots),
            false => ParamArena::bind_frozen(gpu, slots),
        };
        let arenas = StageArenas {
            encoder: bind(encoder),
            backbone: bind(backbone),
            decoder: bind(decoder),
            norm: GradNorm::new(gpu, 3),
            clip_pending: false,
        };
        if self.flags.mem {
            let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
            for (name, arena) in arenas.stages() {
                println!(
                    "param arena [{name}]: {:.0} MB total, {:.0} MB moments",
                    mb(arena.bytes()),
                    mb(arena.moment_bytes())
                );
            }
        }
        self.arenas = Some(arenas);
    }

    /// Keep the backbone blocks' frames in pinned host memory between forward and
    /// backward (unless [`set_offload`](Self::set_offload) turned it off), through one
    /// [`Offload`] every backbone block shares.
    fn enable_backbone_offload(&mut self, gpu: &Gpu) {
        if !self.flags.offload {
            return;
        }
        // An offloaded block saves less, so its frame is measured after `set_offload`.
        let off = Offload::shared(gpu, 0);
        let n = self.bb_blocks.len();
        for (i, blk) in self.bb_blocks.iter_mut().enumerate() {
            blk.set_offload(Some(off.clone()));
            // Evenly spaced: block i is the last of its 1/k-th of the stack.
            let k = FFN_RECOMPUTE_BLOCKS.min(n);
            blk.set_recompute_ffn(k > 0 && (i * k) / n != ((i + 1) * k) / n);
        }
        let rows = self.bb_rows_max();
        let slot = self
            .bb_blocks
            .iter()
            .map(|b| b.frame_bytes(gpu, 1, rows))
            .max()
            .unwrap_or(0);
        off.borrow_mut().reserve(gpu, 0, 0, slot);
        if self.flags.mem {
            println!(
                "  offload: {} backbone blocks, ring {} x {:.1} MB",
                self.bb_blocks.len(),
                RING_SLOTS,
                slot as f64 / 1e6
            );
        }
        self.offload = Some(off);
    }

    /// Rows of the longest span the backbone sweeps: one chunk, or the whole window
    /// when unchunked.
    fn bb_rows_max(&self) -> usize {
        match self.bb_chunk {
            Some(c) => c.clamp(1, WORDS_PER_SEQ),
            None => backbone_chunk(WORDS_PER_SEQ).max(1),
        }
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
    /// its `words` (see [`WordBatch::doc_starts`](crate::batches::WordBatch)). The
    /// backbone starts from zero state at each of them, and the two words at each
    /// border carry no loss: the document's first word, whose only available context
    /// is the document before it, and the `<END>` closing that document, which is
    /// there to mark the reset rather than to be predicted. Consumed by the window it
    /// applies to.
    pub fn set_doc_starts(&mut self, starts: &[usize]) {
        self.doc_starts.clear();
        self.doc_starts.extend_from_slice(starts);
    }

    pub fn forward_backward(&mut self, gpu: &Gpu, tokens: &[usize], words: &[Range<usize>]) -> f32 {
        // No stream sync after the window: the wait for its loss (`read_loss`) is the
        // per-window synchronization point the stream-ordered pool needs to reuse what
        // the window freed, and it leaves the backward queued, so the host prepares the
        // next window while the device finishes this one.
        self.run_window(gpu, tokens, words, None, true, None)
    }

    /// Like [`forward_backward`](Self::forward_backward) but for SFT: `word_loss`
    /// has one flag per DECODED word (word `w` decodes `words[w+1]`, so
    /// `word_loss.len() == words.len() - 1`). Only words flagged `true`
    /// contribute to the loss and gradient — every word is still encoded and
    /// decoded (the backbone must read the prompt), but a masked word's decoder
    /// slots get CE mask 0, so no gradient flows from the prompt tokens. The
    /// returned loss is the mean CE over the *unmasked* response tokens.
    pub fn forward_backward_masked(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: &[bool],
    ) -> f32 {
        let loss = self.run_window(gpu, tokens, words, Some(word_loss), true, None);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// Declare that no backward will follow the backbone's forwards (evaluation), so
    /// a chunked sweep keeps no frames beyond the chunk being run.
    pub fn set_forward_only(&mut self, on: bool) {
        for blk in self.bb_blocks.iter_mut() {
            blk.set_forward_only(on);
        }
    }

    /// Turn backbone activation offload off (or back on).
    pub fn set_offload(&mut self, gpu: &Gpu, on: bool) {
        if on == self.flags.offload {
            return;
        }
        self.flags.offload = on;
        if on {
            self.enable_backbone_offload(gpu);
        } else {
            for blk in self.bb_blocks.iter_mut() {
                blk.set_offload(None);
            }
            self.offload = None;
        }
    }

    /// Pinned host bytes the backbone's offload stack holds. Diagnostic: it is sized
    /// per window by the sweep's own frames, so it must stay flat across windows of
    /// the same shape.
    pub fn parked_host_bytes(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.borrow().host_bytes())
    }

    /// Forward-only evaluation of one window: the same encode → backbone → decode
    /// as [`forward_backward`](Self::forward_backward), stopping at the loss. No
    /// gradient is produced. Activations are released before returning.
    pub fn eval_loss(&mut self, gpu: &Gpu, tokens: &[usize], words: &[Range<usize>]) -> f32 {
        let loss = self.run_window(gpu, tokens, words, None, false, None);
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// [`forward_backward_masked`](Self::forward_backward_masked) with the word
    /// embeddings supplied instead of encoded from `tokens`: `embeds` is
    /// `[words.len() − 1, HC]`, the backbone's input for every word but the last
    /// (which nothing after it is predicted from). `tokens` and `words` still
    /// define what the decoder is scored against. The text encoder takes no part;
    /// the gradient that would have reached it is written to `d_embeds`, same
    /// shape. Every other stage accumulates its gradient as usual — a caller
    /// training only what produced `embeds` simply never steps this model.
    pub fn forward_backward_embeds(
        &mut self,
        gpu: &Gpu,
        embeds: &GTensor<f32>,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
        d_embeds: &mut GTensor<f32>,
    ) -> f32 {
        let loss = self.run_window(
            gpu,
            tokens,
            words,
            word_loss,
            true,
            Some(Given::All(embeds, Some(d_embeds))),
        );
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// [`forward_backward`](Self::forward_backward) with some words heard rather
    /// than read: the backbone rows `rows` come from `embeds` (see
    /// [`Given::Rows`]), their gradient goes to `d_embeds`, and every stage —
    /// text encoder on the other words, backbone, decoder — accumulates its own.
    pub fn forward_backward_mixed(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        embeds: &GTensor<f32>,
        rows: &[usize],
        d_embeds: &mut GTensor<f32>,
    ) -> f32 {
        self.forward_backward_mixed_masked(gpu, tokens, words, None, embeds, rows, d_embeds)
    }

    /// [`forward_backward_mixed`](Self::forward_backward_mixed) under a
    /// per-decoded-word loss mask, as in
    /// [`forward_backward_masked`](Self::forward_backward_masked).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_mixed_masked(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
        embeds: &GTensor<f32>,
        rows: &[usize],
        d_embeds: &mut GTensor<f32>,
    ) -> f32 {
        let given = Given::Rows {
            embeds,
            rows,
            d: d_embeds,
        };
        let loss = self.run_window(gpu, tokens, words, word_loss, true, Some(given));
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// [`eval_loss`](Self::eval_loss) with some words heard, as in
    /// [`forward_backward_mixed`](Self::forward_backward_mixed).
    pub fn eval_loss_mixed(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        embeds: &GTensor<f32>,
        rows: &[usize],
        word_loss: Option<&[bool]>,
    ) -> f32 {
        let mut d = GTensor::zeros(gpu, &[rows.len().max(1), self.cfg.hc]);
        let given = Given::Rows {
            embeds,
            rows,
            d: &mut d,
        };
        let loss = self.run_window(gpu, tokens, words, word_loss, false, Some(given));
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// [`eval_loss`](Self::eval_loss) with the word embeddings supplied, as in
    /// [`forward_backward_embeds`](Self::forward_backward_embeds).
    pub fn eval_loss_embeds(
        &mut self,
        gpu: &Gpu,
        embeds: &GTensor<f32>,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
    ) -> f32 {
        let loss = self.run_window(
            gpu,
            tokens,
            words,
            word_loss,
            false,
            Some(Given::All(embeds, None)),
        );
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        loss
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

    /// [`eval_loss`](Self::eval_loss) under a per-decoded-word loss mask, as in
    /// [`forward_backward_masked`](Self::forward_backward_masked).
    pub fn eval_loss_masked(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
    ) -> f32 {
        let loss = self.run_window(gpu, tokens, words, word_loss, false, None);
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// Forward-only scoring of the words flagged in `scored` (one flag per decoded
    /// word, as in [`forward_backward_masked`](Self::forward_backward_masked)): each
    /// one's NLL over its chars and closing `[W]`, and whether greedy decoding would
    /// spell it exactly. Only the flagged words are decoded. Sorted by word index.
    pub fn score_words(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        scored: &[bool],
    ) -> Vec<WordScore> {
        self.probe = Some(Vec::new());
        self.run_window(gpu, tokens, words, Some(scored), false, None);
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        let mut out = self.probe.take().unwrap_or_default();
        out.sort_unstable_by_key(|s| s.word);
        out
    }

    /// The text encoder's embeddings of every word of `words` but the last,
    /// `[words.len() − 1, HC]` — what the backbone would read for them. Forward
    /// only; the encoder keeps no activations.
    pub fn encode_embeds(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
    ) -> GTensor<f32> {
        let hc = self.cfg.hc;
        let n = words.len().saturating_sub(1);
        let mut out = GTensor::zeros(gpu, &[n.max(1), hc]);
        if n == 0 {
            return out;
        }
        let (mut sc, cache) = self.take_window_scratch(gpu);
        self.encoder_forward(gpu, tokens, words, &mut sc, &cache);
        out.copy_from(gpu, &sc.word_embeds);
        self.scratch = Some(sc);
        self.cache = Some(cache);
        out
    }

    /// The next window that decodes runs as the teacher: its per-group CE
    /// gradients are kept for [`apply_distill`](Self::apply_distill) instead of
    /// being used. Only meaningful on a forward-only window.
    pub fn record_distill(&mut self) {
        self.distill = Distill::Record(Vec::new());
    }

    /// The teacher's recorded targets, ending the recording.
    pub fn take_distill(&mut self) -> Vec<GTensor<f32>> {
        match mem::replace(&mut self.distill, Distill::Off) {
            Distill::Record(t) => t,
            _ => panic!("take_distill without record_distill"),
        }
    }

    /// The next window trains against `(1 − alpha)·y + alpha·p_t` instead of the
    /// one-hot target `y`, `targets` being what [`take_distill`](Self::take_distill)
    pub fn apply_distill(&mut self, targets: Vec<GTensor<f32>>, alpha: f32) {
        self.distill = Distill::Apply(targets.into(), alpha);
    }

    /// Ends [`apply_distill`](Self::apply_distill); every target must have been used.
    pub fn end_distill(&mut self) {
        if let Distill::Apply(left, _) = mem::replace(&mut self.distill, Distill::Off) {
            assert!(
                left.is_empty(),
                "{} distillation groups left over",
                left.len()
            );
        }
    }

    /// The next window runs as the teacher for the backbone's context: its
    /// per-word context is kept for [`apply_state`](Self::apply_state).
    pub fn record_state(&mut self) {
        self.state_distill = StateDistill::Record(None);
    }

    /// The recorded context, ending the recording.
    pub fn take_state(&mut self) -> GTensor<f32> {
        match mem::replace(&mut self.state_distill, StateDistill::Off) {
            StateDistill::Record(Some(t)) => t,
            _ => panic!("take_state without a recorded window"),
        }
    }

    /// The next window, of the same words as the one `target` was recorded on,
    /// also pulls its backbone context towards `target` with weight `beta`:
    /// `β/2 · mean_w ‖o_w − o_t,w‖² / mean_w ‖o_t,w‖²` (the teacher's scale held
    /// constant) joins the loss through the backbone's output gradient. Its
    /// reported loss stays the CE alone.
    pub fn apply_state(&mut self, target: GTensor<f32>, beta: f32) {
        self.state_distill = StateDistill::Apply(target, beta);
    }

    pub fn end_state(&mut self) {
        self.state_distill = StateDistill::Off;
    }

    pub fn last_state_mse(&self) -> f32 {
        self.last_state_mse
    }

    /// The five phases of a window, in order: encode the words, sweep the backbone,
    /// decode (forward, and backward when `grad`) per length group, unwind the
    /// backbone, unwind the encoder. Each phase is a method below; this is the order
    /// and the plumbing. With `grad` false it stops after the decode forward.
    fn run_window(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
        grad: bool,
        given: Option<Given>,
    ) -> f32 {
        let doc_starts = mem::take(&mut self.doc_starts);
        self.sweep_graphs.window_start();
        self.enc_stack.graphs.window_start();
        self.dec_stack.graphs.window_start();
        if words.len() < 2 {
            self.last_word_loss = 0.0;
            self.last_rows = 0;
            self.last_scored_words = 0;
            return 0.0;
        }

        let dw = words.len() - 1; // decoded words: word 0 is encode-only
        let packed_mask: Option<Vec<bool>> = (!doc_starts.is_empty()).then(|| {
            let mut m = word_loss.map_or_else(|| vec![true; dw], <[bool]>::to_vec);
            for &d in &doc_starts {
                for i in [d.checked_sub(1), d.checked_sub(2)].into_iter().flatten() {
                    if i < dw {
                        m[i] = false;
                    }
                }
            }
            m
        });
        let word_loss = packed_mask.as_deref().or(word_loss);
        self.timer.reset();
        self.timer.mark(gpu, "drain prev step");
        if self.flags.mem {
            self.log_window_shape(tokens, words);
        }

        let hc = self.cfg.hc;
        let (mut sc, cache) = self.take_window_scratch(gpu);

        let need = [true, grad];
        let ready = |st: &StackState| (0..2).all(|d| st.reserved[d] || !need[d]);
        if self.group_cap() != 0 && !(ready(&self.enc_stack) && ready(&self.dec_stack)) {
            self.reserve_stacks(gpu, &mut sc, &cache, grad);
        }
        let (enc_rows, d_given) = match given {
            Some(Given::All(embeds, d_out)) => {
                assert_eq!(
                    embeds.dims(),
                    [dw, hc],
                    "given embeddings must be [words - 1, HC]"
                );
                sc.word_embeds.shrink_to(&[dw, hc]);
                sc.word_embeds.copy_from(gpu, embeds);
                (0, Back::Out(d_out))
            }
            Some(Given::Rows { embeds, rows, d }) => {
                assert_eq!(
                    embeds.dims(),
                    [rows.len(), hc],
                    "one given row per listed word"
                );
                let enc_rows = self.encoder_forward(gpu, tokens, words, &mut sc, &cache);
                let mut all = sc.word_embeds.to_host(gpu).data;
                let given = embeds.to_host(gpu).data;
                for (i, &r) in rows.iter().enumerate() {
                    assert!(r < dw, "row {r} is past the last word the backbone reads");
                    all[r * hc..(r + 1) * hc].copy_from_slice(&given[i * hc..(i + 1) * hc]);
                }
                sc.word_embeds
                    .copy_from(gpu, &GTensor::from_host(gpu, &Tensor::new(&[dw, hc], all)));
                (enc_rows, Back::Split(rows, d))
            }
            None => (
                self.encoder_forward(gpu, tokens, words, &mut sc, &cache),
                Back::Encoder,
            ),
        };
        let bb = self.backbone_forward(gpu, &sc.word_embeds, dw, &doc_starts, &cache);
        if let StateDistill::Record(slot) = &mut self.state_distill {
            let mut t = GTensor::zeros(gpu, &[dw, hc]);
            t.copy_from(gpu, bb.o());
            *slot = Some(t);
        }

        let bb_rows_max = bb.rows_max;
        let (mut d_o, dec_rows_max) =
            self.decode_groups(gpu, tokens, words, word_loss, bb.o(), &mut sc, &cache, grad);
        if let StateDistill::Apply(target, beta) = &self.state_distill {
            assert_eq!(
                target.dims(),
                [dw, hc],
                "state distillation needs the teacher's words"
            );
            let mut diff = GTensor::zeros(gpu, &[dw, hc]);
            diff.copy_from(gpu, bb.o());
            let mut neg = GTensor::zeros(gpu, &[dw, hc]);
            neg.copy_from(gpu, target);
            ops::scale_(gpu, &mut neg, -1.0);
            ops::add_assign(gpu, &mut diff, &neg);
            let sq = |t: &GTensor<f32>| t.to_host(gpu).data.iter().map(|x| x * x).sum::<f32>();
            let energy = sq(target).max(f32::MIN_POSITIVE);
            self.last_state_mse = sq(&diff) / energy;
            if let Some(d_o) = d_o.as_mut() {
                ops::scale_(gpu, &mut diff, *beta / energy);
                ops::add_assign(gpu, d_o, &diff);
            }
        }

        self.bb_bufs = match d_o {
            Some(d_o) => {
                let bufs = self.backbone_backward(gpu, bb, &sc.word_embeds, &d_o, dw, &cache);
                sc.d_o = Some(d_o);
                let d_embeds = bufs.d_embeds.expect("backbone backward wrote d_embeds");
                match d_given {
                    Back::Out(Some(out)) => {
                        out.shrink_to(&[dw, hc]);
                        out.copy_from(gpu, d_embeds);
                    }
                    Back::Out(None) => {}
                    Back::Encoder => {
                        self.encoder_backward(gpu, d_embeds, &mut sc, &cache);
                    }
                    Back::Split(rows, d) => {
                        // The given rows' gradient leaves; the encoder gets the rest.
                        let mut all = d_embeds.to_host(gpu).data;
                        let mut out = vec![0.0; rows.len() * hc];
                        for (i, &r) in rows.iter().enumerate() {
                            out[i * hc..(i + 1) * hc].copy_from_slice(&all[r * hc..(r + 1) * hc]);
                            all[r * hc..(r + 1) * hc].fill(0.0);
                        }
                        d.shrink_to(&[rows.len(), hc]);
                        d.copy_from(
                            gpu,
                            &GTensor::from_host(gpu, &Tensor::new(&[rows.len(), hc], out)),
                        );
                        let rest = GTensor::from_host(gpu, &Tensor::new(&[dw, hc], all));
                        self.encoder_backward(gpu, &rest, &mut sc, &cache);
                    }
                }
                bufs
            }
            None => bb.bufs,
        };

        self.scratch = Some(sc);
        if self.flags.mem {
            let (high, of) = cache.temps.high_water();
            let (shigh, sof) = cache.temps.small_high_water();
            let (chigh, cof) = cache.temps.chunk_high_water();
            println!("  temp peak: {high}/{of}  small {shigh}/{sof}  chunk {chigh}/{cof}");
        }
        self.cache = Some(cache);

        // Release pooled scratch far larger than this window needed.
        self.trim_pools(bb_rows_max, enc_rows, dec_rows_max);
        self.read_loss()
    }

    /// Wait for the loss [`decode_groups`](Self::decode_groups) queued for the host,
    /// and set the per-word metric from it. Called once the window's backward is
    /// queued too, so the device does not run dry while the host waits.
    fn read_loss(&mut self) -> f32 {
        let ready = self
            .loss_ready
            .take()
            .expect("decode_groups queued the loss");
        ready.synchronize().expect("wait for the loss");
        let host = self
            .loss_host
            .as_ref()
            .expect("decode_groups allocated loss_host");
        let loss = host.as_slice().expect("loss_host")[0];
        self.last_word_loss =
            loss * (self.last_rows as f32) / (self.last_scored_words.max(1) as f32);
        loss
    }

    /// The per-window scratch and temp cache, built on first use. A window hands
    /// them back through `self.scratch` / `self.cache` when it ends.
    fn take_window_scratch(&mut self, gpu: &Gpu) -> (Scratch, TrainingCache) {
        let hc = self.cfg.hc;
        let sc = self.scratch.take().unwrap_or_else(|| {
            let sc = Scratch::new(gpu, hc, self.dec_head.output_size(), self.group_cap());
            self.dec_norm.reserve(gpu, max_group_rows(self.group_cap()));
            if self.flags.mem {
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                println!(
                    "  fixed scratch: tensors {:.2} MiB, group ids {:.2} MiB \
                     (+{:.2} MiB pinned host)",
                    mib(sc.fixed_bytes()),
                    mib(GroupIds::BYTES_PER_SIDE),
                    mib(GroupIds::BYTES_PER_SIDE),
                );
            }
            sc
        });
        let cache = self.cache.take().unwrap_or_else(|| {
            let c = TrainingCache::new(
                gpu,
                self.temp_slot_elems(),
                self.temp_small_elems(),
                self.temp_chunk_elems(),
            );
            if self.flags.mem {
                let kib = |e: usize| e as f64 * 4.0 / 1024.0;
                println!(
                    "  temp slots: {} x {:.2} MiB + {} x {:.0} KiB + {} x {:.2} MiB \
                     = {:.2} MiB",
                    temp::SLOTS,
                    kib(c.temps.slot_elems()) / 1024.0,
                    temp::SMALL_SLOTS,
                    kib(c.temps.small_slot_elems()),
                    temp::CHUNK_SLOTS,
                    kib(c.temps.chunk_slot_elems()) / 1024.0,
                    c.temps.bytes() as f64 / (1 << 20) as f64,
                );
            }
            c
        });
        // Every temporary of the previous window must have been released with it.
        cache.temps.assert_drained("window start");
        (sc, cache)
    }

    /// Print the window's actual shape under `GPU_MEM`.
    fn log_window_shape(&self, tokens: &[usize], words: &[Range<usize>]) {
        let mut hist = [0usize; crate::config::MAX_WORD_BYTES + 2];
        for w in words.iter() {
            hist[(w.end - w.start).min(hist.len() - 1)] += 1;
        }
        let widest = hist.iter().rposition(|&c| c > 0).unwrap_or(0);
        let lengths = hist.iter().filter(|&&c| c > 0).count();
        println!(
            "  window: {} words, {} tokens, longest {widest}, {lengths} lengths",
            words.len(),
            tokens.len()
        );
    }

    /// Largest rectangle this model allows before a length run is split.
    fn group_cap(&self) -> usize {
        self.group_cap.unwrap_or(GROUP_MAX_ROWS)
    }

    /// `f32` elements per temp slot: the widest temporary any of the three stages can
    /// present, at *this instance's* caps. See [`super::temp`].
    fn temp_slot_elems(&self) -> usize {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let enc_rows = max_group_rows(self.group_cap());
        let bb_rows = self.bb_rows_max();
        let enc_heads = 16.min(hc);
        let enc_dqk = (hc / enc_heads).max(1);
        temp::widest(enc_rows, hc, enc_heads, enc_dqk, 0)
            .max(temp::widest(bb_rows, wh, self.cfg.heads, self.cfg.dqk, 0))
            .max(temp::widest(
                enc_rows,
                hc,
                enc_heads,
                enc_dqk,
                self.cfg.vocab,
            ))
            .max(self.kron_temp_elems(enc_rows, bb_rows))
    }

    /// The widest KronLSTM per-chunk temporary of any stage ([`temp::widest_kron`]):
    /// the backbone runs one sequence of up to `bb_rows` words, the char stages
    /// groups of `enc_rows` rows of up to `MAX_WORD_BYTES + 1` steps.
    fn kron_temp_elems(&self, enc_rows: usize, bb_rows: usize) -> usize {
        let heads = |blocks: &[BlockKind]| {
            blocks
                .iter()
                .filter_map(|k| match k {
                    BlockKind::KronLstm { heads } => Some(*heads),
                    _ => None,
                })
                .max()
        };
        let bb = heads(&self.layout.backbone).map_or(0, |h| temp::widest_kron(bb_rows, bb_rows, h));
        let char_heads = heads(&self.layout.encoder).max(heads(&self.layout.decoder));
        let chars = char_heads.map_or(0, |h| {
            (1..=crate::config::MAX_WORD_BYTES + 1)
                .map(|t| temp::widest_kron(enc_rows, t, h))
                .max()
                .unwrap_or(0)
        });
        bb.max(chars)
    }

    /// `f32` elements per **chunk-state** temp slot. See [`temp::widest_chunk`].
    fn temp_chunk_elems(&self) -> usize {
        // The cells cap the chunk at `FUSED_MAX_L` (`MLstm::fused_chunk`).
        let l = crate::config::MLSTM_CHUNK.min(ops::FUSED_MAX_L);
        let enc_rows = max_group_rows(self.group_cap());
        let enc_tmax = crate::config::MAX_WORD_BYTES + 1;
        let bb_rows = self.bb_rows_max();
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let eh = 16.min(hc);
        let tmin = 1 + usize::from(crate::config::ENC_W_EOS);
        // A word that fits one chunk runs stateless and takes no chunk slot.
        let enc = (tmin..=enc_tmax)
            .filter(|&t| t > l)
            .map(|t| temp::widest_chunk(enc_rows, t, eh, hc / eh, hc / eh, l))
            .max()
            .unwrap_or(0);
        enc.max(temp::widest_chunk(
            bb_rows,
            bb_rows,
            self.cfg.heads,
            self.cfg.dqk,
            wh / self.cfg.heads,
            l,
        ))
    }

    /// `f32` elements per **small** temp slot, at this instance's caps. See
    /// [`temp::widest_small`].
    fn temp_small_elems(&self) -> usize {
        let enc_rows = max_group_rows(self.group_cap());
        let bb_rows = self.bb_rows_max();
        temp::widest_small(enc_rows, 16).max(temp::widest_small(bb_rows, self.cfg.heads))
    }

    /// Run one encoder group's rectangle through the block stack, leaving the result in
    /// `sc.enc_rect` at `[rows, HC]`. The group's id rectangle must already be uploaded to
    /// [`enc_id::IDS`].
    fn encoder_stack_forward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        tmax: usize,
        rows: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[n_g, tmax, hc]);
        ops::embedding_gather_u32_into(
            gpu,
            &mut sc.enc_rect[0],
            &self.table,
            &self.ids.list(enc_id::IDS),
            rows,
            hc,
        );
        self.run_stack(gpu, Stack::EncForward, sc, [n_g, tmax], cache, |m, sc| {
            for blk in m.encoder.blocks.iter_mut() {
                let (live, spare) = sc.rect_pair();
                blk.forward(gpu, live, spare, cache);
                sc.enc_rect.swap(0, 1);
            }
        });
        sc.enc_rect[0].reshape_to(&[rows, hc]);
    }

    /// Run one encoder or decoder stack pass over `sc.enc_rect` at `[words, tmax]`
    /// as a replayed graph where it can (see [`graph`]). `body` runs the
    /// blocks; on a replay it runs with [`graph::Sweep::Dry`], advancing only their
    /// host-side state, so it must launch nothing but block calls.
    fn run_stack(
        &mut self,
        gpu: &Gpu,
        pass: Stack,
        sc: &mut Scratch,
        [words, tmax]: [usize; 2],
        cache: &TrainingCache,
        body: impl FnOnce(&mut Self, &mut Scratch),
    ) {
        let backward = matches!(pass, Stack::EncBackward | Stack::DecBackward);
        let encoder = matches!(pass, Stack::EncForward | Stack::EncBackward);
        let mut state = mem::take(if encoder {
            &mut self.enc_stack
        } else {
            &mut self.dec_stack
        });
        if state.reserved[usize::from(backward)] {
            let blocks = if encoder {
                &mut self.encoder.blocks
            } else {
                &mut self.dec_blocks
            };
            // A replay restages nothing, so every cache is brought up to date here
            // whenever a weight changed since (an optimizer step, a load).
            let weights = blocks
                .iter()
                .fold(0u64, |s, b| s.wrapping_add(b.weight_gen()));
            if state.restaged != Some(weights) {
                for blk in blocks.iter_mut() {
                    blk.restage(gpu);
                }
                state.restaged = Some(weights);
            }
            let mut parts = vec![pass as u64, words as u64, tmax as u64];
            parts.extend(sc.enc_rect.iter().map(|t| dev_addr(gpu, t)));
            parts.extend(cache.temps.signature());
            for blk in blocks.iter() {
                blk.sweep_parts(gpu, backward, &mut parts);
            }
            let plan = state.graphs.plan(&parts);
            state.graphs.run(gpu, plan, || body(self, sc));
        } else {
            body(self, sc);
        }
        *(if encoder {
            &mut self.enc_stack
        } else {
            &mut self.dec_stack
        }) = state;
    }

    /// Run both stacks once at every rectangle a group can have
    /// ([`word_groups::rectangles`](super::word_groups::rectangles)), forward and, with
    /// `backward`, backward, on zeros. Every buffer their passes use then exists at its
    /// final size and address before a graph records one, which is what lets a replay
    /// trust them. A zero gradient adds exactly nothing to the weights'.
    fn reserve_stacks(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        cache: &TrainingCache,
        backward: bool,
    ) {
        let hc = self.cfg.hc;
        for [words, tmax] in rectangles(self.group_cap()) {
            for blocks in [&mut self.encoder.blocks, &mut self.dec_blocks] {
                sc.fit_rect(&[words, tmax, hc]);
                sc.enc_rect[0].zero_(gpu);
                for blk in blocks.iter_mut() {
                    let (live, spare) = sc.rect_pair();
                    blk.forward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
                if backward {
                    sc.enc_rect[0].zero_(gpu);
                    for blk in blocks.iter_mut().rev() {
                        let (live, spare) = sc.rect_pair();
                        blk.backward(gpu, live, spare, cache);
                        sc.enc_rect.swap(0, 1);
                    }
                }
            }
        }
        for state in [&mut self.enc_stack, &mut self.dec_stack] {
            state.reserved[0] = true;
            state.reserved[1] |= backward;
        }
    }

    /// Their buffers were released: the next window reserves them again.
    fn forget_stacks(&mut self) {
        for st in [&mut self.enc_stack, &mut self.dec_stack] {
            st.reserved = [false; 2];
        }
    }

    /// Outcomes of the encoder's, the decoder's and the backbone sweep's graphs so far.
    pub fn graph_stats(&self) -> [graph::Stats; 3] {
        [
            self.enc_stack.graphs.stats(),
            self.dec_stack.graphs.stats(),
            self.sweep_graphs.stats(),
        ]
    }

    /// PHASE 1 — encode every word, one dense rectangle per length group, into
    /// `sc.word_embeds` (`[dw, HC]`, one row per word).
    fn encoder_forward(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        sc: &mut Scratch,
        cache: &TrainingCache,
    ) -> usize {
        let hc = self.cfg.hc;
        let dw = words.len() - 1;
        sc.enc
            .build(tokens, words, self.cfg.w_token, self.group_cap());
        let enc_rows = sc.enc.rows_max();

        self.timer.accum(gpu, "  enc plan (host)");

        let covered: usize = (0..sc.enc.len()).map(|g| sc.enc.group(g).n_words()).sum();
        assert_eq!(covered, dw, "encoder groups cover {covered} of {dw} words");
        sc.word_embeds.shrink_to(&[dw, hc]);

        for g in 0..sc.enc.len() {
            let (n_words, padded, tmax, rows) = {
                let grp = sc.enc.group(g);
                self.ids.upload(gpu, &[grp.ids, grp.words]);
                (grp.n_words(), grp.padded, grp.tmax, grp.rows())
            };
            self.timer.accum(gpu, "  enc upload");
            self.encoder_stack_forward(gpu, sc, padded, tmax, rows, cache);
            self.timer.accum(gpu, "  enc stack fwd");
            // Each word's [W]-step row, moved to its window slot.
            ops::pack_rows_u32(
                gpu,
                &mut sc.word_embeds,
                &sc.enc_rect[0],
                &self.ids.list(enc_id::WORDS),
                tmax,
                tmax - 1,
                n_words,
            );
        }
        self.timer.accum(gpu, "  enc readout");
        self.timer.flush();
        self.timer.mark(gpu, "encoder fwd");
        hash_dbg(gpu, "word_embeds", &sc.word_embeds);
        enc_rows
    }

    /// The word axis split into the spans the backbone sweeps, each carrying the
    /// document starts that fall inside it. A start at word 0 is not a reset row:
    /// `backbone_forward` gives it a fresh state by not resuming the previous window's.
    fn backbone_spans(&self, dw: usize, doc_starts: &[usize]) -> Vec<BbSpan> {
        let chunk = match self.bb_chunk {
            Some(c) => c.min(dw).max(1),
            None => backbone_chunk(dw),
        };
        let mut starts: Vec<usize> = doc_starts
            .iter()
            .copied()
            .filter(|&d| d > 0 && d < dw)
            .collect();
        starts.sort_unstable();
        starts.dedup();
        chunk_spans(dw, chunk)
            .into_iter()
            .map(|(c0, len)| BbSpan {
                c0,
                len,
                resets: starts
                    .iter()
                    .filter(|&&d| (c0..c0 + len).contains(&d))
                    .map(|&d| d - c0)
                    .collect(),
            })
            .collect()
    }

    /// Mark this window's reset rows in the device mask, cleared every window, so every
    /// span hands its blocks a mask whether or not a document starts inside it.
    fn upload_resets(&mut self, gpu: &Gpu, spans: &[BbSpan]) {
        let (mask, base) = self.reset_mask.get_or_insert_with(|| {
            use cudarc::driver::DevicePtr;
            let m = gpu
                .stream
                .alloc_zeros::<i32>(WORDS_PER_SEQ)
                .expect("reset mask");
            let addr = m.device_ptr(&gpu.stream).0;
            (m, addr)
        });
        gpu.stream.memset_zeros(mask).expect("reset mask");
        for s in spans {
            for &r in &s.resets {
                let at = s.c0 + r;
                assert!(at < WORDS_PER_SEQ, "reset row {at} past the mask");
                // SAFETY: `at` is inside the mask's `WORDS_PER_SEQ` words.
                unsafe { ops::memset_d32(gpu, *base + (at * size_of::<i32>()) as u64, 1, 1) };
            }
        }
    }

    /// `span`'s document starts, for its blocks' next call.
    fn span_resets(&self, span: &BbSpan) -> Resets {
        let mask = match &self.reset_mask {
            Some((_, base)) => base + (span.c0 * size_of::<i32>()) as u64,
            None => 0,
        };
        Resets {
            rows: span.resets.clone(),
            mask,
        }
    }

    /// Hand every backbone block `span`'s document starts.
    fn set_span_resets(&mut self, span: &BbSpan) {
        let r = self.span_resets(span);
        for blk in self.bb_blocks.iter_mut() {
            blk.set_resets(&r);
        }
    }

    /// PHASE 2 — autoregress the backbone over the word embeddings.
    fn backbone_forward(
        &mut self,
        gpu: &Gpu,
        word_embeds: &GTensor<f32>,
        dw: usize,
        doc_starts: &[usize],
        cache: &TrainingCache,
    ) -> BackboneFwd {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let mut bufs = mem::take(&mut self.bb_bufs);
        let bb_in = bufs.bb_in.get(gpu, &[dw, wh]);
        self.bb_front.forward_shared(gpu, word_embeds, bb_in);
        let resume = self.stateful && mem::take(&mut self.continues) && !doc_starts.contains(&0);
        let spans = self.backbone_spans(dw, doc_starts);
        let rows_max = spans.iter().map(|s| s.len).max().unwrap_or(0);
        self.reserve_offload(gpu, &spans);
        self.upload_resets(gpu, &spans);

        let carry = spans.len() > 1 || self.stateful;
        for blk in self.bb_blocks.iter_mut() {
            blk.set_carry(carry);
            if resume {
                blk.reset_caches(gpu);
            } else {
                blk.reset_state(gpu);
            }
        }
        let bb_out = bufs.bb_out.get(gpu, &[dw, wh]);
        let [hb_a, hb_b] = &mut bufs.hb;
        let ends = [dev_addr(gpu, bb_in), dev_addr(gpu, bb_out)];
        let plan = self.sweep_plan(gpu, false, ends, [hb_a, hb_b], &spans, rows_max, cache);
        self.run_sweep(gpu, plan, |m| {
            m.bb_forward_spans(gpu, &spans, bb_in, bb_out, [hb_a, hb_b], cache)
        });
        let o = bufs.o.get(gpu, &[dw, hc]);
        self.bb_back.forward_shared(gpu, bb_out, o);
        self.timer.mark(gpu, "backbone fwd");
        hash_dbg(gpu, "bb_in", bufs.bb_in.expect("bb_in"));
        hash_dbg(gpu, "o", bufs.o.expect("o"));
        BackboneFwd {
            spans,
            rows_max,
            bufs,
        }
    }

    /// Every span's forward through the backbone blocks, `bb_in` to `bb_out`, the
    /// blocks in between alternating over `hb`.
    #[allow(clippy::too_many_arguments)]
    fn bb_forward_spans(
        &mut self,
        gpu: &Gpu,
        spans: &[BbSpan],
        bb_in: &GTensor<f32>,
        bb_out: &GTensor<f32>,
        [hb_a, hb_b]: [&mut Buf; 2],
        cache: &TrainingCache,
    ) {
        let wh = self.cfg.wh;
        let last = self.bb_blocks.len() - 1;
        for span in spans {
            let (c0, len) = (span.c0, span.len);
            self.set_span_resets(span);
            let src = GTensor::view(gpu, &bb_in.buf, c0 * wh, &[1, len, wh]);
            let mut dst = GTensor::view(gpu, &bb_out.buf, c0 * wh, &[1, len, wh]);
            let (mut cur, mut nxt) = (hb_a.get(gpu, &[1, len, wh]), hb_b.get(gpu, &[1, len, wh]));
            for (i, blk) in self.bb_blocks.iter_mut().enumerate() {
                let x = if i == 0 { &src } else { &*cur };
                if i == last {
                    blk.forward(gpu, x, &mut dst, cache);
                } else {
                    blk.forward(gpu, x, nxt, cache);
                    mem::swap(&mut cur, &mut nxt);
                }
            }
        }
    }

    /// Whether this window's forward (or backward) sweep runs as one graph. `ends` are
    /// the sweep's input and output, `hb` the pair between the blocks. Only the
    /// widest sweep seen is graphed; anything else (a window cut short at the end of a
    /// file) runs as it always did.
    #[allow(clippy::too_many_arguments)]
    fn sweep_plan(
        &mut self,
        gpu: &Gpu,
        backward: bool,
        ends: [u64; 2],
        [hb_a, hb_b]: [&mut Buf; 2],
        spans: &[BbSpan],
        rows_max: usize,
        cache: &TrainingCache,
    ) -> graph::Plan {
        let lens: Vec<usize> = spans.iter().map(|s| s.len).collect();
        if !backward && lens.iter().sum::<usize>() > self.sweep_shape.iter().sum::<usize>() {
            self.sweep_shape.clone_from(&lens);
        }
        if lens != self.sweep_shape || !self.bb_blocks.iter().all(|b| b.graphable())
        {
            return graph::Plan::Eager;
        }
        // A replay restages nothing, so every cache is brought up to date here
        // whenever a weight changed since (an optimizer step, a load).
        let weights = self
            .bb_blocks
            .iter()
            .fold(0u64, |s, b| s.wrapping_add(b.weight_gen()));
        if self.bb_restaged != Some(weights) {
            for blk in self.bb_blocks.iter_mut() {
                blk.restage(gpu);
            }
            self.bb_restaged = Some(weights);
        }
        let wh = self.cfg.wh;
        let mut parts = vec![u64::from(backward)];
        parts.extend(ends);
        parts.push(dev_addr(gpu, hb_a.get(gpu, &[1, rows_max, wh])));
        parts.push(dev_addr(gpu, hb_b.get(gpu, &[1, rows_max, wh])));
        parts.extend(spans.iter().flat_map(|s| [s.c0 as u64, s.len as u64]));
        parts.push(self.reset_mask.as_ref().map_or(0, |m| m.1));
        parts.extend(cache.temps.signature());
        if let Some(off) = &self.offload {
            off.borrow().graph_parts(&mut parts);
        }
        for b in &self.bb_blocks {
            b.sweep_parts(gpu, backward, &mut parts);
        }
        self.sweep_graphs.plan(&parts)
    }

    /// Run `body`, one backbone sweep, as `plan` says: as it is, under capture into
    /// one graph, or as that graph's launch with the blocks only advancing their
    /// host-side state.
    fn run_sweep(&mut self, gpu: &Gpu, plan: graph::Plan, body: impl FnOnce(&mut Self)) {
        if matches!(plan, graph::Plan::Eager) {
            return body(self);
        }
        let Some(off) = self.offload.clone() else {
            let mut graphs = mem::take(&mut self.sweep_graphs);
            graphs.run(gpu, plan, || body(self));
            self.sweep_graphs = graphs;
            return;
        };
        off.borrow_mut().sweep_begin(gpu);
        off.borrow_mut()
            .set_dry(matches!(plan, graph::Plan::Replay(_)));
        let mut graphs = mem::take(&mut self.sweep_graphs);
        graphs.run(gpu, plan, || {
            body(self);
            off.borrow_mut().sweep_end(gpu);
        });
        self.sweep_graphs = graphs;
        off.borrow_mut().set_dry(false);
    }

    /// Clear the shared offload stack and size it for this window's sweep: one frame per
    /// block per span. After this neither the ring nor the host stack grows inside the
    /// sweep. A no-op with offload off.
    fn reserve_offload(&self, gpu: &Gpu, spans: &[BbSpan]) {
        let Some(off) = &self.offload else { return };
        let mut lens: Vec<usize> = spans.iter().map(|s| s.len).collect();
        lens.sort_unstable();
        lens.dedup();
        // `(len, bytes of every block's frame at len, the largest of them)`.
        let per_len: Vec<(usize, usize, usize)> = lens
            .iter()
            .map(|&len| {
                let sizes = self.bb_blocks.iter().map(|b| b.frame_bytes(gpu, 1, len));
                let (sum, max) = sizes.fold((0, 0), |(s, m), b| (s + align_up(b), m.max(b)));
                (len, sum, max)
            })
            .collect();
        let at = |len: usize| per_len.iter().find(|p| p.0 == len).expect("span length");
        let total = spans.iter().map(|s| at(s.len).1).sum();
        let largest = per_len.iter().map(|p| p.2).max().unwrap_or(0);
        let mut off = off.borrow_mut();
        off.reset();
        off.reserve(gpu, spans.len() * self.bb_blocks.len(), total, largest);
    }

    /// PHASE 3 — decode every word, forward and (when `grad`) straight back again,
    /// per length group.
    fn decode_groups(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
        o: &GTensor<f32>,
        sc: &mut Scratch,
        cache: &TrainingCache,
        grad: bool,
    ) -> (Option<GTensor<f32>>, usize) {
        let hc = self.cfg.hc;
        let dw = words.len() - 1;
        let word_on = |w: usize| word_loss.is_none_or(|m| m[w]);
        sc.dec.build(
            tokens,
            words,
            self.cfg.w_token,
            &word_on,
            self.group_cap(),
            self.probe.is_some(),
        );

        let (valid_rows, scored_words) = sc.dec.scored();
        let inv = 1.0 / (valid_rows.max(1) as f32);

        let mut acc = match self.loss_acc.take() {
            Some(a) => a,
            None => gpu.stream.alloc_zeros::<f32>(1).expect("alloc loss_acc"),
        };
        gpu.stream.memset_zeros(&mut acc).expect("zero loss_acc");

        let mut d_o = grad.then(|| {
            let mut d = sc.d_o.take().expect("the previous window handed d_o back");
            d.shrink_to(&[dw, hc]);
            d.zero_(gpu);
            d
        });
        let mut dec_rows_max = 0usize;
        for g in 0..sc.dec.len() {
            let (n_words, padded, tmax, rows, n_chars) = {
                let grp = sc.dec.group(g);
                // All six id lists in one pinned async upload.
                self.ids.upload(
                    gpu,
                    &[
                        grp.word_ids,
                        grp.char_rows,
                        grp.char_ids,
                        grp.targets,
                        grp.mask,
                    ],
                );
                (
                    grp.n_words(),
                    grp.padded,
                    grp.tmax,
                    grp.rows(),
                    grp.n_chars(),
                )
            };
            dec_rows_max = dec_rows_max.max(rows);
            self.build_decoder_input(gpu, sc, o, n_words, tmax, rows, n_chars);
            self.decoder_stack_forward(gpu, sc, n_words, padded, tmax, cache);
            if let Some(out) = self.probe.as_mut() {
                score_group(&sc.dec.group(g), &sc.head.capped.to_host(gpu).data, out);
            }

            let h = &mut sc.head;
            h.d_capped.shrink_to(h.capped.dims());
            h.row_loss.shrink_to(&[h.capped.rows()]);
            ops::masked_softmax_ce_u32_into(
                gpu,
                &h.capped,
                &self.ids.list(dec_id::TARGETS),
                &self.ids.list(dec_id::MASK),
                inv,
                &mut h.d_capped,
                &mut h.row_loss,
                Some(&mut acc),
            );
            let backward = match &mut self.distill {
                Distill::Off => true,
                Distill::Record(out) => {
                    let mut t = GTensor::uninit(gpu, h.d_capped.dims());
                    t.copy_from(gpu, &h.d_capped);
                    out.push(t);
                    false
                }
                Distill::Apply(targets, alpha) => {
                    let mut t = targets
                        .pop_front()
                        .expect("fewer recorded decoder groups than this window has");
                    assert_eq!(
                        t.dims(),
                        h.d_capped.dims(),
                        "distillation group shapes differ"
                    );
                    ops::scale_(gpu, &mut t, -*alpha);
                    ops::add_assign(gpu, &mut h.d_capped, &t);
                    true
                }
            };

            self.timer.accum(gpu, "decoder fwd");

            if let (Some(d_o), true) = (d_o.as_mut(), backward) {
                self.decoder_stack_backward(gpu, sc, n_words, padded, tmax, cache);
                self.scatter_decoder_grads(gpu, sc, d_o, n_words, tmax, n_chars);
            }

            self.timer.accum(gpu, "decoder bwd");
        }
        let host = self.loss_host.get_or_insert_with(|| {
            // SAFETY: written by the copy below before `read_loss` reads it.
            unsafe { gpu.context.alloc_pinned::<f32>(1) }.expect("alloc loss_host")
        });
        gpu.stream
            .memcpy_dtoh(&acc, host)
            .expect("queue the loss download");
        self.loss_ready = Some(
            gpu.stream
                .record_event(super::host_wait_event_flags())
                .expect("record the loss download"),
        );
        self.loss_acc = Some(acc);
        self.last_rows = valid_rows;
        self.last_scored_words = scored_words;
        self.timer.accum(gpu, "decoder loss readback");
        self.timer.flush();
        (d_o, dec_rows_max)
    }

    /// The decoder's `[rows, HC]` input, in `sc.enc_rect[0]`: zeros, then the backbone
    /// context scattered into each word's slot 0 and the previous char into every
    /// later slot. Padding words stay zero.
    #[allow(clippy::too_many_arguments)]
    fn build_decoder_input(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        o: &GTensor<f32>,
        n_g: usize,
        tmax: usize,
        rows: usize,
        n_chars: usize,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[rows, hc]);
        let dec_in = &mut sc.enc_rect[0];
        dec_in.zero_(gpu);
        ops::unpack_rows_u32(gpu, dec_in, o, &self.ids.list(dec_id::WORDS), tmax, 0, n_g);
        ops::route_rows_u32(
            gpu,
            dec_in,
            &self.table,
            &self.ids.list(dec_id::CHAR_IDS),
            &self.ids.list(dec_id::CHAR_ROWS),
            n_chars,
        );
    }

    /// Decoder blocks → norm → head → softcap into `sc.head`: `hdn` (the head's `x`
    /// and the norm's own `y`) and the capped `[rows, vocab]` logits, which the softcap
    /// backward reads. The blocks run over the padded `[padded, tmax]` rectangle in
    /// `sc.enc_rect`, the rest over the real words.
    fn decoder_stack_forward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        padded: usize,
        tmax: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[padded, tmax, hc]);
        self.run_stack(
            gpu,
            Stack::DecForward,
            sc,
            [padded, tmax],
            cache,
            |m, sc| {
                for blk in m.dec_blocks.iter_mut() {
                    let (live, spare) = sc.rect_pair();
                    blk.forward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
            },
        );
        let (rows, vocab) = (n_g * tmax, self.dec_head.output_size());
        let hd = GTensor::view(gpu, &sc.enc_rect[0].buf, 0, &[rows, hc]);
        let h = &mut sc.head;
        h.hdn.shrink_to(&[rows, hc]);
        self.dec_norm.forward(gpu, &hd, &mut h.hdn);
        h.raw.shrink_to(&[rows, vocab]);
        self.dec_head.forward_shared(gpu, &h.hdn, &mut h.raw);
        h.capped.shrink_to(&[rows, vocab]);
        ops::softcap_forward_into(gpu, &h.raw, &mut h.capped, self.cfg.cap);
    }

    /// The mirror of [`decoder_stack_forward`](Self::decoder_stack_forward), from the
    /// capped logits' gradient in `sc.head.d_capped`, leaving the gradient of the
    /// decoder's padded `[rows, HC]` input in `sc.enc_rect[0]`.
    fn decoder_stack_backward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        padded: usize,
        tmax: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        let h = &mut sc.head;
        ops::softcap_backward_into(gpu, &h.d_capped, &h.capped, &mut h.raw, self.cfg.cap);
        h.d_hdn.shrink_to(h.hdn.dims());
        self.dec_head
            .backward_with_x(gpu, &h.hdn, &h.raw, &mut h.d_hdn, 0.0, cache);
        // Padding words get a zero gradient, so they add nothing to the weights'.
        let rows = padded * tmax;
        sc.fit_rect(&[rows, hc]);
        sc.enc_rect[0].zero_(gpu);
        let mut d_hd = GTensor::view(gpu, &sc.enc_rect[0].buf, 0, &[n_g * tmax, hc]);
        self.dec_norm
            .backward(gpu, &sc.head.d_hdn, &sc.head.hdn, &mut d_hd, cache);
        drop(d_hd);
        sc.fit_rect(&[padded, tmax, hc]);
        self.run_stack(
            gpu,
            Stack::DecBackward,
            sc,
            [padded, tmax],
            cache,
            |m, sc| {
                for blk in m.dec_blocks.iter_mut().rev() {
                    let (live, spare) = sc.rect_pair();
                    blk.backward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
            },
        );
        sc.enc_rect[0].reshape_to(&[rows, hc]);
    }

    /// Route the decoder input's gradient to its two sources: slot-0 rows to `d_o`
    /// (the backbone context), char-slot rows to the tied table.
    fn scatter_decoder_grads(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        d_o: &mut GTensor<f32>,
        n_g: usize,
        tmax: usize,
        n_chars: usize,
    ) {
        let hc = self.cfg.hc;
        let d_dec_in = &sc.enc_rect[0];
        ops::pack_rows_u32(
            gpu,
            d_o,
            d_dec_in,
            &self.ids.list(dec_id::WORDS),
            tmax,
            0,
            n_g,
        );
        let d_char = &mut sc.head.d_hdn;
        d_char.shrink_to(&[n_chars, hc]);
        ops::embedding_gather_u32_into(
            gpu,
            d_char,
            d_dec_in,
            &self.ids.list(dec_id::CHAR_ROWS),
            n_chars,
            hc,
        );
        ops::embedding_scatter_add_u32(
            gpu,
            &mut self.dtable,
            &self.ids.list(dec_id::CHAR_IDS),
            n_chars,
            d_char,
            hc,
            &mut sc.scatter_part,
        );
    }

    /// PHASE 4 — unwind the backbone, returning its buffers with the word-embedding
    /// gradient in `d_embeds`, for the encoder backward.
    fn backbone_backward(
        &mut self,
        gpu: &Gpu,
        bb: BackboneFwd,
        word_embeds: &GTensor<f32>,
        d_o: &GTensor<f32>,
        dw: usize,
        cache: &TrainingCache,
    ) -> BackboneBufs {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let BackboneFwd {
            spans, mut bufs, ..
        } = bb;
        let d_bb_out = bufs.d_bb_out.get(gpu, &[dw, wh]);
        self.bb_back
            .backward_with_x(gpu, bufs.bb_out.expect("bb_out"), d_o, d_bb_out, 0.0, cache);

        let d_bb_in = bufs.d_bb_in.get(gpu, &[dw, wh]);
        if !spans.is_empty() {
            for blk in self.bb_blocks.iter_mut() {
                blk.reset_bptt(gpu);
            }
        }
        let rows_max = spans.iter().map(|s| s.len).max().unwrap_or(0);
        let ends = [dev_addr(gpu, d_bb_out), dev_addr(gpu, d_bb_in)];
        let [hb_a, hb_b] = &mut bufs.hb;
        let plan = self.sweep_plan(gpu, true, ends, [hb_a, hb_b], &spans, rows_max, cache);
        self.run_sweep(gpu, plan, |m| {
            for span in spans.iter().rev() {
                let (c0, len) = (span.c0, span.len);
                m.set_span_resets(span);
                let d_hb = GTensor::view(gpu, &d_bb_out.buf, c0 * wh, &[1, len, wh]);
                let mut dst = GTensor::view(gpu, &d_bb_in.buf, c0 * wh, &[1, len, wh]);
                m.bb_blocks_backward(gpu, &d_hb, &mut dst, &mut bufs.hb, cache);
            }
        });
        let d_embeds = bufs.d_embeds.get(gpu, &[dw, hc]);
        self.bb_front
            .backward_with_x(gpu, word_embeds, d_bb_in, d_embeds, 0.0, cache);
        self.timer.mark(gpu, "backbone bwd");
        bufs
    }

    /// One chunk's `[1, len, WH]` gradient `d_out` down through the backbone blocks, into
    /// `dst`. `hb` is the pair the blocks in between alternate between.
    fn bb_blocks_backward(
        &mut self,
        gpu: &Gpu,
        d_out: &GTensor<f32>,
        dst: &mut GTensor<f32>,
        hb: &mut [Buf; 2],
        cache: &TrainingCache,
    ) {
        let dims = d_out.dims();
        let [hb_a, hb_b] = hb;
        let (mut cur, mut nxt) = (hb_a.get(gpu, dims), hb_b.get(gpu, dims));
        let last = self.bb_blocks.len() - 1;
        for i in (0..self.bb_blocks.len()).rev() {
            let dy = if i == last { d_out } else { &*cur };
            if i == 0 {
                self.bb_blocks[0].backward(gpu, dy, dst, cache);
            } else {
                self.bb_blocks[i].backward(gpu, dy, nxt, cache);
                mem::swap(&mut cur, &mut nxt);
            }
        }
    }

    /// PHASE 5 — unwind the encoder, one group at a time, re-forwarding each.
    fn encoder_backward(
        &mut self,
        gpu: &Gpu,
        d_word_embeds: &GTensor<f32>,
        sc: &mut Scratch,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        for g in 0..sc.enc.len() {
            let (n_words, padded, tmax, rows) = {
                let grp = sc.enc.group(g);
                // This group's three id lists in one pinned async upload.
                self.ids.upload(gpu, &[grp.ids, grp.words]);
                (grp.n_words(), grp.padded, grp.tmax, grp.rows())
            };
            self.encoder_stack_forward(gpu, sc, padded, tmax, rows, cache);

            // Padding words get a zero gradient, so they add nothing to the weights'.
            sc.fit_rect(&[rows, hc]);
            sc.enc_rect[0].zero_(gpu);
            ops::unpack_rows_u32(
                gpu,
                &mut sc.enc_rect[0],
                d_word_embeds,
                &self.ids.list(enc_id::WORDS),
                tmax,
                tmax - 1,
                n_words,
            );
            sc.fit_rect(&[padded, tmax, hc]);
            self.run_stack(
                gpu,
                Stack::EncBackward,
                sc,
                [padded, tmax],
                cache,
                |m, sc| {
                    for blk in m.encoder.blocks.iter_mut().rev() {
                        let (live, spare) = sc.rect_pair();
                        blk.backward(gpu, live, spare, cache);
                        sc.enc_rect.swap(0, 1);
                    }
                },
            );
            sc.enc_rect[0].reshape_to(&[rows, hc]);
            ops::embedding_scatter_add_u32(
                gpu,
                &mut self.dtable,
                &self.ids.list(enc_id::IDS),
                n_words * tmax,
                &sc.enc_rect[0],
                hc,
                &mut sc.scatter_part,
            );
        }
        self.timer.mark(gpu, "encoder bwd");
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

    /// A bit-hash of every accumulated gradient, named by owner.
    ///
    /// Diagnostic for reproducibility. One host round-trip per tensor.
    pub fn grad_signature(&mut self, gpu: &Gpu) -> Vec<(String, u64)> {
        fn hash(v: &[f32]) -> u64 {
            v.iter().fold(0xcbf29ce484222325u64, |h, x| {
                (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)
            })
        }
        self.grad_values(gpu)
            .into_iter()
            .map(|(name, v)| (name, hash(&v)))
            .collect()
    }

    /// Every accumulated gradient as host values, named by owner, in the same order
    /// as [`grad_signature`](Self::grad_signature).
    pub fn grad_values(&mut self, gpu: &Gpu) -> Vec<(String, Vec<f32>)> {
        let mut out: Vec<(String, Vec<f32>)> = Vec::new();
        let mut push =
            |name: String, g: &GTensor<f32>| out.push((name, g.to_host(gpu).data.to_vec()));
        push("table".into(), &self.dtable);
        for (stage, blocks) in [
            ("enc", &mut self.encoder.blocks),
            ("bb", &mut self.bb_blocks),
            ("dec", &mut self.dec_blocks),
        ] {
            for (i, b) in blocks.iter_mut().enumerate() {
                for (j, g) in b.grads().iter().enumerate() {
                    push(format!("{stage}{i}.g{j}"), g);
                }
            }
        }
        for (name, l) in [
            ("bb_front", &self.bb_front),
            ("bb_back", &self.bb_back),
            ("dec_head", &self.dec_head),
        ] {
            push(format!("{name}.dw"), &l.dw);
            push(format!("{name}.db"), &l.db);
        }
        push("dec_norm.dgamma".into(), &self.dec_norm.dgamma);
        out
    }

    /// L2 norm of each block's accumulated gradient, for one stage ("encoder",
    /// "backbone", "decoder"). Diagnostic — one host round-trip per tensor, so this
    /// belongs in a probe, not a training loop.
    pub fn grad_norms_by_block(&mut self, gpu: &Gpu, stage: &str) -> Vec<f32> {
        let blocks = match stage {
            "encoder" => &mut self.encoder.blocks,
            "backbone" => &mut self.bb_blocks,
            "decoder" => &mut self.dec_blocks,
            other => panic!("grad_norms_by_block: unknown stage {other}"),
        };
        blocks
            .iter_mut()
            .map(|b| {
                let sq: f32 = b
                    .grads()
                    .iter()
                    .flat_map(|g| g.to_host(gpu).data.to_vec())
                    .map(|v| v * v)
                    .sum();
                sq.sqrt()
            })
            .collect()
    }

    /// Per-block `(min |n|, max |c|, max |c/n|)` for one stage, `None` for blocks
    /// whose cell carries no stabilized normalizer. Diagnostic.
    pub fn state_extremes_by_block(&self, gpu: &Gpu, stage: &str) -> Vec<Option<(f32, f32, f32)>> {
        let blocks = match stage {
            "encoder" => &self.encoder.blocks,
            "backbone" => &self.bb_blocks,
            "decoder" => &self.dec_blocks,
            other => panic!("state_extremes_by_block: unknown stage {other}"),
        };
        blocks.iter().map(|b| b.state_extremes(gpu)).collect()
    }

    pub fn release_activation_buffers(&mut self) {
        self.forget_stacks();
        for blk in self
            .bb_blocks
            .iter_mut()
            .chain(self.encoder.blocks.iter_mut())
            .chain(self.dec_blocks.iter_mut())
        {
            blk.drop_saved_act();
            blk.trim_to(0);
        }
    }

    /// Per-stage device bytes, split into parameters and retained activations.
    pub fn retained_report(&self) -> Vec<(String, usize, usize)> {
        let mut rows = Vec::new();
        let mut sum = |label: &str, blocks: &[Box<dyn BlockLike>]| {
            let (mut p, mut a) = (0, 0);
            for b in blocks {
                let (bp, ba) = b.retained_bytes();
                p += bp;
                a += ba;
            }
            rows.push((label.to_string(), p, a));
        };
        sum("encoder blocks", &self.encoder.blocks);
        sum("backbone blocks", &self.bb_blocks);
        sum("decoder blocks", &self.dec_blocks);

        let table = [&self.table, &self.dtable, &self.m_tbl, &self.v_tbl]
            .iter()
            .map(|t| t.capacity() * 4)
            .sum();
        rows.push(("tied table".into(), table, 0));

        for (label, l) in [
            ("bb_front", &self.bb_front),
            ("bb_back", &self.bb_back),
            ("dec_head", &self.dec_head),
        ] {
            let (p, a) = l.retained_bytes();
            rows.push((label.into(), p, a));
        }
        let (p, a) = self.dec_norm.retained_bytes();
        rows.push(("dec_norm".into(), p, a));
        rows
    }

    /// Learnable parameter counts as `(encoder, backbone, decoder, other)`.
    pub fn param_counts(&mut self) -> (usize, usize, usize, usize) {
        fn blocks(bs: &mut [Box<dyn BlockLike>]) -> usize {
            bs.iter_mut()
                .flat_map(|b| b.params_mut())
                .map(|t| t.len())
                .sum()
        }
        let enc = blocks(&mut self.encoder.blocks);
        let bb = blocks(&mut self.bb_blocks);
        let dec = blocks(&mut self.dec_blocks);
        let other = self.table.len()
            + self
                .bb_front
                .params_mut()
                .into_iter()
                .chain(self.bb_back.params_mut())
                .chain(self.dec_head.params_mut())
                .chain(self.dec_norm.params_mut())
                .map(|t| t.len())
                .sum::<usize>();
        (enc, bb, dec, other)
    }

    /// Per-stage retained activations broken out by owner, for the memory audit.
    pub fn act_breakdown(&self) -> Vec<(String, [usize; 5])> {
        let stages: [(&str, &Vec<Box<dyn BlockLike>>); 3] = [
            ("encoder", &self.encoder.blocks),
            ("backbone", &self.bb_blocks),
            ("decoder", &self.dec_blocks),
        ];
        stages
            .iter()
            .map(|(label, blocks)| {
                let mut cols = [0usize; 5];
                for b in blocks.iter() {
                    let [ffn, norms, proj, _] = b.act_breakdown();
                    let (cs, co) = b.cell_act_split();
                    for (c, v) in cols.iter_mut().zip([ffn, norms, proj, cs, co]) {
                        *c += v;
                    }
                }
                (label.to_string(), cols)
            })
            .collect()
    }

    /// Slots ever live at once over this model's life, and how many there are.
    pub fn temp_high_water(&self) -> (usize, usize) {
        self.cache
            .as_ref()
            .map_or((0, temp::SLOTS), |c| c.temps.high_water())
    }

    /// Release every activation every layer holds, everywhere.
    pub fn drop_all_act(&mut self, gpu: &Gpu) {
        self.forget_stacks();
        for blk in self
            .bb_blocks
            .iter_mut()
            .chain(self.encoder.blocks.iter_mut())
            .chain(self.dec_blocks.iter_mut())
        {
            blk.drop_all_act(gpu);
        }
        for l in [&mut self.bb_front, &mut self.bb_back, &mut self.dec_head] {
            l.drop_saved_act(gpu);
        }
        self.dec_norm.drop_saved_act();
        self.bb_bufs = BackboneBufs::default();
        if let Some(off) = &self.offload {
            off.borrow_mut().reset();
        }
    }

    /// Release the retained activations of one stage only, for the memory audit.
    pub fn release_stage(&mut self, stage: &str) {
        self.forget_stacks();
        let blocks = match stage {
            "encoder" => &mut self.encoder.blocks,
            "backbone" => &mut self.bb_blocks,
            "decoder" => &mut self.dec_blocks,
            other => panic!("release_stage: unknown stage {other}"),
        };
        for blk in blocks.iter_mut() {
            blk.drop_saved_act();
            blk.trim_to(0);
        }
    }

    /// Drop pooled scratch beyond what a `words`-word window needs, in every stage.
    fn trim_pools(&mut self, bb_rows: usize, enc_rows: usize, dec_rows: usize) {
        for blk in self.bb_blocks.iter_mut() {
            blk.trim_to(bb_rows);
        }
        for blk in self.encoder.blocks.iter_mut() {
            blk.trim_to(enc_rows);
        }
        for blk in self.dec_blocks.iter_mut() {
            blk.trim_to(dec_rows);
        }
    }

    /// Every parameter with its gradient and AdamW moments, split by stage.
    pub fn param_slots_by_stage(&mut self) -> StageSlots<'_> {
        let mut encoder = vec![ParamSlot::new(
            &mut self.table,
            &mut self.dtable,
            &mut self.m_tbl,
            &mut self.v_tbl,
            ParamKind::NoDecay,
        )];
        for b in self.encoder.blocks.iter_mut() {
            encoder.extend(b.param_slots());
        }

        let mut backbone = self.bb_front.param_slots();
        for b in self.bb_blocks.iter_mut() {
            backbone.extend(b.param_slots());
        }
        backbone.extend(self.bb_back.param_slots());

        let mut decoder = Vec::new();
        for b in self.dec_blocks.iter_mut() {
            decoder.extend(b.param_slots());
        }
        decoder.extend(self.dec_norm.param_slots());
        decoder.extend(self.dec_head.param_slots());

        StageSlots {
            encoder,
            backbone,
            decoder,
        }
    }

    /// The same enumeration flattened, in stage order.
    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let StageSlots {
            mut encoder,
            backbone,
            decoder,
        } = self.param_slots_by_stage();
        encoder.extend(backbone);
        encoder.extend(decoder);
        encoder
    }

    /// AdamW across every stage: one launch and one gradient memset per arena.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        drop(self.param_slots());
        let arenas = self
            .arenas
            .as_mut()
            .expect("parameters were never bound — see Hierarchical::bind_params");
        let clip = arenas.clip_pending.then_some(&arenas.norm);
        arenas.encoder.step_scaled(
            gpu,
            &stage_cfg(cfg, ENCODER_LR_SCALE, ENCODER_WEIGHT_DECAY),
            clip,
        );
        arenas
            .backbone
            .step_scaled(gpu, &stage_cfg(cfg, 1.0, BACKBONE_WEIGHT_DECAY), clip);
        arenas.decoder.step_scaled(
            gpu,
            &stage_cfg(cfg, DECODER_LR_SCALE, DECODER_WEIGHT_DECAY),
            clip,
        );
        arenas.clip_pending = false;
        self.step_count += 1;
        self.adam_t = cfg.t;
    }

    /// Clip the global L2 norm of the accumulated gradients to `max_norm` in the next
    /// [`step`](Self::step), like `torch.nn.utils.clip_grad_norm_`. Call it after the
    /// last backward of a batch; `f32::INFINITY` only measures. The gradients are
    /// scaled inside the step kernel, so nothing is rewritten here.
    pub fn clip_grad_norm(&mut self, gpu: &Gpu, max_norm: f32) {
        let arenas = self
            .arenas
            .as_mut()
            .expect("parameters were never bound — see Hierarchical::bind_params");
        let StageArenas {
            encoder,
            backbone,
            decoder,
            norm,
            clip_pending,
        } = arenas;
        norm.clip(gpu, &[encoder, backbone, decoder], max_norm);
        *clip_pending = true;
    }

    /// The norm the last [`clip_grad_norm`](Self::clip_grad_norm) measured, before
    /// clipping. Synchronizes the stream.
    pub fn grad_norm(&self, gpu: &Gpu) -> f32 {
        self.arenas
            .as_ref()
            .expect("parameters were never bound — see Hierarchical::bind_params")
            .norm
            .norm(gpu)
    }

    /// Clear every accumulated gradient without stepping.
    pub fn zero_grad(&mut self, gpu: &Gpu) {
        let arenas = self
            .arenas
            .as_mut()
            .expect("parameters were never bound — see Hierarchical::bind_params");
        arenas.encoder.zero_grad(gpu);
        arenas.backbone.zero_grad(gpu);
        arenas.decoder.zero_grad(gpu);
        arenas.clip_pending = false;
    }

    // checkpointing

    /// Write a v2 checkpoint (`src/checkpoint.rs`): the config, the counters and
    /// every parameter in [`param_slots`](Self::param_slots) order, copied off the
    /// device one tensor at a time, then the AdamW moments as the optimizer trailer
    /// once a step has filled them.
    pub fn save(&mut self, gpu: &Gpu, path: &str) -> io::Result<()> {
        self.snapshot(gpu)?.write(path)
    }

    /// Everything [`save`](Self::save) writes, copied off the device into host
    /// memory. The only part of a save that needs the GPU; hand the result to a
    /// [`checkpoint::AsyncSaver`] to write it while training continues.
    pub fn snapshot(&mut self, gpu: &Gpu) -> io::Result<checkpoint::Snapshot> {
        let header = checkpoint::Header {
            cfg: self.cfg,
            layout: self.layout.clone(),
            step: self.step_count as u64,
            seen: self.seen,
            progress: self.progress.clone(),
        };
        let tensors = self
            .param_slots()
            .iter()
            .map(|slot| {
                let t = slot.param.to_host(gpu);
                (t.dims().to_vec(), t.data)
            })
            .collect();
        let mut optim = None;
        if let Some(arenas) = self.arenas.as_ref().filter(|_| self.adam_t > 0) {
            let stages = arenas.stages();
            let header = checkpoint::OptimHeader {
                t: self.adam_t,
                arenas: stages.iter().map(|(_, a)| a.extent()).collect(),
            };
            let mut bytes = Vec::new();
            for (_, a) in stages {
                a.write_moments(gpu, &mut bytes)?;
            }
            optim = Some((header, bytes));
        }
        Ok(checkpoint::Snapshot { header, tensors, optim })
    }

    /// Bit-exact hash of every parameter and optimizer moment, for checking that two
    /// runs computed exactly the same thing. Gradients are not included.
    pub fn state_hash(&self, gpu: &Gpu) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325;
        if let Some(arenas) = self.arenas.as_ref() {
            for (_, a) in arenas.stages() {
                a.hash_state(gpu, &mut h);
            }
        }
        h
    }

    /// Restore the AdamW moments from the optimizer trailer of the checkpoint at
    /// `path`, which must be the one this model was loaded from. Returns the `t` they
    /// belong to, or `None` when the file has no trailer. On an error the moments are
    /// zeroed, as if there had been none.
    pub fn load_moments(&mut self, gpu: &Gpu, path: &str) -> io::Result<Option<u64>> {
        let err = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let arenas = self
            .arenas
            .as_mut()
            .expect("parameters were never bound — see Hierarchical::bind_params");
        let mut r = checkpoint::Reader::open(path)?;
        r.skip_rest()?;
        let Some(header) = r.optim()? else {
            return Ok(None);
        };
        let ours: Vec<_> = arenas.stages().iter().map(|(_, a)| a.extent()).collect();
        if header.arenas != ours {
            return Err(err(format!(
                "optimizer moments are for arenas {:?}, the model has {ours:?}",
                header.arenas
            )));
        }
        let StageArenas {
            encoder,
            backbone,
            decoder,
            ..
        } = arenas;
        let mut stages = [encoder, backbone, decoder];
        let read = stages
            .iter_mut()
            .try_for_each(|a| a.read_moments(gpu, r.raw()));
        if let Err(e) = read {
            for a in stages.iter_mut() {
                a.reset_moments(gpu);
            }
            return Err(err(format!("optimizer moments: {e}")));
        }
        self.adam_t = header.t;
        Ok(Some(header.t))
    }

    /// Load a v2 checkpoint. `w_token` comes from the tokenizer and must agree with
    /// the one the file stores.
    pub fn load(gpu: &Gpu, path: &str, w_token: usize) -> io::Result<Self> {
        Self::load_bound(gpu, path, w_token, true)
    }

    /// [`load`](Self::load) for evaluation: parameters only, no gradients or
    /// optimizer moments, so it cannot be trained.
    pub fn load_eval(gpu: &Gpu, path: &str, w_token: usize) -> io::Result<Self> {
        Self::load_bound(gpu, path, w_token, false)
    }

    fn load_bound(gpu: &Gpu, path: &str, w_token: usize, train: bool) -> io::Result<Self> {
        let err = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let mut r = checkpoint::Reader::open(path)?;
        let checkpoint::Header {
            cfg,
            layout,
            step,
            seen,
            progress,
        } = r.header.clone();
        if cfg.w_token != w_token {
            return Err(err(format!(
                "checkpoint [W] token {} differs from the tokenizer's {w_token}",
                cfg.w_token
            )));
        }
        let mut model = Self::with_layout_bound(gpu, cfg, layout, train);
        let mut buf = Vec::new();
        {
            let slots = model.param_slots();
            if slots.len() != r.remaining() {
                return Err(err(format!(
                    "{} tensors in the checkpoint, {} in a model of its layout",
                    r.remaining(),
                    slots.len()
                )));
            }
            for slot in slots {
                let dims = slot.param.dims().to_vec();
                r.next_into(&dims, &mut buf)
                    .map_err(|e| err(e.to_string()))?;
                slot.param.copy_from_host(gpu, &buf);
            }
        }
        r.finish().map_err(|e| err(e.to_string()))?;
        model.step_count = step as _;
        model.seen = seen;
        model.progress = progress;
        Ok(model)
    }
}

/// Put a `Linear` on the logit head's optimizer footing: undecayed (it is a logit
/// head, not an interior projection) and with the bias frozen at its zero init, so
/// it stays a bias-free head.
fn head_optimizer_convention(head: &mut Linear) {
    head.set_no_decay();
    head.freeze_bias();
}

#[cfg(test)]
#[path = "../tests/gpu/hierarchical.rs"]
mod tests;
