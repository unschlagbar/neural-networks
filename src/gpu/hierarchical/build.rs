//! Building a [`Hierarchical`]: random or loaded layers, bound into the stage arenas, with the backbone's activation offload.

use super::distill::{Distill, StateDistill};
use super::flags::{Flags, PhaseTimer};
use super::optim::{StageArenas, StageSlots};
use super::scratch::BackboneBufs;
use super::stack::StackState;
use super::{Hierarchical, WordEncoder};
pub use crate::checkpoint::ModelCfg;
use crate::checkpoint::{self, BlockKind, Layout, Seen};
use crate::gpu::arena::{GradNorm, ParamArena};
use crate::gpu::block::Block;
use crate::gpu::block::BlockLike;
/// Backbone blocks that rebuild their FFN projections in backward (two GEMMs) instead
/// of offloading them. The forward waits on frame D2H; this many blocks' worth of
/// `gate_pre` + `value` is about what it exceeds its kernels by at s12.
use crate::gpu::graph;
use crate::gpu::offload::{Offload, RING_SLOTS};
use crate::gpu::run_ahead::RunAhead;
use crate::gpu::word_groups::GroupIds;
use crate::gpu::{
    GTensor, Gpu, kron::KronLstm, linear::Linear, mlstm::MLstm, rms_norm::RmsNorm, slstm::SLstm,
};
use crate::tensor::Tensor;

pub(super) const FFN_RECOMPUTE_BLOCKS: usize = 12;

/// Builds one stage's residual blocks, randomly initialized, at one width. `resid`
/// scales the mLSTM's and KronLSTM's output projection and the block's down projection
/// (the backbone's depth-scaled init); the sLSTM cell has no such scale.
pub(super) struct StageBuilder<'g> {
    pub(super) gpu: &'g Gpu,
    pub(super) width: usize,
    pub(super) resid: Option<f32>,
}

impl StageBuilder<'_> {
    pub(super) fn blocks(&self, kinds: &[BlockKind]) -> Vec<Box<dyn BlockLike>> {
        kinds.iter().map(|&k| self.block(k)).collect()
    }

    pub(super) fn block(&self, kind: BlockKind) -> Box<dyn BlockLike> {
        let (gpu, width) = (self.gpu, self.width);
        let up = crate::config::up_of(width);
        match (kind, self.resid) {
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
            (BlockKind::KronLstm { heads, silu }, resid) => {
                let scale = resid.unwrap_or(1.0);
                Box::new(Block::from_cell_scaled(
                    gpu,
                    width,
                    up,
                    KronLstm::new_rand(gpu, width, width, heads, scale, silu),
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
}

/// The weight-bearing layers of a [`Hierarchical`], before the model is assembled
/// around them.
pub(super) struct Parts {
    pub(super) table: GTensor<f32>,
    pub(super) enc_blocks: Vec<Box<dyn BlockLike>>,
    pub(super) bb_front: Linear,
    pub(super) bb_blocks: Vec<Box<dyn BlockLike>>,
    pub(super) bb_back: Linear,
    pub(super) dec_blocks: Vec<Box<dyn BlockLike>>,
    pub(super) dec_norm: RmsNorm,
    pub(super) dec_head: Linear,
}

impl Parts {
    pub(super) fn random(gpu: &Gpu, cfg: &ModelCfg, layout: &Layout) -> Self {
        let resid_scale = 1.0 / ((2 * cfg.bb_blocks) as f32).sqrt();
        let stage = |width, resid| StageBuilder { gpu, width, resid };
        let bb_blocks = stage(cfg.wh, Some(resid_scale)).blocks(&layout.backbone);
        let dec_blocks = stage(cfg.hc, None).blocks(&layout.decoder);
        Self {
            table: GTensor::from_host(gpu, &Tensor::random(&[cfg.vocab, cfg.hc], 0.02)),
            enc_blocks: stage(cfg.hc, None).blocks(&layout.encoder),
            bb_front: Linear::new_rand(gpu, cfg.hc, cfg.wh),
            bb_blocks,
            bb_back: Linear::new_rand(gpu, cfg.wh, cfg.hc),
            dec_blocks,
            dec_norm: RmsNorm::new(gpu, cfg.hc),
            dec_head: {
                let mut h = Linear::new_rand(gpu, cfg.hc, cfg.vocab);
                h.set_fp32();
                // A logit head, not an interior projection: undecayed, and the bias
                // frozen at its zero init so it stays a bias-free head.
                h.set_no_decay();
                h.freeze_bias();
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
    pub(super) fn with_layout_bound(gpu: &Gpu, cfg: ModelCfg, layout: Layout, train: bool) -> Self {
        if let Err(e) = layout.check(&cfg) {
            panic!("layout does not fit {cfg:?}: {e}");
        }
        let parts = Parts::random(gpu, &cfg, &layout);
        let mut model = Self::unbound(gpu, cfg, layout, parts);
        model.bind_params(gpu, train);
        model
    }

    /// The model around `parts`, with its parameters still in per-tensor allocations.
    pub(super) fn unbound(gpu: &Gpu, cfg: ModelCfg, layout: Layout, parts: Parts) -> Self {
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
            let frames = crate::gpu::SharedFrames::default();
            e.share_frames(frames.clone());
            d.share_frames(frames);
        }
        let mut model = Self {
            cfg,
            layout,
            table,
            dtable: GTensor::zeros(gpu, &[cfg.vocab, cfg.hc]),
            m_tbl: GTensor::unbacked(gpu),
            v_tbl: GTensor::unbacked(gpu),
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
            run_ahead: RunAhead::new(gpu),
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
    pub(super) fn bind_params(&mut self, gpu: &Gpu, train: bool) {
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
    pub(super) fn enable_backbone_offload(&mut self, gpu: &Gpu) {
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
}
