//! The parameters by stage, and the AdamW step across the three stage arenas.

use super::Hierarchical;
use crate::config::{
    BACKBONE_WEIGHT_DECAY, DECODER_LR_SCALE, DECODER_WEIGHT_DECAY, ENCODER_LR_SCALE,
    ENCODER_WEIGHT_DECAY,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::Gpu;
use crate::gpu::arena::{GradNorm, ParamArena, ParamKind, ParamSlot};

/// The three stages' optimizer state, one [`ParamArena`] each.
pub(super) struct StageArenas {
    pub(super) encoder: ParamArena,
    pub(super) backbone: ParamArena,
    pub(super) decoder: ParamArena,
    /// One norm across all three stages, so the clip sees the whole update.
    pub(super) norm: GradNorm,
    /// Whether `norm` holds a factor measured since the last step.
    pub(super) clip_pending: bool,
}

impl StageArenas {
    /// The three, named, for the memory report.
    pub(super) fn stages(&self) -> [(&'static str, &ParamArena); 3] {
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

impl Hierarchical {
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
            &cfg.for_stage(ENCODER_LR_SCALE, ENCODER_WEIGHT_DECAY),
            clip,
        );
        arenas
            .backbone
            .step_scaled(gpu, &cfg.for_stage(1.0, BACKBONE_WEIGHT_DECAY), clip);
        arenas.decoder.step_scaled(
            gpu,
            &cfg.for_stage(DECODER_LR_SCALE, DECODER_WEIGHT_DECAY),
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
}
