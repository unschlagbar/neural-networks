//! The speech decoder: previous patch, the voice of a reference clip and the current word's
//! conditions in, a recurrent stack at 25 Hz, the flow head drawing the next
//! patch from the stack's output and the done head deciding whether it ends
//! its word.

use super::cfg::SpeechCfg;
use super::flow::FlowDraws;
use super::flow_head::FlowHead;
use super::voice::VoiceEncoder;
use crate::audio::speakers::PatchBatch;
use crate::config::{MLSTM_CHUNK, SPEECH_DONE_WEIGHT, up_of};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::{ParamSlot, TrainingCache};
use crate::gpu::block::{Block, BlockLike, Resets};
use crate::gpu::mlstm::{FUSED_MAX_L, MLstm};
use crate::gpu::{GTensor, Gpu, TempCache, linear::Linear, rms_norm::RmsNorm, slstm::SLstm};
use crate::tensor::Tensor;

/// One batch's losses, each a mean.
#[derive(Clone, Copy, Default)]
pub struct SpeechLoss {
    /// Flow matching, per value.
    pub flow: f32,
    /// The done head's cross-entropy, per patch.
    pub done: f32,
}

/// The two projections from a word's conditions into the stack's input:
/// the decoder's own compression of what the text model knows.
pub(super) struct WordInput {
    pub(super) context: Linear,
    pub(super) embed: Linear,
}

struct Saved {
    rows: usize,
    batch: usize,
    steps: usize,
    window_ids: cudarc::driver::CudaSlice<u32>,
    normed: GTensor<f32>,
    draw_ids: cudarc::driver::CudaSlice<u32>,
}

pub struct SpeechDecoder {
    pub cfg: SpeechCfg,
    input: Linear,
    /// The voice of each window's reference clip, added to every input.
    pub voice: VoiceEncoder,
    pub(super) word: Option<WordInput>,
    blocks: Vec<Box<dyn BlockLike>>,
    out_norm: RmsNorm,
    pub head: FlowHead,
    /// Logit that a patch is the last of its word.
    pub(super) done: Linear,
    saved: Option<Saved>,
}

impl SpeechDecoder {
    pub fn new(gpu: &Gpu, cfg: SpeechCfg) -> Self {
        let h = cfg.hidden;
        let block = |slstm: bool| -> Box<dyn BlockLike> {
            if slstm {
                Box::new(Block::from_cell(
                    gpu,
                    h,
                    up_of(h),
                    SLstm::new_rand(gpu, h, h),
                ))
            } else {
                Box::new(Block::from_cell(
                    gpu,
                    h,
                    up_of(h),
                    MLstm::new_rand(gpu, h, h, cfg.heads, cfg.dqk()),
                ))
            }
        };
        let mut done = Linear::new_rand(gpu, h, 1);
        done.set_no_decay();
        Self {
            cfg,
            input: Linear::new_rand(gpu, cfg.patch, h),
            voice: VoiceEncoder::new(gpu, cfg.patch, h, cfg.heads, cfg.voice_blocks),
            word: (cfg.cond > 0).then(|| WordInput {
                context: Linear::new_rand(gpu, cfg.cond, h),
                embed: Linear::new_rand(gpu, cfg.cond, h),
            }),
            blocks: (0..cfg.blocks)
                .map(|i| block(cfg.slstm >> i & 1 == 1))
                .collect(),
            out_norm: RmsNorm::new(gpu, h),
            head: FlowHead::new(
                gpu,
                h,
                cfg.patch,
                cfg.head_width,
                cfg.head_up,
                cfg.head_layers,
                cfg.time_feats,
            ),
            done,
            saved: None,
        }
    }

    /// Scratch for training on `batch` sequences of `steps` patches (the head
    /// at `draws` per patch) and for generating sequences of up to
    /// `gen_steps`.
    pub fn training_cache(
        &self,
        gpu: &Gpu,
        batch: usize,
        steps: usize,
        draws: usize,
        gen_steps: usize,
    ) -> TrainingCache {
        let c = self.cfg;
        let (dqk, dhv) = (c.dqk(), c.hidden / c.heads);
        let l = MLSTM_CHUNK.min(FUSED_MAX_L);
        let rows = (batch * steps)
            .max(gen_steps)
            .max(batch * c.reference_steps());
        let head_rows = draws * batch * steps;
        let widest = c
            .patch
            .max(c.head_up)
            .max(c.head_width)
            .max(c.time_feats)
            .max(c.cond);
        TrainingCache::new(
            gpu,
            TempCache::widest(rows, c.hidden, c.heads, dqk, widest)
                .max(head_rows * widest.max(c.hidden)),
            TempCache::widest_small(rows.max(head_rows), c.heads),
            TempCache::widest_chunk(batch * steps, steps, c.heads, dqk, dhv, l).max(
                TempCache::widest_chunk(gen_steps, gen_steps, c.heads, dqk, dhv, l),
            ),
        )
    }

    /// The stack over `b`'s inputs: the normalized output `[batch · steps,
    /// hidden]` and the window of every row.
    pub(super) fn trunk(
        &mut self,
        gpu: &Gpu,
        b: &PatchBatch,
        cache: &TrainingCache,
    ) -> (GTensor<f32>, cudarc::driver::CudaSlice<u32>) {
        let (c, n) = (self.cfg, b.batch * b.steps);
        let x_in = GTensor::from_host(gpu, &Tensor::new(&[n, c.patch], b.input.clone()));
        let mut x = GTensor::uninit(gpu, &[n, c.hidden]);
        self.input.forward(gpu, &x_in, &mut x);
        let voices = self
            .voice
            .forward(gpu, &b.reference, b.batch, b.reference_steps, cache);
        let per_row: Vec<u32> = (0..b.batch as u32)
            .flat_map(|w| std::iter::repeat_n(w, b.steps))
            .collect();
        let ids = gpu.embedding().upload_ids_u32(&per_row);
        let v = gpu
            .embedding()
            .gather_u32(&voices, &ids.slice(..), n, c.hidden);
        gpu.elem().add_assign(&mut x, &v);
        if let Some(w) = self.word.as_mut() {
            let mut part = GTensor::uninit(gpu, &[n, c.hidden]);
            let ctx = GTensor::from_host(gpu, &Tensor::new(&[n, c.cond], b.context.clone()));
            w.context.forward(gpu, &ctx, &mut part);
            gpu.elem().add_assign(&mut x, &part);
            let emb = GTensor::from_host(gpu, &Tensor::new(&[n, c.cond], b.embed.clone()));
            w.embed.forward(gpu, &emb, &mut part);
            gpu.elem().add_assign(&mut x, &part);
        }
        x.reshape_to(&[b.batch, b.steps, c.hidden]);
        let whole = Resets::default();
        for blk in self.blocks.iter_mut() {
            blk.set_carry(false);
            blk.reset_state(gpu);
            blk.set_resets(&whole);
            let mut y = GTensor::uninit(gpu, &[b.batch, b.steps, c.hidden]);
            blk.forward(gpu, &x, &mut y, cache);
            x = y;
        }
        x.reshape_to(&[n, c.hidden]);
        let mut normed = GTensor::uninit(gpu, &[n, c.hidden]);
        self.out_norm.forward(gpu, &x, &mut normed);
        (normed, ids)
    }

    /// Forward and backward of one batch. Gradients accumulate until
    /// [`step`](Self::step).
    pub fn train(
        &mut self,
        gpu: &Gpu,
        b: &PatchBatch,
        draws: &mut FlowDraws,
        cache: &TrainingCache,
    ) -> SpeechLoss {
        let (loss, grads) = self.forward(gpu, b, draws, cache, true);
        if let Some((dv, d_done)) = grads {
            self.backward(gpu, &dv, &d_done, cache);
        }
        loss
    }

    /// The losses of a batch with no backward.
    pub fn loss(
        &mut self,
        gpu: &Gpu,
        b: &PatchBatch,
        draws: &mut FlowDraws,
        cache: &TrainingCache,
    ) -> SpeechLoss {
        let loss = self.forward(gpu, b, draws, cache, false).0;
        self.discard();
        loss
    }

    #[allow(clippy::type_complexity)]
    fn forward(
        &mut self,
        gpu: &Gpu,
        b: &PatchBatch,
        draws: &mut FlowDraws,
        cache: &TrainingCache,
        grad: bool,
    ) -> (SpeechLoss, Option<(GTensor<f32>, GTensor<f32>)>) {
        let c = self.cfg;
        let n = b.batch * b.steps;
        let (normed, window_ids) = self.trunk(gpu, b, cache);
        let k = draws.per_row;
        let draw_rows: Vec<u32> = (0..k).flat_map(|_| 0..n as u32).collect();
        let draw_ids = gpu.embedding().upload_ids_u32(&draw_rows);
        let cond = gpu
            .embedding()
            .gather_u32(&normed, &draw_ids.slice(..), k * n, c.hidden);
        let d = draws.draw(&b.target, c.patch);

        let x_t = GTensor::from_host(gpu, &Tensor::new(&[k * n, c.patch], d.x_t));
        let time = GTensor::from_host(gpu, &Tensor::new(&[k * n, c.time_feats], d.time));

        let v = self.head.forward(gpu, &cond, &x_t, &time).to_host(gpu).data;
        let scale = 1.0 / v.len() as f32;

        let mut loss = SpeechLoss::default();
        let mut dv = Vec::with_capacity(if grad { v.len() } else { 0 });
        for (&p, &t) in v.iter().zip(&d.velocity) {
            let e = p - t;
            loss.flow += e * e;
            if grad {
                dv.push(2.0 * e * scale);
            }
        }
        loss.flow *= scale;

        let mut logits = GTensor::uninit(gpu, &[n, 1]);
        self.done.forward(gpu, &normed, &mut logits);
        let logits = logits.to_host(gpu).data;
        let mut d_done = Vec::with_capacity(n);
        for (&z, &y) in logits.iter().zip(&b.done) {
            let p = 1.0 / (1.0 + (-z).exp());
            loss.done += -(y * p.max(1e-7).ln() + (1.0 - y) * (1.0 - p).max(1e-7).ln());
            d_done.push(SPEECH_DONE_WEIGHT * (p - y) / n as f32);
        }
        loss.done /= n as f32;

        self.saved = Some(Saved {
            rows: n,
            batch: b.batch,
            steps: b.steps,
            window_ids,
            normed,
            draw_ids,
        });
        let grads = grad.then(|| {
            (
                GTensor::from_host(gpu, &Tensor::new(&[k * n, c.patch], dv)),
                GTensor::from_host(gpu, &Tensor::new(&[n, 1], d_done)),
            )
        });
        (loss, grads)
    }

    fn backward(
        &mut self,
        gpu: &Gpu,
        dv: &GTensor<f32>,
        d_done: &GTensor<f32>,
        cache: &TrainingCache,
    ) {
        let c = self.cfg;
        let s = self
            .saved
            .take()
            .expect("SpeechDecoder::backward without a forward");
        let d_cond = self.head.backward(gpu, dv, cache);
        let mut d_normed = GTensor::uninit(gpu, &[s.rows, c.hidden]);

        self.done.backward(gpu, d_done, &mut d_normed, cache);
        gpu.embedding().scatter_add_u32(
            &mut d_normed,
            &s.draw_ids.slice(..),
            d_cond.rows(),
            &d_cond,
            c.hidden,
            &mut crate::gpu::Buf::new(),
        );
        let mut dx = GTensor::uninit(gpu, &[s.rows, c.hidden]);
        self.out_norm
            .backward(gpu, &d_normed, &s.normed, &mut dx, cache);
        dx.reshape_to(&[s.batch, s.steps, c.hidden]);

        let whole = Resets::default();
        for blk in self.blocks.iter_mut().rev() {
            blk.set_resets(&whole);
            blk.reset_bptt(gpu);
            let mut d_in = GTensor::uninit(gpu, &[s.batch, s.steps, c.hidden]);
            blk.backward(gpu, &dx, &mut d_in, cache);
            dx = d_in;
        }
        dx.reshape_to(&[s.rows, c.hidden]);
        let mut d_voice = GTensor::zeros(gpu, &[s.batch, c.hidden]);
        gpu.embedding().scatter_add_u32(
            &mut d_voice,
            &s.window_ids.slice(..),
            s.rows,
            &dx,
            c.hidden,
            &mut crate::gpu::Buf::new(),
        );
        self.voice.backward(gpu, &d_voice, cache);
        if let Some(w) = self.word.as_mut() {
            let mut d_cond = GTensor::uninit(gpu, &[s.rows, c.cond]);
            w.context.backward(gpu, &dx, &mut d_cond, cache);
            w.embed.backward(gpu, &dx, &mut d_cond, cache);
        }
        let mut d_patch = GTensor::uninit(gpu, &[s.rows, c.patch]);
        self.input.backward(gpu, &dx, &mut d_patch, cache);
    }

    pub(super) fn discard(&mut self) {
        self.saved = None;
        self.head.discard();
        self.voice.discard();
        for blk in self.blocks.iter_mut() {
            blk.drop_saved_act();
        }
    }

    pub(super) fn set_forward_only(&mut self, on: bool) {
        self.voice.set_forward_only(on);
        for blk in self.blocks.iter_mut() {
            blk.set_forward_only(on);
        }
    }

    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = self.input.param_slots();
        v.extend(self.voice.param_slots());
        for blk in self.blocks.iter_mut() {
            v.extend(blk.param_slots());
        }
        v.extend(self.out_norm.param_slots());
        v.extend(self.head.param_slots());
        if let Some(w) = self.word.as_mut() {
            v.extend(w.context.param_slots());
            v.extend(w.embed.param_slots());
        }
        v.extend(self.done.param_slots());
        v
    }

    /// AdamW over every parameter, then clear the gradients.
    pub fn step(&mut self, gpu: &Gpu, cfg: &AdamCfg) {
        ParamSlot::step_all(gpu, &mut self.param_slots(), cfg);
    }
}
