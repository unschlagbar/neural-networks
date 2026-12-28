//! Sampling from the speech decoder, one patch at a time. The stack reruns
//! over the whole sequence for every patch: plain, and cheap at a few hundred
//! steps.

use super::decoder::SpeechDecoder;
use super::flow::FlowDraws;
use crate::audio::speakers::PatchBatch;
use crate::gpu::arena::TrainingCache;
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;

/// A spoken sequence: its patches and the word each belongs to.
pub struct Speech {
    /// `[steps, patch]`, normalized.
    pub patches: Vec<f32>,
    pub words: Vec<usize>,
}

/// How to draw each patch.
#[derive(Clone, Copy)]
pub struct Sampling {
    pub ode_steps: usize,
    /// Scale of the starting noise: below 1 is safer and flatter.
    pub temperature: f32,
}

impl SpeechDecoder {
    /// The stack's output at the last of `seq`'s patches plus one, reading
    /// `seq` as its inputs, and the done probability there. `words` gives the
    /// condition row of every step, the new one included.
    fn next_state(
        &mut self,
        gpu: &Gpu,
        reference: &[f32],
        seq: &[f32],
        cond: &[f32],
        words: &[usize],
        cache: &TrainingCache,
    ) -> (GTensor<f32>, f32) {
        let (p, c) = (self.cfg.patch, self.cfg.cond);
        let steps = seq.len() / p + 1;
        let mut b = PatchBatch {
            target: Vec::new(),
            input: vec![0.0; steps * p],
            context: Vec::new(),
            embed: Vec::new(),
            done: Vec::new(),
            reference: reference.to_vec(),
            reference_steps: reference.len() / p,
            batch: 1,
            steps,
        };
        b.input[p..].copy_from_slice(seq);
        if c > 0 {
            for &w in words {
                let row = &cond[w * 2 * c..(w + 1) * 2 * c];
                b.context.extend_from_slice(&row[..c]);
                b.embed.extend_from_slice(&row[c..]);
            }
        }
        let (normed, _) = self.trunk(gpu, &b, cache);
        self.discard();
        let h = self.cfg.hidden;
        let last = GTensor::view(gpu, &normed.buf, (steps - 1) * h, &[1, h]).dup(gpu);
        let mut z = GTensor::uninit(gpu, &[1, 1]);
        self.done.forward(gpu, &last, &mut z);
        let z = z.to_host(gpu).data[0];
        (last, 1.0 / (1.0 + (-z).exp()))
    }

    /// One patch from the stack output `h` by Euler integration from noise.
    fn draw_patch(&mut self, gpu: &Gpu, h: &GTensor<f32>, s: Sampling, draws: &mut FlowDraws) -> Vec<f32> {
        let p = self.cfg.patch;
        let mut x = draws.noise(p, s.temperature);
        for i in 0..s.ode_steps {
            let t = i as f32 / s.ode_steps as f32;
            let xt = GTensor::from_host(gpu, &Tensor::new(&[1, p], x.clone()));
            let time = GTensor::from_host(gpu, &Tensor::new(&[1, self.cfg.time_feats], draws.time_features(t)));
            let v = self.head.forward(gpu, h, &xt, &time).to_host(gpu).data;
            for (a, dv) in x.iter_mut().zip(&v) {
                *a += dv / s.ode_steps as f32;
            }
        }
        self.head.discard();
        x
    }

    /// `steps` new patches in the voice of `reference` (normalized patches)
    /// after `prompt` (normalized patches, may
    /// be empty), with no text: the new patches alone, `[steps, patch]`.
    #[allow(clippy::too_many_arguments)]
    pub fn babble(
        &mut self,
        gpu: &Gpu,
        reference: &[f32],
        prompt: &[f32],
        steps: usize,
        s: Sampling,
        draws: &mut FlowDraws,
        cache: &TrainingCache,
    ) -> Vec<f32> {
        assert_eq!(self.cfg.cond, 0, "SpeechDecoder::babble: this decoder speaks words; use speak");
        self.set_forward_only(true);
        let mut seq = prompt.to_vec();
        for _ in 0..steps {
            let (h, _) = self.next_state(gpu, reference, &seq, &[], &[], cache);
            let x = self.draw_patch(gpu, &h, s, draws);
            seq.extend_from_slice(&x);
        }
        self.set_forward_only(false);
        seq.split_off(prompt.len())
    }

    /// The words of `cond` (`[words + 1, 2 · cond]`, the last row the silence
    /// after them, as `Spoken::cond`) spoken in the voice of `reference`: a word ends where the
    /// done head, sampled, says so; the speech ends with the silence row's,
    /// or after `max_steps` patches.
    #[allow(clippy::too_many_arguments)]
    pub fn speak(
        &mut self,
        gpu: &Gpu,
        reference: &[f32],
        cond: &[f32],
        max_steps: usize,
        s: Sampling,
        draws: &mut FlowDraws,
        cache: &TrainingCache,
    ) -> Speech {
        let rows = cond.len() / (2 * self.cfg.cond);
        self.set_forward_only(true);
        let mut out = Speech {
            patches: Vec::new(),
            words: Vec::new(),
        };
        let mut w = 0;
        while out.words.len() < max_steps {
            out.words.push(w);
            let (h, done) = self.next_state(gpu, reference, &out.patches, cond, &out.words, cache);
            let x = self.draw_patch(gpu, &h, s, draws);
            out.patches.extend_from_slice(&x);
            if draws.coin(done) {
                w += 1;
                if w == rows {
                    break;
                }
            }
        }
        self.set_forward_only(false);
        out
    }
}
