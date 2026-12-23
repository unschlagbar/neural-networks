//! One training or validation window of the `ae2` trainer, and the text windows packed around it.

use super::batch::Batch;
use super::scores::{BoundaryScore, CtcScore, HeardContrast, WindowLosses, WindowOut};
use super::trainer::E2Trainer;
use super::window::Window;
use super::{BOUNDARY_THRESHOLD, PACK_WORDS, PEAK_RADIUS};
use crate::audio::segments::{CountLoss, PeakDecoder, WordSegments};
use crate::config::{
    AUDIO_ALIGN_ONLINE, BOUNDARY_COUNT_WEIGHT, BOUNDARY_TOLERANCE, CTC_WEIGHT, DISTILL_ALPHA,
    DISTILL_ALPHA_PLAIN, EMBED_ALIGN_WEIGHT, STATE_DISTILL_BETA,
};
use crate::gpu::GTensor;
use crate::gpu::hierarchical::{Given, Window as TextWindow};
use crate::tensor::Tensor;
use crate::tokenizer_utf8::Utf8Tokenizer;
use std::range::Range;
use std::time::Instant;

impl E2Trainer {
    /// One batch through the encoder and the text model; with `train`, the
    /// gradient back into the encoder. A training batch aligns the words of
    /// every item from `realign_from` on with this step's own character head
    /// where it heard the item well enough, and reads all its windows as one
    /// packed sequence; validation reads them one by one, as aligned on load.
    pub(super) fn window(&mut self, batch: &mut Batch, train: bool, realign_from: usize) -> WindowOut {
        let c = self.enc.cfg;
        let hc = c.out;
        let cols = c.delay + 1;
        let feats = std::mem::take(&mut batch.feats);
        let (rows, t_in) = (batch.rows(), batch.t_in);
        let mut aligned = Vec::new();
        let mut head_cut = 0;
        let mut ctc_out = (CtcScore::default(), Vec::new());
        let (out, ctc_logits) = self.enc.forward_aligned(&self.gpu, &feats, rows, t_in, &self.cache, |logits, boundary, t_out| {
            let (score, grad, heard) = batch.ctc_aligned(logits, t_out, c);
            ctc_out = (score, grad);
            for (b, times) in heard.into_iter().enumerate() {
                let Some(times) = times.filter(|_| train && AUDIO_ALIGN_ONLINE && batch.items[b].index >= realign_from) else {
                    continue;
                };
                let own = batch.items[b].t_in / c.stride;
                let segments = WordSegments::from_word_times(&times, own);
                if segments.len() != batch.items[b].segments.len() {
                    continue;
                }
                let speed = batch.speeds.get(b).copied().unwrap_or(1.0);
                aligned.push((batch.items[b].index, times.iter().map(|&(s, e)| (s * speed, e * speed)).collect()));
                let item = batch.items[b].to_mut();
                (item.segments, item.times) = (segments, times);
            }
            let (pooled, n) = if train && batch.chain.is_empty() {
                batch.head_cut_segments(boundary, t_out, c)
            } else {
                (batch.segments(), 0)
            };
            head_cut = n;
            pooled
        });
        batch.feats = feats;
        let (ctc, d_ctc) = ctc_out;
        let logits = out.boundary.to_host(&self.gpu).data;
        let (bce, mut d_logits) = self
            .bce
            .loss_and_grad(&logits, &batch.targets(out.t_out, c.stride, c.delay));
        let count = CountLoss {
            tolerance: BOUNDARY_TOLERANCE,
            weight: BOUNDARY_COUNT_WEIGHT,
        };

        let mut boundaries = BoundaryScore::default();
        let decoder = PeakDecoder {
            delay: c.delay,
            threshold: BOUNDARY_THRESHOLD,
            radius: PEAK_RADIUS,
        };
        for (b, p) in batch.items.iter().enumerate() {
            let own = p.t_in / c.stride;
            let at = b * out.t_out * cols;
            let rows = &logits[at..at + own * cols];
            boundaries.add(&decoder.decide(rows, own), &p.segments);
            let scale = 1.0 / batch.items.len() as f32;
            let err = count.add(rows, cols, own, p.words.len(), scale, &mut d_logits[at..]);
            boundaries.count_err += err.abs();
            boundaries.counted += 1;
        }

        let embeds = out
            .embeddings
            .as_ref()
            .expect("every utterance has words")
            .to_host(&self.gpu)
            .data;
        let mut d_embeds = vec![0.0; embeds.len()];
        let mut own = WindowLosses::default();
        let mut next = WindowLosses::default();
        let mut after = WindowLosses::default();
        let t_text = Instant::now();
        let heard_words = if train {
            self.train_text(batch, &embeds, &mut d_embeds, &mut own)
        } else {
            self.validate_text(batch, &embeds, &mut own, &mut next, &mut after)
        };
        let matched = HeardContrast {
            embeds: &embeds,
            hc,
            words: &heard_words,
        }
        .score(train.then_some(&mut d_embeds));
        let text_s = t_text.elapsed().as_secs_f32();

        let n_embeds = embeds.len() / hc;
        if train {
            let d_logits = GTensor::from_host(
                &self.gpu,
                &Tensor::new(&[logits.len() / cols, cols], d_logits),
            );
            let d_e = GTensor::from_host(&self.gpu, &Tensor::new(&[n_embeds, hc], d_embeds));
            let d_ctc = GTensor::from_host(
                &self.gpu,
                &Tensor::new(&[ctc_logits.len() / c.ctc, c.ctc], d_ctc),
            );
            self.enc.backward(
                &self.gpu,
                &d_logits,
                Some(&d_e),
                Some((&d_ctc, CTC_WEIGHT)),
                &self.cache,
            );
        } else {
            self.enc.discard();
        }
        WindowOut {
            head_cut: (head_cut, batch.items.len()),
            realigned: aligned,
            matched,
            text_s,
            own,
            next,
            after,
            bce,
            boundaries,
            ctc,
        }
    }

    /// The training windows of `batch` packed into sequences of at most
    /// `PACK_WORDS` words (see [`train_pack`](Self::train_pack)), each pack's
    /// gradient weighted by its share of the batch's words. Returns each heard
    /// word with the text encoder's embedding of it, for the contrastive term.
    pub(super) fn train_text(
        &mut self,
        batch: &Batch,
        embeds: &[f32],
        d_embeds: &mut [f32],
        own: &mut WindowLosses,
    ) -> Vec<(usize, Vec<f32>, String)> {
        let total: usize = batch.windows.iter().map(|w| w.words.len()).sum();
        // Each window with the row of `embeds` its audio words start at.
        let mut at = 0;
        let placed: Vec<(&Window, usize)> = batch
            .windows
            .iter()
            .map(|w| {
                at += w.audio;
                (w, at - w.audio)
            })
            .collect();
        let mut heard = Vec::new();
        for (documents, alpha) in [(true, DISTILL_ALPHA), (false, DISTILL_ALPHA_PLAIN)] {
            let class: Vec<(&Window, usize)> = placed.iter().copied().filter(|(w, _)| (w.cont > 0) == documents).collect();
            let mut from = 0;
            while from < class.len() {
                let mut to = from + 1;
                let mut words = class[from].0.words.len();
                while to < class.len() && words + class[to].0.words.len() <= PACK_WORDS {
                    words += class[to].0.words.len();
                    to += 1;
                }
                let weight = words as f32 / total as f32;
                heard.extend(self.train_pack(&class[from..to], weight, alpha, embeds, d_embeds, own));
                from = to;
            }
        }
        heard
    }

    /// `windows` as one sequence, each closed by an `<END>` and its backbone
    /// restarting at the next: the reading teacher once, then the heard
    /// student distilled at `alpha`, whose gradient on each window's audio
    /// rows (from the row of `embeds` given with it) lands in `d_embeds`,
    /// times `weight`.
    pub(super) fn train_pack(
        &mut self,
        windows: &[(&Window, usize)],
        weight: f32,
        alpha: f32,
        embeds: &[f32],
        d_embeds: &mut [f32],
        own: &mut WindowLosses,
    ) -> Vec<(usize, Vec<f32>, String)> {
        let hc = self.enc.cfg.out;
        let end = Utf8Tokenizer::new().end_token() as usize;
        let (mut tokens, mut words, mut mask, mut starts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // (row of the packed sequence, row of `embeds`, the word as written)
        let mut heard = Vec::new();
        for &(w, row) in windows {
            let (t0, w0) = (tokens.len(), words.len());
            if w0 > 0 {
                starts.push(w0);
            }
            tokens.extend_from_slice(&w.tokens);
            words.extend(w.words.iter().map(|r| Range { start: r.start + t0, end: r.end + t0 }));
            tokens.push(end);
            words.push(Range { start: tokens.len() - 1, end: tokens.len() });
            match w.train_mask() {
                Some(m) => mask.extend(m),
                None => mask.extend(std::iter::repeat_n(true, w.decoded())),
            }
            mask.extend([false, false]);
            for j in 0..w.audio {
                let r = w.words[w.prefix + j];
                let word: String = w.tokens[r.start..r.end]
                    .iter()
                    .map(|&c| (c as u8 as char).to_ascii_lowercase())
                    .filter(|c| c.is_alphanumeric() || *c == '\'')
                    .collect();
                heard.push((w0 + w.prefix + j, row + j, word));
            }
        }
        let rows = words.len() - 1;
        mask.truncate(rows);
        let text = self.model.encode_embeds(&self.gpu, &tokens, &words).to_host(&self.gpu).data;
        let mut given = text.clone();
        for &(at, r, _) in &heard {
            given[at * hc..(at + 1) * hc].copy_from_slice(&embeds[r * hc..(r + 1) * hc]);
        }

        if alpha > 0.0 || STATE_DISTILL_BETA > 0.0 {
            if alpha > 0.0 {
                self.model.record_distill();
            }
            if STATE_DISTILL_BETA > 0.0 {
                self.model.record_state();
            }
            self.model.set_doc_starts(&starts);
            self.model.eval_window(
                &self.gpu,
                TextWindow::new(&tokens, &words).mask(Some(&mask)),
            );
            own.teachers.push(self.model.last_word_loss());
            if alpha > 0.0 {
                let targets = self.model.take_distill();
                self.model.apply_distill(targets, alpha);
            }
            if STATE_DISTILL_BETA > 0.0 {
                let target = self.model.take_state();
                self.model.apply_state(target, STATE_DISTILL_BETA);
            }
        }
        let given = GTensor::from_host(&self.gpu, &Tensor::new(&[rows, hc], given));
        let mut d = GTensor::zeros(&self.gpu, &[rows, hc]);
        self.model.set_doc_starts(&starts);
        self.model.train_window(
            &self.gpu,
            TextWindow::new(&tokens, &words)
                .mask(Some(&mask))
                .given(Given::All(&given, Some(&mut d))),
        );
        self.model.end_distill();
        if STATE_DISTILL_BETA > 0.0 {
            self.model.end_state();
            self.state_mse += self.model.last_state_mse();
            self.state_n += 1;
        }
        own.student.push(self.model.last_word_loss());
        let d = d.to_host(&self.gpu).data;
        for &(at, r, _) in &heard {
            for (o, x) in d_embeds[r * hc..(r + 1) * hc].iter_mut().zip(&d[at * hc..(at + 1) * hc]) {
                *o = x * weight;
            }
        }
        if EMBED_ALIGN_WEIGHT > 0.0 {
            let energy = heard
                .iter()
                .map(|&(at, _, _)| text[at * hc..(at + 1) * hc].iter().map(|x| x * x).sum::<f32>())
                .sum::<f32>()
                .max(f32::MIN_POSITIVE);
            let g = EMBED_ALIGN_WEIGHT / energy;
            for &(at, r, _) in &heard {
                for k in 0..hc {
                    let diff = embeds[r * hc + k] - text[at * hc + k];
                    self.embed_mse += diff * diff / energy;
                    d_embeds[r * hc + k] += g * diff;
                }
            }
            self.embed_n += 1;
        }
        heard
            .into_iter()
            .map(|(at, r, word)| (r, text[at * hc..(at + 1) * hc].to_vec(), word))
            .collect()
    }
}
