//! Training batches: the epoch order they are drawn in, and the CTC and segment targets of one.

use super::prepared::Prepared;
use super::scores::CtcScore;
use super::window::Window;
use crate::audio::augment::Augment;
use crate::audio::ctc::{Ctc, CtcAlphabet, EditDistance};
use crate::audio::frontend::FeatureStats;
use crate::audio::segments::{
    BoundaryTargets, CountAligner, DurationPrior, ENC_FRAME_S, Segment, WordSegments,
};
use crate::config::{
    AUDIO_FEATS, AUDIO_HEAD_CUT_P, AUDIO_HOP, AUDIO_REALIGN_MAX_CER, AUDIO_SR, BOUNDARY_TOLERANCE,
};
use crate::gpu::audio::AudioCfg;
use rand::random_range;
use rand::seq::SliceRandom;
use rayon::prelude::*;

/// The training items in a fresh random order every epoch.
pub(super) struct Epochs {
    /// The items in the order they lie on disk.
    pub(super) items: Vec<usize>,
    pub(super) order: Vec<usize>,
    pub(super) cursor: usize,
    /// Each epoch shuffles runs of this many consecutive items, not single
    /// ones: on a spinning disk, neighbouring takes are read without a seek.
    pub(super) block: usize,
}

impl Epochs {
    pub(super) fn new(order: Vec<usize>) -> Self {
        Self::blocked(order, 1)
    }

    pub(super) fn blocked(items: Vec<usize>, block: usize) -> Self {
        let cursor = items.len();
        Self {
            order: items.clone(),
            items,
            cursor,
            block: block.max(1),
        }
    }

    /// The next `n` items, fewer at the end of an epoch.
    pub(super) fn next_batch(&mut self, n: usize) -> Vec<usize> {
        if self.order.is_empty() {
            return Vec::new();
        }
        if self.cursor >= self.order.len() {
            if self.block == 1 {
                self.order.shuffle(&mut rand::rng());
            } else {
                let mut runs: Vec<&[usize]> = self.items.chunks(self.block).collect();
                runs.shuffle(&mut rand::rng());
                self.order = runs.concat();
            }
            self.cursor = 0;
        }
        let end = (self.cursor + n).min(self.order.len());
        let out = self.order[self.cursor..end].to_vec();
        self.cursor = end;
        out
    }
}

/// Utterances padded to one length, as the encoder takes them.
pub(super) struct Batch<'a> {
    /// The items as heard: a speed-perturbed or realigned one is a copy.
    pub(super) items: Vec<std::borrow::Cow<'a, Prepared>>,
    /// The speed each item was played at; empty when every one was as recorded.
    pub(super) speeds: Vec<f32>,
    /// The text model's window around each of `items`; empty where only the
    /// audio is used.
    pub(super) windows: Vec<Window>,
    pub(super) feats: Vec<f32>,
    pub(super) t_in: usize,
    /// For a chained batch, the encoder frame each utterance starts at in its
    /// single row; empty when every utterance is a row of its own.
    pub(super) chain: Vec<usize>,
}

impl<'a> Batch<'a> {
    /// [`ctc`](Self::ctc), and for each item the character head heard well enough
    /// (`AUDIO_REALIGN_MAX_CER`) its words' `(start, end)` in seconds as heard,
    /// forced-aligned on the same logits.
    pub(super) fn ctc_aligned(
        &self,
        logits: &[f32],
        t_out: usize,
        c: AudioCfg,
    ) -> (CtcScore, Vec<f32>, Vec<Option<Vec<(f32, f32)>>>) {
        let ctc = Ctc {
            vocab: CtcAlphabet::SIZE,
        };
        let per_frame = c.ctc / CtcAlphabet::SIZE;
        let scale = 1.0 / self.items.len() as f32;
        let per_item: Vec<(CtcScore, Option<Vec<f32>>, Option<Vec<(f32, f32)>>)> = self
            .items
            .par_iter()
            .enumerate()
            .map(|(b, p)| {
                let (first, own) = self.frames(b, t_out, c.stride);
                let rows = &logits[first * c.ctc..(first + own) * c.ctc];
                let heard = ctc.greedy(rows);
                let mut score = CtcScore {
                    errors: heard.edit_distance(&p.chars),
                    chars: p.chars.len(),
                    ..Default::default()
                };
                let heard_well = (score.errors as f32) <= AUDIO_REALIGN_MAX_CER * score.chars as f32;
                let times = heard_well
                    .then(|| ctc.align(rows, &p.chars))
                    .flatten()
                    .map(|last| {
                        let seconds = (p.t_in * AUDIO_HOP) as f32 / AUDIO_SR as f32;
                        let mut start = 0.0;
                        CtcAlphabet::word_ends(&p.chars)
                            .iter()
                            .map(|&k| {
                                let end = ((last[k] / per_frame + 1) as f32 * ENC_FRAME_S).min(seconds);
                                let word = (start, end);
                                start = end;
                                word
                            })
                            .collect()
                    });
                match ctc.loss_and_grad(rows, &p.chars) {
                    Some((loss, grad)) => {
                        score.loss = loss;
                        score.loss_chars = p.chars.len();
                        let g = scale / p.chars.len() as f32;
                        (score, Some(grad.into_iter().map(|x| x * g).collect()), times)
                    }
                    None => {
                        score.skipped = 1;
                        (score, None, times)
                    }
                }
            })
            .collect();
        let mut total = CtcScore::default();
        let mut grad = vec![0.0; logits.len()];
        let mut aligned = Vec::with_capacity(per_item.len());
        for (b, (score, g, times)) in per_item.into_iter().enumerate() {
            aligned.push(times);
            total.merge(&score);
            if let Some(g) = g {
                let at = self.frames(b, t_out, c.stride).0 * c.ctc;
                grad[at..at + g.len()].copy_from_slice(&g);
            }
        }
        (total, grad, aligned)
    }

    /// CTC over each utterance's own frames of `logits` (`[batch · t_out, ctc]`):
    /// the score, and the gradient averaged over utterances and characters.
    pub(super) fn ctc(&self, logits: &[f32], t_out: usize, c: AudioCfg) -> (CtcScore, Vec<f32>) {
        let (score, grad, _) = self.ctc_aligned(logits, t_out, c);
        (score, grad)
    }

    /// This batch's word segments with each item, at chance `AUDIO_HEAD_CUT_P`, cut
    /// where the boundary head (`boundary`, `[rows, t_out, delay + 1]`) puts its
    /// words given their count; and how many items were cut so.
    pub(super) fn head_cut_segments(
        &self,
        boundary: &[f32],
        t_out: usize,
        c: AudioCfg,
    ) -> (Vec<WordSegments>, usize) {
        let mut pooled = self.segments();
        if AUDIO_HEAD_CUT_P <= 0.0 {
            return (pooled, 0);
        }
        let cols = c.delay + 1;
        let aligner = CountAligner {
            delay: c.delay,
            from_col: 0,
            off_peak: 3.0,
        };
        let prior = DurationPrior {
            sigma: 0.5,
            weight: 1.0,
            max_frames: 100,
        };
        let chosen: Vec<bool> = self.items.iter().map(|_| random_range(0.0..1.0) < AUDIO_HEAD_CUT_P).collect();
        let cut: Vec<Option<WordSegments>> = self
            .items
            .par_iter()
            .zip(&chosen)
            .enumerate()
            .map(|(b, (p, &chosen))| {
                if !chosen {
                    return None;
                }
                let own = p.t_in / c.stride;
                let rows = &boundary[b * t_out * cols..(b * t_out + own) * cols];
                let lens: Vec<usize> = p.words.iter().map(|r| r.end - r.start).collect();
                let ends = aligner.align_words(rows, own, &lens, prior)?;
                let seconds = (p.t_in * AUDIO_HOP) as f32 / AUDIO_SR as f32;
                let mut start = 0.0;
                let times: Vec<(f32, f32)> = ends
                    .iter()
                    .map(|&e| {
                        let w = (start, ((e + 1) as f32 * ENC_FRAME_S).min(seconds));
                        start = w.1;
                        w
                    })
                    .collect();
                let segments = WordSegments::from_word_times(&times, own);
                (segments.len() == p.segments.len()).then_some(segments)
            })
            .collect();
        let mut n = 0;
        for (b, s) in cut.into_iter().enumerate() {
            if let Some(s) = s {
                pooled[b] = s;
                n += 1;
            }
        }
        (pooled, n)
    }

    /// `items` heard as they are, or under `augment` each at a speed of its own,
    /// with the word times `times` gives for an item in place of its own.
    pub(super) fn load(
        items: Vec<&'a Prepared>,
        stats: &FeatureStats,
        augment: Option<&Augment>,
        times: &(dyn Fn(usize) -> Option<Vec<(f32, f32)>> + Sync),
    ) -> (Vec<std::borrow::Cow<'a, Prepared>>, Vec<Vec<f32>>, Vec<f32>) {
        let speeds: Vec<f32> = items.iter().map(|_| augment.map_or(1.0, Augment::draw_speed)).collect();
        let loaded: Vec<(Vec<f32>, Prepared, bool)> = items
            .par_iter()
            .zip(&speeds)
            .map(|(p, &speed)| {
                let t = times(p.index);
                let (f, item) = p.features_at(stats, augment, speed, t.as_deref());
                (f, item, t.is_some())
            })
            .collect();
        let (items, feats) = loaded
            .into_iter()
            .zip(items)
            .zip(&speeds)
            .map(|(((f, changed, realigned), p), &speed)| {
                let item = if speed == 1.0 && !realigned {
                    std::borrow::Cow::Borrowed(p)
                } else {
                    std::borrow::Cow::Owned(changed)
                };
                (item, f)
            })
            .unzip();
        (items, feats, speeds)
    }

    pub(super) fn new(items: Vec<&'a Prepared>, stats: &FeatureStats, augment: Option<&Augment>) -> Self {
        Self::with_times(items, stats, augment, &|_| None)
    }

    /// [`new`](Self::new) with refreshed word times (see [`Batch::load`]).
    pub(super) fn with_times(
        items: Vec<&'a Prepared>,
        stats: &FeatureStats,
        augment: Option<&Augment>,
        times: &(dyn Fn(usize) -> Option<Vec<(f32, f32)>> + Sync),
    ) -> Self {
        let (items, loaded, speeds) = Self::load(items, stats, augment, times);
        let t_in = items.iter().map(|p| p.t_in).max().unwrap_or(0);
        let mut feats = vec![0.0; items.len() * t_in * AUDIO_FEATS];
        for (b, f) in loaded.iter().enumerate() {
            let at = b * t_in * AUDIO_FEATS;
            feats[at..at + f.len()].copy_from_slice(f);
        }
        Self {
            items,
            speeds,
            windows: Vec::new(),
            feats,
            t_in,
            chain: Vec::new(),
        }
    }

    /// `items` one after another as a single recording, so the encoder runs
    /// one state through all of them from a fresh start. Each keeps whole
    /// encoder frames of its own: `stride` feature frames each.
    pub(super) fn chained(
        items: Vec<&'a Prepared>,
        stats: &FeatureStats,
        augment: Option<&Augment>,
        stride: usize,
    ) -> Self {
        let (items, loaded, speeds) = Self::load(items, stats, augment, &|_| None);
        let (mut feats, mut chain, mut frames) = (Vec::new(), Vec::new(), 0);
        for (p, f) in items.iter().zip(&loaded) {
            let own = p.t_in / stride;
            chain.push(frames);
            feats.extend_from_slice(&f[..own * stride * AUDIO_FEATS]);
            frames += own;
        }
        Self {
            items,
            speeds,
            windows: Vec::new(),
            feats,
            t_in: frames * stride,
            chain,
        }
    }

    /// Rows the encoder runs.
    pub(super) fn rows(&self) -> usize {
        if self.chain.is_empty() { self.items.len() } else { 1 }
    }

    /// Utterance `b`'s first encoder frame among the batch's `rows · t_out`,
    /// and how many frames are its own.
    pub(super) fn frames(&self, b: usize, t_out: usize, stride: usize) -> (usize, usize) {
        let own = self.items[b].t_in / stride;
        match self.chain.get(b) {
            Some(&start) => (start, own),
            None => (b * t_out, own),
        }
    }

    pub(super) fn segments(&self) -> Vec<WordSegments> {
        if self.chain.is_empty() {
            return self.items.iter().map(|p| p.segments.clone()).collect();
        }
        let shifted = self.items.iter().zip(&self.chain).flat_map(|(p, &start)| {
            p.segments.0.iter().map(move |s| Segment {
                start: s.start + start,
                end: s.end + start,
            })
        });
        vec![WordSegments(shifted.collect())]
    }

    /// Boundary targets at the padded length, with no weight past each
    /// utterance's own end.
    pub(super) fn targets(&self, t_out: usize, stride: usize, delay: usize) -> BoundaryTargets {
        if !self.chain.is_empty() {
            return BoundaryTargets::new(&self.segments()[0], t_out, delay, BOUNDARY_TOLERANCE);
        }
        BoundaryTargets::concat(self.items.iter().map(|p| {
            let mut bt = BoundaryTargets::new(&p.segments, t_out, delay, BOUNDARY_TOLERANCE);
            bt.weights[(p.t_in / stride) * (delay + 1)..].fill(0.0);
            bt
        }))
    }

    pub(super) fn seconds(&self) -> f64 {
        self.items.iter().map(|p| p.seconds()).sum()
    }
}
