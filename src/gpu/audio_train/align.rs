//! Modes `ae2a` and `ae2v`: word alignment scored against MFA, and the voice takes aligned.

use super::EVAL_TRAIN_SAMPLE;
use super::batch::Batch;
use super::corpus::Corpus;
use super::mode::E2Mode;
use super::prepared::Prepared;
use super::scores::BoundaryScore;
use crate::audio::ctc::{Ctc, CtcAlphabet, EditDistance};
use crate::audio::frontend::LogMel;
use crate::audio::io::Clip;
use crate::audio::segments::{CountAligner, DurationPrior, ENC_FRAME_S, PeakDecoder, WordSegments};
use crate::audio::voice;
use crate::config::{AUDIO_BATCH, AUDIO_FEATS, AUDIO_SR, AUDIO_TAKE_DIRS, AUDIO_VOICE_DIR};
use crate::gpu::Gpu;
use crate::gpu::audio::AudioEncoder;
use crate::tokenizer_utf8::Utf8Tokenizer;
use rayon::prelude::*;
use std::time::Instant;

/// Takes whose features are computed at once, and utterances per encoder batch.
pub(super) const ALIGN_CHUNK: usize = 1024;

pub(super) const ALIGN_BATCH: usize = 16;

impl E2Mode<'_> {
    /// Mode `ae2a`: how well `<model>.ae2` finds the words against the MFA
    /// alignment, for held-out and training speakers: the boundary head streaming
    /// on its own, the boundary head told how many words were spoken, and the
    /// character head forced onto the transcript. Needs no text model.
    pub fn evaluate_alignment(&self) {
        let model_path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                return;
            }
        };
        let path = format!("{model_path}.ae2");
        let (mut enc, ck) = match AudioEncoder::load(&gpu, &path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Could not load {path}: {e}");
                return;
            }
        };
        println!("{path}: step {}", ck.step);
        let mut corpus = Corpus::load(&Utf8Tokenizer::new(), enc.cfg.stride);
        corpus.stats = ck.stats.clone();
        let cache = corpus.training_cache(&gpu, &enc);
        let c = enc.cfg;
        let aligner = CountAligner {
            delay: c.delay,
            from_col: 0,
            off_peak: 3.0,
        };
        let variants = [
            ("no duration prior", None),
            (
                "duration prior",
                Some(DurationPrior {
                    sigma: 0.5,
                    weight: 1.0,
                    max_frames: 100,
                }),
            ),
        ];
        let train = corpus.train();
        let sample: Vec<&Prepared> = train
            .iter()
            .step_by((train.len() / EVAL_TRAIN_SAMPLE).max(1))
            .copied()
            .collect();
        let peak_decoders: Vec<PeakDecoder> = [(0.3, 1), (0.5, 1), (0.7, 1)]
            .into_iter()
            .map(|(threshold, radius)| PeakDecoder {
                delay: c.delay,
                threshold,
                radius,
            })
            .collect();
        for (name, part) in [("val", corpus.val()), ("train sample", sample)] {
            let mut scores: Vec<AlignScore> = variants.iter().map(|_| AlignScore::default()).collect();
            let mut forced = AlignScore::default();
            let mut earlier = [AlignScore::default(), AlignScore::default()];
            let mut peak_scores: Vec<BoundaryScore> = peak_decoders
                .iter()
                .map(|_| BoundaryScore::default())
                .collect();
            for chunk in part.chunks(AUDIO_BATCH) {
                let batch = Batch::new(chunk.to_vec(), &corpus.stats, None);
                let none = vec![WordSegments::default(); chunk.len()];
                let out = enc.forward(&gpu, &batch.feats, chunk.len(), batch.t_in, &none, &cache);
                let logits = out.boundary.to_host(&gpu).data;
                let chars = out.ctc.to_host(&gpu).data;
                enc.discard();
                let cols = c.delay + 1;
                let per_frame = c.ctc / CtcAlphabet::SIZE;
                for (b, p) in chunk.iter().enumerate() {
                    let own = p.t_in / c.stride;
                    let rows = &logits[b * out.t_out * cols..(b * out.t_out + own) * cols];
                    let lens: Vec<usize> = p.words.iter().map(|r| r.end - r.start).collect();
                    for (score, (_, prior)) in scores.iter_mut().zip(&variants) {
                        let ends = match prior {
                            Some(prior) => aligner.align_words(rows, own, &lens, *prior),
                            None => aligner
                                .align(&aligner.peaks(&aligner.end_scores(rows, own)), lens.len()),
                        };
                        score.add(ends.as_deref(), &p.segments);
                    }
                    let steps = &chars[b * out.t_out * c.ctc..(b * out.t_out + own) * c.ctc];
                    let ends = Ctc {
                        vocab: CtcAlphabet::SIZE,
                    }
                    .align(steps, &p.chars)
                    .map(|last| {
                        CtcAlphabet::word_ends(&p.chars)
                            .iter()
                            .map(|&k| last[k] / per_frame)
                            .collect::<Vec<usize>>()
                    });
                    forced.add(ends.as_deref(), &p.segments);
                    for (k, score) in earlier.iter_mut().enumerate() {
                        let moved = ends.as_ref().map(|e| e.iter().map(|&f| f.saturating_sub(k + 1)).collect::<Vec<_>>());
                        score.add(moved.as_deref(), &p.segments);
                    }
                    for (score, dec) in peak_scores.iter_mut().zip(&peak_decoders) {
                        score.add(&dec.decide(rows, own), &p.segments);
                    }
                }
            }
            println!("{name} ({} utterances):", part.len());
            for (score, dec) in peak_scores.iter().zip(&peak_decoders) {
                println!(
                    "  peak decoder p > {:.2}, radius {}: {}",
                    dec.threshold,
                    dec.radius,
                    score.summary()
                );
            }
            for (score, (variant, ..)) in scores.iter().zip(&variants) {
                println!("  count-constrained, {variant}: {}", score.summary());
            }
            println!("  CTC forced alignment: {}", forced.summary());
            for (k, score) in earlier.iter().enumerate() {
                println!("  CTC forced alignment, {} frame(s) earlier: {}", k + 1, score.summary());
            }
        }
    }

    /// Mode `ae2v`: word ends for the recorded takes (`AUDIO_VOICE_DIR` and
    /// `AUDIO_TAKE_DIRS`) by CTC forced alignment of what was said, written to each
    /// speaker's `alignment.jsonl`. `path` is an audio encoder checkpoint
    /// (`<model>.ae2`, or the file itself). Takes already aligned keep their
    /// alignment unless `AE2V_ALL` is set.
    pub fn align_voice(&self) {
        let path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                return;
            }
        };
        let path = if std::path::Path::new(path).is_file() {
            path.to_string()
        } else {
            format!("{path}.ae2")
        };
        let (mut enc, ck) = match AudioEncoder::load(&gpu, &path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Could not load {path}: {e}");
                return;
            }
        };
        println!("{path}: step {}", ck.step);
        for &dir in std::iter::once(&AUDIO_VOICE_DIR).chain(AUDIO_TAKE_DIRS) {
            let mut takes = match voice::VoiceDir::new(dir).load() {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{dir}: {e}");
                    continue;
                }
            };
            println!("{dir}: {} takes", takes.len());
            let c = enc.cfg;
            let per_frame = c.ctc / CtcAlphabet::SIZE;
            let ctc = Ctc {
                vocab: CtcAlphabet::SIZE,
            };
            let (mut aligned, mut errors, mut chars) = (0, 0, 0);
            let t0 = Instant::now();
            let all = std::env::var_os("AE2V_ALL").is_some();
            let mut todo: Vec<&mut voice::Take> = takes.iter_mut().filter(|t| all || t.ends.is_none()).collect();
            println!("  {} to align", todo.len());
            for chunk in todo.chunks_mut(ALIGN_CHUNK) {
                let loaded: Vec<Option<(Vec<u32>, Vec<f32>, f32)>> = chunk
                    .par_iter()
                    .map(|t| {
                        let target = CtcAlphabet::encode(&t.spoken)?;
                        let clip = Clip::read_at(&t.audio, AUDIO_SR).ok()?;
                        let mut feats = LogMel::new().utterance(&clip.samples);
                        ck.stats.apply(&mut feats);
                        (c.stem().frames(feats.len() / AUDIO_FEATS) > 0).then(|| (target, feats, clip.seconds()))
                    })
                    .collect();
                let mut order: Vec<usize> = (0..chunk.len()).filter(|&i| loaded[i].is_some()).collect();
                order.sort_by_key(|&i| loaded[i].as_ref().unwrap().1.len());
                for group in order.chunks(ALIGN_BATCH) {
                    let t_in = group.iter().map(|&i| loaded[i].as_ref().unwrap().1.len() / AUDIO_FEATS).max().unwrap();
                    let t_out = c.stem().frames(t_in);
                    let mut feats = vec![0.0; group.len() * t_in * AUDIO_FEATS];
                    for (b, &i) in group.iter().enumerate() {
                        let f = &loaded[i].as_ref().unwrap().1;
                        feats[b * t_in * AUDIO_FEATS..][..f.len()].copy_from_slice(f);
                    }
                    let cache = enc.training_cache(&gpu, group.len() * t_out, t_out, 0);
                    let none = vec![WordSegments::default(); group.len()];
                    let out = enc.forward(&gpu, &feats, group.len(), t_in, &none, &cache);
                    let steps = out.ctc.to_host(&gpu).data;
                    enc.discard();
                    for (b, &i) in group.iter().enumerate() {
                        let (target, f, seconds) = loaded[i].as_ref().unwrap();
                        let own = f.len() / AUDIO_FEATS / c.stride;
                        let rows = &steps[b * t_out * c.ctc..(b * t_out + own) * c.ctc];
                        errors += ctc.greedy(rows).edit_distance(target);
                        chars += target.len();
                        // A take the encoder cannot align keeps the alignment it had.
                        let Some(last) = ctc.align(rows, target) else {
                            continue;
                        };
                        // A word ends with its encoder frame.
                        chunk[i].ends = Some(
                            CtcAlphabet::word_ends(target)
                                .iter()
                                .map(|&k| ((last[k] / per_frame + 1) as f32 * ENC_FRAME_S).min(*seconds))
                                .collect(),
                        );
                        aligned += 1;
                    }
                }
                print!("\r  {aligned} aligned ({:.0?})", t0.elapsed());
                std::io::Write::flush(&mut std::io::stdout()).ok();
            }
            println!();
            match voice::VoiceDir::new(dir).save_alignments(&takes) {
                Ok(()) => println!(
                    "aligned {aligned} of {} takes; the character head hears them at CER {:.1}%",
                    takes.len(),
                    100.0 * errors as f32 / chars.max(1) as f32
                ),
                Err(e) => eprintln!("writing the alignments failed: {e}"),
            }
        }
    }
}

/// Distance of aligned word ends from the labelled ones, in encoder frames.
#[derive(Default)]
pub(super) struct AlignScore {
    /// Words off by 0, 1, 2, 3..=5 and more than 5 frames.
    pub(super) buckets: [usize; 5],
    pub(super) abs: usize,
    pub(super) signed: i64,
    pub(super) words: usize,
    pub(super) failed: usize,
}

impl AlignScore {
    pub(super) fn add(&mut self, ends: Option<&[usize]>, segs: &WordSegments) {
        let Some(ends) = ends else {
            self.failed += 1;
            return;
        };
        for (&e, s) in ends.iter().zip(&segs.0) {
            let d = e.abs_diff(s.last());
            self.buckets[match d {
                0..=2 => d,
                3..=5 => 3,
                _ => 4,
            }] += 1;
            self.abs += d;
            self.signed += e as i64 - s.last() as i64;
            self.words += 1;
        }
    }

    pub(super) fn summary(&self) -> String {
        let w = self.words.max(1) as f32;
        let pct = |n: usize| 100.0 * n as f32 / w;
        let within1 = self.buckets[0] + self.buckets[1];
        format!(
            "exact {:.1}% ±1 {:.1}% ±2 {:.1}% ±3-5 {:.1}% >5 {:.1}% | mean |err| {:.2} frames ({:.0} ms), bias {:+.2} | failed {}",
            pct(self.buckets[0]),
            pct(within1),
            pct(within1 + self.buckets[2]),
            pct(self.buckets[3]),
            pct(self.buckets[4]),
            self.abs as f32 / w,
            1000.0 * ENC_FRAME_S * self.abs as f32 / w,
            self.signed as f32 / w,
            self.failed
        )
    }
}
