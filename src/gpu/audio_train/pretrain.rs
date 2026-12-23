//! The audio stage of text pretraining: windows in which some words are heard instead of read.

use super::batch::Batch;
use super::corpus::{Corpus, DocSource};
use super::prepared::Prepared;
use super::scores::CtcScore;
use super::text::Written;
use super::window::Document;
use crate::audio::augment::AugmentCfg;
use crate::audio::segments::Bce;
use crate::config::{
    AUDIO_PRETRAIN_DISTILL, AUDIO_PRETRAIN_EVAL_EVERY, AUDIO_PRETRAIN_EVERY, AUDIO_PRETRAIN_HEARD,
    AUDIO_PRETRAIN_LR, AUDIO_PRETRAIN_START, AUDIO_PRETRAIN_TTS_P, AUDIO_PRETRAIN_VOICE_P,
    AUDIO_PRETRAIN_WORDS, AUDIO_SR, BOUNDARY_POS_WEIGHT, CTC_WEIGHT,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::TrainingCache;
use crate::gpu::audio::{AudioCheckpoint, AudioEncoder};
use crate::gpu::hierarchical::{Given, Hierarchical, Window as TextWindow};
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;
use crate::tokenizer_utf8::Utf8Tokenizer;
use rand::random_range;
use rand::seq::SliceRandom;
use std::range::Range;

/// The audio stage (mode `hga`), once text pretraining is through: every
/// `AUDIO_PRETRAIN_EVERY` text windows the pretraining loop runs one more, a run of consecutive LibriSpeech utterances read as
/// a document of written text in which `AUDIO_PRETRAIN_HEARD` of them are heard
/// instead of read — their backbone rows come from the audio encoder. Backbone,
/// decoder and text encoder accumulate into the same step as the text windows;
/// `AUDIO_PRETRAIN_VOICE_P` of the windows are instead one of the pretraining
/// documents the voice takes were read out of, with those takes heard where
/// their sentences stand.
pub struct AudioPretrain {
    enc: AudioEncoder,
    ck: AudioCheckpoint,
    corpus: Corpus,
    train: Vec<usize>,
    voice: DocSource,
    tts: DocSource,
    /// Fixed windows nothing trains on: held-out LibriSpeech speakers, the
    /// held-out voice sessions, held-out TTS questions.
    val: Vec<(&'static str, Vec<(Vec<usize>, Document)>)>,
    cache: TrainingCache,
    bce: Bce,
    adam: AdamCfg,
    save_path: String,
    loss: f32,
    read_loss: f32,
    windows: usize,
    voice_windows: usize,
    tts_windows: usize,
    ctc: CtcScore,
}

impl AudioPretrain {
    /// The encoder at `<model>.ae2`, or a fresh copy of `AUDIO_PRETRAIN_START`
    /// saved there; `None` (with a note) when there is neither or audio is off.
    pub fn open(gpu: &Gpu, model_path: &str, model_hc: usize) -> Option<Self> {
        if AUDIO_PRETRAIN_EVERY == 0 {
            return None;
        }
        let save_path = format!("{model_path}.ae2");
        let from = if std::path::Path::new(&save_path).is_file() {
            save_path.clone()
        } else {
            AUDIO_PRETRAIN_START.to_string()
        };
        let (enc, ck) = match AudioEncoder::load(gpu, &from) {
            Ok(v) => v,
            Err(e) => {
                println!("audio windows off: no encoder at {from} ({e})");
                return None;
            }
        };
        if enc.cfg.out != model_hc {
            println!("audio windows off: {from} was trained against another text model width");
            return None;
        }
        let mut corpus = Corpus::load(&Utf8Tokenizer::new(), enc.cfg.stride);
        corpus.stats = ck.stats.clone();
        let train: Vec<usize> = corpus.train().iter().map(|p| p.index).collect();
        let voice = DocSource::new(&corpus, corpus.voice(false).iter().map(|p| p.index));
        let tts = DocSource::new(
            &corpus,
            corpus
                .tts()
                .iter()
                .filter(|p| !p.tts_held_out())
                .map(|p| p.index),
        );
        let cache = Self::cache(gpu, &enc, &corpus);
        println!(
            "audio windows: every {AUDIO_PRETRAIN_EVERY} text windows, {} utterances to draw from, encoder {from} (step {})",
            train.len(),
            ck.step
        );
        println!("  {:.0}% of them voice: {}", AUDIO_PRETRAIN_VOICE_P * 100.0, voice.summary(&corpus));
        println!("  {:.0}% of them TTS questions: {}", AUDIO_PRETRAIN_TTS_P * 100.0, tts.summary(&corpus));
        let mut a = Self {
            enc,
            ck,
            corpus,
            train,
            voice,
            tts,
            val: Vec::new(),
            cache,
            bce: Bce {
                pos_weight: BOUNDARY_POS_WEIGHT,
            },
            adam: AdamCfg::new(AUDIO_PRETRAIN_LR, 0.0),
            save_path,
            loss: 0.0,
            read_loss: 0.0,
            windows: 0,
            voice_windows: 0,
            tts_windows: 0,
            ctc: CtcScore::default(),
        };
        a.val = a.val_windows();
        println!(
            "  held-out windows: {}",
            a.val.iter().map(|(n, w)| format!("{} {n}", w.len())).collect::<Vec<_>>().join(", ")
        );
        Some(a)
    }

    pub(super) fn cache(gpu: &Gpu, enc: &AudioEncoder, corpus: &Corpus) -> TrainingCache {
        let c = enc.cfg;
        let t_out = corpus.items.iter().map(|p| p.t_in / c.stride).max().unwrap_or(1);
        let words = corpus.items.iter().map(|p| p.segments.len()).max().unwrap_or(1);
        let t_out = AugmentCfg::speech(AUDIO_SR).slowed(t_out);
        // A window's heard utterances run as one row.
        let n = AUDIO_PRETRAIN_HEARD.max(corpus.voice_docs.iter().map(|d| d.takes.len()).max().unwrap_or(0));
        enc.training_cache(gpu, t_out * n, t_out * n, words * n)
    }

    /// Whether text window number `n` (counted from 1) is followed by an audio window.
    pub fn due(n: usize) -> bool {
        AUDIO_PRETRAIN_EVERY > 0 && n % AUDIO_PRETRAIN_EVERY == 0
    }

    /// Consecutive utterances from a random one, up to `AUDIO_PRETRAIN_WORDS`.
    pub(super) fn draw_run(&self) -> Vec<usize> {
        self.run_from(self.train[random_range(0..self.train.len())])
    }

    /// Consecutive utterances from `start`, up to `AUDIO_PRETRAIN_WORDS`.
    pub(super) fn run_from(&self, start: usize) -> Vec<usize> {
        let mut run = vec![start];
        let mut words = self.corpus.items[run[0]].written_words.len();
        while let Some(next) = self.corpus.next.get(*run.last().unwrap()).copied().flatten() {
            words += self.corpus.items[next].written_words.len();
            if words > AUDIO_PRETRAIN_WORDS {
                break;
            }
            run.push(next);
        }
        run
    }

    /// A LibriSpeech run as a document: the items it hears, in order, and the
    /// document.
    pub(super) fn librispeech_window(&self) -> Option<(Vec<usize>, Document)> {
        let run = self.draw_run();
        if run.len() < 2 {
            return None;
        }
        let mut heard: Vec<usize> = (0..run.len()).collect();
        heard.shuffle(&mut rand::rng());
        heard.truncate(AUDIO_PRETRAIN_HEARD.min(run.len() - 1));
        heard.sort();
        let items: Vec<&Prepared> = run.iter().map(|&i| &self.corpus.items[i]).collect();
        let doc = Document::new(&items, &heard)?;
        Some((heard.iter().map(|&k| run[k]).collect(), doc))
    }

    /// A random document of `src` cut to `AUDIO_PRETRAIN_WORDS` words around
    /// one of its training takes, every training take inside the cut heard.
    pub(super) fn voice_window(&self, src: &DocSource) -> Option<(Vec<usize>, Document)> {
        let d = src.docs[random_range(0..src.docs.len())];
        let n = self.corpus.voice_docs[d].takes.iter().filter(|(i, _)| src.train.contains(i)).count();
        self.cut(d, &src.train, random_range(0..n), random_range(0.0..=1.0))
    }

    /// Voice document `d` cut to `AUDIO_PRETRAIN_WORDS` words around its
    /// `anchor`-th take from `takes`, `place` (0 to 1) of the room left over
    /// before the take; every take from `takes` inside the cut heard.
    pub(super) fn cut(
        &self,
        d: usize,
        takes: &std::collections::HashSet<usize>,
        anchor: usize,
        place: f32,
    ) -> Option<(Vec<usize>, Document)> {
        let doc = &self.corpus.voice_docs[d];
        let takes: Vec<&(usize, Range<usize>)> = doc.takes.iter().filter(|(i, _)| takes.contains(i)).collect();
        let anchor = takes.get(anchor)?.1;
        let bytes: Vec<u16> = doc.text.bytes().map(u16::from).collect();
        let words = Written(&bytes).words();
        let first = words.iter().position(|w| w.end > anchor.start)?;
        let last = words.iter().rposition(|w| w.start < anchor.end)?;
        let budget = AUDIO_PRETRAIN_WORDS;
        let lo = if words.len() <= budget {
            0
        } else {
            let slack = budget.saturating_sub(last + 1 - first).min(first);
            let lo = first - (place * slack as f32).round() as usize;
            lo.min(words.len() - budget)
        };
        let hi = (lo + budget).min(words.len());
        let span = words[lo].start..words[hi - 1].end;
        let mut inside: Vec<(usize, Range<usize>)> = Vec::new();
        for &&(i, r) in &takes {
            let after_last = inside.last().is_none_or(|(_, l)| r.start >= l.end);
            if r.start >= span.start && r.end <= span.end && after_last {
                inside.push((i, r));
            }
        }
        let pieces: Vec<(&Prepared, Range<usize>)> =
            inside.iter().map(|&(i, r)| (&self.corpus.items[i], r)).collect();
        let doc = Document::voice(&doc.text, span, &pieces)?;
        Some((inside.iter().map(|&(i, _)| i).collect(), doc))
    }

    /// One audio window into `model`'s accumulating step, and a step of the
    /// encoder.
    pub fn window(&mut self, gpu: &Gpu, model: &mut Hierarchical) {
        if self.adam.t % AUDIO_PRETRAIN_EVAL_EVERY as u64 == 0 {
            println!("{}", self.evaluate(gpu, model));
        }
        let r = random_range(0.0..1.0);
        let voice = !self.voice.docs.is_empty() && r < AUDIO_PRETRAIN_VOICE_P;
        let tts = !voice && !self.tts.docs.is_empty() && r < AUDIO_PRETRAIN_VOICE_P + AUDIO_PRETRAIN_TTS_P;
        let drawn = if voice {
            self.voice_window(&self.voice)
        } else if tts {
            self.voice_window(&self.tts)
        } else {
            self.librispeech_window()
        };
        let Some((heard, doc)) = drawn.filter(|(heard, _)| !heard.is_empty()) else {
            return;
        };
        let c = self.enc.cfg;
        let hc = c.out;
        let heard_items: Vec<&Prepared> = heard.iter().map(|&i| &self.corpus.items[i]).collect();
        let augment = self.corpus.augment.as_ref();
        let batch = Batch::chained(heard_items, &self.corpus.stats, augment, c.stride);
        let out = self.enc.forward(
            gpu,
            &batch.feats,
            batch.rows(),
            batch.t_in,
            &batch.segments(),
            &self.cache,
        );
        let logits = out.boundary.to_host(gpu).data;
        let (_, d_logits) = self
            .bce
            .loss_and_grad(&logits, &batch.targets(out.t_out, c.stride, c.delay));
        let ctc_logits = out.ctc.to_host(gpu).data;
        let (ctc, d_ctc) = batch.ctc(&ctc_logits, out.t_out, c);
        let embeds = out
            .embeddings
            .as_ref()
            .expect("every utterance has words")
            .to_host(gpu)
            .data;

        let dw = doc.words.len() - 1;
        let (rows, from): (Vec<usize>, Vec<usize>) =
            doc.heard.iter().copied().filter(|&(r, _)| r < dw).unzip();
        let given: Vec<f32> = from
            .iter()
            .flat_map(|&e| embeds[e * hc..(e + 1) * hc].iter().copied())
            .collect();
        let given = GTensor::from_host(gpu, &Tensor::new(&[rows.len(), hc], given));
        let mut d = GTensor::zeros(gpu, &[rows.len(), hc]);

        let carried = model.stash_carried(gpu);
        if AUDIO_PRETRAIN_DISTILL > 0.0 {
            model.record_distill();
        }
        model.set_continues(false);
        model.set_doc_starts(&[]);
        model.eval_window(gpu, TextWindow::new(&doc.tokens, &doc.words));
        self.read_loss += model.last_word_loss();
        if AUDIO_PRETRAIN_DISTILL > 0.0 {
            let targets = model.take_distill();
            model.apply_distill(targets, AUDIO_PRETRAIN_DISTILL);
        }
        model.set_continues(false);
        model.set_doc_starts(&[]);
        let _ = model.train_window(
            gpu,
            TextWindow::new(&doc.tokens, &doc.words).given(Given::Rows {
                embeds: &given,
                rows: &rows,
                d: Some(&mut d),
            }),
        );
        model.end_distill();
        model.restore_carried(carried);
        self.loss += model.last_word_loss();
        self.windows += 1;
        self.voice_windows += voice as usize;
        self.tts_windows += tts as usize;
        if self.adam.t == 0 {
            println!(
                "  first audio window: {} words, {} of them heard, word loss {:.3}",
                doc.words.len(),
                rows.len(),
                model.last_word_loss()
            );
        }
        self.ctc.merge(&ctc);

        let d = d.to_host(gpu).data;
        let mut d_e = vec![0.0; embeds.len()];
        for (i, &e) in from.iter().enumerate() {
            d_e[e * hc..(e + 1) * hc].copy_from_slice(&d[i * hc..(i + 1) * hc]);
        }
        let cols = c.delay + 1;
        self.enc.backward(
            gpu,
            &GTensor::from_host(gpu, &Tensor::new(&[logits.len() / cols, cols], d_logits)),
            Some(&GTensor::from_host(gpu, &Tensor::new(&[embeds.len() / hc, hc], d_e))),
            Some((
                &GTensor::from_host(gpu, &Tensor::new(&[ctc_logits.len() / c.ctc, c.ctc], d_ctc)),
                CTC_WEIGHT,
            )),
            &self.cache,
        );
        self.adam.t += 1;
        self.enc.step(gpu, &self.adam);
        self.ck.step += 1;
        self.ck.seconds += batch.seconds();
    }

    /// The held-out windows: from every `k`-th validation utterance a run with
    /// its second, fourth and sixth utterance heard; every held-out voice and
    /// TTS document around its first take.
    pub(super) fn val_windows(&self) -> Vec<(&'static str, Vec<(Vec<usize>, Document)>)> {
        const PER_SOURCE: usize = 32;
        let val = self.corpus.val();
        let step = (val.len() / PER_SOURCE).max(1);
        let libri = val
            .iter()
            .step_by(step)
            .filter_map(|p| {
                let run = self.run_from(p.index);
                let heard: Vec<usize> = (1..run.len()).step_by(2).take(AUDIO_PRETRAIN_HEARD).collect();
                let items: Vec<&Prepared> = run.iter().map(|&i| &self.corpus.items[i]).collect();
                let doc = Document::new(&items, &heard)?;
                Some((heard.iter().map(|&k| run[k]).collect::<Vec<_>>(), doc))
            })
            .filter(|(heard, _)| !heard.is_empty())
            .take(PER_SOURCE)
            .collect();
        let docs = |held: std::collections::HashSet<usize>| -> Vec<(Vec<usize>, Document)> {
            let src = DocSource::new(&self.corpus, held.into_iter());
            let step = (src.docs.len() / PER_SOURCE).max(1);
            src.docs
                .iter()
                .step_by(step)
                .filter_map(|&d| self.cut(d, &src.train, 0, 0.5))
                .filter(|(heard, _)| !heard.is_empty())
                .take(PER_SOURCE)
                .collect()
        };
        let voice = docs(self.corpus.voice(true).iter().map(|p| p.index).collect());
        let tts = docs(
            self.corpus
                .tts()
                .iter()
                .filter(|p| p.tts_held_out())
                .map(|p| p.index)
                .collect(),
        );
        vec![("librispeech", libri), ("voice", voice), ("tts", tts)]
    }

    /// Word loss on the held-out windows heard and read, per source, over every
    /// word from the first heard one to the end of the window: the heard words
    /// and all the text that follows them. Forward only, no augmentation; the
    /// backbone's carried state is left as it was.
    pub(super) fn evaluate(&mut self, gpu: &Gpu, model: &mut Hierarchical) -> String {
        let c = self.enc.cfg;
        let hc = c.out;
        let carried = model.stash_carried(gpu);
        let mut parts = Vec::new();
        for (name, windows) in &self.val {
            if windows.is_empty() {
                continue;
            }
            let (mut heard_loss, mut read_loss) = (0.0, 0.0);
            for (heard, doc) in windows {
                let items: Vec<&Prepared> = heard.iter().map(|&i| &self.corpus.items[i]).collect();
                let batch = Batch::chained(items, &self.corpus.stats, None, c.stride);
                let out = self.enc.forward(gpu, &batch.feats, batch.rows(), batch.t_in, &batch.segments(), &self.cache);
                let embeds = out.embeddings.as_ref().expect("every utterance has words").to_host(gpu).data;
                self.enc.discard();
                let dw = doc.words.len() - 1;
                let (rows, from): (Vec<usize>, Vec<usize>) =
                    doc.heard.iter().copied().filter(|&(r, _)| r < dw).unzip();
                let given: Vec<f32> = from.iter().flat_map(|&e| embeds[e * hc..(e + 1) * hc].iter().copied()).collect();
                let given = GTensor::from_host(gpu, &Tensor::new(&[rows.len(), hc], given));
                // Decoded word `i` is window word `i + 1`.
                let first = rows.first().copied().unwrap_or(0);
                let mask: Vec<bool> = (0..dw).map(|i| i + 1 >= first).collect();
                model.set_continues(false);
                model.set_doc_starts(&[]);
                model.eval_window(
                    gpu,
                    TextWindow::new(&doc.tokens, &doc.words).mask(Some(&mask)),
                );
                read_loss += model.last_word_loss();
                model.set_continues(false);
                model.set_doc_starts(&[]);
                model.eval_window(
                    gpu,
                    TextWindow::new(&doc.tokens, &doc.words)
                        .mask(Some(&mask))
                        .given(Given::Rows {
                            embeds: &given,
                            rows: &rows,
                            d: None,
                        }),
                );
                heard_loss += model.last_word_loss();
            }
            let n = windows.len() as f32;
            parts.push(format!(
                "{name} heard {:.3} read {:.3} gap {:.3}",
                heard_loss / n,
                read_loss / n,
                (heard_loss - read_loss) / n
            ));
        }
        model.restore_carried(carried);
        format!("  held out | {}", parts.join(" | "))
    }

    /// The audio windows since the last report, or `None` if there were none.
    pub fn report(&mut self) -> Option<String> {
        if self.windows == 0 {
            return None;
        }
        let line = format!(
            "  audio windows {} ({} voice, {} tts) | word loss heard {:.3} read {:.3} | {}",
            self.windows,
            self.voice_windows,
            self.tts_windows,
            self.loss / self.windows as f32,
            self.read_loss / self.windows as f32,
            self.ctc.summary()
        );
        (self.loss, self.read_loss, self.windows, self.voice_windows, self.tts_windows, self.ctc) =
            (0.0, 0.0, 0, 0, 0, CtcScore::default());
        Some(line)
    }

    pub fn save(&mut self, gpu: &Gpu) {
        if let Err(e) = self.enc.save(gpu, &self.save_path, &self.ck) {
            eprintln!("saving {} failed: {e}", self.save_path);
        }
    }
}
