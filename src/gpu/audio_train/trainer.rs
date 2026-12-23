//! The `ae2` trainer: the audio encoder against a frozen text model.

use super::batch::Epochs;
use super::corpus::Corpus;
use super::scores::Meter;
use super::window::Window;
use super::{LOAD_AHEAD, LOG_EVERY, TAKE_BLOCK, TTS_VAL};
use crate::audio::segments::Bce;
use crate::config::{
    AUDIO_BATCH, AUDIO_E2_STEPS, AUDIO_LR, AUDIO_TAKE_DIRS, AUDIO_TAKE_SET_POWER, AUDIO_TAKE_SHARE,
    AUDIO_VAL_EVERY, AUDIO_VOICE_EPOCHS, AUDIO_WARMUP_STEPS,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::TrainingCache;
use crate::gpu::audio::{AudioCheckpoint, AudioEncoder};
use crate::gpu::hierarchical::{Given, Hierarchical, Window as TextWindow};
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;
use rand::random_range;
use std::range::Range;
use std::time::Instant;

/// The teacher on one held-out window: the utterance, and when text follows
/// it, the first word after it and all of that text.
#[derive(Clone, Copy)]
pub(super) struct ValTeacher {
    pub(super) own: f32,
    pub(super) after: Option<(f32, f32)>,
}

pub(super) struct E2Trainer {
    pub(super) gpu: Gpu,
    pub(super) model: Hierarchical,
    pub(super) enc: AudioEncoder,
    pub(super) cache: TrainingCache,
    pub(super) bce: Bce,
    /// The text model's next-word loss reading each held-out item's window, on
    /// the utterance and on the text after it, once it has been measured.
    pub(super) teacher: Vec<Option<ValTeacher>>,
    /// Relative backbone-context distance to the reading, summed since the last log.
    pub(super) state_mse: f32,
    pub(super) state_n: usize,
    /// Relative distance of the audio words' embeddings to the text encoder's,
    /// summed since the last log.
    pub(super) embed_mse: f32,
    pub(super) embed_n: usize,
}

impl E2Trainer {
    pub(super) fn run(&mut self, corpus: &Corpus, ck: &mut AudioCheckpoint, save_path: &str) {
        let mut epochs = Epochs::new(corpus.train().iter().map(|p| p.index).collect());
        let mut voice = Epochs::new(corpus.voice(false).iter().map(|p| p.index).collect());
        let voice_share = AUDIO_VOICE_EPOCHS * voice.order.len() as f32 / AUDIO_E2_STEPS as f32;
        let mut sets: Vec<Epochs> = corpus
            .take_sets
            .iter()
            .map(|r| {
                let held_in = corpus.items[r.clone()]
                    .iter()
                    .filter(|p| !p.tts_held_out())
                    .map(|p| p.index)
                    .collect();
                Epochs::blocked(held_in, TAKE_BLOCK)
            })
            .filter(|e| !e.order.is_empty())
            .collect();
        let tts_n = if sets.is_empty() { 0 } else { (AUDIO_TAKE_SHARE * AUDIO_BATCH as f32).round() as usize };
        let weights: Vec<f32> = sets.iter().map(|e| (e.order.len() as f32).powf(AUDIO_TAKE_SET_POWER)).collect();
        let total: f32 = weights.iter().sum();
        for ((w, e), dir) in weights.iter().zip(&sets).zip(AUDIO_TAKE_DIRS) {
            let draws = w / total * (tts_n * AUDIO_E2_STEPS) as f32;
            println!("  {dir}: {} takes, {:.1} epochs over the run", e.order.len(), draws / e.order.len() as f32);
        }
        let mut next_items = move || {
            let voice_n = usize::from(random_range(0.0..1.0) < voice_share);
            let mut items = epochs.next_batch(AUDIO_BATCH - voice_n - tts_n);
            items.extend(voice.next_batch(voice_n));
            for _ in 0..tts_n {
                let mut x = random_range(0.0..total);
                let k = weights.iter().position(|w| {
                    x -= w;
                    x < 0.0
                });
                let k = k.unwrap_or(sets.len() - 1);
                items.extend(sets[k].next_batch(1));
            }
            items
        };
        let tts_val: Vec<usize> =
            corpus.tts().iter().filter(|p| p.tts_held_out()).take(TTS_VAL).map(|p| p.index).collect();
        let val: Vec<usize> = corpus.val().iter().map(|p| p.index).collect();
        let voice_val: Vec<usize> = corpus.voice(true).iter().map(|p| p.index).collect();
        let mut adam = AdamCfg::new(AUDIO_LR, 0.0);
        let mut meter = Meter::default();
        let t_run = Instant::now();
        let mut t_log = Instant::now();
        if ck.step > 0 {
            println!(
                "  val       | {} (at resume)",
                self.validate(corpus, &val).summary()
            );
            if !voice_val.is_empty() {
                println!("  val voice | {}", self.validate(corpus, &voice_val).summary());
            }
        }
        if !tts_val.is_empty() {
            println!("  val tts   | {}", self.validate(corpus, &tts_val).summary());
        }
        std::thread::scope(|scope| {
            let mut ahead = std::collections::VecDeque::new();
            for _ in 0..LOAD_AHEAD {
                let items = next_items();
                ahead.push_back(scope.spawn(move || corpus.batch(&items, true)));
            }
            for step in ck.step as usize + 1..=AUDIO_E2_STEPS {
                let t_load = Instant::now();
                let mut batch = ahead.pop_front().unwrap().join().expect("batch loader panicked");
                meter.load_s += t_load.elapsed().as_secs_f32();
                let upcoming = next_items();
                ahead.push_back(scope.spawn(move || corpus.batch(&upcoming, true)));

                let out = self.window(&mut batch, true, corpus.voice_from);
                {
                    let mut realigned = corpus.realigned.lock().unwrap();
                    for (i, times) in &out.realigned {
                        if *i >= corpus.voice_from {
                            realigned.insert(*i, times.clone());
                        }
                    }
                }
                adam.t += 1;
                adam.lr = Self::lr(step);
                self.enc.step(&self.gpu, &adam);
                ck.step = step as u64;
                ck.seconds += batch.seconds();
                meter.add(&out);

                if step % LOG_EVERY == 0 {
                    let wall = t_log.elapsed().as_secs_f32();
                    let state = std::mem::take(&mut self.state_mse) / std::mem::take(&mut self.state_n).max(1) as f32;
                    let embed = std::mem::take(&mut self.embed_mse) / std::mem::take(&mut self.embed_n).max(1) as f32;
                    println!(
                        "step {step:5} | {} | state {state:.3} embed {embed:.3} | head cut {:.0}% | realigned {} | lr {:.1e} | {:.0} ms/step (load {:.0}%, text model {:.0}%) | {:.1?}",
                        meter.summary(),
                        100.0 * meter.head_cut.0 as f32 / meter.head_cut.1.max(1) as f32,
                        corpus.realigned.lock().unwrap().len(),
                        adam.lr,
                        1000.0 * wall / LOG_EVERY as f32,
                        100.0 * meter.load_s / wall,
                        100.0 * meter.text_s / wall,
                        t_run.elapsed()
                    );
                    meter = Meter::default();
                    t_log = Instant::now();
                }
                if step % AUDIO_VAL_EVERY == 0 || step == AUDIO_E2_STEPS {
                    println!("  val       | {}", self.validate(corpus, &val).summary());
                    if !voice_val.is_empty() {
                        println!("  val voice | {}", self.validate(corpus, &voice_val).summary());
                    }
                    if !tts_val.is_empty() {
                        println!("  val tts   | {}", self.validate(corpus, &tts_val).summary());
                    }
                    match self.enc.save(&self.gpu, save_path, ck) {
                        Ok(()) => println!("  saved {save_path} (step {step})"),
                        Err(e) => eprintln!("  save failed: {e}"),
                    }
                }
            }
        });
    }

    /// The teacher on held-out item `item`'s window `w`.
    pub(super) fn val_teacher(&mut self, item: usize, w: &Window) -> ValTeacher {
        if let Some(t) = self.teacher[item] {
            return t;
        }
        let t = ValTeacher {
            own: self.teacher_on(w, &w.audio_mask()),
            after: (w.cont > 0)
                .then(|| (self.teacher_on(w, &w.next_mask()), self.teacher_on(w, &w.cont_mask()))),
        };
        self.teacher[item] = Some(t);
        t
    }

    pub(super) fn teacher_on(&mut self, w: &Window, mask: &[bool]) -> f32 {
        let mask = w.teacher_mask(mask);
        self.model.eval_window(
            &self.gpu,
            TextWindow::new(&w.teacher_tokens, &w.teacher_words).mask(Some(&mask)),
        );
        self.model.last_word_loss()
    }

    /// The student reading `given`, scored on `mask`.
    pub(super) fn student_on(&mut self, given: &GTensor<f32>, w: &Window, mask: &[bool]) -> f32 {
        self.model.eval_window(
            &self.gpu,
            TextWindow::new(&w.tokens, &w.words)
                .mask(Some(mask))
                .given(Given::All(given, None)),
        );
        self.model.last_word_loss()
    }

    /// The text encoder's embeddings of the text words of `w` the backbone
    /// reads, `[prefix + cont − 1, HC]` flattened: the transcript before the
    /// audio, then every word after it but the last.
    pub(super) fn text_rows(&mut self, w: &Window) -> Vec<f32> {
        let mut words: Vec<Range<usize>> = w.words[..w.prefix].to_vec();
        if w.cont > 0 {
            words.extend_from_slice(&w.words[w.prefix + w.audio..]);
        } else if w.prefix > 0 {
            // Stands in as the last word, which is not encoded.
            words.push(w.words[w.prefix]);
        }
        if words.len() < 2 {
            return Vec::new();
        }
        self.model
            .encode_embeds(&self.gpu, &w.tokens, &words)
            .to_host(&self.gpu)
            .data
    }

    /// The text encoder's embedding of each of `w`'s audio words, as written.
    pub(super) fn word_rows(&mut self, w: &Window) -> Vec<f32> {
        let mut words: Vec<Range<usize>> = w.words[w.prefix..w.prefix + w.audio].to_vec();
        // Stands in as the last word, which is not encoded.
        words.push(w.words[w.prefix]);
        self.model
            .encode_embeds(&self.gpu, &w.tokens, &words)
            .to_host(&self.gpu)
            .data
    }

    /// The backbone's input for `w`: text rows around the audio rows.
    pub(super) fn given(&self, w: &Window, audio: &[f32], text: &[f32]) -> GTensor<f32> {
        let hc = self.enc.cfg.out;
        let mut rows = Vec::with_capacity(w.decoded() * hc);
        rows.extend_from_slice(&text[..w.prefix * hc]);
        rows.extend_from_slice(&audio[..w.audio_rows() * hc]);
        rows.extend_from_slice(&text[w.prefix * hc..]);
        assert_eq!(rows.len(), w.decoded() * hc, "window rows do not add up");
        GTensor::from_host(&self.gpu, &Tensor::new(&[w.decoded(), hc], rows))
    }

    /// Linear warmup, then cosine decay to zero at `AUDIO_E2_STEPS`.
    pub(super) fn lr(step: usize) -> f32 {
        let warm = (step as f32 / AUDIO_WARMUP_STEPS as f32).min(1.0);
        let progress = step as f32 / AUDIO_E2_STEPS as f32;
        AUDIO_LR * warm * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
    }
}
