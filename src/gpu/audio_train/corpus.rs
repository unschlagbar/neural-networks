//! Every utterance `ae2` trains and validates on, and the voice documents the takes were read from.

use super::batch::Batch;
use super::prepared::{AudioLengths, Prepared};
use super::trainer::E2Trainer;
use super::window::Window;
use super::{SCALE_UTTERANCES, STATS_UTTERANCES};
use crate::audio::augment::{Augment, AugmentCfg, NoiseBank};
use crate::audio::frontend::{FeatureStats, StatsAccumulator};
use crate::audio::io::Clip;
use crate::audio::librispeech::{LibriSpeech, Utterance};
use crate::audio::voice;
use crate::config::{
    AUDIO_AUGMENT, AUDIO_BABBLE_SPLIT, AUDIO_BATCH, AUDIO_CONTEXT_WORDS, AUDIO_DATA,
    AUDIO_HELD_OUT_SPEAKERS, AUDIO_HOP, AUDIO_MAX_TAKE_SECONDS, AUDIO_NOISE_DIR, AUDIO_PREFIX_P,
    AUDIO_SPLITS, AUDIO_SR, AUDIO_TAKE_DIRS, AUDIO_TRAIN_AFTER_WORDS, AUDIO_VOICE_DIR,
    AUDIO_VOICE_DOCS, AUDIO_VOICE_LAST, AUDIO_VOICE_VAL_SESSIONS,
};
use crate::gpu::Gpu;
use crate::gpu::arena::TrainingCache;
use crate::gpu::audio::AudioEncoder;
use crate::tokenizer_utf8::Utf8Tokenizer;
use rand::random_range;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::range::Range;

/// The documents in `Corpus::voice_docs` holding a take from `train`, the
/// takes an audio window may hear.
pub(super) struct DocSource {
    pub(super) docs: Vec<usize>,
    pub(super) train: std::collections::HashSet<usize>,
}

impl DocSource {
    pub(super) fn new(corpus: &Corpus, train: impl Iterator<Item = usize>) -> Self {
        let train: std::collections::HashSet<usize> = train.collect();
        let docs = (0..corpus.voice_docs.len())
            .filter(|&d| corpus.voice_docs[d].takes.iter().any(|(i, _)| train.contains(i)))
            .collect();
        Self { docs, train }
    }

    pub(super) fn summary(&self, corpus: &Corpus) -> String {
        let heard = self
            .docs
            .iter()
            .flat_map(|&d| &corpus.voice_docs[d].takes)
            .filter(|(i, _)| self.train.contains(i))
            .count();
        format!("{} documents holding {heard} of {} training takes", self.docs.len(), self.train.len())
    }
}

/// A document voice prompts were read out of, and the takes read from it:
/// each take's item and the byte range of its sentence in `text`, in order.
pub(super) struct VoiceDoc {
    pub(super) text: String,
    pub(super) takes: Vec<(usize, Range<usize>)>,
}

impl VoiceDoc {
    /// Where the sentence `text` stands in `doc`, as a byte range from its first
    /// letter to the end of its last word, punctuation included. Compared on
    /// letters and digits alone: the prompt was normalized (plain quotes and
    /// dashes, one line) and the document was not.
    pub(super) fn locate(doc: &str, text: &str) -> Option<Range<usize>> {
        let skeleton = |s: &str| {
            let (mut out, mut at) = (String::new(), Vec::new());
            for (i, c) in s.char_indices().filter(|(_, c)| c.is_alphanumeric()) {
                for l in c.to_lowercase() {
                    out.push(l);
                    at.extend(std::iter::repeat_n(i, l.len_utf8()));
                }
            }
            (out, at)
        };
        let (d, at) = skeleton(doc);
        let (t, _) = skeleton(text);
        let k = d.find(&t).filter(|_| !t.is_empty())?;
        let last = at[k + t.len() - 1];
        let end = doc[last..]
            .find(char::is_whitespace)
            .map_or(doc.len(), |e| last + e);
        Some(Range::from(at[k]..end))
    }
}

/// Every usable utterance of `AUDIO_SPLITS`. The held-out speakers come from
/// the first split, so adding training data leaves the validation set as it
/// was.
pub(super) struct Corpus {
    pub(super) items: Vec<Prepared>,
    /// For each LibriSpeech item, the items read just before and just after
    /// it in its chapter, when those are usable.
    pub(super) prev: Vec<Option<usize>>,
    pub(super) next: Vec<Option<usize>>,
    /// The written text before and after a voice take that was read out of a
    /// document.
    pub(super) around: HashMap<usize, (Vec<usize>, Vec<usize>)>,
    /// The documents the voice takes were read out of.
    pub(super) voice_docs: Vec<VoiceDoc>,
    /// Items from here on are voice takes, from `tts_from` on TTS takes;
    /// `train` and `val` are LibriSpeech.
    pub(super) voice_from: usize,
    pub(super) tts_from: usize,
    /// Each of `AUDIO_TAKE_DIRS` as a range of `items`.
    pub(super) take_sets: Vec<std::ops::Range<usize>>,
    /// Word times of takes (from `voice_from` on) aligned again by the encoder
    /// as it trains, in seconds as recorded; training batches lay their words
    /// out from these.
    pub(super) realigned: std::sync::Mutex<HashMap<usize, Vec<(f32, f32)>>>,
    pub(super) held_out: Vec<String>,
    pub(super) total: usize,
    pub(super) stats: FeatureStats,
    /// Applied to training batches only, when `AUDIO_AUGMENT` is on.
    pub(super) augment: Option<Augment>,
}

impl Corpus {
    /// Speech to play under other speech: `BABBLE_PER_SPEAKER` utterances of
    /// each of the first `BABBLE_SPEAKERS` speakers of `AUDIO_BABBLE_SPLIT`.
    pub(super) fn babble_files() -> Vec<PathBuf> {
        const BABBLE_SPEAKERS: usize = 30;
        const BABBLE_PER_SPEAKER: usize = 10;
        let root = PathBuf::from(AUDIO_DATA).join("LibriSpeech").join(AUDIO_BABBLE_SPLIT);
        let sorted = |d: &std::path::Path| -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(d)
                .map(|r| r.flatten().map(|e| e.path()).collect())
                .unwrap_or_default();
            v.sort();
            v
        };
        sorted(&root)
            .into_iter()
            .take(BABBLE_SPEAKERS)
            .flat_map(|speaker| {
                sorted(&speaker)
                    .into_iter()
                    .flat_map(|chapter| sorted(&chapter))
                    .filter(|p| p.extension().is_some_and(|e| e == "flac"))
                    .take(BABBLE_PER_SPEAKER)
            })
            .collect()
    }

    pub(super) fn load(tok: &Utf8Tokenizer, stride: usize) -> Self {
        let mut utterances = Vec::new();
        let mut held_out = Vec::new();
        for (i, split) in AUDIO_SPLITS.iter().enumerate() {
            match LibriSpeech::load(AUDIO_DATA, split) {
                Ok(c) => {
                    if i == 0 {
                        held_out = c
                            .speakers()
                            .iter()
                            .rev()
                            .take(AUDIO_HELD_OUT_SPEAKERS)
                            .map(|s| s.to_string())
                            .collect();
                    }
                    utterances.extend(c.utterances)
                }
                Err(e) => eprintln!("skipping {AUDIO_DATA}/{split}: {e}"),
            }
        }
        let mut lengths = AudioLengths::load();
        let known: Vec<Option<(usize, usize)>> = utterances
            .par_iter()
            .map(|u| lengths.get(&u.audio).or_else(|| Clip::length(&u.audio).ok()))
            .collect();
        lengths.update(utterances.iter().map(|u| &u.audio).zip(&known));
        let mut items: Vec<Prepared> = utterances
            .par_iter()
            .zip(&known)
            .filter_map(|(u, &l)| l.and_then(|l| Prepared::new(u, tok, stride, Some(l))))
            .collect();
        for (i, p) in items.iter_mut().enumerate() {
            p.index = i;
        }
        let at: HashMap<&str, usize> = items.iter().map(|p| (p.id.as_str(), p.index)).collect();
        // LibriSpeech ids are `speaker-chapter-number`, numbered in reading order.
        let neighbour = |p: &Prepared, ahead: bool| -> Option<usize> {
            let (chapter, n) = p.id.rsplit_once('-')?;
            let k = n.parse::<usize>().ok()?;
            let k = if ahead { k + 1 } else { k.checked_sub(1)? };
            at.get(format!("{chapter}-{k:0w$}", w = n.len()).as_str())
                .copied()
        };
        let prev = items.iter().map(|p| neighbour(p, false)).collect();
        let next = items.iter().map(|p| neighbour(p, true)).collect();
        drop(at);
        let voice_from = items.len();
        let (mut around, mut voice_docs) =
            Self::load_voice(tok, stride, &mut items, AUDIO_VOICE_DIR, AUDIO_VOICE_DOCS);
        let tts_from = items.len();
        let mut take_sets = Vec::new();
        for dir in AUDIO_TAKE_DIRS {
            let docs = format!("{dir}/docs.jsonl");
            let from = items.len();
            let (tts_around, tts_docs) = Self::load_voice(tok, stride, &mut items, dir, &docs);
            around.extend(tts_around);
            voice_docs.extend(tts_docs);
            take_sets.push(from..items.len());
        }
        Self {
            items,
            prev,
            next,
            around,
            voice_docs,
            voice_from,
            tts_from,
            take_sets,
            realigned: std::sync::Mutex::new(HashMap::new()),
            held_out,
            total: utterances.len(),
            stats: FeatureStats::identity(),
            augment: AUDIO_AUGMENT.then(|| Augment {
                cfg: AugmentCfg::speech(AUDIO_SR),
                noise: NoiseBank::load(AUDIO_NOISE_DIR, AUDIO_SR),
                babble: NoiseBank::from_files(&Corpus::babble_files(), AUDIO_SR),
            }),
        }
    }

    /// Only the takes of `dirs`, as one set each: no LibriSpeech, no
    /// documents, nothing held out.
    pub(super) fn takes(tok: &Utf8Tokenizer, stride: usize, dirs: &[&str]) -> Self {
        let mut items = Vec::new();
        let mut take_sets = Vec::new();
        for dir in dirs {
            let from = items.len();
            Self::load_voice(tok, stride, &mut items, dir, "");
            take_sets.push(from..items.len());
        }
        Self {
            items,
            prev: Vec::new(),
            next: Vec::new(),
            around: HashMap::new(),
            voice_docs: Vec::new(),
            voice_from: 0,
            tts_from: 0,
            take_sets,
            realigned: std::sync::Mutex::new(HashMap::new()),
            held_out: Vec::new(),
            total: 0,
            stats: FeatureStats::identity(),
            augment: AUDIO_AUGMENT.then(|| Augment {
                cfg: AugmentCfg::speech(AUDIO_SR),
                noise: NoiseBank::load(AUDIO_NOISE_DIR, AUDIO_SR),
                babble: NoiseBank::from_files(&Corpus::babble_files(), AUDIO_SR),
            }),
        }
    }

    /// The aligned voice takes appended to `items`, the document text around
    /// each one read out of a document, and those documents.
    pub(super) fn load_voice(
        tok: &Utf8Tokenizer,
        stride: usize,
        items: &mut Vec<Prepared>,
        dir: &str,
        docs: &str,
    ) -> (HashMap<usize, (Vec<usize>, Vec<usize>)>, Vec<VoiceDoc>) {
        let takes = voice::VoiceDir::new(dir).load().unwrap_or_default();
        let docs: HashMap<String, String> = std::fs::read_to_string(docs)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                Some((
                    crate::post::json::Json(l).string("doc")?,
                    crate::post::json::Json(l).string("text")?,
                ))
            })
            .collect();
        let tokens = |t: &str| -> Vec<usize> { tok.to_tokens(t).iter().map(|&c| c as usize).collect() };
        let mut lengths = AudioLengths::load();
        let utterances: Vec<Option<Utterance>> = takes.par_iter().map(|t| t.utterance()).collect();
        let known: Vec<Option<(usize, usize)>> = takes
            .par_iter()
            .zip(&utterances)
            .map(|(t, u)| u.as_ref().and_then(|_| lengths.get(&t.audio).or_else(|| Clip::length(&t.audio).ok())))
            .collect();
        lengths.update(takes.iter().map(|t| &t.audio).zip(&known));
        let longest = (AUDIO_MAX_TAKE_SECONDS * AUDIO_SR as f32) as usize;
        type Ready = (Prepared, Option<(Range<usize>, Vec<usize>, Vec<usize>)>);
        let ready: Vec<Option<Ready>> = takes
            .par_iter()
            .zip(&utterances)
            .zip(&known)
            .map(|((take, u), &l)| {
                let p = Prepared::new(u.as_ref()?, tok, stride, Some(l?))?;
                if p.t_in * AUDIO_HOP > longest {
                    return None;
                }
                let doc = take.doc.as_ref().and_then(|d| docs.get(d));
                let context = doc.and_then(|d| {
                    let at = VoiceDoc::locate(d, &take.text)?;
                    Some((at, tokens(&d[..at.start]), tokens(&d[at.end..])))
                });
                Some((p, context))
            })
            .collect();
        let mut around = HashMap::new();
        let (mut voice_docs, mut doc_at) = (Vec::<VoiceDoc>::new(), HashMap::new());
        for (take, ready) in takes.iter().zip(ready) {
            let Some((mut p, context)) = ready else {
                continue;
            };
            p.index = items.len();
            if let Some((at, before, after)) = context {
                let id = take.doc.as_ref().expect("a located take has a document");
                around.insert(p.index, (before, after));
                let k = *doc_at.entry(id.clone()).or_insert_with(|| {
                    voice_docs.push(VoiceDoc {
                        text: docs[id].clone(),
                        takes: Vec::new(),
                    });
                    voice_docs.len() - 1
                });
                voice_docs[k].takes.push((p.index, at));
            }
            items.push(p);
        }
        for d in &mut voice_docs {
            d.takes.sort_by_key(|(_, r)| r.start);
        }
        (around, voice_docs)
    }

    pub(super) fn is_val(&self, p: &Prepared) -> bool {
        self.held_out.contains(&p.speaker)
    }

    pub(super) fn train(&self) -> Vec<&Prepared> {
        self.items[..self.voice_from].iter().filter(|p| !self.is_val(p)).collect()
    }

    pub(super) fn val(&self) -> Vec<&Prepared> {
        self.items[..self.voice_from].iter().filter(|p| self.is_val(p)).collect()
    }

    /// Voice takes, of the held-out sessions or the newest `AUDIO_VOICE_LAST`
    /// of the others.
    pub(super) fn voice(&self, held_out: bool) -> Vec<&Prepared> {
        let takes: Vec<&Prepared> = self.items[self.voice_from..self.tts_from]
            .iter()
            .filter(|p| {
                let session = p.speaker.rsplit('/').next().unwrap_or("");
                AUDIO_VOICE_VAL_SESSIONS.contains(&session) == held_out
            })
            .collect();
        if held_out {
            return takes;
        }
        takes[takes.len().saturating_sub(AUDIO_VOICE_LAST)..].to_vec()
    }

    pub(super) fn tts(&self) -> &[Prepared] {
        &self.items[self.tts_from..]
    }

    /// Item `i`'s window: for training with the transcript before it when
    /// `prefix`, for validation never, and with the validation's longer text
    /// after it.
    pub(super) fn window(&self, i: usize, train: bool, prefix: bool) -> Window {
        let (prev, next) = match self.around.get(&i) {
            Some((before, after)) => (Some(&before[..]), Some(&after[..])),
            None => (
                self.prev.get(i).copied().flatten().map(|j| &self.items[j].written[..]),
                self.next.get(i).copied().flatten().map(|j| &self.items[j].written[..]),
            ),
        };
        let prev = prev.filter(|_| train && prefix);
        let after = match (train, self.around.contains_key(&i)) {
            (true, true) => AUDIO_TRAIN_AFTER_WORDS,
            (true, false) => 0,
            (false, _) => AUDIO_CONTEXT_WORDS,
        };
        Window::new(prev, &self.items[i], next, after)
    }

    /// `items` loaded as one batch. A training batch is augmented and draws
    /// which windows get the transcript before them; a validation batch never
    /// does either.
    pub(super) fn batch(&self, items: &[usize], train: bool) -> Batch<'_> {
        let windows = items
            .iter()
            .map(|&i| self.window(i, train, random_range(0.0..1.0) < AUDIO_PREFIX_P))
            .collect();
        let augment = self.augment.as_ref().filter(|_| train);
        let refreshed = |i: usize| train.then(|| self.realigned.lock().unwrap().get(&i).cloned()).flatten();
        let mut batch =
            Batch::with_times(items.iter().map(|&i| &self.items[i]).collect(), &self.stats, augment, &refreshed);
        batch.windows = windows;
        batch
    }

    /// Feature statistics over `STATS_UTTERANCES` training utterances spread
    /// over the whole set.
    pub(super) fn train_stats(&self) -> FeatureStats {
        let train = self.train();
        let step = (train.len() / STATS_UTTERANCES).max(1);
        let identity = FeatureStats::identity();
        let feats: Vec<Vec<f32>> = train
            .par_iter()
            .step_by(step)
            .map(|p| p.features(&identity, None))
            .collect();
        let mut acc = StatsAccumulator::new();
        for f in &feats {
            acc.add(f);
        }
        acc.finish()
    }

    /// Sizes and the teacher on the held-out set; the training set's teacher
    /// runs beside every training window.
    pub(super) fn report(&self, trainer: &mut E2Trainer) {
        let hours = |v: &[&Prepared]| v.iter().map(|p| p.seconds()).sum::<f64>() / 3600.0;
        let (train, val) = (self.train(), self.val());
        let (mut own, mut after, mut conts) = (0.0, 0.0, 0);
        for p in &val {
            let t = trainer.val_teacher(p.index, &self.window(p.index, false, false));
            own += t.own;
            if let Some((_, c)) = t.after {
                after += c;
                conts += 1;
            }
        }
        let (voice_train, voice_val) = (self.voice(false), self.voice(true));
        println!(
            "voice: train {} takes ({:.1} min), val {} ({:.1} min), {} with document text around them",
            voice_train.len(),
            60.0 * hours(&voice_train),
            voice_val.len(),
            60.0 * hours(&voice_val),
            self.around.len()
        );
        println!(
            "train {} utterances ({:.1} h), val {} ({:.1} h, {} speakers, {conts} with text after them); teacher next-word loss on val {:.3} on the utterances, {:.3} on the text after them",
            train.len(),
            hours(&train),
            val.len(),
            hours(&val),
            self.held_out.len(),
            own / val.len().max(1) as f32,
            after / conts.max(1) as f32
        );
    }

    /// Per-dimension RMS of the text encoder's embeddings of the words of
    /// `SCALE_UTTERANCES` training transcripts: where the backbone is used to
    /// reading its input. On the CPU, so it needs no room on the device.
    pub(super) fn text_scale(&self, model_path: &str) -> Vec<f32> {
        let mut text = crate::infer::Hierarchical::load(model_path)
            .unwrap_or_else(|e| panic!("{model_path}: {e}"));
        let words: Vec<Vec<u16>> = self
            .train()
            .into_iter()
            .take(SCALE_UTTERANCES)
            .flat_map(|p| {
                p.words
                    .iter()
                    .map(|w| p.tokens[w.start..w.end].iter().map(|&t| t as u16).collect())
                    .collect::<Vec<_>>()
            })
            .collect();
        let refs: Vec<&[u16]> = words.iter().map(|w| w.as_slice()).collect();
        let hc = text.cfg.hc;
        let mut sum_sq = vec![0.0f64; hc];
        for e in text.encode(&refs).chunks_exact(hc) {
            for (s, &x) in sum_sq.iter_mut().zip(e) {
                *s += (x as f64) * (x as f64);
            }
        }
        let words = words.len().max(1);
        sum_sq
            .iter()
            .map(|s| (s / words as f64).sqrt() as f32)
            .collect()
    }

    /// Scratch sized for the longest utterances this corpus can batch.
    pub(super) fn training_cache(&self, gpu: &Gpu, enc: &AudioEncoder) -> TrainingCache {
        let c = enc.cfg;
        let t_out = self
            .items
            .iter()
            .map(|p| p.t_in / c.stride)
            .max()
            .unwrap_or(1);
        let words = self.items.iter().map(|p| p.segments.len()).max().unwrap_or(1);
        println!("encoder scratch for {t_out} frames and {words} words per utterance");
        enc.training_cache(
            gpu,
            AugmentCfg::speech(AUDIO_SR).slowed(t_out) * AUDIO_BATCH,
            AugmentCfg::speech(AUDIO_SR).slowed(t_out),
            words * AUDIO_BATCH,
        )
    }
}
