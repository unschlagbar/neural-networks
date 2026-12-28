//! The speech decoder's corpus: every aligned utterance of a few LibriSpeech
//! speakers as normalized encoder features with its words' timings, cut into
//! windows of patches. With word conditions attached, each patch carries the
//! condition of the word it belongs to and whether it ends that word.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use rand::RngExt;
use rayon::prelude::*;

use super::frontend::{FeatureStats, LogMel, StatsAccumulator};
use super::gauss::Gauss;
use super::io::Clip;
use super::librispeech::LibriSpeech;
use crate::config::{AUDIO_FEATS, AUDIO_HOP, AUDIO_SR, AUDIO_STACK};
use crate::data::bytes::{ReadLe, WriteLe};

/// A training batch: `batch` windows of `steps` patches each, normalized.
pub struct PatchBatch {
    /// `[batch, steps, patch]` row-major: the patches to produce.
    pub target: Vec<f32>,
    /// The same one step later, with input noise: what the stack reads at
    /// each step (zeros at step 0).
    pub input: Vec<f32>,
    /// Per patch, its word's two conditions, `[batch · steps, cond]` each:
    /// the backbone's context before the word and the word's text embedding.
    /// Empty when the corpus has no conditions.
    pub context: Vec<f32>,
    pub embed: Vec<f32>,
    /// Per patch, 1 where it is its word's last.
    pub done: Vec<f32>,
    /// Per window, a clip of the same speaker, `[batch, reference_steps,
    /// patch]`: what the voice is taken from. Another utterance than the
    /// window's, so only the voice carries over.
    pub reference: Vec<f32>,
    pub reference_steps: usize,
    pub batch: usize,
    pub steps: usize,
}

/// One utterance.
pub struct Spoken {
    pub id: String,
    /// The transcript as running text, one word per aligned word.
    pub text: String,
    /// `[frames, AUDIO_FEATS]`, normalized.
    pub feats: Vec<f32>,
    /// Each word's end, in feature frames.
    pub word_ends: Vec<usize>,
    /// `[words + 1, 2 · cond]`: per word its context then its embedding, the
    /// last row the trailing silence after the last word. Empty until
    /// attached, and for an utterance whose words the text model splits
    /// otherwise.
    pub cond: Vec<f32>,
}

impl Spoken {
    pub fn patches(&self) -> usize {
        self.feats.len() / SpeakerCorpus::PATCH
    }

    /// The word each patch belongs to, by its centre frame: a pause belongs
    /// to the word after it, the silence after the last word to row
    /// `words` of `cond`.
    pub fn patch_words(&self) -> Vec<usize> {
        let mut j = 0;
        (0..self.patches())
            .map(|p| {
                let centre = p * AUDIO_STACK + AUDIO_STACK / 2;
                while j < self.word_ends.len() && self.word_ends[j] <= centre {
                    j += 1;
                }
                j
            })
            .collect()
    }
}

pub struct Speaker {
    pub id: String,
    pub train: Vec<Spoken>,
    /// Utterances never trained on: prompts and validation.
    pub held_out: Vec<Spoken>,
}

pub struct SpeakerCorpus {
    pub speakers: Vec<Speaker>,
    pub stats: FeatureStats,
    /// Width of each of a word's two conditions; 0 without them.
    pub cond: usize,
    gauss: Gauss,
}

impl SpeakerCorpus {
    pub const PATCH: usize = AUDIO_STACK * AUDIO_FEATS;
    /// Utterances per speaker held out of training.
    const HELD_OUT: usize = 2;

    /// The first `count` speakers (by id) of LibriSpeech `split` under `root`
    /// (`LibriSpeech/<split>` and `alignments/<split>`), decoded in parallel.
    pub fn load(root: &Path, split: &str, count: usize, seed: u64) -> io::Result<Self> {
        let corpus = LibriSpeech::load(root, split)?;
        let ids: Vec<String> = corpus.speakers().into_iter().take(count).map(str::to_string).collect();
        let frame = AUDIO_HOP as f32 / AUDIO_SR as f32;
        let raw: Vec<(String, Vec<Spoken>)> = ids
            .par_iter()
            .map(|id| {
                let mut mel = LogMel::new();
                let utts = corpus
                    .utterances
                    .iter()
                    .filter(|u| &u.speaker == id && !u.words.is_empty())
                    .map(|u| {
                        let samples = Clip::read_at(&u.audio, AUDIO_SR)?.samples;
                        Ok(Spoken {
                            id: u.id.clone(),
                            text: u.text(),
                            feats: mel.utterance(&samples),
                            word_ends: u.words.iter().map(|w| (w.end / frame).round() as usize).collect(),
                            cond: Vec::new(),
                        })
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                Ok((id.clone(), utts))
            })
            .collect::<io::Result<_>>()?;

        let mut acc = StatsAccumulator::new();
        for (_, utts) in &raw {
            for u in utts {
                acc.add(&u.feats);
            }
        }
        let stats = acc.finish();
        let speakers = raw
            .into_iter()
            .map(|(id, mut utts)| {
                for u in utts.iter_mut() {
                    stats.apply(&mut u.feats);
                }
                let held_out = utts.split_off(utts.len().saturating_sub(Self::HELD_OUT));
                Speaker {
                    id,
                    train: utts,
                    held_out,
                }
            })
            .collect();
        Ok(Self {
            speakers,
            stats,
            cond: 0,
            gauss: Gauss::new(seed),
        })
    }

    /// Every utterance, training then held out, speaker by speaker.
    pub fn utterances_mut(&mut self) -> impl Iterator<Item = &mut Spoken> {
        self.speakers.iter_mut().flat_map(|s| s.train.iter_mut().chain(s.held_out.iter_mut()))
    }

    pub fn hours(&self) -> f32 {
        let frames: usize = self.speakers.iter().flat_map(|s| &s.train).map(|u| u.feats.len() / AUDIO_FEATS).sum();
        frames as f32 / 100.0 / 3600.0
    }

    /// Whether `u` can make a window of `steps` patches here.
    fn usable(&self, u: &Spoken, steps: usize) -> bool {
        u.patches() >= steps && (self.cond == 0 || !u.cond.is_empty())
    }

    /// `batch` random windows of `steps` patches from training utterances,
    /// each starting where a word starts (with conditions) or anywhere, the
    /// input shifted by one patch with Gaussian noise of `noise`.
    pub fn batch(&mut self, batch: usize, steps: usize, reference_steps: usize, noise: f32) -> PatchBatch {
        let mut b = PatchBatch::empty(steps, reference_steps);
        while b.batch < batch {
            let v = self.gauss.rng.random_range(0..self.speakers.len());
            let (speakers, gauss) = (&self.speakers, &mut self.gauss);
            let utts = &speakers[v].train;
            let ui = gauss.rng.random_range(0..utts.len());
            let u = &utts[ui];
            if !(u.patches() >= steps && (self.cond == 0 || !u.cond.is_empty())) {
                continue;
            }
            let ri = gauss.rng.random_range(0..utts.len());
            let r = &utts[ri];
            if (ri == ui && utts.len() > 1) || r.patches() < reference_steps {
                continue;
            }
            let r_start = gauss.rng.random_range(0..=r.patches() - reference_steps);
            let last = u.patches() - steps;
            let start = if self.cond == 0 {
                gauss.rng.random_range(0..=last)
            } else {
                let words = u.patch_words();
                let starts: Vec<usize> = (0..=last).filter(|&p| p == 0 || words[p] != words[p - 1]).collect();
                starts[gauss.rng.random_range(0..starts.len())]
            };
            b.push(u, start, self.cond, noise, gauss);
            b.push_reference(r, r_start);
        }
        b
    }

    /// The first `steps` patches of every held-out utterance long enough, as
    /// one fixed validation batch.
    /// The voice of each held-out window from the start of
    /// [`reference`](Self::reference).
    pub fn held_out_batch(&self, steps: usize, reference_steps: usize) -> PatchBatch {
        let mut b = PatchBatch::empty(steps, reference_steps);
        let mut quiet = Gauss::new(0);
        for s in &self.speakers {
            let Some(r) = Self::reference(s, reference_steps) else {
                continue;
            };
            for u in s.held_out.iter().filter(|u| self.usable(u, steps)) {
                b.push(u, 0, self.cond, 0.0, &mut quiet);
                b.push_reference(r, 0);
            }
        }
        b
    }

    /// A fixed clip of `s` to take the voice from: the first training
    /// utterance of at least `steps` patches.
    pub fn reference(s: &Speaker, steps: usize) -> Option<&Spoken> {
        s.train.iter().find(|u| u.patches() >= steps)
    }

    /// "SPC1": a file of word conditions.
    const CONDITIONS: u32 = 0x5350_4331;

    /// Writes every utterance's conditions, through a temporary file.
    pub fn save_conditions(&mut self, path: &str) -> io::Result<()> {
        let tmp = format!("{path}.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_u32(Self::CONDITIONS)?;
            w.write_u32(self.cond as u32)?;
            let utts: Vec<&mut Spoken> = self.utterances_mut().collect();
            w.write_u32(utts.len() as u32)?;
            for u in utts {
                w.write_u32(u.id.len() as u32)?;
                w.write_all(u.id.as_bytes())?;
                w.write_f32_slice(&u.cond)?;
            }
            w.flush()?;
        }
        std::fs::rename(tmp, path)
    }

    /// Attaches conditions [`save_conditions`](Self::save_conditions) wrote
    /// for exactly these utterances; an error, attaching nothing, otherwise.
    pub fn load_conditions(&mut self, path: &str) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let mut r = BufReader::new(File::open(path)?);
        let r: &mut dyn Read = &mut r;
        if r.read_u32()? != Self::CONDITIONS {
            return Err(bad("not a conditions file"));
        }
        let cond = r.read_u32()? as usize;
        let n = r.read_u32()? as usize;
        let mut stored = Vec::with_capacity(n);
        for _ in 0..n {
            let mut id = vec![0; r.read_u32()? as usize];
            r.read_exact(&mut id)?;
            stored.push((String::from_utf8_lossy(&id).into_owned(), r.read_f32_vec()?.into_vec()));
        }
        let ids: Vec<String> = self.utterances_mut().map(|u| u.id.clone()).collect();
        if !stored.iter().map(|(id, _)| id).eq(ids.iter()) {
            return Err(bad("written for other utterances"));
        }
        for (u, (_, c)) in self.utterances_mut().zip(stored) {
            u.cond = c;
        }
        self.cond = cond;
        Ok(())
    }

    /// Normalized features back to what `LogMel` writes.
    pub fn denormalize(&self, feats: &mut [f32]) {
        for row in feats.chunks_exact_mut(AUDIO_FEATS) {
            for ((x, m), s) in row.iter_mut().zip(&self.stats.mean).zip(&self.stats.std) {
                *x = *x * s + m;
            }
        }
    }
}

impl PatchBatch {
    pub fn empty(steps: usize, reference_steps: usize) -> Self {
        Self {
            target: Vec::new(),
            input: Vec::new(),
            context: Vec::new(),
            embed: Vec::new(),
            done: Vec::new(),
            reference: Vec::new(),
            reference_steps,
            batch: 0,
            steps,
        }
    }

    /// Appends `r`'s `reference_steps` patches from patch `start` as the
    /// last window's reference.
    fn push_reference(&mut self, r: &Spoken, start: usize) {
        let p = SpeakerCorpus::PATCH;
        self.reference.extend_from_slice(&r.feats[start * p..(start + self.reference_steps) * p]);
    }

    /// Appends `u`'s `steps` patches from patch `start`.
    fn push(&mut self, u: &Spoken, start: usize, cond: usize, noise: f32, gauss: &mut Gauss) {
        let p = SpeakerCorpus::PATCH;
        let window = &u.feats[start * p..(start + self.steps) * p];
        self.target.extend_from_slice(window);
        self.input.extend(std::iter::repeat_n(0.0, p));
        self.input.extend(window[..window.len() - p].iter().map(|&x| x + noise * gauss.sample()));
        let words = u.patch_words();
        for q in start..start + self.steps {
            self.done.push((words.get(q + 1) != Some(&words[q])) as u8 as f32);
            if cond > 0 {
                let row = &u.cond[words[q] * 2 * cond..(words[q] + 1) * 2 * cond];
                self.context.extend_from_slice(&row[..cond]);
                self.embed.extend_from_slice(&row[cond..]);
            }
        }
        self.batch += 1;
    }

    /// Windows `from..to` of this batch as a batch of their own.
    pub fn slice(&self, from: usize, to: usize) -> PatchBatch {
        let (s, p, r) = (self.steps, SpeakerCorpus::PATCH, self.reference_steps);
        let cond = if self.batch == 0 { 0 } else { self.context.len() / (self.batch * s) };
        PatchBatch {
            target: self.target[from * s * p..to * s * p].to_vec(),
            input: self.input[from * s * p..to * s * p].to_vec(),
            context: self.context[from * s * cond..to * s * cond].to_vec(),
            embed: self.embed[from * s * cond..to * s * cond].to_vec(),
            done: self.done[from * s..to * s].to_vec(),
            reference: self.reference[from * r * p..to * r * p].to_vec(),
            reference_steps: r,
            batch: to - from,
            steps: s,
        }
    }
}
