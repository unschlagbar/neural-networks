//! One utterance prepared for training: its transcript laid over its words, and its features.

use super::MAX_WORDS_PER_SECOND;
use super::text::Written;
use crate::audio::augment::Augment;
use crate::audio::ctc::CtcAlphabet;
use crate::audio::frontend::{FeatureStats, LogMel};
use crate::audio::io::Clip;
use crate::audio::librispeech::Utterance;
use crate::audio::segments::WordSegments;
use crate::config::{AUDIO_DATA, AUDIO_FEATS, AUDIO_HOP, AUDIO_MAX_WORDS, AUDIO_SR};
use crate::tokenizer_utf8::Utf8Tokenizer;
use std::collections::HashMap;
use std::path::PathBuf;
use std::range::Range;

/// One utterance ready for the encoder and the text model. Its features are
/// computed when a batch needs them: a 100 h corpus of them would not fit in
/// memory.
#[derive(Clone)]
pub(super) struct Prepared {
    /// Position in `Corpus::items`.
    pub(super) index: usize,
    pub(super) id: String,
    pub(super) speaker: String,
    pub(super) audio: PathBuf,
    pub(super) t_in: usize,
    pub(super) segments: WordSegments,
    /// Each spoken word's `(start, end)` in seconds, and the input frames per
    /// encoder frame `segments` were laid out with: what a change of speed
    /// lays them out again from.
    pub(super) times: Vec<(f32, f32)>,
    pub(super) stride: usize,
    /// The spoken words, one per segment, spelled and capitalized as written
    /// where a written transcript maps onto them. Punctuation is not among
    /// them: it is heard as the pause and melody of the word before it.
    pub(super) tokens: Vec<usize>,
    pub(super) words: Vec<Range<usize>>,
    /// The written transcript, punctuation included, as the text model reads
    /// it; `spoken_at[i]` is the written word that spoken word `i` is.
    pub(super) written: Vec<usize>,
    pub(super) written_words: Vec<Range<usize>>,
    pub(super) spoken_at: Vec<usize>,
    /// The transcript in the character head's alphabet.
    pub(super) chars: Vec<u32>,
}

impl Prepared {
    /// One TTS question in twenty, by its id, is never trained on.
    pub(super) fn tts_held_out(&self) -> bool {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        self.id.hash(&mut h);
        h.finish() % 20 == 0
    }

    /// `None` when the transcript's words do not map one to one onto the spoken
    /// ones, or a word falls outside the audio.
    pub(super) fn new(
        u: &Utterance,
        tok: &Utf8Tokenizer,
        stride: usize,
        length: Option<(usize, usize)>,
    ) -> Option<Self> {
        let (samples, rate) = match length {
            Some(l) => l,
            None => Clip::length(&u.audio).ok()?,
        };
        if rate != AUDIO_SR {
            return None;
        }
        let t_in = samples / AUDIO_HOP;
        let segments = WordSegments::from_word_times(&u.times(), t_in / stride);
        let spoken: Vec<&str> = u.words.iter().map(|w| w.text.as_str()).collect();
        let n = spoken.len();
        let chars = CtcAlphabet::encode(&spoken.join(" "))?;
        let (raw, written, spoken_at) = u
            .written
            .as_deref()
            .and_then(|w| Written(&tok.to_tokens(w)).spelled(&spoken))
            .unwrap_or_else(|| {
                let raw = tok.to_tokens(&u.text());
                (raw.clone(), raw, (0..n).collect())
            });
        let words = Written(&raw).words();
        // Faster than anyone speaks: the transcript is not this audio's.
        let plausible = n as f32 <= MAX_WORDS_PER_SECOND * (samples as f32 / AUDIO_SR as f32);
        (n >= 2 && n <= AUDIO_MAX_WORDS && plausible && words.len() == n && segments.len() == n).then(|| Self {
            index: 0,
            id: u.id.clone(),
            speaker: u.speaker.clone(),
            audio: u.audio.clone(),
            t_in,
            segments,
            times: u.times(),
            stride,
            tokens: raw.iter().map(|&t| t as usize).collect(),
            words,
            written_words: Written(&written).words(),
            written: written.iter().map(|&t| t as usize).collect(),
            spoken_at,
            chars,
        })
    }

    /// `[t_in, AUDIO_FEATS]`, normalized by `stats`.
    pub(super) fn features(&self, stats: &FeatureStats, augment: Option<&Augment>) -> Vec<f32> {
        self.features_at(stats, augment, 1.0, None).0
    }

    /// The features with the audio played `speed` times as fast, and this item
    /// with its length and word timings stretched to match; its words laid out
    /// from `times` (seconds, as recorded) in place of its own when given.
    pub(super) fn features_at(
        &self,
        stats: &FeatureStats,
        augment: Option<&Augment>,
        speed: f32,
        times: Option<&[(f32, f32)]>,
    ) -> (Vec<f32>, Prepared) {
        let mut clip = Clip::read_at(&self.audio, AUDIO_SR)
            .unwrap_or_else(|e| panic!("{}: {e}", self.audio.display()));
        let mut item = self.clone();
        if let Some(times) = times {
            let segments = WordSegments::from_word_times(times, self.t_in / self.stride);
            if segments.len() == self.segments.len() {
                (item.segments, item.times) = (segments, times.to_vec());
            }
        }
        if speed != 1.0 {
            let fast = Augment::speed(&clip.samples, AUDIO_SR, speed);
            let t_in = fast.len() / AUDIO_HOP;
            let times: Vec<(f32, f32)> = item.times.iter().map(|&(a, b)| (a / speed, b / speed)).collect();
            let segments = WordSegments::from_word_times(&times, t_in / self.stride);
            // Played too fast for every word to keep a frame: as recorded.
            if segments.len() == item.segments.len() {
                clip.samples = fast;
                (item.t_in, item.segments, item.times) = (t_in, segments, times);
            }
        }
        if let Some(a) = augment {
            a.apply(&mut clip.samples);
        }
        let mut feats = LogMel::new().utterance(&clip.samples);
        assert_eq!(
            feats.len(),
            item.t_in * AUDIO_FEATS,
            "{}: length differs from its header",
            self.audio.display()
        );
        stats.apply(&mut feats);
        (feats, item)
    }

    pub(super) fn seconds(&self) -> f64 {
        (self.t_in * AUDIO_HOP) as f64 / AUDIO_SR as f64
    }
}

/// Audio lengths `(samples, rate)` by file, kept in `<AUDIO_DATA>/lengths.tsv`:
/// reading a hundred thousand FLAC headers off a hard disk takes a quarter of
/// an hour, the file a second.
pub(super) struct AudioLengths(HashMap<PathBuf, (usize, usize)>);

impl AudioLengths {
    pub(super) fn path() -> PathBuf {
        PathBuf::from(AUDIO_DATA).join("lengths.tsv")
    }

    pub(super) fn load() -> Self {
        let text = std::fs::read_to_string(Self::path()).unwrap_or_default();
        Self(
            text.lines()
                .filter_map(|l| {
                    let mut f = l.split('\t');
                    let path = PathBuf::from(f.next()?);
                    Some((path, (f.next()?.parse().ok()?, f.next()?.parse().ok()?)))
                })
                .collect(),
        )
    }

    pub(super) fn get(&self, audio: &PathBuf) -> Option<(usize, usize)> {
        self.0.get(audio).copied()
    }

    /// Adds what was not known yet and rewrites the file if anything was.
    pub(super) fn update<'a>(&mut self, found: impl Iterator<Item = (&'a PathBuf, &'a Option<(usize, usize)>)>) {
        let before = self.0.len();
        for (path, l) in found {
            if let Some(l) = l {
                self.0.entry(path.clone()).or_insert(*l);
            }
        }
        if self.0.len() == before {
            return;
        }
        let mut out = String::new();
        for (path, (samples, rate)) in &self.0 {
            out.push_str(&format!("{}\t{samples}\t{rate}\n", path.display()));
        }
        let tmp = Self::path().with_extension("tsv.tmp");
        if std::fs::write(&tmp, out).and_then(|()| std::fs::rename(&tmp, Self::path())).is_err() {
            eprintln!("could not write {}", Self::path().display());
        }
    }
}
