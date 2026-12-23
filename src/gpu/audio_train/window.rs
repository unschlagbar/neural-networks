//! The text model's windows around heard utterances: a document of written text with heard words in it.

use super::prepared::Prepared;
use super::text::{Tokens, Written};
use crate::config::AUDIO_CONTEXT_WORDS;
use std::range::Range;

/// A run of utterances as one document of written text, with the utterances
/// at positions `heard` as their spoken words. `heard` pairs each of those
/// words' window index with its row in the encoder's embeddings (the heard
/// utterances' words in order).
pub(super) struct Document {
    pub(super) tokens: Vec<usize>,
    pub(super) words: Vec<Range<usize>>,
    pub(super) heard: Vec<(usize, usize)>,
}

impl Document {
    pub(super) fn new(items: &[&Prepared], heard: &[usize]) -> Option<Self> {
        let mut raw: Vec<u16> = Vec::new();
        let (mut expected, mut heard_words, mut embed_row) = (0, Vec::new(), 0);
        let mut ended = false;
        for (k, p) in items.iter().enumerate() {
            let is_heard = heard.contains(&k);
            let toks = if is_heard { &p.tokens } else { &p.written };
            if !raw.is_empty() {
                raw.push(b' ' as u16);
            }
            let first = raw.len();
            raw.extend(toks.iter().map(|&c| c as u16));
            if first > 0 && !ended && !Tokens(toks).starts_with_pronoun_i() {
                raw[first] = (raw[first] as u8).to_ascii_lowercase() as u16;
            }
            ended = p
                .written
                .iter()
                .rev()
                .find(|&&c| !(c as u8).is_ascii_whitespace())
                .is_some_and(|&c| matches!(c as u8, b'.' | b'!' | b'?'));
            let n = if is_heard { p.words.len() } else { p.written_words.len() };
            if is_heard {
                heard_words.extend((0..n).map(|j| (expected + j, embed_row + j)));
                embed_row += n;
            }
            expected += n;
        }
        let words = Written(&raw).words();
        (words.len() == expected).then(|| Self {
            tokens: raw.iter().map(|&c| c as usize).collect(),
            words,
            heard: heard_words,
        })
    }

    /// The bytes `span` of the document `text` as written text, with each of
    /// `takes` (in order, inside `span`) heard in place of the sentence at its
    /// range. `None` when a take's words do not stay whole words in the text
    /// around them.
    pub(super) fn voice(text: &str, span: std::ops::Range<usize>, takes: &[(&Prepared, Range<usize>)]) -> Option<Self> {
        let mut raw: Vec<u16> = Vec::new();
        let mut starts = Vec::new();
        let mut cursor = span.start;
        for (p, r) in takes {
            raw.extend(text[cursor..r.start].bytes().map(u16::from));
            starts.push(raw.len());
            raw.extend(p.tokens.iter().map(|&c| c as u16));
            cursor = r.end;
        }
        raw.extend(text[cursor..span.end].bytes().map(u16::from));
        let words = Written(&raw).words();
        let (mut heard, mut embed_row) = (Vec::new(), 0);
        for ((p, _), &at) in takes.iter().zip(&starts) {
            let w = words.iter().position(|w| w.start == at)?;
            for (j, pw) in p.words.iter().enumerate() {
                (words.get(w + j)?.start == at + pw.start).then_some(())?;
                heard.push((w + j, embed_row + j));
            }
            embed_row += p.words.len();
        }
        Some(Self {
            tokens: raw.iter().map(|&c| c as usize).collect(),
            words,
            heard,
        })
    }
}

/// The text model's window around one utterance: `prefix` words of the
/// chapter's transcript before it, its own `audio` words, which the backbone
/// reads from the audio encoder, and `cont` words of transcript after it.
pub(super) struct Window {
    pub(super) tokens: Vec<usize>,
    pub(super) words: Vec<Range<usize>>,
    pub(super) teacher_tokens: Vec<usize>,
    pub(super) teacher_words: Vec<Range<usize>>,
    pub(super) map: Vec<usize>,
    pub(super) prefix: usize,
    pub(super) audio: usize,
    pub(super) cont: usize,
}

impl Window {
    /// Up to `AUDIO_CONTEXT_WORDS` words from the end of the written text
    /// `prev` and up to `after` from the start of `next` around `p`; `p` alone
    /// when joining moves a word border.
    pub(super) fn new(prev: Option<&[usize]>, p: &Prepared, next: Option<&[usize]>, after: usize) -> Self {
        let as_u16 = |t: &[usize]| -> Vec<u16> { t.iter().map(|&c| c as u16).collect() };
        let blank = |c: &usize| (*c as u8).is_ascii_whitespace();
        let prev = prev.map(|t| {
            let end = t.iter().rposition(|c| !blank(c)).map_or(0, |i| i + 1);
            (&t[..end], t[end..].contains(&(b'\n' as usize)))
        });
        let next = next.map(|t| &t[t.iter().position(|c| !blank(c)).unwrap_or(t.len())..]);
        let prev_words = prev
            .map(|(t, _)| Written(&as_u16(t)).words())
            .unwrap_or_default();
        let next_words = next
            .map(|t| Written(&as_u16(t)).words())
            .unwrap_or_default();
        let before = prev_words.len().min(AUDIO_CONTEXT_WORDS);
        let after = next_words.len().min(after);
        let (mut student, mut teacher): (Vec<u16>, Vec<u16>) = (Vec::new(), Vec::new());
        let mut push = |s: &[usize], t: &[usize], broke: bool| {
            let inside = !teacher.is_empty();
            let ended = broke
                || teacher
                    .iter()
                    .rev()
                    .find(|&&c| !(c as u8).is_ascii_whitespace())
                    .is_some_and(|&c| matches!(c as u8, b'.' | b'!' | b'?'));
            for (raw, toks) in [(&mut student, s), (&mut teacher, t)] {
                if raw.last().is_some_and(|&c| !(c as u8).is_ascii_whitespace()) {
                    raw.push(b' ' as u16);
                }
                let first = raw.len();
                raw.extend(toks.iter().map(|&c| c as u16));
                if inside && !ended && !Tokens(toks).starts_with_pronoun_i() {
                    if let Some(c) = raw.get_mut(first) {
                        *c = (*c as u8).to_ascii_lowercase() as u16;
                    }
                }
            }
        };
        let mut broke = false;
        if let Some((t, b)) = prev.filter(|_| before > 0) {
            let tail = &t[prev_words[prev_words.len() - before].start..];
            push(tail, tail, false);
            broke = b;
        }
        push(&p.tokens, &p.written, broke);
        if let Some(t) = next.filter(|_| after > 0) {
            let head = &t[..next_words[after - 1].end];
            push(head, head, false);
        }
        let (words, teacher_words) = (Written(&student).words(), Written(&teacher).words());
        if words.len() != before + p.words.len() + after
            || teacher_words.len() != before + p.written_words.len() + after
        {
            return Self {
                tokens: p.tokens.clone(),
                words: p.words.clone(),
                teacher_tokens: p.written.clone(),
                teacher_words: p.written_words.clone(),
                map: p.spoken_at.clone(),
                prefix: 0,
                audio: p.words.len(),
                cont: 0,
            };
        }
        let map = (0..before)
            .chain(p.spoken_at.iter().map(|&i| before + i))
            .chain((0..after).map(|j| before + p.written_words.len() + j))
            .collect();
        Self {
            tokens: student.iter().map(|&t| t as usize).collect(),
            words,
            teacher_tokens: teacher.iter().map(|&t| t as usize).collect(),
            teacher_words,
            map,
            prefix: before,
            audio: p.words.len(),
            cont: after,
        }
    }

    /// `mask` over the student's predictions as the same predictions of the
    /// teacher; the teacher's own predictions of punctuation are not scored.
    pub(super) fn teacher_mask(&self, mask: &[bool]) -> Vec<bool> {
        let mut out = vec![false; self.teacher_words.len() - 1];
        for (w, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            out[self.map[w + 1] - 1] = true;
        }
        out
    }

    /// Words the decoder predicts: every one but the first.
    pub(super) fn decoded(&self) -> usize {
        self.words.len() - 1
    }

    /// Backbone rows read from the audio: every word of the utterance, the last
    /// only when text follows it (a window's last word is never read).
    pub(super) fn audio_rows(&self) -> usize {
        if self.cont > 0 { self.audio } else { self.audio - 1 }
    }

    /// Decoded word `w` predicts word `w + 1` from the backbone's state after
    /// word `w`. Trained once the audio has begun; before it the encoder takes
    /// no part.
    pub(super) fn train_mask(&self) -> Option<Vec<bool>> {
        (self.prefix > 0).then(|| (0..self.decoded()).map(|w| w >= self.prefix).collect())
    }

    /// Predictions of the utterance's own words from its audio.
    pub(super) fn audio_mask(&self) -> Vec<bool> {
        let end = self.prefix + self.audio;
        (0..self.decoded())
            .map(|w| w >= self.prefix && w + 1 < end)
            .collect()
    }

    /// The prediction of the first word after the utterance: from the state
    /// the audio alone leaves, where a continuation starts.
    pub(super) fn next_mask(&self) -> Vec<bool> {
        let end = self.prefix + self.audio;
        (0..self.decoded()).map(|w| w + 1 == end).collect()
    }

    /// Predictions of the text after the utterance.
    pub(super) fn cont_mask(&self) -> Vec<bool> {
        let end = self.prefix + self.audio;
        (0..self.decoded()).map(|w| w + 1 >= end).collect()
    }
}
