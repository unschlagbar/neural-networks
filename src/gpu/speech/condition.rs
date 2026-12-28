//! What the speech decoder hears of the text model, per spoken word: the
//! backbone's context before the word (what the character decoder reads to
//! write it) and the text encoder's embedding of the word, both `hc` wide,
//! from a frozen model reading the transcript.

use std::range::Range;

use crate::audio::speakers::SpeakerCorpus;
use crate::gpu::Gpu;
use crate::gpu::hierarchical::{Hierarchical, Window};
use crate::segment::word_ends;
use crate::tokenizer_utf8::{END_TOKEN, Utf8Tokenizer};

pub struct WordConditions<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a mut Hierarchical,
    tok: Utf8Tokenizer,
}

impl<'a> WordConditions<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a mut Hierarchical) -> Self {
        model.set_forward_only(true);
        Self {
            gpu,
            model,
            tok: Utf8Tokenizer::new(),
        }
    }

    pub fn width(&self) -> usize {
        self.model.cfg.hc
    }

    /// Words per packed window: many utterances share one backbone sweep,
    /// each a document of its own.
    const PACK_WORDS: usize = 2048;

    /// `[words + 1, 2 · hc]` for each `(text, words)` (see `Spoken::cond`),
    /// or `None` where the text model cuts the text into other words. Each
    /// text reads as a document of its own, opened by `<END>` so its first
    /// word has a context; the `<END>` embedding stands for the silence
    /// after the last word. Every row is scaled to unit RMS.
    pub fn of(&mut self, items: &[(&str, usize)]) -> Vec<Option<Vec<f32>>> {
        let mut out = Vec::with_capacity(items.len());
        let mut pack: Vec<(usize, Vec<u16>, Vec<u32>)> = Vec::new();
        let mut words = 0;
        for &(text, n) in items {
            let raw = self.tok.to_tokens(text);
            let ends = word_ends(&raw);
            if ends.len() != n {
                self.flush(&mut pack, &mut out);
                words = 0;
                out.push(None);
                continue;
            }
            if words + n + 1 > Self::PACK_WORDS {
                self.flush(&mut pack, &mut out);
                words = 0;
            }
            words += n + 1;
            pack.push((n, raw, ends));
        }
        self.flush(&mut pack, &mut out);
        out
    }

    /// Runs the packed texts as one window and appends their conditions.
    fn flush(&mut self, pack: &mut Vec<(usize, Vec<u16>, Vec<u32>)>, out: &mut Vec<Option<Vec<f32>>>) {
        if pack.is_empty() {
            return;
        }
        let (mut tokens, mut spans, mut starts) = (Vec::new(), Vec::new(), Vec::new());
        for (_, raw, ends) in pack.iter() {
            starts.push(spans.len());
            let base = tokens.len();
            tokens.push(END_TOKEN as usize);
            spans.push(Range::from(base..base + 1));
            tokens.extend(raw.iter().map(|&t| t as usize));
            let mut start = base + 1;
            for &e in ends {
                spans.push(Range::from(start..base + 1 + e as usize));
                start = base + 1 + e as usize;
            }
        }
        // A last `<END>` so the final text's last word is read, not only
        // decoded from.
        let base = tokens.len();
        tokens.push(END_TOKEN as usize);
        spans.push(Range::from(base..base + 1));
        let embeds = self.model.encode_embeds(self.gpu, &tokens, &spans).to_host(self.gpu).data;
        self.model.record_state();
        self.model.set_doc_starts(&starts[1..]);
        let skip = vec![false; spans.len() - 1];
        self.model.eval_window(self.gpu, Window::new(&tokens, &spans).mask(Some(&skip)));
        let contexts = self.model.take_state().to_host(self.gpu).data;
        let hc = self.width();
        for ((n, _, _), &at) in pack.iter().zip(&starts) {
            let mut c = Vec::with_capacity((n + 1) * 2 * hc);
            for j in 1..=*n {
                c.extend_from_slice(&contexts[(at + j - 1) * hc..(at + j) * hc]);
                c.extend_from_slice(&embeds[(at + j) * hc..(at + j + 1) * hc]);
            }
            c.extend_from_slice(&contexts[(at + n) * hc..(at + n + 1) * hc]);
            c.extend_from_slice(&embeds[at * hc..(at + 1) * hc]);
            // The backbone's context runs at magnitudes near 100: every row
            // to unit RMS, so the decoder's projections start in range.
            for row in c.chunks_exact_mut(hc) {
                let rms = (row.iter().map(|x| x * x).sum::<f32>() / hc as f32).sqrt().max(1e-6);
                row.iter_mut().for_each(|x| *x /= rms);
            }
            out.push(Some(c));
        }
        pack.clear();
    }

    /// Attaches every utterance's conditions; returns how many utterances
    /// got none.
    pub fn attach(&mut self, corpus: &mut SpeakerCorpus) -> usize {
        corpus.cond = self.width();
        let t = std::time::Instant::now();
        let items: Vec<(String, usize)> = corpus.utterances_mut().map(|u| (u.text.clone(), u.word_ends.len())).collect();
        let refs: Vec<(&str, usize)> = items.iter().map(|(t, n)| (t.as_str(), *n)).collect();
        let conds = self.of(&refs);
        println!("  conditions: {} utterances in {:.0?}", conds.len(), t.elapsed());
        let mut missing = 0;
        for (u, c) in corpus.utterances_mut().zip(conds) {
            missing += c.is_none() as usize;
            u.cond = c.unwrap_or_default();
        }
        missing
    }
}
