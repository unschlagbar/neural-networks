//! CPU inference for the hierarchical model, loaded from a v2 checkpoint.

#[cfg(feature = "cuda")]
pub mod audio_sample;
pub(crate) mod layers;
mod load;
mod nucleus;
mod scratch;
pub mod sampling;

use std::io;
use std::range::Range;

use crate::checkpoint::{self, ModelCfg, Seen};
use crate::segment;
use crate::tokenizer_utf8::{BYTE_TOKENS, TOOL_CLOSE_TOKEN, TOOL_OPEN_TOKEN, Utf8Tokenizer};

use layers::{Linear, RmsRows, Stage};
use load::Load;
pub use nucleus::Nucleus;
use scratch::Scratch;

/// Words encoded together; bounds the encoder's per-row state.
const ENCODE_BATCH: usize = 64;

/// Consecutive empty words (`[W]` straight after a word start) before sampling
/// gives up.
const MAX_EMPTY_WORDS: usize = 16;

/// Summed NLL (nats) over a window's scored decoder rows.
#[derive(Default, Debug, Clone, Copy)]
pub struct Score {
    pub nll: f64,
    pub rows: usize,
    pub words: usize,
}

/// The hierarchical model plus the conversation its backbone has read.
pub struct Hierarchical {
    pub cfg: ModelCfg,
    pub step: usize,
    pub seen: Seen,
    pub vocab_size: usize,
    tokenizer: Utf8Tokenizer,
    /// tied char table `[vocab, hc]`
    table: Vec<f32>,
    encoder: Stage,
    bb_front: Linear,
    backbone: Stage,
    bb_back: Linear,
    decoder: Stage,
    dec_norm: Vec<f32>,
    head: Linear,
    /// The next word's first decoder input: the backbone's output for the last
    /// word it read.
    ctx: Vec<f32>,
    /// One row in the backbone, and one in the decoder.
    bb_x: Vec<f32>,
    dec_x: Vec<f32>,
    /// The last decoder step's capped logits.
    logits: Vec<f32>,
    scratch: Scratch,
}

impl Hierarchical {
    pub fn load(path: &str) -> io::Result<Self> {
        let r = checkpoint::Reader::open(path)
            .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
        let checkpoint::Header {
            cfg,
            layout,
            step,
            seen,
            ..
        } = r.header.clone();
        let tokenizer = Utf8Tokenizer::new();
        if cfg.w_token != tokenizer.w_token() as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{path}: checkpoint [W] token {} differs from the tokenizer's {}",
                    cfg.w_token,
                    tokenizer.w_token()
                ),
            ));
        }
        let mut l = Load {
            r,
            path: path.to_string(),
        };
        let (hc, wh) = (cfg.hc, cfg.wh);
        let table = l.next(&[cfg.vocab, hc])?;
        let encoder = l.stage(&layout.encoder, hc)?;
        let bb_front = l.linear(hc, wh)?;
        let backbone = l.stage(&layout.backbone, wh)?;
        let bb_back = l.linear(wh, hc)?;
        let decoder = l.stage(&layout.decoder, hc)?;
        let dec_norm = l.next(&[hc])?;
        let head = l.linear(hc, cfg.vocab)?;
        l.r.finish()
            .map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))?;
        Ok(Self {
            cfg,
            step: step as usize,
            seen,
            vocab_size: cfg.vocab,
            tokenizer,
            table,
            encoder,
            bb_front,
            backbone,
            bb_back,
            decoder,
            dec_norm,
            head,
            ctx: vec![0.0; hc],
            bb_x: vec![0.0; wh],
            dec_x: vec![0.0; hc],
            logits: vec![0.0; cfg.vocab],
            scratch: Scratch::default(),
        })
    }

    fn embed(&self, tok: usize) -> &[f32] {
        &self.table[tok * self.cfg.hc..(tok + 1) * self.cfg.hc]
    }

    /// Forget everything the backbone has read.
    pub fn reset(&mut self) {
        self.backbone.restart(1);
        self.ctx.fill(0.0);
    }

    /// Every word's `e_w` (`[n, hc]`): its chars then `[W]`, read out at `[W]`.
    pub fn encode(&mut self, words: &[&[u16]]) -> Vec<f32> {
        let hc = self.cfg.hc;
        let w_tok = self.cfg.w_token;
        let mut out = vec![0.0; words.len() * hc];
        let mut x = vec![0.0; words.len().min(ENCODE_BATCH) * hc];
        for (batch, dst) in words.chunks(ENCODE_BATCH).zip(out.chunks_mut(ENCODE_BATCH * hc)) {
            let rows = batch.len();
            let steps = batch.iter().map(|w| w.len()).max().unwrap_or(0) + 1;
            let x = &mut x[..rows * hc];
            self.encoder.restart(rows);
            for t in 0..steps {
                for (r, w) in batch.iter().enumerate() {
                    let tok = w.get(t).map_or(w_tok, |&c| c as usize);
                    x[r * hc..(r + 1) * hc].copy_from_slice(self.embed(tok));
                }
                self.encoder.step(x, rows, &mut self.scratch);
                for (r, w) in batch.iter().enumerate() {
                    if w.len() == t {
                        dst[r * hc..(r + 1) * hc].copy_from_slice(&x[r * hc..(r + 1) * hc]);
                    }
                }
            }
        }
        out
    }

    /// Step the backbone on one word embedding, leaving its output in `ctx`.
    fn advance(&mut self, e_w: &[f32]) {
        let tmp = &mut self.scratch;
        let x = self.bb_x.as_mut_slice();
        self.bb_front.forward(e_w, 1, x, &mut tmp.cell.partial);
        self.backbone.step(x, 1, tmp);
        self.bb_back.forward(x, 1, &mut self.ctx, &mut tmp.cell.partial);
    }

    fn encode_advance(&mut self, word: &[u16]) {
        let e = self.encode(&[word]);
        self.advance(&e);
    }

    /// Encode `tokens` into the backbone without resetting it. They must start on a
    /// word border, which every turn border of a formatted chat is.
    pub fn feed(&mut self, tokens: &[u16]) {
        let mut words = Vec::new();
        let mut start = 0;
        for e in segment::word_ends(tokens) {
            let w = &tokens[start..e as usize];
            start = e as usize;
            if !w.is_empty() {
                words.push(w);
            }
        }
        self.feed_words(&words);
    }

    fn feed_words(&mut self, words: &[&[u16]]) {
        let e = self.encode(words);
        for e_w in e.chunks_exact(self.cfg.hc) {
            self.advance(e_w);
        }
    }

    /// [`feed`](Self::feed) for words given as embeddings (`[n, hc]`, e.g. heard
    /// through the audio encoder): every row steps the backbone once.
    pub fn feed_embeddings(&mut self, embeds: &[f32]) {
        for e_w in embeds.chunks_exact(self.cfg.hc) {
            self.advance(e_w);
        }
    }

    /// Teacher-forced NLL of one window, one word at a time: the reference the
    /// batched GPU `eval_loss` is checked against. Word 0 is read only; word `j`
    /// is decoded from the backbone's output after word `j - 1` as its chars
    /// then `[W]`. A document's first word and the `<END>` before it are not
    /// scored, and the backbone restarts from zero at the first word.
    pub fn score(&mut self, tokens: &[u16], words: &[Range<usize>], doc_starts: &[usize]) -> Score {
        self.reset();
        let w_tok = self.cfg.w_token;
        let mut s = Score::default();
        let mut e = Vec::new();
        for (j, w) in words.iter().enumerate() {
            let word = &tokens[w.start..w.end];
            if j > 0 && !doc_starts.contains(&j) && !doc_starts.contains(&(j + 1)) {
                self.decoder.restart(1);
                let mut x = self.ctx.clone();
                for target in word.iter().map(|&t| t as usize).chain([w_tok]) {
                    let logits = self.decode_step(&x);
                    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
                    s.nll += lse - logits[target] as f64;
                    s.rows += 1;
                    if target != w_tok {
                        x.copy_from_slice(self.embed(target));
                    }
                }
                s.words += 1;
            }
            if doc_starts.contains(&j) {
                self.reset();
            }
            if j + 1 < words.len() {
                e.clear();
                e.extend(self.encode(&[word]));
                self.advance(&e);
            }
        }
        s
    }

    /// One decoder step from `x`, returning the capped logits.
    fn decode_step(&mut self, x: &[f32]) -> &[f32] {
        let h = self.dec_x.as_mut_slice();
        h.copy_from_slice(x);
        self.decoder.step(h, 1, &mut self.scratch);
        h.rms_norm(&self.dec_norm, self.cfg.hc);
        let partial = &mut self.scratch.cell.partial;
        self.head.forward(h, 1, &mut self.logits, partial);
        let cap = self.cfg.cap;
        for v in &mut self.logits {
            *v = cap * (*v / cap).tanh();
        }
        &self.logits
    }

    /// Continue `prefix`. Its last word may be cut off (`fn ma`), so it is
    /// teacher-forced as the start of the first generated word rather than encoded.
    pub fn sample(
        &mut self,
        prefix: &[u16],
        max_len: usize,
        temperature: f32,
        top_p: f32,
        callback: impl FnMut(u16) -> bool,
    ) -> Vec<u16> {
        self.reset();
        let (complete, tail) = segment::split_prefix(prefix);
        let mut tail = tail.to_vec();
        if complete.is_empty() {
            // Seed a word context from the tail, or a random byte.
            if tail.is_empty() {
                tail.push(rand::random_range(0..BYTE_TOKENS) as u16);
            }
            let seed = std::mem::take(&mut tail);
            self.encode_advance(&seed);
        } else {
            self.feed_words(&complete);
        }
        self.generate(tail, max_len, temperature, top_p, callback)
    }

    /// Continue the words given as embeddings (`[n, hc]`).
    pub fn sample_from_embeddings(
        &mut self,
        embeds: &[f32],
        max_len: usize,
        temperature: f32,
        top_p: f32,
        callback: impl FnMut(u16) -> bool,
    ) -> Vec<u16> {
        self.reset();
        self.feed_embeddings(embeds);
        self.generate(Vec::new(), max_len, temperature, top_p, callback)
    }

    /// Sample words from `ctx`, teacher-forcing `forced` as the first one's start.
    fn generate(
        &mut self,
        forced: Vec<u16>,
        max_len: usize,
        temperature: f32,
        top_p: f32,
        mut callback: impl FnMut(u16) -> bool,
    ) -> Vec<u16> {
        let w_tok = self.cfg.w_token;
        let mut forced = forced.into_iter();
        let mut out = Vec::with_capacity(max_len);
        let mut word: Vec<u16> = Vec::new();
        let mut empty_words = 0;
        self.decoder.restart(1);
        let mut x = self.ctx.clone();
        let nucleus = Nucleus::new(temperature, top_p);
        loop {
            let logits = self.decode_step(&x);
            let (tok, was_forced) = match forced.next() {
                Some(t) => (t, true),
                None => (nucleus.sample(logits) as u16, false),
            };
            if tok as usize == w_tok {
                if word.is_empty() {
                    empty_words += 1;
                    if empty_words > MAX_EMPTY_WORDS {
                        break;
                    }
                } else {
                    self.encode_advance(&word);
                    word.clear();
                    empty_words = 0;
                }
                self.decoder.restart(1);
                x.copy_from_slice(&self.ctx);
                continue;
            }
            if !was_forced {
                out.push(tok);
                if out.len() >= max_len || !callback(tok) {
                    break;
                }
            }
            word.push(tok);
            x.copy_from_slice(self.embed(tok as usize));
        }
        out
    }

    /// Reset, read the formatted `prompt` (its trailing `<SEP>` included) and
    /// generate the reply.
    pub fn sample_chat(
        &mut self,
        prompt: &[u16],
        max_len: usize,
        temperature: f32,
        tool_temperature: f32,
        top_p: f32,
        callback: impl FnMut(u16) -> bool,
    ) -> Vec<u16> {
        self.reset();
        self.feed(prompt);
        if prompt.is_empty() {
            self.encode_advance(&[rand::random_range(0..BYTE_TOKENS) as u16]);
        }
        self.continue_chat(max_len, temperature, tool_temperature, top_p, callback)
    }

    /// Generate one reply from what the backbone has read, until `<END>`. The
    /// reply's words are encoded as the model closes them with `[W]`, and the
    /// closing `<END>` too, so the state afterwards has read the whole exchange.
    pub fn continue_chat(
        &mut self,
        max_len: usize,
        temperature: f32,
        tool_temperature: f32,
        top_p: f32,
        mut callback: impl FnMut(u16) -> bool,
    ) -> Vec<u16> {
        let w_tok = self.cfg.w_token;
        let end_tok = self.tokenizer.end_token();
        let mut out = Vec::with_capacity(max_len);
        let mut word: Vec<u16> = Vec::new();
        let mut empty_words = 0;
        let mut in_tool = false;
        self.decoder.restart(1);
        let mut x = self.ctx.clone();
        loop {
            let logits = self.decode_step(&x);
            let temp = if in_tool { tool_temperature } else { temperature };
            let tok = Nucleus::new(temp, top_p).sample(logits) as u16;
            match tok {
                TOOL_OPEN_TOKEN => in_tool = true,
                TOOL_CLOSE_TOKEN => in_tool = false,
                _ => {}
            }
            if tok == end_tok {
                break;
            }
            if tok as usize == w_tok {
                if word.is_empty() {
                    empty_words += 1;
                    if empty_words > MAX_EMPTY_WORDS {
                        break;
                    }
                } else {
                    self.encode_advance(&word);
                    word.clear();
                    empty_words = 0;
                }
                self.decoder.restart(1);
                x.copy_from_slice(&self.ctx);
                continue;
            }
            out.push(tok);
            if out.len() >= max_len || !callback(tok) {
                break;
            }
            word.push(tok);
            x.copy_from_slice(self.embed(tok as usize));
        }
        if !word.is_empty() {
            self.encode_advance(&word);
        }
        self.encode_advance(&[end_tok]);
        out
    }
}


#[cfg(test)]
#[path = "../tests/infer.rs"]
mod tests;
