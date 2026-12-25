//! Running one window: the public entry points and the five phases in order.

use super::Hierarchical;
use super::decoder::WordScore;
use super::stack::StackState;
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;
use std::mem;
use std::range::Range;

/// Backbone input supplied from outside the text encoder.
pub enum Given<'a> {
    /// Every row (`[words − 1, HC]`), replacing the encoder: the backbone's input for
    /// every word but the last, which nothing after it is predicted from. The text
    /// encoder takes no part; the second tensor, when there is a backward, receives
    /// the gradient that would have reached it. Every other stage accumulates its
    /// gradient as usual: a caller training only what produced the rows simply never
    /// steps this model.
    All(&'a GTensor<f32>, Option<&'a mut GTensor<f32>>),
    /// The rows `rows` (word indices, each below `words − 1`) from `embeds`,
    /// the rest from the encoder: some words heard rather than read. `d`, when
    /// there is a backward, receives their gradient; the encoder trains on the
    /// others.
    Rows {
        embeds: &'a GTensor<f32>,
        rows: &'a [usize],
        d: Option<&'a mut GTensor<f32>>,
    },
}

/// One window to run: its text, and what changes how it is scored or fed.
pub struct Window<'a> {
    /// Char ids.
    pub tokens: &'a [usize],
    /// Each word's char range in `tokens`. Word 0 is encode-only.
    pub words: &'a [Range<usize>],
    /// One flag per decoded word (see [`mask`](Self::mask)).
    pub word_loss: Option<&'a [bool]>,
    /// Backbone input from outside the text encoder (see [`Given`]).
    pub given: Option<Given<'a>>,
}

impl<'a> Window<'a> {
    pub fn new(tokens: &'a [usize], words: &'a [Range<usize>]) -> Self {
        Self {
            tokens,
            words,
            word_loss: None,
            given: None,
        }
    }

    /// Score only the decoded words flagged `true`, one flag per decoded word (word
    /// `w` decodes `words[w + 1]`, so `word_loss.len() == words.len() - 1`). Every
    /// word is still encoded and decoded, since the backbone must read the prompt,
    /// but a masked word's decoder slots get CE mask 0, so no gradient flows from its
    /// tokens. The loss is the mean CE over the unmasked tokens. SFT's prompt mask.
    pub fn mask(mut self, word_loss: Option<&'a [bool]>) -> Self {
        self.word_loss = word_loss;
        self
    }

    pub fn given(mut self, given: Given<'a>) -> Self {
        self.given = Some(given);
        self
    }
}

/// Where the gradient of the backbone's input goes.
pub(super) enum Back<'a> {
    Encoder,
    Out(Option<&'a mut GTensor<f32>>),
    Split(&'a [usize], Option<&'a mut GTensor<f32>>),
}

impl Hierarchical {
    /// Forward + backward over one window; accumulates all grads and returns the
    /// mean decode cross-entropy. `tokens` are char ids; `words` are `(start, end)`
    /// char ranges. Word 0 is encode-only; words 1..n are decoded.
    pub fn forward_backward(&mut self, gpu: &Gpu, tokens: &[usize], words: &[Range<usize>]) -> f32 {
        // No stream sync after the window: the wait for its loss (`read_loss`) is the
        // per-window synchronization point the stream-ordered pool needs to reuse what
        // the window freed, and it leaves the backward queued, so the host prepares the
        // next window while the device finishes this one.
        self.run_window(gpu, Window::new(tokens, words), true)
    }

    /// [`forward_backward`](Self::forward_backward) of a [`Window`] that may carry a
    /// loss mask and backbone input from outside the text encoder. Synchronizes the
    /// stream before returning.
    pub fn train_window(&mut self, gpu: &Gpu, window: Window) -> f32 {
        let loss = self.run_window(gpu, window, true);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// Forward-only evaluation of one window: the same encode → backbone → decode
    /// as [`forward_backward`](Self::forward_backward), stopping at the loss. No
    /// gradient is produced. Activations are released before returning.
    pub fn eval_loss(&mut self, gpu: &Gpu, tokens: &[usize], words: &[Range<usize>]) -> f32 {
        self.eval_window(gpu, Window::new(tokens, words))
    }

    /// [`eval_loss`](Self::eval_loss) of a [`Window`], as in
    /// [`train_window`](Self::train_window).
    pub fn eval_window(&mut self, gpu: &Gpu, window: Window) -> f32 {
        let loss = self.run_window(gpu, window, false);
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        loss
    }

    /// Forward-only scoring of the words flagged in `scored` (one flag per decoded
    /// word, as in [`forward_backward_masked`](Self::forward_backward_masked)): each
    /// one's NLL over its chars and closing `[W]`, and whether greedy decoding would
    /// spell it exactly. Only the flagged words are decoded. Sorted by word index.
    pub fn score_words(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        scored: &[bool],
    ) -> Vec<WordScore> {
        self.probe = Some(Vec::new());
        self.run_window(gpu, Window::new(tokens, words).mask(Some(scored)), false);
        self.drop_all_act(gpu);
        gpu.stream.synchronize().expect("stream sync");
        let mut out = self.probe.take().unwrap_or_default();
        out.sort_unstable_by_key(|s| s.word);
        out
    }

    /// The text encoder's embeddings of every word of `words` but the last,
    /// `[words.len() − 1, HC]` — what the backbone would read for them. Forward
    /// only; the encoder keeps no activations.
    pub fn encode_embeds(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
    ) -> GTensor<f32> {
        let hc = self.cfg.hc;
        let n = words.len().saturating_sub(1);
        let mut out = GTensor::zeros(gpu, &[n.max(1), hc]);
        if n == 0 {
            return out;
        }
        let (mut sc, cache) = self.take_window_scratch(gpu);
        self.encoder_forward(gpu, tokens, words, &mut sc, &cache);
        out.copy_from(gpu, &sc.word_embeds);
        self.scratch = Some(sc);
        self.cache = Some(cache);
        out
    }

    /// The five phases of a window, in order: encode the words, sweep the backbone,
    /// decode (forward, and backward when `grad`) per length group, unwind the
    /// backbone, unwind the encoder. Each phase is a method below; this is the order
    /// and the plumbing. With `grad` false it stops after the decode forward.
    pub(super) fn run_window(&mut self, gpu: &Gpu, window: Window, grad: bool) -> f32 {
        let Window {
            tokens,
            words,
            word_loss,
            given,
        } = window;
        let doc_starts = mem::take(&mut self.doc_starts);
        self.sweep_graphs.window_start();
        self.enc_stack.graphs.window_start();
        self.dec_stack.graphs.window_start();
        if words.len() < 2 {
            self.last_word_loss = 0.0;
            self.last_rows = 0;
            self.last_scored_words = 0;
            return 0.0;
        }

        let dw = words.len() - 1; // decoded words: word 0 is encode-only
        let packed_mask: Option<Vec<bool>> = (!doc_starts.is_empty()).then(|| {
            let mut m = word_loss.map_or_else(|| vec![true; dw], <[bool]>::to_vec);
            for &d in &doc_starts {
                for i in [d.checked_sub(1), d.checked_sub(2)].into_iter().flatten() {
                    if i < dw {
                        m[i] = false;
                    }
                }
            }
            m
        });
        let word_loss = packed_mask.as_deref().or(word_loss);
        self.timer.reset();
        self.timer.mark(gpu, "drain prev step");
        if self.flags.mem {
            self.log_window_shape(tokens, words);
        }

        let hc = self.cfg.hc;
        let (mut sc, cache) = self.take_window_scratch(gpu);

        let need = [true, grad];
        let ready = |st: &StackState| (0..2).all(|d| st.reserved[d] || !need[d]);
        if self.group_cap() != 0 && !(ready(&self.enc_stack) && ready(&self.dec_stack)) {
            self.reserve_stacks(gpu, &mut sc, &cache, grad);
        }
        let (enc_rows, d_given) = match given {
            Some(Given::All(embeds, d_out)) => {
                assert_eq!(
                    embeds.dims(),
                    [dw, hc],
                    "given embeddings must be [words - 1, HC]"
                );
                sc.word_embeds.shrink_to(&[dw, hc]);
                sc.word_embeds.copy_from(gpu, embeds);
                (0, Back::Out(d_out))
            }
            Some(Given::Rows { embeds, rows, d }) => {
                assert_eq!(
                    embeds.dims(),
                    [rows.len(), hc],
                    "one given row per listed word"
                );
                let enc_rows = self.encoder_forward(gpu, tokens, words, &mut sc, &cache);
                let mut all = sc.word_embeds.to_host(gpu).data;
                let given = embeds.to_host(gpu).data;
                for (i, &r) in rows.iter().enumerate() {
                    assert!(r < dw, "row {r} is past the last word the backbone reads");
                    all[r * hc..(r + 1) * hc].copy_from_slice(&given[i * hc..(i + 1) * hc]);
                }
                sc.word_embeds
                    .copy_from(gpu, &GTensor::from_host(gpu, &Tensor::new(&[dw, hc], all)));
                (enc_rows, Back::Split(rows, d))
            }
            None => (
                self.encoder_forward(gpu, tokens, words, &mut sc, &cache),
                Back::Encoder,
            ),
        };
        self.run_ahead.mark(gpu);
        let bb = self.backbone_forward(gpu, &sc.word_embeds, dw, &doc_starts, &cache);
        self.record_context(gpu, bb.o());
        self.run_ahead.mark(gpu);

        let bb_rows_max = bb.rows_max;
        let (mut d_o, dec_rows_max) =
            self.decode_groups(gpu, tokens, words, word_loss, bb.o(), &mut sc, &cache, grad);
        self.pull_context(gpu, bb.o(), d_o.as_mut());

        self.bb_bufs = match d_o {
            Some(d_o) => {
                let bufs = self.backbone_backward(gpu, bb, &sc.word_embeds, &d_o, dw, &cache);
                self.run_ahead.mark(gpu);
                sc.d_o = Some(d_o);
                let d_embeds = bufs.d_embeds.expect("backbone backward wrote d_embeds");
                match d_given {
                    Back::Out(Some(out)) => {
                        out.shrink_to(&[dw, hc]);
                        out.copy_from(gpu, d_embeds);
                    }
                    Back::Out(None) => {}
                    Back::Encoder => {
                        self.encoder_backward(gpu, d_embeds, &mut sc, &cache);
                    }
                    Back::Split(rows, d) => {
                        // The given rows' gradient leaves; the encoder gets the rest.
                        let mut all = d_embeds.to_host(gpu).data;
                        let mut out = vec![0.0; rows.len() * hc];
                        for (i, &r) in rows.iter().enumerate() {
                            out[i * hc..(i + 1) * hc].copy_from_slice(&all[r * hc..(r + 1) * hc]);
                            all[r * hc..(r + 1) * hc].fill(0.0);
                        }
                        if let Some(d) = d {
                            d.shrink_to(&[rows.len(), hc]);
                            d.copy_from(
                                gpu,
                                &GTensor::from_host(gpu, &Tensor::new(&[rows.len(), hc], out)),
                            );
                        }
                        let rest = GTensor::from_host(gpu, &Tensor::new(&[dw, hc], all));
                        self.encoder_backward(gpu, &rest, &mut sc, &cache);
                    }
                }
                bufs
            }
            None => bb.bufs,
        };

        self.scratch = Some(sc);
        if self.flags.mem {
            let (high, of) = cache.temps.high_water();
            let (shigh, sof) = cache.temps.small_high_water();
            let (chigh, cof) = cache.temps.chunk_high_water();
            println!("  temp peak: {high}/{of}  small {shigh}/{sof}  chunk {chigh}/{cof}");
        }
        self.cache = Some(cache);

        // Release pooled scratch far larger than this window needed.
        self.trim_pools(bb_rows_max, enc_rows, dec_rows_max);
        self.read_loss()
    }

    /// Wait for the loss [`decode_groups`](Self::decode_groups) queued for the host,
    /// and set the per-word metric from it. Called once the window's backward is
    /// queued too, so the device does not run dry while the host waits.
    pub(super) fn read_loss(&mut self) -> f32 {
        let ready = self
            .loss_ready
            .take()
            .expect("decode_groups queued the loss");
        ready.synchronize().expect("wait for the loss");
        let host = self
            .loss_host
            .as_ref()
            .expect("decode_groups allocated loss_host");
        let loss = host.as_slice().expect("loss_host")[0];
        self.last_word_loss =
            loss * (self.last_rows as f32) / (self.last_scored_words.max(1) as f32);
        loss
    }
}
