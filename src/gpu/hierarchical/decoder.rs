//! Phase 3: the per-word decoder, forward and back again per length group, and the loss.

use super::Hierarchical;
use super::distill::Distill;
use super::scratch::Scratch;
use super::stack::Stack;
use crate::gpu::arena::TrainingCache;
use crate::gpu::{GTensor, Gpu};
use std::range::Range;

/// Upload slots of a decoder group, in the order [`Hierarchical::decode_groups`] packs
/// them.
pub(super) mod dec_id {
    pub const WORDS: usize = 0;
    pub const CHAR_ROWS: usize = 1;
    pub const CHAR_IDS: usize = 2;
    pub const TARGETS: usize = 3;
    pub const MASK: usize = 4;
}

/// One word scored by [`Hierarchical::score_words`].
#[derive(Clone, Copy, Debug)]
pub struct WordScore {
    /// Index into the window's `words`.
    pub word: usize,
    /// Nats over the word's chars and its closing `[W]`.
    pub nll: f64,
    /// Every one of those rows has its target as the arg-max: greedy decoding
    /// spells exactly this word and ends it.
    pub greedy: bool,
    /// `nll` and `greedy` with the closing row also accepting `' '`: the word ends
    /// here, with or without a space after it. Whitespace attaches to the word
    /// before it, so this is the score of a word whose follower is unknown.
    pub nll_open: f64,
    pub greedy_open: bool,
}

impl Hierarchical {
    /// PHASE 3 — decode every word, forward and (when `grad`) straight back again,
    /// per length group.
    pub(super) fn decode_groups(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: Option<&[bool]>,
        o: &GTensor<f32>,
        sc: &mut Scratch,
        cache: &TrainingCache,
        grad: bool,
    ) -> (Option<GTensor<f32>>, usize) {
        let hc = self.cfg.hc;
        let dw = words.len() - 1;
        let word_on = |w: usize| word_loss.is_none_or(|m| m[w]);
        sc.dec.build(
            tokens,
            words,
            self.cfg.w_token,
            &word_on,
            self.group_cap(),
            self.probe.is_some(),
        );

        let (valid_rows, scored_words) = sc.dec.scored();
        let inv = 1.0 / (valid_rows.max(1) as f32);

        let mut acc = match self.loss_acc.take() {
            Some(a) => a,
            None => gpu.stream.alloc_zeros::<f32>(1).expect("alloc loss_acc"),
        };
        gpu.stream.memset_zeros(&mut acc).expect("zero loss_acc");

        let mut d_o = grad.then(|| {
            let mut d = sc.d_o.take().expect("the previous window handed d_o back");
            d.shrink_to(&[dw, hc]);
            d.zero_(gpu);
            d
        });
        let mut dec_rows_max = 0usize;
        for g in 0..sc.dec.len() {
            let (n_words, padded, tmax, rows, n_chars) = {
                let grp = sc.dec.group(g);
                // All six id lists in one pinned async upload.
                self.ids.upload(
                    gpu,
                    &[
                        grp.word_ids,
                        grp.char_rows,
                        grp.char_ids,
                        grp.targets,
                        grp.mask,
                    ],
                );
                (
                    grp.n_words(),
                    grp.padded,
                    grp.tmax,
                    grp.rows(),
                    grp.n_chars(),
                )
            };
            dec_rows_max = dec_rows_max.max(rows);
            self.build_decoder_input(gpu, sc, o, n_words, tmax, rows, n_chars);
            self.decoder_stack_forward(gpu, sc, n_words, padded, tmax, cache);
            if let Some(out) = self.probe.as_mut() {
                sc.dec
                    .group(g)
                    .score(&sc.head.capped.to_host(gpu).data, out);
            }

            let h = &mut sc.head;
            h.d_capped.shrink_to(h.capped.dims());
            h.row_loss.shrink_to(&[h.capped.rows()]);
            gpu.ce().masked_u32_into(
                &h.capped,
                &self.ids.list(dec_id::TARGETS),
                &self.ids.list(dec_id::MASK),
                inv,
                &mut h.d_capped,
                &mut h.row_loss,
                Some(&mut acc),
            );
            let backward = match &mut self.distill {
                Distill::Off => true,
                Distill::Record(out) => {
                    let mut t = GTensor::uninit(gpu, h.d_capped.dims());
                    t.copy_from(gpu, &h.d_capped);
                    out.push(t);
                    false
                }
                Distill::Apply(targets, alpha) => {
                    let mut t = targets
                        .pop_front()
                        .expect("fewer recorded decoder groups than this window has");
                    assert_eq!(
                        t.dims(),
                        h.d_capped.dims(),
                        "distillation group shapes differ"
                    );
                    gpu.elem().scale_(&mut t, -*alpha);
                    gpu.elem().add_assign(&mut h.d_capped, &t);
                    true
                }
            };

            self.timer.accum(gpu, "decoder fwd");

            if let (Some(d_o), true) = (d_o.as_mut(), backward) {
                self.decoder_stack_backward(gpu, sc, n_words, padded, tmax, cache);
                self.scatter_decoder_grads(gpu, sc, d_o, n_words, tmax, n_chars);
            }

            self.timer.accum(gpu, "decoder bwd");
            self.run_ahead.group_queued(gpu, g);
        }
        let host = self.loss_host.get_or_insert_with(|| {
            // SAFETY: written by the copy below before `read_loss` reads it.
            unsafe { gpu.context.alloc_pinned::<f32>(1) }.expect("alloc loss_host")
        });
        gpu.stream
            .memcpy_dtoh(&acc, host)
            .expect("queue the loss download");
        self.loss_ready = Some(
            gpu.stream
                .record_event(crate::gpu::Gpu::HOST_WAIT_EVENT)
                .expect("record the loss download"),
        );
        self.loss_acc = Some(acc);
        self.last_rows = valid_rows;
        self.last_scored_words = scored_words;
        self.timer.accum(gpu, "decoder loss readback");
        self.timer.flush();
        (d_o, dec_rows_max)
    }

    /// The decoder's `[rows, HC]` input, in `sc.enc_rect[0]`: zeros, then the backbone
    /// context scattered into each word's slot 0 and the previous char into every
    /// later slot. Padding words stay zero.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_decoder_input(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        o: &GTensor<f32>,
        n_g: usize,
        tmax: usize,
        rows: usize,
        n_chars: usize,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[rows, hc]);
        let dec_in = &mut sc.enc_rect[0];
        dec_in.zero_(gpu);
        gpu.rows()
            .unpack_u32(dec_in, o, &self.ids.list(dec_id::WORDS), tmax, 0, n_g);
        gpu.rows().route_u32(
            dec_in,
            &self.table,
            &self.ids.list(dec_id::CHAR_IDS),
            &self.ids.list(dec_id::CHAR_ROWS),
            n_chars,
        );
    }

    /// Decoder blocks → norm → head → softcap into `sc.head`: `hdn` (the head's `x`
    /// and the norm's own `y`) and the capped `[rows, vocab]` logits, which the softcap
    /// backward reads. The blocks run over the padded `[padded, tmax]` rectangle in
    /// `sc.enc_rect`, the rest over the real words.
    pub(super) fn decoder_stack_forward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        padded: usize,
        tmax: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[padded, tmax, hc]);
        self.run_stack(
            gpu,
            Stack::DecForward,
            sc,
            [padded, tmax],
            cache,
            |m, sc| {
                for blk in m.dec_blocks.iter_mut() {
                    let (live, spare) = sc.rect_pair();
                    blk.forward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
            },
        );
        let (rows, vocab) = (n_g * tmax, self.dec_head.output_size());
        let hd = GTensor::view(gpu, &sc.enc_rect[0].buf, 0, &[rows, hc]);
        let h = &mut sc.head;
        h.hdn.shrink_to(&[rows, hc]);
        self.dec_norm.forward(gpu, &hd, &mut h.hdn);
        h.raw.shrink_to(&[rows, vocab]);
        self.dec_head.forward_shared(gpu, &h.hdn, &mut h.raw);
        h.capped.shrink_to(&[rows, vocab]);
        gpu.elem().softcap_into(&h.raw, &mut h.capped, self.cfg.cap);
    }

    /// The mirror of [`decoder_stack_forward`](Self::decoder_stack_forward), from the
    /// capped logits' gradient in `sc.head.d_capped`, leaving the gradient of the
    /// decoder's padded `[rows, HC]` input in `sc.enc_rect[0]`.
    pub(super) fn decoder_stack_backward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        padded: usize,
        tmax: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        let h = &mut sc.head;
        gpu.elem()
            .softcap_bwd_into(&h.d_capped, &h.capped, &mut h.raw, self.cfg.cap);
        h.d_hdn.shrink_to(h.hdn.dims());
        self.dec_head
            .backward_with_x(gpu, &h.hdn, &h.raw, &mut h.d_hdn, 0.0, cache);
        // Padding words get a zero gradient, so they add nothing to the weights'.
        let rows = padded * tmax;
        sc.fit_rect(&[rows, hc]);
        sc.enc_rect[0].zero_(gpu);
        let mut d_hd = GTensor::view(gpu, &sc.enc_rect[0].buf, 0, &[n_g * tmax, hc]);
        self.dec_norm
            .backward(gpu, &sc.head.d_hdn, &sc.head.hdn, &mut d_hd, cache);
        drop(d_hd);
        sc.fit_rect(&[padded, tmax, hc]);
        self.run_stack(
            gpu,
            Stack::DecBackward,
            sc,
            [padded, tmax],
            cache,
            |m, sc| {
                for blk in m.dec_blocks.iter_mut().rev() {
                    let (live, spare) = sc.rect_pair();
                    blk.backward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
            },
        );
        sc.enc_rect[0].reshape_to(&[rows, hc]);
    }

    /// Route the decoder input's gradient to its two sources: slot-0 rows to `d_o`
    /// (the backbone context), char-slot rows to the tied table.
    pub(super) fn scatter_decoder_grads(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        d_o: &mut GTensor<f32>,
        n_g: usize,
        tmax: usize,
        n_chars: usize,
    ) {
        let hc = self.cfg.hc;
        let d_dec_in = &sc.enc_rect[0];
        gpu.rows()
            .pack_u32(d_o, d_dec_in, &self.ids.list(dec_id::WORDS), tmax, 0, n_g);
        let d_char = &mut sc.head.d_hdn;
        d_char.shrink_to(&[n_chars, hc]);
        gpu.embedding().gather_u32_into(
            d_char,
            d_dec_in,
            &self.ids.list(dec_id::CHAR_ROWS),
            n_chars,
            hc,
        );
        gpu.embedding().scatter_add_u32(
            &mut self.dtable,
            &self.ids.list(dec_id::CHAR_IDS),
            n_chars,
            d_char,
            hc,
            &mut sc.scatter_part,
        );
    }
}
