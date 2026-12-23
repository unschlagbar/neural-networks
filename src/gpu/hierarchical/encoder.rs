//! Phases 1 and 5: the per-word encoder, forward and backward, one length group at a time.

use super::Hierarchical;
use super::scratch::Scratch;
use super::stack::Stack;
use crate::gpu::arena::TrainingCache;
use crate::gpu::{GTensor, Gpu};
use std::range::Range;

/// Upload slots of an encoder group, in the order [`Hierarchical::encoder_forward`]
/// packs them.
pub(super) mod enc_id {
    pub const IDS: usize = 0;
    pub const WORDS: usize = 1;
}

impl Hierarchical {
    /// Run one encoder group's rectangle through the block stack, leaving the result in
    /// `sc.enc_rect` at `[rows, HC]`. The group's id rectangle must already be uploaded to
    /// [`enc_id::IDS`].
    pub(super) fn encoder_stack_forward(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        n_g: usize,
        tmax: usize,
        rows: usize,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        sc.fit_rect(&[n_g, tmax, hc]);
        gpu.embedding().gather_u32_into(
            &mut sc.enc_rect[0],
            &self.table,
            &self.ids.list(enc_id::IDS),
            rows,
            hc,
        );
        self.run_stack(gpu, Stack::EncForward, sc, [n_g, tmax], cache, |m, sc| {
            for blk in m.encoder.blocks.iter_mut() {
                let (live, spare) = sc.rect_pair();
                blk.forward(gpu, live, spare, cache);
                sc.enc_rect.swap(0, 1);
            }
        });
        sc.enc_rect[0].reshape_to(&[rows, hc]);
    }

    /// PHASE 1 — encode every word, one dense rectangle per length group, into
    /// `sc.word_embeds` (`[dw, HC]`, one row per word).
    pub(super) fn encoder_forward(
        &mut self,
        gpu: &Gpu,
        tokens: &[usize],
        words: &[Range<usize>],
        sc: &mut Scratch,
        cache: &TrainingCache,
    ) -> usize {
        let hc = self.cfg.hc;
        let dw = words.len() - 1;
        sc.enc
            .build(tokens, words, self.cfg.w_token, self.group_cap());
        let enc_rows = sc.enc.rows_max();

        self.timer.accum(gpu, "  enc plan (host)");

        let covered: usize = (0..sc.enc.len()).map(|g| sc.enc.group(g).n_words()).sum();
        assert_eq!(covered, dw, "encoder groups cover {covered} of {dw} words");
        sc.word_embeds.shrink_to(&[dw, hc]);

        for g in 0..sc.enc.len() {
            let (n_words, padded, tmax, rows) = {
                let grp = sc.enc.group(g);
                self.ids.upload(gpu, &[grp.ids, grp.words]);
                (grp.n_words(), grp.padded, grp.tmax, grp.rows())
            };
            self.timer.accum(gpu, "  enc upload");
            self.encoder_stack_forward(gpu, sc, padded, tmax, rows, cache);
            self.timer.accum(gpu, "  enc stack fwd");
            // Each word's [W]-step row, moved to its window slot.
            gpu.rows().pack_u32(
                &mut sc.word_embeds,
                &sc.enc_rect[0],
                &self.ids.list(enc_id::WORDS),
                tmax,
                tmax - 1,
                n_words,
            );
        }
        self.timer.accum(gpu, "  enc readout");
        self.timer.flush();
        self.timer.mark(gpu, "encoder fwd");
        self.flags.hash(gpu, "word_embeds", &sc.word_embeds);
        enc_rows
    }

    /// PHASE 5 — unwind the encoder, one group at a time, re-forwarding each.
    pub(super) fn encoder_backward(
        &mut self,
        gpu: &Gpu,
        d_word_embeds: &GTensor<f32>,
        sc: &mut Scratch,
        cache: &TrainingCache,
    ) {
        let hc = self.cfg.hc;
        for g in 0..sc.enc.len() {
            let (n_words, padded, tmax, rows) = {
                let grp = sc.enc.group(g);
                // This group's three id lists in one pinned async upload.
                self.ids.upload(gpu, &[grp.ids, grp.words]);
                (grp.n_words(), grp.padded, grp.tmax, grp.rows())
            };
            self.encoder_stack_forward(gpu, sc, padded, tmax, rows, cache);

            // Padding words get a zero gradient, so they add nothing to the weights'.
            sc.fit_rect(&[rows, hc]);
            sc.enc_rect[0].zero_(gpu);
            gpu.rows().unpack_u32(
                &mut sc.enc_rect[0],
                d_word_embeds,
                &self.ids.list(enc_id::WORDS),
                tmax,
                tmax - 1,
                n_words,
            );
            sc.fit_rect(&[padded, tmax, hc]);
            self.run_stack(
                gpu,
                Stack::EncBackward,
                sc,
                [padded, tmax],
                cache,
                |m, sc| {
                    for blk in m.encoder.blocks.iter_mut().rev() {
                        let (live, spare) = sc.rect_pair();
                        blk.backward(gpu, live, spare, cache);
                        sc.enc_rect.swap(0, 1);
                    }
                },
            );
            sc.enc_rect[0].reshape_to(&[rows, hc]);
            gpu.embedding().scatter_add_u32(
                &mut self.dtable,
                &self.ids.list(enc_id::IDS),
                n_words * tmax,
                &sc.enc_rect[0],
                hc,
                &mut sc.scatter_part,
            );
        }
        self.timer.mark(gpu, "encoder bwd");
    }
}
