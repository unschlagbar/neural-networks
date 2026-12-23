//! Phases 2 and 4: the backbone over the word axis, cut into spans at chunk and document borders.

use super::Hierarchical;
use super::scratch::{BackboneBufs, BackboneFwd};
use crate::config::WORDS_PER_SEQ;
use crate::gpu::arena::TrainingCache;
use crate::gpu::block::Resets;
use crate::gpu::{Buf, GTensor, Gpu};
use std::mem;

/// One span of the backbone sweep: `len` word steps starting at word `c0`, cut at a
/// `BACKBONE_CHUNK` border that the recurrence carries straight across.
#[derive(Clone, Debug)]
pub(super) struct BbSpan {
    pub(super) c0: usize,
    pub(super) len: usize,
    /// Rows, local to the span, where a packed document begins.
    pub(super) resets: Vec<usize>,
}

impl BbSpan {
    /// `[(start, len), ...]` covering `n` rows in near-equal pieces of at most `chunk`.
    pub(super) fn tile(n: usize, chunk: usize) -> Vec<(usize, usize)> {
        if chunk >= n {
            return vec![(0, n)];
        }
        let pieces = n.div_ceil(chunk);
        let base = n / pieces;
        let extra = n % pieces; // the first `extra` pieces take one more row
        let mut out = Vec::with_capacity(pieces);
        let mut c0 = 0;
        for i in 0..pieces {
            let len = base + usize::from(i < extra);
            out.push((c0, len));
            c0 += len;
        }
        debug_assert_eq!(c0, n, "BbSpan::tile: pieces do not tile the rows");
        out
    }
}

impl Hierarchical {
    /// The word axis split into the spans the backbone sweeps, each carrying the
    /// document starts that fall inside it. A start at word 0 is not a reset row:
    /// `backbone_forward` gives it a fresh state by not resuming the previous window's.
    pub(super) fn backbone_spans(&self, dw: usize, doc_starts: &[usize]) -> Vec<BbSpan> {
        let chunk = self.bb_chunk_len(dw);
        let mut starts: Vec<usize> = doc_starts
            .iter()
            .copied()
            .filter(|&d| d > 0 && d < dw)
            .collect();
        starts.sort_unstable();
        starts.dedup();
        BbSpan::tile(dw, chunk)
            .into_iter()
            .map(|(c0, len)| BbSpan {
                c0,
                len,
                resets: starts
                    .iter()
                    .filter(|&&d| (c0..c0 + len).contains(&d))
                    .map(|&d| d - c0)
                    .collect(),
            })
            .collect()
    }

    /// Mark this window's reset rows in the device mask, cleared every window, so every
    /// span hands its blocks a mask whether or not a document starts inside it.
    pub(super) fn upload_resets(&mut self, gpu: &Gpu, spans: &[BbSpan]) {
        let (mask, base) = self.reset_mask.get_or_insert_with(|| {
            use cudarc::driver::DevicePtr;
            let m = gpu
                .stream
                .alloc_zeros::<i32>(WORDS_PER_SEQ)
                .expect("reset mask");
            let addr = m.device_ptr(&gpu.stream).0;
            (m, addr)
        });
        gpu.stream.memset_zeros(mask).expect("reset mask");
        for s in spans {
            for &r in &s.resets {
                let at = s.c0 + r;
                assert!(at < WORDS_PER_SEQ, "reset row {at} past the mask");
                // SAFETY: `at` is inside the mask's `WORDS_PER_SEQ` words.
                unsafe {
                    gpu.elem()
                        .memset_d32(*base + (at * size_of::<i32>()) as u64, 1, 1)
                };
            }
        }
    }

    /// `span`'s document starts, for its blocks' next call.
    pub(super) fn span_resets(&self, span: &BbSpan) -> Resets {
        let mask = match &self.reset_mask {
            Some((_, base)) => base + (span.c0 * size_of::<i32>()) as u64,
            None => 0,
        };
        Resets {
            rows: span.resets.clone(),
            mask,
        }
    }

    /// Hand every backbone block `span`'s document starts.
    pub(super) fn set_span_resets(&mut self, span: &BbSpan) {
        let r = self.span_resets(span);
        for blk in self.bb_blocks.iter_mut() {
            blk.set_resets(&r);
        }
    }

    /// PHASE 2 — autoregress the backbone over the word embeddings.
    pub(super) fn backbone_forward(
        &mut self,
        gpu: &Gpu,
        word_embeds: &GTensor<f32>,
        dw: usize,
        doc_starts: &[usize],
        cache: &TrainingCache,
    ) -> BackboneFwd {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let mut bufs = mem::take(&mut self.bb_bufs);
        let bb_in = bufs.bb_in.get(gpu, &[dw, wh]);
        self.bb_front.forward_shared(gpu, word_embeds, bb_in);
        let resume = self.stateful && mem::take(&mut self.continues) && !doc_starts.contains(&0);
        let spans = self.backbone_spans(dw, doc_starts);
        let rows_max = spans.iter().map(|s| s.len).max().unwrap_or(0);
        self.reserve_offload(gpu, &spans);
        self.upload_resets(gpu, &spans);

        let carry = spans.len() > 1 || self.stateful;
        for blk in self.bb_blocks.iter_mut() {
            blk.set_carry(carry);
            if resume {
                blk.reset_caches(gpu);
            } else {
                blk.reset_state(gpu);
            }
        }
        let bb_out = bufs.bb_out.get(gpu, &[dw, wh]);
        let [hb_a, hb_b] = &mut bufs.hb;
        let ends = [bb_in.dev_addr(gpu), bb_out.dev_addr(gpu)];
        let plan = self.sweep_plan(gpu, false, ends, [hb_a, hb_b], &spans, rows_max, cache);
        self.run_sweep(gpu, plan, |m| {
            m.bb_forward_spans(gpu, &spans, bb_in, bb_out, [hb_a, hb_b], cache)
        });
        let o = bufs.o.get(gpu, &[dw, hc]);
        self.bb_back.forward_shared(gpu, bb_out, o);
        self.timer.mark(gpu, "backbone fwd");
        self.flags.hash(gpu, "bb_in", bufs.bb_in.expect("bb_in"));
        self.flags.hash(gpu, "o", bufs.o.expect("o"));
        BackboneFwd {
            spans,
            rows_max,
            bufs,
        }
    }

    /// Every span's forward through the backbone blocks, `bb_in` to `bb_out`, the
    /// blocks in between alternating over `hb`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bb_forward_spans(
        &mut self,
        gpu: &Gpu,
        spans: &[BbSpan],
        bb_in: &GTensor<f32>,
        bb_out: &GTensor<f32>,
        [hb_a, hb_b]: [&mut Buf; 2],
        cache: &TrainingCache,
    ) {
        let wh = self.cfg.wh;
        let last = self.bb_blocks.len() - 1;
        for span in spans {
            let (c0, len) = (span.c0, span.len);
            self.set_span_resets(span);
            let src = GTensor::view(gpu, &bb_in.buf, c0 * wh, &[1, len, wh]);
            let mut dst = GTensor::view(gpu, &bb_out.buf, c0 * wh, &[1, len, wh]);
            let (mut cur, mut nxt) = (hb_a.get(gpu, &[1, len, wh]), hb_b.get(gpu, &[1, len, wh]));
            for (i, blk) in self.bb_blocks.iter_mut().enumerate() {
                let x = if i == 0 { &src } else { &*cur };
                if i == last {
                    blk.forward(gpu, x, &mut dst, cache);
                } else {
                    blk.forward(gpu, x, nxt, cache);
                    mem::swap(&mut cur, &mut nxt);
                }
            }
        }
    }

    /// PHASE 4 — unwind the backbone, returning its buffers with the word-embedding
    /// gradient in `d_embeds`, for the encoder backward.
    pub(super) fn backbone_backward(
        &mut self,
        gpu: &Gpu,
        bb: BackboneFwd,
        word_embeds: &GTensor<f32>,
        d_o: &GTensor<f32>,
        dw: usize,
        cache: &TrainingCache,
    ) -> BackboneBufs {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let BackboneFwd {
            spans, mut bufs, ..
        } = bb;
        let d_bb_out = bufs.d_bb_out.get(gpu, &[dw, wh]);
        self.bb_back
            .backward_with_x(gpu, bufs.bb_out.expect("bb_out"), d_o, d_bb_out, 0.0, cache);

        let d_bb_in = bufs.d_bb_in.get(gpu, &[dw, wh]);
        if !spans.is_empty() {
            for blk in self.bb_blocks.iter_mut() {
                blk.reset_bptt(gpu);
            }
        }
        let rows_max = spans.iter().map(|s| s.len).max().unwrap_or(0);
        let ends = [d_bb_out.dev_addr(gpu), d_bb_in.dev_addr(gpu)];
        let [hb_a, hb_b] = &mut bufs.hb;
        let plan = self.sweep_plan(gpu, true, ends, [hb_a, hb_b], &spans, rows_max, cache);
        self.run_sweep(gpu, plan, |m| {
            for span in spans.iter().rev() {
                let (c0, len) = (span.c0, span.len);
                m.set_span_resets(span);
                let d_hb = GTensor::view(gpu, &d_bb_out.buf, c0 * wh, &[1, len, wh]);
                let mut dst = GTensor::view(gpu, &d_bb_in.buf, c0 * wh, &[1, len, wh]);
                m.bb_blocks_backward(gpu, &d_hb, &mut dst, &mut bufs.hb, cache);
            }
        });
        let d_embeds = bufs.d_embeds.get(gpu, &[dw, hc]);
        self.bb_front
            .backward_with_x(gpu, word_embeds, d_bb_in, d_embeds, 0.0, cache);
        self.timer.mark(gpu, "backbone bwd");
        bufs
    }

    /// One chunk's `[1, len, WH]` gradient `d_out` down through the backbone blocks, into
    /// `dst`. `hb` is the pair the blocks in between alternate between.
    pub(super) fn bb_blocks_backward(
        &mut self,
        gpu: &Gpu,
        d_out: &GTensor<f32>,
        dst: &mut GTensor<f32>,
        hb: &mut [Buf; 2],
        cache: &TrainingCache,
    ) {
        let dims = d_out.dims();
        let [hb_a, hb_b] = hb;
        let (mut cur, mut nxt) = (hb_a.get(gpu, dims), hb_b.get(gpu, dims));
        let last = self.bb_blocks.len() - 1;
        for i in (0..self.bb_blocks.len()).rev() {
            let dy = if i == last { d_out } else { &*cur };
            if i == 0 {
                self.bb_blocks[0].backward(gpu, dy, dst, cache);
            } else {
                self.bb_blocks[i].backward(gpu, dy, nxt, cache);
                mem::swap(&mut cur, &mut nxt);
            }
        }
    }
}
