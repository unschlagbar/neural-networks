//! The per-window scratch the model keeps across windows, and the temp cache's slot sizes.

use super::Hierarchical;
use super::backbone::BbSpan;
use crate::checkpoint::BlockKind;
use crate::config::WORDS_PER_SEQ;
use crate::gpu::arena::TrainingCache;
use crate::gpu::mlstm::FUSED_MAX_L;
use crate::gpu::temp::{self, TempCache};
use crate::gpu::word_groups::{DecoderGroups, EncoderGroups, GroupCap, GroupIds};
use crate::gpu::{Buf, GTensor, Gpu};

/// Per-window state the model keeps across windows: the word grouping (see
/// [`crate::gpu::word_groups`]) and the encoder's output buffer.
pub(super) struct Scratch {
    pub(super) enc: EncoderGroups,
    pub(super) dec: DecoderGroups,
    /// Every word's encoder output, one row per word — allocated at the largest window
    /// (`WORDS_PER_SEQ`) and presented at the current one's `dw`. Rewritten in full
    /// each window, so it is never cleared between them.
    pub(super) word_embeds: GTensor<f32>,
    /// The encoder stack's ping-pong pair for the group currently running: one holds
    /// the block's input, the other its output, and they swap after every block.
    pub(super) enc_rect: [GTensor<f32>; 2],
    pub(super) head: DecHead,
    /// The backbone context's gradient, `[WORDS_PER_SEQ, HC]`. Lent to the window
    /// that computes it and handed back after the backbone backward.
    pub(super) d_o: Option<GTensor<f32>>,
    /// Per-slice partial tables of the char-table gradient scatter.
    pub(super) scatter_part: Buf,
}

/// The decoder head of the group being decoded, each at the widest group's rows.
pub(super) struct DecHead {
    /// `dec_norm`'s output: the head's input and the norm's own `y`.
    pub(super) hdn: GTensor<f32>,
    /// `hdn`'s gradient, then the gathered char-row gradient.
    pub(super) d_hdn: GTensor<f32>,
    /// The head's logits before the softcap, then their gradient.
    pub(super) raw: GTensor<f32>,
    pub(super) capped: GTensor<f32>,
    pub(super) d_capped: GTensor<f32>,
    pub(super) row_loss: GTensor<f32>,
}

impl Scratch {
    pub(super) fn new(gpu: &Gpu, hc: usize, vocab: usize, group_cap: usize) -> Self {
        let rows = GroupCap(group_cap).max_rows();
        let rect = [rows, hc];
        // Uninit: a window writes every row it presents before reading one.
        let t = |dims: &[usize]| GTensor::uninit(gpu, dims);
        Self {
            enc: EncoderGroups::new(),
            dec: DecoderGroups::new(),
            word_embeds: t(&[WORDS_PER_SEQ, hc]),
            enc_rect: [t(&rect), t(&rect)],
            head: DecHead {
                hdn: t(&rect),
                d_hdn: t(&rect),
                raw: t(&[rows, vocab]),
                capped: t(&[rows, vocab]),
                d_capped: t(&[rows, vocab]),
                row_loss: t(&[rows]),
            },
            d_o: Some(t(&[WORDS_PER_SEQ, hc])),
            scatter_part: Buf::new(),
        }
    }

    /// Device bytes this holds for the whole run, independent of the window.
    pub(super) fn fixed_bytes(&self) -> usize {
        let h = &self.head;
        [
            &self.word_embeds,
            &self.enc_rect[0],
            &self.enc_rect[1],
            &h.hdn,
            &h.d_hdn,
            &h.raw,
            &h.capped,
            &h.d_capped,
            &h.row_loss,
        ]
        .into_iter()
        .chain(&self.d_o)
        .map(|t| t.capacity() * size_of::<f32>())
        .sum()
    }

    /// Present both halves of the encoder pair at one group's rectangle.
    pub(super) fn fit_rect(&mut self, dims: &[usize]) {
        for t in self.enc_rect.iter_mut() {
            t.shrink_to(dims);
        }
    }

    /// `(live, spare)` — two `&mut` into the same array need a split, so it is done
    /// once here rather than at every call site.
    pub(super) fn rect_pair(&mut self) -> (&mut GTensor<f32>, &mut GTensor<f32>) {
        let (live, spare) = self.enc_rect.split_at_mut(1);
        (&mut live[0], &mut spare[0])
    }
}

/// The backbone sweep's own buffers, owned by the model so a window allocates none of
/// them: each is reused while it fits (see [`Buf`]).
#[derive(Default)]
pub(super) struct BackboneBufs {
    /// `[dw, WH]` — `bb_front`'s output, the first block's input.
    pub(super) bb_in: Buf,
    /// `[dw, WH]` — the last block's output, written one chunk's rows at a time.
    /// `bb_back`'s input, which its backward reads again for `dW`.
    pub(super) bb_out: Buf,
    /// `[dw, HC]` — the context handed to the decoder.
    pub(super) o: Buf,
    /// `[1, len, WH]` — the pair the blocks between the first and the last alternate
    /// between, in both directions.
    pub(super) hb: [Buf; 2],
    /// `[dw, WH]` — the gradient at the last block's output.
    pub(super) d_bb_out: Buf,
    /// `[dw, WH]` — the gradient at the first block's input.
    pub(super) d_bb_in: Buf,
    /// `[dw, HC]` — the gradient at the word embeddings, for the encoder backward.
    pub(super) d_embeds: Buf,
}

/// The backbone forward's outputs, handed to the decoder and then to the backward.
pub(super) struct BackboneFwd {
    /// Chunk spans over the word axis; a single full-length span when unchunked.
    pub(super) spans: Vec<BbSpan>,
    /// Rows of the largest chunk — what the backbone's pool has to hold.
    pub(super) rows_max: usize,
    pub(super) bufs: BackboneBufs,
}

impl BackboneFwd {
    /// `[dw, HC]` context, one row per word — the decoder's slot-0 injection.
    pub(super) fn o(&self) -> &GTensor<f32> {
        self.bufs.o.expect("backbone forward wrote o")
    }
}

impl Hierarchical {
    /// The per-window scratch and temp cache, built on first use. A window hands
    /// them back through `self.scratch` / `self.cache` when it ends.
    pub(super) fn take_window_scratch(&mut self, gpu: &Gpu) -> (Scratch, TrainingCache) {
        let hc = self.cfg.hc;
        let sc = self.scratch.take().unwrap_or_else(|| {
            let sc = Scratch::new(gpu, hc, self.dec_head.output_size(), self.group_cap());
            self.dec_norm.reserve(gpu, GroupCap(self.group_cap()).max_rows());
            if self.flags.mem {
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                println!(
                    "  fixed scratch: tensors {:.2} MiB, group ids {:.2} MiB \
                     (+{:.2} MiB pinned host)",
                    mib(sc.fixed_bytes()),
                    mib(GroupIds::BYTES_PER_SIDE),
                    mib(GroupIds::BYTES_PER_SIDE),
                );
            }
            sc
        });
        let cache = self.cache.take().unwrap_or_else(|| {
            let c = TrainingCache::new(
                gpu,
                self.temp_slot_elems(),
                self.temp_small_elems(),
                self.temp_chunk_elems(),
            );
            if self.flags.mem {
                let kib = |e: usize| e as f64 * 4.0 / 1024.0;
                println!(
                    "  temp slots: {} x {:.2} MiB + {} x {:.0} KiB + {} x {:.2} MiB \
                     = {:.2} MiB",
                    temp::SLOTS,
                    kib(c.temps.slot_elems()) / 1024.0,
                    temp::SMALL_SLOTS,
                    kib(c.temps.small_slot_elems()),
                    temp::CHUNK_SLOTS,
                    kib(c.temps.chunk_slot_elems()) / 1024.0,
                    c.temps.bytes() as f64 / (1 << 20) as f64,
                );
            }
            c
        });
        // Every temporary of the previous window must have been released with it.
        cache.temps.assert_drained("window start");
        (sc, cache)
    }

    /// `f32` elements per temp slot: the widest temporary any of the three stages can
    /// present, at *this instance's* caps. See [`crate::gpu::temp`].
    pub(super) fn temp_slot_elems(&self) -> usize {
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let enc_rows = GroupCap(self.group_cap()).max_rows();
        let bb_rows = self.bb_rows_max();
        let enc_heads = 16.min(hc);
        let enc_dqk = (hc / enc_heads).max(1);
        TempCache::widest(enc_rows, hc, enc_heads, enc_dqk, 0)
            .max(TempCache::widest(bb_rows, wh, self.cfg.heads, self.cfg.dqk, 0))
            .max(TempCache::widest(
                enc_rows,
                hc,
                enc_heads,
                enc_dqk,
                self.cfg.vocab,
            ))
            .max(self.kron_temp_elems(enc_rows, bb_rows))
    }

    /// The widest KronLSTM per-chunk temporary of any stage ([`TempCache::widest_kron`]):
    /// the backbone runs one sequence of up to `bb_rows` words, the char stages
    /// groups of `enc_rows` rows of up to `MAX_WORD_BYTES + 1` steps.
    pub(super) fn kron_temp_elems(&self, enc_rows: usize, bb_rows: usize) -> usize {
        let heads = |blocks: &[BlockKind]| {
            blocks
                .iter()
                .filter_map(|k| match k {
                    BlockKind::KronLstm { heads, .. } => Some(*heads),
                    _ => None,
                })
                .max()
        };
        let bb = heads(&self.layout.backbone)
            .map_or(0, |h| TempCache::widest_kron(bb_rows, bb_rows, h));
        let char_heads = heads(&self.layout.encoder).max(heads(&self.layout.decoder));
        let chars = char_heads.map_or(0, |h| {
            (1..=crate::config::MAX_WORD_BYTES + 1)
                .map(|t| TempCache::widest_kron(enc_rows, t, h))
                .max()
                .unwrap_or(0)
        });
        bb.max(chars)
    }

    /// `f32` elements per **chunk-state** temp slot. See [`TempCache::widest_chunk`].
    pub(super) fn temp_chunk_elems(&self) -> usize {
        // The cells cap the chunk at `FUSED_MAX_L` (`MLstm::fused_chunk`).
        let l = crate::config::MLSTM_CHUNK.min(FUSED_MAX_L);
        let enc_rows = GroupCap(self.group_cap()).max_rows();
        let enc_tmax = crate::config::MAX_WORD_BYTES + 1;
        let bb_rows = self.bb_rows_max();
        let (hc, wh) = (self.cfg.hc, self.cfg.wh);
        let eh = 16.min(hc);
        let tmin = 1 + usize::from(crate::config::ENC_W_EOS);
        // A word that fits one chunk runs stateless and takes no chunk slot.
        let enc = (tmin..=enc_tmax)
            .filter(|&t| t > l)
            .map(|t| TempCache::widest_chunk(enc_rows, t, eh, hc / eh, hc / eh, l))
            .max()
            .unwrap_or(0);
        enc.max(TempCache::widest_chunk(
            bb_rows,
            bb_rows,
            self.cfg.heads,
            self.cfg.dqk,
            wh / self.cfg.heads,
            l,
        ))
    }

    /// `f32` elements per **small** temp slot, at this instance's caps. See
    /// [`TempCache::widest_small`].
    pub(super) fn temp_small_elems(&self) -> usize {
        let enc_rows = GroupCap(self.group_cap()).max_rows();
        let bb_rows = self.bb_rows_max();
        TempCache::widest_small(enc_rows, 16).max(TempCache::widest_small(bb_rows, self.cfg.heads))
    }
}
