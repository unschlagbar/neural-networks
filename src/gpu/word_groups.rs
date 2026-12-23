//! Host-side word grouping and id rectangles for the encoder and decoder stages.

use super::hierarchical::WordScore;
use std::range::Range;

use cudarc::driver::{CudaEvent, CudaSlice, CudaView, PinnedHostSlice};

use super::Gpu;
use crate::config::{GROUP_MAX_ROWS, MAX_WORD_BYTES, WORDS_PER_SEQ};

/// Tallest rectangle a group can have: a word's bytes plus its closing `[W]` step.
const MAX_TMAX: usize = MAX_WORD_BYTES + 1;

/// Slots (rectangle cells) one window can need at the default cap: `len + 1` per word,
/// plus each length's padded last chunk.
const MAX_SLOTS: usize = WORDS_PER_SEQ * MAX_TMAX + MAX_WORD_BYTES * GROUP_MAX_ROWS;

/// Sizes a length's last chunk may be padded to, in sixteenths of a full chunk: a
/// length has at most 16 shapes, and padding costs ~1/32 chunk per length. A single
/// shape (padding to the full chunk) cost 10% of a window in padded rows.
const PAD_STEPS: u32 = 16;

/// Elements one [`GroupIds`] upload can ever need, so its staging
/// buffers are allocated once at this size and never grow: the decoder's six lists for
/// one group, at the largest rectangle a window can produce. Four are per-slot
/// (`char_rows`/`char_ids` hold one char per slot bar each word's first), two are
/// per-word. An uncapped config puts the whole window in one group, so the bound is
/// the window's, not `max_rows`'.
pub const MAX_GROUP_IDS: usize = 4 * MAX_SLOTS + 2 * WORDS_PER_SEQ;

/// A group's row budget: the most cells one rectangle may hold (`0` = uncapped).
#[derive(Clone, Copy, Debug)]
pub struct GroupCap(pub usize);

impl GroupCap {
    /// Words in a full chunk of `tmax`-wide rows (the cap non-zero).
    fn chunk_words(self, tmax: usize) -> usize {
        (self.0 / tmax).max(1)
    }

    /// The height a chunk of `words` words is padded to, `chunk` being a full chunk's.
    fn padded_words(words: usize, chunk: usize) -> usize {
        words.next_multiple_of(chunk.div_ceil(PAD_STEPS as usize)).min(chunk)
    }

    /// Every `[words, tmax]` rectangle a group can have under the cap (non-zero),
    /// padding included: what the encoder and decoder stacks have to be ready for.
    pub fn rectangles(self) -> Vec<[usize; 2]> {
        let mut out = Vec::new();
        for tmax in 2..=MAX_TMAX {
            let chunk = self.chunk_words(tmax);
            let mut sizes: Vec<usize> = (1..=chunk).map(|w| Self::padded_words(w, chunk)).collect();
            sizes.dedup();
            out.extend(sizes.into_iter().map(|w| [w, tmax]));
        }
        out
    }

    /// Rows the widest rectangle the cap allows, so a buffer sized to it fits every
    /// group of every window. A cap is a row budget that converts to a word count,
    /// but a rectangle is never narrower than a single word, so `tmax` is the floor
    /// and a cap below it does not shrink the rectangle further.
    pub const fn max_rows(self) -> usize {
        match self.0 {
            0 => MAX_SLOTS,
            cap if cap < MAX_TMAX => MAX_TMAX,
            cap => cap,
        }
    }
}

/// One rectangle: a run of same-length words, and where its cells live.
#[derive(Clone, Copy, Default)]
struct Group {
    /// First of this group's rows in [`Grouping::order`].
    first: u32,
    /// Words in the group.
    words: u32,
    /// The rectangle's height in words: `words` plus padding words, whose cells hold
    /// id 0 and mask 0.
    padded: u32,
    /// Rectangle width: the group's word length plus the `[W]` step.
    tmax: u32,
    /// First cell of this group's `[words, tmax]` rectangle in the flat arenas.
    slot: u32,
}

impl Group {
    fn rows(&self) -> usize {
        (self.padded * self.tmax) as usize
    }

    fn word_span(&self) -> std::ops::Range<usize> {
        self.first as usize..(self.first + self.words) as usize
    }

    fn slot_span(&self) -> std::ops::Range<usize> {
        self.slot as usize..self.slot as usize + self.rows()
    }
}

/// A window's words ordered by length and cut into rectangles.
struct Grouping {
    /// Window word index per rectangle row, ascending by word length.
    order: Vec<u32>,
    groups: Vec<Group>,
    /// Cells across every group.
    slots: usize,
}

impl Grouping {
    fn new() -> Self {
        Self {
            order: vec![0; WORDS_PER_SEQ],
            // A cap of one row per group puts every word in its own rectangle.
            groups: Vec::with_capacity(WORDS_PER_SEQ),
            slots: 0,
        }
    }

    /// `max_rows` is the largest rectangle a group may reach before it is split into
    /// equal pieces, or `0` for no cap. See [`crate::config::GROUP_MAX_ROWS`].
    fn build(&mut self, lens: &[usize], max_rows: usize) {
        assert!(
            lens.len() <= WORDS_PER_SEQ,
            "window of {} words exceeds WORDS_PER_SEQ ({WORDS_PER_SEQ})",
            lens.len()
        );
        self.groups.clear();

        let mut starts = [0u32; MAX_TMAX + 1];
        for &l in lens {
            starts[l + 1] += 1;
        }
        for l in 1..starts.len() {
            starts[l] += starts[l - 1];
        }
        let mut cursor = starts;
        for (w, &l) in lens.iter().enumerate() {
            self.order[cursor[l] as usize] = w as u32;
            cursor[l] += 1;
        }

        self.slots = 0;
        for len in 1..=MAX_WORD_BYTES {
            let (first, end) = (starts[len], starts[len + 1]);
            let words = end - first;
            if words == 0 {
                continue;
            }
            let tmax = len as u32 + 1;
            // Fixed chunks, so a length always runs at the same shapes (its graphs
            // replay); only the last chunk is padded.
            let chunk = match max_rows {
                0 => words,
                cap => GroupCap(cap).chunk_words(tmax as usize) as u32,
            };

            let mut row = first;
            while row < end {
                let words = chunk.min(end - row);
                let padded = GroupCap::padded_words(words as usize, chunk as usize) as u32;
                self.groups.push(Group {
                    first: row,
                    words,
                    padded,
                    tmax,
                    slot: self.slots as u32,
                });
                self.slots += (padded * tmax) as usize;
                row += words;
            }
        }
    }

    /// Rewrite `order` from indices into the `lens` it was built from to `ids[i]`,
    /// for a grouping built over a subset of the window's words.
    fn remap(&mut self, ids: &[usize]) {
        for o in &mut self.order[..ids.len()] {
            *o = ids[*o as usize] as u32;
        }
    }

    /// Window word index per row of group `g`.
    fn words(&self, g: usize) -> &[u32] {
        &self.order[self.groups[g].word_span()]
    }
}

/// A `[words, tmax]` encoder rectangle: the ids to embed and the rows to read `e_w`
/// from.
pub struct EncGroup<'a> {
    /// Window word index per row — where this group's `e_w` rows scatter back to.
    pub words: &'a [u32],
    /// Rectangle width, `word_len + 1`.
    pub tmax: usize,
    /// Rectangle height in words, padding included.
    pub padded: usize,
    /// `[padded, tmax]` token ids, padding slots at id 0.
    pub ids: &'a [u32],
}

/// Word `i`'s `[W]` step is rectangle row `(i + 1) * tmax - 1`: a group holds one word
/// length, so the readout row needs no table. See [`Rows::pack_u32`](crate::gpu::ops::Rows::pack_u32).
impl EncGroup<'_> {
    pub fn n_words(&self) -> usize {
        self.words.len()
    }

    /// Cells of the padded rectangle.
    pub fn rows(&self) -> usize {
        self.ids.len()
    }

    /// Cells of the real words, the rectangle's leading rows.
    pub fn real_rows(&self) -> usize {
        self.n_words() * self.tmax
    }
}

/// Every encoder rectangle of one window.
pub struct EncoderGroups {
    grouping: Grouping,
    lens: Vec<usize>,
    ids: Vec<u32>,
}

impl EncoderGroups {
    pub fn new() -> Self {
        Self {
            grouping: Grouping::new(),
            lens: Vec::with_capacity(WORDS_PER_SEQ),
            ids: vec![0; MAX_SLOTS],
        }
    }

    /// Group `words[..dw]` by length and fill every group's id rectangle.
    pub fn build(
        &mut self,
        tokens: &[usize],
        words: &[Range<usize>],
        w_token: usize,
        max_rows: usize,
    ) {
        let dw = words.len() - 1;
        self.lens.clear();
        self.lens
            .extend((0..dw).map(|w| words[w].end - words[w].start));
        self.grouping.build(&self.lens, max_rows);
        if self.ids.len() < self.grouping.slots {
            self.ids.resize(self.grouping.slots, 0);
        }

        // Padding slots stay at id 0 — they are masked out of the readout.
        self.ids[..self.grouping.slots].fill(0);
        for g in 0..self.len() {
            let grp = self.grouping.groups[g];
            let tmax = grp.tmax as usize;
            for (i, &w) in self.grouping.words(g).iter().enumerate() {
                let (start, len) = (words[w as usize].start, self.lens[w as usize]);
                let row = grp.slot as usize + i * tmax;
                for k in 0..len {
                    self.ids[row + k] = tokens[start + k] as u32;
                }
                self.ids[row + len] = w_token as u32;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.grouping.groups.len()
    }

    pub fn group(&self, g: usize) -> EncGroup<'_> {
        let grp = self.grouping.groups[g];
        EncGroup {
            words: self.grouping.words(g),
            tmax: grp.tmax as usize,
            padded: grp.padded as usize,
            ids: &self.ids[grp.slot_span()],
        }
    }

    /// Rows of the largest group — what the encoder's pool has to hold, since the
    /// groups run one after another and every buffer sizes to the widest one.
    pub fn rows_max(&self) -> usize {
        self.grouping
            .groups
            .iter()
            .map(Group::rows)
            .max()
            .unwrap_or(0)
    }
}

/// A `[words, tmax]` decoder rectangle and the six id lists addressing it.
pub struct DecGroup<'a> {
    /// Window word index per row.
    pub words: &'a [u32],
    pub tmax: usize,
    /// Rectangle height in words, padding included.
    pub padded: usize,
    /// Word slot per row, for gathering the backbone context.
    pub word_ids: &'a [u32],
    /// Word `i`'s injected-context slot is rectangle row `i * tmax` — affine for the
    /// same reason as the encoder's readout.
    /// Rows fed by a previous char, and the char feeding each.
    pub char_rows: &'a [u32],
    pub char_ids: &'a [u32],
    /// CE target and loss mask per slot.
    pub targets: &'a [u32],
    pub mask: &'a [u32],
}

impl DecGroup<'_> {
    /// Score this group's masked-in words from its softcapped
    /// `[rows, vocab]` logits, in f64 so a tiny target probability keeps its digits.
    pub fn score(&self, logits: &[f32], out: &mut Vec<WordScore>) {
        let rows = self.n_words() * self.tmax;
        let vocab = logits.len() / rows.max(1);
        let space = usize::from(b' ');
        for (i, &w) in self.words.iter().enumerate() {
            let (mut nll, mut greedy, mut last) = (0.0, true, None);
            for r in i * self.tmax..(i + 1) * self.tmax {
                if self.mask[r] == 0 {
                    continue;
                }
                let row = &logits[r * vocab..(r + 1) * vocab];
                let t = row[self.targets[r] as usize];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
                let row_nll = f64::from(max - t) + sum.ln();
                last = Some((row, row_nll, max, sum, greedy));
                nll += row_nll;
                greedy &= t >= max;
            }
            if let Some((row, row_nll, max, sum, greedy_before)) = last {
                let s = row[space];
                let p_space = f64::from(s - max).exp() / sum;
                let nll_open = nll - row_nll - ((-row_nll).exp() + p_space).ln();
                let greedy_open = greedy || (greedy_before && s >= max);
                out.push(WordScore {
                    word: w as usize + 1,
                    nll,
                    greedy,
                    nll_open,
                    greedy_open,
                });
            }
        }
    }

    pub fn n_words(&self) -> usize {
        self.words.len()
    }

    /// Cells of the padded rectangle.
    pub fn rows(&self) -> usize {
        self.targets.len()
    }

    /// Cells of the real words, the rectangle's leading rows.
    pub fn real_rows(&self) -> usize {
        self.n_words() * self.tmax
    }

    pub fn n_chars(&self) -> usize {
        self.char_rows.len()
    }
}

/// Every decoder rectangle of one window.
pub struct DecoderGroups {
    grouping: Grouping,
    /// Window word index of each entry of `lens`.
    kept: Vec<usize>,
    lens: Vec<usize>,
    word_ids: Vec<u32>,
    char_rows: Vec<u32>,
    char_ids: Vec<u32>,
    /// Group `g`'s first char in `char_rows` / `char_ids`. A group holds one char per
    /// slot except each word's first, so under padding the count is not derivable
    /// from the rectangle alone.
    char_start: Vec<u32>,
    targets: Vec<u32>,
    mask: Vec<u32>,
    valid_rows: usize,
    scored_words: usize,
}

impl DecoderGroups {
    pub fn new() -> Self {
        Self {
            grouping: Grouping::new(),
            kept: Vec::with_capacity(WORDS_PER_SEQ),
            lens: Vec::with_capacity(WORDS_PER_SEQ),
            word_ids: vec![0; WORDS_PER_SEQ],
            char_rows: vec![0; MAX_SLOTS],
            char_ids: vec![0; MAX_SLOTS],
            char_start: Vec::with_capacity(WORDS_PER_SEQ + 1),
            targets: vec![0; MAX_SLOTS],
            mask: vec![0; MAX_SLOTS],
            valid_rows: 0,
            scored_words: 0,
        }
    }

    /// Group the decoded words (`words[w + 1]`, the word each backbone context
    /// predicts) by length and fill every group's rectangle. With `only_scored`
    /// the words `word_on` rejects are left out entirely, for a forward-only pass
    /// that needs nothing from them.
    pub fn build(
        &mut self,
        tokens: &[usize],
        words: &[Range<usize>],
        w_token: usize,
        word_on: &impl Fn(usize) -> bool,
        max_rows: usize,
        only_scored: bool,
    ) {
        let dw = words.len() - 1;
        let word_len = |w: usize| words[w + 1].end - words[w + 1].start;
        self.kept.clear();
        self.kept
            .extend((0..dw).filter(|&w| !only_scored || word_on(w)));
        self.lens.clear();
        self.lens.extend(self.kept.iter().map(|&w| word_len(w)));
        self.grouping.build(&self.lens, max_rows);
        if only_scored {
            self.grouping.remap(&self.kept);
        }

        self.valid_rows = (0..dw)
            .filter(|&w| word_on(w))
            .map(|w| word_len(w) + 1)
            .sum();
        self.scored_words = (0..dw).filter(|&w| word_on(w)).count();

        let slots = self.grouping.slots;
        if self.targets.len() < slots {
            self.targets.resize(slots, 0);
            self.mask.resize(slots, 0);
        }
        // Padding slots get target 0 and mask 0 — fed forward, never scored.
        self.targets[..self.grouping.slots].fill(0);
        self.mask[..self.grouping.slots].fill(0);
        self.char_start.clear();
        self.char_start.push(0);
        let mut chars = 0;
        for g in 0..self.len() {
            let grp = self.grouping.groups[g];
            let tmax = grp.tmax as usize;
            for (i, &w) in self.grouping.words(g).iter().enumerate() {
                let w = w as usize;
                let (start, len) = (words[w + 1].start, word_len(w));
                let on = word_on(w) as u32;
                let row = grp.slot as usize + i * tmax;

                self.word_ids[grp.first as usize + i] = w as u32;
                for k in 1..=len {
                    self.char_rows[chars] = (i * tmax + k) as u32;
                    self.char_ids[chars] = tokens[start + k - 1] as u32;
                    chars += 1;
                }
                for k in 0..len {
                    self.targets[row + k] = tokens[start + k] as u32;
                    self.mask[row + k] = on;
                }
                self.targets[row + len] = w_token as u32;
                self.mask[row + len] = on;
            }
            self.char_start.push(chars as u32);
        }
    }

    pub fn len(&self) -> usize {
        self.grouping.groups.len()
    }

    pub fn group(&self, g: usize) -> DecGroup<'_> {
        let grp = self.grouping.groups[g];
        let chars = self.char_start[g] as usize..self.char_start[g + 1] as usize;
        DecGroup {
            words: self.grouping.words(g),
            tmax: grp.tmax as usize,
            padded: grp.padded as usize,
            word_ids: &self.word_ids[grp.word_span()],
            char_rows: &self.char_rows[chars.clone()],
            char_ids: &self.char_ids[chars],
            targets: &self.targets[grp.slot_span()],
            mask: &self.mask[grp.slot_span()],
        }
    }

    /// Rows of the largest group — what the decoder's pool has to hold.
    pub fn rows_max(&self) -> usize {
        self.grouping
            .groups
            .iter()
            .map(Group::rows)
            .max()
            .unwrap_or(0)
    }

    /// Scored slots and scored words of the window: the CE normalizer, and what the
    /// per-word loss metric re-averages over. Both drop masked (prompt) words.
    pub fn scored(&self) -> (usize, usize) {
        (self.valid_rows, self.scored_words)
    }
}

/// Staging slots the uploads rotate through. The per-slot event below is what makes
/// reuse safe; the slot count decides how far the CPU may run ahead before it waits.
/// A group's encoder or decoder stack is captured whole before the device can start
/// it, so the CPU has to prepare the decoder's groups while the backbone runs: below
/// one window's groups (~22 per phase) the device waits on it.
const SLOTS: usize = 48;

/// One group's id lists, uploaded to the device in a single async transfer.
pub struct GroupIds {
    host: [PinnedHostSlice<u32>; SLOTS],
    dev: [CudaSlice<u32>; SLOTS],
    /// Slot the last `upload` wrote, and the one `list` therefore reads.
    cur: usize,
    /// Completion of each slot's H2D copy — the CPU waits on it before refilling.
    copied: [Option<CudaEvent>; SLOTS],
    /// `(offset, len)` of each list of the current upload, in elements.
    spans: Vec<(usize, usize)>,
}

impl GroupIds {
    /// Device bytes held for the whole run, and the same again in pinned host memory:
    /// [`SLOTS`] slots of [`MAX_GROUP_IDS`] ids. 1.1 MiB per slot at the current config.
    pub const BYTES_PER_SIDE: usize = SLOTS * MAX_GROUP_IDS * size_of::<u32>();

    pub fn new(gpu: &Gpu) -> Self {
        Self {
            // SAFETY: uninitialised staging memory. An upload copies out only the
            // prefix it just wrote, and only the spans of that copy are ever read.
            host: std::array::from_fn(|_| {
                unsafe { gpu.context.alloc_pinned::<u32>(MAX_GROUP_IDS) }
                    .expect("GroupIds: pinned alloc")
            }),
            dev: std::array::from_fn(|_| {
                unsafe { gpu.stream.alloc::<u32>(MAX_GROUP_IDS) }.expect("GroupIds: alloc")
            }),
            copied: [const { None }; SLOTS],
            cur: 0,
            spans: Vec::with_capacity(8),
        }
    }

    /// Pack `lists` into one upload. Returns immediately; the copy is queued on
    /// `gpu.stream`, so the views are safe for any kernel launched after this.
    pub fn upload(&mut self, gpu: &Gpu, lists: &[&[u32]]) {
        self.spans.clear();
        let mut total = 0;
        for l in lists {
            self.spans.push((total, l.len()));
            total += l.len();
        }
        if total == 0 {
            return;
        }
        assert!(
            total <= MAX_GROUP_IDS,
            "GroupIds: {total} ids over the fixed capacity {MAX_GROUP_IDS}"
        );

        self.cur = (self.cur + 1) % SLOTS;
        let slot = self.cur;
        if let Some(ev) = &self.copied[slot] {
            ev.synchronize().expect("GroupIds: wait for prior H2D");
        }

        let host = self.host[slot].as_mut_slice().expect("pinned host slice");
        for (l, &(off, len)) in lists.iter().zip(&self.spans) {
            host[off..off + len].copy_from_slice(l);
        }
        // Only the prefix just written: the tail still holds an earlier group's ids.
        gpu.stream
            .memcpy_htod(&host[..total], &mut self.dev[slot].slice_mut(..total))
            .expect("GroupIds: H2D");
        self.copied[slot] = Some(
            gpu.stream
                .record_event(super::Gpu::HOST_WAIT_EVENT)
                .expect("GroupIds: record H2D completion"),
        );
    }

    /// The `i`-th list of the last upload, as a device view.
    pub fn list(&self, i: usize) -> CudaView<'_, u32> {
        let (off, len) = self.spans[i];
        self.dev[self.cur].slice(off..off + len)
    }
}

#[cfg(test)]
#[path = "../tests/gpu/word_groups.rs"]
mod tests;
