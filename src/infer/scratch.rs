//! Working memory the CPU model's steps reuse.

/// A buffer that only ever grows.
#[derive(Default)]
pub(crate) struct Buf(Vec<f32>);

impl Buf {
    /// `n` elements holding whatever their last use left in them.
    pub(super) fn take(&mut self, n: usize) -> &mut [f32] {
        if self.0.len() < n {
            self.0.resize(n, 0.0);
        }
        &mut self.0[..n]
    }
}

/// What a cell's step works in.
#[derive(Default)]
pub(crate) struct CellScratch {
    pub(super) proj: Buf,
    /// The recurrent half of the sLSTM's gates.
    pub(super) recur: Buf,
    /// The per-head scalar gates.
    pub(super) gates: Buf,
    /// KronLSTM's decay, inside and after its low-rank pair.
    pub(super) low: Buf,
    pub(super) decay: Buf,
    pub(super) heads: Buf,
    /// Per-thread partial sums of a product.
    pub(super) partial: Buf,
}

/// What a block's step works in, shared by blocks of any width.
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) normed: Buf,
    pub(super) out: Buf,
    pub(super) gate: Buf,
    pub(super) value: Buf,
    pub(super) cell: CellScratch,
}
