//! How a cluster scan splits a head's state over its blocks: `kron_own` and
//! `kron_cluster_smem` in `cuda/kron.cu`.

use super::KRON_MAX_DH;

/// Cluster sizes a scan may launch with, largest first.
pub(super) const CLUSTER_SIZES: [usize; 3] = [8, 6, 4];
/// Rows of a block's tile at most (`KRON_NP` · 256 / 64).
const MAX_ROWS: usize = 64;
/// Row stride of a dims-major key plane (`KRON_DP`).
const DIMS_STRIDE: usize = 68;

/// The tile of a head's `[dh, dh]` state each block of a `cl`-block cluster owns:
/// `cl / cg` row groups of `rb` rows by `cg` column groups of `cb` columns.
#[derive(Clone, Copy, Debug)]
pub(super) struct ClusterTile {
    pub cl: usize,
    pub cg: usize,
    rb: usize,
    cb: usize,
}

impl ClusterTile {
    /// The split of a `dh`-wide head over `cl` blocks whose tile has the shortest
    /// edges, if one fits a block.
    pub fn new(dh: usize, cl: usize) -> Option<Self> {
        (1..=cl)
            .filter(|cg| cl.is_multiple_of(*cg))
            .map(|cg| Self {
                cl,
                cg,
                rb: dh.div_ceil(cl / cg).next_multiple_of(4),
                cb: dh.div_ceil(cg).next_multiple_of(4),
            })
            .filter(|t| t.rb <= MAX_ROWS && t.cb <= KRON_MAX_DH)
            .min_by_key(|t| t.rb + t.cb)
    }

    /// Row stride of the tile and the staged v rows (`KronOwn::ms`).
    fn ms(&self) -> usize {
        16 * self.cb.div_ceil(16) + 4
    }

    /// Row stride of a rows-major key plane (`KronOwn::rs`).
    fn rs(&self) -> usize {
        if self.rb.is_multiple_of(8) { self.rb + 4 } else { self.rb }
    }

    /// Bytes of shared memory `kron_cluster_smem` carves for chunks of `lc` steps.
    pub fn smem(&self, lc: usize, bwd: bool) -> usize {
        let (rb, ms, rs) = (self.rb, self.ms(), self.rs());
        let ts = (lc * lc).next_multiple_of(4);
        // The tile, exchange buffers, step vectors and scratch, v rows, last G row.
        let base = rb * ms + 128 + 2 * 64 + 256 + 64 * ms + rb;
        let staged = if bwd {
            (ts + rb * DIMS_STRIDE + 128).max(64 * ms + 128 * rs)
        } else {
            ts + 64 * rs + rb * DIMS_STRIDE + 128
        };
        (base + staged) * 4
    }
}
