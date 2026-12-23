use cudarc::driver::LaunchConfig;

use super::KRON_CHUNK;

/// Threads of a chunk kernel's block.
const THREADS: u32 = 256;

/// Shape of one call: `B` sequences of `T` steps, `H` heads of width `dh`.
#[derive(Clone, Copy, Debug)]
pub struct KronShape {
    pub batch: usize,
    pub t: usize,
    pub heads: usize,
    pub dh: usize,
}

impl KronShape {
    pub fn rows(&self) -> usize {
        self.batch * self.t
    }
    pub fn bh(&self) -> usize {
        self.batch * self.heads
    }
    pub fn d(&self) -> usize {
        self.heads * self.dh
    }
    /// Floats of one `(batch, head)` state.
    pub fn state(&self) -> usize {
        self.dh * self.dh
    }
    pub fn chunks(&self) -> usize {
        self.t.div_ceil(KRON_CHUNK)
    }
    /// Length of a full chunk of this call.
    pub(super) fn lc(&self) -> usize {
        KRON_CHUNK.min(self.t)
    }
    /// Saved chunk-entry states past the first: `[BH, nc - 1, dh, dh]`. Also the size
    /// of the backward's per-chunk state gradients.
    pub fn saved_states(&self) -> usize {
        (self.chunks() - 1) * self.bh() * self.state()
    }
    /// Floats of the packed unit q, k, v and cumulative decay, `[4, BH, T, dh]`.
    pub fn pack_len(&self) -> usize {
        4 * self.rows() * self.d()
    }
    /// Floats of the scans' decayed keys and queries, `[3, BH, T, dh]`.
    pub fn epk_len(&self) -> usize {
        3 * self.rows() * self.d()
    }
    /// Floats of the per-chunk inverses, `[BH, nc, Lc, Lc]`.
    pub fn tinv_len(&self) -> usize {
        self.bh() * self.chunks() * self.lc() * self.lc()
    }
    /// Floats of the forward's per-chunk pair matrices Aq, Ak, Vv,
    /// `[3, BH, nc, Lc, Lc]`; the backward's Vd is one more plane.
    pub fn mats_len(&self) -> usize {
        3 * self.tinv_len()
    }
    /// Floats of one per-step scalar, `[BH, T]`.
    pub fn steps(&self) -> usize {
        self.bh() * self.t
    }

    /// The stride of a staged row of `dh` floats, as `kron_vs`.
    pub(super) fn staged_stride(&self) -> usize {
        let v = self.dh.next_multiple_of(4);
        if v.is_multiple_of(8) { v + 4 } else { v }
    }

    /// `B, T, H, dh` and the chunk length, as the chunk kernels take them.
    pub(super) fn ints(&self) -> [i32; 5] {
        [
            self.batch as i32,
            self.t as i32,
            self.heads as i32,
            self.dh as i32,
            KRON_CHUNK as i32,
        ]
    }

    /// `rows, H, dh`, as the row-wise kernels take them.
    pub(super) fn row_ints(&self) -> [i32; 3] {
        [self.rows() as i32, self.heads as i32, self.dh as i32]
    }

    /// `(BH, chunks)` blocks of [`THREADS`].
    pub(super) fn per_chunk(&self, smem: usize) -> LaunchConfig {
        self.per_chunk_threads(THREADS, smem)
    }

    pub(super) fn per_chunk_threads(&self, threads: u32, smem: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (self.bh() as u32, self.chunks() as u32, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem as u32,
        }
    }

    /// `blocks` blocks of [`THREADS`] in a row.
    pub(super) fn flat(&self, blocks: usize, smem: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: smem as u32,
        }
    }

    /// One warp per `(row, head)`, eight to a block.
    pub(super) fn per_row_head(&self) -> LaunchConfig {
        LaunchConfig {
            grid_dim: ((self.rows() * self.heads).div_ceil(8).max(1) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}
