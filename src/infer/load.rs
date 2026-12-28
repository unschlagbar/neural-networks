//! Reading the model's tensors from a checkpoint.

use std::io;

use super::layers::{Block, Cell, KronLstm, Linear, MLstm, SLstm, Stage};
use crate::checkpoint::{self, BlockKind};
use crate::config::up_of;

/// Reads tensors in `param_slots` order, checking each one's shape.
pub(super) struct Load {
    pub(super) r: checkpoint::Reader,
    pub(super) path: String,
}

impl Load {
    pub(super) fn next(&mut self, dims: &[usize]) -> io::Result<Vec<f32>> {
        let mut v = Vec::new();
        self.r
            .next_into(dims, &mut v)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", self.path)))?;
        Ok(v)
    }

    pub(super) fn linear(&mut self, inp: usize, out: usize) -> io::Result<Linear> {
        Ok(Linear {
            inp,
            out,
            w: self.next(&[inp, out])?,
            b: self.next(&[out])?,
        })
    }

    pub(super) fn block(&mut self, kind: BlockKind, h: usize) -> io::Result<Block> {
        let up = up_of(h);
        let norm1 = self.next(&[h])?;
        let cell = match kind {
            BlockKind::SLstm => Cell::S(SLstm {
                h,
                wx: self.next(&[h, 4 * h])?,
                whr: self.next(&[h, 4 * h])?,
                b: self.next(&[4 * h])?,
                post_gamma: self.next(&[h])?,
            }),
            BlockKind::MLstm { heads, dqk } => Cell::M(MLstm {
                heads,
                dqk,
                dhv: h / heads,
                qkvo: self.linear(h, 2 * heads * dqk + 2 * h)?,
                gates: self.linear(h, 2 * heads)?,
                out: self.linear(h, h)?,
                gamma: self.next(&[h])?,
            }),
            BlockKind::KronLstm { heads } => Cell::K(KronLstm::read(h, heads, &mut |d| self.next(d))?),
        };
        Ok(Block {
            norm1,
            cell,
            norm2: self.next(&[h])?,
            gate: self.linear(h, up)?,
            value: self.linear(h, up)?,
            down: self.linear(up, h)?,
        })
    }

    pub(super) fn stage(&mut self, kinds: &[BlockKind], h: usize) -> io::Result<Stage> {
        let blocks: io::Result<_> = kinds.iter().map(|&k| self.block(k, h)).collect();
        Ok(Stage::new(blocks?))
    }
}
