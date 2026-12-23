//! The encoder and decoder stack passes, each replayed as a graph per rectangle.

use super::Hierarchical;
use super::scratch::Scratch;
use crate::gpu::Gpu;
use crate::gpu::arena::TrainingCache;
/// Backbone blocks that rebuild their FFN projections in backward (two GEMMs) instead
/// of offloading them. The forward waits on frame D2H; this many blocks' worth of
/// `gate_pre` + `value` is about what it exceeds its kernels by at s12.
use crate::gpu::graph;
use crate::gpu::word_groups::GroupCap;
use std::mem;

/// The replay state of one stack, the encoder's or the decoder's.
#[derive(Default)]
pub(super) struct StackState {
    pub(super) graphs: graph::Graphs,
    /// Whether [`Hierarchical::reserve_stacks`] ran the forward and the backward.
    pub(super) reserved: [bool; 2],
    /// Weight-cache generation the stack's bf16 caches were last restaged at.
    pub(super) restaged: Option<u64>,
}

/// The encoder and decoder stack passes, each graphed per rectangle.
#[derive(Clone, Copy)]
pub(super) enum Stack {
    EncForward,
    EncBackward,
    DecForward,
    DecBackward,
}

impl Hierarchical {
    /// Run one encoder or decoder stack pass over `sc.enc_rect` at `[words, tmax]`
    /// as a replayed graph where it can (see [`graph`]). `body` runs the
    /// blocks; on a replay it runs with [`graph::Sweep::Dry`], advancing only their
    /// host-side state, so it must launch nothing but block calls.
    pub(super) fn run_stack(
        &mut self,
        gpu: &Gpu,
        pass: Stack,
        sc: &mut Scratch,
        [words, tmax]: [usize; 2],
        cache: &TrainingCache,
        body: impl FnOnce(&mut Self, &mut Scratch),
    ) {
        let backward = matches!(pass, Stack::EncBackward | Stack::DecBackward);
        let encoder = matches!(pass, Stack::EncForward | Stack::EncBackward);
        let mut state = mem::take(if encoder {
            &mut self.enc_stack
        } else {
            &mut self.dec_stack
        });
        if state.reserved[usize::from(backward)] {
            let blocks = if encoder {
                &mut self.encoder.blocks
            } else {
                &mut self.dec_blocks
            };
            // A replay restages nothing, so every cache is brought up to date here
            // whenever a weight changed since (an optimizer step, a load).
            let weights = blocks
                .iter()
                .fold(0u64, |s, b| s.wrapping_add(b.weight_gen()));
            if state.restaged != Some(weights) {
                for blk in blocks.iter_mut() {
                    blk.restage(gpu);
                }
                state.restaged = Some(weights);
            }
            let mut parts = vec![pass as u64, words as u64, tmax as u64];
            parts.extend(sc.enc_rect.iter().map(|t| t.dev_addr(gpu)));
            parts.extend(cache.temps.signature());
            for blk in blocks.iter() {
                blk.sweep_parts(gpu, backward, &mut parts);
            }
            let plan = state.graphs.plan(&parts);
            state.graphs.run(gpu, plan, || body(self, sc));
        } else {
            body(self, sc);
        }
        *(if encoder {
            &mut self.enc_stack
        } else {
            &mut self.dec_stack
        }) = state;
    }

    /// Run both stacks once at every rectangle a group can have
    /// ([`GroupCap::rectangles`]), forward and, with
    /// `backward`, backward, on zeros. Every buffer their passes use then exists at its
    /// final size and address before a graph records one, which is what lets a replay
    /// trust them. A zero gradient adds exactly nothing to the weights'.
    pub(super) fn reserve_stacks(
        &mut self,
        gpu: &Gpu,
        sc: &mut Scratch,
        cache: &TrainingCache,
        backward: bool,
    ) {
        let hc = self.cfg.hc;
        for [words, tmax] in GroupCap(self.group_cap()).rectangles() {
            for blocks in [&mut self.encoder.blocks, &mut self.dec_blocks] {
                sc.fit_rect(&[words, tmax, hc]);
                sc.enc_rect[0].zero_(gpu);
                for blk in blocks.iter_mut() {
                    let (live, spare) = sc.rect_pair();
                    blk.forward(gpu, live, spare, cache);
                    sc.enc_rect.swap(0, 1);
                }
                if backward {
                    sc.enc_rect[0].zero_(gpu);
                    for blk in blocks.iter_mut().rev() {
                        let (live, spare) = sc.rect_pair();
                        blk.backward(gpu, live, spare, cache);
                        sc.enc_rect.swap(0, 1);
                    }
                }
            }
        }
        for state in [&mut self.enc_stack, &mut self.dec_stack] {
            state.reserved[0] = true;
            state.reserved[1] |= backward;
        }
    }

    /// Their buffers were released: the next window reserves them again.
    pub(super) fn forget_stacks(&mut self) {
        for st in [&mut self.enc_stack, &mut self.dec_stack] {
            st.reserved = [false; 2];
        }
    }

    /// Outcomes of the encoder's, the decoder's and the backbone sweep's graphs so far.
    pub fn graph_stats(&self) -> [graph::Stats; 3] {
        [
            self.enc_stack.graphs.stats(),
            self.dec_stack.graphs.stats(),
            self.sweep_graphs.stats(),
        ]
    }
}
