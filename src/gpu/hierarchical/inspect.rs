//! Diagnostics over the accumulated gradients, the cell states and the parameter counts.

use super::Hierarchical;
use crate::gpu::block::BlockLike;
use crate::gpu::{GTensor, Gpu};

impl Hierarchical {
    /// A bit-hash of every accumulated gradient, named by owner.
    ///
    /// Diagnostic for reproducibility. One host round-trip per tensor.
    pub fn grad_signature(&mut self, gpu: &Gpu) -> Vec<(String, u64)> {
        let hash = |v: &[f32]| {
            v.iter().fold(0xcbf29ce484222325u64, |h, x| {
                (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)
            })
        };
        self.grad_values(gpu)
            .into_iter()
            .map(|(name, v)| (name, hash(&v)))
            .collect()
    }

    /// Every accumulated gradient as host values, named by owner, in the same order
    /// as [`grad_signature`](Self::grad_signature).
    pub fn grad_values(&mut self, gpu: &Gpu) -> Vec<(String, Vec<f32>)> {
        let mut out: Vec<(String, Vec<f32>)> = Vec::new();
        let mut push =
            |name: String, g: &GTensor<f32>| out.push((name, g.to_host(gpu).data.to_vec()));
        push("table".into(), &self.dtable);
        for (stage, blocks) in [
            ("enc", &mut self.encoder.blocks),
            ("bb", &mut self.bb_blocks),
            ("dec", &mut self.dec_blocks),
        ] {
            for (i, b) in blocks.iter_mut().enumerate() {
                for (j, g) in b.grads().iter().enumerate() {
                    push(format!("{stage}{i}.g{j}"), g);
                }
            }
        }
        for (name, l) in [
            ("bb_front", &self.bb_front),
            ("bb_back", &self.bb_back),
            ("dec_head", &self.dec_head),
        ] {
            push(format!("{name}.dw"), &l.dw);
            push(format!("{name}.db"), &l.db);
        }
        push("dec_norm.dgamma".into(), &self.dec_norm.dgamma);
        out
    }

    /// L2 norm of each block's accumulated gradient, for one stage ("encoder",
    /// "backbone", "decoder"). Diagnostic — one host round-trip per tensor, so this
    /// belongs in a probe, not a training loop.
    pub fn grad_norms_by_block(&mut self, gpu: &Gpu, stage: &str) -> Vec<f32> {
        let blocks = self.stage_blocks_mut(stage);
        blocks
            .iter_mut()
            .map(|b| {
                let sq: f32 = b
                    .grads()
                    .iter()
                    .flat_map(|g| g.to_host(gpu).data.to_vec())
                    .map(|v| v * v)
                    .sum();
                sq.sqrt()
            })
            .collect()
    }

    /// Per-block `(min |n|, max |c|, max |c/n|)` for one stage, `None` for blocks
    /// whose cell carries no stabilized normalizer. Diagnostic.
    pub fn state_extremes_by_block(&self, gpu: &Gpu, stage: &str) -> Vec<Option<(f32, f32, f32)>> {
        let blocks = self.stage_blocks(stage);
        blocks.iter().map(|b| b.state_extremes(gpu)).collect()
    }

    /// One stage's blocks by name: "encoder", "backbone" or "decoder".
    pub(super) fn stage_blocks(&self, stage: &str) -> &[Box<dyn BlockLike>] {
        match stage {
            "encoder" => &self.encoder.blocks,
            "backbone" => &self.bb_blocks,
            "decoder" => &self.dec_blocks,
            other => panic!("unknown stage {other}"),
        }
    }

    pub(super) fn stage_blocks_mut(&mut self, stage: &str) -> &mut [Box<dyn BlockLike>] {
        match stage {
            "encoder" => &mut self.encoder.blocks,
            "backbone" => &mut self.bb_blocks,
            "decoder" => &mut self.dec_blocks,
            other => panic!("unknown stage {other}"),
        }
    }

    /// Learnable parameters of the whole model.
    pub fn param_total(&mut self) -> usize {
        let (enc, bb, dec, other) = self.param_counts();
        enc + bb + dec + other
    }

    /// One line naming the model's widths, blocks and parameter count.
    pub fn describe(&mut self) -> String {
        let params = self.param_total();
        let [enc, bb, dec] = self.layout.letters();
        format!(
            "char {} / word {} wide, encoder {enc}, backbone {bb}, decoder {dec}, {:.1}M parameters",
            self.cfg.hc,
            self.cfg.wh,
            params as f64 / 1e6,
        )
    }

    /// Learnable parameter counts as `(encoder, backbone, decoder, other)`.
    pub fn param_counts(&mut self) -> (usize, usize, usize, usize) {
        let blocks = |bs: &mut [Box<dyn BlockLike>]| -> usize {
            bs.iter_mut()
                .flat_map(|b| b.params_mut())
                .map(|t| t.len())
                .sum()
        };
        let enc = blocks(&mut self.encoder.blocks);
        let bb = blocks(&mut self.bb_blocks);
        let dec = blocks(&mut self.dec_blocks);
        let other = self.table.len()
            + self
                .bb_front
                .params_mut()
                .into_iter()
                .chain(self.bb_back.params_mut())
                .chain(self.dec_head.params_mut())
                .chain(self.dec_norm.params_mut())
                .map(|t| t.len())
                .sum::<usize>();
        (enc, bb, dec, other)
    }
}
