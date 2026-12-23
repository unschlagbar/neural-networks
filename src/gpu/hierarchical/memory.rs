//! Device memory: retained-activation reports, and releasing activations and pooled scratch.

use super::Hierarchical;
use super::scratch::BackboneBufs;
use crate::gpu::Gpu;
use crate::gpu::block::BlockLike;
use crate::gpu::temp;

impl Hierarchical {
    /// Pinned host bytes the backbone's offload stack holds. Diagnostic: it is sized
    /// per window by the sweep's own frames, so it must stay flat across windows of
    /// the same shape.
    pub fn parked_host_bytes(&self) -> usize {
        self.offload.as_ref().map_or(0, |o| o.borrow().host_bytes())
    }

    pub fn release_activation_buffers(&mut self) {
        self.forget_stacks();
        for blk in self
            .bb_blocks
            .iter_mut()
            .chain(self.encoder.blocks.iter_mut())
            .chain(self.dec_blocks.iter_mut())
        {
            blk.drop_saved_act();
            blk.trim_to(0);
        }
    }

    /// Per-stage device bytes, split into parameters and retained activations.
    pub fn retained_report(&self) -> Vec<(String, usize, usize)> {
        let mut rows = Vec::new();
        let mut sum = |label: &str, blocks: &[Box<dyn BlockLike>]| {
            let (mut p, mut a) = (0, 0);
            for b in blocks {
                let (bp, ba) = b.retained_bytes();
                p += bp;
                a += ba;
            }
            rows.push((label.to_string(), p, a));
        };
        sum("encoder blocks", &self.encoder.blocks);
        sum("backbone blocks", &self.bb_blocks);
        sum("decoder blocks", &self.dec_blocks);

        let table = [&self.table, &self.dtable, &self.m_tbl, &self.v_tbl]
            .iter()
            .map(|t| t.capacity() * 4)
            .sum();
        rows.push(("tied table".into(), table, 0));

        for (label, l) in [
            ("bb_front", &self.bb_front),
            ("bb_back", &self.bb_back),
            ("dec_head", &self.dec_head),
        ] {
            let (p, a) = l.retained_bytes();
            rows.push((label.into(), p, a));
        }
        let (p, a) = self.dec_norm.retained_bytes();
        rows.push(("dec_norm".into(), p, a));
        rows
    }

    /// Per-stage retained activations broken out by owner, for the memory audit.
    pub fn act_breakdown(&self) -> Vec<(String, [usize; 5])> {
        let stages: [(&str, &Vec<Box<dyn BlockLike>>); 3] = [
            ("encoder", &self.encoder.blocks),
            ("backbone", &self.bb_blocks),
            ("decoder", &self.dec_blocks),
        ];
        stages
            .iter()
            .map(|(label, blocks)| {
                let mut cols = [0usize; 5];
                for b in blocks.iter() {
                    let [ffn, norms, proj, _] = b.act_breakdown();
                    let (cs, co) = b.cell_act_split();
                    for (c, v) in cols.iter_mut().zip([ffn, norms, proj, cs, co]) {
                        *c += v;
                    }
                }
                (label.to_string(), cols)
            })
            .collect()
    }

    /// Slots ever live at once over this model's life, and how many there are.
    pub fn temp_high_water(&self) -> (usize, usize) {
        self.cache
            .as_ref()
            .map_or((0, temp::SLOTS), |c| c.temps.high_water())
    }

    /// Release every activation every layer holds, everywhere.
    pub fn drop_all_act(&mut self, gpu: &Gpu) {
        self.forget_stacks();
        for blk in self
            .bb_blocks
            .iter_mut()
            .chain(self.encoder.blocks.iter_mut())
            .chain(self.dec_blocks.iter_mut())
        {
            blk.drop_all_act(gpu);
        }
        for l in [&mut self.bb_front, &mut self.bb_back, &mut self.dec_head] {
            l.drop_saved_act(gpu);
        }
        self.dec_norm.drop_saved_act();
        self.bb_bufs = BackboneBufs::default();
        if let Some(off) = &self.offload {
            off.borrow_mut().reset();
        }
    }

    /// Release the retained activations of one stage only, for the memory audit.
    pub fn release_stage(&mut self, stage: &str) {
        self.forget_stacks();
        let blocks = self.stage_blocks_mut(stage);
        for blk in blocks.iter_mut() {
            blk.drop_saved_act();
            blk.trim_to(0);
        }
    }

    /// Drop pooled scratch beyond what a `words`-word window needs, in every stage.
    pub(super) fn trim_pools(&mut self, bb_rows: usize, enc_rows: usize, dec_rows: usize) {
        for blk in self.bb_blocks.iter_mut() {
            blk.trim_to(bb_rows);
        }
        for blk in self.encoder.blocks.iter_mut() {
            blk.trim_to(enc_rows);
        }
        for blk in self.dec_blocks.iter_mut() {
            blk.trim_to(dec_rows);
        }
    }
}
