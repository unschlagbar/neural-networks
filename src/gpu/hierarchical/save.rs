//! Checkpoints: saving, loading and the optimizer moments.

use super::Hierarchical;
use super::optim::StageArenas;
use crate::checkpoint::{self};
use crate::gpu::Gpu;
use std::io;

impl Hierarchical {
    /// Write a v2 checkpoint (`src/checkpoint.rs`): the config, the counters and
    /// every parameter in [`param_slots`](Self::param_slots) order, copied off the
    /// device one tensor at a time, then the AdamW moments as the optimizer trailer
    /// once a step has filled them.
    pub fn save(&mut self, gpu: &Gpu, path: &str) -> io::Result<()> {
        self.snapshot(gpu)?.write(path)
    }

    /// Everything [`save`](Self::save) writes, copied off the device into host
    /// memory. The only part of a save that needs the GPU; hand the result to a
    /// [`checkpoint::AsyncSaver`] to write it while training continues.
    pub fn snapshot(&mut self, gpu: &Gpu) -> io::Result<checkpoint::Snapshot> {
        let header = checkpoint::Header {
            cfg: self.cfg,
            layout: self.layout.clone(),
            step: self.step_count as u64,
            seen: self.seen,
            progress: self.progress.clone(),
        };
        let tensors = self
            .param_slots()
            .iter()
            .map(|slot| {
                let t = slot.param.to_host(gpu);
                (t.dims().to_vec(), t.data)
            })
            .collect();
        let mut optim = None;
        if let Some(arenas) = self.arenas.as_ref().filter(|_| self.adam_t > 0) {
            let stages = arenas.stages();
            let header = checkpoint::OptimHeader {
                t: self.adam_t,
                arenas: stages.iter().map(|(_, a)| a.extent()).collect(),
            };
            let mut bytes = Vec::new();
            for (_, a) in stages {
                a.write_moments(gpu, &mut bytes)?;
            }
            optim = Some((header, bytes));
        }
        Ok(checkpoint::Snapshot {
            header,
            tensors,
            optim,
        })
    }

    /// Bit-exact hash of every parameter and optimizer moment, for checking that two
    /// runs computed exactly the same thing. Gradients are not included.
    pub fn state_hash(&self, gpu: &Gpu) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325;
        if let Some(arenas) = self.arenas.as_ref() {
            for (_, a) in arenas.stages() {
                a.hash_state(gpu, &mut h);
            }
        }
        h
    }

    /// Restore the AdamW moments from the optimizer trailer of the checkpoint at
    /// `path`, which must be the one this model was loaded from. Returns the `t` they
    /// belong to, or `None` when the file has no trailer. On an error the moments are
    /// zeroed, as if there had been none.
    pub fn load_moments(&mut self, gpu: &Gpu, path: &str) -> io::Result<Option<u64>> {
        let err = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let arenas = self
            .arenas
            .as_mut()
            .expect("parameters were never bound — see Hierarchical::bind_params");
        let mut r = checkpoint::Reader::open(path)?;
        r.skip_rest()?;
        let Some(header) = r.optim()? else {
            return Ok(None);
        };
        let ours: Vec<_> = arenas.stages().iter().map(|(_, a)| a.extent()).collect();
        if header.arenas != ours {
            return Err(err(format!(
                "optimizer moments are for arenas {:?}, the model has {ours:?}",
                header.arenas
            )));
        }
        let StageArenas {
            encoder,
            backbone,
            decoder,
            ..
        } = arenas;
        let mut stages = [encoder, backbone, decoder];
        let read = stages
            .iter_mut()
            .try_for_each(|a| a.read_moments(gpu, r.raw()));
        if let Err(e) = read {
            for a in stages.iter_mut() {
                a.reset_moments(gpu);
            }
            return Err(err(format!("optimizer moments: {e}")));
        }
        self.adam_t = header.t;
        Ok(Some(header.t))
    }

    /// [`load_moments`](Self::load_moments) for a training run that resumes from
    /// `path`: reports what it found and returns the restored `t`. `None` means
    /// the run starts with empty moments.
    pub fn resume_moments(&mut self, gpu: &Gpu, path: &str) -> Option<u64> {
        match self.load_moments(gpu, path) {
            Ok(Some(t)) => {
                println!("Resumed AdamW moments (t = {t}).");
                Some(t)
            }
            Ok(None) => {
                println!("No AdamW moments in the checkpoint — starting them empty.");
                None
            }
            Err(e) => {
                eprintln!("WARNING: cannot restore AdamW moments ({e}) — starting them empty.");
                None
            }
        }
    }

    /// Copy the model off the GPU into host memory and hand it to `saver`, which
    /// writes it to `path` on its own thread while training goes on.
    pub fn queue_save(
        &mut self,
        gpu: &Gpu,
        saver: &mut checkpoint::AsyncSaver,
        path: &str,
        report: Vec<String>,
    ) {
        match self.snapshot(gpu) {
            Ok(snap) => saver.save(snap, path, report),
            Err(e) => eprintln!("save failed (copying off the GPU): {e}"),
        }
    }

    /// Load a v2 checkpoint. `w_token` comes from the tokenizer and must agree with
    /// the one the file stores.
    pub fn load(gpu: &Gpu, path: &str, w_token: usize) -> io::Result<Self> {
        Self::load_bound(gpu, path, w_token, true)
    }

    /// [`load`](Self::load) for evaluation: parameters only, no gradients or
    /// optimizer moments, so it cannot be trained.
    pub fn load_eval(gpu: &Gpu, path: &str, w_token: usize) -> io::Result<Self> {
        Self::load_bound(gpu, path, w_token, false)
    }

    pub(super) fn load_bound(
        gpu: &Gpu,
        path: &str,
        w_token: usize,
        train: bool,
    ) -> io::Result<Self> {
        let err = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let mut r = checkpoint::Reader::open(path)?;
        let checkpoint::Header {
            cfg,
            layout,
            step,
            seen,
            progress,
        } = r.header.clone();
        if cfg.w_token != w_token {
            return Err(err(format!(
                "checkpoint [W] token {} differs from the tokenizer's {w_token}",
                cfg.w_token
            )));
        }
        let mut model = Self::with_layout_bound(gpu, cfg, layout, train);
        let mut buf = Vec::new();
        {
            let slots = model.param_slots();
            if slots.len() != r.remaining() {
                return Err(err(format!(
                    "{} tensors in the checkpoint, {} in a model of its layout",
                    r.remaining(),
                    slots.len()
                )));
            }
            for slot in slots {
                let dims = slot.param.dims().to_vec();
                r.next_into(&dims, &mut buf)
                    .map_err(|e| err(e.to_string()))?;
                slot.param.copy_from_host(gpu, &buf);
            }
        }
        r.finish().map_err(|e| err(e.to_string()))?;
        model.step_count = step as _;
        model.seen = seen;
        model.progress = progress;
        Ok(model)
    }
}
