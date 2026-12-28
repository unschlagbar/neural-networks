//! The voice from a reference clip: a small recurrent stack over the clip's
//! patches whose last step, projected, is the vector the decoder speaks in.
//! Trained through the decoder on a different utterance of the speaker than
//! the one spoken, so it can only carry what stays the same: the voice.

use crate::config::up_of;
use crate::gpu::arena::{ParamSlot, TrainingCache};
use crate::gpu::block::{Block, BlockLike, Resets};
use crate::gpu::mlstm::MLstm;
use crate::gpu::{GTensor, Gpu, linear::Linear, slstm::SLstm};

struct Saved {
    batch: usize,
    steps: usize,
    last: cudarc::driver::CudaSlice<u32>,
}

pub struct VoiceEncoder {
    hidden: usize,
    patch: usize,
    input: Linear,
    blocks: Vec<Box<dyn BlockLike>>,
    out: Linear,
    saved: Option<Saved>,
}

impl VoiceEncoder {
    /// `blocks` alternate mLSTM and sLSTM, an sLSTM last.
    pub fn new(gpu: &Gpu, patch: usize, hidden: usize, heads: usize, blocks: usize) -> Self {
        let h = hidden;
        Self {
            hidden,
            patch,
            input: Linear::new_rand(gpu, patch, h),
            blocks: (0..blocks)
                .map(|i| -> Box<dyn BlockLike> {
                    if (blocks - i) % 2 == 1 {
                        Box::new(Block::from_cell(gpu, h, up_of(h), SLstm::new_rand(gpu, h, h)))
                    } else {
                        Box::new(Block::from_cell(gpu, h, up_of(h), MLstm::new_rand(gpu, h, h, heads, h / heads)))
                    }
                })
                .collect(),
            out: Linear::new_rand(gpu, h, h),
            saved: None,
        }
    }

    /// The voice of each of `batch` clips of `steps` patches (`reference`,
    /// `[batch, steps, patch]` on the host): `[batch, hidden]`.
    pub fn forward(&mut self, gpu: &Gpu, reference: &[f32], batch: usize, steps: usize, cache: &TrainingCache) -> GTensor<f32> {
        let (h, n) = (self.hidden, batch * steps);
        assert_eq!(reference.len(), n * self.patch, "VoiceEncoder::forward: reference shape");
        let x_in = GTensor::from_host(gpu, &crate::tensor::Tensor::new(&[n, self.patch], reference.to_vec()));
        let mut x = GTensor::uninit(gpu, &[n, h]);
        self.input.forward(gpu, &x_in, &mut x);
        x.reshape_to(&[batch, steps, h]);
        let whole = Resets::default();
        for blk in self.blocks.iter_mut() {
            blk.set_carry(false);
            blk.reset_state(gpu);
            blk.set_resets(&whole);
            let mut y = GTensor::uninit(gpu, &[batch, steps, h]);
            blk.forward(gpu, &x, &mut y, cache);
            x = y;
        }
        x.reshape_to(&[n, h]);
        let rows: Vec<u32> = (0..batch).map(|b| (b * steps + steps - 1) as u32).collect();
        let last = gpu.embedding().upload_ids_u32(&rows);
        let ends = gpu.embedding().gather_u32(&x, &last.slice(..), batch, h);
        let mut v = GTensor::uninit(gpu, &[batch, h]);
        self.out.forward(gpu, &ends, &mut v);
        self.saved = Some(Saved { batch, steps, last });
        v
    }

    /// Backward of the last forward from the voices' gradient `[batch, hidden]`.
    pub fn backward(&mut self, gpu: &Gpu, d_voice: &GTensor<f32>, cache: &TrainingCache) {
        let s = self.saved.take().expect("VoiceEncoder::backward without a forward");
        let h = self.hidden;
        let mut d_ends = GTensor::uninit(gpu, &[s.batch, h]);
        self.out.backward(gpu, d_voice, &mut d_ends, cache);
        let mut dx = GTensor::zeros(gpu, &[s.batch * s.steps, h]);
        gpu.embedding().scatter_add_u32(&mut dx, &s.last.slice(..), s.batch, &d_ends, h, &mut crate::gpu::Buf::new());
        dx.reshape_to(&[s.batch, s.steps, h]);
        let whole = Resets::default();
        for blk in self.blocks.iter_mut().rev() {
            blk.set_resets(&whole);
            blk.reset_bptt(gpu);
            let mut d_in = GTensor::uninit(gpu, &[s.batch, s.steps, h]);
            blk.backward(gpu, &dx, &mut d_in, cache);
            dx = d_in;
        }
        dx.reshape_to(&[s.batch * s.steps, h]);
        let mut d_patch = GTensor::uninit(gpu, &[s.batch * s.steps, self.patch]);
        self.input.backward(gpu, &dx, &mut d_patch, cache);
    }

    pub fn discard(&mut self) {
        self.saved = None;
        for blk in self.blocks.iter_mut() {
            blk.drop_saved_act();
        }
    }

    pub fn set_forward_only(&mut self, on: bool) {
        for blk in self.blocks.iter_mut() {
            blk.set_forward_only(on);
        }
    }

    pub fn param_slots(&mut self) -> Vec<ParamSlot<'_>> {
        let mut v = self.input.param_slots();
        for blk in self.blocks.iter_mut() {
            v.extend(blk.param_slots());
        }
        v.extend(self.out.param_slots());
        v
    }
}
