//! Distillation from a teacher window to a student window of the same words.

use super::Hierarchical;
use crate::gpu::{GTensor, Gpu};
use std::mem;

/// Soft decoder targets carried from one window to another of the same tokens,
/// words and loss mask, which therefore decode in the same length groups.
pub(super) enum Distill {
    Off,
    /// Each group's CE gradient on the teacher's logits, `inv · mask · (p_t − y)`.
    Record(Vec<GTensor<f32>>),
    /// Recorded gradients, in group order, and the weight `α` on the teacher.
    Apply(std::collections::VecDeque<GTensor<f32>>, f32),
}

/// The backbone's per-word context (`[dw, HC]`, what the decoder is given)
/// carried from a teacher window to a student window of the same words.
pub(super) enum StateDistill {
    Off,
    Record(Option<GTensor<f32>>),
    /// The teacher's context and the weight `β` of
    /// `β/2 · mean_w ‖o_w − o_t,w‖² / mean_w ‖o_t,w‖²`.
    Apply(GTensor<f32>, f32),
}

impl Hierarchical {
    /// The next window that decodes runs as the teacher: its per-group CE
    /// gradients are kept for [`apply_distill`](Self::apply_distill) instead of
    /// being used. Only meaningful on a forward-only window.
    pub fn record_distill(&mut self) {
        self.distill = Distill::Record(Vec::new());
    }

    /// The teacher's recorded targets, ending the recording.
    pub fn take_distill(&mut self) -> Vec<GTensor<f32>> {
        match mem::replace(&mut self.distill, Distill::Off) {
            Distill::Record(t) => t,
            _ => panic!("take_distill without record_distill"),
        }
    }

    /// The next window trains against `(1 − alpha)·y + alpha·p_t` instead of the
    /// one-hot target `y`, `targets` being what [`take_distill`](Self::take_distill)
    pub fn apply_distill(&mut self, targets: Vec<GTensor<f32>>, alpha: f32) {
        self.distill = Distill::Apply(targets.into(), alpha);
    }

    /// Ends [`apply_distill`](Self::apply_distill); every target must have been used.
    pub fn end_distill(&mut self) {
        if let Distill::Apply(left, _) = mem::replace(&mut self.distill, Distill::Off) {
            assert!(
                left.is_empty(),
                "{} distillation groups left over",
                left.len()
            );
        }
    }

    /// The next window runs as the teacher for the backbone's context: its
    /// per-word context is kept for [`apply_state`](Self::apply_state).
    pub fn record_state(&mut self) {
        self.state_distill = StateDistill::Record(None);
    }

    /// The recorded context, ending the recording.
    pub fn take_state(&mut self) -> GTensor<f32> {
        match mem::replace(&mut self.state_distill, StateDistill::Off) {
            StateDistill::Record(Some(t)) => t,
            _ => panic!("take_state without a recorded window"),
        }
    }

    /// The next window, of the same words as the one `target` was recorded on,
    /// also pulls its backbone context towards `target` with weight `beta`:
    /// `β/2 · mean_w ‖o_w − o_t,w‖² / mean_w ‖o_t,w‖²` (the teacher's scale held
    /// constant) joins the loss through the backbone's output gradient. Its
    /// reported loss stays the CE alone.
    pub fn apply_state(&mut self, target: GTensor<f32>, beta: f32) {
        self.state_distill = StateDistill::Apply(target, beta);
    }

    pub fn end_state(&mut self) {
        self.state_distill = StateDistill::Off;
    }

    /// Under [`record_state`](Self::record_state), keep the backbone's context `o`.
    pub(super) fn record_context(&mut self, gpu: &Gpu, o: &GTensor<f32>) {
        if let StateDistill::Record(slot) = &mut self.state_distill {
            let mut t = GTensor::zeros(gpu, o.dims());
            t.copy_from(gpu, o);
            *slot = Some(t);
        }
    }

    /// Under [`apply_state`](Self::apply_state), measure how far the context `o` is
    /// from the teacher's and, with a backward, add the pull towards it to `d_o`.
    pub(super) fn pull_context(
        &mut self,
        gpu: &Gpu,
        o: &GTensor<f32>,
        d_o: Option<&mut GTensor<f32>>,
    ) {
        let StateDistill::Apply(target, beta) = &self.state_distill else {
            return;
        };
        let [dw, hc] = [o.rows(), self.cfg.hc];
        assert_eq!(
            target.dims(),
            [dw, hc],
            "state distillation needs the teacher's words"
        );
        let mut diff = GTensor::zeros(gpu, &[dw, hc]);
        diff.copy_from(gpu, o);
        let mut neg = GTensor::zeros(gpu, &[dw, hc]);
        neg.copy_from(gpu, target);
        gpu.elem().scale_(&mut neg, -1.0);
        gpu.elem().add_assign(&mut diff, &neg);
        let sq = |t: &GTensor<f32>| t.to_host(gpu).data.iter().map(|x| x * x).sum::<f32>();
        let energy = sq(target).max(f32::MIN_POSITIVE);
        self.last_state_mse = sq(&diff) / energy;
        if let Some(d_o) = d_o {
            gpu.elem().scale_(&mut diff, *beta / energy);
            gpu.elem().add_assign(d_o, &diff);
        }
    }

    pub fn last_state_mse(&self) -> f32 {
        self.last_state_mse
    }
}
