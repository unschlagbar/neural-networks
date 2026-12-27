//! Language-model pretraining: schedule, batching, clipping, decay and
//! per-stack learning rates.

// Training schedule

pub const LR: f32 = 1e-4;
// WSD schedule: warmup, then `LR` held until a cooldown is branched off a
// checkpoint. Warmup counts *windows* (data seen), not optimizer steps, so
// BATCH_SIZE does not reshape the curve over the corpus.
pub const WARMUP_WINDOWS: usize = 1000;
// Windows accumulated per optimizer step. AdamW is scale-invariant (up to eps),
// so summed grads need no rescale.
pub const BATCH_SIZE: usize = 8;
// Windows over which a resumed GPU pretraining run ramps its rate up again from 0.
// Checkpoints carry no AdamW moments; see `LrSchedule::rewarm_windows`.
pub const RESUME_WARMUP_WINDOWS: usize = 1000;
// Global L2 norm the GPU pretrainer clips each step's mean (per-window) gradient to.
// `f32::INFINITY` only measures it; the `grad_norm` log column is the unclipped norm.
// The typical norm is ~1-1.5, so this only catches outliers.
pub const GRAD_CLIP_NORM: f32 = 5.0;
pub const EPOCHS: usize = 1;

pub const SAVE_EVERY: usize = 3000;
pub const LOG_EVERY: usize = 100;

// Per-stack decoupled weight decay (λ): `0.0` is plain Adam, positive is AdamW
// on the interior projections only (never embeddings, heads, biases, norms).
pub const ENCODER_WEIGHT_DECAY: f32 = 0.05;
pub const BACKBONE_WEIGHT_DECAY: f32 = 0.05;
pub const DECODER_WEIGHT_DECAY: f32 = 0.05;

// Per-stack learning rate, as a multiple of `LR`. Under Adam the update is about
// `lr` per parameter whatever the gradient is, so the change a step makes to a
// layer's output grows with its fan-in: the rate that suits one width is too
// small for a narrower stack. μP's prescription for a hidden weight is
// `lr ∝ 1/fan_in`, which puts the `CHAR_HIDDEN`-wide encoder and decoder at
// `WORD_HIDDEN / CHAR_HIDDEN` times the backbone's rate. `1.0` is one rate for
// the whole model.
pub const ENCODER_LR_SCALE: f32 = 2.0;
pub const DECODER_LR_SCALE: f32 = 2.0;

/// Adam's second-moment decay, tuned at `BETA2_BASE_BATCH` windows per step. It
/// averages squared gradients over about `1 / (1 - β₂)` steps; pretraining keeps
/// that window fixed in windows seen by running
/// `β₂ = BETA2_BASE ^ (batch / BETA2_BASE_BATCH)` (`AdamCfg::for_batch`).
pub const BETA2_BASE: f32 = 0.999;
pub const BETA2_BASE_BATCH: usize = 8;
