//! Every setting, one file per purpose. Each file's items are re-exported here,
//! so `crate::config::X` reaches all of them; only `tiny` keeps its own path,
//! since its names repeat the main run's (`LR`, `BATCH_SIZE`, `EPOCHS`, …).

/// Language model: sequence lengths and the K-word windows.
mod window;
/// Language model: architecture.
mod model;
/// Language model: pretraining schedule and optimizer.
mod train;
/// Language model: text corpora, evaluation sets, checkpoint folder.
mod data;
/// Language model: sampling.
mod sample;
/// Post-training (SFT), text and audio.
mod sft;
/// Audio encoder: architecture, data, `ae2` training, the `hga` stage.
mod audio;
/// TinyStories bench settings (mode `hgt`).
pub mod tiny;

pub use audio::*;
pub use data::*;
pub use model::*;
pub use sample::*;
pub use sft::*;
pub use train::*;
pub use window::*;
