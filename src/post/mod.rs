//! Post-training: SFT data and the fine-tuning loops.

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod json;
pub mod progress;
pub mod sft;
