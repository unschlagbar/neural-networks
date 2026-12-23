//! Pretraining: the CPU and GPU loops, their learning-rate schedule and resume state.

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod progress;
pub mod state;
#[cfg(feature = "cuda")]
pub mod tiny;
