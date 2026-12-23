//! Evaluation: held-out loss and the benchmarks.

#[cfg(feature = "cuda")]
pub mod lambada;
#[cfg(feature = "cuda")]
mod log;
#[cfg(feature = "cuda")]
pub mod multiple_choice;
#[cfg(feature = "cuda")]
mod packed;
pub mod validate;
#[cfg(feature = "cuda")]
pub mod validate_gpu;
