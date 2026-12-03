//! The CPU modelling stack, batched, built on `crate::tensor`.

pub mod block;
pub mod embedding;
pub mod headwise_rms_norm;
pub mod hierarchical;
pub mod linear;
pub mod loss;
pub mod mlstm;
pub mod ops;
pub mod optim;
pub mod rms_norm;
pub mod slstm;
pub mod soft_cap;

pub use block::{Block, MLstmBlock, SLstmBlock};
pub use embedding::Embedding;
pub use headwise_rms_norm::HeadwiseRmsNorm;
pub use linear::Linear;
pub use mlstm::MLstm;
pub use optim::{AdamCfg, AdamState};
pub use rms_norm::RmsNorm;
pub use slstm::SLstm;
pub use soft_cap::SoftCap;

#[cfg(test)]
#[path = "../tests/cpu_train_smoke.rs"]
mod train_smoke;

#[cfg(test)]
#[path = "../tests/cpu_train_e2e.rs"]
mod train_e2e;
