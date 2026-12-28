//! Audio encoder: its architecture, its data, its own training (`ae2`) and the
//! audio stage of pretraining (`hga`), and the speech decoder.

mod data;
mod e2;
mod encoder;
mod speech;
mod stage;

pub use data::*;
pub use e2::*;
pub use encoder::*;
pub use speech::*;
pub use stage::*;
