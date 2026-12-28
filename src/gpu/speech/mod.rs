//! Speech decoder on the device: its shape (`cfg`), the stack and heads
//! (`decoder`, `flow_head`), sampling (`generate`), flow matching's host side
//! (`flow`), the voice of a reference clip (`voice`), the text model's word
//! conditions (`condition`) and checkpoints.

pub mod cfg;
pub mod checkpoint;
pub mod condition;
pub mod decoder;
pub mod flow;
pub mod flow_head;
pub mod generate;
pub mod voice;

#[cfg(test)]
#[path = "../../tests/gpu/speech.rs"]
mod tests;
