//! Sampling during generation.

pub const MAX_LEN: usize = 2000;
pub const TEMPERATURE: f32 = 0.4;
pub const TOP_P: f32 = 0.98;
/// Temperature between a sampled `<tool>` and its `</tool>`: a call is a syntax
/// to get exactly right, not prose to vary.
pub const TOOL_TEMPERATURE: f32 = 0.1;
