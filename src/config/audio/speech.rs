//! Speech decoder: a streaming recurrent stack at the encoder's 25 Hz, one
//! patch of `AUDIO_STACK` feature frames per step, each patch drawn by a
//! flow-matching head conditioned on the stack's output.

pub const SPEECH_HIDDEN: usize = 512;
pub const SPEECH_HEADS: usize = 8;
/// Blocks bottom to top: `s` an sLSTM block, `m` an mLSTM block.
pub const SPEECH_STACK: &str = "mmsmms";
/// Width of the flow head's residual stream and its SwiGLU inner width.
pub const SPEECH_HEAD_WIDTH: usize = 512;
pub const SPEECH_HEAD_UP: usize = 1024;
pub const SPEECH_HEAD_LAYERS: usize = 3;
/// Sinusoidal features of the flow time `t` the head reads.
pub const SPEECH_TIME_FEATS: usize = 64;
/// Noise draws per stack output in training: the head is cheap next to the
/// stack, so every `h` trains it at several `t`.
pub const SPEECH_FLOW_DRAWS: usize = 4;
/// Euler steps from noise to a patch when sampling.
pub const SPEECH_ODE_STEPS: usize = 16;
/// Standard deviation of the noise added to the previous patch the stack
/// reads in training (features are normalized to unit variance): generation
/// feeds back its own imperfect patches, never the real ones.
pub const SPEECH_INPUT_NOISE: f32 = 0.2;
/// Weight of the word-done head's binary cross-entropy beside the flow loss.
pub const SPEECH_DONE_WEIGHT: f32 = 0.5;
/// Blocks of the voice encoder.
pub const SPEECH_VOICE_BLOCKS: usize = 2;
/// Patches of the reference clip the voice is taken from (4 s).
pub const SPEECH_REFERENCE_STEPS: usize = 100;
