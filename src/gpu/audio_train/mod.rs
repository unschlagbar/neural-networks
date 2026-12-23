//! Mode `ae2`: the audio encoder trained against a frozen text model (stage E2).

mod align;
mod batch;
mod corpus;
mod mode;
mod prepared;
mod pretrain;
mod report;
mod scores;
mod sft;
mod step;
mod text;
mod trainer;
mod window;

pub use mode::E2Mode;
pub use pretrain::AudioPretrain;
pub use sft::SftAudio;

const LOG_EVERY: usize = 20;

/// Words per second past which a transcript cannot be its audio's.
const MAX_WORDS_PER_SECOND: f32 = 6.0;

/// Consecutive takes of a set drawn as a run (see [`Epochs::blocked`]): the
/// large sets live on a spinning disk, where a random take costs a seek.
const TAKE_BLOCK: usize = 32;

/// Training batches loading at once.
const LOAD_AHEAD: usize = 4;

/// Words of the training windows the text model reads in one packed sequence:
/// the backbone's resident frames grow to the longest it has seen.
const PACK_WORDS: usize = 256;

/// Held-out TTS takes `ae2` validates on.
const TTS_VAL: usize = 256;

/// Positions after an utterance `ae2e`'s context report scores.
const CONTEXT_AT: [usize; 5] = [1, 2, 4, 8, 16];

/// Training utterances the feature statistics are measured on.
const STATS_UTTERANCES: usize = 500;

/// Transcripts the output scale is measured on.
const SCALE_UTTERANCES: usize = 300;

/// Training utterances `ae2a` scores beside the held-out ones.
const EVAL_TRAIN_SAMPLE: usize = 500;

/// Boundary probability at which the decoder commits to a word end.
pub(crate) const BOUNDARY_THRESHOLD: f32 = 0.5;

/// Frames on each side a word end must top; best F1 on held-out speakers.
pub(crate) const PEAK_RADIUS: usize = 1;

#[cfg(test)]
#[path = "../../tests/gpu/audio_train.rs"]
mod tests;
