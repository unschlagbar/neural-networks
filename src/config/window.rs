//! Sequence length and the K-word training windows.

// Sequence length

pub const SEQ_LEN: usize = 512;
pub const MAX_SEQ_LEN: usize = SEQ_LEN + 128;

// Word-grouped training: both models train on these K-word windows, so
// WORDS_PER_SEQ is the one binding knob.
pub const WORDS_PER_SEQ: usize = 1024 * 4; // K — words per window / backbone unroll length
pub const MIN_WORDS_PER_SEQ: usize = 8; // keep a trailing window only if >= this

// Documents are packed, so a window is K words whatever the documents in it are long:
// a fixed amount of data, every word equally weighted in the loss.

// Defines what a word is, so it lives with the splitter.
pub use wordseg::MAX_WORD_BYTES;

/// Safety cap on tokens per word-window; WORDS_PER_SEQ is meant to bind first.
/// Caches size to the actual longest window, so raising this is free.
pub const MAX_WINDOW_TOKENS: usize = WORDS_PER_SEQ * 7;
