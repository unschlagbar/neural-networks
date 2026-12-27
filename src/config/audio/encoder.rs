//! Audio encoder architecture: features, the frame stack, the per-word segment
//! encoder and its heads.

pub const AUDIO_SR: usize = 16_000;
/// Analysis window and hop in samples: 25 ms every 10 ms, so features run at
/// 100 Hz. Without the overlap the Hann taper hides short sounds at window borders.
pub const AUDIO_WIN: usize = 400;
pub const AUDIO_HOP: usize = 160;
/// FFT length; the window is zero-padded up to it.
pub const AUDIO_N_FFT: usize = 512;
pub const AUDIO_N_MELS: usize = 128;
/// Per-frame features: the mel bins plus the frame's absolute log energy, which
/// carries loudness past any normalization.
pub const AUDIO_FEATS: usize = AUDIO_N_MELS + 1;

/// The stem reads `AUDIO_STACK` consecutive feature frames per output frame and
/// advances `AUDIO_STRIDE` of them, so the encoder runs at 25 Hz (40 ms). 12.5 Hz
/// would put two short function words into one frame in fast speech.
pub const AUDIO_STACK: usize = 4;
pub const AUDIO_STRIDE: usize = 4;

pub const AUDIO_HIDDEN: usize = 512;
pub const AUDIO_BLOCKS: usize = 12;
pub const AUDIO_HEADS: usize = 8;
pub const AUDIO_DQK: usize = AUDIO_HIDDEN / AUDIO_HEADS;
/// Blocks of the per-word segment encoder, bottom to top: `s` an sLSTM block,
/// `m` an mLSTM block. Every word runs from a zero state.
pub const AUDIO_SEG_STACK: &str = "ss";
/// Frames of a word the segment encoder reads, counted back from its end
/// (64 = 2.56 s). A segment runs from the previous word's end, pause
/// included: 2.5% of LibriSpeech's are longer than 24 frames, 0.035% than
/// 64. The frame stack before it has heard the rest.
pub const AUDIO_SEG_MAX_FRAMES: usize = 64;
/// Rows (words × steps, every word padded to the batch's longest) the segment
/// encoder runs at most; a batch of many words with one long one reads fewer
/// frames per word instead. 20 000 is 776 words at 24 frames.
pub const AUDIO_SEG_MAX_ROWS: usize = 20_000;

/// The boundary head decides about a word end up to this many encoder frames
/// late (5 = 200 ms). The word's embedding never reads them.
pub const BOUNDARY_DELAY: usize = 5;
/// Encoder frames on either side of a labelled word end that still count as it:
/// forced alignment is good to about ±20 ms, a frame is 40 ms.
pub const BOUNDARY_TOLERANCE: usize = 1;
/// CTC steps per encoder frame for the character head: 2 is 50 Hz, above the
/// ~15 characters per second of fast read speech.
pub const CTC_PER_FRAME: usize = 2;
