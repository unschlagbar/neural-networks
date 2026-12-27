//! Post-training (SFT / instruction tuning), read and heard (mode `hqg`).

use super::{MAX_WINDOW_TOKENS, WORDS_PER_SEQ};

/// Instruction dataset (JSONL), formatted into masked chat windows by
/// `crate::post::sft`; the loss counts only the response tokens. A user turn naming
/// an `audio` take of `SFT_SPEECH_DIRS` is heard instead of read.
pub const SFT_DATA: &str = "data/mix/assistant_audio.jsonl";
/// Passes over the SFT set. Too many overfits a small set.
pub const SFT_EPOCHS: usize = 1;
/// An order of magnitude below `LR`, so fine-tuning nudges the pretrained
/// weights instead of overwriting them.
pub const SFT_LR: f32 = 5e-6;
/// Windows over which the SFT LR ramps to `SFT_LR`, counted from the start of
/// the fine-tune. Short: it only covers Adam's moments filling, not a random
/// init. The rate is held afterwards — an SFT run is too short to decay.
pub const SFT_WARMUP_WINDOWS: usize = 1000;
/// Windows per optimizer step during SFT. Separate from `BATCH_SIZE` because an
/// SFT window is one example, and examples vary in length far more.
pub const SFT_BATCH_SIZE: usize = 4;

/// Cap on the words of one SFT example — the unit the model unrolls in. Matching
/// `WORDS_PER_SEQ` means a run that fits `hg` fits `hqg`.
pub const SFT_MAX_WORDS: usize = WORDS_PER_SEQ;

/// Safety cap on the tokens of one SFT example; `SFT_MAX_WORDS` binds first.
/// The per-example cache holds one slot per token.
pub const SFT_MAX_TOKENS: usize = MAX_WINDOW_TOKENS;

// Audio SFT

/// Take sets of audio SFT (mode `hqg`): the user turns of SFT conversations
/// read by a multi-speaker TTS (`scripts/sft_speech.py`). A user message whose
/// `audio` names one of their takes is heard; one whose take is not here is read.
pub const SFT_SPEECH_DIRS: &[&str] = &["../../training_data/sft_speech"];
/// The encoder audio SFT starts from when `<model>.ae2` does not exist yet.
pub const SFT_AUDIO_START: &str = "models/s4_T.ae2.final";
/// The audio encoder's learning rate in SFT, constant.
pub const SFT_AUDIO_LR: f32 = 2e-5;
/// Weight `α` of the reply's predictions after reading a heard turn's words in
/// the target after hearing them, as `AUDIO_PRETRAIN_DISTILL`.
pub const SFT_AUDIO_DISTILL: f32 = 0.5;
