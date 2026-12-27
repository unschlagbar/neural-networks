//! The audio stage of pretraining (mode `hga`): audio windows mixed into the
//! text pretraining loop.

/// The audio stage (mode `hga`), after text pretraining: the pretraining loop
/// with one audio window (`gpu::audio_train::AudioPretrain`) after every this
/// many text windows. Mode `hg` never runs one.
pub const AUDIO_PRETRAIN_EVERY: usize = 10;
/// The backbone's learning rate in the audio stage, constant: a finished
/// pretraining schedule ends near zero, where nothing would learn to read audio.
pub const AUDIO_STAGE_LR: f32 = 2e-5;
/// The audio encoder's learning rate there, constant.
pub const AUDIO_PRETRAIN_LR: f32 = 1e-4;
/// The encoder a run starts from when `<model>.ae2` does not exist yet.
pub const AUDIO_PRETRAIN_START: &str = "models/s4.ae2.H-8ep";
/// Words of a LibriSpeech chapter run per audio window, and how many of its
/// utterances are heard instead of read.
pub const AUDIO_PRETRAIN_WORDS: usize = 1024;
pub const AUDIO_PRETRAIN_HEARD: usize = 3;
/// Share of the audio windows that are a voice document instead: one of the
/// pretraining-holdout documents the voice prompts were read out of, the
/// takes recorded from it heard where their sentences stand.
pub const AUDIO_PRETRAIN_VOICE_P: f32 = 0.25;
/// Share that are a TTS take (`AUDIO_TAKE_DIRS`) heard, then its document read on.
pub const AUDIO_PRETRAIN_TTS_P: f32 = 0.25;
/// Weight `α` of the read window's predictions in the heard window's target,
/// `(1 − α)·y + α·p_read`: after a heard sentence the backbone should predict
/// what it predicts after reading it. `0` runs the read window for the report only.
pub const AUDIO_PRETRAIN_DISTILL: f32 = 0.5;
/// Audio windows between two runs over the held-out windows (and one before
/// the first).
pub const AUDIO_PRETRAIN_EVAL_EVERY: usize = 300;
