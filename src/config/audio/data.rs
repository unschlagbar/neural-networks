//! Speech corpora and take sets, and which of their items are kept.

/// Root holding `LibriSpeech/<split>/` and `alignments/<split>/` (see
/// `audio::librispeech`).
pub const AUDIO_DATA: &str = "../../training_data/librispeech";
pub const AUDIO_SPLITS: &[&str] = &[
    "dev-clean",
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
];
/// Speakers of the first split (the last ones by id) never trained on, scored
/// every `AUDIO_VAL_EVERY` steps.
pub const AUDIO_HELD_OUT_SPEAKERS: usize = 4;
/// Background recordings mixed in under augmentation (ESC-50); colored noise
/// stands in where there are none.
pub const AUDIO_NOISE_DIR: &str = "../../training_data/noise";
/// The LibriSpeech split whose first speakers are mixed under training speech
/// as other people talking.
pub const AUDIO_BABBLE_SPLIT: &str = "train-other-500";
/// Takes recorded on the harness VOICE page (`audio::voice`), aligned by mode
/// `ae2v`.
pub const AUDIO_VOICE_DIR: &str = "/run/media/erik/Data/training_data/voice";
/// Sessions of it held out as their own validation line: a new day and setup.
pub const AUDIO_VOICE_VAL_SESSIONS: &[&str] = &["2026-10-17_1534"];
/// Of the other takes only the newest this many are trained on (all of
/// them once each take has been listened to and the cut ones removed).
pub const AUDIO_VOICE_LAST: usize = usize::MAX;
/// The documents the voice prompts were read out of: the text around a take.
pub const AUDIO_VOICE_DOCS: &str = "data/voice/prompts_docs.jsonl";
/// Further sets of takes in the voice recorder's layout, with their documents
/// (if any) in `<dir>/docs.jsonl`: assistant questions with their answers and
/// sentences of pretraining documents read by a multi-speaker TTS
/// (`scripts/tts_questions.py`), such sentences in the user's voice cloned from
/// their takes (`scripts/tts_clone.py`), SLURP's people talking to a home
/// assistant (`scripts/slurp_takes.py`), VoxPopuli's European Parliament
/// speeches, many by non-native speakers (`scripts/fetch_voxpopuli.py`),
/// Common Voice's crowd-read sentences (`scripts/fetch_common_voice.py`) and
/// HeySQuAD's crowd-read questions (`scripts/heysquad_takes.py`).
pub const AUDIO_TAKE_DIRS: &[&str] = &[
    "../../training_data/tts_questions",
    "../../training_data/tts_text",
    "../../training_data/tts_clone",
    "../../training_data/slurp",
    "../../training_data/voxpopuli",
    "../../training_data/common_voice",
    "../../training_data/heysquad_human",
];
/// Takes longer than this are left out: the training cache is sized for the
/// longest item, and VoxPopuli holds speeches of several minutes.
pub const AUDIO_MAX_TAKE_SECONDS: f32 = 25.0;
/// Utterances with more words are left out: the segment encoder's scratch is
/// sized for a batch of the longest (LibriSpeech has at most 92).
pub const AUDIO_MAX_WORDS: usize = 100;
