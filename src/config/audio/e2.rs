//! Audio encoder training (`ae2`: the encoder against a frozen text model):
//! run length, batches, losses and alignment.

/// Length of an `ae2` run in optimizer steps; the LR schedule spans it, and a
/// resumed run continues to it.
pub const AUDIO_E2_STEPS: usize = 100_000;
/// The encoder an `ae2` run starts from when `<model>.ae2` does not exist, at
/// step 0 of a fresh schedule; empty starts a new one.
pub const AUDIO_E2_FROM: &str = "models/s4_S.ae2.final";
/// Utterances per optimizer step.
pub const AUDIO_BATCH: usize = 8;
/// Peak learning rate: 3e-4 from scratch; continuing a finished encoder at
/// 3e-4 first loses CER to its parent.
pub const AUDIO_LR: f32 = 1e-4;
pub const AUDIO_WARMUP_STEPS: usize = 100;
pub const AUDIO_VAL_EVERY: usize = 200;

// Batch composition

/// Training utterances heard through a random room, noise and microphone
/// (`audio::augment`); validation stays clean.
pub const AUDIO_AUGMENT: bool = true;
/// How often each training voice take is heard over a run of
/// `AUDIO_E2_STEPS`: a batch carries one take, in place of a LibriSpeech
/// utterance, with the chance that spreads them evenly. Too many and the
/// encoder learns the takes' sentences instead of the voice.
pub const AUDIO_VOICE_EPOCHS: f32 = 8.0;
/// Share of an `ae2` batch drawn from `AUDIO_TAKE_DIRS`.
pub const AUDIO_TAKE_SHARE: f32 = 0.625;
/// Each take slot picks a set with probability ∝ size^power: 0 is every set
/// alike (a 7k-take set heard 14 times over a run, a 160k one not once), 1 is
/// in proportion to size.
pub const AUDIO_TAKE_SET_POWER: f32 = 0.5;

// Text context around the audio

/// Words of the chapter's transcript the text model reads before an
/// utterance's audio (training only, with chance `AUDIO_PREFIX_P`) and after it
/// (validation always reads `AUDIO_CONTEXT_WORDS`): the audio has to leave the
/// backbone in a state the text can continue from.
pub const AUDIO_CONTEXT_WORDS: usize = 24;
pub const AUDIO_PREFIX_P: f32 = 0.0;
/// Words after the audio a training window scores, for takes read out of a
/// document (voice, TTS); a LibriSpeech utterance is followed by its book and
/// scores none. The loss is a mean over every scored word, so too many of them
/// outweigh the utterance's own words.
pub const AUDIO_TRAIN_AFTER_WORDS: usize = 16;

// Losses

/// Weight of the text model's own distribution (reading the transcript) in the
/// decoder's target for the audio window; 0 trains on the transcript alone.
pub const DISTILL_ALPHA: f32 = 0.5;
/// The same for windows with no document text after the audio (LibriSpeech,
/// SLURP, VoxPopuli): 1 trains towards the reading alone, so audio that
/// beats it (a book's genre, a parliament's phrasing) is not rewarded.
pub const DISTILL_ALPHA_PLAIN: f32 = 1.0;
/// Weight `β` of the backbone-context distillation in `ae2`: after the audio
/// the backbone's per-word context should be the one reading the transcript
/// gives, `β/2 · mean ‖o − o_read‖² / mean ‖o_read‖²`. The teacher is the same
/// backbone reading, so it stays meaningful once the backbone trains too.
pub const STATE_DISTILL_BETA: f32 = 1.0;
/// Weight `γ` of `γ/2 · Σ‖a − t‖² / Σ‖t‖²` in `ae2`: each heard word's audio
/// embedding `a` pulled onto the text encoder's embedding `t` of the same word
/// as written. Independent of the context, so it applies to every take.
pub const EMBED_ALIGN_WEIGHT: f32 = 0.0;
/// Weight of the contrastive term in `ae2`: each heard word's audio embedding
/// should be nearer (by cosine, at temperature `EMBED_CONTRAST_TEMP`) to the
/// text encoder's embedding of its own word than to those of the other words
/// heard in the batch. It asks the audio word to point at its text word, not to
/// become it.
pub const EMBED_CONTRAST_WEIGHT: f32 = 0.1;
pub const EMBED_CONTRAST_TEMP: f32 = 0.1;
/// Weight on the boundary head's positive term: about one frame in seven ends a word.
pub const BOUNDARY_POS_WEIGHT: f32 = 2.0;
/// Weight of the boundary head's word-count loss (`CountLoss`): the squared
/// relative error of its probability mass, against a per-element BCE.
pub const BOUNDARY_COUNT_WEIGHT: f32 = 0.0;
/// Share of the CTC gradient the frame encoder receives; 0 makes the character
/// head a probe of what the frames already know.
pub const CTC_WEIGHT: f32 = 1.0;

// Word boundaries

/// While `ae2` trains, a take's words are forced-aligned on the character
/// head's output of the same step, before they are pooled into embeddings,
/// when that output read the take at no more than this CER; otherwise its
/// last such alignment, or the one it was loaded with, stands.
pub const AUDIO_REALIGN_MAX_CER: f32 = 0.35;
/// Whether `ae2` aligns take words online at all; off keeps the alignment the
/// takes were loaded with (e.g. `scripts/mms_align.py`) for the whole run.
pub const AUDIO_ALIGN_ONLINE: bool = false;
/// Chance that a training utterance's words are pooled as the encoder's own
/// boundary head cuts them (given the word count, as the evaluation's
/// "boundary head" line does) rather than at the reference ends: live, the
/// head decides, and embeddings trained on reference cuts only degrade under it.
pub const AUDIO_HEAD_CUT_P: f32 = 0.5;
