//! TinyStories bench (mode `hgt`): a fixed corpus and a fixed validation, so
//! runs that differ only in architecture, optimizer or learning rate compare.
//! The model and its training settings are here; the rest comes from `config`.

/// `roneneldan/TinyStories`, the GPT-4-only V2 files.
pub const TRAIN: &str = "/run/media/erik/fine/TinyStories/TinyStoriesV2-GPT4-train.txt";
pub const VALID: &str = "/run/media/erik/fine/TinyStories/TinyStoriesV2-GPT4-valid.txt";

/// Passes over the train file, in the same order each time.
pub const EPOCHS: usize = 1;
/// Training windows a run stops after; `0` is all `EPOCHS` passes.
pub const WINDOWS: usize = 0;
/// Training windows between two quick validations, which score the first
/// `VAL_WINDOWS` windows of the valid file (`0`: all of it). The number to
/// compare is the full validation at the end of a run (or mode `hvt`).
pub const VAL_EVERY: usize = super::SAVE_EVERY;
pub const VAL_WINDOWS: usize = 64;

// Model. A checkpoint keeps the architecture it was created with; `MODEL` only
// shapes a new run.

pub const MODEL: Arch = M28;

/// Each preset has the total parameter count of a published TinyStories model,
/// embeddings included, within 1%. M8, M28 and M33 are the paper's models
/// (Eldan & Li 2023, GPT-Neo with a 50k vocabulary): 19.71M, 52.00M and
/// 68.52M. M110 is llama2.c's stories110M (12 x 768, 32k vocabulary): 109.53M.
/// `cargo run --release --example tiny_sizes` prints every preset's count.
pub const M8: Arch = Arch {
    char_hidden: 256,
    word_hidden: 384,
    word_heads: 8,
    encoder: "sm",
    backbone: "mmmmmmmm",
    decoder: "sm",
};
pub const M28: Arch = Arch {
    char_hidden: 384,
    word_hidden: 640,
    word_heads: 8,
    encoder: "sm",
    backbone: "kkkkkkkk",
    decoder: "sm",
};
pub const M33: Arch = Arch {
    char_hidden: 320,
    word_hidden: 768,
    word_heads: 8,
    encoder: "sm",
    backbone: "mmmmmmmm",
    decoder: "sm",
};
pub const M110: Arch = Arch {
    char_hidden: 512,
    word_hidden: 768,
    word_heads: 8,
    encoder: "sm",
    backbone: "mmmmmmmmmmmm",
    decoder: "sm",
};

pub struct Arch {
    /// Width of the encoder and decoder (the tied char table); a multiple of
    /// `checkpoint::CHAR_HEADS` (16), which sets their mLSTM heads.
    pub char_hidden: usize,
    /// Width of the word backbone; a multiple of `word_heads`.
    pub word_hidden: usize,
    pub word_heads: usize,
    /// Blocks of each stage, bottom to top: `s` an sLSTM block, `m` an mLSTM block,
    /// `k` a KronLSTM block (heads as the stage's mLSTM; head width at most 128), `K`
    /// one without the SiLU on q, k, v.
    pub encoder: &'static str,
    pub backbone: &'static str,
    pub decoder: &'static str,
}

// Training

pub const LR: f32 = 7e-4;
/// Windows accumulated per optimizer step.
pub const BATCH_SIZE: usize = 8;
/// Windows over which the rate ramps up to `LR`; from there it follows a
/// cosine down to `FINAL_LR_SCALE · LR` at the run's last step.
pub const WARMUP_WINDOWS: usize = 200;
pub const FINAL_LR_SCALE: f32 = 0.1;
/// Adam's second-moment decay: it averages squared gradients over about
/// `1 / (1 - BETA2)` steps. Keep that window fixed in tokens when changing
/// `BATCH_SIZE`: `BETA2_new = BETA2_old ^ (BATCH_SIZE_new / BATCH_SIZE_old)`.
pub const BETA2: f32 = 0.999;
/// Words per training window, at most `config::WORDS_PER_SEQ` (the size the
/// GPU buffers are built for).
pub const WORDS_PER_SEQ: usize = 1024;

const _: () = assert!(WORDS_PER_SEQ <= super::WORDS_PER_SEQ && WORDS_PER_SEQ >= 2);
const _: () = assert!(
    MODEL.char_hidden.is_multiple_of(16) && MODEL.word_hidden.is_multiple_of(MODEL.word_heads)
);
