//! Text corpora, evaluation sets and where checkpoints live.

/// Bytes of raw text per streaming chunk. Peak dataset memory scales with this,
/// not with the corpus size.
pub const CHUNK_BYTES: usize = 32 * 1024 * 1024;

/// ISO codes kept from a parquet corpus; other rows are dropped before
/// tokenizing. Empty disables filtering, as does a corpus without the column.
pub const ALLOWED_LANGUAGES: &[&str] = &["en", "de"];

/// Column holding the per-document language code.
pub const PARQUET_LANGUAGE_COLUMN: &str = "language";

/// Where checkpoints live: a bare model name `x` is `MODEL_DIR/x`. On the HDD
/// mounted at `/run/media/erik/fine`, off the NVMe. The folder is created on
/// start; the mount point is not, so an unmounted disk stops the run instead of
/// writing into the empty mount directory.
pub const MODEL_DIR: &str = "/run/media/erik/fine/model";

/// Corpus path: `.parquet` selects the parquet reader (column `text`, override
/// with `PARQUET_TEXT_COLUMN`), anything else is text with `<|endoftext|>`
/// separators. A directory is walked shard by shard.
pub const TRAIN_DATA: &str = "/run/media/erik/fine/mix/pretrain_v4_q1";
pub const VAL_DATA: &str = "data/mix/val_fineweb/val.txt";
/// LAMBADA, the OpenAI test split (`EleutherAI/lambada_openai`): one `{"text": …}` per line.
pub const LAMBADA_DATA: &str = "/run/media/erik/fine/eval/lambada/lambada_test_en.jsonl";
/// Multiple-choice task files (`<task>.jsonl`) from `scripts/fetch_mc_evals.py`.
pub const MC_EVAL_DIR: &str = "/run/media/erik/fine/eval/mc_evals";
