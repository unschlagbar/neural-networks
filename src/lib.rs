pub mod audio;
pub mod batches;
pub mod bytes;
pub mod checkpoint;
pub mod config;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod infer;
pub mod inspect;
#[cfg(feature = "cuda")]
pub mod lambada;
#[cfg(feature = "cuda")]
pub mod multiple_choice;
pub mod parquet;
pub mod prepare_set;
pub mod pretrain_progress;
pub mod sampling;
pub mod sequential;
// The corpus definitions live in their own crate so `datamix` counts exactly
// the words this model trains on; re-exported so `crate::segment::…` and
// `crate::tokenizer_utf8::…` keep resolving.
pub use wordseg::{segment, tokenizer_utf8};
pub mod sft;
pub mod sft_progress;
pub mod tensor;
pub mod training;

use std::{
    fs,
    io::{BufRead, Write, stdin, stdout},
    path::Path,
};

pub fn run() {
    let model_dir = Path::new(config::MODEL_DIR);
    let mount = model_dir.parent().expect("MODEL_DIR has a parent");
    if !mount.is_dir() {
        eprintln!("{} is not mounted — checkpoints go to {}.", mount.display(), config::MODEL_DIR);
        std::process::exit(1);
    }
    if !model_dir.exists() {
        fs::create_dir(model_dir).unwrap();
    }

    let mut line = String::new();
    stdin().lock().read_line(&mut line).unwrap();
    let cmd = line.trim();

    match cmd {
        "h" => training::train_hierarchical(&read_model_path()),
        #[cfg(feature = "cuda")]
        "hg" => gpu::train::train_hierarchical_gpu(&read_model_path(), gpu::train::Stage::Text),
        #[cfg(feature = "cuda")]
        "hga" => gpu::train::train_hierarchical_gpu(&read_model_path(), gpu::train::Stage::Audio),
        #[cfg(feature = "cuda")]
        "hgt" => gpu::train::train_hierarchical_gpu(&read_model_path(), gpu::train::Stage::Tiny),
        #[cfg(feature = "cuda")]
        "hvt" => gpu::tiny::validate_checkpoint(&read_model_path()),
        #[cfg(feature = "cuda")]
        "hqg" => gpu::train::train_sft_gpu(&read_model_path()),
        "hq" => training::train_sft(&read_model_path()),
        "hv" => training::validate_hierarchical(&read_model_path()),
        #[cfg(feature = "cuda")]
        "hvg" => gpu::train::validate_hierarchical_gpu(&read_model_path()),
        #[cfg(feature = "cuda")]
        "hl" => lambada::run(&read_model_path()),
        #[cfg(feature = "cuda")]
        "hm" => multiple_choice::run(&read_model_path()),
        "hs" => sampling::sample_hierarchical(&read_model_path()),
        "hqs" => sampling::sample_chat(&read_model_path()),
        #[cfg(feature = "cuda")]
        "ae2" => gpu::audio_train::train_audio_e2(&read_model_path()),
        #[cfg(feature = "cuda")]
        "ae2a" => gpu::audio_train::evaluate_alignment(&read_model_path()),
        #[cfg(feature = "cuda")]
        "ae2v" => gpu::audio_train::align_voice(&read_model_path()),
        #[cfg(feature = "cuda")]
        "ae2e" => gpu::audio_train::eval_audio_e2(&read_model_path()),
        #[cfg(feature = "cuda")]
        "ae2s" => gpu::audio_sample::sample_audio(&read_model_path()),
        "i" => inspect::inspect_model(),
        other => {
            eprintln!(
                "Unknown mode {other:?}. Modes: 'h' train_hierarchical | \
                 'hv' validate_hierarchical | 'hvg' validate_hierarchical on GPU | 'hl' LAMBADA on GPU | 'hm' PIQA/ARC/WinoGrande/HellaSwag on GPU | \
                 'hg' train_hierarchical on GPU | 'hgt' TinyStories bench on GPU | 'hvt' its full validation | \
                 'hq' SFT (Q-A) fine-tune on CPU | 'hqg' SFT fine-tune on GPU | \
                 'hs' sample_hierarchical | 'hqs' chat/Q-A sampling | \
                 'i' inspect model | 'ae2' audio encoder against a frozen text model | 'ae2a' its count-constrained alignment vs MFA | 'ae2s' speak to the text model",
            );
            std::process::exit(2);
        }
    }
}

/// Prompts for a model name at runtime. Empty input keeps `default`. A bare name
/// (no `/`) is resolved under [`config::MODEL_DIR`], so typing `seq` selects
/// `<MODEL_DIR>/seq`.
fn read_model_path() -> String {
    print!("Model name: ");
    stdout().flush().ok();
    let mut line = String::new();
    stdin().lock().read_line(&mut line).unwrap();
    let name = line.trim();
    if name.is_empty() {
        String::new()
    } else if name.contains('/') {
        name.to_string()
    } else {
        format!("{}/{name}", config::MODEL_DIR)
    }
}
