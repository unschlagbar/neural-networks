//! The binary's entry: a mode read from stdin, dispatched to the struct that runs it.

use std::{
    fs,
    io::{BufRead, Write, stdin, stdout},
    path::Path,
};

use crate::{config, eval, infer, inspect, post, pretrain};
#[cfg(feature = "cuda")]
use crate::{
    gpu,
    pretrain::gpu::{GpuPretrain, Stage},
};

/// A run mode, as typed on stdin (`h`, `hg`, `hs`, …).
pub struct Mode(pub String);

impl Mode {
    /// Checks the model drive is mounted (making the model directory on it), then
    /// reads the mode from stdin.
    pub fn read() -> Self {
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
        Self(line.trim().to_string())
    }

    /// Runs the mode; an unknown one exits listing them all.
    pub fn run(&self) {
        let path = Self::model_path;
        match self.0.as_str() {
            "h" => pretrain::cpu::CpuPretrain::new(&path()).run(),
            #[cfg(feature = "cuda")]
            "hg" => GpuPretrain::new(&path(), Stage::Text).run(),
            #[cfg(feature = "cuda")]
            "hga" => GpuPretrain::new(&path(), Stage::Audio).run(),
            #[cfg(feature = "cuda")]
            "hgt" => GpuPretrain::new(&path(), Stage::Tiny).run(),
            #[cfg(feature = "cuda")]
            "hvt" => pretrain::tiny::TinyValidate::new(&path()).run(),
            #[cfg(feature = "cuda")]
            "hqg" => post::gpu::GpuSft::new(&path()).run(),
            "hq" => post::cpu::CpuSft::new(&path()).run(),
            "hv" => eval::validate::CpuValidate::new(&path()).run(),
            #[cfg(feature = "cuda")]
            "hvg" => eval::validate_gpu::GpuValidate::new(&path()).run(),
            #[cfg(feature = "cuda")]
            "hl" => eval::lambada::Lambada::new(&path()).run(),
            #[cfg(feature = "cuda")]
            "hm" => eval::multiple_choice::MultipleChoice::new(&path()).run(),
            "hs" => infer::sampling::Sampler::new(&path()).text(),
            "hqs" => infer::sampling::Sampler::new(&path()).chat(),
            #[cfg(feature = "cuda")]
            "ae2" => gpu::audio_train::E2Mode::new(&path()).train(),
            #[cfg(feature = "cuda")]
            "ae2a" => gpu::audio_train::E2Mode::new(&path()).evaluate_alignment(),
            #[cfg(feature = "cuda")]
            "ae2v" => gpu::audio_train::E2Mode::new(&path()).align_voice(),
            #[cfg(feature = "cuda")]
            "ae2e" => gpu::audio_train::E2Mode::new(&path()).eval(),
            #[cfg(feature = "cuda")]
            "ae2s" => infer::audio_sample::AudioSampler::new(&path()).run(),
            "i" => inspect::Inspect::ask().run(),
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
    fn model_path() -> String {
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
}
