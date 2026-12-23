//! LAMBADA (mode `hl`): predict the last word of each passage from the passage
//! before it, on the GPU. Accuracy counts a passage when greedy decoding spells
//! the target exactly and ends it, with `[W]` or with a space (whitespace attaches
//! to the word before it, and the passage does not say what follows the target);
//! perplexity is over the target's chars plus that ending. Passages are scored
//! in packed windows (`eval::packed`).

use std::{fs, time::Instant};

use crate::config::LAMBADA_DATA;
use crate::eval::log::EvalLog;
use crate::eval::packed::{EvalModel, Passage, Scores};
use crate::post::json::Json;
use crate::tokenizer_utf8::Utf8Tokenizer;

/// The LAMBADA run on the checkpoint at `model_path`.
pub struct Lambada<'a> {
    pub model_path: &'a str,
}

impl<'a> Lambada<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let raw = match fs::read_to_string(LAMBADA_DATA) {
            Ok(s) => s,
            Err(e) => {
                eprintln!(
                    "Could not read '{LAMBADA_DATA}': {e}\n\
                     Fetch it from https://huggingface.co/datasets/EleutherAI/lambada_openai \
                     (data/lambada_test_en.jsonl)."
                );
                std::process::exit(2);
            }
        };
        let tokenizer = Utf8Tokenizer::new();
        let texts: Vec<String> = raw
            .lines()
            .filter_map(|l| Json(l).string("text"))
            .collect();
        let passages: Vec<Passage> = texts
            .iter()
            .filter_map(|t| Passage::last_word(&tokenizer, t))
            .collect();
        let skipped = texts.len() - passages.len();

        let mut eval = EvalModel::load(model_path, &tokenizer);
        println!(
            "LAMBADA: {} passages ({skipped} skipped), model '{model_path}' step {}",
            passages.len(),
            eval.model.step_count
        );

        let start = Instant::now();
        let Scores {
            nll,
            greedy,
            windows,
        } = eval.score(&passages);

        let n = passages.len() as f64;
        let acc = greedy.iter().filter(|&&g| g).count() as f64 / n;
        let ppl = (nll.iter().sum::<f64>() / n).exp();
        println!(
            "accuracy {:.2}% | target ppl {ppl:.2} | {windows} windows | {:.1?}",
            acc * 100.0,
            start.elapsed()
        );
        let row = format!("{},{:.4},{ppl:.4}", eval.model.step_count, acc * 100.0);
        EvalLog::new(model_path, "lambada", "step,accuracy,ppl").append(&[row]);
    }
}
