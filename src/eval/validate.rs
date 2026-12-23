//! Mode `hv`: the held-out loss of a checkpoint, on the CPU.

use std::time::Instant;
use crate::{
    data::batches::ChunkedWordDataSet,
    config::{
        CHUNK_BYTES, MAX_WINDOW_TOKENS,
        MIN_WORDS_PER_SEQ, VAL_DATA, WORDS_PER_SEQ,
    },
    cpu::hierarchical::Hierarchical,
    tokenizer_utf8::Utf8Tokenizer,
};

/// Forward-only validation (mode `hv`): the whole of `VAL_DATA` through the model,
/// reporting the mean decode char loss and word loss. No backward, no update.
pub struct CpuValidate<'a> {
    pub model_path: &'a str,
}

impl<'a> CpuValidate<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let tokenizer = Utf8Tokenizer::new();
        let mut model = match Hierarchical::load(model_path) {
            Ok(m) => {
                println!("Loaded '{model_path}' (step {}).", m.step_count);
                m
            }
            Err(e) => {
                eprintln!("Could not load '{model_path}': {e}");
                std::process::exit(2);
            }
        };
        println!("Streaming validation set from '{VAL_DATA}' in {CHUNK_BYTES}-byte chunks ...");
        let mut data = ChunkedWordDataSet::open(
            tokenizer,
            VAL_DATA,
            WORDS_PER_SEQ,
            MIN_WORDS_PER_SEQ,
            MAX_WINDOW_TOKENS,
            CHUNK_BYTES,
        );

        let start = Instant::now();
        let (mut c_total, mut w_total, mut windows) = (0.0, 0.0, 0usize);
        while let Some(chunk) = data.next_chunk() {
            for batch in chunk.iter() {
                let tokens: Vec<usize> = batch.tokens.iter().map(|&t| t as usize).collect();
                if batch.words.len() < 2 {
                    continue;
                }
                model.set_doc_starts(&batch.doc_starts);
                c_total += model.eval_loss(&tokens, &batch.words);
                w_total += model.last_word_loss();
                windows += 1;
            }
            println!(
                "  {windows} windows  char {:.3}  word {:.3}  ({:.0?})",
                c_total / windows.max(1) as f32,
                w_total / windows.max(1) as f32,
                start.elapsed(),
            );
        }

        if windows == 0 {
            eprintln!("no windows in validation set");
            std::process::exit(2);
        }
        let c_loss = c_total / windows as f32;
        let w_loss = w_total / windows as f32;
        println!(
            "\n── validation ({windows} windows, {:.0?}) ──",
            start.elapsed()
        );
        println!("  Char loss = {c_loss:.3} nats   ppl = {:.3}", c_loss.exp());
        println!("  Word loss = {w_loss:.3} nats   ppl = {:.3}", w_loss.exp());
    }
}
