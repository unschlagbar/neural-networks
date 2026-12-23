//! Mode `hvg`: the held-out loss of a checkpoint, on the GPU.

use std::time::Instant;
use crate::data::batches::ChunkedWordDataSet;
use crate::config::{
    CHUNK_BYTES, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, VAL_DATA, WORDS_PER_SEQ,
};
use crate::gpu::Gpu;
use crate::gpu::hierarchical::Hierarchical;
use crate::tokenizer_utf8::Utf8Tokenizer;

/// Forward validation of a GPU checkpoint: streams the whole validation set
/// (`config::VAL_DATA`) through the model and reports mean decode char loss and
/// word loss. The GPU twin of `training::validate_hierarchical`, mode `hvg`.
pub struct GpuValidate<'a> {
    pub model_path: &'a str,
}

impl<'a> GpuValidate<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}). Use 'hv' for the CPU validator.");
                return;
            }
        };

        let tokenizer = Utf8Tokenizer::new();
        let w_token = tokenizer.w_token() as usize;

        let mut model = match Hierarchical::load_eval(&gpu, model_path, w_token) {
            Ok(m) => {
                println!("Loaded '{model_path}' (step {}).", m.step_count);
                m
            }
            Err(e) => {
                eprintln!("Could not load '{model_path}': {e}");
                std::process::exit(2);
            }
        };

        model.set_offload(&gpu, false);
        model.set_forward_only(true);
        model.set_stateful(true);

        println!(
            "Streaming validation set from '{VAL_DATA}' in {CHUNK_BYTES}-byte chunks, \
             each document on its own, state carried through its windows ..."
        );
        let mut data = ChunkedWordDataSet::open(
            tokenizer,
            VAL_DATA,
            WORDS_PER_SEQ,
            MIN_WORDS_PER_SEQ,
            MAX_WINDOW_TOKENS,
            CHUNK_BYTES,
        );

        // Pooled over every scored row, so a document weighs what it holds.
        let start = Instant::now();
        let mut nll = 0.0f64;
        let mut rows = 0usize;
        let mut scored_words = 0usize;
        let mut windows = 0usize;
        while let Some(chunk) = data.next_chunk() {
            for win in chunk.document_windows(WORDS_PER_SEQ, MAX_WINDOW_TOKENS) {
                let tokens: Vec<usize> = win.tokens.iter().map(|&t| t as usize).collect();
                model.set_continues(win.continues);
                model.set_doc_starts(&win.doc_starts);
                let loss = model.eval_loss(&gpu, &tokens, &win.words);
                if model.last_rows() == 0 {
                    continue;
                }
                nll += loss as f64 * model.last_rows() as f64;
                rows += model.last_rows();
                scored_words += model.last_scored_words();
                windows += 1;
            }
            println!(
                "  {windows} windows  char {:.3}  word {:.3}  ({:.0?})",
                nll / rows.max(1) as f64,
                nll / scored_words.max(1) as f64,
                start.elapsed(),
            );
        }

        if windows == 0 || rows == 0 {
            eprintln!("no windows in validation set");
            std::process::exit(2);
        }
        let c_loss = (nll / rows as f64) as f32;
        let w_loss = (nll / scored_words as f64) as f32;
        println!(
            "\n── validation ({windows} windows, {:.0?}) ──",
            start.elapsed()
        );
        println!("  Char loss = {c_loss:.3} nats   ppl = {:.3}", c_loss.exp());
        println!("  Word loss = {w_loss:.3} nats   ppl = {:.3}", w_loss.exp());
    }
}
