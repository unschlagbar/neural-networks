//! GPU training loop for the hierarchical model.

use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::batches::ChunkedWordDataSet;
use crate::checkpoint::AsyncSaver;
use crate::config::{
    AUDIO_STAGE_LR, BATCH_SIZE, CARRY_WINDOW_STATE, CHUNK_BYTES, EPOCHS, GRAD_CLIP_NORM, LOG_EVERY,
    LR, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, SFT_BATCH_SIZE, SFT_DATA, SFT_EPOCHS, SFT_LR,
    SFT_MAX_TOKENS, SFT_WARMUP_WINDOWS, TRAIN_DATA, VAL_DATA, WORDS_PER_SEQ, tiny,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::Gpu;
use crate::gpu::audio_train::{AudioPretrain, SftAudio};
use crate::checkpoint::Layout;
use crate::gpu::hierarchical::{Hierarchical, ModelCfg};
use crate::gpu::tiny::{Bench, describe_model, full_validation, tiny_model};
use crate::pretrain_progress::{self, PretrainProgress};
use crate::sft;
use crate::sft_progress::{self, SftProgress};
use crate::tokenizer_utf8::Utf8Tokenizer;
use crate::training::TrainingState;

/// What a GPU pretraining run trains on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    /// `TRAIN_DATA` (mode `hg`).
    Text,
    /// The stage after text pretraining: the same loop, with audio windows
    /// among the text ones (`AudioPretrain`) and the backbone at the constant
    /// `AUDIO_STAGE_LR`, on a copy `<model>_audio` of the model (mode `hga`).
    Audio,
    /// The TinyStories bench (mode `hgt`, `gpu::tiny`): the `tiny::MODEL`
    /// trained on `tiny::TRAIN`, fully validated at the end.
    Tiny,
}

pub fn train_hierarchical_gpu(model_path: &str, stage: Stage) {
    let audio = stage == Stage::Audio;
    let is_tiny = stage == Stage::Tiny;
    let stage_path;
    let model_path = if audio {
        stage_path = format!("{model_path}_audio");
        if !std::path::Path::new(&stage_path).exists() {
            println!("Copying '{model_path}' to '{stage_path}' for the audio stage.");
            if let Err(e) = std::fs::copy(model_path, &stage_path) {
                eprintln!("Cannot copy '{model_path}' to '{stage_path}': {e}");
                return;
            }
        }
        stage_path.as_str()
    } else {
        model_path
    };
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("No CUDA GPU available ({e}). Use 'h' for the CPU trainer.");
            return;
        }
    };

    let tokenizer = Utf8Tokenizer::new();
    let vocab = tokenizer.vocab_size();
    let w_token = tokenizer.w_token() as usize;

    let (cfg, layout) = if is_tiny {
        tiny_model(&tiny::MODEL, vocab, w_token)
    } else {
        let cfg = ModelCfg::configured(vocab, w_token);
        (cfg, Layout::standard(&cfg))
    };
    let (lr, batch_size, words_per_seq, epochs) = if is_tiny {
        (tiny::LR, tiny::BATCH_SIZE, tiny::WORDS_PER_SEQ, tiny::EPOCHS)
    } else {
        (LR, BATCH_SIZE, WORDS_PER_SEQ, EPOCHS)
    };

    let (mut model, loaded) = match Hierarchical::load(&gpu, model_path, w_token) {
        Ok(m) => {
            println!(
                "Loaded GPU hierarchical model from '{model_path}' (step {}).",
                m.step_count
            );
            println!("Trained on so far:");
            print!("{}", m.seen.report());
            (m, true)
        }
        Err(e) => {
            println!("Could not load '{model_path}' ({e}) — creating new GPU model.");
            (Hierarchical::with_layout(&gpu, cfg, layout), false)
        }
    };
    if model.cfg != cfg {
        eprintln!(
            "WARNING: checkpoint architecture {:?} differs from the configured {:?} — \
             continuing with the checkpoint's.",
            model.cfg, cfg
        );
    }

    // A TinyStories model's frames fit on the device many times over; offloading them
    // only costs PCIe time.
    if is_tiny {
        model.set_offload(&gpu, false);
    }
    let cursor = model.progress.get::<PretrainProgress>();
    let corpus_root = if is_tiny {
        tiny::TRAIN.to_string()
    } else {
        pretrain_progress::choose_corpus(cursor.as_ref(), epochs, TRAIN_DATA)
    };
    let corpus = match pretrain_progress::Corpus::open(&corpus_root) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Cannot read corpus '{corpus_root}': {e}");
            std::process::exit(1);
        }
    };
    println!(
        "Corpus '{}': {} file(s), streamed in {CHUNK_BYTES}-byte chunks",
        corpus.root,
        corpus.len()
    );
    let mut bench = if is_tiny {
        match Bench::open(model_path) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("Cannot set up the TinyStories validation: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    println!(
        "Training on GPU: {epochs} epochs, LR={lr}, batch={batch_size} windows of \
         {words_per_seq} words, log every {LOG_EVERY} steps"
    );
    println!("Model: {}", describe_model(&mut model));

    let mut state = TrainingState::from_step(model.step_count);
    state.lr = lr;
    state.batch_size = batch_size;
    let mut opt = AdamCfg::new(lr, crate::config::BACKBONE_WEIGHT_DECAY);
    if is_tiny {
        opt.beta2 = tiny::BETA2;
    }
    if loaded {
        match resume_moments(&gpu, &mut model, model_path) {
            Some(t) => opt.t = t,
            None => {
                state.schedule = crate::training::LrSchedule::pretrain_resumed(model.step_count)
            }
        }
    }
    if is_tiny {
        state.schedule.warmup_windows = tiny::WARMUP_WINDOWS;
        state.schedule.decay_floor = tiny::FINAL_LR_SCALE;
    }
    state.init_log(model_path, &["word_loss", "grad_norm"]);
    state.set_defer_log_flush(true);
    let mut saver = AsyncSaver::default();
    let mut capture = crate::gpu::profile::Capture::from_env();
    let mut audio = if audio {
        let a = AudioPretrain::open(&gpu, model_path, model.cfg.hc);
        if a.is_none() {
            eprintln!("The audio stage needs an audio encoder; nothing to train.");
            return;
        }
        a
    } else {
        None
    };
    let mut text_windows = 0usize;

    model.set_stateful(CARRY_WINDOW_STATE);

    let start = pretrain_progress::resume_or_fresh(cursor.as_ref(), &corpus, epochs);
    let mut progress = start.progress;
    let start_epoch = progress.epoch;
    let start_file = start.file;
    let start_done = progress.done;
    if start_epoch > epochs {
        return;
    }

    'run: for epoch in start_epoch..=epochs {
        println!("── Epoch {epoch} ───────────────────────────────────────");
        let epoch_start = Instant::now();
        // Only the resumed epoch resumes mid-corpus; later epochs run whole.
        let first_file = if epoch == start_epoch { start_file } else { 0 };

        for file_index in first_file..corpus.len() {
            let path = corpus.path_of(file_index).display().to_string();
            println!(
                "── File {}/{}: {path} ─────────────────",
                file_index + 1,
                corpus.len()
            );
            let mut data = ChunkedWordDataSet::open(
                tokenizer,
                &path,
                words_per_seq,
                MIN_WORDS_PER_SEQ,
                MAX_WINDOW_TOKENS,
                CHUNK_BYTES,
            );
            // Only the file the run stopped inside skips; the rest run whole.
            let mut skip = if epoch == start_epoch && file_index == start_file {
                start_done
            } else {
                0
            };
            let t0 = Instant::now();
            let total = data.count_windows();
            println!(
                "  {total} windows (counting pass took {:.1?})",
                t0.elapsed()
            );
            if skip > 0 && progress.windows != 0 && total != progress.windows {
                println!(
                    "  file has {total} windows but the progress file recorded {} — \
                 starting this file from the beginning.",
                    progress.windows
                );
                skip = 0;
            }
            if skip > 0 {
                println!("  Resuming from window {skip} (step {})", model.step_count);
            }
            progress.epoch = epoch;
            progress.files_done = file_index;
            progress.file = corpus.name_of(file_index);
            progress.windows = total;
            progress.done = skip;
            if let Some(b) = bench.as_mut() {
                b.start_at(epoch, total, skip);
                // The run's last optimizer step, where the decay reaches its floor.
                state.schedule.decay_end = b.target() / batch_size * batch_size;
            }

            let mut tokens_since_print = 0;
            let mut time = Instant::now();
            data.rewind();

            while let Some(chunk) = data.next_chunk() {
                if skip >= chunk.len() {
                    skip -= chunk.len();
                    continue;
                }
                let mut ran_prev = false;
                for batch in chunk.iter().skip(skip) {
                    if is_tiny && tiny::WINDOWS > 0 && state.step >= tiny::WINDOWS {
                        break 'run;
                    }
                    progress.done += 1;

                    // The dataset speaks u16 / Range; the model takes usize / (start, end).
                    let tokens: Vec<usize> = batch.tokens.iter().map(|&t| t as usize).collect();
                    let words = &batch.words;
                    if words.len() < 2 {
                        ran_prev = false;
                        continue; // no decoded word in this window
                    }
                    model.set_continues(batch.continues && ran_prev);
                    model.set_doc_starts(&batch.doc_starts);
                    ran_prev = true;

                    if let Some(c) = capture.as_mut() {
                        c.before_window(&gpu);
                    }
                    let loss = model.forward_backward(&gpu, &tokens, words);
                    text_windows += 1;
                    if let Some(a) = audio.as_mut().filter(|_| AudioPretrain::due(text_windows)) {
                        a.window(&gpu, &mut model);
                    }
                    model.seen.add_pretrain(tokens.len(), words.len());
                    tokens_since_print += tokens.len();
                    state.log_tokens(tokens.len());
                    state.log_metric("word_loss", model.last_word_loss());
                    state.log_bpb(
                        loss,
                        model.last_rows(),
                        model.last_scored_tokens(),
                        model.last_scored_words(),
                    );

                    if let Some(lr) = state.step(loss) {
                        opt.lr = if audio.is_some() { AUDIO_STAGE_LR } else { lr };
                        opt.t += 1;
                        let batch = batch_size as f32;
                        model.clip_grad_norm(&gpu, GRAD_CLIP_NORM * batch);
                        state.log_metric("grad_norm", model.grad_norm(&gpu) / batch);
                        model.step(&gpu, &opt);
                        if let Some(b) = bench.as_mut()
                            && state.step >= b.last_step + tiny::VAL_EVERY
                        {
                            b.validate(&gpu, &mut model, state.step);
                            ran_prev = false;
                        }
                    }
                    model.step_count = state.step;
                    if let Some(c) = capture.as_mut() {
                        c.after_window(&gpu);
                    }

                    if state.print() {
                        let word_loss = state.metric_mean("word_loss");
                        let loss = state.get_loss();
                        println!(
                            "{} | char loss {:.3} | word loss {:.3} | lr {:.1e} | {} bytes | {:.1?}",
                            state.step,
                            loss,
                            word_loss,
                            opt.lr,
                            tokens_since_print,
                            time.elapsed(),
                        );
                        if let Some(line) = audio.as_mut().and_then(AudioPretrain::report) {
                            println!("{line}");
                        }
                        tokens_since_print = 0;
                        time = Instant::now();
                    }
                    if state.save() {
                        if let Some(a) = audio.as_mut() {
                            a.save(&gpu);
                        }
                        model.progress.set(&progress);
                        state.flush_log();
                        let mut report = pretrain_report(&mut state, &model);
                        if let Some(b) = bench.as_ref() {
                            report.push(b.progress_line(epoch, progress.done));
                        }
                        queue_save(&mut saver, &mut model, &gpu, state.save_path(), report);
                    }
                }
                skip = 0;
            }
            progress.files_done = file_index + 1;
            progress.file = corpus.name_of(file_index + 1);
            progress.done = 0;
            progress.windows = 0;
        } // files

        println!("Epoch {epoch} took {:.1?}", epoch_start.elapsed());
        progress.epoch = epoch + 1;
        progress.files_done = 0;
        progress.file = corpus.name_of(0);
        progress.done = 0;
    }

    if let Some(a) = audio.as_mut() {
        a.save(&gpu);
    }
    model.progress.set(&progress);
    state.flush_log();
    let report = pretrain_report(&mut state, &model);
    queue_save(&mut saver, &mut model, &gpu, state.save_path(), report);
    if !saver.wait() {
        eprintln!("final save failed");
    }
    if let Some(b) = bench.as_ref() {
        println!("Bench run done at step {}: {}", state.step, b.summary());
        full_validation(&gpu, &mut model, model_path, state.step);
        println!("Any saved checkpoint: mode 'hvt' runs this full validation.");
        return;
    }
    println!(
        "Run complete — the checkpoint records '{}' as finished; point the next run \
         at another corpus.",
        corpus.root
    );
}

/// Copy the model off the GPU into host memory and hand it to `saver`, which
/// writes it to `path` on its own thread while training goes on.
fn queue_save(
    saver: &mut AsyncSaver,
    model: &mut Hierarchical,
    gpu: &Gpu,
    path: &str,
    report: Vec<String>,
) {
    match model.snapshot(gpu) {
        Ok(snap) => saver.save(snap, path, report),
        Err(e) => eprintln!("save failed (copying off the GPU): {e}"),
    }
}

/// The lines printed under a pretraining save once it is on disk.
fn pretrain_report(state: &mut TrainingState, model: &Hierarchical) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some((bpb, word)) = state.take_bpb() {
        lines.push(format!("  bpb {bpb:.3} | word loss {word:.3} | ppl {:.3}", word.exp()));
    }
    lines.push(format!("  trained on: {}", model.seen.save_line()));
    lines
}

/// Load the AdamW moments saved with the checkpoint, returning their `t`. `None`
/// means the run starts with empty moments.
fn resume_moments(gpu: &Gpu, model: &mut Hierarchical, path: &str) -> Option<u64> {
    match model.load_moments(gpu, path) {
        Ok(Some(t)) => {
            println!("Resumed AdamW moments (t = {t}).");
            Some(t)
        }
        Ok(None) => {
            println!("No AdamW moments in the checkpoint — starting them empty.");
            None
        }
        Err(e) => {
            eprintln!("WARNING: cannot restore AdamW moments ({e}) — starting them empty.");
            None
        }
    }
}

/// Forward validation of a GPU checkpoint: streams the whole validation set
/// (`config::VAL_DATA`) through the model and reports mean decode char loss and
/// word loss. The GPU twin of `training::validate_hierarchical`, mode `hvg`.
pub fn validate_hierarchical_gpu(model_path: &str) {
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

/// GPU supervised fine-tuning (Q-A instruction tuning) of a pretrained
/// hierarchical model.
pub fn train_sft_gpu(model_path: &str) {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("No CUDA GPU available ({e}).");
            return;
        }
    };

    let tokenizer = Utf8Tokenizer::new();
    let vocab = tokenizer.vocab_size();
    let w_token = tokenizer.w_token() as usize;

    let mut model = match Hierarchical::load(&gpu, model_path, w_token) {
        Ok(m) => {
            println!(
                "Loaded GPU hierarchical model from '{model_path}' (step {}).",
                m.step_count
            );
            println!("Trained on so far:");
            print!("{}", m.seen.report());
            m
        }
        Err(e) => {
            eprintln!(
                "Could not load '{model_path}' ({e}). SFT fine-tunes an existing \
                 pretrained model — train one with 'hg' first."
            );
            return;
        }
    };

    if model.cfg.vocab != vocab {
        eprintln!(
            "This is an older checkpoint: its vocab is {} but the tokenizer now has \
             {vocab}: it predates the SFT markers and cannot be fine-tuned.",
            model.cfg.vocab
        );
        return;
    }

    let mut audio = SftAudio::open(&gpu, model_path, model.cfg.hc);
    let heard = |id: &str| audio.as_ref().and_then(|a| a.heard_tokens(id));
    // `SFT_DATA` in the environment overrides the configured set.
    let data = std::env::var("SFT_DATA").unwrap_or_else(|_| SFT_DATA.to_string());
    let mut examples = match sft::load_jsonl_heard(&tokenizer, &data, SFT_MAX_TOKENS, &heard) {
        Ok(e) if !e.is_empty() => e,
        Ok(_) => {
            eprintln!("SFT set '{data}' produced no trainable examples.");
            return;
        }
        Err(e) => {
            eprintln!("Could not read SFT set '{data}': {e}");
            return;
        }
    };

    let spoken = examples.iter().filter(|e| !e.heard.is_empty()).count();
    if let Some(a) = audio.as_mut() {
        println!(
            "SFT: {spoken} of {} examples have a heard user turn ({:.1}%)",
            examples.len(),
            100.0 * spoken as f64 / examples.len() as f64
        );
        a.reserve(
            &gpu,
            examples.iter().map(|e| e.heard.len()).max().unwrap_or(0),
        );
    }

    // Size the caches to the longest example (word count + token span).
    let max_words = examples.iter().map(|e| e.words.len()).max().unwrap();
    let max_tokens = examples.iter().map(|e| e.tokens.len()).max().unwrap();
    println!(
        "SFT: {} examples, longest {max_words} words / {max_tokens} tokens. \
         {SFT_EPOCHS} epochs, LR={SFT_LR} over {SFT_WARMUP_WINDOWS} warmup windows, \
         batch={SFT_BATCH_SIZE} windows.",
        examples.len()
    );

    let mut state = TrainingState::from_step(model.step_count);
    state.lr = SFT_LR;
    state.batch_size = SFT_BATCH_SIZE;
    state.init_log(&format!("{model_path}_sft"), &["resp_ppl"]);
    state.set_defer_log_flush(true);
    let mut saver = AsyncSaver::default();

    let mut opt = AdamCfg::new(SFT_LR, crate::config::BACKBONE_WEIGHT_DECAY);
    // A pretrained model's moments describe pretraining; only a resumed SFT run reuses them.
    if model.progress.get::<SftProgress>().is_some() {
        if let Some(t) = resume_moments(&gpu, &mut model, model_path) {
            opt.t = t;
        }
    }

    let mut progress = sft_progress::resume_or_fresh(
        model.progress.get::<SftProgress>().as_ref(),
        examples.len(),
        model.step_count,
        SFT_EPOCHS,
    );
    state.schedule = crate::training::LrSchedule::sft(progress.origin);
    let start_epoch = progress.epoch;
    let start_done = progress.done;

    for epoch in start_epoch..=SFT_EPOCHS {
        println!("── SFT epoch {epoch}/{SFT_EPOCHS} ──");
        let mut rng = StdRng::seed_from_u64(
            progress.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        examples.shuffle(&mut rng);

        // Only the resumed epoch skips; later epochs run whole.
        let skip = if epoch == start_epoch { start_done } else { 0 };
        if skip > 0 {
            println!("  skipping {skip} examples already trained this epoch");
        }
        progress.epoch = epoch;
        progress.done = skip;

        let epoch_start = Instant::now();
        let mut tokens_since_print = 0usize;
        let mut time = Instant::now();

        for ex in examples.iter().skip(skip) {
            progress.done += 1;

            let tokens: Vec<usize> = ex.tokens.iter().map(|&t| t as usize).collect();
            let words = &ex.words;
            if words.len() < 2 {
                continue;
            }
            let word_loss: Vec<bool> = ex.loss[1..].to_vec();

            let loss = match audio.as_mut().filter(|_| !ex.heard.is_empty()) {
                Some(a) => a.example(&gpu, &mut model, &tokens, words, &word_loss, &ex.heard),
                None => model.forward_backward_masked(&gpu, &tokens, words, &word_loss),
            };
            let (resp_chars, resp_words) = ex.response_extent();
            model
                .seen
                .add_sft(tokens.len(), words.len(), resp_chars, resp_words);
            tokens_since_print += tokens.len();
            state.log_tokens(tokens.len());
            state.log_metric("resp_ppl", loss.exp());

            if let Some(lr) = state.step(loss) {
                opt.lr = lr;
                opt.t += 1;
                model.step(&gpu, &opt);
            }
            model.step_count = state.step;

            if state.print() {
                let loss = state.get_loss();
                println!(
                    "{} | resp loss {:.3} | ppl {:.3} | lr {:.2e} | {} tok | {:.1?}",
                    state.step,
                    loss,
                    loss.exp(),
                    opt.lr,
                    tokens_since_print,
                    time.elapsed(),
                );
                if let Some(line) = audio.as_mut().and_then(|a| a.report()) {
                    println!("{line}");
                }
                tokens_since_print = 0;
                time = Instant::now();
            }
            if state.save() {
                if let Some(a) = audio.as_mut() {
                    a.save(&gpu);
                }
                model.progress.set(&progress);
                state.flush_log();
                let report = vec![format!("  trained on: {}", model.seen.save_line())];
                queue_save(&mut saver, &mut model, &gpu, model_path, report);
            }
        }
        println!("SFT epoch {epoch} took {:.1?}", epoch_start.elapsed());
        if let Some(a) = audio.as_mut() {
            a.save(&gpu);
        }
        progress.epoch = epoch + 1;
        progress.done = 0;
        model.progress.set(&progress);
        state.flush_log();
        let report = vec![format!("  trained on: {}", model.seen.save_line())];
        queue_save(&mut saver, &mut model, &gpu, model_path, report);
    }

    if let Some(a) = audio.as_mut() {
        a.save(&gpu);
    }
    // Every epoch done: the next run starts a new fine-tune.
    model.progress.clear::<SftProgress>();
    state.flush_log();
    let report = vec![
        "  (final SFT save)".to_string(),
        format!("  trained on: {}", model.seen.save_line()),
    ];
    queue_save(&mut saver, &mut model, &gpu, model_path, report);
    if !saver.wait() {
        eprintln!("final save failed");
    }
}
