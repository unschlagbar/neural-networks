//! The TinyStories bench (modes `hgt` and `hvt`, settings in `config::tiny`):
//! the model an `Arch` describes, the quick validation and progress line of a
//! training run, and the full validation whose result goes to
//! `logs/tiny_results.csv`.

use std::io::{self, Write};
use std::time::{Duration, Instant};

use crate::data::batches::ChunkedWordDataSet;
use crate::checkpoint::{BlockKind, CHAR_HEADS, Layout, ModelPath};
use crate::config::{CARRY_WINDOW_STATE, CHUNK_BYTES, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, tiny};
use crate::gpu::Gpu;
use crate::gpu::hierarchical::{Hierarchical, ModelCfg};
use crate::tokenizer_utf8::Utf8Tokenizer;

const RESULTS: &str = "logs/tiny_results.csv";

impl tiny::Arch {
    /// The model and block layout an `Arch` of `config::tiny` describes.
    pub fn model(&self, vocab: usize, w_token: usize) -> (ModelCfg, Layout) {
        let stage = |spec: &str, m: BlockKind, heads: usize| -> Vec<BlockKind> {
            spec.chars()
                .map(|c| match c {
                    's' => BlockKind::SLstm,
                    'm' => m,
                    'k' => BlockKind::KronLstm { heads, silu: true },
                    'K' => BlockKind::KronLstm { heads, silu: false },
                    _ => panic!("config::tiny: block '{c}' in \"{spec}\", use 's', 'm', 'k' or 'K'"),
                })
                .collect()
        };
        let char_m = BlockKind::MLstm {
            heads: CHAR_HEADS,
            dqk: self.char_hidden / CHAR_HEADS,
        };
        let word_m = BlockKind::MLstm {
            heads: self.word_heads,
            dqk: self.word_hidden / self.word_heads,
        };
        let layout = Layout {
            encoder: stage(self.encoder, char_m, CHAR_HEADS),
            backbone: stage(self.backbone, word_m, self.word_heads),
            decoder: stage(self.decoder, char_m, CHAR_HEADS),
        };
        let cfg = ModelCfg {
            hc: self.char_hidden,
            wh: self.word_hidden,
            enc_blocks: layout.encoder.len(),
            bb_blocks: layout.backbone.len(),
            dec_blocks: layout.decoder.len(),
            heads: self.word_heads,
            dqk: self.word_hidden / self.word_heads,
            ..ModelCfg::configured(vocab, w_token)
        };
        (cfg, layout)
    }
}

/// Validation loss pooled over every scored row.
#[derive(Clone, Copy)]
pub struct Score {
    pub char_loss: f32,
    pub word_loss: f32,
    pub bpb: f32,
    pub windows: usize,
    pub words: usize,
}

impl Score {
    /// Score the first `cap` packed windows of the valid file (`0`: all of it), in
    /// the same `tiny::WORDS_PER_SEQ` windows as training. The carried backbone
    /// state is overwritten, so the next training window must not continue the
    /// previous one.
    fn measure(gpu: &Gpu, model: &mut Hierarchical, cap: usize, progress: bool) -> io::Result<Self> {
        let path = tiny::VALID;
        if !std::path::Path::new(&path).is_file() {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("'{path}' is missing")));
        }
        let cap = if cap == 0 { usize::MAX } else { cap };
        let mut data = ChunkedWordDataSet::open(
            Utf8Tokenizer::new(),
            &path,
            tiny::WORDS_PER_SEQ,
            MIN_WORDS_PER_SEQ,
            MAX_WINDOW_TOKENS,
            CHUNK_BYTES,
        );

        let start = Instant::now();
        model.set_forward_only(true);
        model.set_stateful(true);
        let (mut nll, mut rows, mut words, mut bytes, mut windows) = (0.0f64, 0, 0, 0, 0);
        'read: while let Some(chunk) = data.next_chunk() {
            for w in chunk.iter() {
                if windows >= cap {
                    break 'read;
                }
                if w.words.len() < 2 {
                    continue;
                }
                let tokens: Vec<usize> = w.tokens.iter().map(|&t| t as usize).collect();
                model.set_continues(w.continues);
                model.set_doc_starts(&w.doc_starts);
                let loss = model.eval_loss(gpu, &tokens, &w.words);
                windows += 1;
                if model.last_rows() == 0 {
                    continue;
                }
                nll += loss as f64 * model.last_rows() as f64;
                rows += model.last_rows();
                words += model.last_scored_words();
                bytes += model.last_scored_tokens();
                if progress && windows.is_multiple_of(500) {
                    println!(
                        "  {windows} windows  bpb {:.4}  ({:.0?})",
                        nll / bytes.max(1) as f64 / std::f64::consts::LN_2,
                        start.elapsed()
                    );
                }
            }
        }
        model.set_forward_only(false);
        model.set_stateful(CARRY_WINDOW_STATE);
        model.set_continues(false);

        Ok(Score {
            char_loss: (nll / rows.max(1) as f64) as f32,
            word_loss: (nll / words.max(1) as f64) as f32,
            bpb: (nll / bytes.max(1) as f64 / std::f64::consts::LN_2) as f32,
            windows,
            words,
        })
    }
}

/// Mode `hvt`: the full validation of a saved checkpoint.
pub struct TinyValidate<'a> {
    pub model_path: &'a str,
}

impl<'a> TinyValidate<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                return;
            }
        };
        let w_token = Utf8Tokenizer::new().w_token() as usize;
        let mut model = match Hierarchical::load_eval(&gpu, model_path, w_token) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Could not load '{model_path}': {e}");
                std::process::exit(2);
            }
        };
        model.set_offload(&gpu, false);
        let step = model.step_count;
        println!("Loaded '{model_path}' (step {step}): {}", model.describe());
        self.full(&gpu, &mut model, step);
    }

    /// The whole valid file through `model`: printed, and appended as one row to
    /// `logs/tiny_results.csv`, the table runs are compared in.
    pub fn full(&self, gpu: &Gpu, model: &mut Hierarchical, step: usize) {
        println!(
            "Full validation on '{}' ...",
            tiny::VALID
        );
        let start = Instant::now();
        let s = match Score::measure(gpu, model, 0, true) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Cannot validate: {e}");
                return;
            }
        };
        println!(
            "\n── TinyStories validation, step {step} ({} windows, {} words, {:.0?}) ──",
            s.windows,
            s.words,
            start.elapsed()
        );
        println!("  bpb       = {:.4}", s.bpb);
        println!("  char loss = {:.4} nats", s.char_loss);
        println!("  word loss = {:.4} nats   ppl = {:.2}", s.word_loss, s.word_loss.exp());

        let params = model.param_total();
        let [enc, bb, dec] = model.layout.letters();
        let arch = format!("{}/{} {enc}|{bb}|{dec}", model.cfg.hc, model.cfg.wh);
        let write = || -> io::Result<()> {
            std::fs::create_dir_all("logs")?;
            let is_new = std::fs::metadata(RESULTS).map(|m| m.len() == 0).unwrap_or(true);
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(RESULTS)?;
            if is_new {
                writeln!(f, "model,step,params,arch,bpb,char_loss,word_loss")?;
            }
            writeln!(
                f,
                "{},{step},{params},{arch},{},{},{}",
                ModelPath(self.model_path).name(),
                s.bpb,
                s.char_loss,
                s.word_loss
            )
        };
        match write() {
            Ok(()) => println!("  appended to {RESULTS}"),
            Err(e) => eprintln!("  cannot write {RESULTS}: {e}"),
        }
    }
}

/// What a training run keeps for the bench: the quick validation every
/// `tiny::VAL_EVERY` windows into `logs/<model>_val.csv`, and the pace the
/// progress line estimates the rest of the run from.
pub struct Bench {
    log: io::BufWriter<std::fs::File>,
    pub last_step: usize,
    best: Option<(usize, f32)>,
    started: Instant,
    done_at_start: usize,
    file_windows: usize,
}

impl Bench {
    pub fn open(model_path: &str) -> io::Result<Self> {
        let valid = tiny::VALID;
        if !std::path::Path::new(&valid).is_file() {
            return Err(io::Error::new(io::ErrorKind::NotFound, format!("'{valid}' is missing")));
        }
        println!(
            "TinyStories: {}, quick validation on {} windows of '{valid}' every {} \
             windows, full validation at the end",
            if tiny::WINDOWS == 0 {
                format!("{} pass(es)", tiny::EPOCHS)
            } else {
                format!("stopping after {} windows", tiny::WINDOWS)
            },
            if tiny::VAL_WINDOWS == 0 { "all".to_string() } else { tiny::VAL_WINDOWS.to_string() },
            tiny::VAL_EVERY,
        );
        std::fs::create_dir_all("logs")?;
        let log_path = format!("logs/{}_val.csv", ModelPath(model_path).name());
        let is_new = std::fs::metadata(&log_path).map(|m| m.len() == 0).unwrap_or(true);
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&log_path)?;
        let mut log = io::BufWriter::new(file);
        if is_new {
            writeln!(log, "step,char_loss,word_loss,bpb,seconds")?;
        }
        Ok(Self {
            log,
            last_step: 0,
            best: None,
            started: Instant::now(),
            done_at_start: 0,
            file_windows: 0,
        })
    }

    /// Window `done` of the `total` in the train file, in epoch `epoch`
    /// (from 1), is where this session starts.
    pub fn start_at(&mut self, epoch: usize, total: usize, done: usize) {
        self.file_windows = total;
        self.started = Instant::now();
        self.done_at_start = self.global(epoch, done);
    }

    fn global(&self, epoch: usize, done: usize) -> usize {
        (epoch - 1) * self.file_windows + done
    }

    /// Windows of the whole run: `tiny::EPOCHS` passes, cut at `tiny::WINDOWS`.
    pub fn target(&self) -> usize {
        let all = self.file_windows * tiny::EPOCHS;
        if tiny::WINDOWS == 0 { all } else { all.min(tiny::WINDOWS) }
    }

    pub fn validate(&mut self, gpu: &Gpu, model: &mut Hierarchical, step: usize) {
        let start = Instant::now();
        let s = match Score::measure(gpu, model, tiny::VAL_WINDOWS, false) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  quick validation failed: {e}");
                return;
            }
        };
        let secs = start.elapsed().as_secs_f32();
        println!(
            "  val @ {step}: char {:.4} | word {:.4} | bpb {:.4} | {secs:.1}s",
            s.char_loss, s.word_loss, s.bpb
        );
        let _ = writeln!(self.log, "{step},{},{},{},{secs}", s.char_loss, s.word_loss, s.bpb);
        let _ = self.log.flush();
        if self.best.is_none_or(|(_, b)| s.bpb < b) {
            self.best = Some((step, s.bpb));
        }
        self.last_step = step;
    }

    /// `done` windows of epoch `epoch` are behind the run.
    pub fn progress_line(&self, epoch: usize, done: usize) -> String {
        let target = self.target();
        let done = self.global(epoch, done);
        let pct = 100.0 * done as f64 / target.max(1) as f64;
        let ran = done.saturating_sub(self.done_at_start);
        let elapsed = self.started.elapsed();
        let left = if ran == 0 {
            "?".to_string()
        } else {
            let per = elapsed.as_secs_f64() / ran as f64;
            Hours(Duration::from_secs_f64(per * target.saturating_sub(done) as f64)).to_string()
        };
        format!(
            "  progress {done}/{target} windows ({pct:.1}%, epoch {epoch}/{}), {} this session, \
             ~{left} left",
            tiny::EPOCHS,
            Hours(elapsed)
        )
    }

    pub fn summary(&self) -> String {
        match self.best {
            Some((step, bpb)) => format!("best quick val bpb {bpb:.4} at step {step}"),
            None => "no quick validation ran".to_string(),
        }
    }
}

/// A duration as `1h05m`, or `42m` under an hour.
struct Hours(Duration);

impl std::fmt::Display for Hours {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let m = self.0.as_secs() / 60;
        if m >= 60 { write!(f, "{}h{:02}m", m / 60, m % 60) } else { write!(f, "{m}m") }
    }
}
