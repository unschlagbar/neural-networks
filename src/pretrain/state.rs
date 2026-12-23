use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

use crate::checkpoint::{ModelPath, Seen};
use crate::config::{
        BATCH_SIZE, LOG_EVERY, LR, RESUME_WARMUP_WINDOWS, SAVE_EVERY, SEQ_LEN,
        WARMUP_WINDOWS,
    };

/// The LR curve a run follows. Positions are counted in windows since
/// `origin`, so a fine-tune that resumes a checkpoint at step 400k still warms
/// up from the start of its own run. After the warmup the rate holds at `lr`
/// (the stable phase of WSD); `warmup_windows == 0` disables the ramp.
#[derive(Clone, Copy, Debug)]
pub struct LrSchedule {
    pub origin: usize,
    pub warmup_windows: usize,
    /// A second linear ramp from `rewarm_origin`, multiplied onto the curve above;
    /// `rewarm_windows == 0` disables it. A run resumed without saved AdamW moments
    /// restarts them at zero, so its first steps are sign-like and need a low rate.
    pub rewarm_origin: usize,
    pub rewarm_windows: usize,
    /// Cosine decay after the warmup, reaching `decay_floor · lr` at window
    /// `decay_end` and holding it there; `decay_end == 0` holds `lr` instead.
    pub decay_end: usize,
    pub decay_floor: f32,
}

impl LrSchedule {
    /// Pretraining: warmup counted from step 0, then hold.
    pub fn pretrain() -> Self {
        Self {
            origin: 0,
            warmup_windows: WARMUP_WINDOWS,
            rewarm_origin: 0,
            rewarm_windows: 0,
            decay_end: 0,
            decay_floor: 1.0,
        }
    }

    /// Pretraining resumed at window `from`: the same curve, ramped up again from there.
    pub fn pretrain_resumed(from: usize) -> Self {
        Self {
            rewarm_origin: from,
            rewarm_windows: RESUME_WARMUP_WINDOWS,
            ..Self::pretrain()
        }
    }

    /// Fine-tuning: short warmup from `origin`, then hold.
    pub fn sft(origin: usize) -> Self {
        Self {
            origin,
            warmup_windows: crate::config::SFT_WARMUP_WINDOWS,
            rewarm_origin: 0,
            rewarm_windows: 0,
            decay_end: 0,
            decay_floor: 1.0,
        }
    }
}

pub struct TrainingState {
    pub step: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub schedule: LrSchedule,
    current_lr: f32,
    loss: f32,
    loss_steps: usize,
    pub print_interval: usize,
    pub save_interval: usize,
    /// Where the model is saved during training. Set by `init_log`.
    save_path: String,
    log_writer: Option<BufWriter<File>>,
    /// When true, `get_loss` writes CSV rows but does not flush them; the caller
    /// flushes explicitly via `flush_log` (aligned with model saves) so the log on
    /// disk never gets ahead of the last saved checkpoint.
    defer_log_flush: bool,
    last_log: Instant,
    steps_since_log: usize,
    tokens_since_log: usize,
    extra_cols: Vec<String>,
    extra_vals: Vec<(f32, usize)>,
    /// Total decode NLL (nats) and the byte and word counts it was measured over,
    /// since the last save. Pooled rather than a mean of per-window means, so windows
    /// count by how much text they actually carry.
    bpb_nats: f64,
    bpb_bytes: usize,
    bpb_words: usize,
}

impl TrainingState {
    pub fn new() -> Self {
        Self::from_step(0)
    }

    pub fn from_step(step: usize) -> Self {
        Self {
            step,
            lr: LR,
            schedule: LrSchedule::pretrain(),
            current_lr: LR,
            loss: 0.0,
            loss_steps: 0,
            batch_size: BATCH_SIZE,
            print_interval: LOG_EVERY,
            save_interval: SAVE_EVERY,
            save_path: String::new(),
            log_writer: None,
            defer_log_flush: false,
            last_log: Instant::now(),
            steps_since_log: 0,
            tokens_since_log: 0,
            extra_cols: Vec::new(),
            extra_vals: Vec::new(),
            bpb_nats: 0.0,
            bpb_bytes: 0,
            bpb_words: 0,
        }
    }

    /// Accumulate one window's decode loss for the save-time metrics. `loss` is
    /// the mean NLL per decoder ROW, `rows` the count it was averaged over (chars
    /// plus one `[W]` per word), `bytes` the raw UTF-8 bytes those rows cover and
    /// `words` the scored words they belong to.
    pub fn log_bpb(&mut self, loss: f32, rows: usize, bytes: usize, words: usize) {
        if bytes == 0 || !loss.is_finite() {
            return;
        }
        self.bpb_nats += loss as f64 * rows as f64;
        self.bpb_bytes += bytes;
        self.bpb_words += words;
    }

    /// The lines printed under a pretraining save once it is on disk: the pooled
    /// loss since the last save and what the model has been `seen` training on.
    pub fn pretrain_report(&mut self, seen: &Seen) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some((bpb, word)) = self.take_bpb() {
            lines.push(format!("  bpb {bpb:.3} | word loss {word:.3} | ppl {:.3}", word.exp()));
        }
        lines.push(format!("  trained on: {}", seen.save_line()));
        lines
    }

    /// Since the last take: bits per byte, and nats per word with each word's `[W]`
    /// row in the numerator — both pooled over every scored word, unlike the logged
    /// `word_loss`, which averages per-window means. `None` if nothing accumulated.
    pub fn take_bpb(&mut self) -> Option<(f32, f32)> {
        if self.bpb_bytes == 0 {
            return None;
        }
        let bpb = self.bpb_nats / self.bpb_bytes as f64 / std::f64::consts::LN_2;
        let word = self.bpb_nats / self.bpb_words.max(1) as f64;
        self.bpb_nats = 0.0;
        self.bpb_bytes = 0;
        self.bpb_words = 0;
        Some((bpb as f32, word as f32))
    }

    pub fn init_log(&mut self, model_path: &str, extra_cols: &[&str]) {
        self.save_path = model_path.to_string();
        std::fs::create_dir_all("logs").ok();
        let name = ModelPath(model_path).name();
        let path = format!("logs/{name}.csv");
        self.extra_cols = extra_cols.iter().map(|s| s.to_string()).collect();
        self.extra_vals = vec![(0.0, 0); extra_cols.len()];
        let is_new = !std::path::Path::new(&path).exists()
            || std::fs::metadata(&path)
                .map(|m| m.len() == 0)
                .unwrap_or(true);
        let extra_header: String = extra_cols.iter().map(|c| format!(",{c}")).collect();
        let header =
            format!("step,batch,lr,loss,perplexity,ms_per_step,s_per_norm_seq{extra_header},tokens_per_s");
        if !is_new {
            if let Ok(text) = std::fs::read_to_string(&path)
                && let Some((first, rest)) = text.split_once('\n')
                && first != header
            {
                let _ = std::fs::write(&path, format!("{header}\n{rest}"));
            }
        }
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            Ok(f) => {
                let mut writer = BufWriter::new(f);
                if is_new {
                    let _ = writeln!(writer, "{header}");
                }
                self.log_writer = Some(writer);
                println!("Logging to '{path}'");
            }
            Err(e) => eprintln!("Could not open log file '{path}': {e}"),
        }
    }

    /// Path the model is saved to during training (set by `init_log`).
    pub fn save_path(&self) -> &str {
        &self.save_path
    }

    pub fn log_tokens(&mut self, n: usize) {
        self.tokens_since_log += n;
    }

    pub fn log_metric(&mut self, name: &str, val: f32) {
        if let Some(i) = self.extra_cols.iter().position(|c| c == name) {
            self.extra_vals[i].0 += val;
            self.extra_vals[i].1 += 1;
        }
    }

    pub fn step(&mut self, loss: f32) -> Option<f32> {
        self.step += 1;
        self.loss += loss;
        self.loss_steps += 1;
        self.steps_since_log += 1;
        if self.step.is_multiple_of(self.batch_size) {
            let sched = self.schedule;
            let windows = self.step.saturating_sub(sched.origin) as f32;
            self.current_lr = if sched.warmup_windows == 0 {
                self.lr
            } else {
                self.lr * (windows / sched.warmup_windows as f32).min(1.0)
            };
            if sched.decay_end > 0 {
                let start = sched.origin + sched.warmup_windows;
                let span = sched.decay_end.saturating_sub(start).max(1) as f32;
                let p = (self.step.saturating_sub(start) as f32 / span).min(1.0);
                let cos = 0.5 * (1.0 + (std::f32::consts::PI * p).cos());
                self.current_lr *= sched.decay_floor + (1.0 - sched.decay_floor) * cos;
            }
            if sched.rewarm_windows > 0 {
                let since = self.step.saturating_sub(sched.rewarm_origin) as f32;
                self.current_lr *= (since / sched.rewarm_windows as f32).min(1.0);
            }
            Some(self.current_lr)
        } else {
            None
        }
    }

    pub fn print(&mut self) -> bool {
        self.step.is_multiple_of(self.print_interval)
    }

    /// Running mean of an extra column since the last log, without consuming it.
    /// `get_loss` resets the accumulators, so read this before calling it.
    pub fn metric_mean(&self, name: &str) -> f32 {
        match self.extra_cols.iter().position(|c| c == name) {
            Some(i) if self.extra_vals[i].1 > 0 => {
                self.extra_vals[i].0 / self.extra_vals[i].1 as f32
            }
            _ => 0.0,
        }
    }

    pub fn get_loss(&mut self) -> f32 {
        let loss = self.loss / self.loss_steps as f32;
        self.loss = 0.0;
        self.loss_steps = 0;
        if let Some(writer) = &mut self.log_writer {
            let batch_num = self.step / self.batch_size;
            let elapsed_ms = self.last_log.elapsed().as_secs_f32() * 1000.0;
            let ms_per_step = elapsed_ms / self.steps_since_log.max(1) as f32;
            let tokens_per_s = self.tokens_since_log as f32 / (elapsed_ms / 1000.0).max(1e-6);
            let s_per_norm = if self.tokens_since_log > 0 {
                (elapsed_ms / 1000.0 / self.tokens_since_log as f32) * SEQ_LEN as f32
            } else {
                0.0
            };
            let extra: String = self
                .extra_vals
                .iter()
                .map(|(sum, count)| {
                    format!(",{:.6}", if *count > 0 { sum / *count as f32 } else { 0.0 })
                })
                .collect();
            let _ = writeln!(
                writer,
                "{},{},{:e},{:.6},{:.3},{:.2},{:.3}{extra},{:.0}",
                self.step,
                batch_num,
                self.current_lr,
                loss,
                loss.exp(),
                ms_per_step,
                s_per_norm,
                tokens_per_s,
            );
            if !self.defer_log_flush {
                let _ = writer.flush();
            }
            self.extra_vals.fill((0.0, 0));
        }
        self.last_log = Instant::now();
        self.steps_since_log = 0;
        self.tokens_since_log = 0;
        loss
    }

    pub fn save(&self) -> bool {
        self.step.is_multiple_of(self.save_interval)
    }

    /// Defer CSV flushing to explicit `flush_log` calls (see the field docs).
    pub fn set_defer_log_flush(&mut self, defer: bool) {
        self.defer_log_flush = defer;
    }

    /// Flush any buffered CSV rows to disk. Call right after a successful model
    /// save so the log never reflects a state newer than the checkpoint.
    pub fn flush_log(&mut self) {
        if let Some(writer) = &mut self.log_writer {
            let _ = writer.flush();
        }
    }
}

#[cfg(test)]
#[path = "../tests/training.rs"]
mod tests;
