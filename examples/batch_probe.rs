//! Batch-size probe: would `BATCH_SIZE + delta` train better than `BATCH_SIZE` from
//! this checkpoint on? Each arm loads the checkpoint into GPU memory and trains it
//! like `hg` on the same next windows of its corpus (from the resume cursor). The
//! windows are rounded up so both arms end on the same step boundary, having stepped
//! on exactly the same data; the arms are then compared by their training loss on the
//! `tail` windows that follow, which neither has stepped on yet, and on the last `tail`
//! windows they did step on, run again. A third arm runs `BATCH_SIZE` at the rate
//! scaled by `BATCH_SIZE / (BATCH_SIZE + delta)`: under Adam a step moves about `lr`
//! whatever the batch, so it moves as far per window as the larger batch and tells a
//! cleaner gradient apart from a smaller step. Nothing is saved or logged; the
//! checkpoint file is only read.
//!
//! cargo run --release --example batch_probe -- <model> [windows=500] [tail=4] [delta=4]

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}

#[cfg(feature = "cuda")]
fn main() {
    probe::Probe::from_args().run();
}

#[cfg(feature = "cuda")]
mod probe {
    use std::range::Range;
    use std::time::Instant;

    use neural_networks::checkpoint::Reader;
    use neural_networks::config::{
        BACKBONE_WEIGHT_DECAY, BATCH_SIZE, CARRY_WINDOW_STATE, CHUNK_BYTES, EPOCHS,
        GRAD_CLIP_NORM, LR, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, MODEL_DIR, TRAIN_DATA,
        WORDS_PER_SEQ,
    };
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::data::batches::ChunkedWordDataSet;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::pretrain::progress::{Corpus, PretrainProgress, Resume};
    use neural_networks::pretrain::state::{LrSchedule, TrainingState};
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    /// One window held in host memory, so every arm sees exactly the same data.
    struct HostWindow {
        tokens: Vec<usize>,
        words: Vec<Range<usize>>,
        doc_starts: Vec<usize>,
        continues: bool,
    }

    /// The windows a resumed `hg` run would train on next: from window `done` of
    /// file `file` of `corpus` on, skipping the ones `hg` skips.
    struct NextWindows<'a> {
        corpus: &'a Corpus,
        file: usize,
        done: usize,
    }

    impl NextWindows<'_> {
        fn take(&self, n: usize) -> Vec<HostWindow> {
            let tokenizer = Utf8Tokenizer::new();
            let mut out = Vec::with_capacity(n);
            let mut skip = self.done;
            for file in self.file..self.corpus.len() {
                let path = self.corpus.path_of(file).display().to_string();
                let mut data = ChunkedWordDataSet::open(
                    tokenizer,
                    &path,
                    WORDS_PER_SEQ,
                    MIN_WORDS_PER_SEQ,
                    MAX_WINDOW_TOKENS,
                    CHUNK_BYTES,
                );
                while let Some(chunk) = data.next_chunk() {
                    if skip >= chunk.len() {
                        skip -= chunk.len();
                        continue;
                    }
                    let mut ran_prev = false;
                    for w in chunk.iter().skip(skip) {
                        if w.words.len() < 2 {
                            ran_prev = false;
                            continue;
                        }
                        out.push(HostWindow {
                            tokens: w.tokens.iter().map(|&t| t as usize).collect(),
                            continues: w.continues && ran_prev,
                            words: w.words,
                            doc_starts: w.doc_starts,
                        });
                        ran_prev = true;
                        if out.len() == n {
                            return out;
                        }
                    }
                    skip = 0;
                }
            }
            out
        }
    }

    /// Training loss pooled over windows, weighted by what each window scores.
    #[derive(Clone, Copy, Default)]
    struct Pooled {
        nll: f64,
        rows: usize,
        words: usize,
        bytes: usize,
    }

    impl Pooled {
        fn add(&mut self, model: &Hierarchical, loss: f32) {
            self.nll += loss as f64 * model.last_rows() as f64;
            self.rows += model.last_rows();
            self.words += model.last_scored_words();
            self.bytes += model.last_scored_tokens();
        }

        fn char_loss(&self) -> f64 {
            self.nll / self.rows.max(1) as f64
        }

        fn word_loss(&self) -> f64 {
            self.nll / self.words.max(1) as f64
        }

        fn bpb(&self) -> f64 {
            self.nll / self.bytes.max(1) as f64 / std::f64::consts::LN_2
        }
    }

    /// What one arm's run measured.
    struct ArmResult {
        batch: usize,
        lr_scale: f32,
        steps: usize,
        /// Mean squared norm of a step's mean per-window gradient, before clipping.
        grad_sq: f64,
        /// Over every training window.
        all: Pooled,
        /// Over the tail windows after the last step.
        tail: Pooled,
        /// Over the last trained windows, run again after the last step.
        seen: Pooled,
    }

    impl ArmResult {
        fn label(&self) -> String {
            if self.lr_scale == 1.0 {
                format!("batch {}", self.batch)
            } else {
                format!("batch {} lr×{:.2}", self.batch, self.lr_scale)
            }
        }
    }

    /// The checkpoint trained at `batch` windows per step and `lr_scale · LR`, as `hg`
    /// would, except that each step's summed gradient is scaled to a sum over
    /// `moment_batch` windows, the batch the restored AdamW moments were accumulated
    /// at. Unscaled, a larger batch's gradient is larger against a `v` that adapts over
    /// ~1/(1 - β₂) steps, which acts as a higher rate for the whole probe.
    struct Arm<'a> {
        gpu: &'a Gpu,
        model_path: &'a str,
        w_token: usize,
        batch: usize,
        lr_scale: f32,
        moment_batch: usize,
    }

    impl Arm<'_> {
        fn run(&self, train: &[HostWindow], tail: &[HostWindow]) -> ArmResult {
            let (gpu, batch) = (self.gpu, self.batch);
            let lr0 = LR * self.lr_scale;
            println!("\n── batch {batch}, lr {lr0:.2e} ──");
            let mut model = Hierarchical::load(gpu, self.model_path, self.w_token)
                .unwrap_or_else(|e| panic!("cannot load '{}': {e}", self.model_path));
            model.set_stateful(CARRY_WINDOW_STATE);

            // Start on a step boundary, so every `batch` windows of the probe end in a step.
            let mut state = TrainingState::from_step(model.step_count / batch * batch);
            state.lr = lr0;
            state.batch_size = batch;
            let mut opt = AdamCfg::new(lr0, BACKBONE_WEIGHT_DECAY).for_batch(batch);
            match model.resume_moments(gpu, self.model_path) {
                Some(t) => opt.t = t,
                None => state.schedule = LrSchedule::pretrain_resumed(model.step_count),
            }

            let grad_scale = self.moment_batch as f32 / batch as f32;
            let start = Instant::now();
            let (mut steps, mut grad_sq) = (0, 0.0f64);
            let (mut all, mut recent) = (Pooled::default(), Pooled::default());
            let windows = train.iter().chain(tail);
            let mut tail_loss = Pooled::default();
            for (i, w) in windows.enumerate() {
                model.set_continues(i > 0 && w.continues);
                model.set_doc_starts(&w.doc_starts);
                let loss = model.forward_backward(gpu, &w.tokens, &w.words);
                if i >= train.len() {
                    tail_loss.add(&model, loss);
                    continue;
                }
                all.add(&model, loss);
                recent.add(&model, loss);
                if let Some(lr) = state.step(loss) {
                    opt.lr = lr;
                    opt.t += 1;
                    // Measure, then scale through the clip factor `min(1, max_norm / norm)`.
                    model.clip_grad_norm(gpu, f32::INFINITY);
                    let norm = model.grad_norm(gpu);
                    if grad_scale != 1.0 || norm > GRAD_CLIP_NORM * batch as f32 {
                        let clipped = norm.min(GRAD_CLIP_NORM * batch as f32);
                        model.clip_grad_norm(gpu, clipped * grad_scale);
                    }
                    let mean = norm as f64 / batch as f64;
                    grad_sq += mean * mean;
                    steps += 1;
                    model.step(gpu, &opt);
                }
                if (i + 1).is_multiple_of(100) || i + 1 == train.len() {
                    println!(
                        "  {:>4} windows | {steps} steps | train bpb {:.4} | lr {:.1e} | {:.0?}",
                        i + 1,
                        recent.bpb(),
                        opt.lr,
                        start.elapsed()
                    );
                    recent = Pooled::default();
                }
            }
            // Again from zero backbone state, since the state they were trained with is gone.
            let mut seen = Pooled::default();
            for (i, w) in train[train.len() - tail.len().min(train.len())..].iter().enumerate() {
                model.set_continues(i > 0 && w.continues);
                model.set_doc_starts(&w.doc_starts);
                let loss = model.forward_backward(gpu, &w.tokens, &w.words);
                seen.add(&model, loss);
            }
            println!("  tail bpb {:.4} | seen bpb {:.4}", tail_loss.bpb(), seen.bpb());
            drop(model);
            gpu.stream.synchronize().expect("stream sync");
            ArmResult {
                batch,
                lr_scale: self.lr_scale,
                steps,
                grad_sq: grad_sq / steps.max(1) as f64,
                all,
                tail: tail_loss,
                seen,
            }
        }
    }

    /// The gradient noise scale `B_simple = tr(Σ) / |G|²` (McCandlish et al. 2018,
    /// arXiv 1812.06162, appendix A) in windows, estimated from the mean squared
    /// gradient norm at two batch sizes.
    struct NoiseScale<'a> {
        small: &'a ArmResult,
        big: &'a ArmResult,
    }

    impl NoiseScale<'_> {
        fn windows(&self) -> Option<f64> {
            let (bs, gs) = (self.small.batch as f64, self.small.grad_sq);
            let (bb, gb) = (self.big.batch as f64, self.big.grad_sq);
            let true_sq = (bb * gb - bs * gs) / (bb - bs);
            let noise = (gs - gb) / (1.0 / bs - 1.0 / bb);
            (true_sq > 0.0 && noise > 0.0).then(|| noise / true_sq)
        }
    }

    /// The probe's settings, from the command line.
    pub struct Probe {
        model_path: String,
        windows: usize,
        tail: usize,
        delta: usize,
    }

    impl Probe {
        pub fn from_args() -> Self {
            let args: Vec<String> = std::env::args().skip(1).collect();
            let Some(name) = args.first() else {
                eprintln!("usage: batch_probe <model> [windows=500] [tail=4] [delta=4]");
                std::process::exit(2);
            };
            let num = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
            let model_path = if name.contains('/') {
                name.clone()
            } else {
                format!("{MODEL_DIR}/{name}")
            };
            Self {
                model_path,
                windows: num(1, 500),
                tail: num(2, 4).max(1),
                delta: num(3, 4).max(1),
            }
        }

        /// `windows` rounded up to a multiple of both batch sizes, so both arms end on
        /// a step having stepped on the same windows.
        fn aligned_windows(&self) -> usize {
            let (a, b) = (BATCH_SIZE, BATCH_SIZE + self.delta);
            let (mut x, mut y) = (a, b);
            while y != 0 {
                (x, y) = (y, x % y);
            }
            let lcm = a / x * b;
            self.windows.div_ceil(lcm) * lcm
        }

        pub fn run(&self) {
            let path = self.model_path.as_str();
            let header = Reader::open(path)
                .unwrap_or_else(|e| panic!("cannot read '{path}': {e}"))
                .header;
            println!("'{path}' at step {}", header.step);
            let cursor = header.progress.get::<PretrainProgress>();
            let resume = Resume::new(cursor.as_ref(), EPOCHS);
            let corpus = Corpus::open(&resume.corpus_root(TRAIN_DATA))
                .unwrap_or_else(|e| panic!("cannot open the corpus: {e}"));
            let start = resume.start(&corpus);

            let n_train = self.aligned_windows();
            let t0 = Instant::now();
            let next = NextWindows {
                corpus: &corpus,
                file: start.file,
                done: start.progress.done,
            };
            let mut train = next.take(n_train + self.tail);
            if train.len() < n_train + self.tail {
                eprintln!(
                    "the corpus has only {} windows left, {} needed",
                    train.len(),
                    n_train + self.tail
                );
                std::process::exit(1);
            }
            let tail = train.split_off(n_train);
            println!(
                "{n_train} training + {} tail windows read ({:.0?})",
                tail.len(),
                t0.elapsed()
            );

            let gpu = Gpu::new().expect("no CUDA GPU");
            let w_token = Utf8Tokenizer::new().w_token() as usize;
            let big = BATCH_SIZE + self.delta;
            let same_step = BATCH_SIZE as f32 / big as f32;
            let arms: Vec<ArmResult> = [(BATCH_SIZE, 1.0), (BATCH_SIZE, same_step), (big, 1.0)]
                .into_iter()
                .map(|(batch, lr_scale)| {
                    let arm = Arm {
                        gpu: &gpu,
                        model_path: path,
                        w_token,
                        batch,
                        lr_scale,
                        moment_batch: BATCH_SIZE,
                    };
                    arm.run(&train, &tail)
                })
                .collect();

            self.report(&arms, n_train);
        }

        fn report(&self, arms: &[ArmResult], n_train: usize) {
            println!(
                "\n── {n_train} windows trained, training loss on the {} after ──",
                self.tail
            );
            println!("                      steps   tail char  tail word  tail bpb   seen bpb   run bpb   |G_B|²");
            for a in arms {
                println!(
                    "  {:<18} {:>5}   {:.4}     {:.4}     {:.4}     {:.4}     {:.4}    {:.4}",
                    a.label(),
                    a.steps,
                    a.tail.char_loss(),
                    a.tail.word_loss(),
                    a.tail.bpb(),
                    a.seen.bpb(),
                    a.all.bpb(),
                    a.grad_sq
                );
            }
            let (small, slow, big) = (&arms[0], &arms[1], &arms[2]);
            let gain = small.tail.bpb() - big.tail.bpb();
            let over_slow = slow.tail.bpb() - big.tail.bpb();
            println!();
            if gain > 0.0 {
                println!(
                    "batch {} trains better on the same windows ({gain:.4} bpb lower): \
                     time to raise BATCH_SIZE.",
                    big.batch
                );
            } else {
                println!(
                    "batch {} is still at least as good ({:.4} bpb lower): keep it.",
                    small.batch, -gain
                );
            }
            if over_slow > 0.0 {
                println!(
                    "batch {} beats {} by {over_slow:.4} bpb: the cleaner gradient helps, \
                     not only the smaller step.",
                    big.batch,
                    slow.label()
                );
            } else {
                println!(
                    "{} is as good as batch {} ({:.4} bpb lower): a lower LR gives the \
                     same, the batch adds nothing.",
                    slow.label(),
                    big.batch,
                    -over_slow
                );
            }
            match (NoiseScale { small, big }).windows() {
                Some(b) => println!("gradient noise scale ≈ {b:.1} windows"),
                None => println!("gradient noise scale: not measurable from these norms"),
            }
        }
    }
}
