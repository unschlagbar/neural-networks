//! Steady-state GPU training throughput and bit-exactness for A/B runs of clocks,
//! power limits or undervolts. Runs the `hg` window path (stateful backbone, doc
//! resets, AdamW every `BATCH_SIZE` windows, grad clipping) on the configured
//! architecture, over windows held in RAM: no disk reads during the run.
//!
//! cargo run --release --example gpu_bench -- [warmup_s=180] [measure_s=300] [--record] [--corpus <file>]
//!
//! Every run starts from the same saved initial weights and trains on the same seeded
//! synthetic windows, so it computes the same bits. A running hash chains every
//! window's loss, every step's grad norm and, after each pass over the windows, every
//! parameter and 8-bit moment. The chain after each window is compared against the
//! reference file; the first difference aborts the run. The first run (or one with
//! `--record`) writes the reference: record it at stock settings, and at least as long
//! as later runs, since windows past the reference's end are not checked.
//! `BENCH_MODEL=models/<name>` starts from a checkpoint instead of the saved init.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}

#[cfg(feature = "cuda")]
fn main() {
    use std::time::{Duration, Instant};

    use neural_networks::batches::ChunkedWordDataSet;
    use neural_networks::config::{
        BACKBONE_CHUNK, BATCH_SIZE, CARRY_WINDOW_STATE, GRAD_CLIP_NORM, LR, MAX_WINDOW_TOKENS,
        MIN_WORDS_PER_SEQ, WORDS_PER_SEQ,
    };
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::arena::hash_words;
    use neural_networks::gpu::hierarchical::{Hierarchical, ModelCfg};
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    const SEGMENT: Duration = Duration::from_secs(15);

    let mut nums = Vec::new();
    let mut record = false;
    let mut corpus = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--record" => record = true,
            "--corpus" => corpus = Some(args.next().expect("--corpus <file>")),
            n => nums.push(n.parse::<u64>().expect("usage: [warmup_s] [measure_s] [--record] [--corpus <file>]")),
        }
    }
    let warmup = Duration::from_secs(nums.first().copied().unwrap_or(180));
    let measure = Duration::from_secs(nums.get(1).copied().unwrap_or(300));
    let corpus = corpus.unwrap_or_else(write_synthetic_corpus);

    let tok = Utf8Tokenizer::new();
    let mut data = ChunkedWordDataSet::open(
        tok,
        &corpus,
        WORDS_PER_SEQ,
        MIN_WORDS_PER_SEQ,
        MAX_WINDOW_TOKENS,
        64 * 1024 * 1024,
    );
    let chunk = data.next_chunk().expect("corpus yields no chunk");
    let windows: Vec<Window> = chunk
        .iter()
        .filter(|b| b.words.len() >= 2)
        .map(|b| {
            let tokens: Vec<usize> = b.tokens.iter().map(|&t| t as usize).collect();
            (tokens, b.words, b.doc_starts, b.continues)
        })
        .collect();
    drop(chunk);
    assert!(!windows.is_empty(), "no trainable window in '{corpus}'");
    let pass_tokens: usize = windows.iter().map(|w| w.0.len()).sum();
    println!(
        "{} windows in RAM ({} tokens, {WORDS_PER_SEQ} words each), batch {BATCH_SIZE}",
        windows.len(),
        pass_tokens
    );

    let gpu = Gpu::new().expect("no CUDA GPU");
    let cfg = ModelCfg::configured(tok.vocab_size(), tok.w_token() as usize);
    let tmp = std::env::temp_dir();
    let start = match std::env::var("BENCH_MODEL") {
        Ok(p) => p,
        Err(_) => {
            let mut key = 0;
            hash_words(&mut key, format!("{cfg:?}").bytes().map(u64::from));
            let p = tmp.join(format!("gpu_bench_init_{key:016x}")).display().to_string();
            if !std::path::Path::new(&p).exists() {
                Hierarchical::new(&gpu, cfg).save(&gpu, &p).expect("save initial weights");
                println!("initial weights saved to {p}");
            }
            p
        }
    };
    let mut model = Hierarchical::load(&gpu, &start, tok.w_token() as usize).expect("load initial weights");
    model.set_stateful(CARRY_WINDOW_STATE);
    let opt = AdamCfg::new(LR, neural_networks::config::BACKBONE_WEIGHT_DECAY);

    // Everything that decides the bits: start weights, data, batch, learning rate and
    // the backbone chunking.
    let mut key = 0;
    let what = format!(
        "{start}|{corpus}|{}|{BATCH_SIZE}|{LR}|{GRAD_CLIP_NORM}|{CARRY_WINDOW_STATE}|{BACKBONE_CHUNK}",
        windows.len()
    );
    hash_words(&mut key, what.bytes().map(u64::from));
    let ref_path = tmp.join(format!("gpu_bench_ref_{key:016x}.txt"));
    let reference: Vec<u64> = match std::fs::read_to_string(&ref_path) {
        Ok(s) if !record => s.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).collect(),
        _ => Vec::new(),
    };
    let record = record || reference.is_empty();
    if record {
        println!("recording reference -> {}", ref_path.display());
    } else {
        println!(
            "checking against reference {} ({} windows)",
            ref_path.display(),
            reference.len()
        );
    }

    let smi = Smi::spawn();

    struct Runner {
        cursor: usize,
        ran_prev: bool,
        window_count: usize,
        last_loss: f32,
        opt: AdamCfg,
        chain: u64,
        chains: Vec<u64>,
        reference: Vec<u64>,
        passes: usize,
    }
    type Window = (Vec<usize>, Vec<std::range::Range<usize>>, Vec<usize>, bool);
    impl Runner {
        /// One training window exactly as `train_hierarchical_gpu` runs it, then the
        /// hash check. Returns its tokens and the time spent hashing model state.
        fn window(&mut self, gpu: &Gpu, model: &mut Hierarchical, windows: &[Window]) -> (usize, Duration) {
            let (tokens, words, doc_starts, continues) = &windows[self.cursor];
            model.set_continues(*continues && self.ran_prev);
            model.set_doc_starts(doc_starts);
            self.ran_prev = true;
            let loss = model.forward_backward(gpu, tokens, words);
            self.last_loss = loss;
            hash_words(&mut self.chain, [loss.to_bits() as u64, model.last_word_loss().to_bits() as u64].into_iter());
            self.window_count += 1;
            if self.at_step() {
                self.opt.t += 1;
                let batch = BATCH_SIZE as f32;
                model.clip_grad_norm(gpu, GRAD_CLIP_NORM * batch);
                let norm = model.grad_norm(gpu);
                hash_words(&mut self.chain, std::iter::once(norm.to_bits() as u64));
                model.step(gpu, &self.opt);
            }
            self.cursor += 1;
            let mut paused = Duration::ZERO;
            if self.cursor == windows.len() {
                self.cursor = 0;
                self.ran_prev = false;
                self.passes += 1;
                let t = Instant::now();
                let state = model.state_hash(gpu);
                hash_words(&mut self.chain, std::iter::once(state));
                paused = t.elapsed();
                println!("  pass {} done: state hash {state:016x}, chain {:016x}", self.passes, self.chain);
            }
            let i = self.chains.len();
            self.chains.push(self.chain);
            if !loss.is_finite() || self.reference.get(i).is_some_and(|&r| r != self.chain) {
                println!();
                println!("UNSTABLE: window {} (pass {}, window {} of the pass) diverges from the reference", i + 1, self.passes + 1, (i % windows.len()) + 1);
                println!("  loss {loss}, chain {:016x}, reference {:016x}", self.chain, self.reference.get(i).copied().unwrap_or(0));
                std::process::exit(2);
            }
            (tokens.len(), paused)
        }

        fn at_step(&self) -> bool {
            self.window_count.is_multiple_of(BATCH_SIZE)
        }
    }
    let mut run = Runner {
        cursor: 0,
        ran_prev: false,
        window_count: 0,
        last_loss: 0.0,
        opt,
        chain: 0xCBF2_9CE4_8422_2325,
        chains: Vec::new(),
        reference,
        passes: 0,
    };

    println!(
        "warmup: at least {:?} and one pass over the windows",
        warmup
    );
    let t0 = Instant::now();
    while t0.elapsed() < warmup || run.passes == 0 {
        run.window(&gpu, &mut model, &windows);
    }
    // Finish on an optimizer step so every measured segment has the same mix.
    while !run.at_step() {
        run.window(&gpu, &mut model, &windows);
    }
    gpu.stream.synchronize().unwrap();
    let captured_warm: usize = model.graph_stats().iter().map(|s| s.captured).sum();
    println!(
        "warmup done after {:.0?} ({} windows), {captured_warm} graphs captured",
        t0.elapsed(),
        run.chains.len()
    );

    println!(
        "{:>6} {:>9} {:>10} {:>8} {:>7} {:>7} {:>5}",
        "t[s]", "ms/win", "tok/s", "W", "SM MHz", "mem MHz", "°C"
    );
    let mut segs: Vec<(f64, f64, Option<SmiMean>)> = Vec::new();
    let mut total_tokens = 0usize;
    let mut total_windows = 0usize;
    let mut total_time = 0.0;
    let m0 = Instant::now();
    while m0.elapsed() < measure {
        let s0 = Instant::now();
        let mut toks = 0usize;
        let mut wins = 0usize;
        let mut paused = Duration::ZERO;
        // Whole optimizer steps per segment, so each carries the same work per window.
        while s0.elapsed() < SEGMENT || !run.at_step() {
            let (t, p) = run.window(&gpu, &mut model, &windows);
            toks += t;
            paused += p;
            wins += 1;
        }
        gpu.stream.synchronize().unwrap();
        let dt = (s0.elapsed() - paused).as_secs_f64();
        let power = smi.as_ref().and_then(|s| s.mean_since(s0));
        let ms = dt * 1e3 / wins as f64;
        let tps = toks as f64 / dt;
        match &power {
            Some(p) => println!(
                "{:>6.0} {:>9.1} {:>10.0} {:>8.1} {:>7.0} {:>7.0} {:>5.0}",
                m0.elapsed().as_secs_f64(),
                ms,
                tps,
                p.watts,
                p.sm_mhz,
                p.mem_mhz,
                p.temp
            ),
            None => println!("{:>6.0} {:>9.1} {:>10.0}", m0.elapsed().as_secs_f64(), ms, tps),
        }
        segs.push((ms, tps, power));
        total_tokens += toks;
        total_windows += wins;
        total_time += dt;
    }

    let captured: usize = model.graph_stats().iter().map(|s| s.captured).sum();
    let mut ms: Vec<f64> = segs.iter().map(|s| s.0).collect();
    ms.sort_by(f64::total_cmp);
    let median = ms[ms.len() / 2];
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    let sd = (ms.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / ms.len() as f64).sqrt();
    let tps = total_tokens as f64 / total_time;

    println!();
    println!("measured {total_time:.0} s, {total_windows} windows, {total_tokens} tokens");
    println!(
        "ms/window  median {median:.1}  mean {mean:.1}  sd {:.2}%  (min {:.1}, max {:.1})",
        100.0 * sd / mean,
        ms[0],
        ms[ms.len() - 1]
    );
    println!("tokens/s   {tps:.0}");
    let watts: Vec<&SmiMean> = segs.iter().filter_map(|s| s.2.as_ref()).collect();
    if !watts.is_empty() {
        let n = watts.len() as f64;
        let w = watts.iter().map(|p| p.watts).sum::<f64>() / n;
        let sm = watts.iter().map(|p| p.sm_mhz).sum::<f64>() / n;
        let t = watts.iter().map(|p| p.temp).sum::<f64>() / n;
        println!("power      {w:.1} W  SM {sm:.0} MHz  {t:.0} °C");
        println!("tokens/J   {:.1}", tps / w);
    }
    println!("last loss  {:.4}", run.last_loss);
    println!(
        "graphs     {} captured during measurement",
        captured - captured_warm
    );
    let n = run.chains.len();
    println!("hash       {:016x} after {n} windows, {} passes", run.chains[n - 1], run.passes);
    if record {
        let text: String = run.chains.iter().map(|c| format!("{c:016x}\n")).collect();
        std::fs::write(&ref_path, text).expect("write reference");
        println!("reference  recorded ({n} windows) -> {}", ref_path.display());
    } else {
        let checked = n.min(run.reference.len());
        println!(
            "stability  bit-exact over {checked} windows (ok){}",
            if n > checked {
                format!(", {} windows past the reference unchecked", n - checked)
            } else {
                String::new()
            }
        );
    }
}

/// A seeded text with a Zipf-like vocabulary, sentence punctuation and numbers,
/// written once to the temp dir. Deterministic, so every run trains on the same windows.
#[cfg(feature = "cuda")]
fn write_synthetic_corpus() -> String {
    let path = std::env::temp_dir().join("gpu_bench_corpus_v1.txt");
    let path_str = path.display().to_string();
    if path.exists() {
        return path_str;
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut unit = move || (next() >> 11) as f64 / (1u64 << 53) as f64;

    // English word lengths: mostly 2..8 letters, a tail up to 14.
    const LEN_WEIGHTS: [f64; 14] = [3.0, 17.0, 21.0, 16.0, 11.0, 9.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.6, 0.4];
    let total: f64 = LEN_WEIGHTS.iter().sum();
    let letters = b"eeeeeeetttttaaaaoooiiinnnsssrrhhlldcumfpgwybvkxjqz";
    let mut vocab: Vec<String> = Vec::with_capacity(8000);
    for _ in 0..8000 {
        let mut r = unit() * total;
        let mut len = 1;
        for (i, w) in LEN_WEIGHTS.iter().enumerate() {
            if r < *w {
                len = i + 1;
                break;
            }
            r -= w;
        }
        let word: String = (0..len)
            .map(|_| letters[(unit() * letters.len() as f64) as usize] as char)
            .collect();
        vocab.push(word);
    }

    let mut text = String::with_capacity(4 << 20);
    while text.len() < 3 << 20 {
        let doc_words = 200 + (unit() * 3000.0) as usize;
        let mut n = 0;
        while n < doc_words {
            let sentence = 5 + (unit() * 20.0) as usize;
            for i in 0..sentence {
                if unit() < 0.03 {
                    text.push_str(&format!("{}", (unit() * 10000.0) as u32));
                } else {
                    let word = &vocab[(vocab.len() as f64 * unit().powi(3)) as usize];
                    if i == 0 {
                        let mut c = word.chars();
                        let first = c.next().unwrap().to_ascii_uppercase();
                        text.push(first);
                        text.push_str(c.as_str());
                    } else {
                        text.push_str(word);
                    }
                }
                if i + 1 < sentence && unit() < 0.08 {
                    text.push(',');
                }
                text.push(if i + 1 == sentence { '.' } else { ' ' });
            }
            text.push(if unit() < 0.15 { '\n' } else { ' ' });
            n += sentence;
        }
        text.push_str("<|endoftext|>");
    }
    std::fs::write(&path, text).expect("write synthetic corpus");
    path_str
}

#[cfg(feature = "cuda")]
struct SmiMean {
    watts: f64,
    sm_mhz: f64,
    mem_mhz: f64,
    temp: f64,
}

/// `nvidia-smi` sampling power, clocks and temperature every 250 ms in the background.
#[cfg(feature = "cuda")]
struct Smi {
    child: std::process::Child,
    samples: std::sync::Arc<std::sync::Mutex<Vec<(std::time::Instant, [f64; 4])>>>,
}

#[cfg(feature = "cuda")]
impl Smi {
    fn spawn() -> Option<Self> {
        use std::io::BufRead;
        let mut child = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=power.draw,clocks.sm,clocks.mem,temperature.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
                "-lms",
                "250",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| eprintln!("nvidia-smi unavailable ({e}): no power readings"))
            .ok()?;
        let out = child.stdout.take()?;
        let samples = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = samples.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                let v: Vec<f64> = line.split(',').filter_map(|f| f.trim().parse().ok()).collect();
                if let [w, sm, mem, t] = v[..] {
                    sink.lock().unwrap().push((std::time::Instant::now(), [w, sm, mem, t]));
                }
            }
        });
        Some(Self { child, samples })
    }

    fn mean_since(&self, since: std::time::Instant) -> Option<SmiMean> {
        let s = self.samples.lock().unwrap();
        let mut sum = [0.0; 4];
        let mut n = 0.0;
        for (_, v) in s.iter().filter(|(t, _)| *t >= since) {
            for i in 0..4 {
                sum[i] += v[i];
            }
            n += 1.0;
        }
        (n > 0.0).then(|| SmiMean {
            watts: sum[0] / n,
            sm_mhz: sum[1] / n,
            mem_mhz: sum[2] / n,
            temp: sum[3] / n,
        })
    }
}

#[cfg(feature = "cuda")]
impl Drop for Smi {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
