//! Where device memory goes in a warm `hg` training window: per-stage parameters and
//! retained activations, their owners, and the pool total.
//!
//! cargo run --release --features cuda --example mem_report -- [corpus] [windows=4]

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}

#[cfg(feature = "cuda")]
fn main() {
    use neural_networks::batches::ChunkedWordDataSet;
    use neural_networks::config::{
        BACKBONE_WEIGHT_DECAY, BATCH_SIZE, CARRY_WINDOW_STATE, LR, MAX_WINDOW_TOKENS,
        MIN_WORDS_PER_SEQ, WORDS_PER_SEQ,
    };
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::{Hierarchical, ModelCfg};
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    let mut args = std::env::args().skip(1);
    let corpus = args.next().unwrap_or_else(|| {
        std::env::temp_dir().join("gpu_bench_corpus_v1.txt").display().to_string()
    });
    let windows: usize = args.next().map_or(4, |n| n.parse().expect("windows"));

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
    let gpu = Gpu::new().expect("no CUDA GPU");
    let cfg = ModelCfg::configured(tok.vocab_size(), tok.w_token() as usize);
    let mut model = Hierarchical::new(&gpu, cfg);
    model.set_stateful(CARRY_WINDOW_STATE);
    let mut opt = AdamCfg::new(LR, BACKBONE_WEIGHT_DECAY);
    let mut ran_prev = false;
    for (i, b) in chunk.iter().filter(|b| b.words.len() >= 2).take(windows).enumerate() {
        let tokens: Vec<usize> = b.tokens.iter().map(|&t| t as usize).collect();
        model.set_continues(b.continues && ran_prev);
        model.set_doc_starts(&b.doc_starts);
        ran_prev = true;
        model.forward_backward(&gpu, &tokens, &b.words);
        if (i + 1) % BATCH_SIZE == 0 || i + 1 == windows {
            opt.t += 1;
            model.step(&gpu, &opt);
        }
    }
    gpu.stream.synchronize().unwrap();

    let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
    println!("{:<18} {:>10} {:>10}", "owner", "params MiB", "act MiB");
    let (mut tp, mut ta) = (0, 0);
    for (label, p, a) in model.retained_report() {
        println!("{label:<18} {:>10.1} {:>10.1}", mb(p), mb(a));
        tp += p;
        ta += a;
    }
    println!("{:<18} {:>10.1} {:>10.1}", "total", mb(tp), mb(ta));
    println!();
    println!(
        "{:<10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "stage", "frames", "norms", "proj", "cell save", "cell other"
    );
    for (label, c) in model.act_breakdown() {
        println!(
            "{label:<10} {:>10.1} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            mb(c[0]),
            mb(c[1]),
            mb(c[2]),
            mb(c[3]),
            mb(c[4])
        );
    }
    let (free, total) = cudarc::driver::result::mem_get_info().expect("mem_get_info");
    println!();
    println!(
        "pool used {:.0} MiB, driver {:.0} of {:.0} MiB",
        neural_networks::gpu::pool_used_mb().unwrap_or(f64::NAN),
        mb(total - free),
        mb(total)
    );
}
