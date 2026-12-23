//! Per-window CUDA-graph outcomes and device frees of the `hg` window path, to find
//! what keeps the graphs from replaying.
//!
//! cargo run --release --features cuda --example graph_diag -- [bb_chunk] [windows=24]

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}

#[cfg(feature = "cuda")]
fn main() {
    use neural_networks::data::batches::ChunkedWordDataSet;
    use neural_networks::config::{
        BACKBONE_WEIGHT_DECAY, BATCH_SIZE, CARRY_WINDOW_STATE, GRAD_CLIP_NORM, LR,
        MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, WORDS_PER_SEQ,
    };
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::gpu::hierarchical::{Hierarchical, ModelCfg};
    use neural_networks::gpu::{Gpu, graph};
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let chunk: Option<usize> = args.next().map(|n| n.parse().expect("bb_chunk"));
    let windows: usize = args.next().map_or(24, |n| n.parse().expect("windows"));
    let corpus = std::env::temp_dir().join("gpu_bench_corpus_v1.txt").display().to_string();

    let tok = Utf8Tokenizer::new();
    let mut data = ChunkedWordDataSet::open(
        tok,
        &corpus,
        WORDS_PER_SEQ,
        MIN_WORDS_PER_SEQ,
        MAX_WINDOW_TOKENS,
        64 * 1024 * 1024,
    );
    let chunk_data = data.next_chunk().expect("corpus yields no chunk");
    let gpu = Gpu::new().expect("no CUDA GPU");
    let cfg = ModelCfg::configured(tok.vocab_size(), tok.w_token() as usize);
    let mut model = match std::env::var("BENCH_MODEL") {
        Ok(p) => Hierarchical::load(&gpu, &p, tok.w_token() as usize).expect("load"),
        Err(_) => Hierarchical::new(&gpu, cfg),
    };
    model.set_stateful(CARRY_WINDOW_STATE);
    model.set_bb_chunk(chunk);
    let mut opt = AdamCfg::new(LR, BACKBONE_WEIGHT_DECAY);
    let mut ran_prev = false;
    let mut prev = model.graph_stats();
    println!("win   ms  frees | sweep e/c/r/dirty/drop | enc c/dirty/drop | dec c/dirty/drop");
    for (i, b) in chunk_data.iter().filter(|b| b.words.len() >= 2).take(windows).enumerate() {
        let tokens: Vec<usize> = b.tokens.iter().map(|&t| t as usize).collect();
        let f0 = graph::Graphs::frees();
        let t0 = Instant::now();
        model.set_continues(b.continues && ran_prev);
        model.set_doc_starts(&b.doc_starts);
        ran_prev = true;
        model.forward_backward(&gpu, &tokens, &b.words);
        if (i + 1) % BATCH_SIZE == 0 {
            opt.t += 1;
            model.clip_grad_norm(&gpu, GRAD_CLIP_NORM * BATCH_SIZE as f32);
            model.step(&gpu, &opt);
        }
        gpu.stream.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let now = model.graph_stats();
        let d = |k: usize| {
            let (a, b) = (now[k], prev[k]);
            [
                a.eager - b.eager,
                a.captured - b.captured,
                a.replayed - b.replayed,
                a.dirty - b.dirty,
                a.dropped - b.dropped,
            ]
        };
        let (e, dd, s) = (d(0), d(1), d(2));
        println!(
            "{i:>3} {ms:>6.0} {:>5} | {}/{}/{}/{}/{} | {}/{}/{} | {}/{}/{}",
            graph::Graphs::frees() - f0,
            s[0], s[1], s[2], s[3], s[4],
            e[1], e[3], e[4],
            dd[1], dd[3], dd[4],
        );
        prev = now;
    }
}
