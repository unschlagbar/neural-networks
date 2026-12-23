//! Checks the `hvg` loss against an independent reference: the first windows of
//! `VAL_DATA`, cut to `words` words, scored by the GPU `eval_loss` and by the
//! one-word-at-a-time CPU model (`infer::Hierarchical::score`).
//!
//!   cargo run --release --features cuda --example val_parity -- models/s12 512 2

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with `--features cuda`");
}

#[cfg(feature = "cuda")]
fn main() {
    use std::range::Range;

    use neural_networks::data::batches::ChunkedWordDataSet;
    use neural_networks::config::{CHUNK_BYTES, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ, VAL_DATA, WORDS_PER_SEQ};
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::infer;
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).cloned().unwrap_or("models/s12".into());
    let n_words: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(512);
    let n_windows: usize = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(1);

    let gpu = Gpu::new().expect("CUDA GPU");
    let tokenizer = Utf8Tokenizer::new();
    let w_token = tokenizer.w_token() as usize;
    let mut g = Hierarchical::load_eval(&gpu, &path, w_token).expect("GPU load");
    g.set_offload(&gpu, false);
    g.set_forward_only(true);
    let mut c = infer::Hierarchical::load(&path).expect("CPU load");
    println!("{path} step {}", c.step);

    let mut data = ChunkedWordDataSet::open(
        tokenizer,
        VAL_DATA,
        WORDS_PER_SEQ,
        MIN_WORDS_PER_SEQ,
        MAX_WINDOW_TOKENS,
        CHUNK_BYTES,
    );
    let chunk = data.next_chunk().expect("a chunk");

    // Each document read whole in one window against the same document cut into
    // `n_words`-word windows with the backbone state carried between them.
    if args.get(4).is_some_and(|a| a == "chunks") {
        let whole: Vec<_> = chunk.document_windows(usize::MAX / 2, usize::MAX).collect();
        let cut: Vec<_> = chunk.document_windows(n_words, MAX_WINDOW_TOKENS).collect();
        let mut cut = cut.iter().peekable();
        g.set_stateful(true);
        for (d, doc) in whole.iter().take(n_windows).enumerate() {
            let run = |g: &mut Hierarchical, b: &neural_networks::data::batches::WordBatch| {
                let tok: Vec<usize> = b.tokens.iter().map(|&t| t as usize).collect();
                g.set_continues(b.continues);
                g.set_doc_starts(&b.doc_starts);
                let l = g.eval_loss(&gpu, &tok, &b.words);
                (l as f64 * g.last_rows() as f64, g.last_rows())
            };
            let (wn, wr) = run(&mut g, doc);
            let (mut cn, mut cr, mut pieces) = (0.0, 0, 0);
            while let Some(b) = cut.next_if(|b| pieces == 0 || b.continues) {
                let (n, r) = run(&mut g, b);
                cn += n;
                cr += r;
                pieces += 1;
            }
            println!(
                "doc {d}: {} words  whole rows {wr} nll {:.3}  |  {pieces} windows rows {cr} nll {:.3}  \
                 char {:.5} vs {:.5}",
                doc.words.len(),
                wn,
                cn,
                wn / wr as f64,
                cn / cr as f64,
            );
        }
        return;
    }

    for (k, batch) in chunk.iter().take(n_windows).enumerate() {
        let n = batch.words.len().min(n_words);
        let words: Vec<Range<usize>> = batch.words[..n].to_vec();
        let tokens: Vec<u16> = batch.tokens[..words[n - 1].end].to_vec();
        let starts: Vec<usize> = batch.doc_starts.iter().copied().filter(|&d| d <= n).collect();

        let tok: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        g.set_doc_starts(&starts);
        let gl = g.eval_loss(&gpu, &tok, &words);
        let (g_rows, g_words, g_wl) = (g.last_rows(), g.last_scored_words(), g.last_word_loss());

        let t = std::time::Instant::now();
        let s = c.score(&tokens, &words, &starts);
        let cl = s.nll / s.rows as f64;
        let cwl = s.nll / s.words as f64;
        println!(
            "window {k}: {n} words, {} tokens, doc starts {starts:?}\n  \
             GPU  rows {g_rows:>6}  words {g_words:>5}  char {gl:.5}  word {g_wl:.5}\n  \
             CPU  rows {:>6}  words {:>5}  char {cl:.5}  word {cwl:.5}  ({:.0?})\n  \
             diff char {:+.5}  word {:+.5}",
            tokens.len(),
            s.rows,
            s.words,
            t.elapsed(),
            gl as f64 - cl,
            g_wl as f64 - cwl,
        );
    }
}
