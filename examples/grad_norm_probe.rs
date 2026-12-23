//! Global gradient norm of a checkpoint on real windows, and the gradient noise scale.
//!
//!   cargo run --release --features cuda --example grad_norm_probe -- <model> <corpus> [windows]
//!
//! Reads `windows` windows once and runs them twice, never stepping (the checkpoint is
//! read, never written). Pass 1 clears the gradients after every window and records
//! each window's `||g_i||²`; pass 2 accumulates all of them into `S_k`. The forward is
//! deterministic, so both passes see the same gradients.
//!
//! With per-window gradients of mean G and covariance trace tr(Σ),
//! A = mean ||g_i||² estimates |G|² + tr(Σ) and M = ||S_n / n||² estimates
//! |G|² + tr(Σ)/n, so tr(Σ) = (A − M)·n/(n−1), |G|² = (n·M − A)/(n−1), and
//! B_simple = tr(Σ) / |G|² is the simple noise scale of McCandlish et al.
//! (arXiv 1812.06162): roughly the batch size, in windows, past which a larger batch
//! stops buying fewer steps. Consecutive windows of one document stream are positively
//! correlated, which inflates M and so biases B_simple low.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with `--features cuda` to run this probe");
}

#[cfg(feature = "cuda")]
fn main() {
    use std::range::Range;

    use neural_networks::data::batches::ChunkedWordDataSet;
    use neural_networks::config::*;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    struct Window {
        tokens: Vec<usize>,
        words: Vec<Range<usize>>,
        doc_starts: Vec<usize>,
        continues: bool,
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: grad_norm_probe <model> <corpus> [windows]";
    let model_path = args.next().expect(usage);
    let corpus = args.next().expect(usage);
    let limit: usize = args.next().map_or(usize::MAX, |s| s.parse().expect(usage));

    let tok = Utf8Tokenizer::new();
    let w_token = tok.w_token() as usize;
    let mut data = ChunkedWordDataSet::open(
        tok,
        &corpus,
        WORDS_PER_SEQ,
        MIN_WORDS_PER_SEQ,
        MAX_WINDOW_TOKENS,
        CHUNK_BYTES,
    );
    let mut windows: Vec<Window> = Vec::new();
    let mut ran_prev = false;
    'outer: while let Some(chunk) = data.next_chunk() {
        for batch in chunk.iter() {
            if batch.words.len() < 2 {
                ran_prev = false;
                continue;
            }
            windows.push(Window {
                tokens: batch.tokens.iter().map(|&t| t as usize).collect(),
                words: batch.words.clone(),
                doc_starts: batch.doc_starts.clone(),
                continues: batch.continues && ran_prev,
            });
            ran_prev = true;
            if windows.len() >= limit {
                break 'outer;
            }
        }
    }
    let n = windows.len();
    let tokens: usize = windows.iter().map(|w| w.tokens.len()).sum();
    println!("{n} windows, {:.0} tokens/window", tokens as f64 / n as f64);

    let gpu = Gpu::new().expect("no GPU");
    let mut model = Hierarchical::load(&gpu, &model_path, w_token).expect("load model");
    model.set_stateful(CARRY_WINDOW_STATE);

    let run = |model: &mut Hierarchical, w: &Window| -> f32 {
        model.set_continues(w.continues);
        model.set_doc_starts(&w.doc_starts);
        model.forward_backward(&gpu, &w.tokens, &w.words)
    };

    println!("\npass 1: per-window gradients");
    println!("    k |   loss | ||g_k||");
    let mut a: Vec<f64> = Vec::with_capacity(n);
    for (i, w) in windows.iter().enumerate() {
        model.zero_grad(&gpu);
        let loss = run(&mut model, w);
        model.clip_grad_norm(&gpu, f32::INFINITY);
        let g = model.grad_norm(&gpu) as f64;
        a.push(g * g);
        if (i + 1) % 32 == 0 || i + 1 == n {
            println!("{:>5} | {loss:>6.3} | {g:>7.4}", i + 1);
        }
    }

    println!("\npass 2: accumulated gradient");
    println!("    k | ||S_k||/k | ||S_k||^2/k");
    model.set_continues(false);
    model.zero_grad(&gpu);
    let mut m: Vec<f64> = Vec::with_capacity(n);
    for (i, w) in windows.iter().enumerate() {
        run(&mut model, w);
        model.clip_grad_norm(&gpu, f32::INFINITY);
        let s = model.grad_norm(&gpu) as f64;
        let k = (i + 1) as f64;
        m.push((s / k) * (s / k));
        if (i + 1) % 32 == 0 || i + 1 == n {
            println!("{:>5} | {:>9.5} | {:>11.5}", i + 1, s / k, s * s / k);
        }
    }

    println!("\n    k |      |G|^2 |  tr(Sigma) | B_simple");
    let mut ks: Vec<usize> = [n / 8, n / 4, n / 2, n].into_iter().filter(|&k| k >= 2).collect();
    ks.dedup();
    for k in ks {
        let kf = k as f64;
        let ak = a[..k].iter().sum::<f64>() / kf;
        let mk = m[k - 1];
        let tr = (ak - mk) * kf / (kf - 1.0);
        let g2 = (kf * mk - ak) / (kf - 1.0);
        let b = if g2 > 0.0 { format!("{:.0}", tr / g2) } else { "n/a".into() };
        println!("{k:>5} | {g2:>10.3e} | {tr:>10.3e} | {b:>8}");
    }
    println!("(BATCH_SIZE = {BATCH_SIZE})");
}
