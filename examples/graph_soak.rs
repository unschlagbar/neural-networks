//! Graph outcomes of the TinyStories training path (mode `hgt`): real windows with
//! document starts, a stateful backbone, an optimizer step every `BATCH_SIZE`
//! windows. Prints every window after the first few in which a pass was captured or
//! the graphs were dropped; a warm run captures nothing.
//! Usage: `graph_soak <encoder> <backbone> <decoder> [windows]`.

#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() {
    use neural_networks::batches::ChunkedWordDataSet;
    use neural_networks::config::tiny::{self, Arch};
    use neural_networks::config::{CARRY_WINDOW_STATE, CHUNK_BYTES, MAX_WINDOW_TOKENS, MIN_WORDS_PER_SEQ};
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::gpu::tiny::tiny_model;
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    let a: Vec<String> = std::env::args().skip(1).collect();
    let leak = |s: &String| -> &'static str { s.clone().leak() };
    let limit: usize = a.get(3).map_or(300, |s| s.parse().unwrap());
    let arch = Arch {
        char_hidden: tiny::MODEL.char_hidden,
        word_hidden: tiny::MODEL.word_hidden,
        word_heads: tiny::MODEL.word_heads,
        encoder: leak(&a[0]),
        backbone: leak(&a[1]),
        decoder: leak(&a[2]),
    };
    let gpu = Gpu::new().expect("gpu");
    let tok = Utf8Tokenizer::new();
    let (cfg, layout) = tiny_model(&arch, tok.vocab_size(), tok.w_token() as usize);
    let mut model = Hierarchical::with_layout(&gpu, cfg, layout);
    // Shared initial weights: written by the first run that names the file, loaded by
    // the others.
    if let Some(path) = std::env::var_os("SOAK_INIT") {
        if let Ok(bytes) = std::fs::read(&path) {
            let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut off = 0;
            for s in model.param_slots() {
                let n = s.param.dims().iter().product::<usize>();
                s.param.copy_from_host(&gpu, &all[off..off + n]);
                off += n;
            }
            assert_eq!(off, all.len(), "SOAK_INIT holds another model");
        } else {
            let out: Vec<u8> = model
                .param_slots()
                .iter()
                .flat_map(|s| s.param.to_host(&gpu).data)
                .flat_map(f32::to_le_bytes)
                .collect();
            std::fs::write(&path, out).unwrap();
        }
    }
    if std::env::var_os("NO_OFFLOAD").is_some() {
        model.set_offload(&gpu, false);
    }
    model.set_stateful(CARRY_WINDOW_STATE);
    let mut data = ChunkedWordDataSet::open(
        tok,
        tiny::TRAIN,
        tiny::WORDS_PER_SEQ,
        MIN_WORDS_PER_SEQ,
        MAX_WINDOW_TOKENS,
        CHUNK_BYTES,
    );
    let mut opt = AdamCfg::new(tiny::LR, 0.0);
    let warm = 4;
    let (mut seen, mut late) = (0usize, 0usize);
    let mut prev = model.graph_stats();
    // Every window's loss bits, chained: a graphed run must match `NN_NO_GRAPHS=1`.
    let mut hash = 0xcbf29ce484222325u64;
    let t0 = std::time::Instant::now();
    'outer: while let Some(chunk) = data.next_chunk() {
        let mut ran_prev = false;
        for w in chunk.iter() {
            if w.words.len() < 2 {
                ran_prev = false;
                continue;
            }
            let tokens: Vec<usize> = w.tokens.iter().map(|&t| t as usize).collect();
            model.set_continues(w.continues && ran_prev);
            model.set_doc_starts(&w.doc_starts);
            ran_prev = true;
            let loss = model.forward_backward(&gpu, &tokens, &w.words);
            hash = (hash ^ u64::from(loss.to_bits())).wrapping_mul(0x100000001b3);
            seen += 1;
            if seen % tiny::BATCH_SIZE == 0 {
                opt.t += 1;
                model.step(&gpu, &opt);
            }
            let now = model.graph_stats();
            if seen > warm {
                for (name, (p, n)) in ["encoder", "decoder", "backbone"].iter().zip(prev.iter().zip(&now)) {
                    let (cap, drop, dirty) = (n.captured - p.captured, n.dropped - p.dropped, n.dirty - p.dirty);
                    if cap + drop + dirty > 0 {
                        late += 1;
                        println!(
                            "window {seen}: {name} captured {cap}, dropped {drop}, dirty {dirty} \
                             ({} words, doc starts {:?}, continues {})",
                            w.words.len(),
                            &w.doc_starts[..w.doc_starts.len().min(4)],
                            w.continues
                        );
                    }
                }
            }
            if seen <= 8 && std::env::var_os("SOAK_TRACE").is_some() {
                println!("window {seen}: backbone {:?}", now[2]);
            }
            prev = now;
            if seen >= limit {
                break 'outer;
            }
        }
    }
    let [e, d, b] = model.graph_stats();
    println!("{seen} windows in {:.1?}, {late} late recordings, loss chain {hash:016x}", t0.elapsed());
    println!("graphs encoder {e:?}");
    println!("graphs backbone {b:?}");
    println!("graphs decoder {d:?}");
}
