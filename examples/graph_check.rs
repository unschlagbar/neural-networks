//! Temporary check: per-step losses of a short TinyStories run (compare a run with
//! `NN_NO_GRAPHS=1` against one without), graph outcomes, and every parameter that
//! gets no gradient or does not move in a step taken while the graphs replay.
//! Usage: `graph_check <encoder> <backbone> <decoder> [steps]`.

#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() {
    use neural_networks::config::tiny::{self, Arch};
    use neural_networks::cpu::optim::AdamCfg;
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::gpu::tiny::tiny_model;
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;
    use std::io::Read;

    let a: Vec<String> = std::env::args().skip(1).collect();
    let leak = |s: &String| -> &'static str { s.clone().leak() };
    let steps: usize = a.get(3).map_or(12, |s| s.parse().unwrap());
    let arch = Arch {
        char_hidden: 384,
        word_hidden: 640,
        word_heads: 8,
        encoder: leak(&a[0]),
        backbone: leak(&a[1]),
        decoder: leak(&a[2]),
    };
    let gpu = Gpu::new().expect("gpu");
    let tok = Utf8Tokenizer::new();
    let (cfg, layout) = tiny_model(&arch, tok.vocab_size(), tok.w_token() as usize);
    let mut model = Hierarchical::with_layout(&gpu, cfg, layout);
    // Shared initial weights: written by the first run, loaded by the others.
    if let Ok(path) = std::env::var("GC_INIT") {
        if let Ok(bytes) = std::fs::read(&path) {
            let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut off = 0;
            for s in model.param_slots() {
                let n = s.param.dims().iter().product::<usize>();
                s.param.copy_from_host(&gpu, &all[off..off + n]);
                off += n;
            }
            assert_eq!(off, all.len());
        } else {
            let mut out = Vec::new();
            for s in model.param_slots() {
                for x in s.param.to_host(&gpu).data {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            std::fs::write(&path, out).unwrap();
        }
    }

    let mut raw = Vec::new();
    std::fs::File::open(tiny::TRAIN).unwrap().take(1_000_000).read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let ids = tok.to_tokens(&text);
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for e in neural_networks::segment::word_ends(&ids) {
        words.push((start, e as usize));
        start = e as usize;
    }
    // Three different windows, cycled.
    let w = tiny::WORDS_PER_SEQ;
    let windows: Vec<(Vec<usize>, Vec<std::range::Range<usize>>)> = (0..3)
        .map(|k| {
            let ws = &words[k * w..(k + 1) * w];
            let base = ws[0].0;
            let toks = ids[base..ws[w - 1].1].iter().map(|&t| t as usize).collect();
            let rs = ws.iter().map(|&(s, e)| (s - base..e - base).into()).collect();
            (toks, rs)
        })
        .collect();

    let check_at = steps - 2;
    let mut opt = AdamCfg::new(3e-4, 0.0);
    for i in 0..steps {
        let (toks, rs) = &windows[i % windows.len()];
        let loss = model.forward_backward(&gpu, toks, rs);
        opt.t += 1;
        let before = (i == check_at).then(|| {
            model
                .param_slots()
                .iter()
                .map(|s| (s.param.to_host(&gpu).data, s.grad.to_host(&gpu).data, s.param.dims().to_vec()))
                .collect::<Vec<_>>()
        });
        model.step(&gpu, &opt);
        gpu.stream.synchronize().unwrap();
        println!("step {i:2} loss {loss:.9}");
        if let Some(before) = before {
            let after: Vec<Vec<f32>> = model.param_slots().iter().map(|s| s.param.to_host(&gpu).data).collect();
            let (mut no_grad, mut frozen) = (Vec::new(), Vec::new());
            for (k, ((p0, g, dims), p1)) in before.iter().zip(&after).enumerate() {
                if g.iter().all(|&x| x == 0.0) {
                    no_grad.push(format!("#{k} {dims:?}"));
                }
                if p0 == p1 {
                    frozen.push(format!("#{k} {dims:?}"));
                }
            }
            println!(
                "step {i}: {} parameter tensors, {} with an all-zero gradient {:?}, {} unchanged by the step {:?}",
                before.len(),
                no_grad.len(),
                no_grad,
                frozen.len(),
                frozen
            );
        }
    }
    let [e, d, b] = model.graph_stats();
    println!("graphs encoder {e:?}");
    println!("graphs backbone {b:?}");
    println!("graphs decoder {d:?}");
}
