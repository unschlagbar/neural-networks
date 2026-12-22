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

    let a: Vec<String> = std::env::args().skip(1).collect();
    let leak = |s: &String| -> &'static str { s.clone().leak() };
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
    if std::env::var_os("NO_OFFLOAD").is_some() {
        model.set_offload(&gpu, false);
    }
    use std::io::Read;
    let mut raw = Vec::new();
    std::fs::File::open(tiny::TRAIN).unwrap().take(200_000).read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let ids = tok.to_tokens(&text);
    let mut words: Vec<std::range::Range<usize>> = Vec::new();
    let mut start = 0usize;
    for e in neural_networks::segment::word_ends(&ids) {
        words.push((start..e as usize).into());
        start = e as usize;
    }
    let words = &words[..tiny::WORDS_PER_SEQ];
    let end = words.last().unwrap().end;
    let tokens: Vec<usize> = ids[..end].iter().map(|&t| t as usize).collect();
    let mut opt = AdamCfg::new(1e-4, 0.0);
    let mut losses = Vec::new();
    for i in 0..25 {
        if i == 5 {
            gpu.stream.synchronize().unwrap();
        }
        let t0 = std::time::Instant::now();
        let l = model.forward_backward(&gpu, &tokens, words);
        opt.t += 1;
        model.step(&gpu, &opt);
        gpu.stream.synchronize().unwrap();
        if i >= 5 {
            losses.push(t0.elapsed().as_secs_f64());
        }
        if i == 24 {
            println!("loss {l:.4}");
        }
    }
    losses.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (free, total) = cudarc::driver::result::mem_get_info().unwrap();
    println!(
        "{}|{}|{}: median {:.1} ms/window, device in use {:.2} GB",
        arch.encoder,
        arch.backbone,
        arch.decoder,
        losses[losses.len() / 2] * 1e3,
        (total - free) as f64 / 1e9
    );
}
