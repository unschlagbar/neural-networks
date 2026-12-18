//! Parameter count of every TinyStories preset in `config::tiny`, and of
//! `config::tiny::MODEL`; with arguments, of the architecture they name:
//!
//!   cargo run --release --example tiny_sizes -- <char_hidden> <word_hidden> <word_heads> <encoder> <backbone> <decoder>
//!   cargo run --release --example tiny_sizes -- 128 384 8 sm mmmmmmmm sm

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}

#[cfg(feature = "cuda")]
fn main() {
    use neural_networks::config::tiny::{self, Arch};
    use neural_networks::gpu::Gpu;
    use neural_networks::gpu::hierarchical::Hierarchical;
    use neural_networks::gpu::tiny::{describe_model, tiny_model};
    use neural_networks::tokenizer_utf8::Utf8Tokenizer;

    let gpu = Gpu::new().expect("gpu");
    let tok = Utf8Tokenizer::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let custom;
    let presets: Vec<(&str, &Arch)> = if args.is_empty() {
        vec![
            ("M8", &tiny::M8),
            ("M28", &tiny::M28),
            ("M33", &tiny::M33),
            ("M110", &tiny::M110),
            ("MODEL", &tiny::MODEL),
        ]
    } else {
        let [c, w, h, e, b, d] = &args[..] else {
            eprintln!("usage: tiny_sizes <char_hidden> <word_hidden> <word_heads> <encoder> <backbone> <decoder>");
            std::process::exit(2);
        };
        let leak = |s: &String| -> &'static str { s.clone().leak() };
        custom = Arch {
            char_hidden: c.parse().expect("char_hidden"),
            word_hidden: w.parse().expect("word_hidden"),
            word_heads: h.parse().expect("word_heads"),
            encoder: leak(e),
            backbone: leak(b),
            decoder: leak(d),
        };
        vec![("args", &custom)]
    };
    for (name, arch) in presets {
        let (cfg, layout) = tiny_model(arch, tok.vocab_size(), tok.w_token() as usize);
        let mut model = Hierarchical::with_layout(&gpu, cfg, layout);
        let (enc, bb, dec, other) = model.param_counts();
        println!("{name:>5}: {}", describe_model(&mut model));
        println!(
            "       {} total: encoder {:.2}M, backbone {:.2}M, decoder {:.2}M, other {:.2}M",
            enc + bb + dec + other,
            enc as f64 / 1e6,
            bb as f64 / 1e6,
            dec as f64 / 1e6,
            other as f64 / 1e6
        );
    }
}
