//! CPU inference timing: batched word encode, backbone advance, greedy decode.
//!
//! `cargo run --release --no-default-features --example infer_bench -- models/s4 [text-file] [reps]`

use std::time::Instant;

use neural_networks::infer::Hierarchical;
use neural_networks::segment;
use neural_networks::tokenizer_utf8::Utf8Tokenizer;

const WORDS: usize = 512;
const ADVANCE_WORDS: usize = 96;
const DECODE_TOKENS: usize = 200;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).map_or("models/s4", String::as_str);
    let text_path = args.get(2).map_or("src/infer.rs", String::as_str);
    let reps: usize = args.get(3).map_or(5, |s| s.parse().unwrap());

    let mut m = Hierarchical::load(model).expect("load");
    let c = m.cfg;
    println!(
        "{model}: hc {} wh {} blocks {}/{}/{} heads {} dqk {}",
        c.hc, c.wh, c.enc_blocks, c.bb_blocks, c.dec_blocks, c.heads, c.dqk
    );

    let text = std::fs::read_to_string(text_path).expect("text");
    let tokens = Utf8Tokenizer::new().to_tokens(&text);
    let mut words: Vec<&[u16]> = Vec::new();
    let mut start = 0;
    for e in segment::word_ends(&tokens) {
        let w = &tokens[start..e as usize];
        start = e as usize;
        if !w.is_empty() {
            words.push(w);
        }
        if words.len() == WORDS {
            break;
        }
    }

    let (mut t_enc, mut t_adv, mut t_dec) = (f64::MAX, f64::MAX, f64::MAX);
    let mut sums = (0.0, 0.0);
    let mut out = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        let e = m.encode(&words);
        t_enc = t_enc.min(t.elapsed().as_secs_f64());

        m.reset();
        let t = Instant::now();
        m.feed_embeddings(&e[..ADVANCE_WORDS * c.hc]);
        t_adv = t_adv.min(t.elapsed().as_secs_f64());

        // Decoding from one word: every generated word's backbone step is included.
        let t = Instant::now();
        out = m.sample_from_embeddings(&e[..c.hc], DECODE_TOKENS, 0.0, 1.0, |_| true);
        t_dec = t_dec.min(t.elapsed().as_secs_f64());
        sums = (e.iter().map(|&v| v as f64).sum(), e.iter().map(|&v| (v as f64).abs()).sum());
    }
    let n = words.len() as f64;
    println!(
        "encode  {:8.2} ms  {:8.1} words/s\nadvance {:8.2} ms  {:8.1} words/s\ndecode  {:8.2} ms  {:8.1} tok/s ({} tok)",
        t_enc * 1e3,
        n / t_enc,
        t_adv * 1e3,
        ADVANCE_WORDS as f64 / t_adv,
        t_dec * 1e3,
        out.len() as f64 / t_dec,
        out.len()
    );
    println!("e_w sum {:.6} |sum| {:.6}", sums.0, sums.1);
    let bytes: Vec<u8> = out.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
    println!("greedy: {:?}", String::from_utf8_lossy(&bytes));
}
