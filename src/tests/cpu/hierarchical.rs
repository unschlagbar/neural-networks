use super::*;
use crate::segment;
use crate::tokenizer_utf8::END_TOKEN;

fn cfg() -> ModelCfg {
    let tok = Utf8Tokenizer::new();
    ModelCfg {
        vocab: tok.vocab_size(),
        hc: 64,
        wh: 24,
        enc_blocks: 2,
        bb_blocks: 3,
        dec_blocks: 2,
        heads: 2,
        dqk: 4,
        w_token: tok.w_token() as usize,
        cap: 30.0,
    }
}

/// Every block kind in every stage, and a backbone sLSTM like s4/s5 have.
fn model() -> Hierarchical {
    let c = cfg();
    let mut layout = Layout::standard(&c);
    layout.backbone[1] = BlockKind::SLstm;
    let mut m = Hierarchical::with_layout(c, layout);
    // Gate weights start at zero; give them something to differentiate.
    for blk in m
        .encoder
        .iter_mut()
        .chain(&mut m.backbone)
        .chain(&mut m.decoder)
    {
        if let AnyBlock::M(b) = blk {
            b.cell.wi = Tensor::random(b.cell.wi.dims(), 0.3);
            b.cell.wf = Tensor::random(b.cell.wf.dims(), 0.3);
        }
    }
    m
}

fn window(text: &str) -> (Vec<usize>, Vec<Range<usize>>) {
    let tok = Utf8Tokenizer::new();
    let tokens = tok.to_tokens(text);
    window_of(&tokens)
}

fn window_of(tokens: &[u16]) -> (Vec<usize>, Vec<Range<usize>>) {
    let mut words = Vec::new();
    let mut start = 0;
    for e in segment::word_ends(tokens) {
        words.push(Range {
            start,
            end: e as usize,
        });
        start = e as usize;
    }
    (tokens.iter().map(|&t| t as usize).collect(), words)
}

fn zero_grads(m: &mut Hierarchical) {
    for g in m.grads_mut() {
        g.zero_();
    }
}

fn grads(m: &mut Hierarchical) -> Vec<f32> {
    let mut out = Vec::new();
    for g in m.grads_mut() {
        out.extend_from_slice(&g.data);
    }
    out
}

#[test]
fn memorizes_a_window() {
    let mut m = model();
    let (tokens, words) = window("let a = b(c); fn d() -> e { f }");
    let mut opt = AdamCfg::new(3e-3, 0.0);
    let first = m.eval_loss(&tokens, &words);
    for _ in 0..150 {
        m.forward_backward(&tokens, &words);
        opt.t += 1;
        m.step(&opt);
    }
    let last = m.eval_loss(&tokens, &words);
    assert!(
        last < first * 0.3,
        "decode loss did not fall enough: {first} -> {last}"
    );
}

/// The tied table's gradient, which comes from the encoder (run again in
/// backward) and from the decoder's char slots, against a finite difference
/// along it.
#[test]
fn tied_table_grad_matches_fd() {
    let mut m = model();
    let (tokens, words) = window("use std::io; let x = y.z(1, 22, 333);");
    zero_grads(&mut m);
    m.forward_backward(&tokens, &words);
    let g = m.table.dtable.data.clone();
    let norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1e-6);
    let eps = 1e-3;
    let shift = |m: &mut Hierarchical, s: f32| {
        for (w, &gi) in m.table.table.data.iter_mut().zip(&g) {
            *w += s * gi / norm;
        }
    };
    shift(&mut m, eps);
    let plus = m.eval_loss(&tokens, &words);
    shift(&mut m, -2.0 * eps);
    let minus = m.eval_loss(&tokens, &words);
    let fd = (plus - minus) / (2.0 * eps);
    assert!((fd - norm).abs() <= 0.3 * norm, "‖G‖ {norm} vs fd {fd}");
}

/// The backbone's output projection gets gradient only through the context
/// injected at each decoded word's first slot, so this checks the `d_o` routing.
#[test]
fn injected_context_grad_matches_fd() {
    let mut m = model();
    let (tokens, words) = window("use std::io; let x = y.z(1, 22, 333);");
    zero_grads(&mut m);
    m.forward_backward(&tokens, &words);
    let g = m.bb_back.dw.data.clone();
    let norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1e-6);
    let eps = 1e-3;
    let shift = |m: &mut Hierarchical, s: f32| {
        for (w, &gi) in m.bb_back.w.data.iter_mut().zip(&g) {
            *w += s * gi / norm;
        }
    };
    shift(&mut m, eps);
    let plus = m.eval_loss(&tokens, &words);
    shift(&mut m, -2.0 * eps);
    let minus = m.eval_loss(&tokens, &words);
    let fd = (plus - minus) / (2.0 * eps);
    assert!((fd - norm).abs() <= 0.3 * norm, "‖G‖ {norm} vs fd {fd}");
}

/// A fully masked window trains on nothing: zero loss, every gradient zero.
#[test]
fn full_mask_zeros_the_gradient() {
    let mut m = model();
    let (tokens, words) = window("fn main() { println!(\"hi\"); }");
    zero_grads(&mut m);
    let loss = m.forward_backward_masked(&tokens, &words, &vec![false; words.len() - 1]);
    assert_eq!(loss, 0.0);
    assert!(grads(&mut m).iter().all(|&g| g == 0.0));
}

/// Masking is additive and isolating: the full-window gradient is the sum of
/// the one-word-at-a-time gradients, each weighted by its share of the rows
/// (the loss is a mean over the scored rows).
#[test]
fn per_word_masks_sum_to_the_full_gradient() {
    let mut m = model();
    let (tokens, words) = window("let cat = sat(on, the).mat();");
    let dw = words.len() - 1;
    zero_grads(&mut m);
    m.forward_backward(&tokens, &words);
    let full = grads(&mut m);
    let total = m.last_rows() as f32;

    let mut summed = vec![0.0; full.len()];
    for w in 0..dw {
        let mut mask = vec![false; dw];
        mask[w] = true;
        zero_grads(&mut m);
        m.forward_backward_masked(&tokens, &words, &mask);
        let share = m.last_rows() as f32 / total;
        for (a, g) in summed.iter_mut().zip(grads(&mut m)) {
            *a += share * g;
        }
    }
    for (i, (&a, &b)) in full.iter().zip(&summed).enumerate() {
        assert!(
            (a - b).abs() <= 1e-4 * a.abs().max(1e-2),
            "grad {i}: full {a} vs summed {b}"
        );
    }
}

/// A packed document decodes exactly as it would in a window of its own: the
/// backbone restarts at its first word, which carries no loss.
#[test]
fn packed_document_decodes_like_its_own_window() {
    let tok = Utf8Tokenizer::new();
    let a = tok.to_tokens("let a = 1; let b = a;");
    let b = tok.to_tokens("fn main() { run(2); }");
    let mut packed = a.clone();
    packed.push(END_TOKEN);
    packed.extend_from_slice(&b);
    let (tokens, words) = window_of(&packed);
    let (own_tokens, own_words) = window_of(&b);
    let d = words.len() - own_words.len();
    assert_eq!(words[d].start, a.len() + 1, "document B starts at word {d}");

    let mut m = model();
    let own = m.eval_loss(&own_tokens, &own_words);
    // Only document B's decodes; the border mask removes the first of them.
    let mask: Vec<bool> = (0..words.len() - 1).map(|w| w + 1 > d).collect();
    m.set_doc_starts(&[d]);
    let got = m.run(&tokens, &words, Some(&mask), false);
    assert!(
        (got - own).abs() <= 1e-5 * own,
        "packed {got} vs own window {own}"
    );

    let leaked = m.run(&tokens, &words, Some(&mask), false);
    assert!(
        (leaked - own).abs() > 1e-4,
        "without the reset the document must see the one before"
    );
}

/// Save → load reproduces every parameter and the loss bit for bit (every dqk
/// is 4, so the 1/√dqk folded into k is exact).
#[test]
fn v2_round_trip_is_exact() {
    let path = std::env::temp_dir().join("cpu_hier_v2_round_trip");
    let path = path.to_str().unwrap();
    let mut m = model();
    m.step_count = 42;
    m.seen.add_pretrain(100, 20);
    m.progress
        .set(&crate::post::progress::SftProgress::fresh(7, 42));
    m.save(path).unwrap();
    let mut back = Hierarchical::load(path).unwrap();
    assert_eq!(back.step_count, 42);
    assert_eq!(back.seen, m.seen);
    assert_eq!(back.progress, m.progress);
    assert_eq!(back.layout, m.layout);
    let (tokens, words) = window("impl Foo for Bar { fn baz(&self) {} }");
    assert_eq!(
        m.eval_loss(&tokens, &words).to_bits(),
        back.eval_loss(&tokens, &words).to_bits()
    );
    back.save(&format!("{path}.2")).unwrap();
    assert_eq!(
        std::fs::read(path).unwrap(),
        std::fs::read(format!("{path}.2")).unwrap()
    );
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(format!("{path}.2"));
}

/// The CPU model's v2 file is the one the CPU inference path reads.
#[test]
fn infer_reads_what_the_trainer_writes() {
    let path = std::env::temp_dir().join("cpu_hier_v2_infer");
    let path = path.to_str().unwrap();
    model().save(path).unwrap();
    crate::infer::Hierarchical::load(path).unwrap();
    let _ = std::fs::remove_file(path);
}
