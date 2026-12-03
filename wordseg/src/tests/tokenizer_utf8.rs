use super::*;

#[test]
fn roundtrip_ascii_and_multibyte() {
    let tok = Utf8Tokenizer::new();
    assert!(tok.roundtrip_check("fn main() { println!(\"hi\"); }\n"));
    assert!(tok.roundtrip_check("Größe — äöü ß 日本語 🦀"));
}

#[test]
fn specials_sit_above_the_byte_range() {
    let tok = Utf8Tokenizer::new();
    assert_eq!(tok.vocab_size(), 256 + SPECIAL_TOKENS.len());
    assert_eq!(tok.w_token(), 256);
    assert_eq!(tok.end_token(), 257);
    // No encoded text can collide with a special token.
    assert!(tok.to_tokens("Größe 🦀 日本語").iter().all(|&t| t < 256));
    assert_eq!(tok.display(W_TOKEN), "<W>");
}

#[test]
fn markup_markers_are_single_tokens() {
    let tok = Utf8Tokenizer::new();
    let text = "<think>the lamp</think><tool>lamp.set(on=true)</tool>";
    let tokens = tok.to_tokens_markup(text);
    assert_eq!(tokens.iter().filter(|&&t| t == THINK_OPEN_TOKEN).count(), 1);
    assert_eq!(tokens.iter().filter(|&&t| t == TOOL_CLOSE_TOKEN).count(), 1);
    assert!(!tok.to_text(&tokens).contains("<tool>"));
    assert_eq!(tok.to_text_markup(&tokens), text);
}

#[test]
fn markup_encoding_leaves_plain_text_alone() {
    let tok = Utf8Tokenizer::new();
    for s in ["a < b && c > d", "Vec<String>", "</notatool>", "日本語 🦀"] {
        assert_eq!(tok.to_tokens_markup(s), tok.to_tokens(s));
    }
}

#[test]
fn multibyte_chars_span_several_tokens() {
    let tok = Utf8Tokenizer::new();
    let tokens = tok.to_tokens("ä");
    assert_eq!(tokens, vec![0xC3, 0xA4]);
    assert_eq!(tok.to_text(&tokens), "ä");
}
