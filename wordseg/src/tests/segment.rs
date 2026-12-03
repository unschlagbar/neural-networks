use super::*;
use crate::tokenizer_utf8::Utf8Tokenizer;

/// Segment `text` and render the words back as strings.
fn words(text: &str) -> Vec<String> {
    let tok = Utf8Tokenizer::new();
    let seq = tok.to_tokens(text);
    let mut out = Vec::new();
    let mut start = 0;
    for e in word_ends(&seq) {
        out.push(tok.to_text(&seq[start..e as usize]));
        start = e as usize;
    }
    out
}

/// Every word is whole UTF-8, within the cap, does not start with a
/// combining character, and the words tile the input.
fn assert_clean(text: &str) {
    let w = words(text);
    assert_eq!(w.concat(), text);
    for word in &w {
        assert!(!word.contains('\u{FFFD}'), "{word:?} in {w:?}");
        assert!(word.len() <= MAX_WORD_BYTES, "{word:?} in {w:?}");
        assert!(
            !word.chars().next().is_some_and(is_extend),
            "{word:?} in {w:?}"
        );
    }
}

#[test]
fn words_tile_the_input_exactly() {
    let src = "fn main() {\n    let x: Vec<u8> = vec![1, 2];\n}\n";
    assert_eq!(words(src).concat(), src);
}

#[test]
fn identifiers_paths_and_operators_stay_whole() {
    assert_eq!(
        words("foo::bar(x) -> u32"),
        ["foo", "::", "bar", "(", "x", ") ", "-> ", "u32"]
    );
}

#[test]
fn whitespace_closes_the_word_it_follows() {
    assert_eq!(
        words("fn f() {\n    let y = 1;\n}"),
        [
            "fn ", "f", "(", ") ", "{\n    ", "let ", "y ", "= ", "1", ";\n", "}"
        ]
    );
}

/// Unicode spaces attach like ASCII ones instead of standing alone.
#[test]
fn unicode_spaces_are_whitespace() {
    assert_eq!(words("a\u{a0}b"), ["a\u{a0}", "b"]);
    assert_eq!(words("10\u{202f}%"), ["10\u{202f}", "%"]);
    assert_eq!(words("x\u{3000}y"), ["x\u{3000}", "y"]);
    assert_eq!(words("\u{a0}\u{a0}a"), ["\u{a0}\u{a0}", "a"]);
}

/// Digits come out in pairs — a number is where byte-level spelling carries
/// the meaning, and two digits per backbone step keeps magnitude legible
/// without spending a step per digit. Pairing runs from the left, so an odd
/// count leaves the lone digit last.
#[test]
fn digits_segment_into_pairs() {
    assert_eq!(words("128"), ["12", "8"]);
    assert_eq!(words("1234"), ["12", "34"]);
    assert_eq!(words("7"), ["7"]);
    assert_eq!(words("1000000"), ["10", "00", "00", "0"]);
    assert_eq!(words("x = 42;"), ["x ", "= ", "42", ";"]);
}

/// The digit/letter cut is one-directional: a letter AFTER digits closes the
/// word, so a hex prefix or a type suffix comes out whole; up to three digits
/// after letters stay inside the name they belong to.
#[test]
fn letters_after_digits_split_but_not_the_reverse() {
    assert_eq!(words("0xFF"), ["0", "xFF"]);
    assert_eq!(words("1u32"), ["1", "u32"]);
    assert_eq!(words("1_000u32"), ["1", "_000", "u32"]);
    assert_eq!(words("3.14"), ["3", ".", "14"]);
    assert_eq!(words("0..=9"), ["0", "..=", "9"]);
    assert_eq!(words("Vec2"), ["Vec2"]);
    assert_eq!(words("u32"), ["u32"]);
    assert_eq!(words("i128"), ["i128"]);
    assert_eq!(words("sha256"), ["sha256"]);
    assert_eq!(words("year2023"), ["year", "20", "23"]);
}

/// camelCase splits where snake_case would put its underscore.
#[test]
fn camel_case_splits_at_capitals() {
    assert_eq!(words("HashMap"), ["Hash", "Map"]);
    assert_eq!(words("getElementById"), ["get", "Element", "By", "Id"]);
    assert_eq!(words("XMLHttpRequest"), ["XML", "Http", "Request"]);
    assert_eq!(words("IOError"), ["IO", "Error"]);
    assert_eq!(words("McDonald's"), ["Mc", "Donald's"]);
    // Plural acronyms and hex literals are not camelCase.
    assert_eq!(words("IDs and APIs"), ["IDs ", "and ", "APIs"]);
    assert_eq!(words("0xaFF"), ["0", "xaFF"]);
    assert_eq!(words("HTTP"), ["HTTP"]);
    assert_eq!(
        words("xLSTM and mLSTMs"),
        ["x", "LSTM ", "and ", "m", "LSTMs"]
    );
    assert_eq!(words("HTTPServer"), ["HTTP", "Server"]);
    assert_eq!(
        words("CamelCaseIdentifierName"),
        ["Camel", "Case", "Identifier", "Name"]
    );
    assert_eq!(
        words("ChunkedWordDataSet"),
        ["Chunked", "Word", "Data", "Set"]
    );
    // base64 is a blob, chopped at the cap rather than at every capital.
    assert_eq!(
        words("SGVsbG8gV29ybGQhIFRoaXMgaXM="),
        ["SGVsbG8gV29ybGQh", "IFRoaXMgaXM", "="]
    );
}

/// A hash is one word chopped at the cap, not a digit/letter shred.
#[test]
fn hex_blobs_stay_whole() {
    assert_eq!(
        words("3f786850e387550fdab836ed7e6dc881de23001b"),
        ["3f786850e387550f", "dab836ed7e6dc881", "de23001b"]
    );
    assert_eq!(words("0x9E3779B97F4A7C15"), ["0x", "9E3779B97F4A7C15"]);
    // Words and plain numbers are not hex blobs.
    assert_eq!(words("deadbeef"), ["deadbeef"]);
    assert_eq!(words("1000000f"), ["10", "00", "00", "0", "f"]);
}

#[test]
fn underscore_cuts_the_word() {
    assert_eq!(
        words("build_hierarchical_model"),
        ["build_", "hierarchical_", "model"]
    );
    assert_eq!(words("MAX_LEN"), ["MAX_", "LEN"]);
    assert_eq!(words("foo__bar"), ["foo__", "bar"]);
    assert_eq!(words("_private"), ["_private"]);
    assert_eq!(words("x_ = 1"), ["x_ ", "= ", "1"]);
    assert_eq!(words("let x_y = 1;"), ["let ", "x_", "y ", "= ", "1", ";"]);
}

#[test]
fn lifetimes_differ_from_char_literals() {
    assert_eq!(words("&'a str"), ["&", "'a ", "str"]);
    assert_eq!(words("'a'"), ["'", "a", "'"]);
}

/// English contractions and possessives stay one word — an apostrophe that
/// FOLLOWS letters is absorbed, so prose isn't shredded into `can` + `'t`.
/// Lifetimes (apostrophe FIRST) are unaffected, checked above.
#[test]
fn contractions_stay_whole() {
    assert_eq!(words("can't"), ["can't"]);
    assert_eq!(words("they've"), ["they've"]);
    assert_eq!(words("o'clock"), ["o'clock"]);
    assert_eq!(words("rock'n'roll"), ["rock'n'roll"]);
    assert_eq!(words("it's fine"), ["it's ", "fine"]);
}

/// The apostrophe look-alikes segment exactly like `'`. Only the byte cap
/// can differ, since they are longer than one byte.
#[test]
fn apostrophe_look_alikes_segment_like_ascii() {
    let text = "it’s ‘hi’ and ‘tis, users’ data, ʼokina, rock’n’roll, &‘a str, ‘a’ x";
    let curly: Vec<String> = words(text)
        .iter()
        .map(|w| w.replace(['’', '‘', 'ʼ'], "'"))
        .collect();
    assert_eq!(curly, words(&text.replace(['’', '‘', 'ʼ'], "'")));
}

#[test]
fn multibyte_chars_stay_inside_one_word() {
    assert_eq!(words("\"Größe\""), ["\"", "Größe", "\""]);
    assert_eq!(words("日本語"), ["日本語"]);
}

/// Combining characters stay with their base; emoji sequences and flags
/// are one word.
#[test]
fn combining_characters_stay_with_their_base() {
    assert_eq!(words("cafe\u{301} x"), ["cafe\u{301} ", "x"]);
    assert_eq!(words("क्या है"), ["क्या ", "है"]);
    assert_eq!(words("👨\u{200d}👩 ok"), ["👨\u{200d}👩 ", "ok"]);
    assert_eq!(words("Donau\u{ad}dampf"), ["Donau\u{ad}dampf"]);
    assert_eq!(words("a\u{200b}b"), ["a\u{200b}b"]);
    assert_eq!(words("👍🏽!"), ["👍🏽", "!"]);
    assert_eq!(words("❤\u{fe0f} x"), ["❤\u{fe0f} ", "x"]);
    assert_eq!(words("🇩🇪🇫🇷"), ["🇩🇪", "🇫🇷"]);
    assert_eq!(words("1\u{fe0f}\u{20e3}"), ["1\u{fe0f}\u{20e3}"]);
}

/// The cap never cuts inside a character or between a mark and its base.
#[test]
fn cap_cuts_on_character_boundaries() {
    assert_clean("中文没有空格的句子很长很长很长。");
    assert_clean("ภาษาไทยไม่มีช่องว่างเลยแม้แต่นิดเดียว");
    assert_clean("हिन्दीभाषाहिन्दीभाषाहिन्दीभाषा");
    assert_clean("Donaudampfschifffahrtsgesellschaftskapitän");
    assert_clean("достопримечательность");
    assert_clean(&"a\u{301}".repeat(20));
}

/// A divider rule is one word, not one word per byte. Operators are unaffected:
/// the run rule needs three or more of the same byte.
#[test]
fn punctuation_runs_are_one_word() {
    assert_eq!(words("--------"), ["--------"]);
    assert_eq!(words("===="), ["===="]);
    assert_eq!(words("****"), ["****"]);
    assert_eq!(words("###"), ["###"]);
    assert_eq!(words("// ------- x"), ["// ", "------- ", "x"]);
    // Two of a kind is still an operator, and mixed runs stay split.
    assert_eq!(words("a..=b"), ["a", "..=", "b"]);
    assert_eq!(words("x::y"), ["x", "::", "y"]);
    assert_eq!(words("/// doc"), ["/// ", "doc"]);
    assert_eq!(words("a // c"), ["a ", "// ", "c"]);
    assert_eq!(words("0..9"), ["0", "..", "9"]);
    assert_eq!(words("x <<= 2"), ["x ", "<<= ", "2"]);
    assert_eq!(words("#![allow]"), ["#![", "allow", "]"]);
    // A rule longer than the cap still splits, and still tiles exactly.
    let rule = "-".repeat(80);
    assert!(words(&rule).iter().all(|w| w.len() <= MAX_WORD_BYTES));
    assert_eq!(words(&rule).concat(), rule);
}

/// A hyphen between identifier bytes closes the word it follows, the way a
/// trailing space does — so a compound splits into its parts instead of
/// spending a whole backbone step on a lone `-`. Arithmetic and operator
/// minus are unaffected.
#[test]
fn hyphen_sticks_to_the_word_before_it() {
    assert_eq!(words("cross-entropy"), ["cross-", "entropy"]);
    assert_eq!(words("well-known word"), ["well-", "known ", "word"]);
    assert_eq!(words("a-b-c"), ["a-", "b-", "c"]);
    // No identifier byte before the `-` → it stays its own word.
    assert_eq!(words("a - b"), ["a ", "- ", "b"]);
    assert_eq!(words("-5"), ["-", "5"]);
    assert_eq!(words("x -= 1"), ["x ", "-= ", "1"]);
    assert_eq!(words("-> u32"), ["-> ", "u32"]);
    // A trailing hyphen has no identifier after it, so it stands alone.
    assert_eq!(words("wait- x"), ["wait", "- ", "x"]);
}

/// Non-ASCII *punctuation* segments like its ASCII twin instead of gluing
/// onto the neighbouring word — but stays one word per character, not one
/// per UTF-8 byte.
#[test]
fn typographic_punctuation_splits_like_ascii() {
    assert_eq!(words("“hi”"), ["“", "hi", "”"]);
    assert_eq!(words("\"hi\""), ["\"", "hi", "\""]);
    assert_eq!(words("a — b"), ["a ", "— ", "b"]);
    assert_eq!(words("wait…"), ["wait", "…"]);
    // Accented letters are alphanumeric, so they still bind into the word.
    assert_eq!(words("café “x”"), ["café ", "“", "x", "”"]);
}

#[test]
fn no_word_exceeds_the_cap() {
    let long = "x".repeat(MAX_WORD_BYTES * 3 + 5);
    let text = format!("let {long} = 1;");
    assert!(words(&text).iter().all(|w| w.len() <= MAX_WORD_BYTES));
    assert_eq!(words(&text).concat(), text);
}

#[test]
fn prefix_splits_off_the_partial_word() {
    let tok = Utf8Tokenizer::new();
    let seq = tok.to_tokens("fn ma");
    let (complete, tail) = split_prefix(&seq);
    assert_eq!(complete.len(), 1);
    assert_eq!(tok.to_text(complete[0]), "fn ");
    assert_eq!(tok.to_text(tail), "ma");
}
