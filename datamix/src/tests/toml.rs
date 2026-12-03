use super::*;

#[test]
fn parses_tables_keys_and_types() {
    let doc = "\
# a comment\n\
[output]\n\
kind = \"sft\"\n\
seed = 1234\n\
holdout = 0.02\n\
shuffle = true\n\
\n\
[source.rust-std]\n\
ext = [\"rs\", \"md\"]\n\
weight = 2\n";
    let e = parse(doc, "t.toml").unwrap();
    assert_eq!(e.len(), 6);
    assert_eq!(e[0].table, vec!["output"]);
    assert_eq!(e[0].value, Value::Str("sft".into()));
    assert_eq!(e[1].value, Value::Int(1234));
    assert_eq!(e[2].value, Value::Float(0.02));
    assert_eq!(e[3].value, Value::Bool(true));
    assert_eq!(e[4].table, vec!["source", "rust-std"]);
    assert_eq!(
        e[4].value,
        Value::Array(vec![Value::Str("rs".into()), Value::Str("md".into())])
    );
    assert_eq!(e[4].line, 9, "the entry's own line, not its table's");
}

#[test]
fn a_hash_inside_a_string_is_not_a_comment() {
    let e = parse(
        "[filter]\nmust_contain = \"#![no_std]\" # real comment\n",
        "t",
    )
    .unwrap();
    assert_eq!(e[0].value, Value::Str("#![no_std]".into()));
}

#[test]
fn multi_line_strings_keep_their_newlines() {
    let doc = "[source.g]\nprompt = \"\"\"\nline one\nline two\n\"\"\"\n";
    let e = parse(doc, "t").unwrap();
    assert_eq!(e[0].value, Value::Str("line one\nline two\n".into()));
}

#[test]
fn literal_strings_do_not_unescape() {
    let e = parse("[source.g]\nsep = '\\n\\n'\n", "t").unwrap();
    assert_eq!(e[0].value, Value::Str("\\n\\n".into()));
    let e = parse("[source.g]\nsep = \"\\n\\n\"\n", "t").unwrap();
    assert_eq!(e[0].value, Value::Str("\n\n".into()));
}

/// The mixture files wrap long prompts with a trailing backslash; a broken
/// continuation would put stray newlines and indentation into the prompt.
#[test]
fn a_trailing_backslash_swallows_the_line_break() {
    let doc = "[source.g]\nprompt = \"\"\"\nask for {n} \\\n    examples\n\"\"\"\n";
    let e = parse(doc, "t").unwrap();
    assert_eq!(e[0].value, Value::Str("ask for {n} examples\n".into()));
}

/// A multi-byte character inside a string must survive: the parser steps
/// over bytes, and a naive step lands inside an em dash or an umlaut.
#[test]
fn multibyte_characters_survive_in_strings() {
    let e = parse(
        "[source.g]\nprompt = \"do not answer — write data für mich ✅\"\n",
        "t",
    )
    .unwrap();
    assert_eq!(
        e[0].value,
        Value::Str("do not answer — write data für mich ✅".into())
    );
    let doc = "[source.g]\nprompt = \"\"\"\nzwei — drei\nvier ü fünf\n\"\"\"\n";
    let e = parse(doc, "t").unwrap();
    assert_eq!(e[0].value, Value::Str("zwei — drei\nvier ü fünf\n".into()));
}

#[test]
fn an_unquoted_string_says_so() {
    let err = parse("[output]\npath = data/mix/out.txt\n", "t")
        .err()
        .unwrap();
    assert!(err.contains("must be quoted"), "{err}");
    assert!(err.starts_with("t:2:"), "{err}");
}

#[test]
fn arrays_may_span_lines() {
    let e = parse("[filter]\nlanguages = [\n  \"en\",\n  \"de\",\n]\n", "t").unwrap();
    assert_eq!(
        e[0].value,
        Value::Array(vec![Value::Str("en".into()), Value::Str("de".into())])
    );
}
