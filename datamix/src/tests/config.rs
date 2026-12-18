use super::*;

#[test]
fn row_conditions_parse_and_admit() {
    let keep = RowCond::parse("category=math|coding").unwrap();
    assert!(keep.admits("math") && !keep.admits("role-playing"));
    let drop = RowCond::parse("quality != poor | very poor").unwrap();
    assert_eq!(drop.column, "quality");
    assert!(!drop.admits("very poor") && drop.admits("good"));
    assert_eq!(RowCond::parse("no equals sign"), None);
    assert_eq!(RowCond::parse("=x"), None);
}

const MIX: &str = r#"
[output]
kind = "text"
path = "out.txt"
tokens = "12M"

[filter]
min_bytes = 100
dedup = "near"

[source.a]
kind = "dir"
path = "data/a"
ext = ["rs", "md"]
weight = 2

[source.b]
kind = "synth"
path = "b.syn"
min_bytes = 5
"#;

#[test]
fn parses_tables_and_inherits_filters() {
    let m = parse(MIX, "mix.toml").unwrap();
    assert_eq!(m.output.kind, OutKind::Text);
    assert_eq!(m.output.tokens, 12_000_000);
    assert_eq!(m.sources.len(), 2);
    assert_eq!(m.sources[0].ext, vec!["rs", "md"]);
    assert_eq!(m.sources[0].weight, 2.0);
    // inherited from [filter]
    assert_eq!(m.sources[0].filters.min_bytes, 100);
    assert_eq!(m.sources[0].filters.dedup, Dedup::Near);
    // overridden per source, without losing the other inherited keys
    assert_eq!(m.sources[1].filters.min_bytes, 5);
    assert_eq!(m.sources[1].filters.dedup, Dedup::Near);
}

#[test]
fn unknown_key_is_an_error() {
    let err = parse("[output]\nkind = \"text\"\nkidn = \"sft\"\n", "mix.toml")
        .err()
        .unwrap();
    assert!(err.contains("unknown key 'kidn'"), "{err}");
    assert!(err.starts_with("mix.toml:3:"), "{err}");
}

#[test]
fn unknown_table_is_an_error() {
    let err = parse("[filtre]\nmin_bytes = 1\n", "mix.toml")
        .err()
        .unwrap();
    assert!(err.contains("unknown table [filtre]"), "{err}");
}

/// The whole point of the type check: a wrong-typed value must not be
/// silently coerced into something plausible.
#[test]
fn a_wrong_type_names_the_key_and_what_it_wanted() {
    let err = parse("[output]\nshuffle = 3\n", "mix.toml").err().unwrap();
    assert!(
        err.contains("'shuffle'") && err.contains("true or false"),
        "{err}"
    );
    let err = parse(
        "[source.a]\nkind = \"dir\"\npath = \"x\"\nweight = \"heavy\"\n",
        "mix.toml",
    )
    .err()
    .unwrap();
    assert!(
        err.contains("'weight'") && err.contains("a number"),
        "{err}"
    );
}

#[test]
fn llm_table_and_judge_inherit() {
    let m = parse(
        r#"
[llm]
endpoint = "http://127.0.0.1:9000/v1"
model = "qwen"
temperature = 1.2

[filter]
judge = "keep the good ones"

[source.g]
kind = "llm"
prompt = "write {n} examples"
count = 5
"#,
        "mix.toml",
    )
    .unwrap();
    assert_eq!(m.llm.endpoint, "http://127.0.0.1:9000/v1");
    assert_eq!(m.llm.model, "qwen");
    assert_eq!(m.llm.temperature, 1.2);
    // defaults survive alongside the overrides
    assert_eq!(m.llm.retries, Llm::default().retries);
    assert_eq!(m.sources[0].kind, SourceKind::Llm);
    assert_eq!(m.sources[0].filters.judge, "keep the good ones");
    assert_eq!(m.sources[0].filters.judge_expect, "yes");
}

#[test]
fn an_llm_source_needs_a_prompt_but_no_path() {
    let err = parse("[source.g]\nkind = \"llm\"\ncount = 5\n", "mix.toml")
        .err()
        .unwrap();
    assert!(err.contains("has no prompt"), "{err}");
    assert!(parse("[source.g]\nkind = \"llm\"\nprompt = \"go\"\n", "mix.toml").is_ok());
}

/// The shipped mixtures must parse, and their wrapped prompts must come out
/// as flowing text — a broken line continuation would feed the model stray
/// newlines and indentation.
#[test]
fn the_shipped_mixtures_parse() {
    for (name, text, joined) in [
        (
            "pretrain_v4_q1.toml",
            include_str!("../../../mixes/pretrain_v4_q1.toml"),
            true,
        ),
        (
            "assistant_sft.toml",
            include_str!("../../../mixes/assistant_sft.toml"),
            true,
        ),
        (
            "assistant_llm.toml",
            include_str!("../../../mixes/assistant_llm.toml"),
            true,
        ),
        (
            "assistant_qa.toml",
            include_str!("../../../mixes/assistant_qa.toml"),
            true,
        ),
        ("tools.toml", include_str!("../../../mixes/tools.toml"), false),
        (
            "rustified.toml",
            include_str!("../../../mixes/rustified.toml"),
            false,
        ),
    ] {
        let m = parse(text, name).unwrap_or_else(|e| panic!("{e}"));
        assert!(!m.sources.is_empty(), "{name} has no sources");
        for src in &m.sources {
            if src.kind != SourceKind::Llm {
                continue;
            }
            assert!(
                src.prompt.contains("{n}"),
                "{}: prompt lost {{n}}",
                src.name
            );
            assert!(
                !src.system.is_empty(),
                "{}: a generator with no system prompt invents its own format",
                src.name
            );
            if !joined {
                continue;
            }
            assert!(
                !src.prompt.contains("  "),
                "{}: wrapped prompt kept its indentation: {:?}",
                src.name,
                src.prompt
            );
            assert!(
                !src.system.contains('\n') || src.system.lines().count() <= 2,
                "{}: system prompt did not join: {:?}",
                src.name,
                src.system
            );
        }
    }
}

#[test]
fn sizes_take_suffixes() {
    assert_eq!(parse_size("4096"), Some(4096));
    assert_eq!(parse_size("64k"), Some(64_000));
    assert_eq!(parse_size("2M"), Some(2_000_000));
    assert_eq!(parse_size("unlimited"), Some(usize::MAX));
    assert_eq!(parse_size("lots"), None);
}
