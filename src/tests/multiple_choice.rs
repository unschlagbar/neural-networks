use super::*;

#[test]
fn parses_items() {
    let tok = Utf8Tokenizer::new();
    let raw = r#"{"ctx": ["Question: a \"q\"?\nAnswer: ", "Question: a \"q\"?\nAnswer: "], "cont": ["yes.", "no, never."], "label": 1}"#;
    let (items, passages, skipped) = load(&tok, raw);
    assert_eq!((items.len(), passages.len(), skipped), (1, 2, 0));
    assert_eq!((items[0].label, items[0].lens.clone()), (1, vec![4, 10]));
}

/// Every task file on disk loads with few items dropped.
#[test]
fn task_files_load() {
    let tok = Utf8Tokenizer::new();
    for t in TASKS {
        let Ok(raw) = fs::read_to_string(format!("{MC_EVAL_DIR}/{t}.jsonl")) else {
            continue;
        };
        let (items, _, skipped) = load(&tok, &raw);
        println!("{t}: {} items, {skipped} skipped", items.len());
        assert!(skipped * 100 <= items.len(), "{t}: {skipped} skipped");
    }
}
