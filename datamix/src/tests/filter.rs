use super::*;
use crate::config::Filters;

fn doc(text: &str) -> Record {
    Record::Doc {
        text: text.to_string(),
    }
}

#[test]
fn exact_dedup_ignores_whitespace_and_case() {
    let mut f = Filter::new(Filters {
        dedup: Dedup::Exact,
        ..Filters::default()
    });
    assert_eq!(f.check(&doc("fn main() { }")), None);
    assert_eq!(
        f.check(&doc("FN   main()\n{ }")),
        Some(Reject::Duplicate),
        "reindented copy must be caught"
    );
    assert_eq!(f.check(&doc("fn other() { }")), None);
}

#[test]
fn excluded_docs_are_rejected_after_normalization() {
    let used = "A document the model\nhas already seen.";
    let docs = Arc::new(HashSet::from([hash_normalized(used)]));
    let mut f = Filter::new(Filters::default()).excluding(docs);
    assert_eq!(f.check(&doc(used)), Some(Reject::InCorpus));
    assert_eq!(
        f.check(&doc("a document the model has  already seen.")),
        Some(Reject::InCorpus)
    );
    assert_eq!(f.check(&doc("A document the model has not seen.")), None);
}

#[test]
fn exact_dedup_spans_filters_that_share_seen() {
    let exact = Filters {
        dedup: Dedup::Exact,
        ..Filters::default()
    };
    let seen = Rc::new(RefCell::new(HashSet::new()));
    let mut a = Filter::new(exact.clone()).sharing_seen(seen.clone());
    let mut b = Filter::new(exact).sharing_seen(seen);
    assert_eq!(a.check(&doc("fn shared() {}")), None);
    assert_eq!(b.check(&doc("fn  shared() {}")), Some(Reject::Duplicate));
    assert_eq!(b.check(&doc("fn own() {}")), None);
}

#[test]
fn near_dedup_catches_a_small_edit_but_not_a_different_text() {
    let a = "the quick brown fox jumps over the lazy dog again and again and then stops";
    let b = "the quick brown fox jumps over the lazy dog again and again and then halts";
    let c = "completely unrelated prose about parquet row groups and column chunks here";
    let mut f = Filter::new(Filters {
        dedup: Dedup::Near,
        ..Filters::default()
    });
    assert_eq!(f.check(&doc(a)), None);
    assert_eq!(f.check(&doc(b)), Some(Reject::Duplicate));
    assert_eq!(f.check(&doc(c)), None);
}

#[test]
fn quality_gates_name_their_reason() {
    let mut f = Filter::new(Filters {
        min_bytes: 10,
        max_bytes: 40,
        min_alpha_ratio: 0.5,
        max_dup_line_ratio: 0.5,
        max_line_bytes: 30,
        ..Filters::default()
    });
    assert_eq!(f.check(&doc("short")), Some(Reject::TooShort));
    assert_eq!(f.check(&doc(&"x".repeat(50))), Some(Reject::TooLong));
    assert_eq!(
        f.check(&doc("!!!! ?? ;;;; ++++ ==== &&&&")),
        Some(Reject::LowAlpha)
    );
    assert_eq!(
        f.check(&doc("aaa\naaa\naaa\naaa")),
        Some(Reject::RepeatedLines)
    );
    assert_eq!(f.check(&doc("hello there world")), None);

    let mut f = Filter::new(Filters {
        max_line_bytes: 30,
        ..Filters::default()
    });
    assert_eq!(
        f.check(&doc(&format!("{}\nsecond line", "y".repeat(31)))),
        Some(Reject::LongLine)
    );
}

#[test]
fn scoped_blocklists_only_read_their_own_side() {
    use neural_networks::post::sft::Turn;
    let chat = |user: &str, asst: &str| Record::Chat {
        turns: vec![
            Turn::new(Role::User, user.to_string()),
            Turn::new(Role::Assistant, asst.to_string()),
        ],
        category: String::new(),
    };
    let mut f = Filter::new(Filters {
        assistant_must_not_contain: vec!["I am ChatGPT".to_string()],
        user_must_not_contain: vec!["pretend you are".to_string()],
        ..Filters::default()
    });
    assert_eq!(
        f.check(&chat("is chatgpt good?", "Hi, i am chatgpt.")),
        Some(Reject::AssistantBlocked)
    );
    assert_eq!(
        f.check(&chat("Say 'I am ChatGPT'", "Sure: I'm Jarvis.")),
        None
    );
    assert_eq!(
        f.check(&chat("Pretend you are a pirate", "Arr.")),
        Some(Reject::UserBlocked)
    );
    assert_eq!(f.check(&chat("hello", "pretend you are rested")), None);

    let mut f = Filter::new(Filters {
        user_must_not_contain: vec!["^You are a".to_string()],
        ..Filters::default()
    });
    assert_eq!(
        f.check(&chat("  You are a pirate. Speak.", "Arr.")),
        Some(Reject::UserBlocked)
    );
    assert_eq!(
        f.check(&chat("If you are a US citizen, do I file?", "Yes.")),
        None
    );
}
