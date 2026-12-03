use super::*;

fn chat(turns: &[(Role, &str)]) -> Record {
    Record::Chat {
        turns: turns.iter().map(|(r, c)| Turn::new(*r, *c)).collect(),
        category: "code".into(),
    }
}

#[test]
fn a_rewrite_round_trips_and_keeps_the_category() {
    let rec = chat(&[
        (Role::User, "write it in Python"),
        (Role::Assistant, "```python\nprint(1)\n```"),
    ]);
    let reply = r#"{"messages":[{"role":"user","content":"write it in Rust"},
            {"role":"assistant","content":"```rust\nprintln!(\"1\");\n```"}]}"#;
    let out = rec.from_messages_json(reply).expect("readable rewrite");
    let Record::Chat { turns, category } = out else {
        panic!("shape changed")
    };
    assert_eq!(category, "code");
    assert_eq!(turns[0].content, "write it in Rust");
    assert!(turns[1].content.contains("println!"));
}

#[test]
fn a_relabelled_turn_is_refused() {
    let rec = chat(&[(Role::User, "q"), (Role::Assistant, "a")]);
    let swapped = r#"{"messages":[{"role":"assistant","content":"q"},
            {"role":"user","content":"a"}]}"#;
    assert!(rec.from_messages_json(swapped).is_none());
}

#[test]
fn a_dropped_turn_is_refused() {
    let rec = chat(&[(Role::User, "q"), (Role::Assistant, "a")]);
    let short = r#"{"messages":[{"role":"user","content":"q"}]}"#;
    assert!(rec.from_messages_json(short).is_none());
}

#[test]
fn a_dolly_record_travels_as_the_turns_it_stands_for() {
    let rec = Record::Sft {
        instruction: "ask".into(),
        context: "ctx".into(),
        response: "answer".into(),
        category: "dolly".into(),
    };
    let json = rec.to_messages_json().unwrap();
    assert!(json.contains("\"system\"") && json.contains("\"user\""));
    let back = rec
        .from_messages_json(&json)
        .expect("its own shape reads back");
    let Record::Sft {
        instruction,
        context,
        response,
        ..
    } = back
    else {
        panic!("shape changed")
    };
    assert_eq!(
        (instruction.as_str(), context.as_str(), response.as_str()),
        ("ask", "ctx", "answer")
    );
}
