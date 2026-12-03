use super::*;

fn strip() -> Vec<String> {
    vec![
        "You're an AI assistant for text re-writing.".into(),
        "You are an AI assistant.".into(),
    ]
}

#[test]
fn the_instruction_survives_as_a_user_turn() {
    // The framing goes; the sentence that is the actual task does not.
    let mut r = Record::Chat {
        turns: vec![
            Turn::new(
                Role::System,
                "You're an AI assistant for text re-writing. Rewrite the input \
                     text to make it more professional.",
            ),
            Turn::new(Role::User, "Mark,\n\nwhere are we on this?"),
            Turn::new(Role::Assistant, "Dear Mark, ..."),
        ],
        category: "t".into(),
    };
    r.fold_system(&strip(), true);
    let Record::Chat { turns, .. } = &r else {
        panic!()
    };
    assert_eq!(turns.len(), 2);
    assert!(turns.iter().all(|t| t.role != Role::System));
    assert!(turns[0].content.starts_with("Rewrite the input text"));
    assert!(turns[0].content.contains("where are we on this?"));
}

#[test]
fn a_turn_that_is_only_boilerplate_disappears() {
    let mut r = Record::Chat {
        turns: vec![
            Turn::new(Role::System, "You are an AI assistant."),
            Turn::new(Role::User, "Translate this to Czech."),
            Turn::new(Role::Assistant, "Pravda je ..."),
        ],
        category: "t".into(),
    };
    r.fold_system(&strip(), true);
    let Record::Chat { turns, .. } = &r else {
        panic!()
    };
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].content, "Translate this to Czech.");
}

#[test]
fn a_record_without_a_system_turn_is_untouched() {
    let before = vec![
        Turn::new(Role::User, "hi"),
        Turn::new(Role::Assistant, "hello"),
    ];
    let mut r = Record::Chat {
        turns: before.clone(),
        category: "t".into(),
    };
    r.fold_system(&strip(), true);
    let Record::Chat { turns, .. } = &r else {
        panic!()
    };
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].content, before[0].content);
}

#[test]
fn a_dolly_context_folds_into_the_instruction() {
    let mut r = Record::Sft {
        instruction: "Summarize it.".into(),
        context: "You are an AI assistant. Be brief.".into(),
        response: "...".into(),
        category: "d".into(),
    };
    r.fold_system(&strip(), true);
    let Record::Sft {
        instruction,
        context,
        ..
    } = &r
    else {
        panic!()
    };
    assert!(context.is_empty());
    assert_eq!(instruction, "Be brief.\n\nSummarize it.");
}
