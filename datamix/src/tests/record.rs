use super::*;

fn turn(role: Role, content: &str) -> Turn {
    Turn::new(role, content)
}

/// Trimming keeps whole exchanges from the front, so what survives is still
/// a conversation the model can be trained on.
#[test]
fn trimming_drops_trailing_exchanges_until_it_fits() {
    let long = "x".repeat(100);
    let mut rec = Record::Chat {
        turns: vec![
            turn(Role::User, &long),
            turn(Role::Assistant, &long),
            turn(Role::User, &long),
            turn(Role::Assistant, &long),
            turn(Role::User, &long),
        ],
        category: "c".into(),
    };
    assert!(rec.trim_to_fit(250, usize::MAX));
    let Record::Chat { turns, .. } = &rec else {
        unreachable!()
    };
    assert_eq!(turns.len(), 2, "one exchange fits in 250 tokens");
    assert_eq!(turns[0].role, Role::User);
    assert_eq!(turns[1].role, Role::Assistant);
    assert!(rec.tokens() <= 250);
}

#[test]
fn a_conversation_that_cannot_be_trimmed_into_shape_is_rejected() {
    let mut rec = Record::Chat {
        turns: vec![
            turn(Role::User, &"x".repeat(500)),
            turn(Role::Assistant, &"y".repeat(500)),
        ],
        category: "c".into(),
    };
    assert!(
        !rec.trim_to_fit(100, usize::MAX),
        "the first exchange alone is too long"
    );
}

#[test]
fn trimming_leaves_a_fitting_conversation_alone() {
    let mut rec = Record::Chat {
        turns: vec![turn(Role::User, "hi"), turn(Role::Assistant, "hello")],
        category: "c".into(),
    };
    let before = rec.clone();
    assert!(rec.trim_to_fit(1000, usize::MAX));
    let (Record::Chat { turns, .. }, Record::Chat { turns: b, .. }) = (&rec, &before) else {
        unreachable!()
    };
    assert_eq!(turns, b);
}

/// Words are counted with the model's own splitter, so a word cap trims the
/// same way a token cap does.
#[test]
fn trimming_also_respects_the_word_cap() {
    let long = "the quick brown fox jumps over the lazy dog ".repeat(20);
    let mut rec = Record::Chat {
        turns: vec![
            turn(Role::User, &long),
            turn(Role::Assistant, &long),
            turn(Role::User, &long),
            turn(Role::Assistant, &long),
        ],
        category: "c".into(),
    };
    let one_exchange = {
        let mut r = Record::Chat {
            turns: vec![turn(Role::User, &long), turn(Role::Assistant, &long)],
            category: "c".into(),
        };
        let w = r.words();
        r.trim_to_fit(usize::MAX, usize::MAX);
        w
    };
    assert!(rec.words() > one_exchange, "two exchanges must count more");
    assert!(rec.trim_to_fit(usize::MAX, one_exchange));
    let Record::Chat { turns, .. } = &rec else {
        unreachable!()
    };
    assert_eq!(turns.len(), 2);
    assert!(rec.words() <= one_exchange);
}

#[test]
fn a_conversation_survives_the_shard_round_trip() {
    let rec = Record::Chat {
        turns: vec![
            Turn::new(Role::System, "be terse"),
            Turn::new(Role::User, "turn on the {kitchen} light"),
            Turn::new(Role::Assistant, "<tool>lamp.set()</tool>\nOK."),
        ],
        category: "smart_home".into(),
    };
    let mut buf = Vec::new();
    rec.write_to(&mut buf).unwrap();
    let back = Record::read_from(&mut buf.as_slice()).unwrap();
    let (Record::Chat { turns, category }, Record::Chat { turns: t0, .. }) = (&back, &rec) else {
        panic!("shape changed across the round trip")
    };
    assert_eq!(category, "smart_home");
    assert_eq!(turns, t0);
}
