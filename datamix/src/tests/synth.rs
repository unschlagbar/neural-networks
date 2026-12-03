use super::*;

const SYN: &str = "\
list room = kitchen ; kitchen | living room ; living_room
list state = on ; true | off ; false

template
instruction = {turn|switch} {state.0} the {room.0} light
response = <tool>lamp.set(room=\"{room.1}\", on={state.1})</tool>
category = smart_home
";

#[test]
fn fields_of_one_entry_stay_bound_together() {
    let syn = parse(SYN, "t.syn").unwrap();
    assert_eq!(syn.combinations(), 4);
    let mut rng = Rng::new(1);
    for rec in syn.expand(0, &mut rng, "x") {
        let Record::Sft {
            instruction,
            response,
            category,
            ..
        } = rec
        else {
            panic!("synth must produce SFT records")
        };
        assert_eq!(category, "smart_home");
        // The spoken room and the identifier come from the same entry.
        let spoken_living = instruction.contains("living room");
        assert_eq!(spoken_living, response.contains("living_room"));
        assert_eq!(
            instruction.contains(" on the"),
            response.contains("on=true")
        );
        assert!(!instruction.contains('{') && !response.contains('{'));
    }
}

#[test]
fn full_expansion_covers_every_combination() {
    let syn = parse(SYN, "t.syn").unwrap();
    let mut rng = Rng::new(7);
    assert_eq!(syn.expand(0, &mut rng, "x").len(), 4);
}

#[test]
fn inline_choices_keep_their_spacing() {
    let syn = parse(
        "list n = 10\n\ntemplate\ninstruction = set it to {n.0}{%| percent}\nresponse = ok\n",
        "t.syn",
    )
    .unwrap();
    let mut rng = Rng::new(3);
    for rec in syn.expand(0, &mut rng, "x") {
        let Record::Sft { instruction, .. } = rec else {
            unreachable!()
        };
        assert!(
            instruction.ends_with("10%") || instruction.ends_with("10 percent"),
            "{instruction}"
        );
    }
}

#[test]
fn a_conversation_template_binds_one_entry_across_turns() {
    let syn = parse(
            "list room = kitchen ; kitchen | office ; office\n\n             template\n             user = turn on the {room.0} light\n             assistant = <tool>lamp.set(room=\"{room.1}\")</tool>\n             user = dimmer\n             assistant = <tool>lamp.brightness(room=\"{room.1}\")</tool>\n",
            "t.syn",
        )
        .unwrap();
    let mut rng = Rng::new(2);
    let recs = syn.expand(0, &mut rng, "x");
    assert_eq!(recs.len(), 2);
    for rec in recs {
        let Record::Chat { turns, .. } = rec else {
            panic!("user/assistant lines must make a conversation")
        };
        assert_eq!(turns.len(), 4);
        // The follow-up refers to the room the first turn named.
        let room = if turns[0].content.contains("kitchen") {
            "kitchen"
        } else {
            "office"
        };
        assert!(turns[3].content.contains(room), "{:?}", turns[3].content);
    }
}

#[test]
fn a_conversation_template_needs_an_assistant_turn() {
    let err = parse("template\nuser = hello\n", "t.syn").err().unwrap();
    assert!(err.contains("no assistant turn"), "{err}");
}

/// A list reference inside a paraphrase choice. Matching the FIRST `}`
/// instead of the closing one turns this into a list named
/// `i said {mixup` and leaks the raw template into the corpus.
#[test]
fn a_choice_may_contain_a_list_reference() {
    let syn = parse(
        "list app = Firefox ; firefox | Discord ; discord\n\
             \n\
             template\n\
             instruction = {i said {app.0}|no, {app.0}|that one}\n\
             response = <tool>app.launch(name=\"{app.1}\")</tool>\n",
        "t.syn",
    )
    .unwrap();
    let mut rng = Rng::new(7);
    for rec in syn.expand(40, &mut rng, "t") {
        let Record::Sft { instruction, .. } = rec else {
            panic!("expected single-turn records")
        };
        assert!(
            !instruction.contains('{') && !instruction.contains('|'),
            "template syntax survived rendering: {instruction:?}"
        );
        assert!(
            instruction.contains("Firefox")
                || instruction.contains("Discord")
                || instruction == "that one",
            "{instruction:?}"
        );
    }
}

/// The list is referenced ONLY from inside a choice, so `refs` has to see
/// through the choice or nothing binds it.
#[test]
fn a_list_used_only_inside_a_choice_is_still_bound() {
    let syn = parse(
        "list app = Firefox ; firefox\n\
             \n\
             template\n\
             instruction = open {{app.0}|it}\n\
             response = done\n",
        "t.syn",
    )
    .unwrap();
    let mut rng = Rng::new(3);
    for rec in syn.expand(20, &mut rng, "t") {
        let Record::Sft { instruction, .. } = rec else {
            panic!()
        };
        assert!(
            instruction == "open Firefox" || instruction == "open it",
            "{instruction:?}"
        );
    }
}

#[test]
fn unknown_list_is_an_error() {
    let err = parse("template\ninstruction = {nope}\nresponse = x\n", "t.syn")
        .err()
        .unwrap();
    assert!(err.contains("unknown list 'nope'"), "{err}");
}
