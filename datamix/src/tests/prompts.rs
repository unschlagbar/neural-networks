use super::*;

#[test]
fn sentences_split_at_ends_but_not_abbreviations() {
    assert_eq!(
        split("Turn on the lamp. Then open Firefox! Dr. Smith said e.g. this.\nnew line"),
        [
            "Turn on the lamp.",
            "Then open Firefox!",
            "Dr. Smith said e.g. this.",
            "new line"
        ]
    );
    assert_eq!(
        split("ok so. then what? idk"),
        ["ok so.", "then what?", "idk"]
    );
    assert_eq!(split("Version 3.5 is out."), ["Version 3.5 is out."]);
    assert_eq!(
        split("a bill for $87.40 \u{2014} how much?"),
        ["a bill for $87.40 - how much?"]
    );
}

#[test]
fn spoken_writes_out_numbers_and_shorthand() {
    assert_eq!(
        spoken("What's 6 times 14?").unwrap(),
        "what's six times fourteen"
    );
    assert_eq!(
        spoken("We split a bill for $87.40 three ways").unwrap(),
        "we split a bill for eighty seven dollars forty three ways"
    );
    assert_eq!(
        spoken("can u turn it off pls").unwrap(),
        "can you turn it off please"
    );
    assert_eq!(spoken("Open youtube.com").unwrap(), "open youtube dot com");
    assert_eq!(
        spoken("Plug in the USB stick.").unwrap(),
        "plug in the u s b stick"
    );
    assert_eq!(
        spoken("It's 20% off, 1,500 left").unwrap(),
        "it's twenty percent off one thousand five hundred left"
    );
    assert_eq!(
        spoken("the 21st at 5pm").unwrap(),
        "the twenty first at five p m"
    );
    assert_eq!(
        spoken("12 / 4 - 1").unwrap(),
        "twelve divided by four minus one"
    );
    assert_eq!(spoken("a well-known fact").unwrap(), "a well known fact");
    assert_eq!(
        spoken("spending upwards of $100 billion each year").unwrap(),
        "spending upwards of one hundred billion dollars each year"
    );
    assert_eq!(
        spoken("two TVs and a PC's fan").unwrap(),
        "two t vs and a p c's fan"
    );
}

#[test]
fn ambiguous_readings_are_refused() {
    assert_eq!(spoken("back in 1999 it was fine"), None);
    assert_eq!(spoken("meet at 3:30"), None);
    assert_eq!(spoken("NASA launched it"), None);
    assert_eq!(spoken("solar flares and CMEs"), None);
    assert_eq!(spoken("it weighs 5kg"), None);
    assert_eq!(spoken("the room is 6.5 by 4 m"), None);
}

#[test]
fn the_gate_reports_why() {
    let origins = || {
        RefCell::new(
            Origins::create(
                std::env::temp_dir().join(format!("prompts-test-{}", std::process::id())),
            )
            .unwrap(),
        )
    };
    let gate = Gate {
        min_words: 4,
        max_words: 100,
        long_words: 25,
        long_keep: 0.0,
        origins: origins(),
    };
    assert_eq!(gate.check("lights off"), Err(Reject::PromptLength));
    assert_eq!(
        gate.check("see https://x.org for more"),
        Err(Reject::PromptMarkup)
    );
    assert_eq!(
        gate.check("das ist schön, oder nicht").unwrap(),
        "das ist schön oder nicht"
    );
    assert_eq!(gate.check("a naïve plan for today"), Err(Reject::PromptCharset));
    assert_eq!(gate.check("add 1 2 3 4 and 5"), Err(Reject::PromptNumbers));
    assert_eq!(gate.check("turn the lamp on").unwrap(), "turn the lamp on");
    let long = "word ".repeat(30);
    assert_eq!(gate.check(&long), Err(Reject::PromptLong));
    let keep_all = Gate {
        long_keep: 1.0,
        origins: origins(),
        ..gate
    };
    assert!(keep_all.check(&long).is_ok());
}

#[test]
fn a_prompt_points_back_into_its_record() {
    let dir = std::env::temp_dir().join(format!("origins-{}", std::process::id()));
    let mut origins = Origins::create(dir.join("staged.jsonl")).unwrap();
    let rec = Record::Doc {
        text: "First one here. Second one there.".into(),
    };
    let sentences = sentences(&rec);
    for (i, s) in sentences.iter().enumerate() {
        origins.note(&rec, "web", i, s).unwrap();
    }
    let (doc, index) = origins.get("Second one there.").unwrap();
    assert_eq!(index, 1);
    assert_eq!(sentences[index], "Second one there.");
    let line = render("Second one there.", "web", Some((doc, index))).unwrap();
    assert!(line.contains(&format!("\"doc\": \"{doc:016x}\", \"index\": 1")));

    let out = dir.join("docs.jsonl");
    let used = HashSet::from([doc]);
    assert_eq!(origins.write_docs(out.to_str().unwrap(), &used).unwrap(), 1);
    let docs = std::fs::read_to_string(&out).unwrap();
    assert!(docs.contains("\"text\": \"First one here. Second one there.\""));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn keys_ignore_case_and_punctuation() {
    assert_eq!(key("Turn on the lamp."), key("turn on  the lamp"));
    assert_ne!(key("turn on the lamp"), key("turn on the lamps"));
}

#[test]
fn json_strings_reads_every_value() {
    let line = r#"{"messages": [{"role": "user", "content": "say \"hi\" now"}], "category": "x"}"#;
    let v = json_strings(line);
    assert!(v.contains(&"say \"hi\" now".to_string()));
    assert!(v.contains(&"x".to_string()));
}

#[test]
fn german_sentences_are_spoken_with_umlauts() {
    assert!(is_german("Mach bitte das Licht an."));
    assert!(is_german("Schöne Grüße"));
    assert!(!is_german("Turn on the lamp in the kitchen."));
    assert!(!is_german("Der Spiegel reported on the new law yesterday evening."));
    assert!(in_language("Mach das Licht an", "de") && !in_language("Mach das Licht an", "en"));
    assert!(in_language("Turn the light on", "") && in_language("Turn the light on", "en"));
    assert_eq!(
        german_spoken("Die Straße ist heute ziemlich voll, oder?").unwrap(),
        "die strasse ist heute ziemlich voll oder"
    );
    assert_eq!(german_spoken("Ein gut-gemeinter Rat").unwrap(), "ein gut gemeinter rat");
    assert_eq!(german_spoken("Ich habe 3 Äpfel."), None);
    assert_eq!(german_spoken("Das läuft im ZDF."), None);
    let line = render("Schöne Grüße aus dem Garten", "de", None).unwrap();
    assert!(line.contains("\"spoken\": \"schöne grüsse aus dem garten\""), "{line}");
}
