use super::*;
use crate::tokenizer_utf8::TOOL_OPEN_TOKEN;

#[test]
fn parses_escapes_and_unicode() {
    let line =
        r#"{"instruction": "a’b", "context": "", "response": "line1\nline2", "category": "x"}"#;
    let QaRecord {
        instruction: instr,
        context: ctx,
        response: resp,
    } = QaRecord::parse(line).unwrap();
    assert_eq!(instr, "a\u{2019}b");
    assert_eq!(ctx, "");
    assert_eq!(resp, "line1\nline2");
}

#[test]
fn parses_surrogate_pair() {
    // U+1F600 encodes as the surrogate pair D83D DE00.
    let line = r#"{"instruction": "hi 😀", "response": "ok"}"#;
    let QaRecord {
        instruction: instr,
        response: resp,
        ..
    } = QaRecord::parse(line).unwrap();
    assert_eq!(instr, "hi \u{1F600}");
    assert_eq!(resp, "ok");
}

/// The mask is 0 across the prompt and 1 across the response, and the first
/// response word is exactly the one that starts right after `<SEP>`.
#[test]
fn mask_covers_only_the_response() {
    let tok = Utf8Tokenizer::new();
    let ex = QaRecord::new("what is 2+2?", "", "four").example(&tok).unwrap();

    // Reconstruct where the response begins.
    let sep_pos = ex
        .tokens
        .iter()
        .position(|&t| t == SEP_TOKEN)
        .expect("SEP present");
    for (w, &on) in ex.words.iter().zip(&ex.loss) {
        let expect = w.start > sep_pos; // words after the SEP word
        assert_eq!(on, expect, "word {w:?} mask mismatch");
    }
    // Response side has at least one loss word, prompt side has none-after.
    assert!(ex.loss.iter().any(|&b| b));
    // The very last word (the <END> word) carries loss.
    assert!(*ex.loss.last().unwrap());
}

/// `response_extent` counts exactly the loss-carrying words and their
/// tokens — the prompt side and the never-decoded word 0 stay out.
#[test]
fn response_extent_counts_only_loss_words() {
    let tok = Utf8Tokenizer::new();
    let ex = QaRecord::new("what is 2+2?", "", "four").example(&tok).unwrap();
    let (chars, words) = ex.response_extent();

    let expect_words = ex.loss.iter().skip(1).filter(|&&b| b).count();
    let expect_chars: usize = ex
        .words
        .iter()
        .zip(&ex.loss)
        .skip(1)
        .filter(|&(_, &on)| on)
        .map(|(w, _)| w.end - w.start)
        .sum();
    assert_eq!((chars, words), (expect_chars, expect_words));
    assert!(words > 0 && chars > 0, "response must be counted");
    assert!(
        chars < ex.tokens.len(),
        "the prompt must not be counted as response"
    );
}

/// A record with context inserts the `<CONTEXT>` marker and still masks only
/// the response.
#[test]
fn context_section_is_prompt_side() {
    let tok = Utf8Tokenizer::new();
    let ex = QaRecord::new("summarize", "a long passage here", "short").example(&tok).unwrap();
    assert!(ex.tokens.contains(&CONTEXT_TOKEN));
    assert!(ex.tokens.contains(&SEP_TOKEN));
    // Everything up to and including <SEP> is prompt (no loss).
    let sep_pos = ex.tokens.iter().position(|&t| t == SEP_TOKEN).unwrap();
    for (w, &on) in ex.words.iter().zip(&ex.loss) {
        if w.end <= sep_pos + 1 {
            assert!(!on, "prompt word {w:?} must not carry loss");
        }
    }
}

#[test]
fn empty_response_is_skipped() {
    let tok = Utf8Tokenizer::new();
    assert!(QaRecord::new("hello", "", "   ").example(&tok).is_none());
    assert!(QaRecord::new("", "", "hi").example(&tok).is_none());
}

#[test]
fn parses_a_messages_array() {
    let line = r#"{"messages": [{"role": "user", "content": "turn on the {kitchen} light"},
            {"role": "assistant", "content": "<tool>lamp.set(room=\"kitchen\")</tool>"}],
            "category": "smart_home"}"#;
    let turns = Turn::parse_messages(line).unwrap();
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].role, Role::User);
    // Braces and escaped quotes inside a message must not end the object.
    assert_eq!(turns[0].content, "turn on the {kitchen} light");
    assert_eq!(turns[1].content, "<tool>lamp.set(room=\"kitchen\")</tool>");
    assert!(Turn::parse_messages(r#"{"instruction": "x", "response": "y"}"#).is_none());
}

/// A `no_loss` range inside an assistant turn splits it: the masked text is
/// written, read and never trained, the rest of the same answer is.
#[test]
fn a_masked_range_splits_one_answer() {
    let tok = Utf8Tokenizer::new();
    let answer = "wrong guess. actually four.";
    let cut = answer.find("actually").unwrap();
    let turns = vec![
        Turn::new(Role::User, "what is 2+2?"),
        Turn::new(Role::Assistant, answer).with_mask(vec![(0, cut)]),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();

    // The answer is present in full — masking removes gradient, not text.
    assert!(tok.to_text_markup(&ex.tokens).contains(answer));

    let text = |w: &Range<usize>| tok.to_text_markup(&ex.tokens[w.start..w.end]);
    let trained: String = ex
        .words
        .iter()
        .zip(&ex.loss)
        .filter(|&(_, &on)| on)
        .map(|(w, _)| text(w))
        .collect();
    assert!(trained.contains("actually"), "{trained:?}");
    assert!(!trained.contains("wrong"), "{trained:?}");
    // <END> closes an answer the model IS trained to produce.
    assert!(*ex.loss.last().unwrap());
}

/// Masking every part of an answer leaves nothing to learn from, so the
/// turn behaves exactly like `assistant_context`.
#[test]
fn a_fully_masked_answer_trains_nothing() {
    let tok = Utf8Tokenizer::new();
    let answer = "an answer";
    let masked = vec![
        Turn::new(Role::User, "q"),
        Turn::new(Role::Assistant, answer).with_mask(vec![(0, answer.len())]),
    ];
    assert!(Chat::new(&masked).example(&tok).is_none());

    // ... and it is still written: the same tokens as the context role.
    let ctx = vec![
        Turn::new(Role::User, "q"),
        Turn::new(Role::AssistantContext, answer),
        Turn::new(Role::User, "again"),
        Turn::new(Role::Assistant, "ok"),
    ];
    let mut with_mask = ctx.clone();
    with_mask[1].role = Role::Assistant;
    with_mask[1].no_loss = vec![(0, answer.len())];
    let a = Chat::new(&ctx).example(&tok).unwrap();
    let b = Chat::new(&with_mask).example(&tok).unwrap();
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.loss, b.loss);
}

/// Ranges are normalized, not trusted: out of order, overlapping, past the
/// end, or inside a multi-byte character, the token stream is unchanged and
/// the mask still covers what it names.
#[test]
fn ranges_are_normalized() {
    let text = "  äöü one two three  ";
    let turn = Turn::new(Role::Assistant, text).with_mask(vec![(9, 12), (5, 10), (100, 200)]);
    let pieces = turn.pieces();
    let joined: String = pieces.iter().map(|&(p, _)| p).collect();
    assert_eq!(joined, text.trim());
    assert!(pieces.iter().all(|&(p, _)| !p.is_empty()));
    let masked: String = pieces
        .iter()
        .filter(|&&(_, keep)| !keep)
        .map(|&(p, _)| p)
        .collect();
    assert!(masked.contains("one"), "{masked:?}");
}

#[test]
fn parses_a_no_loss_mask() {
    let line = r#"{"messages": [{"role": "assistant", "content": "a b",
            "no_loss": [[0, 2], [5, 9]]}]}"#;
    let turns = Turn::parse_messages(line).unwrap();
    assert_eq!(turns[0].no_loss, vec![(0, 2), (5, 9)]);
    // A turn without the key is trained whole.
    let plain = r#"{"messages": [{"role": "user", "content": "a"}]}"#;
    assert!(Turn::parse_messages(plain).unwrap()[0].no_loss.is_empty());
}

/// Every assistant turn carries loss, every user turn does not — the whole
/// point of multi-turn masking.
#[test]
fn each_assistant_turn_is_masked_in() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "first question"),
        Turn::new(Role::Assistant, "first answer"),
        Turn::new(Role::User, "second question"),
        Turn::new(Role::Assistant, "second answer"),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();

    // Two <END>s, two <SEP>s: two complete exchanges in one window.
    assert_eq!(ex.tokens.iter().filter(|&&t| t == END_TOKEN).count(), 2);
    assert_eq!(ex.tokens.iter().filter(|&&t| t == SEP_TOKEN).count(), 2);

    let text_of = |r: &Range<usize>| tok.to_text(&ex.tokens[r.start..r.end]);
    for (w, &keep) in ex.words.iter().zip(&ex.loss) {
        let t = text_of(w);
        if t.contains("question") {
            assert!(!keep, "prompt word {t:?} must not carry loss");
        }
        if t.contains("answer") {
            assert!(keep, "response word {t:?} must carry loss");
        }
    }
    // Both answers are counted, not just the last one.
    let (_, loss_words) = ex.response_extent();
    assert_eq!(loss_words, 6, "2 words per answer plus one <END> each");
}

/// The whole point of a tool result: the model is trained to write the
/// reply that follows it, and never to write the result itself.
#[test]
fn a_tool_result_is_prompt_side() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "turn on the light"),
        Turn::new(Role::Assistant, "<tool>lamp.set(on=true)</tool>"),
        Turn::new(Role::Tool, "already_on"),
        Turn::new(Role::Assistant, "It's already on."),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();
    let text = tok.to_text_markup(&ex.tokens);
    assert!(text.contains("<result>already_on</result>"), "{text:?}");
    // The wrappers are one token each, not their spelling in bytes.
    assert_eq!(
        ex.tokens
            .iter()
            .filter(|&&t| t == RESULT_OPEN_TOKEN)
            .count(),
        1
    );
    assert_eq!(
        ex.tokens.iter().filter(|&&t| t == TOOL_OPEN_TOKEN).count(),
        1
    );

    // Two prompts (the user turn and the result), two scored replies.
    assert_eq!(ex.tokens.iter().filter(|&&t| t == SEP_TOKEN).count(), 2);
    assert_eq!(ex.tokens.iter().filter(|&&t| t == END_TOKEN).count(), 2);

    for (w, &keep) in ex.words.iter().zip(&ex.loss) {
        let t = tok.to_text(&ex.tokens[w.start..w.end]);
        assert!(
            !keep || !t.contains("already_on"),
            "the result must not be scored"
        );
    }
    // The call and the reply after the result both carry loss.
    let scored: String = ex
        .words
        .iter()
        .zip(&ex.loss)
        .filter(|&(_, &k)| k)
        .map(|(w, _)| tok.to_text(&ex.tokens[w.start..w.end]))
        .collect();
    assert!(scored.contains("lamp.set(on=true)"), "{scored:?}");
    assert!(scored.contains("It's already on."), "{scored:?}");
}

/// The point of a masked assistant turn: the mistake is in the context the
/// backbone reads, and in none of the gradient.
#[test]
fn a_context_assistant_turn_carries_no_loss() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "turn the light on"),
        Turn::new(Role::AssistantContext, "<tool>lamp.set(on=false)</tool>"),
        Turn::new(Role::Tool, "already_off"),
        Turn::new(Role::Assistant, "<tool>lamp.set(on=true)</tool>"),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();
    let text = tok.to_text(&ex.tokens);

    // The mistake is present, and laid out like any assistant turn.
    assert!(text.contains("lamp.set(on=false)"), "{text:?}");
    assert_eq!(ex.tokens.iter().filter(|&&t| t == END_TOKEN).count(), 2);

    let scored: String = ex
        .words
        .iter()
        .zip(&ex.loss)
        .filter(|&(_, &k)| k)
        .map(|(w, _)| tok.to_text(&ex.tokens[w.start..w.end]))
        .collect();
    assert!(
        !scored.contains("on=false"),
        "the mistake must not be trained on: {scored:?}"
    );
    assert!(scored.contains("lamp.set(on=true)"), "{scored:?}");
}

/// A conversation whose only assistant turns are masked has nothing to
/// learn from, however long it is.
#[test]
fn a_conversation_of_only_context_turns_is_rejected() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "hello"),
        Turn::new(Role::AssistantContext, "wrong"),
    ];
    assert!(Chat::new(&turns).example(&tok).is_none());
}

/// A result with no call in front of it is not something the model can read.
#[test]
fn a_tool_result_without_a_call_is_dropped() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "hello"),
        Turn::new(Role::Tool, "ok"),
        Turn::new(Role::Assistant, "hi"),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();
    assert!(!tok.to_text_markup(&ex.tokens).contains("<result>"));
}

#[test]
fn a_system_message_takes_the_context_slot_and_carries_no_loss() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::System, "you are terse"),
        Turn::new(Role::User, "hi"),
        Turn::new(Role::Assistant, "hello"),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();
    assert_eq!(ex.tokens.iter().filter(|&&t| t == CONTEXT_TOKEN).count(), 1);
    let text = tok.to_text(&ex.tokens);
    assert!(text.contains("you are terse"), "{text}");
    for (w, &keep) in ex.words.iter().zip(&ex.loss) {
        if tok.to_text(&ex.tokens[w.start..w.end]).contains("terse") {
            assert!(!keep, "the system prompt must not carry loss");
        }
    }
}

#[test]
fn a_dangling_user_turn_is_dropped() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![
        Turn::new(Role::User, "answered"),
        Turn::new(Role::Assistant, "yes"),
        Turn::new(Role::User, "unanswered"),
    ];
    let ex = Chat::new(&turns).example(&tok).unwrap();
    let text = tok.to_text(&ex.tokens);
    assert!(!text.contains("unanswered"), "{text}");
    assert!(text.ends_with(&tok.to_text(&[END_TOKEN])) || ex.tokens.last() == Some(&END_TOKEN));
}

#[test]
fn an_assistant_only_conversation_is_rejected() {
    let tok = Utf8Tokenizer::new();
    let turns = vec![Turn::new(Role::Assistant, "unprompted")];
    assert!(Chat::new(&turns).example(&tok).is_none());
}
