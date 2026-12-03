// Supervised fine-tuning (SFT) dataset for instruction / Q-A post-training.

use std::{
    fs::File,
    io::{BufRead, BufReader},
    range::Range,
};

use crate::{
    segment,
    tokenizer_utf8::{
        CONTEXT_TOKEN, END_TOKEN, RESULT_CLOSE_TOKEN, RESULT_OPEN_TOKEN, SEP_TOKEN, Utf8Tokenizer,
    },
};

/// Wrapper a tool result is rendered in, as it appears in text form.
pub const RESULT_OPEN: &str = "<result>";
pub const RESULT_CLOSE: &str = "</result>";

/// One formatted SFT example: the token sequence, its word ranges, and a
/// per-word mask (`true` = counted in the loss).
pub struct SftExample {
    pub tokens: Vec<u16>,
    pub words: Vec<Range<usize>>,
    /// One flag per word, parallel to `words`: whether that word's decode is
    /// counted in the loss. `words[0]` is never decoded (it is the encode-only
    /// prefix), so its flag is unused; masking begins at the response.
    pub loss: Vec<bool>,
    /// The user turns heard instead of read: each turn's take id and the
    /// token range its spoken words were written to.
    pub heard: Vec<(String, Range<usize>)>,
}

impl SftExample {
    /// `(chars, words)` of the response — the part the loss is computed on.
    /// Word 0 is the encode-only prefix and never decodes, so it is excluded
    /// whatever its flag says.
    pub fn response_extent(&self) -> (usize, usize) {
        self.words
            .iter()
            .zip(&self.loss)
            .skip(1)
            .filter(|&(_, &keep)| keep)
            .fold((0, 0), |(chars, words), (r, _)| {
                (chars + (r.end - r.start), words + 1)
            })
    }
}

/// Assemble the token sequence for one record and mark the first response token.
/// Returns `(tokens, response_start)` where `response_start` is the token index
/// of the first response token (right after `<SEP>`).
fn build_tokens(
    tok: &Utf8Tokenizer,
    instruction: &str,
    context: &str,
    response: &str,
) -> (Vec<u16>, usize) {
    let mut tokens = tok.to_tokens_markup(instruction.trim());
    if !context.trim().is_empty() {
        tokens.push(CONTEXT_TOKEN);
        tokens.extend(tok.to_tokens_markup(context.trim()));
    }
    tokens.push(SEP_TOKEN);
    let response_start = tokens.len();
    tokens.extend(tok.to_tokens_markup(response.trim()));
    tokens.push(END_TOKEN);
    (tokens, response_start)
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub role: Role,
    pub content: String,
    /// Byte ranges of `content` that carry no loss: the model reads them and is
    /// never trained to write them. Empty — the usual case — means the whole
    /// turn is trained. This is `Role::AssistantContext` at sub-turn
    /// resolution, and it is what lets one answer hold a wrong tool call and
    /// its correction while only the correction is learned.
    pub no_loss: Vec<(usize, usize)>,
    /// The take a user turn was spoken as (`<session>/<id>` in the SFT speech
    /// set). Where the take is not given to the loader the turn is read as
    /// its `content`.
    pub audio: Option<String>,
    /// The turn is meant to be heard: `scripts/speak_corpus.py` renders and
    /// aligns a take for it and sets `audio`. Until then it is read.
    pub speak: bool,
}

impl Turn {
    pub fn new(role: Role, content: impl Into<String>) -> Turn {
        Turn {
            role,
            content: content.into(),
            no_loss: Vec::new(),
            audio: None,
            speak: false,
        }
    }

    /// The same turn with part of its content excluded from the loss.
    pub fn with_mask(mut self, no_loss: Vec<(usize, usize)>) -> Turn {
        self.no_loss = no_loss;
        self
    }
}

/// Cut `content` into consecutive `(piece, carries_loss)` runs at the borders
/// of `no_loss`. The pieces are cut from the *trimmed* text — what the template
/// actually writes — so leading whitespace shifts every offset; borders that
/// land inside a multi-byte character are pushed out to its edge, and
/// overlapping ranges are merged. With no mask this is one piece, the whole
/// turn, which is the path every ordinary record takes.
fn mask_pieces<'a>(content: &'a str, no_loss: &[(usize, usize)]) -> Vec<(&'a str, bool)> {
    let text = content.trim();
    if no_loss.is_empty() || text.is_empty() {
        return vec![(text, true)];
    }
    let off = content.len() - content.trim_start().len();
    let mut ranges: Vec<(usize, usize)> = no_loss
        .iter()
        .map(|&(s, e)| {
            (
                floor_boundary(text, s.saturating_sub(off).min(text.len())),
                ceil_boundary(text, e.saturating_sub(off).min(text.len())),
            )
        })
        .filter(|&(s, e)| e > s)
        .collect();
    ranges.sort_unstable();

    let mut pieces = Vec::new();
    let mut at = 0usize;
    for (s, e) in ranges {
        let s = s.max(at);
        if e <= s {
            continue;
        }
        if s > at {
            pieces.push((&text[at..s], true));
        }
        pieces.push((&text[s..e], false));
        at = e;
    }
    if at < text.len() {
        pieces.push((&text[at..], true));
    }
    pieces
}

fn floor_boundary(text: &str, mut i: usize) -> usize {
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_boundary(text: &str, mut i: usize) -> usize {
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// What a tool call returned. Prompt-side: the model reads it, the reply
    /// after it is what carries loss.
    Tool,
    /// An assistant turn the model must READ but never learn to produce. It is
    /// laid out exactly like an assistant turn, `<END>` included, and carries no
    /// loss span — which is what lets a conversation contain a mistake the model
    /// then recovers from, without also teaching it to make that mistake.
    AssistantContext,
}

impl Role {
    /// Map a corpus's role string onto a role. `None` for anything the chat
    /// template has no place for (a tool call, say).
    pub fn parse(s: &str) -> Option<Role> {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" | "developer" => Some(Role::System),
            "user" | "human" => Some(Role::User),
            "assistant" | "gpt" | "bot" => Some(Role::Assistant),
            "tool" | "function" | "observation" => Some(Role::Tool),
            "assistant_context" | "assistant_noloss" => Some(Role::AssistantContext),
            _ => None,
        }
    }
}

/// Pull a `messages` array out of one JSONL line. Returns `None` when the line
/// has no such key — that is how [`load_jsonl`] tells a conversation from a
/// dolly record without a second pass.
pub fn parse_messages(line: &str) -> Option<Vec<Turn>> {
    let at = key_position(line, "messages")?;
    let rest = &line[at..];
    let open = rest.find('[')?;
    let mut turns = Vec::new();
    for obj in json_objects(&rest[open + 1..]) {
        let (Some(role), Some(content)) = (
            json_string_field(obj, "role").and_then(|r| Role::parse(&r)),
            json_string_field(obj, "content"),
        ) else {
            continue;
        };
        turns.push(Turn {
            role,
            content,
            no_loss: json_pairs(obj, "no_loss"),
            audio: json_string_field(obj, "audio"),
            speak: json_bool_field(obj, "speak"),
        });
    }
    (!turns.is_empty()).then_some(turns)
}

/// Decode a `"key": [[a, b], [c, d]]` array of integer pairs. The values are
/// read as a flat run of integers and paired up, so the nesting itself carries
/// no meaning — an odd trailing number is dropped. Missing key, or anything but
/// an array of numbers, gives an empty mask, which reads as "train the whole
/// turn".
fn json_pairs(obj: &str, key: &str) -> Vec<(usize, usize)> {
    let Some(at) = key_position(obj, key) else {
        return Vec::new();
    };
    let rest = obj[at..].trim_start();
    if !rest.starts_with('[') {
        return Vec::new();
    }
    let mut depth = 0usize;
    let mut end = rest.len();
    for (i, b) in rest.bytes().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    end = i;
                    break;
                }
            }
            _ => {}
        }
    }
    let nums: Vec<usize> = rest[..end]
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();
    nums.as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .collect()
}

/// The `{...}` objects of an array body, as slices. Brace depth is tracked
/// outside strings only, so a brace inside a message body cannot end an object.
fn json_objects(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            match b {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    out.push(&body[start..=i]);
                }
            }
            b']' if depth == 0 => break,
            _ => {}
        }
    }
    out
}

/// The words a take was heard as, by take id: what a heard user turn is
/// written as in place of its content. `None` reads the turn.
pub type HeardTokens<'a> = &'a dyn Fn(&str) -> Option<Vec<u16>>;

/// Assemble the token sequence for a conversation, plus the token spans that
/// carry loss (one per assistant turn, its trailing `<END>` included) and the
/// token ranges of the user turns `heard` writes.
fn build_conversation(
    tok: &Utf8Tokenizer,
    turns: &[Turn],
    keep_open: bool,
    heard: HeardTokens,
) -> (Vec<u16>, Vec<(usize, usize)>, Vec<(String, Range<usize>)>) {
    let mut tokens: Vec<u16> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut heard_at: Vec<(String, Range<usize>)> = Vec::new();
    let mut system = String::new();
    let mut open_prompt = false;

    for turn in turns {
        let content = turn.content.trim();
        match turn.role {
            Role::System => {
                if !content.is_empty() {
                    system = content.to_string();
                }
            }
            Role::User => {
                if content.is_empty() {
                    continue;
                }
                let spoken = turn.audio.as_ref().and_then(|id| Some((id, heard(id)?)));
                if let Some((id, spoken)) = spoken {
                    let start = tokens.len();
                    tokens.extend(spoken);
                    heard_at.push((id.clone(), (start..tokens.len()).into()));
                } else {
                    tokens.extend(tok.to_tokens_markup(content));
                }
                if !system.is_empty() {
                    tokens.push(CONTEXT_TOKEN);
                    tokens.extend(tok.to_tokens_markup(&system));
                    system.clear();
                }
                tokens.push(SEP_TOKEN);
                open_prompt = true;
            }
            Role::Tool => {
                if content.is_empty() || open_prompt {
                    continue;
                }
                tokens.push(RESULT_OPEN_TOKEN);
                tokens.extend(tok.to_tokens_markup(content));
                tokens.push(RESULT_CLOSE_TOKEN);
                tokens.push(SEP_TOKEN);
                open_prompt = true;
            }
            Role::Assistant | Role::AssistantContext => {
                if content.is_empty() || !open_prompt {
                    continue;
                }
                let mut turn_spans = Vec::new();
                for (piece, keep) in mask_pieces(&turn.content, &turn.no_loss) {
                    let start = tokens.len();
                    tokens.extend(tok.to_tokens_markup(piece));
                    if keep && tokens.len() > start && turn.role == Role::Assistant {
                        turn_spans.push((start, tokens.len()));
                    }
                }
                tokens.push(END_TOKEN);
                if !turn_spans.is_empty() {
                    turn_spans.push((tokens.len() - 1, tokens.len()));
                    spans.append(&mut turn_spans);
                }
                open_prompt = false;
            }
        }
    }

    if open_prompt && !keep_open {
        let cut = spans.last().map(|&(_, e)| e).unwrap_or(0);
        tokens.truncate(cut);
        heard_at.retain(|(_, r)| r.end <= cut);
    }
    (tokens, spans, heard_at)
}

/// Build one example from a conversation of any length, or `None` if no
/// assistant turn survives.
pub fn build_example_turns(tok: &Utf8Tokenizer, turns: &[Turn]) -> Option<SftExample> {
    build_example_heard(tok, turns, &|_| None)
}

/// [`build_example_turns`] with the user turns `heard` has a take for written
/// as that take's words.
pub fn build_example_heard(tok: &Utf8Tokenizer, turns: &[Turn], heard: HeardTokens) -> Option<SftExample> {
    let (tokens, spans, heard) = build_conversation(tok, turns, false, heard);
    if spans.is_empty() {
        return None;
    }
    let (words, loss) = segment_with_spans(&tokens, &spans);
    if words.len() < 2 || !loss.iter().any(|&b| b) {
        return None;
    }
    Some(SftExample {
        tokens,
        words,
        loss,
        heard,
    })
}

/// Format an inference prompt: `{instruction}[<CONTEXT>{context}]<SEP>`, with
/// the trailing `<SEP>` that cues the model to start the response. This is the
/// prompt side of [`build_tokens`] with no response — feed it to
/// [`Hierarchical::sample_chat`](crate::infer::Hierarchical::sample_chat).
pub fn format_prompt(tok: &Utf8Tokenizer, instruction: &str, context: &str) -> Vec<u16> {
    let mut tokens = tok.to_tokens_markup(instruction.trim());
    if !context.trim().is_empty() {
        tokens.push(CONTEXT_TOKEN);
        tokens.extend(tok.to_tokens_markup(context.trim()));
    }
    tokens.push(SEP_TOKEN);
    tokens
}

/// Format a conversation for inference: every completed exchange followed by
/// the pending user turn and its `<SEP>`, which is what cues the model to
/// answer. The multi-turn twin of [`format_prompt`] — feed it to
/// [`Hierarchical::sample_chat`](crate::infer::Hierarchical::sample_chat)
pub fn format_chat_prompt(tok: &Utf8Tokenizer, turns: &[Turn]) -> Vec<u16> {
    build_conversation(tok, turns, true, &|_| None).0
}

/// Segment `tokens` into words and build the loss mask: a word is a response
/// word iff it starts at or after `response_start`. `<SEP>` itself is a prompt
/// word (mask 0) — the model predicts the response FROM the separator, it does
/// not predict the separator as a response token.
fn segment_with_mask(tokens: &[u16], response_start: usize) -> (Vec<Range<usize>>, Vec<bool>) {
    segment_with_spans(tokens, &[(response_start, tokens.len())])
}

/// Segment `tokens` into words and mark every word that begins inside one of
/// the loss `spans`. Words tile the sequence and a special token is always its
/// own word, so a span border is always a word border.
fn segment_with_spans(tokens: &[u16], spans: &[(usize, usize)]) -> (Vec<Range<usize>>, Vec<bool>) {
    let ends = segment::word_ends(tokens);
    let mut words = Vec::with_capacity(ends.len());
    let mut loss = Vec::with_capacity(ends.len());
    let mut start = 0;
    for &e in &ends {
        let end = e as usize;
        words.push(Range { start, end });
        loss.push(spans.iter().any(|&(s, t)| start >= s && start < t));
        start = end;
    }
    (words, loss)
}

/// Build one SFT example from a record, or `None` if it is too short to train on
/// (needs at least one prompt word and one response word).
pub fn build_example(
    tok: &Utf8Tokenizer,
    instruction: &str,
    context: &str,
    response: &str,
) -> Option<SftExample> {
    if instruction.trim().is_empty() || response.trim().is_empty() {
        return None;
    }
    let (tokens, response_start) = build_tokens(tok, instruction, context, response);
    let (words, loss) = segment_with_mask(&tokens, response_start);

    if words.len() < 2 || !loss.iter().any(|&b| b) {
        return None;
    }
    Some(SftExample {
        tokens,
        words,
        loss,
        heard: Vec::new(),
    })
}

/// Load and format every record of an SFT JSONL file into examples. Records
/// that fail to parse or are too short are skipped; records over
/// `config::SFT_MAX_WORDS` words or `max_tokens` tokens are dropped — the
/// per-example cache holds one slot per token and one rollout per word, so a
/// single outsized record sets the memory cost of the whole run. Both are
/// counted separately.
pub fn load_jsonl(
    tok: &Utf8Tokenizer,
    path: &str,
    max_tokens: usize,
) -> std::io::Result<Vec<SftExample>> {
    load_jsonl_heard(tok, path, max_tokens, &|_| None)
}

/// [`load_jsonl`] with the user turns `heard` has a take for written as that
/// take's words.
pub fn load_jsonl_heard(
    tok: &Utf8Tokenizer,
    path: &str,
    max_tokens: usize,
    heard: HeardTokens,
) -> std::io::Result<Vec<SftExample>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut examples = Vec::new();
    let mut skipped = 0;
    let mut too_long = 0;
    let mut multi = 0;
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let built = match parse_messages(&line) {
            Some(turns) => {
                multi +=
                    usize::from(turns.iter().filter(|t| t.role == Role::Assistant).count() > 1);
                build_example_heard(tok, &turns, heard)
            }
            None => match parse_record(&line) {
                Some((instruction, context, response)) => {
                    build_example(tok, &instruction, &context, &response)
                }
                None => {
                    skipped += 1;
                    continue;
                }
            },
        };
        match built {
            Some(ex)
                if ex.tokens.len() <= max_tokens
                    && ex.words.len() <= crate::config::SFT_MAX_WORDS =>
            {
                examples.push(ex)
            }
            Some(_) => too_long += 1,
            None => skipped += 1,
        }
    }

    println!(
        "SFT: loaded {} examples from '{path}' ({multi} multi-turn, {skipped} skipped, \
         {too_long} over {max_words} words / {max_tokens} tokens dropped)",
        examples.len(),
        max_words = crate::config::SFT_MAX_WORDS,
    );
    Ok(examples)
}

/// Pull the `instruction`, `context` and `response` string fields out of one
/// JSONL line. Missing `context` decodes as empty (dolly always has the key,
/// often with an empty value). Returns `None` if `instruction` or `response` is
/// absent or the line is not a JSON object.
fn parse_record(line: &str) -> Option<(String, String, String)> {
    let instruction = json_string_field(line, "instruction")?;
    let response = json_string_field(line, "response")?;
    let context = json_string_field(line, "context").unwrap_or_default();
    Some((instruction, context, response))
}

/// Find `"key"` in `line` and decode the JSON string value that follows its
/// colon. Dependency-free (no serde): the corpus is flat objects with string
/// values, so a scan for the key plus a JSON-string decode is enough. Returns
/// `None` if the key is missing or its value is not a string.
fn key_position(line: &str, key: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let needle = format!("\"{key}\"");
    let mut from = 0;
    loop {
        let rel = line[from..].find(&needle)?;
        let mut i = from + rel + needle.len();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b':' {
            return Some(i + 1);
        }
        from = from + rel + needle.len();
    }
}

/// `true` only for a literal `"key": true`; anything else, absent included,
/// is `false`.
fn json_bool_field(obj: &str, key: &str) -> bool {
    key_position(obj, key).is_some_and(|at| obj[at..].trim_start().starts_with("true"))
}

pub(crate) fn json_string_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let bytes = line.as_bytes();
    let mut from = 0;
    loop {
        let rel = line[from..].find(&needle)?;
        let mut i = from + rel + needle.len();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b':' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'"' {
                return decode_json_string(bytes, i);
            }
            return None; // value is not a string
        }
        from = from + rel + needle.len();
    }
}

/// `"key": ["a", "b", …]` decoded; `None` if absent or any element is not a string.
pub(crate) fn json_string_array(line: &str, key: &str) -> Option<Vec<String>> {
    let bytes = line.as_bytes();
    let mut i = key_position(line, key)?;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;
    let mut out = Vec::new();
    loop {
        skip_ws(&mut i);
        match bytes.get(i)? {
            b']' => return Some(out),
            b',' => i += 1,
            b'"' => {
                out.push(decode_json_string(bytes, i)?);
                i += 1;
                while bytes.get(i)? != &b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            _ => return None,
        }
    }
}

/// `"key": <unsigned integer>`.
pub(crate) fn json_u64_field(line: &str, key: &str) -> Option<u64> {
    let rest = line[key_position(line, key)?..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Decode a JSON string starting at the opening quote at `start`. Handles the
/// standard escapes (`\" \\ \/ \n \r \t \b \f` and `\uXXXX`, including
/// surrogate pairs). Returns the decoded string, or `None` if unterminated.
fn decode_json_string(bytes: &[u8], start: usize) -> Option<String> {
    debug_assert_eq!(bytes[start], b'"');
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(out),
            b'\\' => {
                i += 1;
                let c = *bytes.get(i)?;
                match c {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        let cp = decode_hex4(bytes, i + 1)?;
                        i += 4;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if bytes.get(i + 1) == Some(&b'\\') && bytes.get(i + 2) == Some(&b'u') {
                                let lo = decode_hex4(bytes, i + 3)?;
                                i += 6;
                                let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                out.push(char::from_u32(c)?);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return None,
                }
                i += 1;
            }
            _ => {
                // A raw UTF-8 byte run: copy until the next quote or backslash.
                let s = i;
                while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
                    i += 1;
                }
                out.push_str(std::str::from_utf8(&bytes[s..i]).ok()?);
            }
        }
    }
    None // unterminated string
}

/// Decode four hex digits at `at` into a code-point value.
fn decode_hex4(bytes: &[u8], at: usize) -> Option<u32> {
    let mut v = 0;
    for k in 0..4 {
        let d = (*bytes.get(at + k)? as char).to_digit(16)?;
        v = v * 16 + d;
    }
    Some(v)
}

#[cfg(test)]
#[path = "tests/sft.rs"]
mod tests;
