// Supervised fine-tuning (SFT) dataset for instruction / Q-A post-training.

use std::{
    fs::File,
    io::{BufRead, BufReader},
    range::Range,
};

use crate::{
    post::json::Json,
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

    /// `tokens` segmented into words, every word that begins inside one of the
    /// loss `spans` marked. `None` without a prompt word and a loss word. Words
    /// tile the sequence and a special token is always its own word, so a span
    /// border is always a word border.
    fn segmented(
        tokens: Vec<u16>,
        spans: &[(usize, usize)],
        heard: Vec<(String, Range<usize>)>,
    ) -> Option<Self> {
        if spans.is_empty() {
            return None;
        }
        let ends = segment::word_ends(&tokens);
        let mut words = Vec::with_capacity(ends.len());
        let mut loss = Vec::with_capacity(ends.len());
        let mut start = 0;
        for &e in &ends {
            let end = e as usize;
            words.push(Range { start, end });
            loss.push(spans.iter().any(|&(s, t)| start >= s && start < t));
            start = end;
        }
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

    /// Cut the content into consecutive `(piece, carries_loss)` runs at the borders
    /// of `no_loss`. The pieces are cut from the *trimmed* text — what the template
    /// actually writes — so leading whitespace shifts every offset; borders that
    /// land inside a multi-byte character are pushed out to its edge, and
    /// overlapping ranges are merged. With no mask this is one piece, the whole
    /// turn, which is the path every ordinary record takes.
    pub(crate) fn pieces(&self) -> Vec<(&str, bool)> {
        let (content, no_loss) = (self.content.as_str(), &self.no_loss);
        let text = content.trim();
        if no_loss.is_empty() || text.is_empty() {
            return vec![(text, true)];
        }
        let off = content.len() - content.trim_start().len();
        let floor = |mut i: usize| {
            while i > 0 && !text.is_char_boundary(i) {
                i -= 1;
            }
            i
        };
        let ceil = |mut i: usize| {
            while i < text.len() && !text.is_char_boundary(i) {
                i += 1;
            }
            i
        };
        let mut ranges: Vec<(usize, usize)> = no_loss
            .iter()
            .map(|&(s, e)| {
                (
                    floor(s.saturating_sub(off).min(text.len())),
                    ceil(e.saturating_sub(off).min(text.len())),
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

    /// Pull a `messages` array out of one JSONL line. Returns `None` when the line
    /// has no such key — that is how [`SftFile::load`] tells a conversation from a
    /// dolly record without a second pass.
    pub fn parse_messages(line: &str) -> Option<Vec<Turn>> {
        let at = Json(line).key_position("messages")?;
        let rest = &line[at..];
        let open = rest.find('[')?;
        let mut turns = Vec::new();
        for obj in Json(&rest[open + 1..]).objects() {
            let obj = Json(obj);
            let (Some(role), Some(content)) = (
                obj.string("role").and_then(|r| Role::parse(&r)),
                obj.string("content"),
            ) else {
                continue;
            };
            turns.push(Turn {
                role,
                content,
                no_loss: obj.pairs("no_loss"),
                audio: obj.string("audio"),
                speak: obj.bool("speak"),
            });
        }
        (!turns.is_empty()).then_some(turns)
    }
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

/// The words a take was heard as, by take id: what a heard user turn is
/// written as in place of its content. `None` reads the turn.
pub type HeardTokens<'a> = &'a dyn Fn(&str) -> Option<Vec<u16>>;

/// One instruction record (dolly): `{instruction}[<CONTEXT>{context}]<SEP>`,
/// then the response, which is what carries the loss.
#[derive(Clone, Debug, PartialEq)]
pub struct QaRecord {
    pub instruction: String,
    pub context: String,
    pub response: String,
}

impl QaRecord {
    pub fn new(
        instruction: impl Into<String>,
        context: impl Into<String>,
        response: impl Into<String>,
    ) -> Self {
        Self {
            instruction: instruction.into(),
            context: context.into(),
            response: response.into(),
        }
    }

    /// Pull the `instruction`, `context` and `response` string fields out of one
    /// JSONL line. Missing `context` decodes as empty (dolly always has the key,
    /// often with an empty value). Returns `None` if `instruction` or `response` is
    /// absent or the line is not a JSON object.
    pub fn parse(line: &str) -> Option<Self> {
        let line = Json(line);
        let instruction = line.string("instruction")?;
        let response = line.string("response")?;
        let context = line.string("context").unwrap_or_default();
        Some(Self {
            instruction,
            context,
            response,
        })
    }

    /// The record as an SFT example, or `None` if it is too short to train on
    /// (needs at least one prompt word and one response word).
    pub fn example(&self, tok: &Utf8Tokenizer) -> Option<SftExample> {
        if self.instruction.trim().is_empty() || self.response.trim().is_empty() {
            return None;
        }
        // A response word starts at or after `<SEP>`'s end; `<SEP>` itself is a
        // prompt word: the model predicts the response from the separator.
        let mut tokens = self.prompt(tok);
        let response_start = tokens.len();
        tokens.extend(tok.to_tokens_markup(self.response.trim()));
        tokens.push(END_TOKEN);
        let spans = [(response_start, tokens.len())];
        SftExample::segmented(tokens, &spans, Vec::new())
    }

    /// The inference prompt: `{instruction}[<CONTEXT>{context}]<SEP>`, with
    /// the trailing `<SEP>` that cues the model to start the response. This is the
    /// prompt side of [`example`](Self::example) with no response — feed it to
    /// [`Hierarchical::sample_chat`](crate::infer::Hierarchical::sample_chat).
    pub fn prompt(&self, tok: &Utf8Tokenizer) -> Vec<u16> {
        let mut tokens = tok.to_tokens_markup(self.instruction.trim());
        if !self.context.trim().is_empty() {
            tokens.push(CONTEXT_TOKEN);
            tokens.extend(tok.to_tokens_markup(self.context.trim()));
        }
        tokens.push(SEP_TOKEN);
        tokens
    }
}

/// A conversation laid out by the chat template.
#[derive(Clone, Copy)]
pub struct Chat<'a> {
    pub turns: &'a [Turn],
}

impl<'a> Chat<'a> {
    pub fn new(turns: &'a [Turn]) -> Self {
        Self { turns }
    }

    /// The token sequence of the conversation, plus the token spans that
    /// carry loss (one per assistant turn, its trailing `<END>` included) and the
    /// token ranges of the user turns `heard` writes.
    fn layout(
        &self,
        tok: &Utf8Tokenizer,
        keep_open: bool,
        heard: HeardTokens,
    ) -> (Vec<u16>, Vec<(usize, usize)>, Vec<(String, Range<usize>)>) {
        let mut tokens: Vec<u16> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut heard_at: Vec<(String, Range<usize>)> = Vec::new();
        let mut system = String::new();
        let mut open_prompt = false;

        for turn in self.turns {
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
                    for (piece, keep) in turn.pieces() {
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

    /// The conversation as one example, whatever its length, or `None` if no
    /// assistant turn survives.
    pub fn example(&self, tok: &Utf8Tokenizer) -> Option<SftExample> {
        self.example_heard(tok, &|_| None)
    }

    /// [`example`](Self::example) with the user turns `heard` has a take for
    /// written as that take's words.
    pub fn example_heard(&self, tok: &Utf8Tokenizer, heard: HeardTokens) -> Option<SftExample> {
        let (tokens, spans, heard) = self.layout(tok, false, heard);
        SftExample::segmented(tokens, &spans, heard)
    }

    /// The conversation as an inference prompt: every completed exchange followed by
    /// the pending user turn and its `<SEP>`, which is what cues the model to
    /// answer. The multi-turn twin of [`QaRecord::prompt`] — feed it to
    /// [`Hierarchical::sample_chat`](crate::infer::Hierarchical::sample_chat)
    pub fn prompt(&self, tok: &Utf8Tokenizer) -> Vec<u16> {
        self.layout(tok, true, &|_| None).0
    }
}

/// An SFT JSONL file and the longest example, in tokens, a run keeps from it.
pub struct SftFile<'a> {
    pub path: &'a str,
    pub max_tokens: usize,
}

impl<'a> SftFile<'a> {
    pub fn new(path: &'a str, max_tokens: usize) -> Self {
        Self { path, max_tokens }
    }

    /// Every record of the file formatted into examples. Records
    /// that fail to parse or are too short are skipped; records over
    /// `config::SFT_MAX_WORDS` words or `max_tokens` tokens are dropped — the
    /// per-example cache holds one slot per token and one rollout per word, so a
    /// single outsized record sets the memory cost of the whole run. Both are
    /// counted separately.
    pub fn load(&self, tok: &Utf8Tokenizer) -> std::io::Result<Vec<SftExample>> {
        self.load_heard(tok, &|_| None)
    }

    /// [`load`](Self::load) with the user turns `heard` has a take for written as
    /// that take's words.
    pub fn load_heard(
        &self,
        tok: &Utf8Tokenizer,
        heard: HeardTokens,
    ) -> std::io::Result<Vec<SftExample>> {
        let (path, max_tokens) = (self.path, self.max_tokens);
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
            let built = match Turn::parse_messages(&line) {
                Some(turns) => {
                    multi +=
                        usize::from(turns.iter().filter(|t| t.role == Role::Assistant).count() > 1);
                    Chat::new(&turns).example_heard(tok, heard)
                }
                None => match QaRecord::parse(&line) {
                    Some(record) => record.example(tok),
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
}

#[cfg(test)]
#[path = "../tests/sft.rs"]
mod tests;
