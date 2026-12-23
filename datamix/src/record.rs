use std::io::{Read, Write};

use neural_networks::post::sft::{self, Role, Turn};
use wordseg::{segment, tokenizer_utf8::Utf8Tokenizer};

/// One unit of training data. All three shapes travel through the same pipeline:
/// filters read `train_text`, and the writers decide what to do with the shape
/// they get (an `Sft` record can be flattened into a pretraining document, a
/// `Doc` cannot become an instruction pair and is dropped by the SFT writer).
#[derive(Clone, Debug)]
pub enum Record {
    Doc {
        text: String,
    },
    Sft {
        instruction: String,
        context: String,
        response: String,
        category: String,
    },
    /// A conversation of any length. `src/sft.rs` masks every assistant turn
    /// into the loss and leaves every user turn out of it.
    Chat {
        turns: Vec<Turn>,
        category: String,
    },
}

impl Record {
    /// The text the quality filters judge and the token budget counts. For an
    /// SFT record that is every field the model sees, joined the way the chat
    /// template joins them (the separators are single tokens, so the count is
    /// off by at most the three markers).
    pub fn train_text(&self) -> String {
        match self {
            Record::Doc { text } => text.clone(),
            Record::Sft {
                instruction,
                context,
                response,
                ..
            } => {
                let mut s = String::with_capacity(
                    instruction.len() + context.len() + response.len() + 2,
                );
                s.push_str(instruction);
                if !context.is_empty() {
                    s.push('\n');
                    s.push_str(context);
                }
                s.push('\n');
                s.push_str(response);
                s
            }
            Record::Chat { turns, .. } => turns
                .iter()
                .map(|t| t.content.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    /// Tokens this record costs. The tokenizer is byte-level, so one UTF-8 byte
    /// is one token; the specials add three at most.
    pub fn tokens(&self) -> usize {
        match self {
            Record::Doc { text } => text.len(),
            Record::Sft {
                instruction,
                context,
                response,
                ..
            } => instruction.len() + context.len() + response.len() + 3,
            Record::Chat { turns, .. } => chat_tokens(turns),
        }
    }

    /// Words this record costs — the unit the backbone unrolls in, one decoder
    /// rollout each. Counted with the model's own splitter, through the same
    /// builders `sft.rs` uses, so a cap here means exactly what the same cap
    /// means at training time.
    pub fn words(&self) -> usize {
        let tok = Utf8Tokenizer::new();
        match self {
            Record::Doc { text } => segment::word_ends(&tok.to_tokens(text)).len(),
            Record::Sft {
                instruction,
                context,
                response,
                ..
            } => sft::QaRecord::new(instruction.as_str(), context.as_str(), response.as_str()).example(&tok)
                .map(|e| e.words.len())
                .unwrap_or(0),
            Record::Chat { turns, .. } => sft::Chat::new(turns).example(&tok)
                .map(|e| e.words.len())
                .unwrap_or(0),
        }
    }

    /// Cut `strip` out of the system turn, then optionally fold what remains
    /// into the first user turn and drop the system turn.
    pub fn fold_system(&mut self, strip: &[String], fold: bool) {
        let clean = |s: &str| {
            let mut out = s.to_string();
            for pat in strip {
                out = out.replace(pat.as_str(), " ");
            }
            out.split_whitespace().collect::<Vec<_>>().join(" ")
        };
        match self {
            Record::Doc { .. } => {}
            Record::Sft { context, instruction, .. } => {
                *context = clean(context);
                if fold && !context.is_empty() {
                    *instruction = format!("{context}\n\n{instruction}");
                    context.clear();
                }
            }
            Record::Chat { turns, .. } => {
                let Some(i) = turns.iter().position(|t| t.role == Role::System) else {
                    return;
                };
                let text = clean(&turns[i].content);
                if !fold {
                    if text.is_empty() {
                        turns.remove(i);
                    } else {
                        turns[i] = Turn::new(Role::System, text);
                    }
                    return;
                }
                turns.remove(i);
                if text.is_empty() {
                    return;
                }
                if let Some(u) = turns.iter().position(|t| t.role == Role::User) {
                    let merged = format!("{text}\n\n{}", turns[u].content);
                    turns[u] = Turn::new(Role::User, merged);
                }
            }
        }
    }

    /// Drop trailing turns until the record fits both caps, keeping whole
    /// exchanges. Returns false when even the first exchange is too long, in
    /// which case the record cannot be trimmed into shape and the caller should
    /// drop it.
    pub fn trim_to_fit(&mut self, max_tokens: usize, max_words: usize) -> bool {
        if self.tokens() <= max_tokens && self.words() <= max_words {
            return true;
        }
        if !matches!(self, Record::Chat { .. }) {
            return false;
        }
        while self.tokens() > max_tokens || self.words() > max_words {
            let Record::Chat { turns, .. } = self else {
                unreachable!()
            };
            if turns.last().map(|t| t.role) == Some(Role::User) {
                turns.pop();
            } else {
                turns.pop();
                if turns.last().map(|t| t.role) == Some(Role::User) {
                    turns.pop();
                }
            }
            let has_exchange = turns.iter().any(|t| t.role == Role::Assistant)
                && turns.iter().any(|t| t.role == Role::User);
            if !has_exchange {
                return false;
            }
        }
        true
    }

    /// Length-prefixed binary encoding for the staging shards: a tag byte then
    /// one `u32`-prefixed field per string. Not a stable on-disk format — shards
    /// live only for the duration of a build.
    pub fn write_to(&self, out: &mut impl Write) -> std::io::Result<()> {
        match self {
            Record::Doc { text } => {
                out.write_all(&[0])?;
                write_str(out, text)
            }
            Record::Sft {
                instruction,
                context,
                response,
                category,
            } => {
                out.write_all(&[1])?;
                write_str(out, instruction)?;
                write_str(out, context)?;
                write_str(out, response)?;
                write_str(out, category)
            }
            Record::Chat { turns, category } => {
                out.write_all(&[2])?;
                out.write_all(&(turns.len() as u32).to_le_bytes())?;
                for t in turns {
                    out.write_all(&[role_tag(t.role)])?;
                    write_str(out, &t.content)?;
                }
                write_str(out, category)
            }
        }
    }

    pub fn read_from(inp: &mut impl Read) -> std::io::Result<Record> {
        let mut tag = [0u8; 1];
        inp.read_exact(&mut tag)?;
        match tag[0] {
            0 => Ok(Record::Doc {
                text: read_str(inp)?,
            }),
            2 => {
                let mut n = [0u8; 4];
                inp.read_exact(&mut n)?;
                let mut turns = Vec::new();
                for _ in 0..u32::from_le_bytes(n) {
                    let mut role = [0u8; 1];
                    inp.read_exact(&mut role)?;
                    turns.push(Turn::new(tag_role(role[0]), read_str(inp)?));
                }
                Ok(Record::Chat {
                    turns,
                    category: read_str(inp)?,
                })
            }
            _ => Ok(Record::Sft {
                instruction: read_str(inp)?,
                context: read_str(inp)?,
                response: read_str(inp)?,
                category: read_str(inp)?,
            }),
        }
    }
}

/// The role names a rewrite speaks in — the corpus's own spelling, so what
/// goes up to the model is what `sft::Turn::parse_messages` reads back.
fn role_name(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::AssistantContext => "assistant_context",
    }
}

impl Record {
    /// The record as `{"messages": [...]}` — the shape a `transform` prompt is
    /// handed and the shape its reply is read back in. A dolly record is laid
    /// out as the turns it stands for, so both shapes rewrite identically and
    /// the prompt needs to describe only one.
    pub fn to_messages_json(&self) -> Option<String> {
        let turns: Vec<(Role, &str)> = match self {
            Record::Doc { .. } => return None,
            Record::Sft {
                instruction,
                context,
                response,
                ..
            } => {
                let mut t = Vec::new();
                if !context.is_empty() {
                    t.push((Role::System, context.as_str()));
                }
                t.push((Role::User, instruction.as_str()));
                t.push((Role::Assistant, response.as_str()));
                t
            }
            Record::Chat { turns, .. } => {
                turns.iter().map(|t| (t.role, t.content.as_str())).collect()
            }
        };
        let body = turns
            .iter()
            .map(|(r, c)| {
                format!(
                    "{{\"role\":\"{}\",\"content\":\"{}\"}}",
                    role_name(*r),
                    crate::json::escape(c)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Some(format!("{{\"messages\":[{body}]}}"))
    }

    /// Rebuild this record from a rewrite's reply, keeping its original shape
    /// and category. Returns `None` when the reply carries no readable
    /// conversation or has lost a turn — a rewrite that drops the answer is a
    /// failure, not a shorter record.
    pub fn from_messages_json(&self, reply: &str) -> Option<Record> {
        let turns = sft::Turn::parse_messages(reply)?;
        if turns.len() != self.to_messages_json().map(count_turns)?? {
            return None;
        }
        match self {
            Record::Doc { .. } => None,
            Record::Sft { category, .. } => {
                let get = |r: Role| {
                    turns
                        .iter()
                        .find(|t| t.role == r)
                        .map(|t| t.content.clone())
                        .unwrap_or_default()
                };
                let instruction = get(Role::User);
                let response = get(Role::Assistant);
                if instruction.is_empty() || response.is_empty() {
                    return None;
                }
                Some(Record::Sft {
                    instruction,
                    context: get(Role::System),
                    response,
                    category: category.clone(),
                })
            }
            Record::Chat {
                turns: old,
                category,
            } => {
                if old.iter().zip(&turns).any(|(a, b)| a.role != b.role) {
                    return None;
                }
                Some(Record::Chat {
                    turns,
                    category: category.clone(),
                })
            }
        }
    }
}

fn count_turns(json: String) -> Option<usize> {
    sft::Turn::parse_messages(&json).map(|t| t.len())
}

/// Tokens a conversation costs: its text plus two markers per exchange
/// (`<SEP>`, `<END>`) and one for a system turn's `<CONTEXT>`.
fn chat_tokens(turns: &[Turn]) -> usize {
    turns.iter().map(|t| t.content.len() + 1).sum::<usize>() + 1
}

fn role_tag(r: Role) -> u8 {
    match r {
        Role::System => 0,
        Role::User => 1,
        Role::Assistant => 2,
        Role::Tool => 3,
        Role::AssistantContext => 4,
    }
}

fn tag_role(t: u8) -> Role {
    match t {
        0 => Role::System,
        1 => Role::User,
        3 => Role::Tool,
        4 => Role::AssistantContext,
        _ => Role::Assistant,
    }
}

fn write_str(out: &mut impl Write, s: &str) -> std::io::Result<()> {
    out.write_all(&(s.len() as u32).to_le_bytes())?;
    out.write_all(s.as_bytes())
}

fn read_str(inp: &mut impl Read) -> std::io::Result<String> {
    let mut len = [0u8; 4];
    inp.read_exact(&mut len)?;
    let mut buf = vec![0u8; u32::from_le_bytes(len) as usize];
    inp.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

#[cfg(test)]
#[path = "tests/record.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/record_transform.rs"]
mod transform_tests;

#[cfg(test)]
#[path = "tests/record_system.rs"]
mod system_tests;
