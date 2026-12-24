// Quality gates and deduplication.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use neural_networks::post::sft::Role;

use crate::config::{Dedup, Filters};
use crate::record::Record;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reject {
    TooShort,
    TooLong,
    TooFewWords,
    TooManyWords,
    LowAlpha,
    RepeatedLines,
    LongLine,
    Missing,
    Blocked,
    UserBlocked,
    AssistantBlocked,
    SystemBlocked,
    Language,
    Duplicate,
    Judged,
    Rewritten,
    Uncompilable,
    NotTransformed,
    Unjudged,
    PromptLength,
    PromptLong,
    PromptCharset,
    PromptMarkup,
    PromptNumbers,
    Unspeakable,
    PromptLanguage,
    InCorpus,
}

impl Reject {
    pub fn label(self) -> &'static str {
        match self {
            Reject::TooShort => "too short",
            Reject::TooLong => "too long",
            Reject::TooFewWords => "too few words",
            Reject::TooManyWords => "too many words",
            Reject::LowAlpha => "low letter ratio",
            Reject::RepeatedLines => "repeated lines",
            Reject::LongLine => "over-long line",
            Reject::Missing => "missing required text",
            Reject::Blocked => "blocklist hit",
            Reject::UserBlocked => "user blocklist hit",
            Reject::AssistantBlocked => "assistant blocklist hit",
            Reject::SystemBlocked => "system blocklist hit",
            Reject::Language => "language",
            Reject::Duplicate => "duplicate",
            Reject::Judged => "rejected by the judge",
            Reject::Rewritten => "rewrite failed",
            Reject::Uncompilable => "code does not compile",
            Reject::NotTransformed => "outside the rewrite",
            Reject::Unjudged => "not yet judged (cache_only)",
            Reject::PromptLength => "sentence length",
            Reject::PromptLong => "long, not drawn (long_keep)",
            Reject::PromptCharset => "not plain ascii",
            Reject::PromptMarkup => "code, markup or address",
            Reject::PromptNumbers => "too many numbers",
            Reject::Unspeakable => "no single spoken form",
            Reject::PromptLanguage => "other language",
            Reject::InCorpus => "already in a training corpus",
        }
    }
}

pub struct Filter {
    cfg: Filters,
    /// The blocklists, lowercased once so a check lowercases only the text.
    must_contain: Vec<String>,
    blocked: Vec<String>,
    user_blocked: Vec<String>,
    assistant_blocked: Vec<String>,
    system_blocked: Vec<String>,
    /// `hash_normalized` of every record kept under `dedup = "exact"`, shared by
    /// all sources of a build so a copy in two sources is kept once.
    seen: Rc<RefCell<HashSet<u64>>>,
    /// MinHash bands for near-duplicate detection: `(band index, band hash)`.
    bands: HashSet<(u8, u64)>,
    /// `hash_normalized` of every document of `[output] exclude_docs`.
    excluded: Arc<HashSet<u64>>,
}

const HASHES: usize = 8;
const BAND: usize = 2;
const SHINGLE: usize = 5;

impl Filter {
    pub fn new(cfg: Filters) -> Self {
        let lower = |v: &[String]| -> Vec<String> {
            v.iter()
                .filter(|n| !n.is_empty())
                .map(|n| n.to_lowercase())
                .collect()
        };
        Self {
            must_contain: lower(&cfg.must_contain),
            blocked: lower(&cfg.must_not_contain),
            user_blocked: lower(&cfg.user_must_not_contain),
            assistant_blocked: lower(&cfg.assistant_must_not_contain),
            system_blocked: lower(&cfg.system_must_not_contain),
            cfg,
            seen: Rc::default(),
            bands: HashSet::new(),
            excluded: Arc::default(),
        }
    }

    pub fn excluding(mut self, docs: Arc<HashSet<u64>>) -> Self {
        self.excluded = docs;
        self
    }

    pub fn sharing_seen(mut self, seen: Rc<RefCell<HashSet<u64>>>) -> Self {
        self.seen = seen;
        self
    }

    pub fn check(&mut self, rec: &Record) -> Option<Reject> {
        let text = rec.train_text();
        match rec {
            Record::Sft {
                instruction,
                response,
                ..
            } if instruction.trim().is_empty() || response.trim().is_empty() => {
                return Some(Reject::Missing);
            }
            Record::Chat { turns, .. }
                if !turns.iter().any(|t| t.role == Role::Assistant)
                    || !turns.iter().any(|t| t.role == Role::User) =>
            {
                return Some(Reject::Missing);
            }
            _ => {}
        }

        if !self.excluded.is_empty() && self.excluded.contains(&hash_normalized(&text)) {
            return Some(Reject::InCorpus);
        }

        let bytes = text.len();
        if bytes < self.cfg.min_bytes {
            return Some(Reject::TooShort);
        }
        if bytes > self.cfg.max_bytes {
            return Some(Reject::TooLong);
        }
        if rec.tokens() > self.cfg.max_tokens {
            return Some(Reject::TooLong);
        }
        if self.cfg.min_words > 0 && text.split_whitespace().count() < self.cfg.min_words {
            return Some(Reject::TooFewWords);
        }
        if self.cfg.min_alpha_ratio > 0.0 && alpha_ratio(&text) < self.cfg.min_alpha_ratio {
            return Some(Reject::LowAlpha);
        }
        if self.cfg.max_line_bytes != usize::MAX
            && text.lines().any(|l| l.len() > self.cfg.max_line_bytes)
        {
            return Some(Reject::LongLine);
        }
        if self.cfg.max_dup_line_ratio < 1.0 && dup_line_ratio(&text) > self.cfg.max_dup_line_ratio
        {
            return Some(Reject::RepeatedLines);
        }
        if !self.must_contain.is_empty() || !self.blocked.is_empty() {
            let lower = text.to_lowercase();
            if !self.must_contain.is_empty() && !self.must_contain.iter().any(|n| lower.contains(n))
            {
                return Some(Reject::Missing);
            }
            if self.blocked.iter().any(|n| lower.contains(n)) {
                return Some(Reject::Blocked);
            }
        }
        let scoped = [
            (Side::User, &self.user_blocked, Reject::UserBlocked),
            (Side::Assistant, &self.assistant_blocked, Reject::AssistantBlocked),
            (Side::System, &self.system_blocked, Reject::SystemBlocked),
        ];
        for (side, needles, reject) in scoped {
            if !needles.is_empty()
                && side_turns(rec, side)
                    .iter()
                    .any(|t| matches_any(&t.to_lowercase(), needles))
            {
                return Some(reject);
            }
        }
        if self.cfg.max_words != usize::MAX && rec.words() > self.cfg.max_words {
            return Some(Reject::TooManyWords);
        }
        if self.is_duplicate(&text) {
            return Some(Reject::Duplicate);
        }
        None
    }

    fn is_duplicate(&mut self, text: &str) -> bool {
        match self.cfg.dedup {
            Dedup::Off => false,
            Dedup::Exact => !self.seen.borrow_mut().insert(hash_normalized(text)),
            Dedup::Near => {
                let sig = minhash(text);
                let mut hit = false;
                for (b, chunk) in sig.chunks(BAND).enumerate() {
                    let h = chunk.iter().fold(0xcbf29ce484222325u64, |a, &x| {
                        (a ^ x).wrapping_mul(0x100000001b3)
                    });
                    if !self.bands.insert((b as u8, h)) {
                        hit = true;
                    }
                }
                hit
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Side {
    User,
    Assistant,
    System,
}

/// Every turn of one side of a record.
fn side_turns(rec: &Record, side: Side) -> Vec<&str> {
    match rec {
        Record::Doc { .. } => Vec::new(),
        Record::Sft {
            instruction,
            response,
            ..
        } => match side {
            Side::User => vec![instruction.as_str()],
            Side::Assistant => vec![response.as_str()],
            Side::System => Vec::new(),
        },
        Record::Chat { turns, .. } => turns
            .iter()
            .filter(|t| match side {
                Side::User => t.role == Role::User,
                Side::Assistant => matches!(t.role, Role::Assistant | Role::AssistantContext),
                Side::System => t.role == Role::System,
            })
            .map(|t| t.content.as_str())
            .collect(),
    }
}

/// `lower` is one lowercased turn. A needle starting with `^` only matches at
/// the start of the turn (leading whitespace ignored): "^you are a" is a
/// roleplay setup, "if you are a US citizen" is not.
fn matches_any(lower: &str, needles: &[String]) -> bool {
    needles.iter().any(|n| match n.strip_prefix('^') {
        Some(head) => lower.trim_start().starts_with(head),
        None => lower.contains(n.as_str()),
    })
}

fn alpha_ratio(text: &str) -> f32 {
    let mut alpha = 0usize;
    let mut total = 0usize;
    for c in text.chars() {
        if c.is_whitespace() {
            continue;
        }
        total += 1;
        if c.is_alphanumeric() {
            alpha += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    alpha as f32 / total as f32
}

/// Share of non-empty lines that repeat an earlier line — the cheap half of the
/// Gopher repetition rules, and the one that catches generated file lists,
/// license headers repeated per block, and log dumps.
fn dup_line_ratio(text: &str) -> f32 {
    let mut seen = HashSet::new();
    let mut total = 0usize;
    let mut dups = 0usize;
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        total += 1;
        if !seen.insert(hash_bytes(l.as_bytes())) {
            dups += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    dups as f32 / total as f32
}

fn hash_bytes(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |a, &x| {
        (a ^ x as u64).wrapping_mul(0x100000001b3)
    })
}

/// Hash of the text with runs of whitespace collapsed, so reindented or
/// re-wrapped copies of the same document hash alike.
pub fn hash_normalized(text: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut in_ws = true;
    for c in text.chars() {
        let c = if c.is_whitespace() {
            if in_ws {
                continue;
            }
            in_ws = true;
            ' '
        } else {
            in_ws = false;
            c.to_ascii_lowercase()
        };
        let mut buf = [0u8; 4];
        for &b in c.encode_utf8(&mut buf).as_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// MinHash signature over word 5-grams: `HASHES` independent hash families,
/// each keeping the minimum shingle hash. Jaccard similarity of two documents
/// is approximated by how many of the signatures agree.
fn minhash(text: &str) -> [u64; HASHES] {
    let words: Vec<u64> = text
        .split_whitespace()
        .map(|w| hash_bytes(w.to_lowercase().as_bytes()))
        .collect();
    let mut sig = [u64::MAX; HASHES];
    if words.len() < SHINGLE {
        let h = hash_normalized(text);
        for (i, s) in sig.iter_mut().enumerate() {
            *s = h.wrapping_add(i as u64);
        }
        return sig;
    }
    for w in words.windows(SHINGLE) {
        let base = w
            .iter()
            .fold(0xcbf29ce484222325u64, |a, &x| (a ^ x).wrapping_mul(0x100000001b3));
        for (i, s) in sig.iter_mut().enumerate() {
            let h = (base ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_mul(0xff51afd7ed558ccd);
            *s = (*s).min(h ^ (h >> 33));
        }
    }
    sig
}

#[cfg(test)]
#[path = "tests/filter.rs"]
mod tests;
