//! Written text and model tokens, cut into words.

use crate::segment::word_ends;
use std::range::Range;

/// Written text as byte tokens.
pub(super) struct Written<'a>(pub(super) &'a [u16]);

impl Written<'_> {
    /// The text cut into its words, as token ranges.
    pub(super) fn words(&self) -> Vec<Range<usize>> {
        word_ends(self.0)
            .iter()
            .scan(0usize, |start, &end| {
                let r = Range::from(*start..end as usize);
                *start = end as usize;
                Some(r)
            })
            .collect()
    }

    /// This written transcript laid over the spoken words: the spoken
    /// words in the written spelling, joined by spaces, the written tokens, and the
    /// written word each spoken word is. A written word with no letter or digit is
    /// punctuation and belongs to no spoken word; every other one must be the next
    /// spoken word, or `None` (a number written as digits, an abbreviation).
    pub(super) fn spelled(&self, spoken: &[&str]) -> Option<(Vec<u16>, Vec<u16>, Vec<usize>)> {
        let fold = |t: &[u16]| -> String {
            let s: String = t
                .iter()
                .map(|&b| (b as u8 as char).to_ascii_lowercase())
                .filter(|c| c.is_ascii_alphanumeric() || *c == '\'')
                .collect();
            s.trim_matches('\'').to_string()
        };
        let mut raw: Vec<u16> = Vec::new();
        let mut spoken_at = Vec::with_capacity(spoken.len());
        for (i, w) in self.words().iter().enumerate() {
            let toks = &self.0[w.start..w.end];
            if toks.iter().any(|&t| t >= 128) {
                return None;
            }
            let word = fold(toks);
            if word.is_empty() {
                continue;
            }
            if spoken.get(spoken_at.len()).map(|s| s.trim_matches('\'')) != Some(word.as_str()) {
                return None;
            }
            if !raw.is_empty() {
                raw.push(b' ' as u16);
            }
            let end = toks.iter().rposition(|&t| !(t as u8).is_ascii_whitespace() && t != b'-' as u16)? + 1;
            raw.extend_from_slice(&toks[..end]);
            spoken_at.push(i);
        }
        (spoken_at.len() == spoken.len()).then(|| (raw, self.0.to_vec(), spoken_at))
    }
}

/// Text as model tokens.
pub(super) struct Tokens<'a>(pub(super) &'a [usize]);

impl Tokens<'_> {
    /// Whether these tokens start with the pronoun "I", which stays capitalized.
    pub(super) fn starts_with_pronoun_i(&self) -> bool {
        self.0.first() == Some(&(b'I' as usize))
            && self.0.get(1).is_none_or(|&t| t == b' ' as usize || t == b'\'' as usize)
    }
}
