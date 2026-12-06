// Word segmentation for the hierarchical model.

use crate::MAX_WORD_BYTES;
use crate::tokenizer_utf8::BYTE_TOKENS;

/// Whitespace runs longer than this are not glued onto the preceding word —
/// a blank-line gap or a big indent block is its own unit. Sized to cover a
/// newline plus three levels of Rust indentation (`\n` + 12 spaces), so a
/// line break and the next line's indent close the word before them.
const MAX_WS_SUFFIX: usize = 16;

/// Multi-byte operators, longest first (the scanner takes the first match).
const OPERATORS: &[&[u8]] = &[
    b"..=", b"...", b"<<=", b">>=", b"///", b"//!", b"#![", b"::", b"->", b"=>", b"==", b"!=",
    b"<=", b">=", b"&&", b"||", b"+=", b"-=", b"*=", b"/=", b"%=", b"^=", b"&=", b"|=", b"<<",
    b">>", b"..", b"//", b"/*", b"*/", b"#[", b"()", b"**", b"##",
];

const ZWJ: char = '\u{200D}';

#[inline]
fn byte_of(tok: u16) -> Option<u8> {
    ((tok as usize) < BYTE_TOKENS).then_some(tok as u8)
}

/// Decode the UTF-8 character starting at `i`, returning its byte length.
/// `None` for a special token, a stray continuation byte or a truncated char.
fn char_at(seq: &[u16], i: usize) -> Option<(usize, char)> {
    let b0 = byte_of(*seq.get(i)?)?;
    let len = match b0 {
        0x00..=0x7F => return Some((1, b0 as char)),
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => return None,
    };
    if i + len > seq.len() {
        return None;
    }
    let mut buf = [0u8; 4];
    for (slot, &t) in buf[..len].iter_mut().zip(&seq[i..i + len]) {
        *slot = byte_of(t)?;
    }
    let ch = std::str::from_utf8(&buf[..len]).ok()?.chars().next()?;
    Some((len, ch))
}

/// A letter or digit in some script. `ʼ` (U+02BC) is a modifier letter to
/// Unicode but segments as the apostrophe it stands in for.
#[inline]
fn is_alnum(c: char) -> bool {
    c.is_alphanumeric() && c != '\u{02BC}'
}

/// The non-ASCII character at `i`: its byte length and whether it is
/// alphanumeric.
fn non_ascii(seq: &[u16], i: usize) -> Option<(usize, bool)> {
    char_at(seq, i)
        .filter(|&(len, _)| len > 1)
        .map(|(len, c)| (len, is_alnum(c)))
}

/// Byte length of an apostrophe at `i`: ASCII `'` or a look-alike (`’ ‘ ʼ`),
/// which segments exactly like `'`.
fn apostrophe_len(seq: &[u16], i: usize) -> Option<usize> {
    match char_at(seq, i)? {
        (1, '\'') => Some(1),
        (len, '\u{2018}' | '\u{2019}' | '\u{02BC}') => Some(len),
        _ => None,
    }
}

/// Byte length of the whitespace character at `i`: ASCII space, tab, CR, LF,
/// or a Unicode space (NBSP, narrow NBSP, ideographic space, ...).
fn ws_len(seq: &[u16], i: usize) -> Option<usize> {
    match byte_of(*seq.get(i)?)? {
        b' ' | b'\t' | b'\n' | b'\r' => Some(1),
        0x80..=0xFF => char_at(seq, i)
            .filter(|&(_, c)| c.is_whitespace())
            .map(|(len, _)| len),
        _ => None,
    }
}

/// A character that belongs to the one before it and never starts a word:
/// combining marks, joiners and invisible format characters (soft hyphen,
/// zero-width space), variation selectors, emoji skin tones and tags,
/// Brahmic and Thai/Lao dependent signs.
fn is_extend(c: char) -> bool {
    let u = c as u32;
    match u {
        0x00AD
        | 0x200B
        | 0x2060..=0x2064
        | 0xFEFF
        | 0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x05BD
        | 0x05BF
        | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5
        | 0x05C7
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8
        | 0x06EA..=0x06ED
        | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF
        | 0x200C..=0x200D
        | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F
        | 0xFE20..=0xFE2F
        | 0x1F3FB..=0x1F3FF
        | 0xE0020..=0xE007F
        | 0xE0100..=0xE01EF => true,
        // Every Brahmic block shares the ISCII layout: signs, nukta, vowel
        // signs, virama, length marks.
        0x0900..=0x0DFF => matches!(u & 0x7F, 0x00..=0x03 | 0x3A..=0x3C | 0x3E..=0x4F | 0x51..=0x57 | 0x62..=0x63),
        0x0E00..=0x0EFF => matches!(u & 0x7F, 0x31 | 0x34..=0x3C | 0x47..=0x4E),
        _ => false,
    }
}

#[inline]
fn is_regional_indicator(c: char) -> bool {
    matches!(c as u32, 0x1F1E6..=0x1F1FF)
}

/// Extend `e` over combining characters, and across a zero-width joiner into
/// the character it joins (emoji sequences such as 👨‍👩‍👧).
fn absorb_extend(seq: &[u16], mut e: usize) -> usize {
    while let Some((len, c)) = char_at(seq, e).filter(|&(_, c)| is_extend(c)) {
        e += len;
        if c == ZWJ
            && let Some((len, _)) = char_at(seq, e).filter(|&(_, n)| !n.is_whitespace())
        {
            e += len;
        }
    }
    e
}

/// ASCII identifier byte. Non-ASCII is handled by `non_ascii`, which needs the
/// surrounding bytes to decode a character and so cannot go through here.
#[inline]
fn is_ident(tok: u16) -> bool {
    match byte_of(tok) {
        Some(b) => b.is_ascii_alphanumeric() || b == b'_',
        None => false,
    }
}

#[inline]
fn is_ident_start(tok: u16) -> bool {
    is_ident(tok) && !matches!(byte_of(tok), Some(b'0'..=b'9'))
}

/// Length of the identifier run at `i` (ASCII bytes plus whole non-ASCII
/// alphanumeric or combining characters), or 0 if none starts here.
fn ident_run(seq: &[u16], mut e: usize) -> usize {
    let start = e;
    while e < seq.len() {
        if is_ident(seq[e]) {
            e += 1;
        } else if let Some((len, _)) = char_at(seq, e)
            .filter(|&(len, c)| len > 1 && (is_alnum(c) || is_extend(c)))
        {
            e += len;
        } else {
            break;
        }
    }
    e - start
}

#[inline]
fn is_digit(tok: u16) -> bool {
    matches!(byte_of(tok), Some(b'0'..=b'9'))
}

/// Start of the second word in a camelCase run: a capital after a lowercase
/// letter, or the last capital of an acronym followed by two lowercase letters
/// (`XML|Http`, while `IDs` and `APIs` stay whole). A hex literal's digits
/// (`0x1aF`) are not camelCase.
fn camel_cut(seq: &[u16], i: usize, e: usize) -> Option<usize> {
    let b = |k: usize| byte_of(seq[k]).unwrap_or(0);
    if b(i) == b'x' && (i + 1..e).all(|k| b(k).is_ascii_hexdigit()) {
        return None;
    }
    (i + 1..e).find(|&k| {
        b(k).is_ascii_uppercase()
            && (b(k - 1).is_ascii_lowercase()
                || (b(k - 1).is_ascii_uppercase()
                    && k + 2 < e
                    && b(k + 1).is_ascii_lowercase()
                    && b(k + 2).is_ascii_lowercase()))
    })
}

/// Whether the identifier run `i..e` is an encoded blob (base64, a key) rather
/// than a name: a blob switches between lowercase, uppercase and digits at
/// most of its characters, a camelCase name at a third of them or fewer.
fn is_blob(seq: &[u16], i: usize, e: usize) -> bool {
    let class = |t: u16| match byte_of(t) {
        Some(b'a'..=b'z') => 0,
        Some(b'A'..=b'Z') => 1,
        Some(b'0'..=b'9') => 2,
        _ => 3,
    };
    let changes = seq[i..e].windows(2).filter(|w| class(w[0]) != class(w[1])).count();
    e - i >= 16 && 2 * changes > e - i
}

/// Length of a hex blob at `i` (a hash, a checksum): 8+ hex digits with at
/// least two digits and two letters, all letters in one case. It stays one
/// word for `push_capped` to chop instead of splitting at every digit/letter
/// seam.
fn hex_blob_len(seq: &[u16], i: usize) -> Option<usize> {
    let run = seq[i..]
        .iter()
        .take_while(|&&t| byte_of(t).is_some_and(|b| b.is_ascii_hexdigit()))
        .count();
    if run < 8 || seq.get(i + run).is_some_and(|&t| is_ident(t)) {
        return None;
    }
    let bytes = || seq[i..i + run].iter().map(|&t| t as u8);
    let digits = bytes().filter(u8::is_ascii_digit).count();
    let lower = bytes().filter(u8::is_ascii_lowercase).count();
    let upper = bytes().filter(u8::is_ascii_uppercase).count();
    (digits >= 2 && ((lower >= 2 && upper == 0) || (upper >= 2 && lower == 0))).then_some(run)
}

/// Length of the operator matching at `i`, if any.
fn operator_len(seq: &[u16], i: usize) -> Option<usize> {
    OPERATORS.iter().find_map(|op| {
        let end = i + op.len();
        (end <= seq.len()
            && seq[i..end]
                .iter()
                .zip(*op)
                .all(|(&t, &b)| byte_of(t) == Some(b)))
        .then_some(op.len())
    })
}

/// Scan one core word (no leading whitespace) starting at `i`. Always advances.
fn core_end(seq: &[u16], i: usize) -> usize {
    let tok = seq[i];

    if let Some(len) = hex_blob_len(seq, i) {
        return i + len;
    }

    if is_ident_start(tok) || matches!(non_ascii(seq, i), Some((_, true))) {
        let mut e = i + ident_run(seq, i).max(1);
        if is_blob(seq, i, e) {
            return e;
        }
        let is_us = |k: usize| byte_of(seq[k]) == Some(b'_');
        // Leading underscores (`_private`, `__init`) belong to the first part.
        let lead = (i..e).take_while(|&k| is_us(k)).count();
        let underscore_cut = (i + lead..e).find(|&k| is_us(k)).and_then(|mut u| {
            // A run of underscores (`foo__bar`) closes as one separator.
            while u < e && is_us(u) {
                u += 1;
            }
            (u < e).then_some(u)
        });
        // Up to three trailing digits stay in the name (`u128`, `sha256`); a
        // longer number is cut off and paired like any other.
        let digit_cut = seq[i..e].iter().position(|&t| is_digit(t)).and_then(|d| {
            let d = i + d;
            let run = seq[d..e].iter().take_while(|&&t| is_digit(t)).count();
            if run > 3 {
                Some(d)
            } else {
                (d + run < e && !is_us(d + run)).then_some(d + run)
            }
        });
        if let Some(c) = [underscore_cut, digit_cut, camel_cut(seq, i, e)]
            .into_iter()
            .flatten()
            .min()
        {
            return c;
        }
        while let Some(q) = apostrophe_len(seq, e)
            && e + q < seq.len()
            && is_ident(seq[e + q])
        {
            e += q;
            e += ident_run(seq, e);
        }
        if e + 1 < seq.len() && byte_of(seq[e]) == Some(b'-') && is_ident(seq[e + 1]) {
            e += 1;
        }
        return e;
    }

    if is_digit(tok) {
        if byte_of(tok) == Some(b'0')
            && byte_of(*seq.get(i + 1).unwrap_or(&0)) == Some(b'x')
            && hex_blob_len(seq, i + 2).is_some()
        {
            return i + 2;
        }
        // One digit per word: any grouping depends on the number's length,
        // which a left-to-right generator does not know yet.
        return i + 1;
    }

    if let Some(q) = apostrophe_len(seq, i)
        && i + q < seq.len()
        && is_ident_start(seq[i + q])
    {
        let mut e = i + q;
        while e < seq.len() && is_ident(seq[e]) {
            e += 1;
        }
        if apostrophe_len(seq, e).is_none() {
            return e;
        }
    }

    if let Some(b) = byte_of(tok).filter(u8::is_ascii_punctuation) {
        let run = seq[i..]
            .iter()
            .take_while(|&&t| byte_of(t) == Some(b))
            .count();
        if run >= 3 {
            return i + run;
        }
    }

    if let Some(len) = operator_len(seq, i) {
        return i + len;
    }

    if let Some((len, c)) = char_at(seq, i).filter(|&(len, _)| len > 1) {
        // A flag is a pair of regional indicators.
        if is_regional_indicator(c)
            && let Some((next, r)) = char_at(seq, i + len)
            && is_regional_indicator(r)
        {
            return i + len + next;
        }
        return i + len;
    }

    i + 1
}

/// Segment `seq` into words, returning exclusive ends: word `i` spans
/// `ends[i-1]..ends[i]` (`0..ends[0]` for the first).
pub fn word_ends(seq: &[u16]) -> Vec<u32> {
    let n = seq.len();
    let mut ends: Vec<u32> = Vec::new();
    let mut i = 0;

    while i < n {
        let start = i;

        if ws_len(seq, i).is_some() {
            while let Some(len) = ws_len(seq, i) {
                i += len;
            }
            push_capped(seq, &mut ends, start, i, i);
            continue;
        }

        let core = absorb_extend(seq, core_end(seq, i));

        let mut end = core;
        while let Some(len) = ws_len(seq, end)
            && end + len - core <= MAX_WS_SUFFIX
        {
            end += len;
        }
        if ws_len(seq, end).is_some() {
            end = core; // run is longer than the cap — none of it belongs here
        }

        push_capped(seq, &mut ends, start, core, end);
        i = end;
    }

    ends
}

/// Push word `start..end`, chopping it into pieces of at most
/// `MAX_WORD_BYTES` if it is longer (a huge identifier, a base64 blob, an
/// indent block, a sentence in a script without spaces). `core..end` is the
/// whitespace suffix, which keeps at least the core's last character with it
/// rather than becoming a piece of its own.
fn push_capped(seq: &[u16], ends: &mut Vec<u32>, start: usize, core: usize, end: usize) {
    let mut s = start;
    while end - s > MAX_WORD_BYTES {
        let mut cut = cap_cut(seq, s);
        if cut >= core
            && let Some(last) = last_char_start(seq, s, core)
            && end - last <= MAX_WORD_BYTES
        {
            cut = last;
        }
        ends.push(cut as u32);
        s = cut;
    }
    ends.push(end as u32);
}

/// Start of the last character in `s..e` together with its combining marks,
/// if that leaves something before it.
fn last_char_start(seq: &[u16], s: usize, e: usize) -> Option<usize> {
    let starts_char = |k: usize| !matches!(byte_of(seq[k]), Some(0x80..=0xBF));
    let mut k = e.checked_sub(1)?;
    while k > s && (!starts_char(k) || char_at(seq, k).is_some_and(|(_, c)| is_extend(c))) {
        k -= 1;
    }
    (k > s).then_some(k)
}

/// Where to cut an over-long word starting at `s`: the last character boundary
/// at or before `s + MAX_WORD_BYTES`, moved back so a combining character stays
/// with its base. Falls back to the plain boundary when the piece would be
/// nothing but combining characters.
fn cap_cut(seq: &[u16], s: usize) -> usize {
    let starts_char = |k: usize| !matches!(byte_of(seq[k]), Some(0x80..=0xBF));
    let mut cut = s + MAX_WORD_BYTES;
    while cut > s + 1 && !starts_char(cut) {
        cut -= 1;
    }
    let mut base = cut;
    while base > s && char_at(seq, base).is_some_and(|(_, c)| is_extend(c)) {
        base -= 1;
        while base > s && !starts_char(base) {
            base -= 1;
        }
    }
    if base > s { base } else { cut }
}

/// Split a sampling prefix into the words that are certainly complete and the
/// trailing partial word. The last word is always treated as unfinished — the
/// user may be mid-identifier (`fn ma`) — so it is teacher-forced into the
/// decoder rather than encoded into the backbone.
pub fn split_prefix(prefix: &[u16]) -> (Vec<&[u16]>, &[u16]) {
    let ends = word_ends(prefix);
    let Some((&last, complete)) = ends.split_last() else {
        return (Vec::new(), &[]);
    };
    debug_assert_eq!(last as usize, prefix.len());

    let mut words = Vec::with_capacity(complete.len());
    let mut start = 0;
    for &e in complete {
        words.push(&prefix[start..e as usize]);
        start = e as usize;
    }
    (words, &prefix[start..])
}

#[cfg(test)]
#[path = "tests/segment.rs"]
mod tests;
