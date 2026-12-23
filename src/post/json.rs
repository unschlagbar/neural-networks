//! The JSON the corpora are written in, read without a parser: flat objects
//! scanned for a key, then the value after it decoded.

/// One JSON object (or a slice of one) to read fields from.
#[derive(Clone, Copy)]
pub struct Json<'a>(pub &'a str);

impl<'a> Json<'a> {
    /// Byte offset just past the colon that follows `"key"`; `None` if the key is
    /// missing.
    pub fn key_position(self, key: &str) -> Option<usize> {
        let line = self.0;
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

    /// The string value of `"key"`, decoded. Dependency-free (no serde): the corpus
    /// is flat objects with string values, so a scan for the key plus a JSON-string
    /// decode is enough. Returns `None` if the key is missing or its value is not a
    /// string.
    pub fn string(self, key: &str) -> Option<String> {
        let line = self.0;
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
                    return self.decode_string(i);
                }
                return None; // value is not a string
            }
            from = from + rel + needle.len();
        }
    }

    /// `"key": ["a", "b", …]` decoded; `None` if absent or any element is not a string.
    pub fn string_array(self, key: &str) -> Option<Vec<String>> {
        let bytes = self.0.as_bytes();
        let mut i = self.key_position(key)?;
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
                    out.push(self.decode_string(i)?);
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
    pub fn u64(self, key: &str) -> Option<u64> {
        let rest = self.0[self.key_position(key)?..].trim_start();
        let end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    }

    /// `true` only for a literal `"key": true`; anything else, absent included,
    /// is `false`.
    pub fn bool(self, key: &str) -> bool {
        self.key_position(key)
            .is_some_and(|at| self.0[at..].trim_start().starts_with("true"))
    }

    /// Decode a `"key": [[a, b], [c, d]]` array of integer pairs. The values are
    /// read as a flat run of integers and paired up, so the nesting itself carries
    /// no meaning — an odd trailing number is dropped. Missing key, or anything but
    /// an array of numbers, gives an empty mask, which reads as "train the whole
    /// turn".
    pub fn pairs(self, key: &str) -> Vec<(usize, usize)> {
        let Some(at) = self.key_position(key) else {
            return Vec::new();
        };
        let rest = self.0[at..].trim_start();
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

    /// The `{...}` objects of an array body (`self` starts after its `[`), as
    /// slices. Brace depth is tracked
    /// outside strings only, so a brace inside a message body cannot end an object.
    pub fn objects(self) -> Vec<&'a str> {
        let body = self.0;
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

    /// Decode a JSON string starting at the opening quote at `start`. Handles the
    /// standard escapes (`\" \\ \/ \n \r \t \b \f` and `\uXXXX`, including
    /// surrogate pairs). Returns the decoded string, or `None` if unterminated.
    fn decode_string(self, start: usize) -> Option<String> {
        let bytes = self.0.as_bytes();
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
                            let cp = self.hex4(i + 1)?;
                            i += 4;
                            if (0xD800..=0xDBFF).contains(&cp) {
                                if bytes.get(i + 1) == Some(&b'\\')
                                    && bytes.get(i + 2) == Some(&b'u')
                                {
                                    let lo = self.hex4(i + 3)?;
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
    fn hex4(self, at: usize) -> Option<u32> {
        let bytes = self.0.as_bytes();
        let mut v = 0;
        for k in 0..4 {
            let d = (*bytes.get(at + k)? as char).to_digit(16)?;
            v = v * 16 + d;
        }
        Some(v)
    }
}
