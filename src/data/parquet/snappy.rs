//! Snappy raw-block decompression.

use super::Result;

/// A snappy raw block being decompressed: the output so far, which back-references
/// copy from.
pub(super) struct Snappy {
    pub(super) out: Vec<u8>,
}

impl Snappy {
    /// Decompress a snappy raw block. Parquet stores pages in the raw (non-framed)
    /// format, so the input starts with the varint uncompressed length.
    pub(super) fn decompress(src: &[u8]) -> Result<Vec<u8>> {
        let mut pos = 0;

        // Preamble: uncompressed length as a varint.
        let mut expect = 0usize;
        let mut shift = 0;
        loop {
            let b = *src
                .get(pos)
                .ok_or_else(|| "snappy: truncated length".to_string())?;
            pos += 1;
            expect |= ((b & 0x7f) as usize) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift > 35 {
                return Err("snappy: bad length varint".into());
            }
        }

        let mut s = Snappy {
            out: Vec::with_capacity(expect),
        };

        while pos < src.len() {
            let tag = src[pos];
            pos += 1;
            match tag & 0x03 {
                // Literal: length is either inline (tag >> 2) or in the next 1..4 bytes.
                0 => {
                    let mut len = (tag >> 2) as usize;
                    if len >= 60 {
                        let extra = len - 59;
                        if pos + extra > src.len() {
                            return Err("snappy: truncated literal length".into());
                        }
                        let mut v = 0usize;
                        for i in 0..extra {
                            v |= (src[pos + i] as usize) << (8 * i);
                        }
                        pos += extra;
                        len = v;
                    }
                    len += 1;
                    if pos + len > src.len() {
                        return Err("snappy: truncated literal".into());
                    }
                    s.out.extend_from_slice(&src[pos..pos + len]);
                    pos += len;
                }
                // Copy with a 1-byte offset extension (length 4..11).
                1 => {
                    if pos >= src.len() {
                        return Err("snappy: truncated copy1".into());
                    }
                    let len = 4 + ((tag >> 2) & 0x07) as usize;
                    let off = (((tag >> 5) as usize) << 8) | src[pos] as usize;
                    pos += 1;
                    s.copy_from_back(off, len)?;
                }
                // Copy with a 2-byte offset.
                2 => {
                    if pos + 2 > src.len() {
                        return Err("snappy: truncated copy2".into());
                    }
                    let len = ((tag >> 2) as usize) + 1;
                    let off = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
                    pos += 2;
                    s.copy_from_back(off, len)?;
                }
                // Copy with a 4-byte offset.
                _ => {
                    if pos + 4 > src.len() {
                        return Err("snappy: truncated copy4".into());
                    }
                    let len = ((tag >> 2) as usize) + 1;
                    let off =
                        u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
                            as usize;
                    pos += 4;
                    s.copy_from_back(off, len)?;
                }
            }
        }

        if s.out.len() != expect {
            return Err(format!(
                "snappy: decompressed {} bytes, header said {expect}",
                s.out.len()
            ));
        }
        Ok(s.out)
    }

    /// Back-reference copy. Overlapping copies are legal and common (that is how
    /// snappy encodes runs), so this copies byte by byte rather than by slice.
    pub(super) fn copy_from_back(&mut self, offset: usize, len: usize) -> Result<()> {
        if offset == 0 || offset > self.out.len() {
            return Err("snappy: copy offset self.out of range".into());
        }
        let start = self.out.len() - offset;
        for i in 0..len {
            let b = self.out[start + i];
            self.out.push(b);
        }
        Ok(())
    }
}
