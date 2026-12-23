//! Decoding one column chunk: its pages, levels and values.

use super::meta::{ColumnChunk, PageHeader};
use super::rle::RleDecoder;
use super::{ParquetColumnReader, Result};
use std::io::{Read, Seek, SeekFrom};

pub(super) const CODEC_UNCOMPRESSED: i64 = 0;

pub(super) const CODEC_SNAPPY: i64 = 1;

pub(super) const CODEC_ZSTD: i64 = 6;

pub(super) const PAGE_DICTIONARY: i64 = 2;

pub(super) const PAGE_DATA_V1: i64 = 0;

pub(super) const PAGE_DATA_V2: i64 = 3;

pub(super) const ENC_PLAIN: i64 = 0;

pub(super) const ENC_PLAIN_DICTIONARY: i64 = 2;

pub(super) const ENC_RLE_DICTIONARY: i64 = 8;

/// One decoded column chunk. `values` holds only the slots that are present;
/// `reps`/`defs` hold one level per slot and are filled only for a nested
/// column, where slots and values are not the same thing.
pub(super) struct Column {
    pub(super) values: Vec<Vec<u8>>,
    pub(super) reps: Vec<u8>,
    pub(super) defs: Vec<u8>,
}

impl Column {
    /// How many slots have been decoded — values for a flat column, level
    /// entries for a nested one (where a null or empty list is a slot with no
    /// value).
    pub(super) fn slots(&self, nested: bool) -> usize {
        if nested {
            self.reps.len()
        } else {
            self.values.len()
        }
    }
}

/// What is left of a v1 data page body: level sections, then the values.
pub(super) struct V1Body<'a>(pub(super) &'a [u8]);

impl<'a> V1Body<'a> {
    /// Split the next length-prefixed level section off the front.
    pub(super) fn take_levels(&mut self, what: &str) -> Result<&'a [u8]> {
        let body = &mut self.0;
        if body.len() < 4 {
            return Err(format!("v1 page: truncated {what} levels"));
        }
        let n = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
        if 4 + n > body.len() {
            return Err(format!("v1 page: {what} levels run past page"));
        }
        let section = &body[4..4 + n];
        *body = &body[4 + n..];
        Ok(section)
    }
}

/// BYTE_ARRAY values decoded so far, which a page's values are appended to.
pub(super) struct ByteArrays<'a>(pub(super) &'a mut Vec<Vec<u8>>);

impl ByteArrays<'_> {
    /// Append a PLAIN-encoded BYTE_ARRAY block: a 4-byte little-endian length
    /// followed by that many bytes, repeated.
    pub(super) fn plain(&mut self, data: &[u8], limit: usize) -> Result<()> {
        let out = &mut *self.0;
        let target = out.len() + limit;
        let mut pos = 0;
        while pos + 4 <= data.len() && out.len() < target {
            let len = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 4;
            if pos + len > data.len() {
                return Err("plain: byte array runs past end of page".into());
            }
            out.push(data[pos..pos + len].to_vec());
            pos += len;
        }
        Ok(())
    }

    /// Append `count` values decoded from a page body under `encoding`.
    pub(super) fn decode(
        &mut self,
        encoding: i64,
        body: &[u8],
        count: usize,
        dictionary: &[Vec<u8>],
    ) -> Result<()> {
        match encoding {
            ENC_PLAIN => self.plain(body, count),
            ENC_PLAIN_DICTIONARY | ENC_RLE_DICTIONARY => {
                if dictionary.is_empty() {
                    return Err("dictionary-encoded page with no dictionary page".into());
                }
                let Some((&width, rest)) = body.split_first() else {
                    return Err("dictionary page body is empty".into());
                };
                let mut dec = RleDecoder::new(rest, width);
                for _ in 0..count {
                    let Some(idx) = dec.next()? else { break };
                    let v = dictionary
                        .get(idx as usize)
                        .ok_or_else(|| format!("dictionary index {idx} out of range"))?;
                    self.0.push(v.clone());
                }
                Ok(())
            }
            other => Err(format!(
                "value encoding {other} is not supported (only PLAIN and dictionary)"
            )),
        }
    }
}

impl ParquetColumnReader {
    /// Decode every page of one column chunk into its values.
    pub(super) fn decode_chunk(
        &mut self,
        chunk: &ColumnChunk,
        max_def_level: u8,
        max_rep_level: u8,
        group_index: usize,
    ) -> Result<Column> {
        let start = chunk.start() as u64;
        let len = chunk.total_compressed_size as usize;
        let mut raw = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(start))
            .and_then(|_| self.file.read_exact(&mut raw))
            .map_err(|e| format!("could not read row group {group_index}: {e}"))?;

        let mut dictionary: Vec<Vec<u8>> = Vec::new();
        let mut col = Column {
            values: Vec::with_capacity(chunk.num_values.max(0) as usize),
            reps: Vec::new(),
            defs: Vec::new(),
        };
        let nested = max_rep_level > 0;
        let mut pos = 0usize;

        while pos < raw.len() && (col.slots(nested) as i64) < chunk.num_values {
            let (ph, hdr_len) = PageHeader::parse(&raw[pos..])?;
            pos += hdr_len;
            let clen = ph.compressed_size as usize;
            if pos + clen > raw.len() {
                return Err("page runs past end of row group".into());
            }
            let page = &raw[pos..pos + clen];
            pos += clen;

            match ph.page_type {
                PAGE_DICTIONARY => {
                    let (nv, enc) = ph
                        .dict
                        .ok_or_else(|| "dictionary page without header".to_string())?;
                    if enc != ENC_PLAIN && enc != ENC_PLAIN_DICTIONARY {
                        return Err(format!("dictionary encoding {enc} is not supported"));
                    }
                    let data = chunk.decompress(page, ph.uncompressed_size as usize)?;
                    dictionary.clear();
                    ByteArrays(&mut dictionary).plain(&data, nv.max(0) as usize)?;
                }
                PAGE_DATA_V1 => {
                    let (nv, enc, dle) = ph
                        .v1
                        .ok_or_else(|| "v1 data page without header".to_string())?;
                    let data = chunk.decompress(page, ph.uncompressed_size as usize)?;

                    let mut body = V1Body(&data[..]);
                    if max_rep_level > 0 {
                        let section = body.take_levels("repetition")?;
                        if nested {
                            RleDecoder::read_levels(
                                section,
                                max_rep_level,
                                nv as usize,
                                &mut col.reps,
                            )?;
                        }
                    }
                    let mut non_null = nv as usize;
                    if max_def_level > 0 {
                        if dle != 3 {
                            return Err(format!(
                                "definition level encoding {dle} is not supported (want RLE)"
                            ));
                        }
                        let section = body.take_levels("definition")?;
                        non_null = if nested {
                            let at = col.defs.len();
                            RleDecoder::read_levels(
                                section,
                                max_def_level,
                                nv as usize,
                                &mut col.defs,
                            )?;
                            col.defs[at..]
                                .iter()
                                .filter(|&&d| d == max_def_level)
                                .count()
                        } else {
                            RleDecoder::count_non_null(section, nv as usize)?
                        };
                    }

                    ByteArrays(&mut col.values).decode(enc, body.0, non_null, &dictionary)?;
                }
                PAGE_DATA_V2 => {
                    let (nv, nn, enc, dbl, rbl, compressed) = ph
                        .v2
                        .ok_or_else(|| "v2 data page without header".to_string())?;
                    let (dbl, rbl) = (dbl as usize, rbl as usize);
                    if rbl + dbl > page.len() {
                        return Err("v2 page: level section runs past page".into());
                    }
                    if nested {
                        if max_rep_level > 0 {
                            RleDecoder::read_levels(
                                &page[..rbl],
                                max_rep_level,
                                nv as usize,
                                &mut col.reps,
                            )?;
                        }
                        if max_def_level > 0 {
                            RleDecoder::read_levels(
                                &page[rbl..rbl + dbl],
                                max_def_level,
                                nv as usize,
                                &mut col.defs,
                            )?;
                        }
                    }
                    let value_bytes = &page[rbl + dbl..];
                    let data = if compressed {
                        chunk.decompress(
                            value_bytes,
                            (ph.uncompressed_size as usize).saturating_sub(rbl + dbl),
                        )?
                    } else {
                        value_bytes.to_vec()
                    };
                    let non_null = (nv - nn).max(0) as usize;
                    ByteArrays(&mut col.values).decode(enc, &data, non_null, &dictionary)?;
                }
                // Index pages carry no values.
                _ => {}
            }
        }

        Ok(col)
    }
}
