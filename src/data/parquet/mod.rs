//! Minimal parquet reader: just enough to stream one BYTE_ARRAY column out of a
//! corpus file, one row group at a time.

mod chunk;
mod meta;
mod rle;
mod snappy;
mod thrift;

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

use meta::FileMeta;

pub type Result<T> = std::result::Result<T, String>;

/// Rows of a repeated group: `rows[row][element][leaf]`. See
/// [`ParquetColumnReader::next_row_group_lists`].
pub type ListRows = Vec<Vec<Vec<Vec<u8>>>>;

/// Streams one or more BYTE_ARRAY columns out of a parquet file, one row group
/// at a time. Row groups are the natural unit: each is independently encoded
/// and, in the corpora we train on, is a few MB — small enough to hold, large
/// enough that per-group overhead is irrelevant.
pub struct ParquetColumnReader {
    file: File,
    meta: FileMeta,
    next_group: usize,
}

impl ParquetColumnReader {
    /// Open `path` and prepare to read `column`. Fails if the column is missing,
    /// nested, or not a BYTE_ARRAY.
    pub fn open(path: &str, column: &str) -> Result<Self> {
        Self::open_columns(path, &[column])
    }

    /// Open `path` and prepare to read several columns together. Each call to
    /// `next_row_group_columns` then returns one `Vec` per column, aligned by
    /// row.
    pub fn open_columns(path: &str, columns: &[&str]) -> Result<Self> {
        assert!(!columns.is_empty(), "need at least one column");
        let mut file = File::open(path).map_err(|e| format!("could not open {path:?}: {e}"))?;
        let size = file
            .metadata()
            .map_err(|e| format!("could not stat {path:?}: {e}"))?
            .len();
        if size < 12 {
            return Err(format!("{path:?} is too small to be a parquet file"));
        }

        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)
            .map_err(|e| format!("could not read {path:?}: {e}"))?;
        if &magic != b"PAR1" {
            return Err(format!("{path:?} is not a parquet file (bad header magic)"));
        }

        let mut tail = [0u8; 8];
        file.seek(SeekFrom::End(-8))
            .and_then(|_| file.read_exact(&mut tail))
            .map_err(|e| format!("could not read {path:?} footer: {e}"))?;
        if &tail[4..] != b"PAR1" {
            return Err(format!("{path:?} is not a parquet file (bad footer magic)"));
        }
        let meta_len = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
        if meta_len + 8 > size {
            return Err(format!(
                "{path:?}: footer length {meta_len} exceeds file size"
            ));
        }

        let mut meta_buf = vec![0u8; meta_len as usize];
        file.seek(SeekFrom::Start(size - 8 - meta_len))
            .and_then(|_| file.read_exact(&mut meta_buf))
            .map_err(|e| format!("could not read {path:?} metadata: {e}"))?;

        let meta = FileMeta::parse(&meta_buf, columns).map_err(|e| format!("{path:?}: {e}"))?;

        Ok(Self {
            file,
            meta,
            next_group: 0,
        })
    }

    pub fn num_rows(&self) -> i64 {
        self.meta.num_rows
    }

    pub fn num_row_groups(&self) -> usize {
        self.meta.chunks.len()
    }

    /// Restart from the first row group.
    pub fn rewind(&mut self) {
        self.next_group = 0;
    }

    /// Continue from row group `group`, so a random row costs one group's
    /// decode rather than every group before it.
    pub fn seek_row_group(&mut self, group: usize) {
        self.next_group = group.min(self.meta.chunks.len());
    }

    /// Decode the next row group's values for the first requested column.
    /// Returns `None` at the end of the file. Null entries are skipped, so the
    /// result may be shorter than the group's row count.
    pub fn next_row_group(&mut self) -> Result<Option<Vec<Vec<u8>>>> {
        Ok(self
            .next_row_group_columns()?
            .map(|mut cols| cols.swap_remove(0)))
    }

    /// Decode the next row group for every requested column, in the order they
    /// were passed to `open_columns`. Returns `None` at the end of the file.
    pub fn next_row_group_columns(&mut self) -> Result<Option<Vec<Vec<Vec<u8>>>>> {
        let Some(group) = self.meta.chunks.get(self.next_group).cloned() else {
            return Ok(None);
        };
        let index = self.next_group;
        self.next_group += 1;

        let mut out = Vec::with_capacity(group.len());
        for (col, chunk) in group.into_iter().enumerate() {
            out.push(
                self.decode_chunk(
                    &chunk,
                    self.meta.max_def_levels[col],
                    self.meta.max_rep_levels[col],
                    index,
                )?
                .values,
            );
        }
        Ok(Some(out))
    }

    /// Decode a row group whose columns are the leaves of one repeated group —
    /// the shape every chat corpus uses (`messages: list<struct<role, content>>`).
    pub fn next_row_group_lists(&mut self) -> Result<Option<ListRows>> {
        let Some(group) = self.meta.chunks.get(self.next_group).cloned() else {
            return Ok(None);
        };
        let index = self.next_group;
        self.next_group += 1;

        let mut cols = Vec::with_capacity(group.len());
        for (col, chunk) in group.into_iter().enumerate() {
            let max_rep = self.meta.max_rep_levels[col];
            if max_rep == 0 {
                return Err(format!(
                    "column {} is not inside a repeated group; read it with \
                     next_row_group_columns",
                    col
                ));
            }
            cols.push(self.decode_chunk(&chunk, self.meta.max_def_levels[col], max_rep, index)?);
        }

        let slots = cols[0].reps.len();
        for (i, c) in cols.iter().enumerate() {
            if c.reps.len() != slots {
                return Err(format!(
                    "leaf {i} has {} slots but leaf 0 has {slots}: the columns of \
                     one group must share their nesting",
                    c.reps.len()
                ));
            }
        }

        let max_defs: Vec<u8> = (0..cols.len())
            .map(|c| self.meta.max_def_levels[c])
            .collect();
        let mut taken = vec![0usize; cols.len()];
        let mut rows: ListRows = Vec::new();
        for slot in 0..slots {
            if cols[0].reps[slot] == 0 {
                rows.push(Vec::new());
            }
            let Some(row) = rows.last_mut() else {
                return Err("first slot has repetition level > 0".into());
            };
            if cols[0].defs[slot] < max_defs[0] {
                continue;
            }
            let mut element = Vec::with_capacity(cols.len());
            for (c, col) in cols.iter().enumerate() {
                let present = col.defs[slot] >= max_defs[c];
                let value = if present {
                    let v = col
                        .values
                        .get(taken[c])
                        .ok_or_else(|| format!("leaf {c}: ran out of values at slot {slot}"))?
                        .clone();
                    taken[c] += 1;
                    v
                } else {
                    Vec::new()
                };
                element.push(value);
            }
            row.push(element);
        }
        Ok(Some(rows))
    }
}

#[cfg(test)]
#[path = "../../tests/parquet.rs"]
mod tests;
