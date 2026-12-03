// Staging shards: filtered records parked on disk, one file per source.

use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};

use crate::config::Result;
use crate::record::Record;

pub struct Shard {
    path: String,
    out: BufWriter<File>,
    offsets: Vec<u64>,
    /// `Record::tokens` of each record, so drawing a mixture reads no record.
    lens: Vec<usize>,
    at: u64,
    pub tokens: usize,
}

impl Shard {
    pub fn create(dir: &str, name: &str) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
        let path = format!("{dir}/{name}.shard");
        let file = File::create(&path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Self {
            path,
            out: BufWriter::new(file),
            offsets: Vec::new(),
            lens: Vec::new(),
            at: 0,
            tokens: 0,
        })
    }

    pub fn push(&mut self, rec: &Record) -> Result<()> {
        let mut buf = Vec::new();
        rec.write_to(&mut buf).map_err(|e| e.to_string())?;
        self.out
            .write_all(&buf)
            .map_err(|e| format!("{}: {e}", self.path))?;
        self.offsets.push(self.at);
        self.at += buf.len() as u64;
        self.lens.push(rec.tokens());
        self.tokens += rec.tokens();
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn into_reader(mut self) -> Result<ShardReader> {
        self.out.flush().map_err(|e| e.to_string())?;
        let file = File::open(&self.path).map_err(|e| format!("{}: {e}", self.path))?;
        Ok(ShardReader {
            path: self.path,
            file: BufReader::with_capacity(1 << 20, file),
            offsets: self.offsets,
            lens: self.lens,
            pos: 0,
        })
    }
}

pub struct ShardReader {
    path: String,
    file: BufReader<File>,
    offsets: Vec<u64>,
    lens: Vec<usize>,
    /// Where the file is positioned: reading records in ascending order never
    /// seeks, which would throw the buffer away.
    pos: u64,
}

impl ShardReader {
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// `Record::tokens` of record `i`, without reading it.
    pub fn tokens(&self, i: usize) -> usize {
        self.lens[i]
    }

    pub fn get(&mut self, i: usize) -> Result<Record> {
        let at = self.offsets[i];
        if at != self.pos {
            self.file
                .seek(SeekFrom::Start(at))
                .map_err(|e| format!("{}: {e}", self.path))?;
        }
        self.pos = u64::MAX;
        let rec = Record::read_from(&mut self.file).map_err(|e| format!("{}: {e}", self.path))?;
        self.pos = self.offsets.get(i + 1).copied().unwrap_or(u64::MAX);
        Ok(rec)
    }

    pub fn remove(self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
