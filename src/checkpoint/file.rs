//! Reading and writing checkpoint files: the header, the tensors, and the
//! optimizer trailer after them.

use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Seek, Write},
    path::Path,
};

use super::{HeaderRead, Header, Malformed, ModelPath, OPTIM_MAGIC, OptimHeader, MAGIC};
use crate::data::bytes::{ReadLe, WriteLe};
use crate::tensor::Tensor;

/// Elements converted per write or read call.
pub(super) const CHUNK: usize = 1 << 18;

/// Writes a checkpoint to `<path>.tmp` and renames it over `path` in
/// [`finish`](Self::finish), so an interrupted save leaves the old file intact.
pub struct Writer {
    w: BufWriter<File>,
    tmp: String,
    path: String,
    left: usize,
    bytes: Vec<u8>,
}

impl Writer {
    pub fn create(path: &str, header: &Header, tensors: usize) -> io::Result<Self> {
        let tmp = format!("{path}.tmp");
        let mut w = BufWriter::new(File::create(&tmp)?);
        header.write(&mut w, tensors)?;
        Ok(Self {
            w,
            tmp,
            path: path.to_string(),
            left: tensors,
            bytes: Vec::with_capacity(CHUNK * 4),
        })
    }

    pub fn tensor(&mut self, dims: &[usize], data: &[f32]) -> io::Result<()> {
        if self.left == 0 {
            return Err("more tensors written than the header declares".malformed());
        }
        assert_eq!(dims.iter().product::<usize>(), data.len(), "tensor shape/data mismatch");
        self.left -= 1;
        self.w.write_u32(dims.len() as u32)?;
        for &d in dims {
            self.w.write_u64(d as u64)?;
        }
        for chunk in data.chunks(CHUNK) {
            self.bytes.clear();
            self.bytes.extend(chunk.iter().flat_map(|x| x.to_le_bytes()));
            self.w.write_all(&self.bytes)?;
        }
        Ok(())
    }

    /// Start the optimizer trailer after the last tensor; the arenas' moment bytes go
    /// into the returned writer, in `header.arenas` order.
    pub fn optim(&mut self, header: &OptimHeader) -> io::Result<&mut impl Write> {
        if self.left != 0 {
            return Err(format!("{} declared tensors were never written", self.left).malformed());
        }
        header.write(&mut self.w)?;
        Ok(&mut self.w)
    }

    pub fn finish(mut self) -> io::Result<()> {
        if self.left != 0 {
            return Err(format!("{} declared tensors were never written", self.left).malformed());
        }
        self.w.flush()?;
        self.w.get_ref().sync_all()?;
        drop(self.w);
        std::fs::rename(&self.tmp, &self.path)
    }
}

/// A whole checkpoint in host memory: what [`Writer`] would be fed, gathered
/// first so the slow disk write can run off the training thread
/// ([`AsyncSaver`]).
pub struct Snapshot {
    pub header: Header,
    /// Every parameter tensor, in the order the reader expects: dims and data.
    pub tensors: Vec<(Vec<usize>, Vec<f32>)>,
    /// The optimizer trailer: its header and the raw moment bytes that follow it.
    pub optim: Option<(OptimHeader, Vec<u8>)>,
}

impl Snapshot {
    /// Write to `<path>.tmp`, sync, and rename over `path`.
    pub fn write(&self, path: &str) -> io::Result<()> {
        let mut w = Writer::create(path, &self.header, self.tensors.len())?;
        for (dims, data) in &self.tensors {
            w.tensor(dims, data)?;
        }
        if let Some((header, bytes)) = &self.optim {
            w.optim(header)?.write_all(bytes)?;
        }
        w.finish()
    }

    /// Host memory the snapshot holds.
    pub fn bytes(&self) -> usize {
        let params: usize = self.tensors.iter().map(|(_, d)| d.len() * 4).sum();
        params + self.optim.as_ref().map_or(0, |(_, b)| b.len())
    }
}

/// Writes [`Snapshot`]s on a background thread, so training goes on while the
/// file reaches the disk. One write at a time: [`save`](Self::save) first waits
/// for the previous one, which bounds host memory to one snapshot and keeps two
/// writes from sharing a `.tmp` file. Dropping the saver waits for the last write.
#[derive(Default)]
pub struct AsyncSaver {
    pending: Option<std::thread::JoinHandle<bool>>,
}

impl AsyncSaver {
    /// Start writing `snap` to `path`. On success the thread prints
    /// `saved -> path` and then each line of `report`; on failure, the error.
    pub fn save(&mut self, snap: Snapshot, path: &str, report: Vec<String>) {
        let waited = std::time::Instant::now();
        if !self.wait() {
            eprintln!("(the previous checkpoint write failed; writing this one anyway)");
        }
        let waited = waited.elapsed();
        if waited.as_millis() >= 100 {
            println!("  waited {waited:.1?} for the previous checkpoint write");
        }
        let path = path.to_string();
        let handle = std::thread::Builder::new()
            .name("checkpoint-writer".into())
            .spawn(move || {
                let start = std::time::Instant::now();
                let mb = snap.bytes() as f64 / 1e6;
                match snap.write(&path) {
                    Ok(()) => {
                        println!("saved -> {path} ({mb:.0} MB in {:.1?})", start.elapsed());
                        for line in report {
                            println!("{line}");
                        }
                        true
                    }
                    Err(e) => {
                        eprintln!("save to {path} failed: {e}");
                        false
                    }
                }
            })
            .expect("spawn checkpoint writer");
        self.pending = Some(handle);
    }

    /// Block until the write in flight, if any, is on disk. False if it failed.
    pub fn wait(&mut self) -> bool {
        match self.pending.take() {
            Some(h) => h.join().unwrap_or(false),
            None => true,
        }
    }
}

impl Drop for AsyncSaver {
    fn drop(&mut self) {
        self.wait();
    }
}

pub struct Reader {
    r: BufReader<File>,
    pub header: Header,
    left: usize,
    bytes: Vec<u8>,
}

impl Reader {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let (header, left) = Header::read(&mut r)?;
        Ok(Self {
            r,
            header,
            left,
            bytes: Vec::new(),
        })
    }

    /// Tensors not read yet.
    pub fn remaining(&self) -> usize {
        self.left
    }

    /// The next tensor's shape, then its data into `out` (resized to fit).
    fn next_raw(&mut self, out: &mut Vec<f32>) -> io::Result<Vec<usize>> {
        if self.left == 0 {
            return Err("checkpoint has fewer tensors than the model".malformed());
        }
        self.left -= 1;
        let rank = self.r.read_u32()? as usize;
        if rank > crate::tensor::MAX_RANK {
            return Err(format!("tensor rank {rank}").malformed());
        }
        let dims = (0..rank).map(|_| self.r.read_size()).collect::<io::Result<Vec<_>>>()?;
        let n: usize = dims.iter().product();
        out.clear();
        out.reserve(n);
        let mut done = 0;
        while done < n {
            let k = (n - done).min(CHUNK);
            self.bytes.resize(k * 4, 0);
            self.r.read_exact(&mut self.bytes)?;
            out.extend(self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
            done += k;
        }
        Ok(dims)
    }

    /// The next tensor into `out`, which must be shaped `dims`.
    pub fn next_into(&mut self, dims: &[usize], out: &mut Vec<f32>) -> io::Result<()> {
        let index = self.left;
        let got = self.next_raw(out)?;
        if got != dims {
            return Err(format!(
                "tensor {} from the end is {got:?} in the checkpoint, the model expects {dims:?}",
                index
            ).malformed());
        }
        Ok(())
    }

    /// The next tensor's shape, its data skipped.
    pub fn skip(&mut self) -> io::Result<Vec<usize>> {
        if self.left == 0 {
            return Err("no tensors left".malformed());
        }
        self.left -= 1;
        let rank = self.r.read_u32()? as usize;
        if rank > crate::tensor::MAX_RANK {
            return Err(format!("tensor rank {rank}").malformed());
        }
        let dims = (0..rank).map(|_| self.r.read_size()).collect::<io::Result<Vec<_>>>()?;
        let bytes = dims.iter().product::<usize>() * 4;
        self.r.seek_relative(bytes as i64)?;
        Ok(dims)
    }

    pub fn next_tensor(&mut self) -> io::Result<Tensor> {
        let mut data = Vec::new();
        let dims = self.next_raw(&mut data)?;
        Ok(Tensor::new(&dims, data))
    }

    /// Skip every tensor not read yet.
    pub fn skip_rest(&mut self) -> io::Result<()> {
        while self.left > 0 {
            self.skip()?;
        }
        Ok(())
    }

    /// After the last tensor: the optimizer trailer's header, with the reader
    /// positioned at the first arena's moment bytes, or `None` at the end of the file.
    pub fn optim(&mut self) -> io::Result<Option<OptimHeader>> {
        if self.left != 0 {
            return Err(format!("{} checkpoint tensors left unread", self.left).malformed());
        }
        let mut magic = [0u8; 4];
        let mut got = 0;
        while got < 4 {
            match self.r.read(&mut magic[got..])? {
                0 => break,
                k => got += k,
            }
        }
        match got {
            0 => Ok(None),
            4 if magic == OPTIM_MAGIC => OptimHeader::read(&mut self.r).map(Some),
            _ => Err("trailing bytes after the last tensor".malformed()),
        }
    }

    /// The reader the optimizer trailer's moment bytes come from.
    pub fn raw(&mut self) -> &mut impl Read {
        &mut self.r
    }

    /// Errors unless every tensor was read and what follows the last one is nothing
    /// or an optimizer trailer, which is not read.
    pub fn finish(mut self) -> io::Result<()> {
        self.optim().map(drop)
    }
}

impl ModelPath<'_> {
    /// Whether the file starts with the v2 magic. A file too short to hold one is not v2.
    pub fn is_v2(self) -> io::Result<bool> {
        let mut magic = [0; 4];
        match File::open(self.0)?.read_exact(&mut magic) {
            Ok(()) => Ok(magic == MAGIC),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Cut the optimizer trailer off the checkpoint, leaving the parameters
    /// only. Returns the bytes removed; 0 when there was no trailer.
    pub fn strip_optim(self) -> io::Result<u64> {
        let path = self.0;
        let mut r = Reader::open(path)?;
        r.skip_rest()?;
        let end = r.r.stream_position()?;
        if r.optim()?.is_none() {
            return Ok(0);
        }
        drop(r);
        let f = std::fs::OpenOptions::new().write(true).open(path)?;
        let len = f.metadata()?.len();
        f.set_len(end)?;
        f.sync_all()?;
        Ok(len - end)
    }
}
