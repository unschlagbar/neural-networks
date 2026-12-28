//! Speech decoder checkpoints: the configuration, the feature statistics and
//! voices it was trained under, then every parameter in `param_slots` order.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

use super::cfg::SpeechCfg;
use super::decoder::SpeechDecoder;
use crate::audio::frontend::FeatureStats;
use crate::data::bytes::{ReadLe, WriteLe};
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;

/// "SPD1".
const MAGIC: u32 = 0x5350_4431;

pub struct SpeechCheckpoint {
    pub step: u64,
    pub stats: FeatureStats,
    /// The voice behind each row of the voice table.
    pub voices: Vec<String>,
}

impl SpeechDecoder {
    /// Writes through a temporary file, so an interrupted save leaves the
    /// previous one intact. Optimizer moments are not saved.
    pub fn save(&mut self, gpu: &Gpu, path: &str, ck: &SpeechCheckpoint) -> io::Result<()> {
        let tmp = format!("{path}.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            w.write_u32(MAGIC)?;
            for f in self.cfg.fields() {
                w.write_u32(f as u32)?;
            }
            w.write_u64(ck.step)?;
            w.write_f32_slice(&ck.stats.mean)?;
            w.write_f32_slice(&ck.stats.std)?;
            w.write_u32(ck.voices.len() as u32)?;
            for v in &ck.voices {
                w.write_u32(v.len() as u32)?;
                w.write_all(v.as_bytes())?;
            }
            let slots = self.param_slots();
            w.write_u32(slots.len() as u32)?;
            for slot in slots {
                w.write_f32_slice(&slot.param.to_host(gpu).data)?;
            }
            w.flush()?;
        }
        std::fs::rename(tmp, path)
    }

    pub fn load(gpu: &Gpu, path: &str) -> io::Result<(Self, SpeechCheckpoint)> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
        let mut r = BufReader::new(File::open(path)?);
        let r: &mut dyn Read = &mut r;
        if r.read_u32()? != MAGIC {
            return Err(bad("not a speech decoder checkpoint".into()));
        }
        let mut fields = [0usize; 11];
        for f in fields.iter_mut() {
            *f = r.read_u32()? as usize;
        }
        let step = r.read_u64()?;
        let stats = FeatureStats {
            mean: r.read_f32_vec()?.into_vec(),
            std: r.read_f32_vec()?.into_vec(),
        };
        let n = r.read_u32()? as usize;
        let mut voices = Vec::with_capacity(n);
        for _ in 0..n {
            let mut bytes = vec![0; r.read_u32()? as usize];
            r.read_exact(&mut bytes)?;
            voices.push(String::from_utf8(bytes).map_err(|e| bad(e.to_string()))?);
        }
        let mut dec = Self::new(gpu, SpeechCfg::from_fields(fields));
        let mut slots = dec.param_slots();
        let count = r.read_u32()? as usize;
        if count != slots.len() {
            return Err(bad(format!("{count} tensors, the configured decoder has {}", slots.len())));
        }
        for (i, slot) in slots.iter_mut().enumerate() {
            let data = r.read_f32_vec()?.into_vec();
            if data.len() != slot.param.len() {
                return Err(bad(format!("tensor {i}: {} values, expected {}", data.len(), slot.param.len())));
            }
            let host = GTensor::from_host(gpu, &Tensor::new(slot.param.dims(), data));
            slot.param.copy_from(gpu, &host);
        }
        drop(slots);
        Ok((dec, SpeechCheckpoint { step, stats, voices }))
    }
}
