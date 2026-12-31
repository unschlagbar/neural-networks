//! The `Sequential` file format: an `NNM1` container holding one stack blob.

use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
};

use super::Sequential;
use super::layer::NnLayer;
use super::layers::{
    causal_conv1d::CausalConv1dLayer, dropout::DropoutLayer, embedding::EmbeddingLayer,
    linear::LinearLayer, linear_nb::LinearNBLayer, lstm::LSTMLayer, rms_norm::RMSNorm,
    silu_dense::SiluDenseLayer, slstm::SLSTMLayer, soft_cap::SoftCapLayer, swiglu::SwiGluLayer,
};
use crate::data::bytes::{Malformed, ReadLe, WriteLe};

pub const MAGIC: u32 = 0x4E4E_4D31;
pub const VERSION: u8 = 2;
const MIN_VERSION: u8 = 1;
const KIND_FLAT: u8 = 0;
const KIND_HIERARCHICAL: u8 = 1;

pub const STACK_MAGIC: u32 = 0x4E4E_4657;
pub const STACK_VERSION: u8 = 2;

const SECTION: &str = "model";

impl Sequential {
    /// Write the container atomically: temp file, then rename.
    pub fn save(&self, path: &str) -> io::Result<()> {
        if let Some(dir) = std::path::Path::new(path).parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = format!("{path}.tmp");
        let mut w = BufWriter::new(File::create(&tmp)?);
        self.write_to(&mut w)?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)
    }

    pub fn load(path: &str) -> io::Result<Self> {
        Self::read_from(&mut BufReader::new(File::open(path)?))
    }

    pub fn write_to(&self, w: &mut dyn Write) -> io::Result<()> {
        w.write_u32(MAGIC)?;
        w.write_u8(VERSION)?;
        w.write_u8(KIND_FLAT)?;
        w.write_u32(1)?;
        w.write_string(SECTION)?;
        self.write_stack(w)
    }

    pub fn read_from(r: &mut dyn Read) -> io::Result<Self> {
        if r.read_u32()? != MAGIC {
            return Err("not an NNM1 model file (wrong magic)".malformed());
        }
        let version = r.read_u8()?;
        if !(MIN_VERSION..=VERSION).contains(&version) {
            return Err(format!(
                "unsupported NNM1 version {version} (this build reads {MIN_VERSION}..={VERSION})"
            )
            .malformed());
        }
        match r.read_u8()? {
            KIND_FLAT => {}
            KIND_HIERARCHICAL => {
                return Err(
                    "a hierarchical NNM1 model; this build reads that model as v2 only".malformed(),
                );
            }
            o => return Err(format!("unknown model kind tag {o}").malformed()),
        }
        let n = r.read_u32()? as usize;
        let mut found = None;
        for _ in 0..n {
            let name = r.read_string()?;
            let stack = Self::load_stack(r)?;
            if name == SECTION {
                found = Some(stack);
            }
        }
        found.ok_or_else(|| format!("missing section {SECTION:?}").malformed())
    }

    /// Write the layers as a stack blob (no container).
    pub fn write_stack(&self, w: &mut dyn Write) -> io::Result<()> {
        w.write_u32(STACK_MAGIC)?;
        w.write_u8(STACK_VERSION)?;
        w.write_u32(self.layers.len() as u32)?;
        for layer in &self.layers {
            w.write_u8(layer.layer_tag())?;
            w.write_u32(layer.input_size() as u32)?;
            w.write_u32(layer.output_size() as u32)?;
        }
        for layer in &self.layers {
            layer.save(w)?;
        }
        Ok(())
    }

    /// Read a stack blob written by [`write_stack`](Self::write_stack).
    pub fn load_stack(r: &mut dyn Read) -> io::Result<Self> {
        if r.read_u32()? != STACK_MAGIC {
            return Err("wrong stack magic number".malformed());
        }
        if r.read_u8()? != STACK_VERSION {
            return Err("unknown stack version".malformed());
        }
        let n = r.read_u32()? as usize;
        let arch = (0..n)
            .map(|_| Ok((r.read_u8()?, r.read_u32()? as usize, r.read_u32()? as usize)))
            .collect::<io::Result<Vec<_>>>()?;
        let mut layers = Vec::with_capacity(n);
        for (tag, input, output) in arch {
            if let Some(layer) = Self::load_layer(r, tag, input, output)? {
                layers.push(layer);
            }
        }
        Ok(Self::from_layers(layers))
    }

    /// One layer of tag `tag`, or `None` for a legacy layer that is read and dropped.
    fn load_layer(
        r: &mut dyn Read,
        tag: u8,
        input: usize,
        output: usize,
    ) -> io::Result<Option<Box<dyn NnLayer>>> {
        let layer: Box<dyn NnLayer> = match tag {
            0 => {
                let (wf, wi, wc, wo, b) = (
                    r.read_matrix()?,
                    r.read_matrix()?,
                    r.read_matrix()?,
                    r.read_matrix()?,
                    r.read_matrix()?,
                );
                let (h_init, c_init) = (r.read_f32_vec()?, r.read_f32_vec()?);
                Box::new(LSTMLayer::from_loaded(
                    input, output, wf, wi, wc, wo, b, h_init, c_init,
                ))
            }
            3 => Box::new(LinearNBLayer::from_loaded(input, output, r.read_matrix()?)),
            // A legacy softmax layer: its size field is consumed and the layer dropped.
            4 => {
                r.read_u32()?;
                return Ok(None);
            }
            5 => {
                let (wz, wi, wf, wo) = (
                    r.read_matrix()?,
                    r.read_matrix()?,
                    r.read_matrix()?,
                    r.read_matrix()?,
                );
                let (bz, bi, bf, bo) = (
                    r.read_f32_vec()?,
                    r.read_f32_vec()?,
                    r.read_f32_vec()?,
                    r.read_f32_vec()?,
                );
                let (h_init, c_init) = (r.read_f32_vec()?, r.read_f32_vec()?);
                Box::new(SLSTMLayer::from_loaded(
                    input, output, wz, wi, wf, wo, bz, bi, bf, bo, h_init, c_init,
                ))
            }
            6 => Box::new(DropoutLayer::new(input, r.read_f32()?)),
            7 => {
                let w = r.read_matrix()?;
                Box::new(EmbeddingLayer::from_loaded(w.rows(), w.cols(), w))
            }
            9 => Box::new(RMSNorm::from_loaded(input, r.read_f32_vec()?)),
            10 => Box::new(SiluDenseLayer::from_loaded(
                input,
                output,
                r.read_matrix()?,
                r.read_f32_vec()?,
            )),
            12 => {
                let (i, o) = (r.read_u32()? as usize, r.read_u32()? as usize);
                Box::new(LinearLayer::from_loaded(
                    i,
                    o,
                    r.read_matrix()?,
                    r.read_f32_vec()?,
                ))
            }
            15 => {
                let kernel = r.read_u32()? as usize;
                Box::new(CausalConv1dLayer::from_loaded(
                    input,
                    kernel,
                    r.read_matrix()?,
                    r.read_f32_vec()?,
                ))
            }
            17 => Box::new(SoftCapLayer::new(input, r.read_f32()?)),
            18 => Box::new(SwiGluLayer::from_loaded(
                input,
                output,
                r.read_matrix()?,
                r.read_f32_vec()?,
            )),
            o => return Err(format!("unknown layer tag {o}").malformed()),
        };
        Ok(Some(layer))
    }
}
#[cfg(test)]
#[path = "../tests/sequential/io.rs"]
mod tests;
