//! Checkpoint format v2.

mod file;
mod progress;
mod seen;

use std::{
    io::{self, Read, Write},
    path::Path,
};

use crate::data::bytes::{Malformed, ReadLe, WriteLe};

pub use file::{AsyncSaver, Reader, Snapshot, Writer};
pub use progress::{Cursor, Progress, Value};
pub use seen::{Compact, Seen};

pub const MAGIC: [u8; 4] = *b"HCK2";
pub const VERSION: u32 = 2;
/// Opens the optional trailer after the last tensor: the AdamW state of a training
/// run. Readers that only want the parameters never read past the tensors.
pub const OPTIM_MAGIC: [u8; 4] = *b"ADM1";

/// One parameter arena's extent in the optimizer trailer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaExtent {
    pub decay_end: u64,
    pub step_end: u64,
}

/// The optimizer trailer's header: the AdamW step `t` the moments belong to, and each
/// arena's extent. The arenas' raw moment bytes follow in the same order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimHeader {
    pub t: u64,
    pub arenas: Vec<ArenaExtent>,
}

impl OptimHeader {
    fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(&OPTIM_MAGIC)?;
        w.write_u64(self.t)?;
        w.write_u64(self.arenas.len() as u64)?;
        for a in &self.arenas {
            w.write_u64(a.decay_end)?;
            w.write_u64(a.step_end)?;
        }
        Ok(())
    }

    /// The rest of the header, after the magic.
    fn read(r: &mut impl Read) -> io::Result<Self> {
        let t = r.read_u64()?;
        let n = r.read_size()?;
        if n > 64 {
            return Err(format!("{n} arenas in the optimizer trailer").malformed());
        }
        let arenas = (0..n)
            .map(|_| {
                Ok(ArenaExtent {
                    decay_end: r.read_u64()?,
                    step_end: r.read_u64()?,
                })
            })
            .collect::<io::Result<_>>()?;
        Ok(Self { t, arenas })
    }
}

/// The hierarchical model's widths and block counts. The kind of every block is
/// [`Layout`]'s; [`Layout::standard`] is the pattern a new model is built with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelCfg {
    pub vocab: usize,
    /// char/context hidden (tied embedding + decoder width)
    pub hc: usize,
    /// backbone width
    pub wh: usize,
    pub enc_blocks: usize,
    pub bb_blocks: usize,
    pub dec_blocks: usize,
    /// backbone mLSTM / KronLSTM heads
    pub heads: usize,
    pub dqk: usize,
    pub w_token: usize,
    pub cap: f32,
}

impl ModelCfg {
    /// The model `config.rs` describes, for a new run.
    pub fn configured(vocab: usize, w_token: usize) -> Self {
        use crate::config::{CHAR_HIDDEN, LOGIT_SOFTCAP, WORD_BLOCKS, WORD_HEADS, WORD_HIDDEN};
        let heads = WORD_HEADS;
        Self {
            vocab,
            hc: CHAR_HIDDEN,
            wh: WORD_HIDDEN,
            enc_blocks: 4,
            bb_blocks: WORD_BLOCKS,
            dec_blocks: 4,
            heads,
            dqk: WORD_HIDDEN / heads,
            w_token,
            cap: LOGIT_SOFTCAP,
        }
    }
}

/// mLSTM heads in the encoder and decoder; their `dqk` is `hc / CHAR_HEADS`.
pub const CHAR_HEADS: usize = 16;

/// One residual block's cell. Stored as a one-byte tag plus its arguments, so a new
/// cell is a new tag, not a new format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    SLstm,
    MLstm { heads: usize, dqk: usize },
    /// KronLSTM (arXiv 2610.26834), head width `hidden / heads`. `silu`: q, k, v go
    /// through SiLU before their L2 norm, as in the reference (tag 3); tag 2 is the
    /// cell without it.
    KronLstm { heads: usize, silu: bool },
}

impl BlockKind {
    fn write(self, w: &mut impl Write) -> io::Result<()> {
        let (tag, args): (u8, &[usize]) = match self {
            BlockKind::SLstm => (0, &[]),
            BlockKind::MLstm { heads, dqk } => (1, &[heads, dqk]),
            BlockKind::KronLstm { heads, silu } => (if silu { 3 } else { 2 }, &[heads]),
        };
        w.write_all(&[tag, args.len() as u8])?;
        for &a in args {
            w.write_u64(a as u64)?;
        }
        Ok(())
    }

    fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut head = [0; 2];
        r.read_exact(&mut head)?;
        let [tag, n] = head;
        let args = (0..n).map(|_| r.read_size()).collect::<io::Result<Vec<_>>>()?;
        match (tag, args.as_slice()) {
            (0, []) => Ok(BlockKind::SLstm),
            (1, &[heads, dqk]) => Ok(BlockKind::MLstm { heads, dqk }),
            (2, &[heads]) => Ok(BlockKind::KronLstm { heads, silu: false }),
            (3, &[heads]) => Ok(BlockKind::KronLstm { heads, silu: true }),
            _ => Err(format!("unknown block kind {tag} with {n} arguments").malformed()),
        }
    }
}

/// A checkpoint's path, as the modes take it.
#[derive(Clone, Copy)]
pub struct ModelPath<'a>(pub &'a str);

impl<'a> ModelPath<'a> {
    /// The file name, which names the model's logs; `model` when there is none.
    pub fn name(self) -> &'a str {
        Path::new(self.0)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
    }
}

/// The cell of every block, per stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub encoder: Vec<BlockKind>,
    pub backbone: Vec<BlockKind>,
    pub decoder: Vec<BlockKind>,
}

impl Layout {
    /// Each stage's blocks, one letter per block as `config::tiny::Arch` spells
    /// them: `s` sLSTM, `m` mLSTM, `k` KronLSTM, `K` KronLSTM without SiLU.
    pub fn letters(&self) -> [String; 3] {
        let spell = |blocks: &[BlockKind]| -> String {
            blocks
                .iter()
                .map(|k| match k {
                    BlockKind::SLstm => 's',
                    BlockKind::MLstm { .. } => 'm',
                    BlockKind::KronLstm { silu: true, .. } => 'k',
                    BlockKind::KronLstm { silu: false, .. } => 'K',
                })
                .collect()
        };
        [spell(&self.encoder), spell(&self.backbone), spell(&self.decoder)]
    }

    /// Encoder and decoder alternate sLSTM / mLSTM starting with sLSTM; the backbone
    /// is all mLSTM.
    pub fn standard(cfg: &ModelCfg) -> Self {
        let char_m = BlockKind::MLstm {
            heads: CHAR_HEADS,
            dqk: cfg.hc / CHAR_HEADS,
        };
        let alternating =
            |n: usize| (0..n).map(|i| if i % 2 == 0 { BlockKind::SLstm } else { char_m }).collect();
        Self {
            encoder: alternating(cfg.enc_blocks),
            backbone: vec![
                BlockKind::MLstm {
                    heads: cfg.heads,
                    dqk: cfg.dqk,
                };
                cfg.bb_blocks
            ],
            decoder: alternating(cfg.dec_blocks),
        }
    }

    /// `standard` with every backbone block a KronLSTM.
    pub fn kron_backbone(cfg: &ModelCfg) -> Self {
        Self {
            backbone: vec![
                BlockKind::KronLstm {
                    heads: cfg.heads,
                    silu: true,
                };
                cfg.bb_blocks
            ],
            ..Self::standard(cfg)
        }
    }

    /// Whether the model can run this layout under `cfg`: the block counts agree,
    /// and every mLSTM (heads and `dqk`) and KronLSTM (heads) matches what its stage's
    /// scratch is sized for.
    pub fn check(&self, cfg: &ModelCfg) -> Result<(), String> {
        let char_m = (CHAR_HEADS, cfg.hc / CHAR_HEADS);
        for (name, blocks, n, m) in [
            ("encoder", &self.encoder, cfg.enc_blocks, char_m),
            ("backbone", &self.backbone, cfg.bb_blocks, (cfg.heads, cfg.dqk)),
            ("decoder", &self.decoder, cfg.dec_blocks, char_m),
        ] {
            if blocks.len() != n {
                return Err(format!("{name}: {} blocks in the layout, {n} in the config", blocks.len()));
            }
            for (i, b) in blocks.iter().enumerate() {
                if let BlockKind::MLstm { heads, dqk } = *b
                    && (heads, dqk) != m
                {
                    return Err(format!(
                        "{name} block {i}: mLSTM with {heads} heads x {dqk}, the stage runs {} x {}",
                        m.0, m.1
                    ));
                }
                if let BlockKind::KronLstm { heads, .. } = *b
                    && heads != m.0
                {
                    return Err(format!(
                        "{name} block {i}: KronLSTM with {heads} heads, the stage runs {}",
                        m.0
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub cfg: ModelCfg,
    pub layout: Layout,
    pub step: u64,
    pub seen: Seen,
    pub progress: Progress,
}


/// The header's encodings on top of [`ReadLe`]: sizes as u64, and strings
/// prefixed with their u64 length.
trait HeaderRead: ReadLe {
    fn read_size(&mut self) -> io::Result<usize> {
        usize::try_from(self.read_u64()?).map_err(|_| "size does not fit in usize".malformed())
    }

    fn read_header_str(&mut self) -> io::Result<String> {
        let n = self.read_size()?;
        if n > 1 << 16 {
            return Err(format!("string of {n} bytes in the header").malformed());
        }
        let mut b = vec![0; n];
        self.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|_| "header string is not UTF-8".malformed())
    }
}

impl<R: Read + ?Sized> HeaderRead for R {}

/// The writing side of [`HeaderRead`].
trait HeaderWrite: WriteLe {
    fn write_header_str(&mut self, s: &str) -> io::Result<()> {
        self.write_u64(s.len() as u64)?;
        self.write_all(s.as_bytes())
    }
}

impl<W: Write + ?Sized> HeaderWrite for W {}

impl Header {
    fn write(&self, w: &mut impl Write, tensors: usize) -> io::Result<()> {
        let c = &self.cfg;
        w.write_all(&MAGIC)?;
        w.write_u32(VERSION)?;
        for v in [c.vocab, c.hc, c.wh, c.heads, c.dqk, c.w_token] {
            w.write_u64(v as u64)?;
        }
        w.write_u32(c.cap.to_bits())?;
        for stage in [&self.layout.encoder, &self.layout.backbone, &self.layout.decoder] {
            w.write_u64(stage.len() as u64)?;
            for b in stage {
                b.write(w)?;
            }
        }
        w.write_u64(self.step)?;
        let s = &self.seen;
        for v in [
            s.pretrain_chars, s.pretrain_words, s.sft_chars, s.sft_words, s.sft_resp_chars,
            s.sft_resp_words,
        ] {
            w.write_u64(v)?;
        }
        self.progress.write(w)?;
        w.write_u64(tensors as u64)
    }

    /// The header and the tensor count that follows it.
    fn read(r: &mut impl Read) -> io::Result<(Self, usize)> {
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(format!("not a v2 checkpoint (magic {magic:?})").malformed());
        }
        let version = r.read_u32()?;
        if version != VERSION {
            return Err(format!("checkpoint version {version}, expected {VERSION}").malformed());
        }
        let (vocab, hc, wh) = (r.read_size()?, r.read_size()?, r.read_size()?);
        let (heads, dqk, w_token) = (r.read_size()?, r.read_size()?, r.read_size()?);
        let cap = f32::from_bits(r.read_u32()?);
        let mut stage = || -> io::Result<Vec<BlockKind>> {
            let n = r.read_size()?;
            (0..n).map(|_| BlockKind::read(r)).collect()
        };
        let layout = Layout {
            encoder: stage()?,
            backbone: stage()?,
            decoder: stage()?,
        };
        let cfg = ModelCfg {
            vocab,
            hc,
            wh,
            enc_blocks: layout.encoder.len(),
            bb_blocks: layout.backbone.len(),
            dec_blocks: layout.decoder.len(),
            heads,
            dqk,
            w_token,
            cap,
        };
        layout.check(&cfg).map_err(|e| e.malformed())?;
        let step = r.read_u64()?;
        let seen = Seen {
            pretrain_chars: r.read_u64()?,
            pretrain_words: r.read_u64()?,
            sft_chars: r.read_u64()?,
            sft_words: r.read_u64()?,
            sft_resp_chars: r.read_u64()?,
            sft_resp_words: r.read_u64()?,
        };
        let progress = Progress::read(r)?;
        let tensors = r.read_size()?;
        Ok((
            Self {
                cfg,
                layout,
                step,
                seen,
                progress,
            },
            tensors,
        ))
    }
}

#[cfg(test)]
#[path = "../tests/checkpoint.rs"]
mod tests;
