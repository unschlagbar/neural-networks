//! Parquet's RLE/bit-packed hybrid encoding, used for levels and dictionary indices.

use super::Result;

/// Decoder for parquet's RLE/bit-packing hybrid, used for definition levels and
/// for dictionary indices.
pub(super) struct RleDecoder<'a> {
    pub(super) buf: &'a [u8],
    pub(super) pos: usize,
    pub(super) bit_width: u8,
    /// Values buffered from the current run.
    pub(super) run: Vec<u32>,
    pub(super) run_pos: usize,
}

impl<'a> RleDecoder<'a> {
    /// Bits needed to hold levels up to `max`; parquet packs levels at exactly this
    /// width.
    pub(super) fn level_width(max: u8) -> u8 {
        if max == 0 {
            0
        } else {
            8 - max.leading_zeros() as u8
        }
    }

    /// Decode `count` RLE levels, appending them to `out`.
    pub(super) fn read_levels(
        section: &[u8],
        max_level: u8,
        count: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let mut dec = RleDecoder::new(section, Self::level_width(max_level));
        for _ in 0..count {
            match dec.next()? {
                Some(v) => out.push(v as u8),
                None => return Err("levels: page ended early".into()),
            }
        }
        Ok(())
    }

    /// Count how many of `total` definition levels are at the max level, i.e. how
    /// many values the page actually stores.
    pub(super) fn count_non_null(levels: &[u8], total: usize) -> Result<usize> {
        let mut dec = RleDecoder::new(levels, 1);
        let mut n = 0;
        for _ in 0..total {
            match dec.next()? {
                Some(1) => n += 1,
                Some(_) => {}
                None => break,
            }
        }
        Ok(n)
    }

    pub(super) fn new(buf: &'a [u8], bit_width: u8) -> Self {
        Self {
            buf,
            pos: 0,
            bit_width,
            run: Vec::new(),
            run_pos: 0,
        }
    }

    pub(super) fn varint(&mut self) -> Result<u32> {
        let mut out = 0u32;
        let mut shift = 0;
        loop {
            let b = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| "rle: truncated varint".to_string())?;
            self.pos += 1;
            out |= ((b & 0x7f) as u32) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift > 31 {
                return Err("rle: varint too long".into());
            }
        }
    }

    pub(super) fn next(&mut self) -> Result<Option<u32>> {
        if self.run_pos < self.run.len() {
            let v = self.run[self.run_pos];
            self.run_pos += 1;
            return Ok(Some(v));
        }
        if self.bit_width == 0 {
            return Ok(Some(0));
        }
        if self.pos >= self.buf.len() {
            return Ok(None);
        }

        let header = self.varint()?;
        self.run.clear();
        self.run_pos = 0;

        if header & 1 == 0 {
            let count = (header >> 1) as usize;
            let nbytes = (self.bit_width as usize).div_ceil(8);
            if self.pos + nbytes > self.buf.len() {
                return Err("rle: truncated repeated value".into());
            }
            let mut v = 0u32;
            for i in 0..nbytes {
                v |= (self.buf[self.pos + i] as u32) << (8 * i);
            }
            self.pos += nbytes;
            self.run.resize(count, v);
        } else {
            // Bit-packed run: `header >> 1` groups of 8 values each.
            let groups = (header >> 1) as usize;
            let count = groups * 8;
            let nbytes = groups * self.bit_width as usize;
            if self.pos + nbytes > self.buf.len() {
                return Err("rle: truncated bit-packed run".into());
            }
            let data = &self.buf[self.pos..self.pos + nbytes];
            self.pos += nbytes;
            self.run.reserve(count);
            let width = self.bit_width as usize;
            let mask = if width == 32 {
                u32::MAX
            } else {
                (1u32 << width) - 1
            };
            for i in 0..count {
                let bit = i * width;
                let mut v = 0u64;
                // Values are LSB-first and may straddle byte boundaries.
                for k in 0..(width + (bit % 8)).div_ceil(8) {
                    let idx = bit / 8 + k;
                    if idx < data.len() {
                        v |= (data[idx] as u64) << (8 * k);
                    }
                }
                self.run.push(((v >> (bit % 8)) as u32) & mask);
            }
        }

        if self.run.is_empty() {
            return Ok(None);
        }
        let v = self.run[0];
        self.run_pos = 1;
        Ok(Some(v))
    }
}
