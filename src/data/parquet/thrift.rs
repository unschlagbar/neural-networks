//! The Thrift compact protocol, as far as the parquet footer and page headers need it.

use super::Result;

pub(super) const T_BOOL_TRUE: u8 = 1;

pub(super) const T_BOOL_FALSE: u8 = 2;

pub(super) const T_I8: u8 = 3;

pub(super) const T_I16: u8 = 4;

pub(super) const T_I32: u8 = 5;

pub(super) const T_I64: u8 = 6;

pub(super) const T_DOUBLE: u8 = 7;

pub(super) const T_BINARY: u8 = 8;

pub(super) const T_LIST: u8 = 9;

pub(super) const T_SET: u8 = 10;

pub(super) const T_MAP: u8 = 11;

pub(super) const T_STRUCT: u8 = 12;

pub(super) struct Thrift<'a> {
    pub(super) buf: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Thrift<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(super) fn byte(&mut self) -> Result<u8> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| "truncated thrift metadata".to_string())?;
        self.pos += 1;
        Ok(b)
    }

    pub(super) fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        let mut shift = 0;
        loop {
            let b = self.byte()?;
            out |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift > 63 {
                return Err("varint too long".into());
            }
        }
    }

    pub(super) fn zigzag(&mut self) -> Result<i64> {
        let n = self.varint()?;
        Ok(((n >> 1) as i64) ^ -((n & 1) as i64))
    }

    pub(super) fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.varint()? as usize;
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| "truncated thrift string".to_string())?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// List/set header: `(element_count, element_type)`.
    pub(super) fn list_header(&mut self) -> Result<(usize, u8)> {
        let h = self.byte()?;
        let ty = h & 0x0f;
        let mut size = (h >> 4) as usize;
        if size == 15 {
            size = self.varint()? as usize;
        }
        Ok((size, ty))
    }

    /// Next field header inside a struct. Returns `None` at the stop field.
    /// `last_id` carries the running field id for delta-encoded headers.
    pub(super) fn field(&mut self, last_id: &mut i16) -> Result<Option<(i16, u8)>> {
        let h = self.byte()?;
        if h == 0 {
            return Ok(None);
        }
        let ty = h & 0x0f;
        let delta = (h >> 4) as i16;
        let id = if delta == 0 {
            self.zigzag()? as i16
        } else {
            *last_id + delta
        };
        *last_id = id;
        Ok(Some((id, ty)))
    }

    pub(super) fn skip(&mut self, ty: u8) -> Result<()> {
        match ty {
            T_BOOL_TRUE | T_BOOL_FALSE => {}
            T_I8 => {
                self.byte()?;
            }
            T_I16 | T_I32 | T_I64 => {
                self.zigzag()?;
            }
            T_DOUBLE => self.pos += 8,
            T_BINARY => {
                self.bytes()?;
            }
            T_LIST | T_SET => {
                let (n, et) = self.list_header()?;
                for _ in 0..n {
                    self.skip(et)?;
                }
            }
            T_MAP => {
                let n = self.varint()? as usize;
                if n > 0 {
                    let kv = self.byte()?;
                    let (kt, vt) = (kv >> 4, kv & 0x0f);
                    for _ in 0..n {
                        self.skip(kt)?;
                        self.skip(vt)?;
                    }
                }
            }
            T_STRUCT => self.skip_struct()?,
            other => return Err(format!("unknown thrift type {other}")),
        }
        Ok(())
    }

    pub(super) fn skip_struct(&mut self) -> Result<()> {
        let mut id = 0;
        while let Some((_, ty)) = self.field(&mut id)? {
            self.skip(ty)?;
        }
        Ok(())
    }
}
