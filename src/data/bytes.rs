//! Little-endian byte primitives shared by the `Sequential` file format and the
//! audio encoder checkpoint, as methods on every reader and writer.

use std::io::{self, Read, Write};

use iron_oxide::collections::Matrix;

/// Little-endian reads.
pub trait ReadLe: Read {
    fn read_u8(&mut self) -> io::Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> io::Result<f32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    /// u32 length, then that many f32.
    fn read_f32_vec(&mut self) -> io::Result<Box<[f32]>> {
        let len = self.read_u32()? as usize;
        (0..len).map(|_| self.read_f32()).collect()
    }

    fn read_matrix(&mut self) -> io::Result<Matrix> {
        let rows = self.read_u32()? as usize;
        let cols = self.read_u32()? as usize;
        let flat = self.read_f32_vec()?;
        Ok(Matrix::from_box(flat, rows, cols))
    }

    /// u32 byte count, then UTF-8.
    fn read_string(&mut self) -> io::Result<String> {
        let len = self.read_u32()? as usize;
        let mut bytes = vec![0u8; len];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

impl<R: Read + ?Sized> ReadLe for R {}

/// Little-endian writes, the inverse of [`ReadLe`].
pub trait WriteLe: Write {
    fn write_u8(&mut self, v: u8) -> io::Result<()> {
        self.write_all(&[v])
    }

    fn write_u32(&mut self, v: u32) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> io::Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_f32(&mut self, v: f32) -> io::Result<()> {
        self.write_all(&v.to_bits().to_le_bytes())
    }

    fn write_f32_slice(&mut self, s: &[f32]) -> io::Result<()> {
        self.write_u32(s.len() as u32)?;
        for &v in s {
            self.write_f32(v)?;
        }
        Ok(())
    }

    fn write_matrix(&mut self, m: &Matrix) -> io::Result<()> {
        self.write_u32(m.rows() as u32)?;
        self.write_u32(m.cols() as u32)?;
        self.write_f32_slice(m.as_slice())
    }

    fn write_string(&mut self, s: &str) -> io::Result<()> {
        self.write_u32(s.len() as u32)?;
        self.write_all(s.as_bytes())
    }
}

impl<W: Write + ?Sized> WriteLe for W {}

/// The error a file that does not parse reports.
pub trait Malformed {
    fn malformed(self) -> io::Error;
}

impl Malformed for &str {
    fn malformed(self) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, self)
    }
}

impl Malformed for String {
    fn malformed(self) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, self)
    }
}
