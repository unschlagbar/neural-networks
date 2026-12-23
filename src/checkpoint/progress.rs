//! The header's progress list: where each training run stands in its data.

use std::io::{self, Read, Write};

use super::{HeaderRead, HeaderWrite, Malformed};
use crate::data::bytes::{ReadLe, WriteLe};

/// One value of the header's progress list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    U64(u64),
    Str(String),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U64(v) => Some(*v),
            Value::Str(_) => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            Value::U64(_) => None,
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Value::U64(v) => write!(f, "{v}"),
            Value::Str(s) => write!(f, "{s:?}"),
        }
    }
}

/// A training run's position in its data, stored in [`Progress`] as the fields
/// `<NAME>.<field>`.
pub trait Cursor: Sized {
    const NAME: &'static str;
    fn fields(&self) -> Vec<(&'static str, Value)>;
    /// `None` if a field is missing or has the wrong type.
    fn from_fields(get: &dyn Fn(&str) -> Option<Value>) -> Option<Self>;
}

/// Where the training runs stand in their data, so an interrupted run resumes
/// there: named values, each run kind under its own [`Cursor::NAME`] prefix.
/// Entries this build does not know are carried through a load and save.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub entries: Vec<(String, Value)>,
}

impl Progress {
    pub fn get<C: Cursor>(&self) -> Option<C> {
        C::from_fields(&|field| {
            let name = format!("{}.{field}", C::NAME);
            self.entries.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone())
        })
    }

    pub fn set<C: Cursor>(&mut self, c: &C) {
        self.clear::<C>();
        for (field, v) in c.fields() {
            self.entries.push((format!("{}.{field}", C::NAME), v));
        }
    }

    pub fn clear<C: Cursor>(&mut self) {
        let prefix = format!("{}.", C::NAME);
        self.entries.retain(|(n, _)| !n.starts_with(&prefix));
    }

    pub(super) fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_u64(self.entries.len() as u64)?;
        for (name, v) in &self.entries {
            w.write_header_str(name)?;
            match v {
                Value::U64(x) => {
                    w.write_all(&[0])?;
                    w.write_u64(*x)?;
                }
                Value::Str(x) => {
                    w.write_all(&[1])?;
                    w.write_header_str(x)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn read(r: &mut impl Read) -> io::Result<Self> {
        let n = r.read_size()?;
        if n > 1 << 12 {
            return Err(format!("{n} progress entries").malformed());
        }
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let name = r.read_header_str()?;
            let mut tag = [0; 1];
            r.read_exact(&mut tag)?;
            let v = match tag[0] {
                0 => Value::U64(r.read_u64()?),
                1 => Value::Str(r.read_header_str()?),
                t => return Err(format!("progress entry '{name}': value type {t}").malformed()),
            };
            entries.push((name, v));
        }
        Ok(Self { entries })
    }
}
