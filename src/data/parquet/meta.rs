//! The file footer, the schema and the page headers.

use super::Result;
use super::chunk::{CODEC_SNAPPY, CODEC_UNCOMPRESSED, CODEC_ZSTD, ENC_PLAIN};
use super::snappy::Snappy;
use super::thrift::{T_BOOL_TRUE, T_LIST, T_STRUCT, Thrift};

/// Where one column's pages live inside one row group.
#[derive(Debug, Clone)]
pub(super) struct ColumnChunk {
    pub(super) codec: i64,
    pub(super) num_values: i64,
    pub(super) data_page_offset: i64,
    pub(super) dictionary_page_offset: Option<i64>,
    pub(super) total_compressed_size: i64,
}

impl ColumnChunk {
    /// One page of this chunk, decompressed with its codec; `uncompressed` is the size
    /// the page header gives.
    pub(super) fn decompress(&self, page: &[u8], uncompressed: usize) -> Result<Vec<u8>> {
        match self.codec {
            CODEC_UNCOMPRESSED => Ok(page.to_vec()),
            CODEC_SNAPPY => {
                let out = Snappy::decompress(page)?;
                if uncompressed != 0 && out.len() != uncompressed {
                    return Err(format!(
                        "snappy: got {} bytes, page header said {uncompressed}",
                        out.len()
                    ));
                }
                Ok(out)
            }
            // What pyarrow writes when asked for zstd, and what some Hugging Face
            // datasets ship in. The page header gives the exact output size.
            CODEC_ZSTD => {
                let mut out = Vec::with_capacity(uncompressed);
                ruzstd::decoding::FrameDecoder::new()
                    .decode_all_to_vec(page, &mut out)
                    .map_err(|e| format!("zstd: {e}"))?;
                if out.len() != uncompressed {
                    return Err(format!(
                        "zstd: got {} bytes, page header said {uncompressed}",
                        out.len()
                    ));
                }
                Ok(out)
            }
            other => Err(format!(
                "compression codec {other} is not supported (only UNCOMPRESSED, SNAPPY and ZSTD)"
            )),
        }
    }

    /// Parse the column metadata of one column chunk. Returns it together with its
    /// index in `columns`, or `None` if it is a column we were not asked for.
    pub(super) fn parse(t: &mut Thrift, columns: &[&str]) -> Result<Option<(usize, Self)>> {
        let mut id = 0;
        let mut found = None;
        while let Some((fid, ty)) = t.field(&mut id)? {
            if fid == 3 && ty == T_STRUCT {
                // ColumnMetaData
                let mut mid = 0;
                let mut which: Option<usize> = None;
                let mut chunk = ColumnChunk {
                    codec: CODEC_UNCOMPRESSED,
                    num_values: 0,
                    data_page_offset: 0,
                    dictionary_page_offset: None,
                    total_compressed_size: 0,
                };
                while let Some((mfid, mty)) = t.field(&mut mid)? {
                    match mfid {
                        3 => {
                            let (n, _) = t.list_header()?;
                            let mut parts = Vec::with_capacity(n);
                            for _ in 0..n {
                                parts.push(String::from_utf8_lossy(t.bytes()?).into_owned());
                            }
                            let joined = parts.join(".");
                            let last = parts.last().cloned().unwrap_or_default();
                            which = columns
                                .iter()
                                .position(|c| *c == joined.as_str() || *c == last.as_str());
                        }
                        4 => chunk.codec = t.zigzag()?,
                        5 => chunk.num_values = t.zigzag()?,
                        9 => chunk.data_page_offset = t.zigzag()?,
                        11 => chunk.dictionary_page_offset = Some(t.zigzag()?),
                        7 => chunk.total_compressed_size = t.zigzag()?,
                        _ => t.skip(mty)?,
                    }
                }
                if let Some(i) = which {
                    found = Some((i, chunk));
                }
            } else {
                t.skip(ty)?;
            }
        }
        Ok(found)
    }

    /// Byte offset of the first page: the dictionary page when present,
    /// otherwise the first data page.
    pub(super) fn start(&self) -> i64 {
        match self.dictionary_page_offset {
            Some(d) if d > 0 && d < self.data_page_offset => d,
            _ => self.data_page_offset,
        }
    }
}

/// Everything we keep from the file footer.
pub(super) struct FileMeta {
    /// Column chunks per row group: `chunks[group][col]`, in the order the
    /// columns were requested.
    pub(super) chunks: Vec<Vec<ColumnChunk>>,
    pub(super) num_rows: i64,
    /// Max definition level per requested column: a value is present only where
    /// its definition level reaches this.
    pub(super) max_def_levels: Vec<u8>,
    /// Max repetition level per requested column: 0 for a flat column, 1 inside
    /// a list. A slot whose repetition level is 0 starts a new row.
    pub(super) max_rep_levels: Vec<u8>,
}

impl FileMeta {
    pub(super) fn parse(meta: &[u8], columns: &[&str]) -> Result<Self> {
        let mut t = Thrift::new(meta);
        let mut id = 0;
        let mut num_rows = 0;
        let mut chunks = Vec::new();
        let mut schema: Vec<SchemaElement> = Vec::new();

        while let Some((fid, ty)) = t.field(&mut id)? {
            match fid {
                2 if ty == T_LIST => schema = SchemaElement::parse_list(&mut t)?,
                3 => num_rows = t.zigzag()?,
                4 if ty == T_LIST => {
                    let (ngroups, _) = t.list_header()?;
                    chunks.reserve(ngroups);
                    for _ in 0..ngroups {
                        // RowGroup
                        let mut gid = 0;
                        while let Some((gfid, gty)) = t.field(&mut gid)? {
                            if gfid == 1 && gty == T_LIST {
                                let (ncols, _) = t.list_header()?;
                                let mut hits: Vec<Option<ColumnChunk>> = vec![None; columns.len()];
                                for _ in 0..ncols {
                                    if let Some((i, c)) = ColumnChunk::parse(&mut t, columns)? {
                                        hits[i] = Some(c);
                                    }
                                }
                                if hits.iter().all(|h| h.is_some()) {
                                    chunks.push(hits.into_iter().map(|h| h.unwrap()).collect());
                                }
                            } else {
                                t.skip(gty)?;
                            }
                        }
                    }
                }
                _ => t.skip(ty)?,
            }
        }

        let leaves = Leaf::collect(&schema);
        let mut max_def_levels = Vec::with_capacity(columns.len());
        let mut max_rep_levels = Vec::with_capacity(columns.len());
        for column in columns {
            let leaf = leaves
                .iter()
                .find(|l| l.path == *column || l.name() == *column)
                .ok_or_else(|| {
                    let names: Vec<&str> = leaves.iter().map(|l| l.path.as_str()).collect();
                    format!("column {column:?} not found; file has {names:?}")
                })?;
            // Type 6 = BYTE_ARRAY.
            if leaf.ty != Some(6) {
                return Err(format!(
                    "column {column:?} has parquet type {:?}, expected BYTE_ARRAY",
                    leaf.ty
                ));
            }
            max_def_levels.push(leaf.max_def);
            max_rep_levels.push(leaf.max_rep);
        }

        if chunks.is_empty() {
            return Err(format!("no row group contains all of {columns:?}"));
        }

        Ok(FileMeta {
            chunks,
            num_rows,
            max_def_levels,
            max_rep_levels,
        })
    }
}

/// One schema element, as the footer describes it.
pub(super) struct SchemaElement {
    pub(super) name: String,
    pub(super) ty: Option<i64>,
    pub(super) repetition: i64,
    pub(super) num_children: i64,
}

impl SchemaElement {
    pub(super) fn parse_list(t: &mut Thrift) -> Result<Vec<Self>> {
        let (n, _) = t.list_header()?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut id = 0;
            let mut el = SchemaElement {
                name: String::new(),
                ty: None,
                repetition: 0,
                num_children: 0,
            };
            while let Some((fid, ty)) = t.field(&mut id)? {
                match fid {
                    1 => el.ty = Some(t.zigzag()?),
                    3 => el.repetition = t.zigzag()?,
                    4 => el.name = String::from_utf8_lossy(t.bytes()?).into_owned(),
                    5 => el.num_children = t.zigzag()?,
                    _ => t.skip(ty)?,
                }
            }
            out.push(el);
        }
        Ok(out)
    }
}

/// A leaf column of the schema tree: its dotted path, its type, and the two
/// level ceilings that describe where it sits in the nesting.
pub(super) struct Leaf {
    pub(super) path: String,
    pub(super) ty: Option<i64>,
    pub(super) max_def: u8,
    pub(super) max_rep: u8,
}

impl Leaf {
    /// Walk the pre-order schema, accumulating levels, and collect the leaves.
    pub(super) fn collect(schema: &[SchemaElement]) -> Vec<Self> {
        let mut out = Vec::new();
        if let Some(root) = schema.first() {
            let mut at = 1usize;
            for _ in 0..root.num_children {
                Self::walk(schema, &mut at, "", 0, 0, &mut out);
            }
        }
        out
    }

    /// One element at `*at` and, if it is a group, everything under it.
    pub(super) fn walk(
        schema: &[SchemaElement],
        at: &mut usize,
        prefix: &str,
        def: u8,
        rep: u8,
        out: &mut Vec<Leaf>,
    ) {
        let Some(el) = schema.get(*at) else { return };
        *at += 1;
        // Repetition 0 = REQUIRED, 1 = OPTIONAL, 2 = REPEATED.
        let def = def + u8::from(el.repetition != 0);
        let rep = rep + u8::from(el.repetition == 2);
        let path = if prefix.is_empty() {
            el.name.clone()
        } else {
            format!("{prefix}.{}", el.name)
        };
        if el.num_children == 0 {
            out.push(Leaf {
                path,
                ty: el.ty,
                max_def: def,
                max_rep: rep,
            });
            return;
        }
        for _ in 0..el.num_children {
            Self::walk(schema, at, &path, def, rep, out);
        }
    }

    /// The last path component — what a caller usually means by "the column".
    pub(super) fn name(&self) -> &str {
        self.path.rsplit('.').next().unwrap_or(&self.path)
    }
}

#[derive(Default, Debug)]
pub(super) struct PageHeader {
    pub(super) page_type: i64,
    pub(super) uncompressed_size: i32,
    pub(super) compressed_size: i32,
    /// v1 data page: (num_values, encoding, def_level_encoding)
    pub(super) v1: Option<(i32, i64, i64)>,
    /// v2 data page: (num_values, num_nulls, encoding, def_levels_byte_len,
    /// rep_levels_byte_len, is_compressed)
    pub(super) v2: Option<(i32, i32, i64, i32, i32, bool)>,
    /// dictionary page: (num_values, encoding)
    pub(super) dict: Option<(i32, i64)>,
}

impl PageHeader {
    /// Parse a page header from the front of `buf`, returning it and how many bytes
    /// it consumed.
    pub(super) fn parse(buf: &[u8]) -> Result<(Self, usize)> {
        let mut t = Thrift::new(buf);
        let mut id = 0;
        let mut ph = PageHeader::default();

        while let Some((fid, ty)) = t.field(&mut id)? {
            match fid {
                1 => ph.page_type = t.zigzag()?,
                2 => ph.uncompressed_size = t.zigzag()? as i32,
                3 => ph.compressed_size = t.zigzag()? as i32,
                5 if ty == T_STRUCT => {
                    // DataPageHeader (v1)
                    let mut did = 0;
                    let (mut nv, mut enc, mut dle) = (0i32, ENC_PLAIN, 3i64);
                    while let Some((dfid, dty)) = t.field(&mut did)? {
                        match dfid {
                            1 => nv = t.zigzag()? as i32,
                            2 => enc = t.zigzag()?,
                            3 => dle = t.zigzag()?,
                            _ => t.skip(dty)?,
                        }
                    }
                    ph.v1 = Some((nv, enc, dle));
                }
                7 if ty == T_STRUCT => {
                    // DictionaryPageHeader
                    let mut did = 0;
                    let (mut nv, mut enc) = (0i32, ENC_PLAIN);
                    while let Some((dfid, dty)) = t.field(&mut did)? {
                        match dfid {
                            1 => nv = t.zigzag()? as i32,
                            2 => enc = t.zigzag()?,
                            _ => t.skip(dty)?,
                        }
                    }
                    ph.dict = Some((nv, enc));
                }
                8 if ty == T_STRUCT => {
                    // DataPageHeaderV2
                    let mut did = 0;
                    let (mut nv, mut nn, mut enc, mut dbl, mut rbl) =
                        (0i32, 0i32, ENC_PLAIN, 0i32, 0i32);
                    // `is_compressed` defaults to true when absent.
                    let mut compressed = true;
                    while let Some((dfid, dty)) = t.field(&mut did)? {
                        match dfid {
                            1 => nv = t.zigzag()? as i32,
                            2 => nn = t.zigzag()? as i32,
                            4 => enc = t.zigzag()?,
                            5 => dbl = t.zigzag()? as i32,
                            6 => rbl = t.zigzag()? as i32,
                            7 => compressed = dty == T_BOOL_TRUE,
                            _ => t.skip(dty)?,
                        }
                    }
                    ph.v2 = Some((nv, nn, enc, dbl, rbl, compressed));
                }
                _ => t.skip(ty)?,
            }
        }

        Ok((ph, t.pos))
    }
}
