// Word-grouped corpus loading for the hierarchical model: stream the corpus in
// bounded chunks, tokenize each chunk and cut it into fixed-size K-word windows.

use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    mem,
    range::Range,
};

use rand::{rng, seq::SliceRandom};

use crate::{
    config::{ALLOWED_LANGUAGES, PARQUET_LANGUAGE_COLUMN},
    data::parquet::ParquetColumnReader,
    segment,
    tokenizer_utf8::{END_TOKEN, Utf8Tokenizer},
};

const SPLIT: &str = "<|endoftext|>";

/// Column read from a parquet corpus. FineWeb-style dumps put the document body
/// in `text`; override with the `PARQUET_TEXT_COLUMN` env var.
const PARQUET_TEXT_COLUMN: &str = "text";
//const SPLIT: &str = "---FILE---";

// ── Word-grouped dataset (hierarchical + flat word training) ────────────────

#[derive(Clone, Copy, Debug)]
struct WordWindow {
    word_start: u32,
    word_count: u32,
}

impl WordWindow {
    /// The chunk's word stream cut into windows of `words_per_seq` words, never letting
    /// a window's token span exceed `max_tokens` (the first word of a window is always
    /// included even if it alone is longer). The trailing window is kept only if it
    /// gathered at least `min_words` words.
    fn cut(
        ends: &[u32],
        words_per_seq: usize,
        min_words: usize,
        max_tokens: usize,
    ) -> (Vec<Self>, usize) {
        let mut out = Vec::new();
        let mut max_span = 0;
        let n = ends.len();
        let mut wi = 0;
        while wi < n {
            let start_tok = if wi == 0 { 0 } else { ends[wi - 1] as usize };
            let mut count = 0;
            while wi + count < n && count < words_per_seq {
                let span = ends[wi + count] as usize - start_tok;
                if span > max_tokens && count > 0 {
                    break;
                }
                count += 1;
            }
            if count >= min_words {
                let span = ends[wi + count - 1] as usize - start_tok;
                max_span = max_span.max(span);
                out.push(Self {
                    word_start: wi as u32,
                    word_count: count as u32,
                });
            }
            wi += (count - 1).max(1);
        }
        (out, max_span)
    }
}

/// One streamed chunk of the corpus, fully tokenized and windowed.
pub struct WordChunk {
    /// This chunk's documents, tokenized and concatenated in file order, each
    /// closed by `<END>`. Windows hold offsets into it.
    stream: Vec<u16>,
    /// Word segmentation of `stream`, ends-only (see `segment::word_ends`).
    ends: Vec<u32>,
    /// Word index of each document's first word, ascending, terminated by the word
    /// count — offsets, so the last document has an end like every other one and a
    /// window ending on an `<END>` always finds a start one past it. Segmentation
    /// runs per document, so a document always starts on a word border.
    doc_starts: Vec<u32>,
    /// Every K-word window in this chunk. `shuffle()` reorders this list.
    windows: Vec<WordWindow>,
    /// Set by `shuffle`: window order no longer follows the corpus, so no window
    /// may claim to continue the one before it.
    shuffled: bool,
    /// Token span of the longest window. Callers size their caches to exactly
    /// this — no guessing, no waste.
    max_window_tokens: usize,
}

impl WordChunk {
    fn build(
        documents: Vec<Vec<u16>>,
        words_per_seq: usize,
        min_words: usize,
        max_tokens: usize,
    ) -> Self {
        let mut stream = Vec::new();
        let mut ends = Vec::new();
        let mut doc_starts = Vec::with_capacity(documents.len() + 1);
        for doc in &documents {
            doc_starts.push(ends.len() as u32);
            let base = stream.len() as u32;
            ends.extend(segment::word_ends(doc).into_iter().map(|e| e + base));
            stream.extend_from_slice(doc);
        }
        doc_starts.push(ends.len() as u32);

        let (windows, max_window_tokens) =
            WordWindow::cut(&ends, words_per_seq, min_words, max_tokens);

        Self {
            stream,
            ends,
            doc_starts,
            windows,
            shuffled: false,
            max_window_tokens,
        }
    }

    pub fn num_docs(&self) -> usize {
        self.doc_starts.len() - 1
    }

    /// Token span of the longest window — size training caches to this.
    pub fn max_window_tokens(&self) -> usize {
        self.max_window_tokens
    }

    pub fn total_tokens(&self) -> usize {
        self.stream.len()
    }

    /// Reorder the window list in place. Sequences themselves are untouched.
    pub fn shuffle(&mut self) {
        self.shuffled = true;
        self.windows.shuffle(&mut rng());
    }

    pub fn len(&self) -> usize {
        self.windows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    pub fn iter(&self) -> WordIter<'_> {
        WordIter { ds: self, idx: 0 }
    }

    /// Every document on its own, in windows of at most `words_per_seq` words and
    /// `max_tokens` tokens that overlap by one word like the packed ones, so a
    /// stateful model carrying its backbone state through them reads the document
    /// exactly once. The first window starts the document (`doc_starts` holds 0,
    /// `continues` is false); the last one ends on its `<END>`, which is not scored.
    pub fn document_windows(
        &self,
        words_per_seq: usize,
        max_tokens: usize,
    ) -> impl Iterator<Item = WordBatch<'_>> {
        assert!(words_per_seq >= 2, "a window needs a read word and a decoded one");
        let mut out = Vec::new();
        for d in self.doc_starts.windows(2) {
            let (first, last) = (d[0] as usize, d[1] as usize);
            if last - first < 2 {
                continue;
            }
            let mut s = first;
            loop {
                let abs_start = if s == 0 { 0 } else { self.ends[s - 1] as usize };
                let mut e = (s + words_per_seq).min(last);
                while e > s + 2 && self.ends[e - 1] as usize - abs_start > max_tokens {
                    e -= 1;
                }
                let mut doc_starts = Vec::new();
                if s == first {
                    doc_starts.push(0);
                }
                if e == last {
                    doc_starts.push(e - s);
                }
                out.push((s, e, doc_starts, s != first));
                if e == last {
                    break;
                }
                s = e - 1;
            }
        }
        out.into_iter().map(|(s, e, doc_starts, continues)| {
            let abs_start = if s == 0 { 0 } else { self.ends[s - 1] as usize };
            let tokens = &self.stream[abs_start..self.ends[e - 1] as usize];
            let mut start = 0;
            let words = self.ends[s..e]
                .iter()
                .map(|&end| {
                    let end = end as usize - abs_start;
                    let r = Range { start, end };
                    start = end;
                    r
                })
                .collect();
            WordBatch {
                tokens,
                words,
                doc_starts,
                continues,
            }
        })
    }
}

/// Where raw documents come from. Both variants hand the loader the same thing
/// — a batch of *complete* documents — so everything downstream (tokenizing,
/// windowing, the guarantee that windows never cross a document border) is
/// shared. A `.parquet` path selects `Parquet`, anything else `Text`.
enum TextSource {
    /// Plain text with `<|endoftext|>` separators, read `chunk_bytes` at a time
    /// and cut at the last complete document.
    Text {
        reader: BufReader<File>,
        /// Bytes after the last complete document of the previous read — they
        /// become the prefix of the next chunk.
        carry: Vec<u8>,
        eof: bool,
    },
    /// One BYTE_ARRAY column, one row per document. Row groups are already
    /// document-aligned, so no carry and no separator scanning is needed; a
    /// chunk is however many row groups it takes to reach `chunk_bytes`.
    Parquet {
        reader: ParquetColumnReader,
        /// Whether a second (language) column is being read alongside the text.
        /// False when filtering is off or the corpus has no language column.
        filter_language: bool,
    },
}

/// Streaming loader: gathers roughly `chunk_bytes` of raw text at a time from
/// the source and hands out ready-to-train `WordChunk`s.
pub struct ChunkedWordDataSet {
    tokenizer: Utf8Tokenizer,
    words_per_seq: usize,
    min_words: usize,
    max_tokens: usize,
    chunk_bytes: usize,
    source: TextSource,
    /// Suppress the per-chunk summary line (used by counting passes).
    quiet: bool,
}

impl ChunkedWordDataSet {
    pub fn open(
        tokenizer: Utf8Tokenizer,
        path: &str,
        words_per_seq: usize,
        min_words: usize,
        max_tokens: usize,
        chunk_bytes: usize,
    ) -> Self {
        assert!(words_per_seq >= 2, "words_per_seq must be >= 2");
        assert!(chunk_bytes > SPLIT.len(), "chunk_bytes is too small");

        let source = if path.rsplit('.').next() == Some("parquet") {
            let column = std::env::var("PARQUET_TEXT_COLUMN")
                .unwrap_or_else(|_| PARQUET_TEXT_COLUMN.to_string());

            let (reader, filter_language) = if ALLOWED_LANGUAGES.is_empty() {
                (None, false)
            } else {
                match ParquetColumnReader::open_columns(path, &[&column, PARQUET_LANGUAGE_COLUMN]) {
                    Ok(r) => (Some(r), true),
                    Err(e) => {
                        println!(
                            "  parquet: no usable {PARQUET_LANGUAGE_COLUMN:?} column ({e}) \
                             — keeping every document"
                        );
                        (None, false)
                    }
                }
            };
            let reader = reader.unwrap_or_else(|| {
                ParquetColumnReader::open(path, &column)
                    .unwrap_or_else(|e| panic!("could not open parquet corpus: {e}"))
            });

            if filter_language {
                println!(
                    "  parquet: {} rows in {} row groups, reading column {column:?}, \
                     keeping languages {ALLOWED_LANGUAGES:?}",
                    reader.num_rows(),
                    reader.num_row_groups(),
                );
            } else {
                println!(
                    "  parquet: {} rows in {} row groups, reading column {column:?}",
                    reader.num_rows(),
                    reader.num_row_groups(),
                );
            }
            TextSource::Parquet {
                reader,
                filter_language,
            }
        } else {
            let file = File::open(path).unwrap_or_else(|e| panic!("could not open {path:?}: {e}"));
            TextSource::Text {
                reader: BufReader::new(file),
                carry: Vec::new(),
                eof: false,
            }
        };

        Self {
            tokenizer,
            words_per_seq,
            min_words,
            max_tokens,
            chunk_bytes,
            source,
            quiet: false,
        }
    }

    /// Seek back to the start of the corpus. Call before every epoch.
    pub fn rewind(&mut self) {
        match &mut self.source {
            TextSource::Text { reader, carry, eof } => {
                reader
                    .seek(SeekFrom::Start(0))
                    .expect("could not seek corpus file");
                carry.clear();
                *eof = false;
            }
            TextSource::Parquet { reader, .. } => reader.rewind(),
        }
    }

    /// Total window count of the whole corpus, via one streaming pass (memory
    /// stays chunk-bounded). Rewinds before and after. Only needed for resume
    /// arithmetic — a plain epoch never has to know the total in advance.
    pub fn count_windows(&mut self) -> usize {
        self.rewind();
        self.quiet = true;
        let mut n = 0;
        while let Some(chunk) = self.next_chunk() {
            n += chunk.len();
        }
        self.quiet = false;
        self.rewind();
        n
    }

    /// Load, tokenize and window the next chunk. Returns `None` once the file
    /// is exhausted; chunks that yield no windows are skipped transparently.
    pub fn next_chunk(&mut self) -> Option<WordChunk> {
        loop {
            let sequences = match &mut self.source {
                TextSource::Text { .. } => self.next_text_sequences()?,
                TextSource::Parquet { .. } => self.next_parquet_sequences()?,
            };

            let chunk = WordChunk::build(
                sequences,
                self.words_per_seq,
                self.min_words,
                self.max_tokens,
            );
            if chunk.is_empty() {
                continue;
            }
            if !self.quiet {
                println!(
                    "  chunk: {} docs, {} tokens, {} windows (max span {})",
                    chunk.num_docs(),
                    chunk.total_tokens(),
                    chunk.len(),
                    chunk.max_window_tokens(),
                );
            }
            return Some(chunk);
        }
    }

    /// Tokenize one raw document and close it with `<END>`. `None` for anything
    /// too short to yield a decoded word.
    fn tokenize_document(&self, doc: &str) -> Option<Vec<u16>> {
        let doc = doc.trim();
        if doc.is_empty() {
            return None;
        }
        let mut toks = self.tokenizer.to_tokens_markup(doc);
        toks.push(END_TOKEN);
        (toks.len() >= 2).then_some(toks)
    }

    /// Text source: read up to `chunk_bytes`, cut at the last complete document,
    /// carry the tail, and tokenize each document. `None` at end of file.
    fn next_text_sequences(&mut self) -> Option<Vec<Vec<u16>>> {
        let chunk_bytes = self.chunk_bytes;
        let TextSource::Text { reader, carry, eof } = &mut self.source else {
            unreachable!("next_text_sequences on a non-text source");
        };

        if *eof && carry.is_empty() {
            return None;
        }

        let mut buf = mem::take(carry);

        let mut last_split = None;
        while !*eof {
            let want = if buf.len() < chunk_bytes {
                chunk_bytes - buf.len()
            } else {
                last_split = buf.find_last(SPLIT.as_bytes());
                if last_split.is_some() {
                    break;
                }
                chunk_bytes
            };
            let got = reader
                .take(want as u64)
                .read_to_end(&mut buf)
                .unwrap_or_else(|e| panic!("could not read corpus file: {e}"));
            if got < want {
                *eof = true;
            }
        }

        let cut = if *eof {
            buf.len()
        } else {
            last_split.expect("fill loop guarantees a separator") + SPLIT.len()
        };
        carry.extend_from_slice(&buf[cut..]);
        buf.truncate(cut);
        let text = String::from_utf8(buf).expect("corpus is not valid UTF-8");

        let mut sequences: Vec<Vec<u16>> = Vec::new();
        for doc in text.split(SPLIT) {
            if let Some(toks) = self.tokenize_document(doc) {
                sequences.push(toks);
            }
        }
        Some(sequences)
    }

    /// Parquet source: pull row groups until roughly `chunk_bytes` of *kept*
    /// text has accumulated. Each row is already one complete document, so
    /// there is no separator to find and nothing to carry across chunks. `None`
    /// once the last row group has been consumed.
    fn next_parquet_sequences(&mut self) -> Option<Vec<Vec<u16>>> {
        let chunk_bytes = self.chunk_bytes;
        let mut sequences: Vec<Vec<u16>> = Vec::new();
        let mut bytes = 0usize;
        let mut exhausted = false;

        while bytes < chunk_bytes {
            let TextSource::Parquet {
                reader,
                filter_language,
            } = &mut self.source
            else {
                unreachable!("next_parquet_sequences on a non-parquet source");
            };
            let filter_language = *filter_language;

            let group = reader
                .next_row_group_columns()
                .unwrap_or_else(|e| panic!("could not read parquet corpus: {e}"));
            let Some(mut group) = group else {
                exhausted = true;
                break;
            };

            let languages = if filter_language { group.pop() } else { None };
            let texts = group.swap_remove(0);

            for (i, raw) in texts.into_iter().enumerate() {
                if let Some(langs) = &languages {
                    let keep = langs
                        .get(i)
                        .map(|l| ALLOWED_LANGUAGES.iter().any(|a| a.as_bytes() == &l[..]))
                        .unwrap_or(false);
                    if !keep {
                        continue;
                    }
                }

                bytes += raw.len();
                let Ok(doc) = String::from_utf8(raw) else {
                    continue;
                };
                if let Some(toks) = self.tokenize_document(&doc) {
                    sequences.push(toks);
                }
            }
        }

        if sequences.is_empty() && exhausted {
            // Exhausted: no more row groups left to read.
            return None;
        }
        Some(sequences)
    }
}

trait FindLast {
    /// Byte offset of the last occurrence of `needle`.
    fn find_last(&self, needle: &[u8]) -> Option<usize>;
}

impl FindLast for [u8] {
    fn find_last(&self, needle: &[u8]) -> Option<usize> {
        self.windows(needle.len()).rposition(|w| w == needle)
    }
}

#[cfg(test)]
#[path = "../tests/batches.rs"]
mod tests;

/// One training sample: the window's contiguous tokens plus its word ranges
/// (relative to `tokens`). `words` is a fresh small Vec (K ranges) per item.
pub struct WordBatch<'a> {
    pub tokens: &'a [u16],
    pub words: Vec<Range<usize>>,
    /// Indices into `words` where a document begins, ascending. The backbone must
    /// start from zero state at each of them, and neither that word nor the `<END>`
    /// before it is a target the loss counts.
    pub doc_starts: Vec<usize>,
    /// This window resumes the stream the previous one ended in, at the very word it
    /// stopped at — so a stateful trainer may carry the backbone state into it instead
    /// of starting over. Always false after `shuffle`, which destroys the order the
    /// flag is about.
    pub continues: bool,
}

pub struct WordIter<'a> {
    ds: &'a WordChunk,
    idx: usize,
}

impl<'a> Iterator for WordIter<'a> {
    type Item = WordBatch<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let w = *self.ds.windows.get(self.idx)?;
        self.idx += 1;
        let ends = &self.ds.ends;
        let first = w.word_start as usize;
        let count = w.word_count as usize;
        let abs_start = if first == 0 {
            0
        } else {
            ends[first - 1] as usize
        };
        let abs_end = ends[first + count - 1] as usize;
        let tokens = &self.ds.stream[abs_start..abs_end];
        let mut words = Vec::with_capacity(count);
        let mut start = 0;
        for &e in &ends[first..first + count] {
            let end = e as usize - abs_start;
            words.push(Range { start, end });
            start = end;
        }
        // The document starts this window spans, rebased on its own first word.
        let all = &self.ds.doc_starts;
        let lo = all.partition_point(|&d| (d as usize) < first);
        let hi = all.partition_point(|&d| (d as usize) <= first + count);
        let doc_starts = all[lo..hi].iter().map(|&d| d as usize - first).collect();
        let continues = !self.ds.shuffled && first != 0;
        Some(WordBatch {
            tokens,
            words,
            doc_starts,
            continues,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.ds.windows.len().saturating_sub(self.idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for WordIter<'_> {}
