use super::*;
use std::fs;

fn collect_all(loader: &mut ChunkedWordDataSet) -> Vec<(Vec<u16>, Vec<Range<usize>>)> {
    let mut out = Vec::new();
    while let Some(chunk) = loader.next_chunk() {
        for b in chunk.iter() {
            out.push((b.tokens.to_vec(), b.words.clone()));
        }
    }
    out
}

/// Packing makes which documents share a window depend on where the chunk cuts
/// fall, so a chunk size is reproducible but two different ones are not. What must
/// hold either way: every window is `words_per_seq` words except the trailing one,
/// and rewinding reproduces the run exactly.
#[test]
fn packed_windows_are_constant_and_reproducible() {
    let tokenizer = Utf8Tokenizer::new();

    // A few hundred small documents so many chunk cuts land mid-file.
    let mut text = String::new();
    for i in 0..300 {
        text.push_str(&format!(
            "story number {i} begins. someone walks, talks and stops! the end?\n"
        ));
        text.push_str(SPLIT);
    }
    let path = std::env::temp_dir().join("chunked_word_dataset_test.txt");
    fs::write(&path, &text).unwrap();
    let path = path.to_str().unwrap();

    const K: usize = 6;
    let mut loader = ChunkedWordDataSet::open(tokenizer, path, K, 2, 4096, 1 << 30);
    loader.quiet = true;

    let whole = collect_all(&mut loader);
    assert!(whole.len() > 100, "test corpus yields too few windows");
    for (i, (_, words)) in whole.iter().enumerate() {
        let last = i + 1 == whole.len();
        assert!(
            words.len() == K || (last && words.len() >= 2),
            "window {i} has {} words",
            words.len()
        );
    }

    loader.rewind();
    assert_eq!(whole, collect_all(&mut loader));
    assert_eq!(loader.count_windows(), whole.len());

    let mut small = ChunkedWordDataSet::open(tokenizer, path, K, 2, 4096, 256);
    small.quiet = true;
    assert_eq!(small.count_windows(), collect_all(&mut small).len());
}

/// Every document is closed by `<END>`, and that token is a word of its own — so
/// each document start the loader reports lands on the first word of a document.
#[test]
fn documents_are_closed_by_end_and_start_on_a_word() {
    let tokenizer = Utf8Tokenizer::new();
    let text = format!("first document.{SPLIT}second one here.{SPLIT}third and last.");
    let path = std::env::temp_dir().join("packed_doc_starts_test.txt");
    fs::write(&path, &text).unwrap();

    let mut loader =
        ChunkedWordDataSet::open(tokenizer, path.to_str().unwrap(), 64, 2, 4096, 1 << 30);
    loader.quiet = true;
    let chunk = loader.next_chunk().expect("one chunk");
    assert_eq!(chunk.num_docs(), 3);

    let batch = chunk.iter().next().expect("one window");
    assert_eq!(batch.doc_starts.len(), 4);
    assert_eq!(batch.doc_starts[0], 0);
    assert_eq!(*batch.doc_starts.last().unwrap(), batch.words.len());
    for &d in &batch.doc_starts[1..] {
        // The word before a document start is that document's predecessor's `<END>`.
        let prev = batch.words[d - 1];
        assert_eq!(&batch.tokens[prev.start..prev.end], &[END_TOKEN]);
    }
}

/// `document_windows` covers every document word for word, its windows
/// overlapping by one word, starting the document only in the first and
/// ending it only in the last, never mixing two documents.
#[test]
fn document_windows_cover_each_document_once() {
    let tokenizer = Utf8Tokenizer::new();
    let long = (0..40).map(|i| format!("word{i} ")).collect::<String>();
    let text = format!("first document.{SPLIT}{long}{SPLIT}third and last.");
    let path = std::env::temp_dir().join("document_windows_test.txt");
    fs::write(&path, &text).unwrap();

    let mut loader =
        ChunkedWordDataSet::open(tokenizer, path.to_str().unwrap(), 4096, 2, 1 << 20, 1 << 30);
    loader.quiet = true;
    let chunk = loader.next_chunk().expect("one chunk");
    let packed = chunk.iter().next().expect("one window");
    let word = |b: &WordBatch, i: usize| b.tokens[b.words[i].start..b.words[i].end].to_vec();

    for (k, max_tokens) in [(8, 1 << 20), (3, 1 << 20), (64, 1 << 20), (64, 20)] {
        let wins: Vec<_> = chunk.document_windows(k, max_tokens).collect();
        let mut next = 0;
        let mut docs = 0;
        for (i, w) in wins.iter().enumerate() {
            assert!(w.words.len() >= 2 && w.words.len() <= k);
            assert_eq!(w.words.last().unwrap().end, w.tokens.len());
            let starts = w.doc_starts.first() == Some(&0);
            assert_eq!(starts, !w.continues);
            if starts {
                assert_eq!(packed.doc_starts[docs], next);
                docs += 1;
            } else {
                next -= 1;
                assert_eq!(
                    word(w, 0),
                    word(&packed, next),
                    "windows overlap by one word"
                );
            }
            for j in 0..w.words.len() {
                assert_eq!(word(w, j), word(&packed, next + j));
            }
            next += w.words.len();
            let ends = w.doc_starts.last() == Some(&w.words.len());
            assert_eq!(ends, word(w, w.words.len() - 1) == vec![END_TOKEN]);
            assert_eq!(ends, wins.get(i + 1).is_none_or(|n| !n.continues));
        }
        assert_eq!(docs, 3);
        assert_eq!(next, packed.words.len());
    }
}
