use std::path::PathBuf;
use std::range::Range;
use std::time::Instant;

use super::batch::Batch;
use super::corpus::{Corpus, VoiceDoc};
use super::prepared::Prepared;
use super::scores::HeardContrast;
use super::text::Written;
use super::window::{Document, Window};
use crate::audio::frontend::FeatureStats;
use crate::audio::io::Clip;
use crate::audio::segments::WordSegments;
use crate::config::{
    AUDIO_FEATS, AUDIO_HOP, AUDIO_SR, AUDIO_VOICE_DIR, AUDIO_VOICE_DOCS, EMBED_CONTRAST_TEMP,
    EMBED_CONTRAST_WEIGHT,
};
use crate::tokenizer_utf8::Utf8Tokenizer;

fn utterance(text: &str) -> Prepared {
    written(text, text)
}

/// An utterance whose spoken words (`said`, space-separated, lower case)
/// are written as `text`.
fn written(said: &str, text: &str) -> Prepared {
    let tok = Utf8Tokenizer::new();
    let spoken: Vec<String> = said.split(' ').map(|w| w.to_lowercase()).collect();
    let spoken: Vec<&str> = spoken.iter().map(String::as_str).collect();
    let (raw, written, spoken_at) =
        Written(&tok.to_tokens(text)).spelled(&spoken).expect("the text maps onto the spoken words");
    Prepared {
        index: 0,
        id: String::new(),
        speaker: String::new(),
        audio: PathBuf::new(),
        t_in: 0,
        segments: WordSegments::default(),
        times: Vec::new(),
        stride: 4,
        tokens: raw.iter().map(|&t| t as usize).collect(),
        words: Written(&raw).words(),
        written_words: Written(&written).words(),
        written: written.iter().map(|&t| t as usize).collect(),
        spoken_at,
        chars: Vec::new(),
    }
}

fn text(t: &[usize]) -> String {
    t.iter().map(|&c| c as u8 as char).collect()
}

#[test]
fn the_contrastive_gradient_matches_finite_differences() {
    let hc = 4;
    let words: Vec<(usize, Vec<f32>, String)> = (0..5)
        .map(|i| {
            let t: Vec<f32> = (0..hc)
                .map(|k| ((i * 7 + k * 3) as f32 * 0.9).sin())
                .collect();
            let w = if i == 3 {
                "a".to_string()
            } else {
                format!("w{i}")
            };
            (i, t, w)
        })
        .collect();
    let mut words = words;
    words[1].2 = "a".into();
    let embeds: Vec<f32> = (0..5 * hc).map(|x| (x as f32 * 1.3).cos()).collect();
    let loss = |e: &[f32]| -> f64 {
        let n = words.len();
        let tau = EMBED_CONTRAST_TEMP as f64;
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut total = 0.0;
        for i in 0..n {
            let a: Vec<f64> = e[words[i].0 * hc..(words[i].0 + 1) * hc]
                .iter()
                .map(|&x| x as f64)
                .collect();
            let logit = |j: usize| {
                let t: Vec<f64> = words[j].1.iter().map(|&x| x as f64).collect();
                a.iter().zip(&t).map(|(x, y)| x * y).sum::<f64>() / (norm(&a) * norm(&t)) / tau
            };
            let lse = (0..n)
                .filter(|&j| j == i || words[j].2 != words[i].2)
                .map(|j| logit(j).exp())
                .sum::<f64>()
                .ln();
            total += lse - logit(i);
        }
        EMBED_CONTRAST_WEIGHT as f64 * total / n as f64
    };
    let mut d = vec![0.0; embeds.len()];
    HeardContrast {
        embeds: &embeds,
        hc: hc,
        words: &words,
    }
    .score(Some(&mut d));
    for k in 0..embeds.len() {
        let (mut up, mut down) = (embeds.clone(), embeds.clone());
        up[k] += 1e-3;
        down[k] -= 1e-3;
        let fd = ((loss(&up) - loss(&down)) / 2e-3) as f32;
        assert!(
            (fd - d[k]).abs() < 1e-4 + 1e-2 * fd.abs(),
            "row {k}: analytic {} vs fd {fd}",
            d[k]
        );
    }
}

#[test]
fn a_faster_take_is_shorter_with_its_words_laid_out_again() {
    let dir = std::env::temp_dir().join(format!("nn-speed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("take.wav");
    let samples: Vec<f32> = (0..2 * AUDIO_SR)
        .map(|i| 0.3 * (i as f32 * 0.05).sin())
        .collect();
    Clip::new(samples, AUDIO_SR).write(&path).unwrap();
    let mut p = utterance("one two three");
    p.audio = path;
    p.t_in = 2 * AUDIO_SR / AUDIO_HOP;
    p.times = vec![(0.1, 0.5), (0.5, 1.1), (1.1, 1.9)];
    p.segments = WordSegments::from_word_times(&p.times, p.t_in / p.stride);
    let stats = FeatureStats::identity();
    let (same, plain) = p.features_at(&stats, None, 1.0, None);
    assert_eq!((same.len(), plain.t_in), (p.t_in * AUDIO_FEATS, p.t_in));
    let (feats, fast) = p.features_at(&stats, None, 1.1, None);
    assert!(
        fast.t_in < p.t_in && fast.t_in > p.t_in * 85 / 100,
        "{} from {}",
        fast.t_in,
        p.t_in
    );
    assert_eq!(feats.len(), fast.t_in * AUDIO_FEATS);
    assert_eq!(fast.segments.len(), 3);
    let ends: Vec<usize> = fast.segments.0.iter().map(|s| s.end).collect();
    assert!(
        ends.windows(2).all(|w| w[0] < w[1]) && *ends.last().unwrap() <= fast.t_in / fast.stride
    );
    let slow_ends: Vec<usize> = p.segments.0.iter().map(|s| s.end).collect();
    assert!(
        ends.iter().zip(&slow_ends).all(|(f, s)| f <= s),
        "{ends:?} vs {slow_ends:?}"
    );

    // Word times aligned again replace the item's own, before the speed.
    let moved = [(0.1, 0.7), (0.7, 1.2), (1.2, 1.9)];
    let (_, realigned) = p.features_at(&stats, None, 1.0, Some(&moved));
    assert_eq!(
        realigned.segments,
        WordSegments::from_word_times(&moved, p.t_in / p.stride)
    );
    assert_ne!(realigned.segments, p.segments);
    let (_, both) = p.features_at(&stats, None, 1.1, Some(&moved));
    assert_eq!(
        both.times,
        moved
            .iter()
            .map(|&(a, b)| (a / 1.1, b / 1.1))
            .collect::<Vec<_>>()
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn punctuation_rides_on_the_spoken_word_before_it() {
    let p = written("with a shout the boys ran", "With a shout, the boys ran.");
    assert_eq!(text(&p.tokens), "With a shout the boys ran");
    assert_eq!(p.words.len(), 6);
    assert_eq!(p.spoken_at, vec![0, 1, 2, 4, 5, 6]);
    let tok = Utf8Tokenizer::new();
    assert!(
        Written(&tok.to_tokens("Mr. Smith"))
            .spelled(&["mister", "smith"])
            .is_none()
    );

    // The teacher reads the punctuation and is scored on the same words.
    let next = written("then he stopped", "Then he stopped.");
    let w = Window::new(None, &p, Some(&next.written), 24);
    assert_eq!(
        text(&w.tokens),
        "With a shout the boys ran Then he stopped."
    );
    assert_eq!(
        text(&w.teacher_tokens),
        "With a shout, the boys ran. Then he stopped."
    );
    let t = |m: &[bool]| {
        m.iter()
            .map(|&b| if b { '1' } else { '.' })
            .collect::<String>()
    };
    assert_eq!(t(&w.audio_mask()), "11111....");
    assert_eq!(t(&w.teacher_mask(&w.audio_mask())), "11.111.....");
    assert_eq!(t(&w.teacher_mask(&w.next_mask())), ".......1...");
}

#[test]
fn a_window_reads_text_audio_text_and_scores_each_part() {
    let (prev, p, next) = (
        utterance("Once upon a"),
        utterance("Time there"),
        utterance("Was a king"),
    );
    let w = Window::new(Some(&prev.written), &p, Some(&next.written), 24);
    assert_eq!(text(&w.tokens), "Once upon a time there was a king");
    let i = Window::new(Some(&prev.written), &utterance("I think"), None, 24);
    assert_eq!(text(&i.tokens), "Once upon a I think");
    assert_eq!((w.prefix, w.audio, w.cont), (3, 2, 3));
    assert_eq!(
        w.audio_rows(),
        2,
        "the last audio word is read when text follows"
    );
    // Decoded word w predicts word w + 1.
    let t = |m: &[bool]| {
        m.iter()
            .map(|&b| if b { '1' } else { '.' })
            .collect::<String>()
    };
    assert_eq!(t(&w.train_mask().unwrap()), "...1111");
    assert_eq!(t(&w.audio_mask()), "...1...");
    assert_eq!(t(&w.cont_mask()), "....111");

    let alone = Window::new(None, &p, None, 24);
    assert_eq!((alone.prefix, alone.audio, alone.cont), (0, 2, 0));
    assert_eq!(alone.audio_rows(), 1);
    assert_eq!(t(&alone.audio_mask()), "1");
    assert!(alone.train_mask().is_none());
}

#[test]
fn a_line_break_before_the_audio_ends_the_sentence() {
    let tok = Utf8Tokenizer::new();
    let t = |s: &str| -> Vec<usize> { tok.to_tokens(s).iter().map(|&c| c as usize).collect() };
    let p = written("the crew counts", "The crew counts.");
    let w = Window::new(Some(&t("A Title\n")), &p, Some(&t(" Then it ends.")), 24);
    assert_eq!(
        text(&w.teacher_tokens),
        "A Title The crew counts. Then it ends."
    );
    let w = Window::new(Some(&t("and so")), &p, None, 24);
    assert_eq!(text(&w.tokens), "and so the crew counts");
}

/// The recorded takes on this machine: how many map onto their written
/// prompt, and how many find their document.
#[test]
#[ignore]
fn voice_takes_load() {
    let tok = Utf8Tokenizer::new();
    let mut items = Vec::new();
    let (around, docs) = Corpus::load_voice(&tok, 4, &mut items, AUDIO_VOICE_DIR, AUDIO_VOICE_DOCS);
    let (mut built, mut takes) = (0, 0);
    for d in &docs {
        let mut pieces: Vec<(&Prepared, Range<usize>)> = Vec::new();
        for &(i, r) in &d.takes {
            if pieces.last().is_none_or(|(_, l)| r.start >= l.end) {
                pieces.push((&items[i], r));
            }
        }
        if Document::voice(&d.text, 0..d.text.len(), &pieces).is_some() {
            built += 1;
            takes += pieces.len();
        }
    }
    println!(
        "{} documents, {built} build as voice windows with {takes} takes heard",
        docs.len()
    );
    let spelled = items.iter().filter(|p| p.written != p.tokens).count();
    println!(
        "{} takes usable, {spelled} with punctuation, {} with document text",
        items.len(),
        around.len()
    );
    for p in items.iter().take(3) {
        println!("  {:?} | {:?}", text(&p.tokens), text(&p.written));
    }
}

/// Loads the whole corpus on the CPU, which also writes the length cache.
#[test]
#[ignore]
fn corpus_loads() {
    let t = Instant::now();
    let corpus = Corpus::load(&Utf8Tokenizer::new(), 4);
    println!("{} items in {:.1?}", corpus.items.len(), t.elapsed());
}

#[test]
fn a_document_reads_text_and_hears_its_heard_utterances() {
    let items = [
        written("once upon a time", "Once upon a time,"),
        written("there was a king", "there was a king."),
        written("he had a crown", "He had a crown."),
    ];
    let refs: Vec<&Prepared> = items.iter().collect();
    let doc = Document::new(&refs, &[1]).unwrap();
    assert_eq!(
        text(&doc.tokens),
        "Once upon a time, there was a king He had a crown."
    );
    // "Once upon a time" "," then the heard words, each with its embedding row.
    assert_eq!(doc.heard, vec![(5, 0), (6, 1), (7, 2), (8, 3)]);
    let words: Vec<String> = doc
        .heard
        .iter()
        .map(|&(w, _)| text(&doc.tokens[doc.words[w].start..doc.words[w].end]))
        .collect();
    assert_eq!(words, ["there ", "was ", "a ", "king "]);
}

#[test]
fn a_prompt_is_found_in_its_typographic_document() {
    let doc = "Intro.\nA disk \u{2014} even \u{2018}Windows\u{2019} \u{2014} might crash. You\u{2019}ll see.";
    let at = VoiceDoc::locate(doc, "A disk - even 'Windows' - might crash.").unwrap();
    assert_eq!(
        &doc[at.start..at.end],
        "A disk \u{2014} even \u{2018}Windows\u{2019} \u{2014} might crash."
    );
    assert!(VoiceDoc::locate(doc, "a cat").is_none());
}

#[test]
fn a_voice_document_hears_its_takes_where_they_stand() {
    let page = "Intro text here. There was a king. He had a crown. The end.";
    let a = written("there was a king", "There was a king.");
    let b = written("he had a crown", "He had a crown.");
    let ra = VoiceDoc::locate(page, "There was a king.").unwrap();
    let rb = VoiceDoc::locate(page, "He had a crown.").unwrap();
    let doc = Document::voice(page, 6..page.len(), &[(&a, ra), (&b, rb)]).unwrap();
    assert_eq!(
        text(&doc.tokens),
        "text here. There was a king He had a crown The end."
    );
    let heard: Vec<String> = doc
        .heard
        .iter()
        .map(|&(w, _)| text(&doc.tokens[doc.words[w].start..doc.words[w].end]))
        .collect();
    assert_eq!(
        heard,
        [
            "There ", "was ", "a ", "king ", "He ", "had ", "a ", "crown "
        ]
    );
    assert_eq!(
        doc.heard.iter().map(|&(_, e)| e).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
}

#[test]
fn a_chained_batch_is_one_row_with_each_utterance_at_its_offset() {
    let mut a = utterance("one two");
    a.t_in = 41;
    a.segments = WordSegments::from_ends(&[3, 9]);
    let mut b = utterance("three four five");
    b.t_in = 24;
    b.segments = WordSegments::from_ends(&[1, 4, 5]);
    let batch = Batch {
        items: vec![
            std::borrow::Cow::Borrowed(&a),
            std::borrow::Cow::Borrowed(&b),
        ],
        speeds: Vec::new(),
        windows: Vec::new(),
        feats: Vec::new(),
        t_in: (10 + 6) * 4,
        chain: vec![0, 10],
    };
    assert_eq!(batch.rows(), 1);
    assert_eq!(batch.frames(1, 16, 4), (10, 6));
    let segs = &batch.segments()[0];
    let ends: Vec<usize> = segs.0.iter().map(|s| s.last()).collect();
    assert_eq!(ends, vec![3, 9, 11, 14, 15]);
}
