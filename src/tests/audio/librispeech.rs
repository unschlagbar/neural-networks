use super::*;

const GRID: &str = r#"File type = "ooTextFile"
item []:
	item [1]:
		class = "IntervalTier"
		name = "words"
		xmin = 0.0
		xmax = 1.2
		intervals: size = 3
			intervals [1]:
				xmin = 0.0
				xmax = 0.370
				text = ""
			intervals [2]:
				xmin = 0.370
				xmax = 0.720
				text = "i'm"
			intervals [3]:
				xmin = 0.720
				xmax = 1.2
				text = "well"
	item [2]:
		class = "IntervalTier"
		name = "phones"
		xmin = 0.0
		xmax = 1.2
		intervals: size = 1
			intervals [1]:
				xmin = 0.0
				xmax = 1.2
				text = "AY1"
"#;

#[test]
fn the_index_holds_what_was_scanned() {
    let dir = std::env::temp_dir().join(format!("nn-libri-index-{}", std::process::id()));
    let words = TextGrid::words(GRID).unwrap();
    let corpus = LibriSpeech {
        utterances: vec![
            Utterance {
                id: "1-2-3".into(),
                speaker: "1".into(),
                audio: PathBuf::from("/a/1-2-3.flac"),
                words: words.clone(),
                written: Some("I'm well.".into()),
            },
            Utterance {
                id: "4-5-6".into(),
                speaker: "4".into(),
                audio: PathBuf::from("/a/4-5-6.flac"),
                words,
                written: None,
            },
        ],
    };
    let path = dir.join("index").join("x.tsv");
    corpus.write_index(&path).unwrap();
    let back = LibriSpeech::read_index(&path).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(back.utterances.len(), 2);
    for (a, b) in back.utterances.iter().zip(&corpus.utterances) {
        assert_eq!(
            (&a.id, &a.speaker, &a.audio, &a.words, &a.written),
            (&b.id, &b.speaker, &b.audio, &b.words, &b.written)
        );
    }
}

#[test]
fn reads_the_words_tier_only() {
    let words = TextGrid::words(GRID).unwrap();
    assert_eq!(
        words,
        vec![
            AlignedWord {
                text: "i'm".into(),
                start: 0.37,
                end: 0.72
            },
            AlignedWord {
                text: "well".into(),
                start: 0.72,
                end: 1.2
            },
        ]
    );
    let u = Utterance {
        id: "1-2-3".into(),
        speaker: "1".into(),
        audio: PathBuf::new(),
        words,
        written: None,
    };
    assert_eq!(u.text(), "I'm well");
}
