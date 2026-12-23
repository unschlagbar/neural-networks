//! Scoring passages in packed windows: each passage is its own document, so one
//! forward pass scores dozens of them, and only the targets are decoded.

use std::range::Range;

use crate::config::{MAX_WINDOW_TOKENS, WORDS_PER_SEQ};
use crate::gpu::Gpu;
use crate::gpu::hierarchical::Hierarchical;
use crate::segment;
use crate::tokenizer_utf8::{END_TOKEN, Utf8Tokenizer};

/// One passage as the trainer would read it: tokens closed by `<END>`, split into words.
pub(crate) struct Passage {
    tokens: Vec<u16>,
    /// Word ranges into `tokens`, the `<END>` word last.
    words: Vec<Range<usize>>,
    /// First word of the target; the target runs up to the `<END>` word.
    target: usize,
}

impl Passage {
    /// `text` scored from byte `cut` to its end. `None` when `cut` is not a word
    /// border, would make the target the document's first word (which carries no
    /// loss), or markup shifted the bytes.
    pub(crate) fn new(tokenizer: &Utf8Tokenizer, text: &str, cut: usize) -> Option<Passage> {
        let mut tokens = tokenizer.to_tokens_markup(text);
        if tokens.len() != text.len() {
            return None;
        }
        tokens.push(END_TOKEN);
        let mut words = Vec::new();
        let mut start = 0;
        for end in segment::word_ends(&tokens) {
            let end = end as usize;
            if end > start {
                words.push(Range { start, end });
            }
            start = end;
        }
        let target = words.iter().position(|w| w.start == cut)?;
        (target >= 1 && target + 1 < words.len()).then_some(Passage {
            tokens,
            words,
            target,
        })
    }

    /// `text` scored on its last word: everything after the last whitespace.
    pub(crate) fn last_word(tokenizer: &Utf8Tokenizer, text: &str) -> Option<Passage> {
        let (at, ws) = text.char_indices().rev().find(|(_, c)| c.is_whitespace())?;
        Passage::new(tokenizer, text, at + ws.len_utf8())
    }
}

/// Passages packed into one window, each its own document.
#[derive(Default)]
struct Window {
    tokens: Vec<usize>,
    words: Vec<Range<usize>>,
    doc_starts: Vec<usize>,
    /// Passage owning each word, or `usize::MAX` for words that are not a target.
    owner: Vec<usize>,
    /// The word closes its passage's target: nothing after it is given, so a space
    /// after it is as good as the target's end.
    closes: Vec<bool>,
}

impl Window {
    fn fits(&self, p: &Passage) -> bool {
        self.words.len() + p.words.len() <= WORDS_PER_SEQ
            && self.tokens.len() + p.tokens.len() <= MAX_WINDOW_TOKENS
    }

    fn push(&mut self, id: usize, p: &Passage) {
        let (base_tok, base_word) = (self.tokens.len(), self.words.len());
        self.doc_starts.push(base_word);
        self.tokens.extend(p.tokens.iter().map(|&t| t as usize));
        for (i, w) in p.words.iter().enumerate() {
            self.words.push(Range {
                start: base_tok + w.start,
                end: base_tok + w.end,
            });
            let target = i >= p.target && i + 1 < p.words.len();
            self.owner.push(if target { id } else { usize::MAX });
            self.closes.push(i + 2 == p.words.len());
        }
    }

    /// One flag per decoded word: word `w` is decoded as entry `w - 1`.
    fn scored(&self) -> Vec<bool> {
        self.owner[1..].iter().map(|&o| o != usize::MAX).collect()
    }
}

/// Every passage's target scored by the model.
pub(crate) struct Scores {
    /// Nats over the target's chars and each word's closing `[W]`, the last one
    /// merged with `' '`.
    pub nll: Vec<f64>,
    /// Greedy decoding spells the whole target.
    pub greedy: Vec<bool>,
    pub windows: usize,
}

/// A checkpoint loaded for scoring passages.
pub(crate) struct EvalModel {
    pub gpu: Gpu,
    pub model: Hierarchical,
}

impl EvalModel {
    /// The model in forward-only eval mode; exits the process on failure.
    pub(crate) fn load(model_path: &str, tokenizer: &Utf8Tokenizer) -> Self {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("No CUDA GPU available ({e}).");
                std::process::exit(2);
            }
        };
        let mut model =
            match Hierarchical::load_eval(&gpu, model_path, tokenizer.w_token() as usize) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Could not load '{model_path}': {e}");
                    std::process::exit(2);
                }
            };
        model.set_offload(&gpu, false);
        model.set_forward_only(true);
        Self { gpu, model }
    }

    /// Every passage's target scored by the model.
    pub(crate) fn score(&mut self, passages: &[Passage]) -> Scores {
        let mut nll = vec![0.0; passages.len()];
        let mut greedy = vec![true; passages.len()];
        let mut scored_words = vec![0usize; passages.len()];
        let mut next = 0;
        let mut windows = 0;
        while next < passages.len() {
            let mut win = Window::default();
            while next < passages.len() && win.fits(&passages[next]) {
                win.push(next, &passages[next]);
                next += 1;
            }
            assert!(
                !win.words.is_empty(),
                "passage {next} does not fit in one window"
            );
            win.doc_starts.push(win.words.len());
            self.model.set_doc_starts(&win.doc_starts);
            for s in self
                .model
                .score_words(&self.gpu, &win.tokens, &win.words, &win.scored())
            {
                let p = win.owner[s.word];
                if win.closes[s.word] {
                    nll[p] += s.nll_open;
                    greedy[p] &= s.greedy_open;
                } else {
                    nll[p] += s.nll;
                    greedy[p] &= s.greedy;
                }
                scored_words[p] += 1;
            }
            windows += 1;
        }
        for (p, passage) in passages.iter().enumerate() {
            let want = passage.words.len() - 1 - passage.target;
            assert_eq!(scored_words[p], want, "passage {p}: target words scored");
        }
        Scores {
            nll,
            greedy,
            windows,
        }
    }
}
