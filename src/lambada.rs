//! LAMBADA (mode `hl`): predict the last word of each passage from the passage
//! before it, on the GPU. Accuracy counts a passage when greedy decoding spells
//! the target exactly and ends it, with `[W]` or with a space (whitespace attaches
//! to the word before it, and the passage does not say what follows the target);
//! perplexity is over the target's chars plus that ending. Passages are packed into windows as separate documents,
//! so one forward pass scores dozens of them, and only the targets are decoded.

use std::{fs, range::Range, time::Instant};

use crate::config::{LAMBADA_DATA, MAX_WINDOW_TOKENS, WORDS_PER_SEQ};
use crate::gpu::Gpu;
use crate::gpu::hierarchical::Hierarchical;
use crate::segment;
use crate::sft::json_string_field;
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
}

/// The last word after the last whitespace is the target.
fn passage(tokenizer: &Utf8Tokenizer, text: &str) -> Option<Passage> {
    let (at, ws) = text.char_indices().rev().find(|(_, c)| c.is_whitespace())?;
    Passage::new(tokenizer, text, at + ws.len_utf8())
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

pub(crate) fn score(gpu: &Gpu, model: &mut Hierarchical, passages: &[Passage]) -> Scores {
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
        assert!(!win.words.is_empty(), "passage {next} does not fit in one window");
        win.doc_starts.push(win.words.len());
        model.set_doc_starts(&win.doc_starts);
        for s in model.score_words(gpu, &win.tokens, &win.words, &win.scored()) {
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

/// The model in forward-only eval mode; exits the process on failure.
pub(crate) fn load_model(model_path: &str, tokenizer: &Utf8Tokenizer) -> (Gpu, Hierarchical) {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("No CUDA GPU available ({e}).");
            std::process::exit(2);
        }
    };
    let mut model = match Hierarchical::load_eval(&gpu, model_path, tokenizer.w_token() as usize) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Could not load '{model_path}': {e}");
            std::process::exit(2);
        }
    };
    model.set_offload(&gpu, false);
    model.set_forward_only(true);
    (gpu, model)
}

pub fn run(model_path: &str) {
    let raw = match fs::read_to_string(LAMBADA_DATA) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "Could not read '{LAMBADA_DATA}': {e}\n\
                 Fetch it from https://huggingface.co/datasets/EleutherAI/lambada_openai \
                 (data/lambada_test_en.jsonl)."
            );
            std::process::exit(2);
        }
    };
    let tokenizer = Utf8Tokenizer::new();
    let texts: Vec<String> = raw
        .lines()
        .filter_map(|l| json_string_field(l, "text"))
        .collect();
    let passages: Vec<Passage> = texts.iter().filter_map(|t| passage(&tokenizer, t)).collect();
    let skipped = texts.len() - passages.len();

    let (gpu, mut model) = load_model(model_path, &tokenizer);
    println!(
        "LAMBADA: {} passages ({skipped} skipped), model '{model_path}' step {}",
        passages.len(),
        model.step_count
    );

    let start = Instant::now();
    let Scores {
        nll,
        greedy,
        windows,
    } = score(&gpu, &mut model, &passages);

    let n = passages.len() as f64;
    let acc = greedy.iter().filter(|&&g| g).count() as f64 / n;
    let ppl = (nll.iter().sum::<f64>() / n).exp();
    println!(
        "accuracy {:.2}% | target ppl {ppl:.2} | {windows} windows | {:.1?}",
        acc * 100.0,
        start.elapsed()
    );
    append_log(model_path, model.step_count, acc * 100.0, ppl);
}

/// Appends `step,accuracy,ppl` to `logs/<model>_lambada.csv`, one row per run.
fn append_log(model_path: &str, step: impl std::fmt::Display, acc: f64, ppl: f64) {
    use std::io::Write;
    let name = std::path::Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let path = format!("logs/{name}_lambada.csv");
    fs::create_dir_all("logs").ok();
    let is_new = fs::metadata(&path).map(|m| m.len() == 0).unwrap_or(true);
    let file = fs::OpenOptions::new().create(true).append(true).open(&path);
    let result = file.and_then(|mut f| {
        if is_new {
            writeln!(f, "step,accuracy,ppl")?;
        }
        writeln!(f, "{step},{acc:.4},{ppl:.4}")
    });
    match result {
        Ok(()) => println!("logged to {path}"),
        Err(e) => eprintln!("Could not write '{path}': {e}"),
    }
}
