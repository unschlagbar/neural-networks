//! Validation and the reports `ae2e` prints.

use super::CONTEXT_AT;
use super::batch::Batch;
use super::corpus::Corpus;
use super::prepared::Prepared;
use super::scores::{Meter, WindowLosses};
use super::trainer::E2Trainer;
use crate::audio::ctc::{Ctc, CtcAlphabet};
use crate::audio::segments::{CountAligner, DurationPrior, ENC_FRAME_S, WordSegments};
use crate::config::{AUDIO_BATCH, AUDIO_HOP, AUDIO_SR};
use crate::gpu::hierarchical::Window as TextWindow;
use std::collections::HashMap;
use std::range::Range;

impl E2Trainer {
    pub(super) fn validate(&mut self, corpus: &Corpus, val: &[usize]) -> Meter {
        let mut meter = Meter::default();
        for chunk in val.chunks(AUDIO_BATCH) {
            let out = self.window(&mut corpus.batch(chunk, false), false, usize::MAX);
            meter.add(&out);
        }
        meter
    }

    /// The same utterances scored with their words cut three ways: at the
    /// MFA alignment, at this encoder's own CTC forced alignment (how the takes
    /// are cut for training), and where its boundary head puts the known
    /// number of words (how a take is cut live). What each way costs is what
    /// the segmentation costs.
    pub(super) fn misheard_report(&mut self, corpus: &Corpus, items: &[usize], table: &str) {
        let c = self.enc.cfg;
        let ctc = Ctc {
            vocab: CtcAlphabet::SIZE,
        };
        let (mut wrong, mut said): (HashMap<String, usize>, HashMap<String, usize>) = (HashMap::new(), HashMap::new());
        for chunk in items.chunks(AUDIO_BATCH) {
            let refs: Vec<&Prepared> = chunk.iter().map(|&i| &corpus.items[i]).collect();
            let batch = Batch::new(refs, &corpus.stats, None);
            let none = vec![WordSegments::default(); chunk.len()];
            let out = self.enc.forward(&self.gpu, &batch.feats, chunk.len(), batch.t_in, &none, &self.cache);
            let chars = out.ctc.to_host(&self.gpu).data;
            self.enc.discard();
            for (b, p) in batch.items.iter().enumerate() {
                let own = p.t_in / c.stride;
                let heard = CtcAlphabet::decode(&ctc.greedy(&chars[b * out.t_out * c.ctc..(b * out.t_out + own) * c.ctc]));
                let reference = CtcAlphabet::decode(&p.chars);
                let (r, h): (Vec<&str>, Vec<&str>) = (reference.split_whitespace().collect(), heard.split_whitespace().collect());
                // Word-level edit distance; walking back marks each said word kept or not.
                let mut d = vec![vec![0usize; h.len() + 1]; r.len() + 1];
                for i in 0..=r.len() {
                    for j in 0..=h.len() {
                        d[i][j] = if i == 0 || j == 0 {
                            i + j
                        } else {
                            (d[i - 1][j - 1] + usize::from(r[i - 1] != h[j - 1])).min(d[i - 1][j] + 1).min(d[i][j - 1] + 1)
                        };
                    }
                }
                let (mut i, mut j) = (r.len(), h.len());
                while i > 0 {
                    if j > 0 && d[i][j] == d[i - 1][j - 1] + usize::from(r[i - 1] != h[j - 1]) {
                        if r[i - 1] != h[j - 1] {
                            *wrong.entry(r[i - 1].to_string()).or_default() += 1;
                        }
                        i -= 1;
                        j -= 1;
                    } else if j > 0 && d[i][j] == d[i][j - 1] + 1 {
                        j -= 1;
                    } else {
                        *wrong.entry(r[i - 1].to_string()).or_default() += 1;
                        i -= 1;
                    }
                }
                for w in &r {
                    *said.entry(w.to_string()).or_default() += 1;
                }
            }
        }
        let total: usize = said.values().sum();
        let missed: usize = wrong.values().sum();
        println!("    {missed} of {total} said words heard wrong ({:.1}%); most often:", 100.0 * missed as f32 / total.max(1) as f32);
        let mut ranked: Vec<(&String, &usize)> = wrong.iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let line: Vec<String> = ranked.iter().take(60).map(|(w, n)| format!("{w} {n}/{}", said[*w])).collect();
        for row in line.chunks(10) {
            println!("      {}", row.join(", "));
        }
        let mut rows: Vec<(&String, &usize)> = said.iter().collect();
        rows.sort();
        let tsv: String = rows.iter().map(|(w, n)| format!("{w}\t{}\t{n}\n", wrong.get(*w).unwrap_or(&0))).collect();
        if let Err(e) = std::fs::write(table, tsv) {
            println!("    {table}: {e}");
        }
    }

    pub(super) fn segmentation_report(&mut self, corpus: &Corpus, items: &[usize]) {
        let c = self.enc.cfg;
        let ctc = Ctc {
            vocab: CtcAlphabet::SIZE,
        };
        let per_frame = c.ctc / CtcAlphabet::SIZE;
        let cols = c.delay + 1;
        let aligner = CountAligner {
            delay: c.delay,
            from_col: 0,
            off_peak: 3.0,
        };
        let prior = DurationPrior {
            sigma: 0.5,
            weight: 1.0,
            max_frames: 100,
        };
        let (mut by_ctc, mut by_head) = (HashMap::new(), HashMap::new());
        for chunk in items.chunks(AUDIO_BATCH) {
            let refs: Vec<&Prepared> = chunk.iter().map(|&i| &corpus.items[i]).collect();
            let batch = Batch::new(refs, &corpus.stats, None);
            let none = vec![WordSegments::default(); chunk.len()];
            let out = self.enc.forward(&self.gpu, &batch.feats, chunk.len(), batch.t_in, &none, &self.cache);
            let boundary = out.boundary.to_host(&self.gpu).data;
            let chars = out.ctc.to_host(&self.gpu).data;
            self.enc.discard();
            for (b, p) in batch.items.iter().enumerate() {
                let own = p.t_in / c.stride;
                let seconds = (p.t_in * AUDIO_HOP) as f32 / AUDIO_SR as f32;
                let contiguous = |ends: Vec<f32>| -> Vec<(f32, f32)> {
                    let mut start = 0.0;
                    ends.into_iter()
                        .map(|e| {
                            let w = (start, e.min(seconds));
                            start = w.1;
                            w
                        })
                        .collect()
                };
                let rows = &chars[b * out.t_out * c.ctc..(b * out.t_out + own) * c.ctc];
                if let Some(last) = ctc.align(rows, &p.chars) {
                    let ends = CtcAlphabet::word_ends(&p.chars)
                        .iter()
                        .map(|&k| (last[k] / per_frame + 1) as f32 * ENC_FRAME_S)
                        .collect();
                    by_ctc.insert(p.index, contiguous(ends));
                }
                let logits = &boundary[b * out.t_out * cols..(b * out.t_out + own) * cols];
                let lens: Vec<usize> = p.words.iter().map(|r| r.end - r.start).collect();
                if let Some(ends) = aligner.align_words(logits, own, &lens, prior) {
                    by_head.insert(p.index, contiguous(ends.iter().map(|&e| (e + 1) as f32 * ENC_FRAME_S).collect()));
                }
            }
        }
        for (name, cut) in [("MFA", None), ("CTC aligned", Some(&by_ctc)), ("boundary head", Some(&by_head))] {
            let mut meter = Meter::default();
            for chunk in items.chunks(AUDIO_BATCH) {
                let refs: Vec<&Prepared> = chunk.iter().map(|&i| &corpus.items[i]).collect();
                let times = |i: usize| cut.and_then(|m: &HashMap<usize, Vec<(f32, f32)>>| m.get(&i).cloned());
                let mut batch = Batch::with_times(refs, &corpus.stats, None, &times);
                batch.windows = chunk.iter().map(|&i| corpus.window(i, false, false)).collect();
                meter.add(&self.window(&mut batch, false, usize::MAX));
            }
            let covered = cut.map_or(items.len(), |m| m.len());
            println!("    {name:13} ({covered} of {}) | {}", items.len(), meter.summary());
        }
    }

    /// How much of what an utterance tells the text model about the words
    /// after it arrives through the audio. At each position `k` of
    /// `CONTEXT_AT` after the utterance, the next-word loss from the text after
    /// it alone (no context), with the transcript (teacher), with the audio
    /// (student) and with the audio words in scrambled order; "recovered" is
    /// the share of the context's benefit the audio delivers,
    /// (none − student) / (none − teacher).
    pub(super) fn context_report(&mut self, corpus: &Corpus, items: &[usize]) {
        let last = *CONTEXT_AT.last().unwrap();
        // [none, teacher, student, scrambled] per position.
        let mut sums = [[0.0f64; 4]; CONTEXT_AT.len()];
        let mut windows = 0;
        let hc = self.enc.cfg.out;
        for chunk in items.chunks(AUDIO_BATCH) {
            let batch = corpus.batch(chunk, false);
            let out = self.enc.forward(
                &self.gpu,
                &batch.feats,
                batch.items.len(),
                batch.t_in,
                &batch.segments(),
                &self.cache,
            );
            let embeds = out
                .embeddings
                .as_ref()
                .expect("every utterance has words")
                .to_host(&self.gpu)
                .data;
            self.enc.discard();
            let mut row = 0;
            for w in &batch.windows {
                let n = w.audio;
                let audio = embeds[row * hc..(row + n) * hc].to_vec();
                row += n;
                if w.cont < last {
                    continue;
                }
                windows += 1;
                let text = self.text_rows(w);
                let scrambled: Vec<f32> = (0..n)
                    .flat_map(|i| {
                        let j = (i + n / 2) % n;
                        audio[j * hc..(j + 1) * hc].to_vec()
                    })
                    .collect();
                let heard = self.given(w, &audio, &text);
                let scrambled = self.given(w, &scrambled, &text);
                // The text after the utterance as a window of its own.
                let start = w.prefix + w.audio;
                let off = w.words[start].start;
                let tail_tokens = w.tokens[off..].to_vec();
                let tail_words: Vec<Range<usize>> = w.words[start..]
                    .iter()
                    .map(|r| Range::from(r.start - off..r.end - off))
                    .collect();
                for (i, &k) in CONTEXT_AT.iter().enumerate() {
                    // Decoded word `d` predicts word `d + 1`.
                    let mut mask = vec![false; w.decoded()];
                    mask[start + k - 2] = true;
                    let none = if k >= 2 {
                        let mut m = vec![false; tail_words.len() - 1];
                        m[k - 2] = true;
                        self.model.eval_window(
                            &self.gpu,
                            TextWindow::new(&tail_tokens, &tail_words).mask(Some(&m)),
                        );
                        self.model.last_word_loss()
                    } else {
                        0.0
                    };
                    let row = [
                        none,
                        self.teacher_on(w, &mask),
                        self.student_on(&heard, w, &mask),
                        self.student_on(&scrambled, w, &mask),
                    ];
                    for (s, x) in sums[i].iter_mut().zip(row) {
                        *s += x as f64;
                    }
                }
            }
        }
        let n = windows.max(1) as f64;
        println!("    context over {windows} windows with ≥ {last} words after the utterance:");
        println!("      k   no context  teacher  student  scrambled  recovered");
        for (i, &k) in CONTEXT_AT.iter().enumerate() {
            let [none, teacher, student, scrambled] = sums[i].map(|s| s / n);
            if k < 2 {
                println!("      {k:2}       —      {teacher:7.3}  {student:7.3}  {scrambled:9.3}      —");
            } else {
                println!(
                    "      {k:2}  {none:9.3}  {teacher:7.3}  {student:7.3}  {scrambled:9.3}  {:7.0}%",
                    100.0 * (none - student) / (none - teacher)
                );
            }
        }
    }

    /// The held-out windows of `batch` one by one: the student on its own
    /// words, the first word after them and the text after them, the same
    /// with the audio words rotated as the control, and the teacher reading.
    pub(super) fn validate_text(
        &mut self,
        batch: &Batch,
        embeds: &[f32],
        own: &mut WindowLosses,
        next: &mut WindowLosses,
        after: &mut WindowLosses,
    ) -> Vec<(usize, Vec<f32>, String)> {
        let hc = self.enc.cfg.out;
        let mut heard_words = Vec::new();
        let mut row = 0;
        for (p, w) in batch.items.iter().zip(&batch.windows) {
            let n = w.audio;
            let audio = &embeds[row * hc..(row + n) * hc];
            let text = self.text_rows(w);
            let target = self.word_rows(w);
            for j in 0..n {
                let r = w.words[w.prefix + j];
                let word: String = w.tokens[r.start..r.end]
                    .iter()
                    .map(|&c| (c as u8 as char).to_ascii_lowercase())
                    .filter(|c| c.is_alphanumeric() || *c == '\'')
                    .collect();
                heard_words.push((row + j, target[j * hc..(j + 1) * hc].to_vec(), word));
            }
            let t = self.val_teacher(p.index, w);
            own.teachers.push(t.own);
            if let Some((t_next, t_after)) = t.after {
                next.teachers.push(t_next);
                after.teachers.push(t_after);
            }
            let rotated: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let j = (i + n / 2) % n;
                    audio[j * hc..(j + 1) * hc].iter().copied()
                })
                .collect();
            for (rows, control) in [(audio, false), (&rotated[..], true)] {
                let given = self.given(w, rows, &text);
                let o = self.student_on(&given, w, &w.audio_mask());
                let a = (w.cont > 0).then(|| {
                    (
                        self.student_on(&given, w, &w.next_mask()),
                        self.student_on(&given, w, &w.cont_mask()),
                    )
                });
                let (o_l, n_l, a_l) = if control {
                    (&mut own.controls, &mut next.controls, &mut after.controls)
                } else {
                    (&mut own.student, &mut next.student, &mut after.student)
                };
                o_l.push(o);
                if let Some((n, a)) = a {
                    n_l.push(n);
                    a_l.push(a);
                }
            }
            row += n;
        }
        heard_words
    }
}
