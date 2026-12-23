//! Scores and running meters of the audio encoder's heads, and the contrastive term between heard and written words.

use crate::audio::segments::WordSegments;
use crate::config::{BOUNDARY_TOLERANCE, EMBED_CONTRAST_TEMP, EMBED_CONTRAST_WEIGHT};
use rayon::prelude::*;

/// Word ends found within the tolerance, for precision and recall.
#[derive(Default)]
pub(super) struct BoundaryScore {
    pub(super) true_pos: usize,
    pub(super) predicted: usize,
    pub(super) labelled: usize,
    /// Relative error of the boundary probability mass against the word
    /// count, summed over utterances.
    pub(super) count_err: f32,
    pub(super) counted: usize,
}

impl BoundaryScore {
    pub(super) fn add(&mut self, decided: &[usize], segs: &WordSegments) {
        self.predicted += decided.len();
        self.labelled += segs.len();
        self.true_pos += segs
            .0
            .iter()
            .filter(|s| {
                decided
                    .iter()
                    .any(|&e| e.abs_diff(s.last()) <= BOUNDARY_TOLERANCE)
            })
            .count();
    }

    pub(super) fn merge(&mut self, other: &Self) {
        self.true_pos += other.true_pos;
        self.predicted += other.predicted;
        self.labelled += other.labelled;
        self.count_err += other.count_err;
        self.counted += other.counted;
    }

    pub(super) fn precision(&self) -> f32 {
        self.true_pos as f32 / self.predicted.max(1) as f32
    }

    pub(super) fn recall(&self) -> f32 {
        self.true_pos as f32 / self.labelled.max(1) as f32
    }

    pub(super) fn f1(&self) -> f32 {
        let (p, r) = (self.precision(), self.recall());
        if p + r > 0.0 {
            2.0 * p * r / (p + r)
        } else {
            0.0
        }
    }

    pub(super) fn summary(&self) -> String {
        format!(
            "F1 {:.3} (precision {:.3}, recall {:.3}, {:.2} ends per word)",
            self.f1(),
            self.precision(),
            self.recall(),
            self.predicted as f32 / self.labelled.max(1) as f32
        )
    }
}

/// Next-word losses of the student, its control and the teacher, summed over
/// windows.
#[derive(Default)]
pub(super) struct Losses {
    pub(super) student: f32,
    pub(super) control: f32,
    pub(super) controls: usize,
    pub(super) teacher: f32,
    pub(super) teachers: usize,
    pub(super) windows: usize,
}

impl Losses {
    pub(super) fn add(&mut self, l: &WindowLosses) {
        self.student += l.student.iter().sum::<f32>();
        self.control += l.controls.iter().sum::<f32>();
        self.controls += l.controls.len();
        self.teacher += l.teachers.iter().sum::<f32>();
        self.teachers += l.teachers.len();
        self.windows += l.student.len();
    }

    pub(super) fn summary(&self, rotated: &str) -> String {
        let w = self.windows.max(1) as f32;
        let control = if self.controls > 0 {
            format!(" ({rotated} {:.3})", self.control / self.controls as f32)
        } else {
            String::new()
        };
        if self.teachers == 0 {
            return format!("student {:.3}{control}", self.student / w);
        }
        format!(
            "student {:.3}{control} teacher {:.3} gap {:+.3}",
            self.student / w,
            self.teacher / w,
            (self.student - self.teacher) / w,
        )
    }
}

/// Losses summed over windows, and the boundary loss over batches.
#[derive(Default)]
pub(super) struct Meter {
    /// Seconds loading batches and in the text model.
    pub(super) load_s: f32,
    pub(super) text_s: f32,
    /// Training: every trained prediction. Validation: the utterances' own
    /// words.
    pub(super) own: Losses,
    /// Validation: the first word after the utterances, and all the text after
    /// them.
    pub(super) next: Losses,
    pub(super) after: Losses,
    pub(super) bce: f32,
    pub(super) batches: usize,
    pub(super) boundaries: BoundaryScore,
    pub(super) ctc: CtcScore,
    /// Heard words whose nearest text word in the batch is their own, of all.
    pub(super) matched: (usize, usize),
    pub(super) head_cut: (usize, usize),
}

impl Meter {
    pub(super) fn add(&mut self, out: &WindowOut) {
        self.head_cut.0 += out.head_cut.0;
        self.head_cut.1 += out.head_cut.1;
        self.text_s += out.text_s;
        self.own.add(&out.own);
        self.next.add(&out.next);
        self.after.add(&out.after);
        self.bce += out.bce;
        self.batches += 1;
        self.boundaries.merge(&out.boundaries);
        self.ctc.merge(&out.ctc);
        self.matched.0 += out.matched.0;
        self.matched.1 += out.matched.1;
    }

    pub(super) fn summary(&self) -> String {
        let after = if self.after.windows > 0 {
            format!(
                " | next word: {} | text after: {}",
                self.next.summary("audio rotated"),
                self.after.summary("audio rotated")
            )
        } else {
            String::new()
        };
        let matched = if self.matched.1 > 0 {
            format!(" | word match {:.1}%", 100.0 * self.matched.0 as f32 / self.matched.1 as f32)
        } else {
            String::new()
        };
        format!(
            "{}{after} | boundary bce {:.3} F1 {:.3} count ±{:.1}% | {}{matched}",
            self.own.summary("words rotated"),
            self.bce / self.batches.max(1) as f32,
            self.boundaries.f1(),
            100.0 * self.boundaries.count_err / self.boundaries.counted.max(1) as f32,
            self.ctc.summary()
        )
    }
}

/// One loss per window: the student's, the control's (its audio words
/// rotated, validation only) and the teacher's, reading the transcript.
#[derive(Default)]
pub(super) struct WindowLosses {
    pub(super) student: Vec<f32>,
    pub(super) controls: Vec<f32>,
    pub(super) teachers: Vec<f32>,
}

/// What one batch produced.
#[derive(Default)]
pub(super) struct WindowOut {
    /// Seconds spent in the text model.
    pub(super) text_s: f32,
    /// Utterances pooled at the boundary head's own cut, of all in the batch.
    pub(super) head_cut: (usize, usize),
    /// Items the character head heard well enough to align again, with their
    /// word times.
    pub(super) realigned: Vec<(usize, Vec<(f32, f32)>)>,
    /// Heard words whose nearest text word in the batch is their own, of all.
    pub(super) matched: (usize, usize),
    pub(super) own: WindowLosses,
    pub(super) next: WindowLosses,
    pub(super) after: WindowLosses,
    pub(super) bce: f32,
    pub(super) boundaries: BoundaryScore,
    pub(super) ctc: CtcScore,
}

/// The character head: CTC loss per character and greedy-decoded errors.
#[derive(Default)]
pub(super) struct CtcScore {
    pub(super) loss: f32,
    /// Characters of the utterances `loss` covers.
    pub(super) loss_chars: usize,
    pub(super) errors: usize,
    pub(super) chars: usize,
    /// Utterances whose transcript did not fit in their CTC steps.
    pub(super) skipped: usize,
}

impl CtcScore {
    pub(super) fn merge(&mut self, other: &Self) {
        self.loss += other.loss;
        self.loss_chars += other.loss_chars;
        self.errors += other.errors;
        self.chars += other.chars;
        self.skipped += other.skipped;
    }

    pub(super) fn summary(&self) -> String {
        let skipped = if self.skipped > 0 {
            format!(" ({} skipped)", self.skipped)
        } else {
            String::new()
        };
        format!(
            "ctc {:.3}/char CER {:.1}%{skipped}",
            self.loss / self.loss_chars.max(1) as f32,
            100.0 * self.errors as f32 / self.chars.max(1) as f32
        )
    }
}

/// The heard words of a batch against their text words: each heard word's row
/// in `embeds` (`[·, hc]`), its text embedding, and the word itself.
pub(super) struct HeardContrast<'a> {
    pub(super) embeds: &'a [f32],
    pub(super) hc: usize,
    pub(super) words: &'a [(usize, Vec<f32>, String)],
}

impl HeardContrast<'_> {
    /// Scores the contrastive term between heard words and text words: for each heard
    /// word, a softmax over the cosines (at temperature `EMBED_CONTRAST_TEMP`) to
    /// the text embeddings of every word heard in the batch, trained towards its
    /// own; other occurrences of the same word are left out of its softmax. With
    /// `d`, adds `EMBED_CONTRAST_WEIGHT` times the gradient of the mean loss to
    /// the rows of `d`. Returns how many heard words have their own text word
    /// nearest, of all.
    pub(super) fn score(&self, d: Option<&mut Vec<f32>>) -> (usize, usize) {
        let Self { embeds, hc, words } = *self;
        let n = words.len();
        if n < 2 {
            return (0, 0);
        }
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let audio: Vec<&[f32]> = words.iter().map(|(r, _, _)| &embeds[r * hc..(r + 1) * hc]).collect();
        let a_norm: Vec<f32> = audio.iter().map(|a| norm(a)).collect();
        let t_norm: Vec<f32> = words.iter().map(|(_, t, _)| norm(t)).collect();
        let cos: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let dot: f32 = audio[i].iter().zip(&words[j].1).map(|(a, t)| a * t).sum();
                        dot / (a_norm[i] * t_norm[j])
                    })
                    .collect()
            })
            .collect();
        let others = |i: usize, j: usize| j == i || words[j].2 != words[i].2;
        let hits = (0..n)
            .filter(|&i| (0..n).filter(|&j| others(i, j)).all(|j| cos[i][j] <= cos[i][i]))
            .count();
        if let Some(d) = d {
            let tau = EMBED_CONTRAST_TEMP;
            let g_scale = EMBED_CONTRAST_WEIGHT / (n as f32 * tau);
            for i in 0..n {
                let logits: Vec<f32> = (0..n).map(|j| if others(i, j) { cos[i][j] / tau } else { f32::NEG_INFINITY }).collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
                let sum: f32 = exp.iter().sum();
                let row = words[i].0;
                for j in 0..n {
                    let w = exp[j] / sum - if j == i { 1.0 } else { 0.0 };
                    if w == 0.0 {
                        continue;
                    }
                    // ∂cos(a, t)/∂a = t / (|a||t|) − cos · a / |a|².
                    let t = &words[j].1;
                    for k in 0..hc {
                        let grad = t[k] / (a_norm[i] * t_norm[j]) - cos[i][j] * audio[i][k] / (a_norm[i] * a_norm[i]);
                        d[row * hc + k] += g_scale * w * grad;
                    }
                }
            }
        }
        (hits, n)
    }
}
