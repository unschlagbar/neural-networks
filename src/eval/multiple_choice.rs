//! Multiple-choice benchmarks (mode `hm`): PIQA, ARC-Easy, ARC-Challenge,
//! WinoGrande and HellaSwag, zero-shot on the GPU, scored like
//! lm-evaluation-harness: each choice is the log-likelihood of its continuation
//! given its context, the highest wins. `acc` compares summed nats, `acc_norm`
//! nats per continuation byte. Every choice is its own document in a packed
//! window (see `eval::packed`). `scripts/fetch_mc_evals.py` writes the task files.

use std::{fs, time::Instant};

use crate::config::MC_EVAL_DIR;
use crate::eval::log::EvalLog;
use crate::eval::packed::{EvalModel, Passage, Scores};
use crate::post::json::Json;
use crate::tokenizer_utf8::Utf8Tokenizer;

const TASKS: &[&str] = &["piqa", "arc_easy", "arc_challenge", "winogrande", "hellaswag"];

/// One question: the passages of its choices are `first..first + n`.
struct Item {
    first: usize,
    n: usize,
    label: usize,
    /// Continuation bytes per choice, for `acc_norm`.
    lens: Vec<usize>,
}

impl Item {
    /// Whether the choice with the least nll, per continuation byte with
    /// `per_byte`, is the label. `nll` holds every passage of the task.
    fn correct(&self, nll: &[f64], per_byte: bool) -> bool {
        let nll = &nll[self.first..self.first + self.n];
        let mut best = (0, f64::INFINITY);
        for (i, (&l, &bytes)) in nll.iter().zip(&self.lens).enumerate() {
            let x = if per_byte { l / bytes.max(1) as f64 } else { l };
            if x < best.1 {
                best = (i, x);
            }
        }
        best.0 == self.label
    }
}

/// One task file: its items and the passages of all their choices.
struct Task {
    items: Vec<Item>,
    passages: Vec<Passage>,
    skipped: usize,
}

impl Task {
    /// An item is dropped whole when any choice cannot be scored as a passage.
    fn parse(tokenizer: &Utf8Tokenizer, raw: &str) -> Self {
        let (mut items, mut passages, mut skipped) = (Vec::new(), Vec::new(), 0);
        for line in raw.lines().filter(|l| !l.trim().is_empty()) {
            let parsed = (|| {
                let ctx = Json(line).string_array("ctx")?;
                let cont = Json(line).string_array("cont")?;
                let label = Json(line).u64("label")? as usize;
                (ctx.len() == cont.len() && label < ctx.len()).then_some(())?;
                let ps = ctx
                    .iter()
                    .zip(&cont)
                    .map(|(c, k)| Passage::new(tokenizer, &format!("{c}{k}"), c.len()))
                    .collect::<Option<Vec<_>>>()?;
                Some((ps, label, cont.iter().map(|k| k.len()).collect()))
            })();
            match parsed {
                Some((ps, label, lens)) => {
                    items.push(Item {
                        first: passages.len(),
                        n: ps.len(),
                        label,
                        lens,
                    });
                    passages.extend(ps);
                }
                None => skipped += 1,
            }
        }
        Task {
            items,
            passages,
            skipped,
        }
    }
}

/// The multiple-choice benchmarks on the checkpoint at `model_path`.
pub struct MultipleChoice<'a> {
    pub model_path: &'a str,
}

impl<'a> MultipleChoice<'a> {
    pub fn new(model_path: &'a str) -> Self {
        Self { model_path }
    }

    pub fn run(&self) {
        let model_path = self.model_path;
        let tokenizer = Utf8Tokenizer::new();
        let tasks: Vec<(&str, String)> = TASKS
            .iter()
            .filter_map(|&t| {
                let path = format!("{MC_EVAL_DIR}/{t}.jsonl");
                fs::read_to_string(&path).ok().map(|raw| (t, raw))
            })
            .collect();
        if tasks.is_empty() {
            eprintln!(
                "No task files in '{MC_EVAL_DIR}'. \
                 Run: /run/media/erik/fine/.venv-dl/bin/python -I scripts/fetch_mc_evals.py /run/media/erik/fine/eval/mc_evals"
            );
            std::process::exit(2);
        }
        let mut eval = EvalModel::load(model_path, &tokenizer);
        println!("model '{model_path}' step {}", eval.model.step_count);

        let mut rows = Vec::new();
        for (task, raw) in &tasks {
            let start = Instant::now();
            let Task {
                items,
                passages,
                skipped,
            } = Task::parse(&tokenizer, raw);
            let Scores { nll, windows, .. } = eval.score(&passages);
            let (mut acc, mut acc_norm) = (0, 0);
            for it in &items {
                acc += usize::from(it.correct(&nll, false));
                acc_norm += usize::from(it.correct(&nll, true));
            }
            let n = items.len().max(1) as f64;
            let (acc, acc_norm) = (100.0 * acc as f64 / n, 100.0 * acc_norm as f64 / n);
            println!(
                "{task:<14} acc {acc:5.2}% | acc_norm {acc_norm:5.2}% | {} items ({skipped} skipped) | \
                 {windows} windows | {:.1?}",
                items.len(),
                start.elapsed()
            );
            let (step, count) = (eval.model.step_count, items.len());
            rows.push(format!("{step},{task},{count},{acc:.4},{acc_norm:.4}"));
        }
        EvalLog::new(model_path, "mc", "step,task,items,acc,acc_norm").append(&rows);
    }
}

#[cfg(test)]
#[path = "../tests/multiple_choice.rs"]
mod tests;
