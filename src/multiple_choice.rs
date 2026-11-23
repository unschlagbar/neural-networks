//! Multiple-choice benchmarks (mode `hm`): PIQA, ARC-Easy, ARC-Challenge,
//! WinoGrande and HellaSwag, zero-shot on the GPU, scored like
//! lm-evaluation-harness: each choice is the log-likelihood of its continuation
//! given its context, the highest wins. `acc` compares summed nats, `acc_norm`
//! nats per continuation byte. Every choice is its own document in a packed
//! window (see `lambada`). `scripts/fetch_mc_evals.py` writes the task files.

use std::{fs, time::Instant};

use crate::config::MC_EVAL_DIR;
use crate::lambada::{self, Passage, Scores};
use crate::sft::{json_string_array, json_u64_field};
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

/// An item is dropped whole when any choice cannot be scored as a passage.
fn load(tokenizer: &Utf8Tokenizer, raw: &str) -> (Vec<Item>, Vec<Passage>, usize) {
    let (mut items, mut passages, mut skipped) = (Vec::new(), Vec::new(), 0);
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let parsed = (|| {
            let ctx = json_string_array(line, "ctx")?;
            let cont = json_string_array(line, "cont")?;
            let label = json_u64_field(line, "label")? as usize;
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
    (items, passages, skipped)
}

fn argmin(v: impl Iterator<Item = f64>) -> usize {
    v.enumerate()
        .fold((0, f64::INFINITY), |b, (i, x)| if x < b.1 { (i, x) } else { b })
        .0
}

pub fn run(model_path: &str) {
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
             Run: ~/training_data/venv/bin/python -I scripts/fetch_mc_evals.py"
        );
        std::process::exit(2);
    }
    let (gpu, mut model) = lambada::load_model(model_path, &tokenizer);
    println!("model '{model_path}' step {}", model.step_count);

    let mut rows = Vec::new();
    for (task, raw) in &tasks {
        let start = Instant::now();
        let (items, passages, skipped) = load(&tokenizer, raw);
        let Scores { nll, windows, .. } = lambada::score(&gpu, &mut model, &passages);
        let (mut acc, mut acc_norm) = (0, 0);
        for it in &items {
            let nll = &nll[it.first..it.first + it.n];
            acc += usize::from(argmin(nll.iter().copied()) == it.label);
            let per_byte = nll.iter().zip(&it.lens).map(|(&l, &n)| l / n.max(1) as f64);
            acc_norm += usize::from(argmin(per_byte) == it.label);
        }
        let n = items.len().max(1) as f64;
        let (acc, acc_norm) = (100.0 * acc as f64 / n, 100.0 * acc_norm as f64 / n);
        println!(
            "{task:<14} acc {acc:5.2}% | acc_norm {acc_norm:5.2}% | {} items ({skipped} skipped) | \
             {windows} windows | {:.1?}",
            items.len(),
            start.elapsed()
        );
        rows.push((*task, items.len(), acc, acc_norm));
    }
    append_log(model_path, model.step_count, &rows);
}

/// Appends `step,task,items,acc,acc_norm` to `logs/<model>_mc.csv`, one row per task.
fn append_log(model_path: &str, step: impl std::fmt::Display, rows: &[(&str, usize, f64, f64)]) {
    use std::io::Write;
    let name = std::path::Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let path = format!("logs/{name}_mc.csv");
    fs::create_dir_all("logs").ok();
    let is_new = fs::metadata(&path).map(|m| m.len() == 0).unwrap_or(true);
    let file = fs::OpenOptions::new().create(true).append(true).open(&path);
    let result = file.and_then(|mut f| {
        if is_new {
            writeln!(f, "step,task,items,acc,acc_norm")?;
        }
        for (task, n, acc, acc_norm) in rows {
            writeln!(f, "{step},{task},{n},{acc:.4},{acc_norm:.4}")?;
        }
        Ok(())
    });
    match result {
        Ok(()) => println!("logged to {path}"),
        Err(e) => eprintln!("Could not write '{path}': {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_items() {
        let tok = Utf8Tokenizer::new();
        let raw = r#"{"ctx": ["Question: a \"q\"?\nAnswer: ", "Question: a \"q\"?\nAnswer: "], "cont": ["yes.", "no, never."], "label": 1}"#;
        let (items, passages, skipped) = load(&tok, raw);
        assert_eq!((items.len(), passages.len(), skipped), (1, 2, 0));
        assert_eq!((items[0].label, items[0].lens.clone()), (1, vec![4, 10]));
    }

    /// Every task file on disk loads with few items dropped.
    #[test]
    fn task_files_load() {
        let tok = Utf8Tokenizer::new();
        for t in TASKS {
            let Ok(raw) = fs::read_to_string(format!("{MC_EVAL_DIR}/{t}.jsonl")) else {
                continue;
            };
            let (items, _, skipped) = load(&tok, &raw);
            println!("{t}: {} items, {skipped} skipped", items.len());
            assert!(skipped * 100 <= items.len(), "{t}: {skipped} skipped");
        }
    }
}
