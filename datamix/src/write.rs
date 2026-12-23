// Writing the drawn mixture: reading the staged shards back in plan order,
// rendering each record, and splitting the corpus into output shards.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};

use crate::config::{Mix, OutKind, Result};
use crate::mix::{BuildStats, stage_dir};
use crate::prompts::{self, Gate};
use crate::record::Record;

#[cfg(test)]
#[path = "tests/write.rs"]
mod tests;

pub(crate) fn write_corpus(
    mix: &Mix,
    plan: &[(usize, usize)],
    readers: &mut [crate::shard::ShardReader],
    out: &mut BuildStats,
    gate: Option<&Gate>,
) -> Result<()> {
    let mut docs_used = HashSet::new();
    if let Some(parent) = std::path::Path::new(&mix.output.path).parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let holdout = (plan.len() as f32 * mix.output.holdout.clamp(0.0, 0.9)) as usize;

    let eval_path = format!("{}.eval", mix.output.path);
    let mut eval = if holdout > 0 {
        out.out_paths.push(eval_path.clone());
        Some(BufWriter::new(
            File::create(&eval_path).map_err(|e| format!("{eval_path}: {e}"))?,
        ))
    } else {
        None
    };

    let mut writer = Writer::new(mix)?;
    in_plan_order(plan, readers, BUCKET_BYTES, |n, si, rec| {
        let text = match mix.output.kind {
            OutKind::Prompts => {
                let text = rec.train_text();
                let origin = gate.and_then(|g| g.origins.borrow().get(&text));
                if let Some((doc, _)) = origin {
                    docs_used.insert(doc);
                }
                prompts::render(&text, &mix.sources[si].name, origin)
            }
            kind => render(&rec, kind),
        };
        let Some(text) = text else {
            out.dropped_shape += 1;
            return Ok(());
        };
        if n < holdout {
            let w = eval.as_mut().unwrap();
            w.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
            out.held_out += 1;
            return Ok(());
        }
        writer.write(&text)?;
        out.written += 1;
        out.written_tokens += rec.tokens();
        Ok(())
    })?;
    writer.finish(out)?;
    if let Some(mut w) = eval {
        w.flush().map_err(|e| e.to_string())?;
    }
    if let Some(gate) = gate {
        let path = match mix.output.path.strip_suffix(".jsonl") {
            Some(stem) => format!("{stem}_docs.jsonl"),
            None => format!("{}_docs.jsonl", mix.output.path),
        };
        let n = gate.origins.borrow_mut().write_docs(&path, &docs_used)?;
        println!("{n} source records -> {path}");
        out.out_paths.push(path);
    }
    Ok(())
}

/// Bytes of staged records per bucket of [`in_plan_order`]: one bucket is held
/// in memory at a time.
const BUCKET_BYTES: usize = 256 << 20;

/// Hand `f` every planned record as `(position, source, record)`, in plan order.
/// A shuffled plan visits the staged records at random, and once they outgrow
/// the page cache every visit is a disk read; so each source is read once in
/// file order into buckets of consecutive plan positions, and each bucket is
/// then sorted in memory.
fn in_plan_order(
    plan: &[(usize, usize)],
    readers: &mut [crate::shard::ShardReader],
    bucket_bytes: usize,
    mut f: impl FnMut(usize, usize, Record) -> Result<()>,
) -> Result<()> {
    if plan.is_empty() {
        return Ok(());
    }
    let total: usize = plan.iter().map(|&(si, idx)| readers[si].tokens(idx)).sum();
    let buckets = (total / bucket_bytes.max(1) + 1).min(plan.len());
    let bucket_of = |n: usize| n * buckets / plan.len();
    let dir = format!("{}/order", stage_dir());
    std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
    let path = |b: usize| format!("{dir}/{b:05}.bin");

    let mut outs = (0..buckets)
        .map(|b| {
            File::create(path(b))
                .map(|f| BufWriter::with_capacity(256 << 10, f))
                .map_err(|e| format!("{}: {e}", path(b)))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut by_source: Vec<Vec<(usize, usize)>> = vec![Vec::new(); readers.len()];
    for (n, &(si, idx)) in plan.iter().enumerate() {
        by_source[si].push((idx, n));
    }
    for (si, mut wanted) in by_source.into_iter().enumerate() {
        wanted.sort_unstable();
        for (idx, n) in wanted {
            let rec = readers[si].get(idx)?;
            let w = &mut outs[bucket_of(n)];
            let io = |e: std::io::Error| format!("{}: {e}", path(bucket_of(n)));
            w.write_all(&(n as u64).to_le_bytes()).map_err(io)?;
            w.write_all(&(si as u32).to_le_bytes()).map_err(io)?;
            rec.write_to(w).map_err(io)?;
        }
    }
    for w in &mut outs {
        w.flush().map_err(|e| e.to_string())?;
    }
    drop(outs);

    for b in 0..buckets {
        let p = path(b);
        let bytes = std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?;
        let mut cur = std::io::Cursor::new(bytes.as_slice());
        let mut recs = Vec::new();
        while (cur.position() as usize) < bytes.len() {
            let mut n = [0u8; 8];
            let mut si = [0u8; 4];
            let io = |e: std::io::Error| format!("{p}: {e}");
            std::io::Read::read_exact(&mut cur, &mut n).map_err(io)?;
            std::io::Read::read_exact(&mut cur, &mut si).map_err(io)?;
            let rec = Record::read_from(&mut cur).map_err(io)?;
            recs.push((u64::from_le_bytes(n) as usize, u32::from_le_bytes(si) as usize, rec));
        }
        drop(bytes);
        let _ = std::fs::remove_file(&p);
        recs.sort_unstable_by_key(|r| r.0);
        for (n, si, rec) in recs {
            f(n, si, rec)?;
        }
    }
    let _ = std::fs::remove_dir(&dir);
    Ok(())
}

/// One record as it appears in the output file, including its trailing
/// separator. Also what a generator shows the model as an example of what to
/// write, which is why it is shared rather than reimplemented there: a seed
/// that is not in the exact output format teaches the wrong format. `None` means the record's shape does not fit the output kind (a
/// plain document has no instruction/response to write into an SFT file).
pub fn render(rec: &Record, kind: OutKind) -> Option<String> {
    match (kind, rec) {
        (OutKind::Sft, Record::Doc { .. }) => None,
        (
            OutKind::Sft,
            Record::Sft {
                instruction,
                context,
                response,
                category,
            },
        ) => Some(format!(
            "{{\"instruction\": \"{}\", \"context\": \"{}\", \"response\": \"{}\", \
             \"category\": \"{}\"}}\n",
            escape(instruction),
            escape(context),
            escape(response),
            escape(category),
        )),
        (
            OutKind::Sft,
            Record::Chat {
                turns,
                category,
            },
        ) => {
            let messages = turns
                .iter()
                .map(|t| {
                    let mask = if t.no_loss.is_empty() {
                        String::new()
                    } else {
                        let pairs = t
                            .no_loss
                            .iter()
                            .map(|(s, e)| format!("[{s}, {e}]"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!(", \"no_loss\": [{pairs}]")
                    };
                    format!(
                        "{{\"role\": \"{}\", \"content\": \"{}\"{mask}}}",
                        role_name(t.role),
                        crate::json::escape(&t.content)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            Some(format!(
                "{{\"messages\": [{messages}], \"category\": \"{}\"}}\n",
                crate::json::escape(category)
            ))
        }
        (OutKind::Text, Record::Doc { text }) => Some(format!("{text}<|endoftext|>")),
        (OutKind::Text, rec) => Some(format!("{}<|endoftext|>", rec.train_text())),
        (OutKind::Prompts, rec) => Some(format!("{}\n", rec.train_text())),
        (OutKind::None, _) => None,
    }
}

/// Output file(s). A text corpus may be sharded so a single file stays under a
/// size the rest of the toolchain is comfortable with.
struct Writer {
    base: String,
    shard_bytes: usize,
    out: BufWriter<File>,
    written: usize,
    index: usize,
    paths: Vec<String>,
}

impl Writer {
    fn new(mix: &Mix) -> Result<Self> {
        let base = mix.output.path.clone();
        let shard_bytes = mix.output.shard_bytes;
        let path = if shard_bytes > 0 {
            shard_name(&base, 0)
        } else {
            base.clone()
        };
        let out = BufWriter::new(File::create(&path).map_err(|e| format!("{path}: {e}"))?);
        Ok(Self {
            base,
            shard_bytes,
            out,
            written: 0,
            index: 0,
            paths: vec![path],
        })
    }

    fn write(&mut self, text: &str) -> Result<()> {
        if self.shard_bytes > 0 && self.written + text.len() > self.shard_bytes && self.written > 0
        {
            self.out.flush().map_err(|e| e.to_string())?;
            self.index += 1;
            let path = shard_name(&self.base, self.index);
            self.out =
                BufWriter::new(File::create(&path).map_err(|e| format!("{path}: {e}"))?);
            self.paths.push(path);
            self.written = 0;
        }
        self.out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        self.written += text.len();
        Ok(())
    }

    fn finish(mut self, out: &mut BuildStats) -> Result<()> {
        self.out.flush().map_err(|e| e.to_string())?;
        out.out_paths.extend(self.paths);
        Ok(())
    }
}

pub(crate) fn role_name(r: neural_networks::post::sft::Role) -> &'static str {
    match r {
        neural_networks::post::sft::Role::System => "system",
        neural_networks::post::sft::Role::User => "user",
        neural_networks::post::sft::Role::Assistant => "assistant",
        neural_networks::post::sft::Role::Tool => "tool",
        neural_networks::post::sft::Role::AssistantContext => "assistant_context",
    }
}

fn shard_name(base: &str, i: usize) -> String {
    match base.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}.{i:03}.{ext}"),
        None => format!("{base}.{i:03}"),
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
