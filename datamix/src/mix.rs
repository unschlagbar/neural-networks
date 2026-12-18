// The build itself: stage every source, size the shares, draw the mixture,
// write the corpus.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;

use crate::config::{Filters, Mix, OutKind, Result, Source, WeightUnit};
use crate::filter::{Filter, Reject};
use crate::llm::Client;
use crate::prompts::{self, Gate};
use std::cell::RefCell;
use crate::record::Record;
use crate::rng::Rng;
use crate::shard::Shard;
use crate::source;

pub struct SourceStats {
    pub name: String,
    pub read: usize,
    pub kept: usize,
    pub kept_tokens: usize,
    pub rejects: HashMap<Reject, usize>,
    pub emitted: usize,
    pub emitted_tokens: usize,
    pub share: f32,
    pub epochs_used: f32,
    /// What this source's weight asked for, before its `epochs` cap, in the
    /// mixture's weight unit. When it exceeds what was emitted, this source ran
    /// out of data and the corpus is short by the difference.
    pub wanted: usize,
    pub unit: WeightUnit,
}

impl SourceStats {
    /// What this source held / contributed, in the weight unit.
    pub fn kept_units(&self) -> usize {
        match self.unit {
            WeightUnit::Tokens => self.kept_tokens,
            WeightUnit::Records => self.kept,
        }
    }

    pub fn emitted_units(&self) -> usize {
        match self.unit {
            WeightUnit::Tokens => self.emitted_tokens,
            WeightUnit::Records => self.emitted,
        }
    }

    /// Did this source fail to fill the share its weight asked for? The 1%
    /// slack keeps rounding on the last record from reading as a shortfall.
    pub fn is_short(&self) -> bool {
        let got = self.emitted_units();
        self.wanted > got + got / 100
    }
}

pub struct BuildStats {
    pub sources: Vec<SourceStats>,
    pub budget: usize,
    pub unit: WeightUnit,
    pub written: usize,
    pub written_tokens: usize,
    pub held_out: usize,
    pub dropped_shape: usize,
    pub out_paths: Vec<String>,
}

/// Name of the weight unit, for the messages that report a budget.
pub fn unit_name(unit: WeightUnit) -> &'static str {
    match unit {
        WeightUnit::Tokens => "tokens",
        WeightUnit::Records => "records",
    }
}

/// `[output] scratch` of the running build; empty = `target`.
static SCRATCH: std::sync::RwLock<String> = std::sync::RwLock::new(String::new());

/// Where this build's staging shards live. Deleted when the build finishes.
fn stage_dir() -> String {
    let base = SCRATCH.read().unwrap();
    let base = if base.is_empty() { "target" } else { base.trim_end_matches('/') };
    format!("{base}/datamix-stage-{}", std::process::id())
}

/// What a run does beyond computing the mixture: `write` puts the corpus on
/// disk, `preview` prints that many drawn records instead.
pub struct Options {
    pub write: bool,
    pub preview: usize,
}

pub fn build(mix: &Mix, opts: &Options) -> Result<BuildStats> {
    *SCRATCH.write().unwrap() = mix.output.scratch.clone();
    let unit = mix.output.weight_by;
    let mut rng = Rng::new(mix.output.seed);
    let mut readers = Vec::new();
    let mut stats = Vec::new();
    let llm = RefCell::new(Client::new(&mix.llm)?);
    let gate = match mix.output.kind {
        OutKind::Prompts => Some(Gate {
            min_words: mix.output.min_sentence_words,
            max_words: mix.output.max_sentence_words,
            long_words: mix.output.long_sentence_words,
            long_keep: mix.output.long_keep,
            origins: RefCell::new(prompts::Origins::create(
                std::path::Path::new(&stage_dir()).join("prompt_docs.jsonl"),
            )?),
        }),
        _ => None,
    };

    let excluded = Arc::new(used_docs(&mix.output.exclude_docs)?);
    let seen = std::rc::Rc::new(RefCell::new(HashSet::new()));

    for (si, src) in mix.sources.iter().enumerate() {
        println!("[{}/{}] staging '{}'", si + 1, mix.sources.len(), src.name);
        let seed = mix.output.seed ^ (si as u64 + 1);
        let (reader, st) = stage(src, seed, &llm, gate.as_ref(), &excluded, &seen)?;
        println!(
            "      {} read, {} kept ({} tokens)",
            st.read,
            st.kept,
            human(st.kept_tokens)
        );
        readers.push(reader);
        stats.push(SourceStats { unit, ..st });
    }

    let mut usable: Vec<Vec<usize>> = readers.iter().map(|r| (0..r.len()).collect()).collect();
    if gate.is_some() {
        usable = unique_prompts(mix, &mut readers, &mut stats)?;
    }

    let total_w: f32 = mix
        .sources
        .iter()
        .zip(&stats)
        .filter(|(_, s)| s.kept > 0)
        .map(|(s, _)| s.weight.max(0.0))
        .sum();
    if total_w <= 0.0 {
        return Err("every source is empty after filtering".into());
    }
    for (src, st) in mix.sources.iter().zip(&mut stats) {
        st.share = if st.kept > 0 {
            src.weight.max(0.0) / total_w
        } else {
            0.0
        };
    }

    let asked = match unit {
        WeightUnit::Tokens => mix.output.tokens,
        WeightUnit::Records => mix.output.records,
    };
    let budget = if asked > 0 {
        asked
    } else {
        mix.sources
            .iter()
            .zip(&stats)
            .filter(|(_, s)| s.share > 0.0)
            .map(|(src, s)| {
                (s.kept_units() as f64 * src.epochs.max(0.0) as f64 / s.share as f64) as usize
            })
            .min()
            .unwrap_or(0)
    };

    if asked == 0
        && let Some((src, st)) = mix
            .sources
            .iter()
            .zip(&stats)
            .filter(|(_, s)| s.share > 0.0)
            .min_by_key(|(src, s)| {
                (s.kept_units() as f64 * src.epochs.max(0.0) as f64 / s.share as f64) as usize
            })
    {
        println!(
            "budget {} {unit_name}, set by '{}' ({} {unit_name} x {} epochs at {:.1}% share). \
             Raise its `epochs`, lower its `weight`, or set `{unit_name}` in [output] to override.",
            human(budget),
            src.name,
            human(st.kept_units()),
            src.epochs,
            100.0 * st.share,
            unit_name = unit_name(unit),
        );
    }

    // Draw each source's records until it has covered its share of the budget.
    let mut plan: Vec<(usize, usize)> = Vec::new();
    for (si, (src, st)) in mix.sources.iter().zip(&mut stats).enumerate() {
        if st.share <= 0.0 {
            continue;
        }
        let target = ((budget as f64) * st.share as f64) as usize;
        let cap = (st.kept_units() as f64 * src.epochs.max(0.0) as f64) as usize;
        st.wanted = target;
        let target = target.min(cap);
        let mut order = std::mem::take(&mut usable[si]);
        rng.shuffle(&mut order);
        let mut drawn = 0usize;
        let mut i = 0usize;
        while drawn < target && !order.is_empty() {
            if i == order.len() {
                rng.shuffle(&mut order);
                i = 0;
            }
            let idx = order[i];
            i += 1;
            let tokens = readers[si].tokens(idx);
            drawn += match unit {
                WeightUnit::Tokens => tokens,
                WeightUnit::Records => 1,
            };
            plan.push((si, idx));
            st.emitted += 1;
            st.emitted_tokens += tokens;
        }
        st.epochs_used = if st.kept_units() > 0 {
            st.emitted_units() as f32 / st.kept_units() as f32
        } else {
            0.0
        };
    }

    let short: Vec<&SourceStats> = stats.iter().filter(|s| s.is_short()).collect();
    if !short.is_empty() {
        let missing: usize = short.iter().map(|s| s.wanted - s.emitted_units()).sum();
        println!(
            "capped: {} {} short of the budget, {} source(s) ran out of data:",
            human(missing),
            unit_name(unit),
            short.len()
        );
        for s in &short {
            let src = mix.sources.iter().find(|x| x.name == s.name).unwrap();
            println!(
                "  '{}' asked for {} at {:.1}% share but has {} x {} epochs = {}",
                s.name,
                human(s.wanted),
                100.0 * s.share,
                human(s.kept_units()),
                src.epochs,
                human(s.emitted_units()),
            );
        }
        println!("  raise their `epochs`, lower their `weight`, or add data.");
    }

    if mix.output.shuffle {
        rng.shuffle(&mut plan);
    }

    let mut out = BuildStats {
        sources: stats,
        budget,
        unit,
        written: 0,
        written_tokens: 0,
        held_out: 0,
        dropped_shape: 0,
        out_paths: Vec::new(),
    };

    if opts.preview > 0 {
        for (n, (si, idx)) in plan.iter().take(opts.preview).enumerate() {
            let rec = readers[*si].get(*idx)?;
            let from = &mix.sources[*si].name;
            println!("\n--- {} of {} from '{from}' ---", n + 1, plan.len());
            print!("{}", render(&rec, mix.output.kind).unwrap_or_default());
        }
        println!();
    }

    if !opts.write || mix.output.kind == OutKind::None {
        for (si, idx) in &plan {
            out.written += 1;
            out.written_tokens += readers[*si].tokens(*idx);
        }
    } else {
        write_corpus(mix, &plan, &mut readers, &mut out, gate.as_ref())?;
    }

    for r in readers {
        r.remove();
    }
    // A pool that was only checked never moved its staged records out.
    let _ = std::fs::remove_file(std::path::Path::new(&stage_dir()).join("prompt_docs.jsonl"));
    let _ = std::fs::remove_dir(stage_dir());
    Ok(out)
}

/// Rewrite a batch of records through the model, `[llm] workers` in flight.
fn wants_transform(f: &Filters, rec: &Record) -> bool {
    if f.transform.is_empty() {
        return false;
    }
    if f.transform_when.is_empty() {
        return true;
    }
    let text = rec.train_text();
    f.transform_when.iter().any(|n| text.contains(n.as_str()))
}

/// Everything after the rewrite: the cheap gates, then the judge, then the
/// shard. `false` stops the read.
#[allow(clippy::too_many_arguments)]
fn accept(
    rec: Record,
    src: &Source,
    llm: &RefCell<Client>,
    st: &mut SourceStats,
    filter: &mut Filter,
    shard: &mut Shard,
    judging: &mut Vec<Record>,
    err: &mut Option<String>,
) -> bool {
    if let Some(reason) = filter.check(&rec) {
        *st.rejects.entry(reason).or_insert(0) += 1;
        return true;
    }
    if !src.filters.judge.is_empty() {
        judging.push(rec);
        if judging.len() >= judge_batch_size(llm) {
            return flush_judged(judging, src, llm, st, shard, err);
        }
        return true;
    }
    keep(rec, st, shard, err)
}

/// Shard one record that has passed everything.
fn keep(rec: Record, st: &mut SourceStats, shard: &mut Shard, err: &mut Option<String>) -> bool {
    st.kept += 1;
    st.kept_tokens += rec.tokens();
    if let Err(e) = shard.push(&rec) {
        *err = Some(e);
        return false;
    }
    true
}

fn judge_batch_size(llm: &RefCell<Client>) -> usize {
    llm.borrow().cfg.workers.max(1) * 4
}

/// Judge the queue and shard what survives, in order.
fn flush_judged(
    judging: &mut Vec<Record>,
    src: &Source,
    llm: &RefCell<Client>,
    st: &mut SourceStats,
    shard: &mut Shard,
    err: &mut Option<String>,
) -> bool {
    if judging.is_empty() {
        return true;
    }
    let unpaid = llm.borrow().cfg.cache_only;
    let verdicts = judge_batch(&mut llm.borrow_mut(), &src.filters, judging);
    let recs = std::mem::take(judging);
    for (rec, verdict) in recs.into_iter().zip(verdicts) {
        match verdict {
            Ok(true) => {
                if !keep(rec, st, shard, err) {
                    return false;
                }
            }
            Ok(false) => *st.rejects.entry(Reject::Judged).or_insert(0) += 1,
            Err(_) if unpaid => *st.rejects.entry(Reject::Unjudged).or_insert(0) += 1,
            Err(e) => {
                *err = Some(e);
                return false;
            }
        }
    }
    true
}

/// Rewrite the buffered records and pass the survivors on. A record whose
/// rewrite could not be read back is dropped and counted: the mixture asked
/// for a corpus without the original, so keeping it would be the one outcome
/// nobody wanted.
#[allow(clippy::too_many_arguments)]
fn flush(
    pending: &mut Vec<Record>,
    src: &Source,
    llm: &RefCell<Client>,
    st: &mut SourceStats,
    filter: &mut Filter,
    shard: &mut Shard,
    judging: &mut Vec<Record>,
    err: &mut Option<String>,
) -> bool {
    if pending.is_empty() {
        return true;
    }
    // Scoped: `accept` below judges through the same client.
    let done = transform_batch(&mut llm.borrow_mut(), &src.filters, pending);
    pending.clear();
    for slot in done {
        match slot {
            Ok(rec) => {
                if !accept(rec, src, llm, st, filter, shard, judging, err) {
                    return false;
                }
            }
            Err(reason) => *st.rejects.entry(reason).or_insert(0) += 1,
        }
    }
    true
}

/// Compile the record's code, and if it does not build, give the model one
/// chance to fix it with `rustc`'s own errors in hand. `None` when it still
/// does not build — a record that teaches code which cannot compile is worse
/// than one record fewer.
fn verified(
    client: &mut Client,
    f: &Filters,
    original: &Record,
    rewritten: Record,
    scratch: &std::path::Path,
) -> std::result::Result<Record, Reject> {
    if f.verify != "rust" {
        return Ok(rewritten);
    }
    let Record::Chat { turns, .. } = &rewritten else {
        let json = rewritten.to_messages_json().ok_or(Reject::Rewritten)?;
        let turns = neural_networks::sft::parse_messages(&json).ok_or(Reject::Rewritten)?;
        let src = crate::verify::rust_blocks(&turns);
        return match crate::verify::rust_compiles(&src, scratch) {
            Ok(()) => Ok(rewritten),
            Err(_) => Err(Reject::Uncompilable),
        };
    };
    let src = crate::verify::rust_blocks(turns);
    let Err(errors) = crate::verify::rust_compiles(&src, scratch) else {
        return Ok(rewritten);
    };
    if f.verify_repair.is_empty() {
        return Err(Reject::Uncompilable);
    }
    let payload = format!(
        "{}\n\nrustc says:\n{errors}",
        rewritten.to_messages_json().ok_or(Reject::Rewritten)?
    );
    let reply = client
        .chat_as(&f.verify_repair, &payload, 1, &f.transform_model, f.transform_temperature)
        .map_err(|_| Reject::Uncompilable)?;
    let fixed = original
        .from_messages_json(&reply)
        .ok_or(Reject::Uncompilable)?;
    let Record::Chat { turns, .. } = &fixed else {
        return Err(Reject::Uncompilable);
    };
    let src = crate::verify::rust_blocks(turns);
    crate::verify::rust_compiles(&src, scratch)
        .map(|()| fixed)
        .map_err(|_| Reject::Uncompilable)
}

fn transform_batch(
    client: &mut Client,
    f: &Filters,
    recs: &[Record],
) -> Vec<std::result::Result<Record, Reject>> {
    let workers = client.cfg.workers.max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<std::result::Result<Record, Reject>>> =
        std::sync::Mutex::new(vec![Err(Reject::Rewritten); recs.len()]);
    let counts: Vec<(usize, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let mut c = client.clone();
                let next = &next;
                let out = &out;
                let scratch = std::env::temp_dir()
                    .join(format!("datamix-verify-{}-{w}", std::process::id()));
                scope.spawn(move || {
                    let _ = std::fs::create_dir_all(&scratch);
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(rec) = recs.get(i) else { break };
                        let Some(payload) = rec.to_messages_json() else {
                            continue;
                        };
                        let Ok(reply) = c.chat_as(
                            &f.transform,
                            &payload,
                            0,
                            &f.transform_model,
                            f.transform_temperature,
                        ) else {
                            continue;
                        };
                        let Some(rewritten) = rec.from_messages_json(&reply) else {
                            continue;
                        };
                        let slot = verified(&mut c, f, rec, rewritten, &scratch);
                        out.lock().expect("results")[i] = slot;
                    }
                    (c.calls, c.cached)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let out = out.into_inner().expect("results");
    for (calls, cached) in counts {
        client.calls += calls;
        client.cached += cached;
    }
    out
}

/// Drops the prompts that repeat an earlier source's or appear in one of
/// `[output] exclude`, and returns the indices left per source. The staged
/// prompts are the needles: the corpora are streamed against them, never held.
fn unique_prompts(
    mix: &Mix,
    readers: &mut [crate::shard::ShardReader],
    stats: &mut [SourceStats],
) -> Result<Vec<Vec<usize>>> {
    let mut keys: Vec<Vec<(u64, usize)>> = Vec::with_capacity(readers.len());
    let mut candidates = HashSet::new();
    for r in readers.iter_mut() {
        let mut ks = Vec::with_capacity(r.len());
        for i in 0..r.len() {
            let rec = r.get(i)?;
            let k = prompts::key(&rec.train_text());
            candidates.insert(k);
            ks.push((k, rec.tokens()));
        }
        keys.push(ks);
    }
    let excluded = if mix.output.exclude.is_empty() {
        HashSet::new()
    } else {
        println!(
            "checking {} prompts against {} excluded corpora",
            candidates.len(),
            mix.output.exclude.len()
        );
        let started = std::time::Instant::now();
        let hits = prompts::find_in(&mix.output.exclude, &candidates)?;
        println!(
            "      {} already in a training corpus ({:.0} s)",
            hits.len(),
            started.elapsed().as_secs_f32()
        );
        hits
    };

    let mut seen = HashSet::new();
    let mut usable = Vec::with_capacity(keys.len());
    for (ks, st) in keys.iter().zip(stats.iter_mut()) {
        let mut keep = Vec::with_capacity(ks.len());
        for (i, &(k, tokens)) in ks.iter().enumerate() {
            let reason = if excluded.contains(&k) {
                Reject::InCorpus
            } else if !seen.insert(k) {
                Reject::Duplicate
            } else {
                keep.push(i);
                continue;
            };
            *st.rejects.entry(reason).or_insert(0) += 1;
            st.kept -= 1;
            st.kept_tokens -= tokens;
        }
        usable.push(keep);
    }
    Ok(usable)
}

/// `hash_normalized` of every document in the earlier corpora `paths`, read in
/// parallel, one file per thread.
fn used_docs(paths: &[String]) -> Result<HashSet<u64>> {
    if paths.is_empty() {
        return Ok(HashSet::new());
    }
    let mut files = Vec::new();
    for p in paths {
        prompts::collect_files(std::path::Path::new(p), &mut files)
            .map_err(|e| format!("{p}: {e}"))?;
    }
    if files.is_empty() {
        return Err(format!("exclude_docs {paths:?} matches no files"));
    }
    println!("hashing the documents of {} excluded files", files.len());
    let started = std::time::Instant::now();
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(files.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<Result<(HashSet<u64>, usize)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut set = HashSet::new();
                    let mut docs = 0usize;
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(file) = files.get(i) else { return Ok((set, docs)) };
                        source::read_file(&file.display().to_string(), "<|endoftext|>", &mut |rec| {
                            set.insert(crate::filter::hash_normalized(&rec.train_text()));
                            docs += 1;
                            true
                        })?;
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut set = HashSet::new();
    let mut docs = 0usize;
    for part in parts {
        let (s, n) = part?;
        docs += n;
        set.extend(s);
    }
    println!(
        "      {} documents, {} distinct ({:.0} s)",
        human(docs),
        human(set.len()),
        started.elapsed().as_secs_f32()
    );
    Ok(set)
}

fn stage(
    src: &Source,
    seed: u64,
    llm: &RefCell<Client>,
    gate: Option<&Gate>,
    excluded: &Arc<HashSet<u64>>,
    seen: &std::rc::Rc<RefCell<HashSet<u64>>>,
) -> Result<(crate::shard::ShardReader, SourceStats)> {
    let mut shard = Shard::create(&stage_dir(), &src.name)?;
    let mut filter = Filter::new(src.filters.clone())
        .excluding(excluded.clone())
        .sharing_seen(seen.clone());
    let mut st = SourceStats {
        name: src.name.clone(),
        read: 0,
        kept: 0,
        kept_tokens: 0,
        rejects: HashMap::new(),
        emitted: 0,
        emitted_tokens: 0,
        share: 0.0,
        epochs_used: 0.0,
        wanted: 0,
        unit: WeightUnit::Tokens,
    };
    let mut err: Option<String> = None;
    let trim = src.filters.trim_turns;
    let max_tokens = src.filters.max_tokens;
    let max_words = src.filters.max_words;
    let system_strip = src.filters.system_strip.clone();
    let fold_system = src.filters.system_fold;
    {
        let st = &mut st;
        let shard = &mut shard;
        let err = &mut err;
        let batch = if src.filters.transform.is_empty() {
            0
        } else {
            llm.borrow().cfg.workers.max(1) * 8
        };
        let mut pending: Vec<Record> = Vec::new();
        let mut judging: Vec<Record> = Vec::new();
        let skipped = source::read(src, seed, llm, &mut |mut rec| {
            st.read += 1;
            if let Some(gate) = gate {
                for (index, sentence) in prompts::sentences(&rec).into_iter().enumerate() {
                    if let Err(reason) = gate.check(&sentence) {
                        *st.rejects.entry(reason).or_insert(0) += 1;
                        continue;
                    }
                    if let Err(e) = gate.origins.borrow_mut().note(&rec, &src.name, index, &sentence) {
                        *err = Some(e);
                        return false;
                    }
                    let doc = Record::Doc { text: sentence };
                    if !accept(doc, src, llm, st, &mut filter, shard, &mut judging, err) {
                        return false;
                    }
                }
                return true;
            }
            if fold_system || !system_strip.is_empty() {
                rec.fold_system(&system_strip, fold_system);
            }
            if trim && !rec.trim_to_fit(max_tokens, max_words) {
                *st.rejects.entry(Reject::TooLong).or_insert(0) += 1;
                return true;
            }
            if batch == 0 || !wants_transform(&src.filters, &rec) {
                if src.filters.transform_only && !src.filters.transform.is_empty() {
                    *st.rejects.entry(Reject::NotTransformed).or_insert(0) += 1;
                    return true;
                }
                return accept(rec, src, llm, st, &mut filter, shard, &mut judging, err);
            }
            pending.push(rec);
            if pending.len() < batch {
                return true;
            }
            flush(&mut pending, src, llm, st, &mut filter, shard, &mut judging, err)
        })?;
        flush(&mut pending, src, llm, st, &mut filter, shard, &mut judging, err);
        // Whatever is still queued for the judge, judged before the shard closes.
        flush_judged(&mut judging, src, llm, st, shard, err);
        if skipped > 0 {
            st.read += skipped;
            *st.rejects.entry(Reject::Language).or_insert(0) += skipped;
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    st.kept = shard.len();
    Ok((shard.into_reader()?, st))
}

/// Ask the local model whether one record belongs in the corpus. The reply is
/// read on its first word, so an answer of "yes, because ..." still counts —
/// anything that does not begin with `judge_expect` drops the record.
fn judge_payload(cfg: &Filters, rec: &Record) -> (String, String) {
    let body = match rec {
        Record::Doc { text } => text.clone(),
        Record::Sft {
            instruction,
            context,
            response,
            ..
        } => format!(
            "INSTRUCTION:\n{instruction}\n\nCONTEXT:\n{context}\n\nRESPONSE:\n{response}"
        ),
        Record::Chat { turns, .. } => turns
            .iter()
            .map(|t| format!("{}:\n{}", role_name(t.role).to_uppercase(), t.content))
            .collect::<Vec<_>>()
            .join("\n\n"),
    };
    let head: String = body.chars().take(6000).collect();
    let system = format!(
        "{}\n\nAnswer with the verdict FIRST — yes or no — then, after a dash, \
         the one clause that decided it.",
        cfg.judge
    );
    (system, head)
}

/// Did the reply keep the record? Read on its first word, so "yes, because ..."
/// counts and anything not beginning with `judge_expect` drops it.
fn judged_keep(cfg: &Filters, reply: &str) -> bool {
    reply
        .trim()
        .to_lowercase()
        .trim_start_matches(|c: char| !c.is_alphanumeric())
        .starts_with(&cfg.judge_expect.to_lowercase())
}

/// Judge a batch, `[llm] workers` in flight.
fn judge_batch(client: &mut Client, cfg: &Filters, recs: &[Record]) -> Vec<Result<bool>> {
    let workers = client.cfg.workers.max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Result<bool>>> =
        std::sync::Mutex::new((0..recs.len()).map(|_| Ok(true)).collect());
    let counts: Vec<(usize, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(recs.len().max(1)))
            .map(|_| {
                let mut c = client.clone();
                c.calls = 0;
                c.cached = 0;
                c.cfg.max_tokens = c.cfg.max_tokens.min(96);
                let (next, out) = (&next, &out);
                scope.spawn(move || {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(rec) = recs.get(i) else { break };
                        let (system, head) = judge_payload(cfg, rec);
                        let slot = c
                            .chat_as(&system, &head, 0, &cfg.judge_model, cfg.judge_temperature)
                            .map(|reply| judged_keep(cfg, &reply));
                        out.lock().expect("judged")[i] = slot;
                    }
                    (c.calls, c.cached)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    for (calls, cached) in counts {
        client.calls += calls;
        client.cached += cached;
    }
    out.into_inner().expect("judged")
}

fn write_corpus(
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

fn role_name(r: neural_networks::sft::Role) -> &'static str {
    match r {
        neural_networks::sft::Role::System => "system",
        neural_networks::sft::Role::User => "user",
        neural_networks::sft::Role::Assistant => "assistant",
        neural_networks::sft::Role::Tool => "tool",
        neural_networks::sft::Role::AssistantContext => "assistant_context",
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

pub fn human(n: usize) -> String {
    match n {
        n if n >= 1_000_000_000 => format!("{:.2}G", n as f64 / 1e9),
        n if n >= 1_000_000 => format!("{:.2}M", n as f64 / 1e6),
        n if n >= 1_000 => format!("{:.1}k", n as f64 / 1e3),
        n => n.to_string(),
    }
}

#[cfg(test)]
#[path = "tests/mix.rs"]
mod tests;
