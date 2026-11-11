// Resume state for pretraining runs, stored in the checkpoint header.

use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use crate::checkpoint::{Cursor, Value};

/// Where an interrupted pretraining run left off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PretrainProgress {
    /// Corpus root the offset refers to; a different one invalidates the resume.
    pub corpus: String,
    /// Files of the sorted listing already finished.
    pub files_done: usize,
    /// The file in progress, by name. Empty between files.
    pub file: String,
    /// Window count of `file`, to detect a changed or re-generated shard.
    /// 0 means uncounted: the offset is still usable, just unvalidated.
    pub windows: usize,
    /// 1-based epoch: one epoch is one pass over every file.
    pub epoch: usize,
    /// Windows already trained on within `file`.
    pub done: usize,
}

impl PretrainProgress {
    /// A fresh run over `corpus`: epoch 1, first file, nothing done.
    pub fn fresh(corpus: &str) -> Self {
        Self {
            corpus: corpus.to_string(),
            files_done: 0,
            file: String::new(),
            // Filled in by the trainer's counting pass before the first save.
            windows: 0,
            epoch: 1,
            done: 0,
        }
    }

    /// Whether this progress asks the trainer to skip anything at all.
    pub fn is_fresh(&self) -> bool {
        self.epoch == 1 && self.done == 0 && self.files_done == 0
    }
}

impl Cursor for PretrainProgress {
    const NAME: &'static str = "pretrain";

    fn fields(&self) -> Vec<(&'static str, Value)> {
        vec![
            ("corpus", Value::Str(self.corpus.clone())),
            ("files_done", Value::U64(self.files_done as u64)),
            ("file", Value::Str(self.file.clone())),
            ("windows", Value::U64(self.windows as u64)),
            ("epoch", Value::U64(self.epoch as u64)),
            ("done", Value::U64(self.done as u64)),
        ]
    }

    fn from_fields(get: &dyn Fn(&str) -> Option<Value>) -> Option<Self> {
        let n = |f: &str| get(f)?.as_usize();
        let s = |f: &str| Some(get(f)?.as_str()?.to_string());
        Some(Self {
            corpus: s("corpus")?,
            files_done: n("files_done")?,
            file: s("file")?,
            windows: n("windows")?,
            epoch: n("epoch")?,
            done: n("done")?,
        })
    }
}

/// The files a corpus is made of: the sorted listing of a directory, or the one
/// file it names. Sorted, because "the third shard" has to mean the same thing
/// on every machine and after every restart.
pub struct Corpus {
    pub root: String,
    pub files: Vec<PathBuf>,
}

impl Corpus {
    pub fn open(root: &str) -> io::Result<Corpus> {
        let path = Path::new(root);
        if path.is_file() {
            return Ok(Corpus {
                root: root.to_string(),
                files: vec![path.to_path_buf()],
            });
        }
        if !path.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("corpus '{root}' is neither a file nor a directory"),
            ));
        }
        let mut files: Vec<PathBuf> = fs::read_dir(path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .filter(|p| {
                let name = p.file_name().unwrap_or_default().to_string_lossy();
                !name.ends_with(".md") && !name.ends_with(".eval")
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("corpus directory '{root}' holds no data files"),
            ));
        }
        Ok(Corpus {
            root: root.to_string(),
            files,
        })
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// The name recorded in the cursor for a file, and looked up on resume.
    pub fn name_of(&self, index: usize) -> String {
        self.files
            .get(index)
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    }

    pub fn path_of(&self, index: usize) -> &Path {
        &self.files[index]
    }
}

/// Where a run should start. `file` indexes into [`Corpus::files`];
/// `file == corpus.len()` means every file of this epoch is already done.
pub struct Start {
    pub progress: PretrainProgress,
    pub file: usize,
}

/// Decide the starting point for a run: either a validated resume from the
/// checkpoint's cursor, or a fresh start. `corpus` is what is about to be trained
/// on; any mismatch with the cursor falls back to a fresh run with a printed
/// reason. Resuming into a corpus the offset was not measured against would skip
/// the wrong windows.
pub fn resume_or_fresh(cursor: Option<&PretrainProgress>, corpus: &Corpus, epochs: usize) -> Start {
    let fresh = |reason: Option<String>| {
        if let Some(r) = reason {
            println!("Pretrain resume: {r}");
        }
        Start {
            progress: PretrainProgress::fresh(&corpus.root),
            file: 0,
        }
    };

    let Some(p) = cursor.cloned() else {
        return fresh(None);
    };
    if p.corpus != corpus.root {
        return fresh(Some(format!(
            "checkpoint was walking '{}', now training on '{}' — starting a fresh pass.",
            p.corpus, corpus.root
        )));
    }
    if p.epoch > epochs {
        println!(
            "Pretrain resume: corpus '{}' is complete ({} files, {epochs} epochs). Point \
             the run at another corpus to train further.",
            corpus.root,
            corpus.len(),
        );
        return Start {
            file: corpus.len(),
            progress: p,
        };
    }
    if p.files_done > corpus.len() {
        return fresh(Some(format!(
            "checkpoint says {} files done but '{}' holds {} — starting a fresh pass.",
            p.files_done,
            corpus.root,
            corpus.len()
        )));
    }
    let at = p.files_done;
    if at < corpus.len() && !p.file.is_empty() && p.file != corpus.name_of(at) {
        return fresh(Some(format!(
            "checkpoint was in '{}' but file {at} of '{}' is now '{}' — starting a \
             fresh pass.",
            p.file,
            corpus.root,
            corpus.name_of(at)
        )));
    }
    if p.is_fresh() {
        return Start {
            progress: p,
            file: 0,
        };
    }
    if at >= corpus.len() {
        println!(
            "Pretrain resume: epoch {} of '{}' is complete ({} files).",
            p.epoch,
            corpus.root,
            corpus.len()
        );
    } else {
        println!(
            "Pretrain resume: epoch {}, file {}/{} ('{}') at window {}.",
            p.epoch,
            at + 1,
            corpus.len(),
            corpus.name_of(at),
            p.done
        );
    }
    Start {
        file: at,
        progress: p,
    }
}

/// The corpus to train on: the one the checkpoint is partway through, without
/// asking (asking would invite pointing it at a different one by accident), or
/// otherwise the user's answer with `default` offered.
pub fn choose_corpus(cursor: Option<&PretrainProgress>, epochs: usize, default: &str) -> String {
    match cursor {
        Some(p) if p.epoch <= epochs => {
            println!("Checkpoint is partway through '{}' — continuing there.", p.corpus);
            p.corpus.clone()
        }
        Some(p) => {
            println!("Checkpoint has finished '{}'.", p.corpus);
            ask_corpus(default)
        }
        None => ask_corpus(default),
    }
}

fn ask_corpus(default: &str) -> String {
    print!("Training data (file or directory) [{default}]: ");
    io::stdout().flush().ok();
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return default.to_string();
    }
    let name = line.trim();
    if name.is_empty() {
        default.to_string()
    } else {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A corpus directory of shards, plus the report and eval file a build
    /// leaves beside them.
    fn temp_corpus(name: &str, shards: usize) -> String {
        let dir = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for i in 0..shards {
            fs::write(dir.join(format!("shard.{i:03}.txt")), b"hello<|endoftext|>").unwrap();
        }
        fs::write(dir.join("report.md"), b"# report").unwrap();
        fs::write(dir.join("shard.txt.eval"), b"held out").unwrap();
        dir.to_str().unwrap().to_string()
    }

    /// A corpus is its sorted data files — the report and the eval holdout a
    /// build leaves in the folder are not training data.
    #[test]
    fn corpus_lists_only_data_files_in_order() {
        let dir = temp_corpus("pretrainprog_corpus_list", 3);
        let c = Corpus::open(&dir).unwrap();
        assert_eq!(c.len(), 3);
        let names: Vec<String> = c
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec!["shard.000.txt", "shard.001.txt", "shard.002.txt"]
        );
        // A single file is a one-file corpus, so both shapes walk the same way.
        let one = Corpus::open(c.files[0].to_str().unwrap()).unwrap();
        assert_eq!(one.len(), 1);
    }

    /// The cursor round-trips through the header's progress list, beside an
    /// entry this build does not know.
    #[test]
    fn round_trips_through_progress() {
        use crate::checkpoint::Progress;
        let p = PretrainProgress {
            corpus: "/data/my corpus".to_string(),
            files_done: 3,
            file: "/data/my corpus/shard 003.txt".to_string(),
            windows: 120_000,
            epoch: 1,
            done: 45_678,
        };
        let mut progress = Progress::default();
        progress.entries.push(("future.x".into(), Value::U64(5)));
        progress.set(&p);
        progress.set(&p);
        assert_eq!(progress.entries.len(), 7);
        assert_eq!(progress.get::<PretrainProgress>(), Some(p));
        progress.clear::<PretrainProgress>();
        assert_eq!(progress.get::<PretrainProgress>(), None);
        assert_eq!(progress.entries, vec![("future.x".into(), Value::U64(5))]);
    }

    /// The point of the walk: a run that stopped inside shard 2 resumes inside
    /// shard 2, not at the start of the corpus.
    #[test]
    fn resumes_at_the_file_it_stopped_in() {
        let dir = temp_corpus("pretrainprog_resume_corpus", 4);
        let c = Corpus::open(&dir).unwrap();
        let p = PretrainProgress {
            corpus: dir.clone(),
            files_done: 2,
            file: c.name_of(2),
            windows: 500,
            epoch: 1,
            done: 137,
        };
        let start = resume_or_fresh(Some(&p), &c, 1);
        assert_eq!(start.file, 2);
        assert_eq!(start.progress.done, 137);

        let start = resume_or_fresh(None, &c, 1);
        assert_eq!(start.file, 0);
        assert!(start.progress.is_fresh());
    }

    /// Shards that were rebuilt (so file 2 is now a different file) must not be
    /// resumed into at the old offset.
    #[test]
    fn a_renamed_shard_forces_a_fresh_pass() {
        let dir = temp_corpus("pretrainprog_renamed_corpus", 3);
        let c = Corpus::open(&dir).unwrap();
        let p = PretrainProgress {
            corpus: dir.clone(),
            files_done: 1,
            file: format!("{dir}/shard.999.txt"),
            windows: 10,
            epoch: 1,
            done: 5,
        };
        let start = resume_or_fresh(Some(&p), &c, 1);
        assert!(start.progress.is_fresh());
        assert_eq!(start.file, 0);
    }

    /// Pointing the trainer at a different corpus must not reuse the offset.
    #[test]
    fn corpus_change_forces_fresh() {
        let dir = temp_corpus("pretrainprog_change_a", 2);
        let other = temp_corpus("pretrainprog_change_b", 2);
        let p = PretrainProgress {
            corpus: dir,
            files_done: 1,
            file: String::new(),
            windows: 100,
            epoch: 1,
            done: 50,
        };
        let start = resume_or_fresh(Some(&p), &Corpus::open(&other).unwrap(), 1);
        assert!(start.progress.is_fresh());
    }

    /// A finished corpus is reported as done instead of silently starting over.
    #[test]
    fn a_finished_corpus_stays_finished() {
        let dir = temp_corpus("pretrainprog_finished_corpus", 2);
        let c = Corpus::open(&dir).unwrap();
        let p = PretrainProgress {
            corpus: dir,
            files_done: 2,
            file: String::new(),
            windows: 0,
            epoch: 2, // past EPOCHS = 1
            done: 0,
        };
        let start = resume_or_fresh(Some(&p), &c, 1);
        assert_eq!(start.file, c.len(), "nothing left to train on");
        assert_eq!(start.progress, p);
    }
}
