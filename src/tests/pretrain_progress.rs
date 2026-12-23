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
    let start = Resume::new(Some(&p), 1).start(&c);
    assert_eq!(start.file, 2);
    assert_eq!(start.progress.done, 137);

    let start = Resume::new(None, 1).start(&c);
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
    let start = Resume::new(Some(&p), 1).start(&c);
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
    let start = Resume::new(Some(&p), 1).start(&Corpus::open(&other).unwrap());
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
    let start = Resume::new(Some(&p), 1).start(&c);
    assert_eq!(start.file, c.len(), "nothing left to train on");
    assert_eq!(start.progress, p);
}
