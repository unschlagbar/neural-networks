use super::*;
use crate::config::{Filters, SourceKind};

fn src(path: &str, skip: usize, max: usize) -> Source {
    Source {
        name: "t".into(),
        kind: SourceKind::Dir,
        path: path.into(),
        select_column: String::new(),
        select_values: Vec::new(),
        row_where: Vec::new(),
        weight: 1.0,
        epochs: 1.0,
        ext: Vec::new(),
        separator: String::new(),
        skip_files: skip,
        max_files: max,
        text_column: "text".into(),
        language_column: "language".into(),
        role_column: "role".into(),
        content_column: "content".into(),
        count: 0,
        category: "t".into(),
        system: String::new(),
        prompt: String::new(),
        batch: 1,
        seed_file: String::new(),
        seeds: 1,
        model: String::new(),
        temperature: -1.0,
        prompt_language: String::new(),
        filters: Filters::default(),
    }
}

/// A sharded corpus is resumed by skipping files of the *sorted* listing —
/// `skip_files = 2` must start at the third shard, not the third the
/// filesystem happens to return.
#[test]
fn skip_and_max_files_cut_the_sorted_listing() {
    let dir = std::env::temp_dir().join("datamix-list-files-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Written out of order on purpose.
    for i in [3usize, 0, 4, 1, 2] {
        std::fs::write(dir.join(format!("shard_{i:03}.parquet")), b"x").unwrap();
    }
    let d = dir.display().to_string();
    let names = |s: &Source| -> Vec<String> {
        list_files(s, &["parquet".to_string()])
            .unwrap()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(names(&src(&d, 0, 0)).len(), 5);
    assert_eq!(
        names(&src(&d, 2, 0)),
        vec![
            "shard_002.parquet",
            "shard_003.parquet",
            "shard_004.parquet"
        ]
    );
    assert_eq!(
        names(&src(&d, 2, 2)),
        vec!["shard_002.parquet", "shard_003.parquet"]
    );
    // Skipping everything is a configuration mistake, not an empty corpus.
    assert!(list_files(&src(&d, 5, 0), &["parquet".to_string()]).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
