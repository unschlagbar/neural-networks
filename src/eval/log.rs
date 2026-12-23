//! The CSV logs the benchmarks append each run's results to.

use std::{fs, io::Write};

use crate::checkpoint::ModelPath;

/// `logs/<model>_<suffix>.csv`, with `header` written while the file is new.
pub(crate) struct EvalLog {
    path: String,
    header: &'static str,
}

impl EvalLog {
    pub(crate) fn new(model_path: &str, suffix: &str, header: &'static str) -> Self {
        let name = ModelPath(model_path).name();
        Self {
            path: format!("logs/{name}_{suffix}.csv"),
            header,
        }
    }

    /// Append `rows` and say where they went.
    pub(crate) fn append(&self, rows: &[String]) {
        let path = &self.path;
        fs::create_dir_all("logs").ok();
        let is_new = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
        let file = fs::OpenOptions::new().create(true).append(true).open(path);
        let result = file.and_then(|mut f| {
            if is_new {
                writeln!(f, "{}", self.header)?;
            }
            for row in rows {
                writeln!(f, "{row}")?;
            }
            Ok(())
        });
        match result {
            Ok(()) => println!("logged to {path}"),
            Err(e) => eprintln!("Could not write '{path}': {e}"),
        }
    }
}
