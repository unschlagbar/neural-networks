//! What a checkpoint has been trained on.

/// Cumulative data the checkpoint has been trained on, counted separately for
/// pretraining and SFT. A "char" is one tokenizer token of the training window
/// (byte-level, so a UTF-8 char can be several); a "word" is one
/// `segment::word_ends` unit. Both count every window fed to the model,
/// including re-visits across epochs — this is exposure, not corpus size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    pub pretrain_chars: u64,
    pub pretrain_words: u64,
    /// SFT counts the whole formatted example, prompt included (the backbone
    /// reads all of it); [`sft_resp_chars`](Self::sft_resp_chars) is the
    /// loss-carrying subset.
    pub sft_chars: u64,
    pub sft_words: u64,
    /// The masked-in part of the SFT counts: tokens/words the loss came from.
    pub sft_resp_chars: u64,
    pub sft_resp_words: u64,
}

impl Seen {
    /// Add a pretraining window.
    pub fn add_pretrain(&mut self, chars: usize, words: usize) {
        self.pretrain_chars += chars as u64;
        self.pretrain_words += words as u64;
    }

    /// Add one SFT example: the full window plus the response-only subset.
    pub fn add_sft(&mut self, chars: usize, words: usize, resp_chars: usize, resp_words: usize) {
        self.sft_chars += chars as u64;
        self.sft_words += words as u64;
        self.sft_resp_chars += resp_chars as u64;
        self.sft_resp_words += resp_words as u64;
    }

    /// Whether this checkpoint has been fine-tuned at all.
    pub fn has_sft(&self) -> bool {
        self.sft_chars > 0 || self.sft_words > 0
    }

    /// Multi-line human report of both phases, one indented line per figure.
    /// Ends with a newline, so it prints with `print!`.
    pub fn report(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "  pretrain : {} chars, {} words\n",
            Grouped(self.pretrain_chars),
            Grouped(self.pretrain_words),
        ));
        if self.has_sft() {
            s.push_str(&format!(
                "  sft      : {} chars, {} words  (response only: {} chars, {} words)\n",
                Grouped(self.sft_chars),
                Grouped(self.sft_words),
                Grouped(self.sft_resp_chars),
                Grouped(self.sft_resp_words),
            ));
        } else {
            s.push_str("  sft      : none\n");
        }
        s.push_str(&format!(
            "  total    : {} chars, {} words\n",
            Grouped(self.pretrain_chars + self.sft_chars),
            Grouped(self.pretrain_words + self.sft_words),
        ));
        s
    }

    /// One-line summary for a training banner.
    pub fn summary(&self) -> String {
        format!(
            "pretrain {} chars / {} words, sft {} chars / {} words",
            Grouped(self.pretrain_chars),
            Grouped(self.pretrain_words),
            Grouped(self.sft_chars),
            Grouped(self.sft_words),
        )
    }

    /// Compact one-liner printed next to every checkpoint save. Shows only the
    /// phase that has data, and both phases once the model has been fine-tuned.
    pub fn save_line(&self) -> String {
        let pre = format!(
            "pretrain {} chars / {} words",
            Compact(self.pretrain_chars),
            Compact(self.pretrain_words),
        );
        if !self.has_sft() {
            return pre;
        }
        format!(
            "{pre} | sft {} chars / {} words (resp {} / {})",
            Compact(self.sft_chars),
            Compact(self.sft_words),
            Compact(self.sft_resp_chars),
            Compact(self.sft_resp_words),
        )
    }
}

/// Compact magnitude: `12_500_000` → `12.5m`. Three significant digits at most,
/// and a trailing `.0` is dropped (`2000` → `2k`, not `2.0k`).
pub struct Compact(pub u64);

impl std::fmt::Display for Compact {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        const UNITS: [(u64, char); 4] = [
            (1_000_000_000_000, 't'),
            (1_000_000_000, 'b'),
            (1_000_000, 'm'),
            (1_000, 'k'),
        ];
        let n = self.0;
        // Largest unit first, so 999_999 rounds into "1m" rather than "1000k".
        for (scale, suffix) in UNITS {
            let v = n as f64 / scale as f64;
            if v < 0.9995 {
                continue;
            }
            // Keep the number three digits wide: 12.5m, 125m, 1.25b.
            let decimals = if v < 9.9995 {
                2
            } else if v < 99.995 {
                1
            } else {
                0
            };
            let s = format!("{v:.decimals$}");
            let s = if s.contains('.') {
                s.trim_end_matches('0').trim_end_matches('.')
            } else {
                &s
            };
            return write!(f, "{s}{suffix}");
        }
        write!(f, "{n}")
    }
}

/// A count grouped into thousands (`1234567` → `1_234_567`): these run to the
/// billions and are unreadable otherwise.
struct Grouped(u64);

impl std::fmt::Display for Grouped {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let digits = self.0.to_string();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                write!(f, "_")?;
            }
            write!(f, "{c}")?;
        }
        Ok(())
    }
}
