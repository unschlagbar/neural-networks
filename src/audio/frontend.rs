//! The audio encoder's features at 100 Hz: 128 Slaney mel bins (as Whisper and
//! librosa build them) plus the frame's absolute log energy.

use super::mel::MelFilterBank;
use super::spectrum::{Spectrogram, Window};
use crate::config::{AUDIO_FEATS, AUDIO_HOP, AUDIO_N_FFT, AUDIO_N_MELS, AUDIO_SR, AUDIO_WIN};

pub struct LogMel {
    spectrum: Spectrogram,
    bank: MelFilterBank,
}

impl Default for LogMel {
    fn default() -> Self {
        Self::new()
    }
}

impl LogMel {
    pub fn new() -> Self {
        Self {
            spectrum: Spectrogram::new(AUDIO_WIN, AUDIO_N_FFT, Window::Hann),
            bank: Self::bank(),
        }
    }

    /// The filterbank behind the mel bins.
    pub fn bank() -> MelFilterBank {
        MelFilterBank::slaney(AUDIO_N_MELS, AUDIO_SR, AUDIO_N_FFT, 0.0, AUDIO_SR as f32 / 2.0)
    }

    /// Features of one `AUDIO_WIN`-sample window into `out` (`AUDIO_FEATS` long):
    /// the log mel energies, then the log energy of the whole spectrum.
    pub fn frame(&mut self, samples: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), AUDIO_FEATS, "LogMel::frame writes AUDIO_FEATS");
        let power = self.spectrum.frame(samples);
        self.bank.log_energies(power, &mut out[..AUDIO_N_MELS]);
        out[AUDIO_N_MELS] = MelFilterBank::log_total_energy(power);
    }

    /// Every complete frame of `audio`, `[audio.len() / AUDIO_HOP, AUDIO_FEATS]`
    /// row-major. Samples before the start read as silence.
    pub fn utterance(&mut self, audio: &[f32]) -> Vec<f32> {
        let n = audio.len() / AUDIO_HOP;
        let mut out = vec![0.0; n * AUDIO_FEATS];
        let mut buf = vec![0.0; AUDIO_WIN];
        for (i, row) in out.chunks_exact_mut(AUDIO_FEATS).enumerate() {
            let end = (i + 1) * AUDIO_HOP;
            let skip = AUDIO_WIN.saturating_sub(end);
            buf[..skip].fill(0.0);
            buf[skip..].copy_from_slice(&audio[end + skip - AUDIO_WIN..end]);
            self.frame(&buf, row);
        }
        out
    }
}

/// Feeds a stream through [`LogMel`] hop by hop.
pub struct StreamingLogMel {
    mel: LogMel,
    /// The last `AUDIO_WIN` samples, oldest first.
    history: Vec<f32>,
    /// Samples received since the last emitted frame.
    pending: Vec<f32>,
}

impl Default for StreamingLogMel {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingLogMel {
    pub fn new() -> Self {
        Self {
            mel: LogMel::new(),
            history: vec![0.0; AUDIO_WIN],
            pending: Vec::with_capacity(AUDIO_HOP),
        }
    }

    /// Takes any number of samples and appends one feature row to `out` for
    /// every hop they complete.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        let mut row = [0.0; AUDIO_FEATS];
        for &s in samples {
            self.pending.push(s);
            if self.pending.len() == AUDIO_HOP {
                self.history.copy_within(AUDIO_HOP.., 0);
                self.history[AUDIO_WIN - AUDIO_HOP..].copy_from_slice(&self.pending);
                self.pending.clear();
                self.mel.frame(&self.history, &mut row);
                out.extend_from_slice(&row);
            }
        }
    }
}

/// Per-feature mean and standard deviation over a corpus, applied to every
/// frame alike. Fixed once measured, so a louder utterance stays louder.
#[derive(Clone, Debug)]
pub struct FeatureStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl FeatureStats {
    /// No-op statistics, for tests and for features consumed raw.
    pub fn identity() -> Self {
        Self {
            mean: vec![0.0; AUDIO_FEATS],
            std: vec![1.0; AUDIO_FEATS],
        }
    }

    /// Normalizes `[n, AUDIO_FEATS]` row-major features in place.
    pub fn apply(&self, feats: &mut [f32]) {
        for row in feats.chunks_exact_mut(AUDIO_FEATS) {
            for ((x, m), s) in row.iter_mut().zip(&self.mean).zip(&self.std) {
                *x = (*x - m) / s;
            }
        }
    }
}

/// Running sums for [`FeatureStats`], in f64 because a corpus is billions of
/// frames.
pub struct StatsAccumulator {
    n: u64,
    sum: Vec<f64>,
    sum_sq: Vec<f64>,
}

impl Default for StatsAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl StatsAccumulator {
    pub fn new() -> Self {
        Self {
            n: 0,
            sum: vec![0.0; AUDIO_FEATS],
            sum_sq: vec![0.0; AUDIO_FEATS],
        }
    }

    /// Adds `[n, AUDIO_FEATS]` row-major features.
    pub fn add(&mut self, feats: &[f32]) {
        for row in feats.chunks_exact(AUDIO_FEATS) {
            for ((s, q), &x) in self.sum.iter_mut().zip(&mut self.sum_sq).zip(row) {
                *s += x as f64;
                *q += (x as f64) * (x as f64);
            }
            self.n += 1;
        }
    }

    pub fn finish(&self) -> FeatureStats {
        let n = self.n.max(1) as f64;
        let mean: Vec<f64> = self.sum.iter().map(|s| s / n).collect();
        FeatureStats {
            mean: mean.iter().map(|&m| m as f32).collect(),
            std: self
                .sum_sq
                .iter()
                .zip(&mean)
                .map(|(q, m)| ((q / n - m * m).max(0.0).sqrt() as f32).max(1e-3))
                .collect(),
        }
    }
}

#[cfg(test)]
#[path = "../tests/audio/frontend.rs"]
mod tests;
