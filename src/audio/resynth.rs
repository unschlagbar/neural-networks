//! Audio back from the encoder's features (`frontend`): mel energies inverted
//! to a power spectrum, scaled to the frame's log energy, phase by
//! Griffin-Lim. A listening aid with no training, not a vocoder: its
//! artifacts are the same for real and generated features, so what differs
//! between the two is the features.

use super::frontend::LogMel;
use super::griffin_lim::GriffinLim;
use super::mel::MelFilterBank;
use crate::config::{AUDIO_FEATS, AUDIO_HOP, AUDIO_N_FFT, AUDIO_N_MELS, AUDIO_SR, AUDIO_WIN};

pub struct Resynth {
    bank: MelFilterBank,
    gl: GriffinLim,
    pub mel_iters: usize,
    pub gl_iters: usize,
}

impl Default for Resynth {
    fn default() -> Self {
        Self::new()
    }
}

impl Resynth {
    pub fn new() -> Self {
        Self {
            bank: LogMel::bank(),
            gl: GriffinLim::new(AUDIO_WIN, AUDIO_HOP, AUDIO_N_FFT),
            mel_iters: 100,
            gl_iters: 100,
        }
    }

    /// 16 kHz samples, `AUDIO_HOP` per frame of `feats` (`[frames,
    /// AUDIO_FEATS]` row-major, as `LogMel` writes them, not normalized).
    pub fn samples(&mut self, feats: &[f32]) -> Vec<f32> {
        assert_eq!(feats.len() % AUDIO_FEATS, 0, "Resynth::samples: features are [frames, AUDIO_FEATS]");
        let bins = AUDIO_N_FFT / 2 + 1;
        let frames = feats.len() / AUDIO_FEATS;
        let mut magnitude = vec![0.0; frames * bins];
        let mut energies = vec![0.0; AUDIO_N_MELS];
        for (row, mag) in feats.chunks_exact(AUDIO_FEATS).zip(magnitude.chunks_exact_mut(bins)) {
            for (e, &l) in energies.iter_mut().zip(&row[..AUDIO_N_MELS]) {
                *e = l.exp();
            }
            self.bank.invert(&energies, self.mel_iters, mag);
            let total: f32 = mag.iter().sum();
            let scale = if total > 0.0 { row[AUDIO_N_MELS].exp() / total } else { 0.0 };
            for m in mag.iter_mut() {
                *m = (*m * scale).sqrt();
            }
        }
        self.gl.run(&magnitude, self.gl_iters, 0)
    }

    pub fn sample_rate(&self) -> usize {
        AUDIO_SR
    }
}

#[cfg(test)]
#[path = "../tests/audio/resynth.rs"]
mod tests;
