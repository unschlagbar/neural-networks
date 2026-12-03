use std::f32::consts::PI;

use super::*;
use crate::audio::mel::MelScale;

fn sine(hz: f32, amp: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| amp * (2.0 * PI * hz * i as f32 / AUDIO_SR as f32).sin())
        .collect()
}

#[test]
fn a_tone_peaks_in_its_own_mel_bin() {
    let mut mel = LogMel::new();
    let scale = MelScale::Slaney;
    for hz in [200.0, 1000.0, 4000.0] {
        let f = mel.utterance(&sine(hz, 0.5, AUDIO_SR / 4));
        let row = &f[10 * AUDIO_FEATS..11 * AUDIO_FEATS];
        let peak = (0..AUDIO_N_MELS)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap();
        // Bin m is centred on edge m + 1 of the n_mels + 2 evenly spaced in mel.
        let want = (scale.to_mel(hz) / scale.to_mel(8000.0) * (AUDIO_N_MELS + 1) as f32).round()
            as usize
            - 1;
        assert!(
            peak.abs_diff(want) <= 1,
            "{hz} Hz peaked in bin {peak}, expected ~{want}"
        );
    }
}

#[test]
fn loudness_survives_the_features() {
    // Twice the amplitude is four times the power: +ln 4 in every log energy.
    let mut mel = LogMel::new();
    let quiet = mel.utterance(&sine(440.0, 0.1, AUDIO_SR / 4));
    let loud = mel.utterance(&sine(440.0, 0.2, AUDIO_SR / 4));
    let at = 10 * AUDIO_FEATS + AUDIO_N_MELS;
    assert!((loud[at] - quiet[at] - 4f32.ln()).abs() < 1e-3);
}

#[test]
fn streaming_matches_the_whole_utterance() {
    let audio = sine(523.0, 0.3, 3 * AUDIO_HOP * 7 + 55);
    let whole = LogMel::new().utterance(&audio);
    let mut stream = StreamingLogMel::new();
    let mut out = Vec::new();
    for chunk in audio.chunks(97) {
        stream.push(chunk, &mut out);
    }
    assert_eq!(out.len(), whole.len());
    for (a, b) in out.iter().zip(&whole) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn stats_normalize_to_zero_mean_unit_std() {
    let feats: Vec<f32> = (0..50 * AUDIO_FEATS)
        .map(|i| (i % 7) as f32 * 0.5 + 3.0)
        .collect();
    let mut acc = StatsAccumulator::new();
    acc.add(&feats);
    let stats = acc.finish();
    let mut norm = feats.clone();
    stats.apply(&mut norm);
    let mut check = StatsAccumulator::new();
    check.add(&norm);
    let s = check.finish();
    for (m, d) in s.mean.iter().zip(&s.std) {
        assert!(m.abs() < 1e-4 && (d - 1.0).abs() < 1e-3);
    }
}
