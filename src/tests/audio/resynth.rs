use super::*;

/// A gliding harmonic tone with a vibrato, two seconds.
fn tone() -> Vec<f32> {
    let mut phase = 0.0f32;
    (0..2 * AUDIO_SR)
        .map(|i| {
            let t = i as f32 / AUDIO_SR as f32;
            let f0 = 140.0 + 60.0 * t + 8.0 * (t * 30.0).sin();
            phase += std::f32::consts::TAU * f0 / AUDIO_SR as f32;
            (1..8).map(|h| (phase * h as f32).sin() / h as f32).sum::<f32>() * 0.2
        })
        .collect()
}

#[test]
fn resynthesis_keeps_the_features() {
    let mut mel = LogMel::new();
    let feats = mel.utterance(&tone());
    let mut r = Resynth::new();
    r.gl_iters = 60;
    let audio = r.samples(&feats);
    assert_eq!(audio.len(), feats.len() / AUDIO_FEATS * AUDIO_HOP);
    let again = mel.utterance(&audio);
    // Mean absolute log-mel error over frames that are not near the edges.
    let frames = feats.len() / AUDIO_FEATS;
    let (mut err, mut n) = (0.0, 0);
    for f in 5..frames - 5 {
        for b in 0..AUDIO_N_MELS {
            let (a, g) = (feats[f * AUDIO_FEATS + b], again[f * AUDIO_FEATS + b]);
            if a > -10.0 {
                err += (a - g).abs();
                n += 1;
            }
        }
    }
    let err = err / n as f32;
    assert!(err < 0.6, "mean log-mel error {err}");
}
