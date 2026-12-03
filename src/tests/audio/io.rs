use super::*;

#[test]
fn downsampling_removes_what_lies_above_the_new_nyquist() {
    let tone = |hz: f32| {
        let samples = (0..48_000)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / 48_000.0).sin())
            .collect();
        Clip::new(samples, 48_000).resampled(16_000)
    };
    let rms = |c: &Clip| {
        let s = &c.samples[1000..c.samples.len() - 1000];
        (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt()
    };
    assert!((rms(&tone(1000.0)) - 0.5f32.sqrt()).abs() < 0.01);
    assert!(rms(&tone(11_000.0)) < 0.01);
}

#[test]
fn mixdown_averages_channels() {
    let mut out = Vec::new();
    Channels(2).mix_f32(&[1.0, 0.0, 0.5, 0.5], &mut out);
    assert_eq!(out, vec![0.5, 0.5]);
    out.clear();
    Channels(2).mix_i16(&[16384, 16384], &mut out);
    assert_eq!(out, vec![0.5]);
}

#[test]
fn resampling_keeps_duration_and_interpolates() {
    let up = Resampler::new(8_000, 16_000).process(&[0.0, 1.0, 0.0, -1.0]);
    assert_eq!(up.len(), 8);
    assert_eq!(&up[..3], &[0.0, 0.5, 1.0]);
}

#[test]
fn wav_round_trips_at_16_bit() {
    let dir = std::env::temp_dir().join(format!("nn-wav-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("clip.wav");
    let clip = Clip::new(vec![0.0, 0.25, -0.5, 0.999], 16_000);
    clip.write(&path).unwrap();
    let back = Clip::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(back.sample_rate, 16_000);
    for (a, b) in back.samples.iter().zip(&clip.samples) {
        assert!((a - b).abs() < 1e-4);
    }
}
