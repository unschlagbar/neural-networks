use super::*;
use crate::tensor::FloatSlice;

#[test]
fn a_room_keeps_the_direct_sound_first_and_the_length() {
    let room = Room::synthetic(16_000, 0.4, 6.0);
    let peak = room.ir.iter().map(|h| h.abs()).fold(0.0, f32::max);
    assert_eq!(room.ir[0], peak, "the direct path is the strongest");
    let click: Vec<f32> = (0..4000)
        .map(|i| if i == 100 { 1.0 } else { 0.0 })
        .collect();
    let heard = room.apply(&click);
    assert_eq!(heard.len(), click.len());
    assert!(
        heard[..100].iter().all(|s| s.abs() < 1e-4),
        "nothing before the click"
    );
    assert!((heard[100] - room.ir[0]).abs() < 1e-4);
}

#[test]
fn noise_lands_at_the_drawn_snr() {
    let cfg = AugmentCfg {
        p_room: 0.0,
        p_noise: 1.0,
        p_mic: 0.0,
        snr_db: (10.0, 10.0 + 1e-6),
        gain_db: (0.0, 1e-6),
        floor_dbfs: (-140.0, -139.9),
        ..AugmentCfg::speech(16_000)
    };
    let aug = Augment {
        cfg,
        noise: NoiseBank { clips: Vec::new() },
        babble: NoiseBank { clips: Vec::new() },
    };
    let speech: Vec<f32> = (0..16_000).map(|i| 0.1 * (i as f32 * 0.05).sin()).collect();
    let mut noisy = speech.clone();
    aug.apply(&mut noisy);
    let noise: Vec<f32> = noisy.iter().zip(&speech).map(|(a, b)| a - b).collect();
    let snr = 20.0 * (speech.rms() / noise.rms()).log10();
    assert!((snr - 10.0).abs() < 0.1, "SNR {snr}");
}

#[test]
fn the_noise_floor_stays_below_quiet_speech() {
    let cfg = AugmentCfg {
        p_room: 0.0,
        p_noise: 0.0,
        p_mic: 0.0,
        p_babble: 0.0,
        gain_db: (0.0, 1e-6),
        floor_dbfs: (-40.0, -39.9),
        ..AugmentCfg::speech(16_000)
    };
    let aug = Augment {
        cfg,
        noise: NoiseBank { clips: Vec::new() },
        babble: NoiseBank { clips: Vec::new() },
    };
    // −50 dBFS: a floor drawn at −40 would bury it.
    let speech: Vec<f32> = (0..16_000)
        .map(|i| 0.0045 * (i as f32 * 0.05).sin())
        .collect();
    let mut heard = speech.clone();
    aug.apply(&mut heard);
    let floor: Vec<f32> = heard.iter().zip(&speech).map(|(a, b)| a - b).collect();
    let below = 20.0 * (speech.rms() / floor.rms()).log10();
    assert!(
        (below - 15.0).abs() < 0.3,
        "floor {below} dB below the speech"
    );
}
