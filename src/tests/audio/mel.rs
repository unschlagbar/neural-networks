use super::*;

#[test]
fn scales_round_trip() {
    for scale in [MelScale::Htk, MelScale::Slaney] {
        for hz in [0.0, 300.0, 999.0, 1000.0, 4321.0, 8000.0] {
            let back = scale.to_hz(scale.to_mel(hz));
            assert!((back - hz).abs() < 0.05, "{scale:?} {hz} -> {back}");
        }
    }
}

#[test]
fn no_slaney_filter_is_empty() {
    let bank = MelFilterBank::slaney(128, 16_000, 512, 0.0, 8000.0);
    for (m, mass) in bank.filter_mass().iter().enumerate() {
        assert!(*mass > 0.0, "mel filter {m} is empty");
    }
}

#[test]
fn inversion_reproduces_the_filter_energies() {
    let bank = MelFilterBank::slaney(128, 16_000, 512, 0.0, 8_000.0);
    let power: Vec<f32> = (0..257).map(|k| 1.0 + ((k * 7) % 11) as f32 + if k % 40 < 3 { 50.0 } else { 0.0 }).collect();
    let mut want = vec![0.0; 128];
    bank.log_energies(&power, &mut want);
    let energies: Vec<f32> = want.iter().map(|l| l.exp()).collect();
    let mut inv = vec![0.0; 257];
    bank.invert(&energies, 200, &mut inv);
    assert!(inv.iter().all(|&p| p >= 0.0));
    let mut got = vec![0.0; 128];
    bank.log_energies(&inv, &mut got);
    let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(err < 0.05, "largest log-energy error {err}");
}
