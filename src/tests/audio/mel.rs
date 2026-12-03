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
