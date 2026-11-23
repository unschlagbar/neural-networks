//! Dumps the wake word's feature pipeline on real clips as JSON for the
//! Motion Canvas scenes in `video/` (`src/data/wake.json`).
//!
//! `cargo run --release --example viz_wake -- <out.json> <keyword.wav> [name=other.wav ...]`
//!
//! The first clip gets every stage of its loudest frame (samples, windowed,
//! power spectrum); the others only their spectrograms, for comparison. The
//! pipeline matches `smart-light/src/features.rs`.

use std::{fmt::Write as _, fs, path::Path};

use neural_networks::audio::{
    io::Clip,
    mel::{MelFilterBank, MelScale},
    spectrum::{Spectrogram, Window},
};

const SAMPLE_RATE: usize = 16_000;
const FRAME: usize = 320;
const N_FFT: usize = 512;
const N_MELS: usize = 80;
const F_MIN: f32 = 80.0;
const F_MAX: f32 = 8000.0;

struct Frames {
    logmel: Vec<Vec<f32>>,
    feat: Vec<Vec<f32>>,
    energy: Vec<f32>,
}

fn frames(samples: &[f32], spectrum: &mut Spectrogram, bank: &MelFilterBank) -> Frames {
    let n = 1 + samples.len().saturating_sub(FRAME) / FRAME;
    let mut out = Frames { logmel: vec![], feat: vec![], energy: vec![] };
    let mut buf = vec![0.0; FRAME];
    for i in 0..n {
        let start = i * FRAME;
        let end = (start + FRAME).min(samples.len());
        buf.fill(0.0);
        buf[..end - start].copy_from_slice(&samples[start..end]);
        let mut logmel = vec![0.0; N_MELS];
        bank.log_energies(spectrum.frame(&buf), &mut logmel);
        let mean = logmel.iter().sum::<f32>() / N_MELS as f32;
        out.feat.push(logmel.iter().map(|v| v - mean).collect());
        out.logmel.push(logmel);
        out.energy.push(buf.iter().map(|v| v * v).sum());
    }
    out
}

/// Corner bins of the HTK triangles, as `MelFilterBank::htk_snapped` places them.
fn corners() -> Vec<usize> {
    let scale = MelScale::Htk;
    let (lo, hi) = (scale.to_mel(F_MIN), scale.to_mel(F_MAX));
    (0..N_MELS + 2)
        .map(|i| {
            let hz = scale.to_hz(lo + (hi - lo) * i as f32 / (N_MELS + 1) as f32);
            ((hz * (N_FFT + 1) as f32 / SAMPLE_RATE as f32) as usize).min(N_FFT / 2)
        })
        .collect()
}

fn centers_hz() -> Vec<f32> {
    let scale = MelScale::Htk;
    let (lo, hi) = (scale.to_mel(F_MIN), scale.to_mel(F_MAX));
    (1..=N_MELS)
        .map(|i| scale.to_hz(lo + (hi - lo) * i as f32 / (N_MELS + 1) as f32))
        .collect()
}

fn arr(out: &mut String, v: &[f32], decimals: usize) {
    out.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{:.*}", decimals, x);
    }
    out.push(']');
}

fn arr2(out: &mut String, v: &[Vec<f32>], decimals: usize) {
    out.push('[');
    for (i, row) in v.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        arr(out, row, decimals);
    }
    out.push(']');
}

fn name_and_path(arg: &str) -> (String, &str) {
    match arg.split_once('=') {
        Some((name, path)) => (name.to_string(), path),
        None => {
            let stem = Path::new(arg).file_stem().and_then(|s| s.to_str()).unwrap_or(arg);
            (stem.to_string(), arg)
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: viz_wake <out.json> <keyword.wav> [name=other.wav ...]");
        std::process::exit(1);
    }
    let mut spectrum = Spectrogram::new(FRAME, N_FFT, Window::SymmetricHann);
    let bank = MelFilterBank::htk_snapped(N_MELS, SAMPLE_RATE, N_FFT, F_MIN, F_MAX);

    let mut json = String::from("{\n");
    let _ = write!(json, "\"sampleRate\":{SAMPLE_RATE},\"frame\":{FRAME},\"nFft\":{N_FFT},\n\"corners\":{:?},\n\"centersHz\":", corners());
    arr(&mut json, &centers_hz(), 1);
    json.push_str(",\n\"clips\":[\n");

    for (ci, arg) in args[1..].iter().enumerate() {
        let (name, path) = name_and_path(arg);
        let clip = Clip::read_at(path, SAMPLE_RATE).unwrap_or_else(|e| panic!("{path}: {e}"));
        let f = frames(&clip.samples, &mut spectrum, &bank);
        let loud = (0..f.energy.len()).max_by(|&a, &b| f.energy[a].total_cmp(&f.energy[b])).unwrap_or(0);
        eprintln!(
            "{name}: {:.2} s, {} frames, loudest frame {loud} ({:.2} s)",
            clip.seconds(),
            f.logmel.len(),
            loud as f32 * FRAME as f32 / SAMPLE_RATE as f32
        );

        if ci > 0 {
            json.push_str(",\n");
        }
        let _ = write!(json, "{{\"name\":{:?},\"loud\":{loud},\n\"logmel\":", name);
        arr2(&mut json, &f.logmel, 3);
        json.push_str(",\n\"feat\":");
        arr2(&mut json, &f.feat, 3);
        if ci == 0 {
            let start = loud * FRAME;
            let mut raw = vec![0.0; FRAME];
            let end = (start + FRAME).min(clip.samples.len());
            raw[..end - start].copy_from_slice(&clip.samples[start..end]);
            let window = Window::SymmetricHann.coefficients(FRAME);
            let win: Vec<f32> = raw.iter().zip(&window).map(|(s, w)| s * w).collect();
            json.push_str(",\n\"samples\":");
            arr(&mut json, &clip.samples, 4);
            json.push_str(",\n\"loudRaw\":");
            arr(&mut json, &raw, 5);
            json.push_str(",\n\"loudWin\":");
            arr(&mut json, &win, 5);
            json.push_str(",\n\"loudPower\":");
            let power: Vec<String> = spectrum.frame(&raw).iter().map(|p| format!("{p:.4e}")).collect();
            let _ = write!(json, "[{}]", power.join(","));
        }
        json.push('}');
    }
    json.push_str("\n]}\n");
    let out = &args[0];
    fs::write(out, json).unwrap_or_else(|e| panic!("{out}: {e}"));
    eprintln!("wrote {out}");
}
