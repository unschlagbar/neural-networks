//! Phase reconstruction from a magnitude spectrogram: fast Griffin-Lim
//! (Perraudin et al. 2013), over the frames [`frontend`](super::frontend)
//! analyses: frame `i` is the window ending at sample `(i + 1) · hop`, zero
//! padded to the FFT length at its end.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::fft::Fft;
use super::spectrum::Window;

pub struct GriffinLim {
    window: Vec<f32>,
    hop: usize,
    fft: Fft,
    /// Extrapolation of each iterate along its last step; 0 is the original
    /// algorithm.
    momentum: f32,
}

/// A complex spectrogram, `[frames, bins]` row-major.
struct Spectra {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl GriffinLim {
    pub fn new(win_len: usize, hop: usize, n_fft: usize) -> Self {
        Self {
            window: Window::Hann.coefficients(win_len),
            hop,
            fft: Fft::new(n_fft),
            momentum: 0.99,
        }
    }

    fn bins(&self) -> usize {
        self.fft.len() / 2 + 1
    }

    /// `frames · hop` samples whose spectrogram magnitude approaches
    /// `magnitude` (`[frames, n_fft / 2 + 1]`), after `iters` iterations from a
    /// phase drawn from `seed`.
    pub fn run(&mut self, magnitude: &[f32], iters: usize, seed: u64) -> Vec<f32> {
        let bins = self.bins();
        assert_eq!(magnitude.len() % bins, 0, "GriffinLim::run: magnitude is [frames, bins]");
        let frames = magnitude.len() / bins;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut c = Spectra {
            re: Vec::with_capacity(magnitude.len()),
            im: Vec::with_capacity(magnitude.len()),
        };
        for &m in magnitude {
            let a = rng.random::<f32>() * std::f32::consts::TAU;
            c.re.push(m * a.cos());
            c.im.push(m * a.sin());
        }
        let mut prev = Spectra {
            re: c.re.clone(),
            im: c.im.clone(),
        };
        for _ in 0..iters {
            let x = self.synthesize(&c, frames);
            let mut p = self.analyze(&x, frames);
            for ((re, im), &m) in p.re.iter_mut().zip(p.im.iter_mut()).zip(magnitude) {
                let r = (*re * *re + *im * *im).sqrt();
                let (cr, ci) = if r > 1e-12 { (*re / r, *im / r) } else { (1.0, 0.0) };
                *re = m * cr;
                *im = m * ci;
            }
            for i in 0..c.re.len() {
                c.re[i] = p.re[i] + self.momentum * (p.re[i] - prev.re[i]);
                c.im[i] = p.im[i] + self.momentum * (p.im[i] - prev.im[i]);
            }
            prev = p;
        }
        self.synthesize(&prev, frames)
    }

    /// Where frame 0 starts, relative to sample 0, in a buffer that also holds
    /// the samples before the signal the first windows reach back to.
    fn lead(&self) -> usize {
        self.window.len().saturating_sub(self.hop)
    }

    fn analyze(&mut self, x: &[f32], frames: usize) -> Spectra {
        let (bins, win, lead) = (self.bins(), self.window.len(), self.lead());
        let mut padded = vec![0.0; lead + x.len()];
        padded[lead..].copy_from_slice(x);
        let mut s = Spectra {
            re: vec![0.0; frames * bins],
            im: vec![0.0; frames * bins],
        };
        let mut buf = vec![0.0; win];
        for i in 0..frames {
            let start = i * self.hop;
            for ((b, &v), &w) in buf.iter_mut().zip(&padded[start..start + win]).zip(&self.window) {
                *b = v * w;
            }
            let rows = i * bins..(i + 1) * bins;
            self.fft.spectrum(&buf, &mut s.re[rows.clone()], &mut s.im[rows]);
        }
        s
    }

    /// Weighted overlap-add: the signal whose windowed frames are nearest to
    /// the inverse transforms of `s` in least squares.
    fn synthesize(&mut self, s: &Spectra, frames: usize) -> Vec<f32> {
        let (bins, win, lead) = (self.bins(), self.window.len(), self.lead());
        let mut acc = vec![0.0; lead + frames * self.hop];
        let mut norm = vec![0.0; acc.len()];
        let mut frame = vec![0.0; self.fft.len()];
        for i in 0..frames {
            let rows = i * bins..(i + 1) * bins;
            self.fft.inverse_real(&s.re[rows.clone()], &s.im[rows], &mut frame);
            let start = i * self.hop;
            for (k, &w) in self.window.iter().enumerate().take(win) {
                acc[start + k] += w * frame[k];
                norm[start + k] += w * w;
            }
        }
        acc.iter()
            .zip(&norm)
            .skip(lead)
            .map(|(&a, &n)| if n > 1e-8 { a / n } else { 0.0 })
            .collect()
    }
}
