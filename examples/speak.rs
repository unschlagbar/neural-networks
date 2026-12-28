//! The speech decoder trained on a few LibriSpeech speakers and sampled, to
//! hear how well the architecture speaks. With `--text <model>` every patch
//! hears its word through the frozen text model (the backbone's context
//! before the word and the word's embedding) and a done head moves from word
//! to word: samples speak held-out transcripts. Without it the decoder hears
//! no text and babbles. Every voice comes from a reference clip: the
//! speaker's own, another speaker's, and the recordings in `MY_VOICE`, a
//! voice never trained on.
//!
//! `speak data|train|sample <dir> [--speakers N] [--steps N] [--text <model>]`:
//! `data` checks the corpus on the CPU; `train` trains (resuming from
//! `<dir>/decoder.spd`) and samples at the end; `sample` samples only.

use std::time::Instant;

use neural_networks::audio::io::Clip;
use neural_networks::audio::resynth::Resynth;
use neural_networks::audio::speakers::{SpeakerCorpus, Spoken};
use neural_networks::audio::frontend::LogMel;
use neural_networks::config::{
    AUDIO_SR, SPEECH_FLOW_DRAWS, SPEECH_INPUT_NOISE, SPEECH_ODE_STEPS, SPEECH_REFERENCE_STEPS as REFERENCE,
    SPEECH_TIME_FEATS,
};
use neural_networks::cpu::optim::AdamCfg;
use neural_networks::gpu::Gpu;
use neural_networks::gpu::arena::TrainingCache;
use neural_networks::gpu::hierarchical::Hierarchical;
use neural_networks::gpu::speech::cfg::SpeechCfg;
use neural_networks::gpu::speech::checkpoint::SpeechCheckpoint;
use neural_networks::gpu::speech::condition::WordConditions;
use neural_networks::gpu::speech::decoder::{SpeechDecoder, SpeechLoss};
use neural_networks::gpu::speech::flow::FlowDraws;
use neural_networks::gpu::speech::generate::Sampling;
use neural_networks::tokenizer_utf8::Utf8Tokenizer;

const ROOT: &str = "/run/media/erik/BTRFS/training_data/librispeech";
const SPLIT: &str = "train-clean-360";
/// Takes of a voice the decoder never hears in training.
const MY_VOICE: &str = "/run/media/erik/Data/training_data/voice/unschlagbar/2026-12-27_1340";
const BATCH: usize = 16;
/// Patches per training window: 8 s at 25 Hz.
const STEPS: usize = 200;
const LR: f32 = 3e-4;
const WARMUP: usize = 500;
const LOG_EVERY: usize = 100;
const VAL_EVERY: usize = 1000;
const SAVE_EVERY: usize = 2000;
const SAMPLE_VOICES: usize = 4;
/// Babble: prompt and continuation in patches.
const PROMPT: usize = 75;
const CONTINUE: usize = 200;
/// Longest utterance spoken from text, in patches (30 s).
const MAX_SPOKEN: usize = 750;

struct Args {
    mode: String,
    dir: String,
    speakers: usize,
    steps: usize,
    text: Option<String>,
}

impl Args {
    fn parse() -> Self {
        let usage = "speak data|train|sample <dir> [--speakers N] [--steps N] [--text <model>]";
        let mut it = std::env::args().skip(1);
        let mode = it.next().expect(usage);
        let dir = it.next().expect(usage);
        let mut a = Self {
            mode,
            dir,
            speakers: 24,
            steps: 20_000,
            text: None,
        };
        while let Some(flag) = it.next() {
            let value = it.next().expect(usage);
            match flag.as_str() {
                "--speakers" => a.speakers = value.parse().expect(usage),
                "--steps" => a.steps = value.parse().expect(usage),
                "--text" => a.text = Some(value),
                _ => panic!("{usage}"),
            }
        }
        a
    }
}

/// Mean and standard deviation of the patches each word takes, the silence
/// before it included, in seconds.
struct Pace(f32, f32);

impl Pace {
    fn of(words: &[usize]) -> Self {
        let mut counts = Vec::new();
        let mut run = 0;
        for (i, &w) in words.iter().enumerate() {
            run += 1;
            if words.get(i + 1) != Some(&w) {
                counts.push(run as f32 * 0.04);
                run = 0;
            }
        }
        counts.pop();
        let n = counts.len().max(1) as f32;
        let mean = counts.iter().sum::<f32>() / n;
        let var = counts.iter().map(|c| (c - mean).powi(2)).sum::<f32>() / n;
        Self(mean, var.sqrt())
    }
}

struct Experiment {
    gpu: Gpu,
    dec: SpeechDecoder,
    corpus: SpeakerCorpus,
    cache: TrainingCache,
    dir: String,
    step: u64,
}

impl Experiment {
    fn open(a: &Args) -> Self {
        let gpu = Gpu::new().unwrap();
        let t = Instant::now();
        let mut corpus = SpeakerCorpus::load(ROOT.as_ref(), SPLIT, a.speakers, 0).unwrap();
        println!("{} speakers, {:.1} h of training audio, loaded in {:.0?}", corpus.speakers.len(), corpus.hours(), t.elapsed());
        if let Some(model) = &a.text {
            let cache = format!("{}/conditions.bin", a.dir);
            if corpus.load_conditions(&cache).is_err() {
                let t = Instant::now();
                let mut text = Hierarchical::load_eval(&gpu, model, Utf8Tokenizer::new().w_token() as usize).unwrap();
                let missing = WordConditions::new(&gpu, &mut text).attach(&mut corpus);
                println!("conditions from {model} in {:.0?}; {missing} utterances split otherwise, left out", t.elapsed());
                corpus.save_conditions(&cache).unwrap();
            }
        }
        let path = format!("{}/decoder.spd", a.dir);
        let (dec, step) = match SpeechDecoder::load(&gpu, &path) {
            Ok((dec, ck)) => {
                let ids: Vec<&str> = corpus.speakers.iter().map(|s| s.id.as_str()).collect();
                assert_eq!(ck.voices, ids, "{path} was trained on other speakers");
                assert_eq!(dec.cfg.cond, corpus.cond, "{path} hears text differently");
                println!("resumed {path} at step {}", ck.step);
                (dec, ck.step)
            }
            Err(_) => (SpeechDecoder::new(&gpu, SpeechCfg::from_config(corpus.cond)), 0),
        };
        let cache = dec.training_cache(&gpu, BATCH, STEPS, SPEECH_FLOW_DRAWS, MAX_SPOKEN.max(PROMPT + CONTINUE));
        Self {
            gpu,
            dec,
            corpus,
            cache,
            dir: a.dir.clone(),
            step,
        }
    }

    fn lr(step: usize, total: usize) -> f32 {
        if step < WARMUP {
            return LR * (step + 1) as f32 / WARMUP as f32;
        }
        let p = (step - WARMUP) as f32 / (total - WARMUP).max(1) as f32;
        LR * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p.min(1.0)).cos()))
    }

    fn train(&mut self, total: usize) {
        let mut draws = FlowDraws::new(self.step + 1, SPEECH_FLOW_DRAWS, SPEECH_TIME_FEATS);
        let mut adam = AdamCfg::new(LR, 0.0);
        adam.t = self.step;
        let (mut sum, mut n, mut t_log) = (SpeechLoss::default(), 0, Instant::now());
        for step in self.step as usize + 1..=total {
            let batch = self.corpus.batch(BATCH, STEPS, REFERENCE, SPEECH_INPUT_NOISE);
            let l = self.dec.train(&self.gpu, &batch, &mut draws, &self.cache);
            (sum.flow, sum.done, n) = (sum.flow + l.flow, sum.done + l.done, n + 1);
            adam.t += 1;
            adam.lr = Self::lr(step, total);
            self.dec.step(&self.gpu, &adam);
            self.step = step as u64;
            if step % LOG_EVERY == 0 {
                println!(
                    "step {step:6} | flow {:.4} | done {:.4} | lr {:.1e} | {:.0} ms/step",
                    sum.flow / n as f32,
                    sum.done / n as f32,
                    adam.lr,
                    t_log.elapsed().as_secs_f32() * 1000.0 / n as f32
                );
                (sum, n, t_log) = (SpeechLoss::default(), 0, Instant::now());
            }
            if step % VAL_EVERY == 0 {
                let v = self.validate();
                println!("step {step:6} | val flow {:.4} | val done {:.4}", v.flow, v.done);
            }
            if step % SAVE_EVERY == 0 || step == total {
                self.save();
            }
        }
    }

    /// Held-out losses at fixed draws, comparable across checkpoints.
    fn validate(&mut self) -> SpeechLoss {
        let val = self.corpus.held_out_batch(STEPS, REFERENCE);
        let mut draws = FlowDraws::new(1, SPEECH_FLOW_DRAWS, SPEECH_TIME_FEATS);
        let (mut sum, mut n) = (SpeechLoss::default(), 0);
        for i in (0..val.batch).step_by(BATCH) {
            let j = (i + BATCH).min(val.batch);
            let l = self.dec.loss(&self.gpu, &val.slice(i, j), &mut draws, &self.cache);
            let w = (j - i) as f32;
            (sum.flow, sum.done, n) = (sum.flow + l.flow * w, sum.done + l.done * w, n + j - i);
        }
        let n = n.max(1) as f32;
        SpeechLoss {
            flow: sum.flow / n,
            done: sum.done / n,
        }
    }

    fn save(&mut self) {
        let ck = SpeechCheckpoint {
            step: self.step,
            stats: self.corpus.stats.clone(),
            voices: self.corpus.speakers.iter().map(|s| s.id.clone()).collect(),
        };
        self.dec.save(&self.gpu, &format!("{}/decoder.spd", self.dir), &ck).unwrap();
    }

    fn write(&self, resynth: &mut Resynth, name: &str, normalized: &[f32]) {
        let mut feats = normalized.to_vec();
        self.corpus.denormalize(&mut feats);
        let audio = resynth.samples(&feats);
        Clip::new(audio, resynth.sample_rate()).write(format!("{}/{name}.wav", self.dir)).unwrap();
    }

    /// The first `REFERENCE` patches of voice `v`'s reference clip.
    fn reference(&self, v: usize) -> Vec<f32> {
        let r = SpeakerCorpus::reference(&self.corpus.speakers[v], REFERENCE).expect("a reference clip");
        r.feats[..REFERENCE * SpeakerCorpus::PATCH].to_vec()
    }

    /// `REFERENCE` patches of the takes in `MY_VOICE`, joined, normalized
    /// like the corpus; `None` when they are missing or too short.
    fn my_voice(&self) -> Option<Vec<f32>> {
        let mut takes: Vec<_> = std::fs::read_dir(MY_VOICE).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        takes.sort();
        let mut samples = Vec::new();
        for t in takes.iter().filter(|t| t.extension().is_some_and(|e| e == "wav")) {
            samples.extend(Clip::read_at(t, AUDIO_SR).ok()?.samples);
            if samples.len() > 2 * REFERENCE * 4 * 160 {
                break;
            }
        }
        let mut feats = LogMel::new().utterance(&samples);
        let len = REFERENCE * SpeakerCorpus::PATCH;
        (feats.len() >= len).then(|| {
            feats.truncate(len);
            self.corpus.stats.apply(&mut feats);
            feats
        })
    }

    fn sample(&mut self) {
        if self.corpus.cond > 0 {
            self.sample_text();
        } else {
            self.sample_babble();
        }
    }

    fn sample_text(&mut self) {
        let mut resynth = Resynth::new();
        let mut draws = FlowDraws::new(7, 1, SPEECH_TIME_FEATS);
        let s = Sampling {
            ode_steps: SPEECH_ODE_STEPS,
            temperature: 1.0,
        };
        let mut texts = String::new();
        let mut scripts: Vec<(String, Vec<f32>, usize)> = Vec::new();
        for v in 0..SAMPLE_VOICES.min(self.corpus.speakers.len()) {
            let held: Vec<(String, String, Vec<f32>, Vec<f32>, Vec<usize>)> = self.corpus.speakers[v]
                .held_out
                .iter()
                .filter(|u| !u.cond.is_empty())
                .map(|u: &Spoken| (u.id.clone(), u.text.clone(), u.feats.clone(), u.cond.clone(), u.patch_words()))
                .collect();
            for (i, (id, text, feats, cond, real_words)) in held.into_iter().enumerate() {
                let name = format!("v{v}_{i}");
                self.write(&mut resynth, &format!("{name}_real"), &feats);
                let t = Instant::now();
                let max = (2 * real_words.len()).min(MAX_SPOKEN);
                let reference = self.reference(v);
                let spoken = self.dec.speak(&self.gpu, &reference, &cond, max, s, &mut draws, &self.cache);
                self.write(&mut resynth, &format!("{name}_spoken"), &spoken.patches);
                let (real, made) = (Pace::of(&real_words), Pace::of(&spoken.words));
                let line = format!(
                    "{name} {id}: real {:.1} s, spoken {:.1} s in {:.1?} | per word real {:.2}±{:.2} s, spoken {:.2}±{:.2} s | {text}\n",
                    real_words.len() as f32 * 0.04,
                    spoken.words.len() as f32 * 0.04,
                    t.elapsed(),
                    real.0,
                    real.1,
                    made.0,
                    made.1,
                );
                print!("{line}");
                texts.push_str(&line);
                if v == 0 && i == 0 {
                    scripts.push((name, cond, max));
                }
            }
        }
        let mine = self.my_voice();
        if mine.is_some() {
            self.write(&mut resynth, "my_voice_reference", mine.as_deref().unwrap());
        }
        for (name, cond, max) in scripts {
            for v in 1..SAMPLE_VOICES.min(self.corpus.speakers.len()) {
                let reference = self.reference(v);
                let spoken = self.dec.speak(&self.gpu, &reference, &cond, max, s, &mut draws, &self.cache);
                self.write(&mut resynth, &format!("{name}_as_v{v}"), &spoken.patches);
            }
            if let Some(mine) = &mine {
                let spoken = self.dec.speak(&self.gpu, mine, &cond, max, s, &mut draws, &self.cache);
                self.write(&mut resynth, &format!("{name}_as_my_voice"), &spoken.patches);
            }
        }
        std::fs::write(format!("{}/samples.txt", self.dir), texts).unwrap();
        println!("samples in {}", self.dir);
    }

    fn sample_babble(&mut self) {
        let mut resynth = Resynth::new();
        let mut draws = FlowDraws::new(7, 1, SPEECH_TIME_FEATS);
        let p = SpeakerCorpus::PATCH;
        for v in 0..SAMPLE_VOICES.min(self.corpus.speakers.len()) {
            let held: Vec<Vec<f32>> = self.corpus.speakers[v].held_out.iter().map(|u| u.feats.clone()).collect();
            let real = &held[0][..held[0].len().min((PROMPT + CONTINUE) * p)];
            self.write(&mut resynth, &format!("v{v}_real"), real);
            let source = held.last().unwrap();
            let prompt = &source[..source.len().min(PROMPT * p) / p * p];
            for temperature in [1.0, 0.7] {
                let s = Sampling {
                    ode_steps: SPEECH_ODE_STEPS,
                    temperature,
                };
                let reference = self.reference(v);
                let cont = self.dec.babble(&self.gpu, &reference, prompt, CONTINUE, s, &mut draws, &self.cache);
                let mut joined = prompt.to_vec();
                joined.extend_from_slice(&cont);
                self.write(&mut resynth, &format!("v{v}_prompted_t{temperature}"), &joined);
            }
        }
        println!("samples in {}", self.dir);
    }
}

fn main() {
    let a = Args::parse();
    std::fs::create_dir_all(&a.dir).unwrap();
    if a.mode == "data" {
        let t = Instant::now();
        let mut corpus = SpeakerCorpus::load(ROOT.as_ref(), SPLIT, a.speakers, 0).unwrap();
        println!("{} speakers, {:.1} h, loaded in {:.0?}", corpus.speakers.len(), corpus.hours(), t.elapsed());
        let b = corpus.batch(BATCH, STEPS, REFERENCE, SPEECH_INPUT_NOISE);
        let ends = b.done.iter().sum::<f32>() / b.done.len() as f32;
        println!("batch: {} windows, {:.3} of patches end a word", b.batch, ends);
        let u = &corpus.speakers[0].held_out[0];
        let pace = Pace::of(&u.patch_words());
        println!("{}: {} words, {:.2}±{:.2} s per word | {}", u.id, u.word_ends.len(), pace.0, pace.1, u.text);
        return;
    }
    let mut e = Experiment::open(&a);
    match a.mode.as_str() {
        "train" => {
            e.train(a.steps);
            e.sample();
        }
        "sample" => e.sample(),
        m => panic!("unknown mode {m}"),
    }
}
