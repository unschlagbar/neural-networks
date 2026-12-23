//! SFT examples with the user's turn heard instead of read.

use super::batch::Batch;
use super::corpus::Corpus;
use super::prepared::Prepared;
use super::scores::CtcScore;
use crate::audio::augment::AugmentCfg;
use crate::audio::segments::Bce;
use crate::config::{
    AUDIO_SR, BOUNDARY_POS_WEIGHT, CTC_WEIGHT, SFT_AUDIO_DISTILL, SFT_AUDIO_LR, SFT_AUDIO_START,
    SFT_SPEECH_DIRS,
};
use crate::cpu::optim::AdamCfg;
use crate::gpu::arena::TrainingCache;
use crate::gpu::audio::{AudioCheckpoint, AudioEncoder};
use crate::gpu::hierarchical::{Given, Hierarchical, Window as TextWindow};
use crate::gpu::{GTensor, Gpu};
use crate::tensor::Tensor;
use crate::tokenizer_utf8::Utf8Tokenizer;
use std::collections::HashMap;
use std::range::Range;

/// The heard user turns of audio SFT (mode `hqg`): each spoken turn of an
/// example runs through the encoder as its own utterance, half of them pooled
/// as the boundary head cuts them; the backbone reads those words from the
/// audio and trains on the reply after them, at `SFT_AUDIO_DISTILL` towards
/// what it predicts after reading the same words. The encoder steps after
/// every heard example, CTC and boundary heads alongside.
pub struct SftAudio {
    enc: AudioEncoder,
    ck: AudioCheckpoint,
    corpus: Corpus,
    by_id: HashMap<String, usize>,
    cache: Option<TrainingCache>,
    /// Heard turns per example `cache` holds.
    reserved: usize,
    bce: Bce,
    adam: AdamCfg,
    save_path: String,
    loss: f32,
    read_loss: f32,
    examples: usize,
    unmatched: usize,
    head_cut: (usize, usize),
    ctc: CtcScore,
}

impl SftAudio {
    /// The encoder at `<model>.ae2`, or a fresh copy of `SFT_AUDIO_START`
    /// saved there, and the takes of `SFT_SPEECH_DIRS`; `None` (with a note)
    /// when there is no encoder or no take.
    pub fn open(gpu: &Gpu, model_path: &str, model_hc: usize) -> Option<Self> {
        let save_path = format!("{model_path}.ae2");
        let from = if std::path::Path::new(&save_path).is_file() {
            save_path.clone()
        } else {
            SFT_AUDIO_START.to_string()
        };
        let (enc, ck) = match AudioEncoder::load(gpu, &from) {
            Ok(v) => v,
            Err(e) => {
                println!("heard turns off: no encoder at {from} ({e})");
                return None;
            }
        };
        if enc.cfg.out != model_hc {
            println!("heard turns off: {from} was trained against another text model width");
            return None;
        }
        let mut corpus = Corpus::takes(&Utf8Tokenizer::new(), enc.cfg.stride, SFT_SPEECH_DIRS);
        corpus.stats = ck.stats.clone();
        if corpus.items.is_empty() {
            println!("heard turns off: no aligned take in {SFT_SPEECH_DIRS:?}");
            return None;
        }
        let by_id = corpus
            .items
            .iter()
            .map(|p| (p.id.split_once('/').map_or(p.id.as_str(), |(_, id)| id).to_string(), p.index))
            .collect();
        println!(
            "heard turns: {} takes ({:.0} h), encoder {from} (step {})",
            corpus.items.len(),
            corpus.items.iter().map(|p| p.seconds()).sum::<f64>() / 3600.0,
            ck.step
        );
        Some(Self {
            enc,
            ck,
            corpus,
            by_id,
            cache: None,
            reserved: 0,
            bce: Bce {
                pos_weight: BOUNDARY_POS_WEIGHT,
            },
            adam: AdamCfg::new(SFT_AUDIO_LR, 0.0),
            save_path,
            loss: 0.0,
            read_loss: 0.0,
            examples: 0,
            unmatched: 0,
            head_cut: (0, 0),
            ctc: CtcScore::default(),
        })
    }

    /// The words take `id` is heard as, in the written spelling: what the
    /// SFT loader writes in place of the turn.
    pub fn heard_tokens(&self, id: &str) -> Option<Vec<u16>> {
        let p = &self.corpus.items[*self.by_id.get(id)?];
        Some(p.tokens.iter().map(|&t| t as u16).collect())
    }

    /// Sizes the encoder's scratch for examples of at most `turns` heard turns.
    pub fn reserve(&mut self, gpu: &Gpu, turns: usize) {
        let c = self.enc.cfg;
        let t_out = AugmentCfg::speech(AUDIO_SR).slowed(self.corpus.items.iter().map(|p| p.t_in / c.stride).max().unwrap_or(1));
        let words = self.corpus.items.iter().map(|p| p.segments.len()).max().unwrap_or(1);
        self.cache = Some(self.enc.training_cache(gpu, t_out * turns.max(1), t_out, words));
        self.reserved = turns.max(1);
    }

    /// One SFT example with its `heard` turns heard, into `model`'s
    /// accumulating step, and a step of the encoder. The returned loss is the
    /// reply's CE, as `forward_backward_masked` returns it.
    pub fn example(
        &mut self,
        gpu: &Gpu,
        model: &mut Hierarchical,
        tokens: &[usize],
        words: &[Range<usize>],
        word_loss: &[bool],
        heard: &[(String, Range<usize>)],
    ) -> f32 {
        if heard.len() > self.reserved {
            self.reserve(gpu, heard.len());
        }
        let items: Vec<&Prepared> = heard.iter().map(|(id, _)| &self.corpus.items[self.by_id[id]]).collect();
        let mut at = Vec::new();
        for (p, (_, r)) in items.iter().zip(heard) {
            let Some(w) = words.iter().position(|w| w.start == r.start) else {
                at.clear();
                break;
            };
            let fits = p.words.iter().enumerate().all(|(j, pw)| words.get(w + j).is_some_and(|x| x.start == r.start + pw.start));
            if !fits {
                at.clear();
                break;
            }
            at.extend(w..w + p.words.len());
        }
        if at.is_empty() {
            self.unmatched += 1;
            return model.train_window(gpu, TextWindow::new(tokens, words).mask(Some(word_loss)));
        }
        let cache = self.cache.as_ref().expect("reserved");
        let c = self.enc.cfg;
        let hc = c.out;
        let batch = Batch::new(items, &self.corpus.stats, self.corpus.augment.as_ref());
        let mut cut = 0;
        let (out, ctc_logits) = self.enc.forward_aligned(gpu, &batch.feats, batch.rows(), batch.t_in, cache, |_, boundary, t_out| {
            let (pooled, n) = batch.head_cut_segments(boundary, t_out, c);
            cut = n;
            pooled
        });
        self.head_cut.0 += cut;
        self.head_cut.1 += batch.items.len();
        let logits = out.boundary.to_host(gpu).data;
        let (_, d_logits) = self.bce.loss_and_grad(&logits, &batch.targets(out.t_out, c.stride, c.delay));
        let (ctc, d_ctc) = batch.ctc(&ctc_logits, out.t_out, c);
        let embeds = out.embeddings.as_ref().expect("every turn has words").to_host(gpu).data;

        // The last word is only decoded: it has no backbone row.
        let dw = words.len() - 1;
        let (rows, from): (Vec<usize>, Vec<usize>) = at.iter().enumerate().map(|(e, &w)| (w, e)).filter(|&(w, _)| w < dw).unzip();
        let given: Vec<f32> = from.iter().flat_map(|&e| embeds[e * hc..(e + 1) * hc].iter().copied()).collect();
        let given = GTensor::from_host(gpu, &Tensor::new(&[rows.len(), hc], given));
        let mut d = GTensor::zeros(gpu, &[rows.len(), hc]);

        if SFT_AUDIO_DISTILL > 0.0 {
            model.record_distill();
        }
        model.eval_window(gpu, TextWindow::new(tokens, words).mask(Some(word_loss)));
        self.read_loss += model.last_word_loss();
        if SFT_AUDIO_DISTILL > 0.0 {
            let targets = model.take_distill();
            model.apply_distill(targets, SFT_AUDIO_DISTILL);
        }
        let loss = model.train_window(
            gpu,
            TextWindow::new(tokens, words)
                .mask(Some(word_loss))
                .given(Given::Rows {
                    embeds: &given,
                    rows: &rows,
                    d: Some(&mut d),
                }),
        );
        model.end_distill();
        self.loss += model.last_word_loss();
        self.examples += 1;
        self.ctc.merge(&ctc);

        let d = d.to_host(gpu).data;
        let mut d_e = vec![0.0; embeds.len()];
        for (i, &e) in from.iter().enumerate() {
            d_e[e * hc..(e + 1) * hc].copy_from_slice(&d[i * hc..(i + 1) * hc]);
        }
        let cols = c.delay + 1;
        self.enc.backward(
            gpu,
            &GTensor::from_host(gpu, &Tensor::new(&[logits.len() / cols, cols], d_logits)),
            Some(&GTensor::from_host(gpu, &Tensor::new(&[embeds.len() / hc, hc], d_e))),
            Some((
                &GTensor::from_host(gpu, &Tensor::new(&[ctc_logits.len() / c.ctc, c.ctc], d_ctc)),
                CTC_WEIGHT,
            )),
            cache,
        );
        self.adam.t += 1;
        self.enc.step(gpu, &self.adam);
        self.ck.step += 1;
        self.ck.seconds += batch.seconds();
        loss
    }

    /// The heard examples since the last report: the reply's loss after
    /// hearing against after reading the same words, and the character head's
    /// error rate; `None` when there were none.
    pub fn report(&mut self) -> Option<String> {
        if self.examples == 0 {
            return None;
        }
        let n = self.examples as f32;
        let line = format!(
            "  heard {} | reply loss heard {:.3} read {:.3} | CER {} | head cut {}/{} | unmatched {}",
            self.examples,
            self.loss / n,
            self.read_loss / n,
            self.ctc.summary(),
            self.head_cut.0,
            self.head_cut.1,
            self.unmatched,
        );
        (self.loss, self.read_loss, self.examples, self.unmatched) = (0.0, 0.0, 0, 0);
        self.head_cut = (0, 0);
        self.ctc = CtcScore::default();
        Some(line)
    }

    pub fn save(&mut self, gpu: &Gpu) {
        if let Err(e) = self.enc.save(gpu, &self.save_path, &self.ck) {
            eprintln!("saving {} failed: {e}", self.save_path);
        }
    }
}
