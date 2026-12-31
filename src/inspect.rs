use std::{
    io::{BufRead, stdin},
    path::{Path, PathBuf},
};

use crate::{
    checkpoint::{self, BlockKind},
    sequential::{
        NnLayer, Sequential,
        layers::{
            causal_conv1d::CausalConv1dLayer, dropout::DropoutLayer, embedding::EmbeddingLayer,
            linear::LinearLayer, linear_nb::LinearNBLayer, lstm::LSTMLayer, rms_norm::RMSNorm,
            silu_dense::SiluDenseLayer, slstm::SLSTMLayer, soft_cap::SoftCapLayer, swiglu::SwiGluLayer,
        },
    },
};

/// Mode `i`: prints the structure of the model file at `path`, a v2
/// hierarchical checkpoint or a flat `Sequential` file.
pub struct Inspect {
    pub path: PathBuf,
}

impl Inspect {
    /// Reads a model name from stdin and looks it up, as given and then under
    /// `config::MODEL_DIR`; exits when neither is a file.
    pub fn ask() -> Self {
        println!("Model name:");
        let mut line = String::new();
        stdin().lock().read_line(&mut line).unwrap();
        let name = line.trim();
        let direct = Path::new(name);
        let in_models = Path::new(crate::config::MODEL_DIR).join(name);
        let path = if direct.is_file() {
            direct.to_path_buf()
        } else if in_models.is_file() {
            in_models
        } else {
            eprintln!(
                "No model named {name:?} found (tried {name:?} and \"{}/{name}\")",
                crate::config::MODEL_DIR
            );
            std::process::exit(2);
        };
        Self { path }
    }

    pub fn run(&self) {
        let path = self.path.to_string_lossy();
        let result = match checkpoint::ModelPath(&path).is_v2() {
            Ok(true) => self.print_v2(&path),
            Ok(false) => Sequential::load(&path).map(|model| {
                println!("\n{path}  (NNM1, flat)");
                model.print_structure();
            }),
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            eprintln!("{path}: {e}");
            std::process::exit(2);
        }
    }

    /// A v2 hierarchical checkpoint: config, counters, progress and blocks.
    fn print_v2(&self, path: &str) -> std::io::Result<()> {
        let mut r = checkpoint::Reader::open(path)?;
        let checkpoint::Header {
            cfg,
            layout,
            step,
            seen,
            progress,
        } = r.header.clone();
        let tensors = r.remaining();
        let mut params = 0usize;
        while r.remaining() > 0 {
            params += r.skip()?.iter().product::<usize>();
        }
        let optim = r.optim()?;

        println!("\n{path}  (v2, hierarchical)");
        println!(
            "vocab = {}, char hidden = {}, word hidden = {}, [W] = {}, logit cap = {}, step = {step}",
            cfg.vocab, cfg.hc, cfg.wh, cfg.w_token, cfg.cap,
        );
        println!("{tensors} tensors, {params} parameters");
        match optim {
            Some(o) => {
                let stepped: u64 = o.arenas.iter().map(|a| a.step_end).sum();
                println!(
                    "AdamW moments at t = {}: {:.0} MB",
                    o.t,
                    (2 * stepped) as f64 / 1e6
                );
            }
            None => println!("no AdamW moments"),
        }
        println!("\ntrained on:");
        print!("{}", seen.report());
        if !progress.entries.is_empty() {
            println!("\nprogress:");
            for (name, v) in &progress.entries {
                println!("  {name} = {v}");
            }
        }
        for (name, blocks) in [
            ("encoder", &layout.encoder),
            ("backbone", &layout.backbone),
            ("decoder", &layout.decoder),
        ] {
            println!("\n{name}: {} blocks", blocks.len());
            for (i, b) in blocks.iter().enumerate() {
                match b {
                    BlockKind::SLstm => println!("  [{i:>2}] sLSTM"),
                    BlockKind::MLstm { heads, dqk } => {
                        println!("  [{i:>2}] mLSTM  heads={heads} dqk={dqk}")
                    }
                    BlockKind::KronLstm { heads } => println!("  [{i:>2}] KronLSTM  heads={heads}"),
                }
            }
        }
        Ok(())
    }
}

impl Sequential {
    /// A flat `Sequential` file: sizes, then one line per layer.
    fn print_structure(&self) {
        println!(
            "  {} -> {}, {} layers",
            self.input_size,
            self.output_size,
            self.layers.len(),
        );
        for (i, layer) in self.layers.iter().enumerate() {
            let (name, settings) = layer.as_ref().describe();
            println!(
                "  [{i:>2}] {name:<14} {:>5} -> {:<5} {settings}",
                layer.input_size(),
                layer.output_size(),
            );
        }
    }
}

impl dyn NnLayer {
    /// The layer's display name and its settings beyond in/out size.
    fn describe(&self) -> (&'static str, String) {
        let any = self.as_any();
        if any.is::<EmbeddingLayer>() {
            ("Embedding", String::new())
        } else if any.is::<LinearLayer>() {
            ("Linear", String::new())
        } else if any.is::<LinearNBLayer>() {
            ("LinearNoBias", String::new())
        } else if any.is::<SiluDenseLayer>() {
            ("SiluDense", String::new())
        } else if any.is::<SwiGluLayer>() {
            ("SwiGLU", String::new())
        } else if any.is::<LSTMLayer>() {
            ("LSTM", String::new())
        } else if any.is::<SLSTMLayer>() {
            ("sLSTM", String::new())
        } else if any.is::<RMSNorm>() {
            ("RMSNorm", String::new())
        } else if let Some(l) = any.downcast_ref::<SoftCapLayer>() {
            ("SoftCap", format!("cap={}", l.cap))
        } else if let Some(l) = any.downcast_ref::<DropoutLayer>() {
            ("Dropout", format!("rate={}", l.rate))
        } else if let Some(l) = any.downcast_ref::<CausalConv1dLayer>() {
            ("CausalConv1d", format!("kernel={}", l.kernel_size))
        } else {
            ("Unknown", format!("tag={}", self.layer_tag()))
        }
    }
}
