//! Cut the AdamW moments off checkpoints, keeping only the parameters:
//! `cargo run --release --no-default-features --example strip_moments -- <file>...`

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: strip_moments <checkpoint>...");
        std::process::exit(2);
    }
    let mut failed = false;
    for p in &paths {
        match neural_networks::checkpoint::ModelPath(p).strip_optim() {
            Ok(0) => println!("{p}: no moments"),
            Ok(n) => println!("{p}: removed {:.0} MB", n as f64 / 1e6),
            Err(e) => {
                eprintln!("{p}: {e}");
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}
