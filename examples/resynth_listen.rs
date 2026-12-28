//! Writes a recording and its resynthesis from the encoder's features
//! (`audio::resynth`) side by side: the ceiling of what a generated feature
//! sequence can sound like through the same path.

use neural_networks::audio::frontend::LogMel;
use neural_networks::audio::io::Clip;
use neural_networks::audio::resynth::Resynth;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_dir = &args[0];
    std::fs::create_dir_all(out_dir).unwrap();
    let mut resynth = Resynth::new();
    for (i, input) in args[1..].iter().enumerate() {
        let clip = Clip::read_at(input, resynth.sample_rate()).unwrap();
        let feats = LogMel::new().utterance(&clip.samples);
        let t = std::time::Instant::now();
        let audio = resynth.samples(&feats);
        println!("{input}: {:.1} s resynthesized in {:.1?}", clip.seconds(), t.elapsed());
        clip.write(format!("{out_dir}/{i}_original.wav")).unwrap();
        Clip::new(audio, resynth.sample_rate()).write(format!("{out_dir}/{i}_resynth.wav")).unwrap();
    }
}
