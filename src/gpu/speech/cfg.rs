//! The speech decoder's shape, as configured and as checkpoints record it.

use crate::config::{
    AUDIO_FEATS, AUDIO_STACK, SPEECH_HEADS, SPEECH_HEAD_LAYERS, SPEECH_HEAD_UP, SPEECH_HEAD_WIDTH, SPEECH_HIDDEN,
    SPEECH_STACK, SPEECH_TIME_FEATS, SPEECH_REFERENCE_STEPS, SPEECH_VOICE_BLOCKS,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechCfg {
    /// Values per patch: `AUDIO_STACK` frames of `AUDIO_FEATS`.
    pub patch: usize,
    pub hidden: usize,
    pub heads: usize,
    pub blocks: usize,
    /// Bit `i` set: block `i` is an sLSTM, else an mLSTM.
    pub slstm: usize,
    /// Blocks of the voice encoder.
    pub voice_blocks: usize,
    pub head_width: usize,
    pub head_up: usize,
    pub head_layers: usize,
    pub time_feats: usize,
    /// Width of each of a word's two conditions (the text model's `hc`); 0
    /// for a decoder that hears no text.
    pub cond: usize,
}

impl SpeechCfg {
    pub fn from_config(cond: usize) -> Self {
        let slstm = SPEECH_STACK
            .bytes()
            .enumerate()
            .map(|(i, c)| match c {
                b's' => 1 << i,
                b'm' => 0,
                _ => panic!("SPEECH_STACK: '{}' is neither s nor m", c as char),
            })
            .sum();
        Self {
            patch: AUDIO_STACK * AUDIO_FEATS,
            hidden: SPEECH_HIDDEN,
            heads: SPEECH_HEADS,
            blocks: SPEECH_STACK.len(),
            slstm,
            voice_blocks: SPEECH_VOICE_BLOCKS,
            head_width: SPEECH_HEAD_WIDTH,
            head_up: SPEECH_HEAD_UP,
            head_layers: SPEECH_HEAD_LAYERS,
            time_feats: SPEECH_TIME_FEATS,
            cond,
        }
    }

    pub fn fields(&self) -> [usize; 11] {
        [
            self.patch,
            self.hidden,
            self.heads,
            self.blocks,
            self.slstm,
            self.voice_blocks,
            self.head_width,
            self.head_up,
            self.head_layers,
            self.time_feats,
            self.cond,
        ]
    }

    pub fn from_fields(f: [usize; 11]) -> Self {
        let [patch, hidden, heads, blocks, slstm, voice_blocks, head_width, head_up, head_layers, time_feats, cond] = f;
        Self {
            patch,
            hidden,
            heads,
            blocks,
            slstm,
            voice_blocks,
            head_width,
            head_up,
            head_layers,
            time_feats,
            cond,
        }
    }

    /// Patches of a reference clip.
    pub fn reference_steps(&self) -> usize {
        SPEECH_REFERENCE_STEPS
    }

    pub fn dqk(&self) -> usize {
        self.hidden / self.heads
    }
}
