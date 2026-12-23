use super::*;
use super::file::CHUNK;

fn cfg() -> ModelCfg {
    ModelCfg {
        vocab: 9,
        hc: 16,
        wh: 24,
        enc_blocks: 1,
        bb_blocks: 2,
        dec_blocks: 1,
        heads: 2,
        dqk: 8,
        w_token: 8,
        cap: 30.0,
    }
}

/// Header and tensors come back bit-exact, NaN payloads and signed zeros included.
#[test]
fn round_trip_is_bit_exact() {
    let path = std::env::temp_dir().join("checkpoint_v2_round_trip");
    let path = path.to_str().unwrap();
    let mut seen = Seen::default();
    seen.add_pretrain(123, 45);
    seen.add_sft(10, 4, 6, 2);
    let mut layout = Layout::standard(&cfg());
    layout.backbone[1] = BlockKind::SLstm;
    let header = Header {
        cfg: cfg(),
        layout,
        step: 77,
        seen,
        progress: Progress {
            entries: vec![
                (
                    "pretrain.corpus".into(),
                    Value::Str("/data/my corpus".into()),
                ),
                ("pretrain.done".into(), Value::U64(9_478)),
                ("sft.seed".into(), Value::U64(0xDEAD_BEEF_1234_5678)),
            ],
        },
    };
    let a: Vec<f32> = (0..CHUNK + 5).map(|i| (i as f32).sin()).collect();
    let b = vec![-0.0, f32::from_bits(0x7fc0_1234), f32::MIN_POSITIVE / 2.0];

    let mut w = Writer::create(path, &header, 2).unwrap();
    w.tensor(&[CHUNK + 5], &a).unwrap();
    w.tensor(&[1, 3], &b).unwrap();
    w.finish().unwrap();

    assert!(ModelPath(path).is_v2().unwrap());
    let mut r = Reader::open(path).unwrap();
    assert_eq!(r.header, header);
    assert_eq!(r.remaining(), 2);
    let mut buf = Vec::new();
    r.next_into(&[CHUNK + 5], &mut buf).unwrap();
    assert!(buf.iter().zip(&a).all(|(x, y)| x.to_bits() == y.to_bits()));
    let t = r.next_tensor().unwrap();
    assert_eq!(t.dims(), &[1, 3]);
    assert!(
        t.data
            .iter()
            .zip(&b)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    r.finish().unwrap();
    let _ = std::fs::remove_file(path);
}

/// The optimizer trailer round-trips, parameter-only readers pass over it, and
/// stripping it leaves a file without one.
#[test]
fn optim_trailer_is_optional_and_strippable() {
    let path = std::env::temp_dir().join("checkpoint_v2_optim_trailer");
    let path = path.to_str().unwrap();
    let header = Header {
        cfg: cfg(),
        layout: Layout::standard(&cfg()),
        step: 3,
        seen: Seen::default(),
        progress: Progress::default(),
    };
    let a = [1.0, 2.0, 3.0];
    let optim = OptimHeader {
        t: 41,
        arenas: vec![
            ArenaExtent {
                decay_end: 2,
                step_end: 3,
            },
            ArenaExtent {
                decay_end: 0,
                step_end: 0,
            },
        ],
    };
    let mut w = Writer::create(path, &header, 1).unwrap();
    w.tensor(&[3], &a).unwrap();
    w.optim(&optim).unwrap().write_all(&[7, 8, 9]).unwrap();
    w.finish().unwrap();
    let plain_len = {
        let mut w = Writer::create(&format!("{path}.plain"), &header, 1).unwrap();
        w.tensor(&[3], &a).unwrap();
        w.finish().unwrap();
        std::fs::metadata(format!("{path}.plain")).unwrap().len()
    };

    let mut r = Reader::open(path).unwrap();
    r.next_tensor().unwrap();
    r.finish().unwrap();

    let mut r = Reader::open(path).unwrap();
    r.skip_rest().unwrap();
    assert_eq!(r.optim().unwrap(), Some(optim));
    let mut bytes = Vec::new();
    r.raw().read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, [7, 8, 9]);

    assert!(ModelPath(path).strip_optim().unwrap() > 0);
    assert_eq!(std::fs::metadata(path).unwrap().len(), plain_len);
    let mut r = Reader::open(path).unwrap();
    r.skip_rest().unwrap();
    assert_eq!(r.optim().unwrap(), None);
    assert_eq!(ModelPath(path).strip_optim().unwrap(), 0);
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(format!("{path}.plain"));
}

/// A layout that disagrees with its config, or a tag this build does not know,
/// is refused in the header rather than surfacing as a tensor-shape error.
#[test]
fn bad_layouts_are_refused() {
    let c = cfg();
    let mut layout = Layout::standard(&c);
    assert!(layout.check(&c).is_ok());
    layout.backbone[0] = BlockKind::MLstm { heads: 4, dqk: 6 };
    assert!(layout.check(&c).is_err());
    layout.backbone.pop();
    assert!(layout.check(&c).is_err());

    let mut bytes = Vec::new();
    bytes.extend([7u8, 0]);
    assert!(BlockKind::read(&mut bytes.as_slice()).is_err());
    bytes.clear();
    BlockKind::MLstm { heads: 3, dqk: 5 }
        .write(&mut bytes)
        .unwrap();
    assert_eq!(
        BlockKind::read(&mut bytes.as_slice()).unwrap(),
        BlockKind::MLstm { heads: 3, dqk: 5 }
    );
}

#[test]
fn shape_mismatch_and_short_files_are_errors() {
    let path = std::env::temp_dir().join("checkpoint_v2_mismatch");
    let path = path.to_str().unwrap();
    let header = Header {
        cfg: cfg(),
        layout: Layout::standard(&cfg()),
        step: 0,
        seen: Seen::default(),
        progress: Progress::default(),
    };
    let mut w = Writer::create(path, &header, 2).unwrap();
    w.tensor(&[2, 3], &[0.0; 6]).unwrap();
    assert!(
        w.finish().is_err(),
        "a missing declared tensor must fail the save"
    );

    let mut w = Writer::create(path, &header, 1).unwrap();
    w.tensor(&[2, 3], &[0.0; 6]).unwrap();
    w.finish().unwrap();
    let mut r = Reader::open(path).unwrap();
    assert!(r.next_into(&[3, 2], &mut Vec::new()).is_err());
    let r = Reader::open(path).unwrap();
    assert!(r.finish().is_err(), "unread tensors must be reported");
    let _ = std::fs::remove_file(path);
}

/// Compact magnitudes stay three digits wide and never keep a dead `.0`.
#[test]
fn compact_magnitudes() {
    assert_eq!(Compact(0).to_string(), "0");
    assert_eq!(Compact(999).to_string(), "999");
    assert_eq!(Compact(1_000).to_string(), "1k");
    assert_eq!(Compact(12_500).to_string(), "12.5k");
    // Rounding at a unit boundary steps up rather than printing "1000k".
    assert_eq!(Compact(999_999).to_string(), "1m");
    assert_eq!(Compact(999_499).to_string(), "999k");
    assert_eq!(Compact(1_000_000).to_string(), "1m");
    assert_eq!(Compact(12_500_000).to_string(), "12.5m");
    assert_eq!(Compact(125_000_000).to_string(), "125m");
    assert_eq!(Compact(1_250_000_000).to_string(), "1.25b");
    assert_eq!(Compact(3_000_000_000_000).to_string(), "3t");
}

/// The save line names both phases only once the model has SFT data.
#[test]
fn save_line_shows_sft_only_when_present() {
    let mut seen = Seen::default();
    seen.add_pretrain(12_500_000, 3_400_000);
    assert_eq!(seen.save_line(), "pretrain 12.5m chars / 3.4m words");

    seen.add_sft(2_000_000, 500_000, 750_000, 200_000);
    assert_eq!(
        seen.save_line(),
        "pretrain 12.5m chars / 3.4m words | sft 2m chars / 500k words (resp 750k / 200k)"
    );
}

/// A snapshot written by the background saver is byte for byte what the
/// synchronous `Writer` produces.
#[test]
fn async_snapshot_matches_writer() {
    let dir = std::env::temp_dir();
    let sync_path = dir.join("checkpoint_v2_sync");
    let async_path = dir.join("checkpoint_v2_async");
    let (sync_path, async_path) = (sync_path.to_str().unwrap(), async_path.to_str().unwrap());
    let header = Header {
        cfg: cfg(),
        layout: Layout::standard(&cfg()),
        step: 9,
        seen: Seen::default(),
        progress: Progress::default(),
    };
    let tensors = vec![(vec![2, 2], vec![1.0, -2.0, 3.5, 0.0]), (vec![3], vec![4.0, 5.0, 6.0])];
    let optim = OptimHeader {
        t: 5,
        arenas: vec![ArenaExtent {
            decay_end: 1,
            step_end: 2,
        }],
    };
    let moments = vec![1u8, 2, 3, 4];

    let mut w = Writer::create(sync_path, &header, tensors.len()).unwrap();
    for (dims, data) in &tensors {
        w.tensor(dims, data).unwrap();
    }
    w.optim(&optim).unwrap().write_all(&moments).unwrap();
    w.finish().unwrap();

    let snap = Snapshot {
        header,
        tensors,
        optim: Some((optim, moments)),
    };
    let mut saver = AsyncSaver::default();
    saver.save(snap, async_path, Vec::new());
    assert!(saver.wait());

    assert_eq!(std::fs::read(sync_path).unwrap(), std::fs::read(async_path).unwrap());
    let _ = std::fs::remove_file(sync_path);
    let _ = std::fs::remove_file(async_path);
}
