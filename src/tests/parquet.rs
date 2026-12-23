use super::chunk::ByteArrays;
use super::meta::{Leaf, SchemaElement};
use super::rle::RleDecoder;
use super::snappy::Snappy;

/// Snappy round-trip against literals and back-references, including the
/// overlapping-copy case that encodes runs.
#[test]
fn snappy_decodes_literals_and_copies() {
    // "abcabcabc": literal "abc" then a copy of length 6 at offset 3.
    let mut src = Vec::new();
    src.push(9); // uncompressed length varint
    src.push((3 - 1) << 2); // literal, len 3
    src.extend_from_slice(b"abc");
    // copy1: len 6 -> (6-4)=2 in bits 2..5, offset 3
    src.push(0x01 | (2 << 2) | ((3 >> 8) << 5) as u8);
    src.push(3);
    assert_eq!(Snappy::decompress(&src).unwrap(), b"abcabcabc");
}

/// Bit-packed RLE runs must unpack LSB-first across byte boundaries.
#[test]
fn rle_decodes_bit_packed_run() {
    // One group of 8 three-bit values 0..7 => 24 bits.
    let vals: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let mut packed = [0u8; 3];
    for (i, v) in vals.iter().enumerate() {
        let bit = i * 3;
        let x = (*v as u32) << (bit % 8);
        packed[bit / 8] |= x as u8;
        if bit % 8 > 5 {
            packed[bit / 8 + 1] |= (x >> 8) as u8;
        }
    }
    let mut buf = vec![(1 << 1) | 1]; // 1 group, bit-packed
    buf.extend_from_slice(&packed);
    let mut dec = RleDecoder::new(&buf, 3);
    for want in vals {
        assert_eq!(dec.next().unwrap(), Some(want));
    }
}

/// An RLE run repeats one value `count` times.
#[test]
fn rle_decodes_repeated_run() {
    let buf = vec![5 << 1, 1]; // 5 repeats of the value 1, one byte wide
    let mut dec = RleDecoder::new(&buf, 1);
    for _ in 0..5 {
        assert_eq!(dec.next().unwrap(), Some(1));
    }
}

fn el(name: &str, ty: Option<i64>, repetition: i64, num_children: i64) -> SchemaElement {
    SchemaElement {
        name: name.to_string(),
        ty,
        repetition,
        num_children,
    }
}

/// The schema of a chat corpus: `messages: list<struct<role, content>>`
/// beside a flat `source`. Repetition 0 = REQUIRED, 1 = OPTIONAL,
/// 2 = REPEATED; type 6 = BYTE_ARRAY.
#[test]
fn schema_leaves_computes_paths_and_levels() {
    let schema = vec![
        el("root", None, 0, 2),
        el("messages", None, 1, 1),
        el("list", None, 2, 1),
        el("element", None, 0, 2),
        el("role", Some(6), 1, 0),
        el("content", Some(6), 1, 0),
        el("source", Some(6), 1, 0),
    ];
    let leaves = Leaf::collect(&schema);
    let paths: Vec<&str> = leaves.iter().map(|l| l.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "messages.list.element.role",
            "messages.list.element.content",
            "source"
        ],
        "the root's own name must not appear in a path"
    );
    assert_eq!((leaves[0].max_def, leaves[0].max_rep), (3, 1));
    assert_eq!((leaves[1].max_def, leaves[1].max_rep), (3, 1));
    // A flat optional column: present at def 1, never repeats.
    assert_eq!((leaves[2].max_def, leaves[2].max_rep), (1, 0));
    assert_eq!(leaves[0].name(), "role");
}

#[test]
fn level_width_is_the_bits_the_max_level_needs() {
    assert_eq!(RleDecoder::level_width(0), 0);
    assert_eq!(RleDecoder::level_width(1), 1);
    assert_eq!(RleDecoder::level_width(2), 2);
    assert_eq!(RleDecoder::level_width(3), 2);
    assert_eq!(RleDecoder::level_width(4), 3);
}

#[test]
fn plain_page_limit_is_relative_to_what_is_already_decoded() {
    let page = |vals: &[&str]| {
        let mut d = Vec::new();
        for s in vals {
            d.extend_from_slice(&(s.len() as u32).to_le_bytes());
            d.extend_from_slice(s.as_bytes());
        }
        d
    };
    let mut out = Vec::new();
    ByteArrays(&mut out).plain(&page(&["a", "b"]), 2).unwrap();
    ByteArrays(&mut out)
        .plain(&page(&["c", "d", "e"]), 3)
        .unwrap();
    assert_eq!(
        out,
        vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"d".to_vec(),
            b"e".to_vec()
        ],
        "a page after the first must not be truncated"
    );
}

#[test]
fn plain_byte_arrays_round_trip() {
    let mut data = Vec::new();
    for s in ["hello", "", "world!"] {
        data.extend_from_slice(&(s.len() as u32).to_le_bytes());
        data.extend_from_slice(s.as_bytes());
    }
    let mut out = Vec::new();
    ByteArrays(&mut out).plain(&data, 3).unwrap();
    assert_eq!(
        out,
        vec![b"hello".to_vec(), b"".to_vec(), b"world!".to_vec()]
    );
}
