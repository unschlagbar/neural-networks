use super::super::SequentialBuilder;
use super::*;
use std::io::Cursor;
use crate::data::bytes::WriteLe;

/// Weights survive a round trip: a re-save of the reloaded model is the same bytes.
#[test]
fn container_roundtrips() {
    let model = SequentialBuilder::new(8)
        .embedding(16)
        .rms_norm()
        .silu_dense(12)
        .swiglu(9)
        .slstm(10)
        .lstm(6)
        .causal_conv1d(3)
        .soft_cap(30.0)
        .linear(4)
        .linear_no_bias(3)
        .build();
    let mut bytes = Vec::new();
    model.write_to(&mut bytes).unwrap();
    let back = Sequential::read_from(&mut Cursor::new(bytes.as_slice())).unwrap();
    let mut again = Vec::new();
    back.write_to(&mut again).unwrap();
    assert_eq!(bytes, again);
}

#[test]
fn hierarchical_kind_is_refused() {
    let mut bytes = Vec::new();
    bytes.write_u32(MAGIC).unwrap();
    bytes.write_u8(VERSION).unwrap();
    bytes.write_u8(KIND_HIERARCHICAL).unwrap();
    assert!(Sequential::read_from(&mut Cursor::new(bytes.as_slice())).is_err());
}
