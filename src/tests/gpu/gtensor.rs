use super::*;

#[test]
fn host_device_roundtrip() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let t = Tensor::random(&[7, 13], 1.0);
    let d = GTensor::from_host(&gpu, &t);
    let back = d.to_host(&gpu);
    assert_eq!(t, back, "round-trip through device memory changed the data");
}
