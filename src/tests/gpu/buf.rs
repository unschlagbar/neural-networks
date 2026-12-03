use super::*;

/// The whole point: asking for the same shape twice must not reallocate, and
/// the device pointer must not move.
#[test]
fn same_shape_reuses_the_allocation() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use cudarc::driver::DevicePtr;
    let mut buf = Buf::new();
    let addr = |b: &mut Buf, dims: &[usize]| {
        let t = b.get(&gpu, dims);
        let (p, _sync) = t.buf.device_ptr(&gpu.stream);
        p
    };

    let p1 = addr(&mut buf, &[4, 8]);
    let p2 = addr(&mut buf, &[4, 8]);
    assert_eq!(p1, p2, "same shape must reuse the same device allocation");

    // A different shape must reallocate (the old buffer is the wrong size)...
    addr(&mut buf, &[4, 9]);
    let p4 = addr(&mut buf, &[4, 8]);
    let p5 = addr(&mut buf, &[4, 8]);
    assert_eq!(p4, p5, "shape is steady again, so the address must be too");
}

/// `get` preserves contents on reuse (callers overwrite); `get_zeroed` clears.
#[test]
fn get_keeps_contents_and_get_zeroed_clears() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let mut buf = Buf::new();

    let t = buf.get_zeroed(&gpu, &[2, 3]);
    let src = GTensor::from_host(&gpu, &crate::tensor::Tensor::new(&[2, 3], vec![1.0; 6]));
    gpu.stream.memcpy_dtod(&src.buf, &mut t.buf).unwrap();
    assert_eq!(buf.expect("filled").to_host(&gpu).data, vec![1.0; 6]);

    // Same shape via `get`: the allocation is reused, so the data survives.
    assert_eq!(buf.get(&gpu, &[2, 3]).to_host(&gpu).data, vec![1.0; 6]);
    // `get_zeroed` memsets it in place.
    assert_eq!(
        buf.get_zeroed(&gpu, &[2, 3]).to_host(&gpu).data,
        vec![0.0; 6]
    );
}
