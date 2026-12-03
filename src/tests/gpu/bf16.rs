use super::*;
use crate::tensor::Tensor;

/// A bf16 round-trip must preserve value to bf16's ~3 decimal digits, and must
/// be unbiased — the mean error over many values has to sit near zero, which is
/// what distinguishes round-to-nearest-even from truncation. Truncation would
/// pull every magnitude toward zero and show up here as a one-sided mean.
#[test]
fn bf16_roundtrip_is_close_and_unbiased() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gpu.kernels.has_bf16 {
        eprintln!("skipping: bf16 kernels unavailable");
        return;
    }
    let t = Tensor::random(&[64, 64], 3.0);
    let d = GTensor::from_host(&gpu, &t);
    let mut b = GTensor::uninit(&gpu, &[64, 64]);
    b.store(&gpu, &d);
    let mut back = GTensor::uninit(&gpu, &[64, 64]);
    b.load(&gpu, &mut back);
    let got = back.to_host(&gpu);

    let mut worst = 0.0;
    let mut signed = 0.0;
    for (a, g) in t.data.iter().zip(got.data.iter()) {
        let rel = (a - g).abs() / a.abs().max(1e-6);
        worst = f32::max(worst, rel);
        signed += a - g;
    }
    assert!(
        worst < 3.91e-3,
        "bf16 round-trip relative error {worst} too large"
    );
    let mean_bias = signed / t.data.len() as f32;
    assert!(
        mean_bias.abs() < 1e-3,
        "bf16 rounding is biased ({mean_bias}); expected round-to-nearest-even"
    );
}

/// The vectorized cast handles 4 elements per thread and leaves `n % 4` to a
/// scalar tail. `bf16_roundtrip_is_close_and_unbiased` uses 4096 elements — a
/// multiple of 4 — so it never exercises that tail. Every remainder class must
/// round-trip, including sizes below one vector.
#[test]
fn bf16_roundtrip_covers_the_vector_tail() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gpu.kernels.has_bf16 {
        return;
    }
    for n in [1, 2, 3, 4, 5, 7, 8, 17, 63, 255, 257, 1023, 4097] {
        let t = Tensor::random(&[n], 3.0);
        let d = GTensor::from_host(&gpu, &t);
        let mut b = GTensor::uninit(&gpu, &[n]);
        b.store(&gpu, &d);
        let mut back = GTensor::uninit(&gpu, &[n]);
        b.load(&gpu, &mut back);
        let got = back.to_host(&gpu);
        for (i, (a, g)) in t.data.iter().zip(got.data.iter()).enumerate() {
            let rel = (a - g).abs() / a.abs().max(1e-6);
            assert!(rel < 3.91e-3, "n={n} element {i}: {a} round-tripped to {g}");
        }
    }
}

/// The point of the exercise: a bf16 slab must occupy half the bytes of the
/// fp32 one it replaces.
#[test]
fn bf16_slab_is_half_the_bytes() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gpu.kernels.has_bf16 {
        return;
    }
    let dims = [2, 512, 256];
    let f32_bytes = Slab::F32(GTensor::uninit(&gpu, &dims)).bytes();
    let bf_bytes = Slab::Bf16(GTensor::uninit(&gpu, &dims)).bytes();
    assert_eq!(f32_bytes, 2 * bf_bytes);
}
