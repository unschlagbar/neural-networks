/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> TrainingCache {
    TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}
use super::*;
use crate::gpu::GTensor;

/// The slab path must agree with the fp32 one to bf16's precision, and only to
/// that: `y` is the sole tensor whose width changes, so the gap is one rounding
/// of the forward output propagated through both readers of it.
#[test]
fn slab_path_matches_fp32_within_bf16() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    for (rows, size, group) in [(64usize, 256usize, 256usize), (128, 128, 16)] {
        let g = Tensor::random(&[size], 0.4);
        let x = GTensor::from_host(&gpu, &Tensor::random(&[rows, size], 0.7));
        let dy = GTensor::from_host(&gpu, &Tensor::random(&[rows, size], 0.9));

        let mut wide = RmsNorm::from_parts_grouped(&gpu, &g, group);
        let mut y_w = GTensor::uninit(&gpu, &[rows, size]);
        wide.forward(&gpu, &x, &mut y_w);
        let mut dx_w = GTensor::uninit(&gpu, &[rows, size]);
        wide.backward(&gpu, &dy, &y_w, &mut dx_w, &tc);

        let mut narrow = RmsNorm::from_parts_grouped(&gpu, &g, group);
        let mut y_n = ops::SlabBuf::new(&gpu, &[rows, size]);
        let mut saved = ops::GpuRmsForward {
            inv_rms: GTensor::uninit(&gpu, &[rows * (size / group)]),
        };
        narrow.forward_slab_saved(&gpu, &x, None, &mut y_n, &mut saved);
        let mut dx_n = GTensor::uninit(&gpu, &[rows, size]);
        narrow.backward_slab_saved(&gpu, &dy, &y_n, &saved, None, &mut dx_n, &tc);

        let tol = if gpu.kernels.slab_bf16 { 1e-2 } else { 1e-6 };
        for (name, a, b) in [
            ("y", y_w.to_host(&gpu).data, {
                let mut s = GTensor::uninit(&gpu, &[rows, size]);
                y_n.as_f32(&gpu, &mut s).to_host(&gpu).data
            }),
            ("dx", dx_w.to_host(&gpu).data, dx_n.to_host(&gpu).data),
            (
                "dgamma",
                wide.dgamma.to_host(&gpu).data,
                narrow.dgamma.to_host(&gpu).data,
            ),
        ] {
            let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (p - q).abs() <= tol * scale,
                    "{name}[{i}] at ({rows},{size},{group}): {p} vs {q}"
                );
            }
        }
    }
}
