use super::*;
use crate::tensor::Tensor;

/// One arena-wide AdamW must leave parameters, moments and gradients exactly
/// where the per-tensor `Adamw::step` leaves them, and must lay the parameters out
/// in kind order, each on its own quantization range.
#[test]
fn arena_step_matches_per_tensor_step() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [1usize, 17, 256, 1000, 4096];
    let kinds = [
        ParamKind::Decay,
        ParamKind::NoDecay,
        ParamKind::Decay,
        ParamKind::Frozen,
        ParamKind::NoDecay,
    ];
    let mk = |seed: f32, n: usize| {
        let d: Vec<f32> = (0..n).map(|i| (i as f32 * 0.19 + seed).sin()).collect();
        GTensor::from_host(&gpu, &Tensor::new(&[n], d))
    };
    let mk_v = |seed: f32, n: usize| {
        let d: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.19 + seed).sin()).abs())
            .collect();
        GTensor::from_host(&gpu, &Tensor::new(&[n], d))
    };
    let cfg = AdamCfg {
        t: 3,
        ..AdamCfg::new(0.5, 0.5)
    };

    // Two identical sets of (param, grad, m, v).
    let build = || -> Vec<[GTensor<f32>; 4]> {
        sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                let k = k as f32;
                [
                    mk(k, n),
                    mk(k + 10.0, n),
                    mk(k + 20.0, n),
                    mk_v(k + 30.0, n),
                ]
            })
            .collect()
    };
    let mut eager = build();
    let mut packed = build();

    fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
        ts.iter_mut()
            .zip(kinds)
            .map(|(t, &kind)| {
                let [p, g, m, v] = t;
                ParamSlot::new(p, g, m, v, kind)
            })
            .collect()
    }

    let seed: Vec<Vec<f32>> = eager.iter().map(|t| t[1].to_host(&gpu).data).collect();
    let start: Vec<Vec<f32>> = packed.iter().map(|t| t[0].to_host(&gpu).data).collect();
    ParamSlot::step_all(&gpu, &mut slots(&mut eager, &kinds), &cfg);
    let mut arena = ParamArena::bind(&gpu, slots(&mut packed, &kinds));
    for (t, g) in packed.iter_mut().zip(&seed) {
        let n = g.len();
        t[1].copy_from(
            &gpu,
            &GTensor::from_host(&gpu, &Tensor::new(&[n], g.clone())),
        );
    }
    arena.step(&gpu, &cfg);

    let close = |a: &[f32], b: &[f32], what: &str| {
        assert_eq!(a.len(), b.len(), "{what}: length mismatch");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 0.05, "{what}[{i}]: eager {x} vs arena {y}");
        }
    };
    for (i, (e, a)) in eager.iter().zip(&packed).enumerate() {
        for (j, what) in ["param", "grad"].iter().enumerate() {
            close(
                &e[j].to_host(&gpu).data,
                &a[j].to_host(&gpu).data,
                &format!("tensor {i} {what}"),
            );
        }
        let g = a[1].to_host(&gpu).data;
        assert!(g.iter().all(|&x| x == 0.0), "tensor {i}: grad not cleared");
        if kinds[i] == ParamKind::Frozen {
            assert_eq!(a[0].to_host(&gpu).data, start[i], "frozen tensor {i} moved");
        }
    }

    // One buffer in kind order, which is what makes the step one launch, and every
    // tensor on a range boundary.
    let addr = |t: &GTensor<f32>| {
        use cudarc::driver::DevicePtr;
        t.buf.device_ptr(&gpu.stream).0
    };
    let mut order: Vec<usize> = (0..packed.len()).collect();
    order.sort_by_key(|&i| kinds[i]);
    let base = addr(&packed[order[0]][0]);
    let mut want = 0;
    for &i in &order {
        let at = (addr(&packed[i][0]) - base) as usize / std::mem::size_of::<f32>();
        assert_eq!(at, want, "parameter {i} is out of place");
        want = (want + sizes[i]).next_multiple_of(QBLOCK);
    }
}

/// A tensor with tiny gradients bound right after one with large gradients must step
/// like fp32 AdamW. Sharing a quantization range, its `v` would sit on the smallest
/// code of the neighbour's absmax and its steps would shrink about 50x.
#[test]
fn small_tensor_beside_a_large_one_steps_like_fp32() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [100usize, 50];
    let scales = [1.0, 1e-5];
    let grads: Vec<Vec<f32>> = sizes
        .iter()
        .zip(scales)
        .map(|(&n, sc)| (0..n).map(|i| sc * (1.0 + (i as f32 * 0.37).sin())).collect())
        .collect();
    let mk = |d: &[f32]| GTensor::from_host(&gpu, &Tensor::new(&[d.len()], d.to_vec()));
    let build = || -> Vec<[GTensor<f32>; 4]> {
        sizes
            .iter()
            .map(|&n| {
                let z = vec![0.0; n];
                [mk(&z), mk(&z), mk(&z), mk(&z)]
            })
            .collect()
    };
    fn slots(ts: &mut [[GTensor<f32>; 4]]) -> Vec<ParamSlot<'_>> {
        ts.iter_mut()
            .map(|[p, g, m, v]| ParamSlot::new(p, g, m, v, ParamKind::NoDecay))
            .collect()
    }
    let (mut q8, mut fp32) = (build(), build());
    let mut arena = ParamArena::bind(&gpu, slots(&mut q8));
    let mut cfg = AdamCfg::new(1e-3, 0.0);
    cfg.clip = f32::INFINITY;
    for step in 0..50 {
        cfg.t = step + 1;
        for (k, g) in grads.iter().enumerate() {
            q8[k][1].copy_from(&gpu, &mk(g));
            fp32[k][1].copy_from(&gpu, &mk(g));
        }
        arena.step(&gpu, &cfg);
        ParamSlot::step_all(&gpu, &mut slots(&mut fp32), &cfg);
    }
    let (a, b) = (q8[1][0].to_host(&gpu).data, fp32[1][0].to_host(&gpu).data);
    let mut ratio: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x / y).collect();
    ratio.sort_by(f32::total_cmp);
    let median = ratio[ratio.len() / 2];
    assert!(
        (0.9..1.1).contains(&median),
        "the small tensor stepped {median}x as far as fp32 (median)"
    );
}
/// The quantization map has to fill a byte, stay sorted for the kernel's binary
/// search, and carry the two values a moment arena needs exactly: 0 (a fresh or
/// dead range) and 1 (the range absmax itself).
#[test]
fn unbacked_moments_step_like_zeroed_ones() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [1usize, 17, 4096, 5000];
    let kinds = [
        ParamKind::Decay,
        ParamKind::NoDecay,
        ParamKind::Decay,
        ParamKind::NoDecay,
    ];
    let cfg = AdamCfg {
        t: 1,
        ..AdamCfg::new(0.5, 0.5)
    };
    let build = |lazy: bool| -> Vec<[GTensor<f32>; 4]> {
        sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                let d = |seed: f32| {
                    let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.19 + seed).sin()).collect();
                    GTensor::from_host(&gpu, &Tensor::new(&[n], v))
                };
                let moment = || {
                    if lazy {
                        GTensor::unbacked(&gpu)
                    } else {
                        GTensor::zeros(&gpu, &[n])
                    }
                };
                [d(k as f32), d(k as f32 + 10.0), moment(), moment()]
            })
            .collect()
    };
    fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
        ts.iter_mut()
            .zip(kinds)
            .map(|(t, &kind)| {
                let [p, g, m, v] = t;
                ParamSlot::new(p, g, m, v, kind)
            })
            .collect()
    }

    let (mut zeroed, mut lazy) = (build(false), build(true));
    let mut a = ParamArena::bind(&gpu, slots(&mut zeroed, &kinds));
    let mut b = ParamArena::bind(&gpu, slots(&mut lazy, &kinds));
    for (z, l) in zeroed.iter_mut().zip(&mut lazy) {
        let n = z[0].len();
        let g: Vec<f32> = (0..n).map(|i| (i as f32 * 0.23).sin()).collect();
        let src = GTensor::from_host(&gpu, &Tensor::new(&[n], g));
        z[1].copy_from(&gpu, &src);
        l[1].copy_from(&gpu, &src);
    }
    for t in 1..=2 {
        let cfg = AdamCfg { t, ..cfg };
        a.step(&gpu, &cfg);
        b.step(&gpu, &cfg);
    }
    for (i, (z, l)) in zeroed.iter().zip(&lazy).enumerate() {
        let (z, l) = (z[0].to_host(&gpu).data, l[0].to_host(&gpu).data);
        for (j, (x, y)) in z.iter().zip(&l).enumerate() {
            assert_eq!(x, y, "tensor {i}[{j}]");
        }
    }
}

#[test]
fn dynamic_map_fills_the_byte() {
    for signed in [true, false] {
        let map = Moments::dynamic_map(signed);
        assert_eq!(map.len(), 256);
        for w in map.windows(2) {
            assert!(w[0] <= w[1], "map is not sorted: {} then {}", w[0], w[1]);
        }
        assert!(map.contains(&0.0), "no code for zero");
        assert_eq!(*map.last().unwrap(), 1.0, "the top code is not the absmax");
        assert_eq!(map[0], if signed { -1.0 } else { 0.0 });
        if signed {
            for (a, b) in map.iter().zip(map[..255].iter().rev()) {
                assert_eq!(*a, -b, "map is not symmetric about zero");
            }
        }
        let gap = map
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(0.0, |a: f32, b| a.max(b));
        assert!(gap / 2.0 < 0.011, "worst absolute error {}", gap / 2.0);
        let smallest = map.iter().cloned().find(|&x| x > 0.0).unwrap();
        assert!(smallest < 1e-6, "smallest positive code is {smallest}");
    }
}

/// Binding an arena must carry the moments it was handed, across the staging
/// window the fp32 form is copied through (`pack_q8`) and across the scale-range
/// borders inside it.
#[test]
fn q8_bind_carries_the_moments() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [2_100_000usize, 1000];
    let m_at = |i: usize| (i as f32 * 0.017).sin();
    let v_at = |i: usize| 1.0 + 0.5 * (i as f32 * 0.011).cos();
    let build = || -> Vec<[GTensor<f32>; 4]> {
        sizes
            .iter()
            .map(|&n| {
                let mk = |f: &dyn Fn(usize) -> f32| {
                    GTensor::from_host(&gpu, &Tensor::new(&[n], (0..n).map(f).collect()))
                };
                [mk(&|_| 0.0), mk(&|_| 0.0), mk(&m_at), mk(&v_at)]
            })
            .collect()
    };
    fn slots(ts: &mut [[GTensor<f32>; 4]]) -> Vec<ParamSlot<'_>> {
        ts.iter_mut()
            .map(|t| {
                let [p, g, m, v] = t;
                ParamSlot::new(p, g, m, v, ParamKind::Decay)
            })
            .collect()
    }
    let cfg = AdamCfg {
        t: 10_000,
        eps: 1e-8,
        ..AdamCfg::new(1.0, 0.0)
    };

    let mut fp32 = build();
    let mut q8 = build();
    ParamSlot::step_all(&gpu, &mut slots(&mut fp32), &cfg);
    let mut b = ParamArena::bind(&gpu, slots(&mut q8));
    b.step(&gpu, &cfg);

    let mut worst = 0.0f32;
    let mut moved = 0.0f32;
    for (x, y) in fp32.iter().zip(&q8) {
        let (want, got) = (x[0].to_host(&gpu).data, y[0].to_host(&gpu).data);
        for (w, g) in want.iter().zip(&got) {
            worst = worst.max((w - g).abs());
            moved = moved.max(w.abs());
        }
    }
    assert!(moved > 0.5, "the reference step barely moved ({moved})");
    assert!(worst < 0.05, "quantized step is {worst} off the fp32 step");
}

/// An element far below its range's absmax must not step further than fp32 AdamW
/// steps it: a live `v` below the smallest code is stored as that code, never 0.
#[test]
fn small_moments_never_step_further_than_fp32() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let n = QBLOCK;
    let start: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin()).collect();
    let grad: Vec<f32> = (0..n).map(|i| if i == 0 { 1.0 } else { 1e-4 }).collect();
    let build = |lazy: bool| {
        let moment = || {
            if lazy {
                GTensor::unbacked(&gpu)
            } else {
                GTensor::zeros(&gpu, &[n])
            }
        };
        [
            GTensor::from_host(&gpu, &Tensor::new(&[n], start.clone())),
            GTensor::zeros(&gpu, &[n]),
            moment(),
            moment(),
        ]
    };
    let (mut q8, mut fp32) = (build(true), build(false));
    let [p, g, m, v] = &mut q8;
    let mut arena = ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)]);
    let src = GTensor::from_host(&gpu, &Tensor::new(&[n], grad));
    let mut cfg = AdamCfg::new(1e-3, 0.0);
    cfg.t = 5000;
    for _ in 0..4 {
        cfg.t += 1;
        q8[1].copy_from(&gpu, &src);
        fp32[1].copy_from(&gpu, &src);
        arena.step(&gpu, &cfg);
        let [p, g, m, v] = &mut fp32;
        ParamSlot::step_all(
            &gpu,
            &mut [ParamSlot::new(p, g, m, v, ParamKind::NoDecay)],
            &cfg,
        );
    }
    let (a, b) = (q8[0].to_host(&gpu).data, fp32[0].to_host(&gpu).data);
    for i in 0..n {
        let (dq, df) = ((a[i] - start[i]).abs(), (b[i] - start[i]).abs());
        assert!(
            dq <= df * 1.05 + 1e-7,
            "element {i}: q8 moved {dq}, fp32 {df}"
        );
    }
}

/// Over thousands of steps a quantized `v` must keep tracking the fp32 one. With
/// beta2 = 0.999 one step moves `v` by at most 0.1%, far below a code's spacing,
/// so a biased rounding of `v` freezes it at its running maximum relative to the
/// range absmax and every non-max element steps several times too short.
#[test]
fn q8_v_tracks_fp32_over_a_long_run() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let n = QBLOCK;
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut uniform = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    };
    let mut normal = move || {
        let (a, b) = (uniform(), uniform());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    };
    // Log-normal per-element gradient scales and a mean, so the displacement is
    // drift rather than a random walk.
    let sig: Vec<f32> = (0..n).map(|_| normal().exp()).collect();
    let zeros = || GTensor::zeros(&gpu, &[n]);
    let mut q8 = [zeros(), zeros(), zeros(), zeros()];
    let mut fp32 = [zeros(), zeros(), zeros(), zeros()];
    let [p, g, m, v] = &mut q8;
    let mut arena = ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)]);
    // Small enough that the parameters cannot feed back into anything.
    let mut cfg = AdamCfg::new(1e-6, 0.0);
    cfg.clip = f32::INFINITY;
    for step in 0..3000 {
        let grad: Vec<f32> = sig.iter().map(|s| s * (0.5 + normal())).collect();
        let src = GTensor::from_host(&gpu, &Tensor::new(&[n], grad));
        q8[1].copy_from(&gpu, &src);
        fp32[1].copy_from(&gpu, &src);
        cfg.t = step + 1;
        arena.step(&gpu, &cfg);
        let [p, g, m, v] = &mut fp32;
        ParamSlot::step_all(
            &gpu,
            &mut [ParamSlot::new(p, g, m, v, ParamKind::NoDecay)],
            &cfg,
        );
    }
    let (a, b) = (q8[0].to_host(&gpu).data, fp32[0].to_host(&gpu).data);
    let mut ratio: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x / y).collect();
    ratio.sort_by(f32::total_cmp);
    let median = ratio[n / 2];
    assert!(
        (0.9..1.1).contains(&median),
        "q8 displacement is {median}x the fp32 one (median over the range)"
    );
}

/// What the 8-bit moments actually cost, over a run rather than a step: the two
/// arenas see the same gradients and must stay together.
#[test]
fn q8_moments_track_the_fp32_reference() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [4097usize, 2048, 1, 5000, 33];
    let kinds = [
        ParamKind::Decay,
        ParamKind::NoDecay,
        ParamKind::Decay,
        ParamKind::NoDecay,
        ParamKind::Frozen,
    ];
    let build = || -> Vec<[GTensor<f32>; 4]> {
        sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                let p: Vec<f32> = (0..n).map(|i| ((i + k) as f32 * 0.03).sin()).collect();
                let z = || GTensor::from_host(&gpu, &Tensor::new(&[n], vec![0.0; n]));
                [
                    GTensor::from_host(&gpu, &Tensor::new(&[n], p)),
                    z(),
                    z(),
                    z(),
                ]
            })
            .collect()
    };
    fn slots<'a>(ts: &'a mut [[GTensor<f32>; 4]], kinds: &[ParamKind]) -> Vec<ParamSlot<'a>> {
        ts.iter_mut()
            .zip(kinds)
            .map(|(t, &kind)| {
                let [p, g, m, v] = t;
                ParamSlot::new(p, g, m, v, kind)
            })
            .collect()
    }
    let grad = |step: usize, k: usize, i: usize| -> f32 {
        let phase = (i as f32 * 0.07 + k as f32 + step as f32 * 0.9).sin();
        phase * 10f32.powi((step % 4) as i32 - 2)
    };

    let start = build();
    let mut fp32 = build();
    let mut q8 = build();
    let mut b = ParamArena::bind(&gpu, slots(&mut q8, &kinds));
    let mut cfg = AdamCfg::new(1e-3, 0.01);
    let steps = 20;
    for step in 0..steps {
        for (k, &n) in sizes.iter().enumerate() {
            let g: Vec<f32> = (0..n).map(|i| grad(step, k, i)).collect();
            let src = GTensor::from_host(&gpu, &Tensor::new(&[n], g));
            fp32[k][1].copy_from(&gpu, &src);
            q8[k][1].copy_from(&gpu, &src);
        }
        cfg.t = step as u64 + 1;
        ParamSlot::step_all(&gpu, &mut slots(&mut fp32, &kinds), &cfg);
        b.step(&gpu, &cfg);
    }

    let (mut drift, mut travel, mut n) = (0.0f64, 0.0f64, 0usize);
    for k in 0..sizes.len() {
        let s = start[k][0].to_host(&gpu).data;
        let x = fp32[k][0].to_host(&gpu).data;
        let y = q8[k][0].to_host(&gpu).data;
        for i in 0..s.len() {
            drift += ((x[i] - y[i]) as f64).powi(2);
            travel += ((x[i] - s[i]) as f64).powi(2);
            n += 1;
        }
    }
    let (drift, travel) = ((drift / n as f64).sqrt(), (travel / n as f64).sqrt());
    assert!(
        travel > 0.1 * steps as f64 * cfg.lr as f64,
        "the reference run barely moved ({travel})"
    );
    assert!(
        drift < 0.05 * travel,
        "8-bit moments drifted {drift} rms against a displacement of {travel}"
    );
}

/// The gradient clip must bite on the device exactly where the CPU reference
/// clips, and `clip = INFINITY` must leave the update untouched. Gradients here
/// straddle the bound in both directions — a kernel that dropped the clip agrees
/// with the reference only on the interior elements.
#[test]
fn arena_step_clips_gradients_like_the_cpu() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    use crate::cpu::optim::AdamState;

    let n = 512;
    let param: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).sin()).collect();
    // Spread well past ±clip on both sides.
    let grad: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 40.0).collect();
    assert!(grad.iter().any(|g| *g > 5.0) && grad.iter().any(|g| *g < -5.0));

    for clip in [5.0, f32::INFINITY] {
        let cfg = AdamCfg {
            clip,
            t: 1,
            ..AdamCfg::new(0.5, 0.0)
        };
        let mut want = param.clone();
        AdamState::new().step(&mut want, &grad, &cfg, false);

        let mk = |d: &[f32]| GTensor::from_host(&gpu, &Tensor::new(&[n], d.to_vec()));
        let mut t = [mk(&param), mk(&grad), mk(&vec![0.0; n]), mk(&vec![0.0; n])];
        let mut arena = {
            let [p, g, m, v] = &mut t;
            ParamArena::bind(&gpu, vec![ParamSlot::new(p, g, m, v, ParamKind::NoDecay)])
        };
        // `bind` clears the gradients: seed through the arena's own buffer.
        t[1].copy_from(&gpu, &mk(&grad));
        arena.step(&gpu, &cfg);
        let got = t[0].to_host(&gpu).data;
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() < 0.02,
                "clip {clip}, element {i} (grad {}): gpu {a} vs cpu {b}",
                grad[i]
            );
        }
    }
}

/// The global norm spans every arena it is given and skips frozen gradients, and a
/// clipped step is bit-for-bit the step those gradients would take pre-scaled by
/// the factor on the host. Two arenas of uneven size, so a norm that read one
/// arena, or that included the frozen tail, gives a different number.
#[test]
fn grad_norm_clip_scales_the_whole_update() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let sizes = [3000, 700];
    let frozen = 300;
    let grads: Vec<Vec<f32>> = sizes
        .iter()
        .enumerate()
        .map(|(a, &n)| (0..n).map(|i| ((i + 7 * a) as f32 * 0.13).sin()).collect())
        .collect();
    let frozen_grad = vec![50.0; frozen];
    let mk = |d: &[f32]| GTensor::from_host(&gpu, &Tensor::new(&[d.len()], d.to_vec()));
    let start = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.05).cos()).collect() };

    // Each arena: its stepped tensor, plus a frozen one in the first.
    let build = || -> Vec<Vec<[GTensor<f32>; 4]>> {
        sizes
            .iter()
            .enumerate()
            .map(|(a, &n)| {
                let mut ts = vec![[
                    mk(&start(n)),
                    mk(&vec![0.0; n]),
                    GTensor::unbacked(&gpu),
                    GTensor::unbacked(&gpu),
                ]];
                if a == 0 {
                    ts.push([
                        mk(&start(frozen)),
                        mk(&vec![0.0; frozen]),
                        GTensor::unbacked(&gpu),
                        GTensor::unbacked(&gpu),
                    ]);
                }
                ts
            })
            .collect()
    };
    let bind = |ts: &mut Vec<[GTensor<f32>; 4]>| {
        let slots = ts
            .iter_mut()
            .enumerate()
            .map(|(i, [p, g, m, v])| {
                let kind = if i == 0 {
                    ParamKind::NoDecay
                } else {
                    ParamKind::Frozen
                };
                ParamSlot::new(p, g, m, v, kind)
            })
            .collect();
        ParamArena::bind(&gpu, slots)
    };
    let (mut clipped, mut twin) = (build(), build());
    let mut a_clip: Vec<ParamArena> = clipped.iter_mut().map(bind).collect();
    let mut a_twin: Vec<ParamArena> = twin.iter_mut().map(bind).collect();

    let want: f32 = grads.iter().flatten().map(|g| g * g).sum::<f32>().sqrt();
    let mut norm = GradNorm::new(&gpu, 2);
    let seed = |ts: &mut Vec<Vec<[GTensor<f32>; 4]>>, scale: f32| {
        for (a, g) in grads.iter().enumerate() {
            let g: Vec<f32> = g.iter().map(|x| x * scale).collect();
            ts[a][0][1].copy_from(&gpu, &mk(&g));
        }
        ts[0][1][1].copy_from(&gpu, &mk(&frozen_grad));
    };

    seed(&mut clipped, 1.0);
    norm.clip(&gpu, &[&a_clip[0], &a_clip[1]], f32::INFINITY);
    let out = gpu.stream.clone_dtoh(&norm.out).unwrap();
    assert!(
        (out[1] - want).abs() < want * 1e-5,
        "norm {} vs {want}",
        out[1]
    );
    assert_eq!(out[0], 1.0, "an infinite max_norm must not scale");

    norm.clip(&gpu, &[&a_clip[0], &a_clip[1]], want / 4.0);
    let factor = gpu.stream.clone_dtoh(&norm.out).unwrap()[0];
    assert!((factor - 0.25).abs() < 1e-5, "factor {factor}");

    seed(&mut twin, factor);
    let cfg = AdamCfg {
        t: 1,
        ..AdamCfg::new(1e-2, 0.0)
    };
    for (c, t) in a_clip.iter_mut().zip(a_twin.iter_mut()) {
        c.step_scaled(&gpu, &cfg, Some(&norm));
        t.step(&gpu, &cfg);
    }
    for a in 0..sizes.len() {
        let (got, exp) = (
            clipped[a][0][0].to_host(&gpu).data,
            twin[a][0][0].to_host(&gpu).data,
        );
        assert_eq!(
            got, exp,
            "arena {a}: clipped step differs from the pre-scaled one"
        );
        assert_ne!(got, start(sizes[a]), "arena {a} did not step");
    }
}
