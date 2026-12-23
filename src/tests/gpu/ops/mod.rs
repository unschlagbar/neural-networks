mod kernels;
mod matmul;

use super::*;
use crate::gpu::GTensor;
use crate::tensor::Tensor;
use cudarc::driver::PushKernelArg;

/// One temp cache per test, sized past every shape this module presents.
fn test_cache(gpu: &Gpu) -> super::super::arena::TrainingCache {
    super::super::arena::TrainingCache::new(gpu, 1 << 20, 1 << 16, 1 << 20)
}

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-3, "index {i}: gpu {g} vs cpu {w}");
    }
}

/// The block-per-row CE and chunk-ab backward must match their thread-per-row
/// twins. Masked rows are included: a masked row must zero its gradient row and
/// contribute no loss, which the block form does on a separate early-out path.
#[test]
fn block_ce_and_chunk_ab_bwd_match_thread_per_row() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for &(r, c) in &[(5usize, 9usize), (7, 32), (4, 260), (3, 700)] {
        let logits = {
            let d: Vec<f32> = (0..r * c)
                .map(|i| ((i as f32 * 0.31).cos()) * 4.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[r, c], d))
        };
        let targets: Vec<u32> = (0..r).map(|i| (i * 7 % c) as u32).collect();
        // Mask out every third row, so both branches are exercised.
        let mask: Vec<u32> = (0..r).map(|i| u32::from(i % 3 != 0)).collect();
        let dt = gpu.stream.clone_htod(&targets).expect("targets");
        let dm = gpu.stream.clone_htod(&mask).expect("mask");
        let inv = 0.25;

        let (tv, mv) = (dt.slice(..), dm.slice(..));
        let (_, fast) = gpu.ce().masked_u32(&logits, &tv, &mv, inv);

        let (c_i, r_i) = (c as i32, r as i32);
        let mut slow = GTensor::uninit(&gpu, &[r, c]);
        let mut rl = gpu.stream.alloc_zeros::<f32>(r).expect("row_loss");
        let f = gpu.kernels.get("masked_softmax_ce");
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(&logits.buf)
            .arg(&tv)
            .arg(&mv)
            .arg(&mut slow.buf)
            .arg(&mut rl)
            .arg(&c_i)
            .arg(&inv)
            .arg(&r_i);
        unsafe { lb.launch(gpu.elem_cfg(r as u32)) }.expect("slow ce");
        assert_close(&fast.to_host(&gpu).data, &slow.to_host(&gpu).data);
    }

    for &(bh, l) in &[(3usize, 8usize), (6, 64), (4, 256)] {
        let mk = |s: f32| {
            let d: Vec<f32> = (0..bh * l).map(|i| (i as f32 * 0.23 + s).sin()).collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, l], d))
        };
        let (db, da, b, a) = (mk(0.0), mk(1.0), mk(2.0), mk(3.0));
        let (mut dfc_f, mut dig_f) = (mk(4.0), mk(5.0));
        let (mut dfc_s, mut dig_s) = (mk(4.0), mk(5.0));

        gpu.mlstm().chunk_ab_bwd(&db, &da, &b, &a, &mut dfc_f, &mut dig_f);

        let (li, bhl) = (l as i32, (bh * l) as i32);
        let f = gpu.kernels.get("mlstm_chunk_ab_bwd");
        let mut lb = gpu.stream.launch_builder(&f);
        lb.arg(&db.buf)
            .arg(&da.buf)
            .arg(&b.buf)
            .arg(&a.buf)
            .arg(&mut dfc_s.buf)
            .arg(&mut dig_s.buf)
            .arg(&li)
            .arg(&bhl);
        unsafe { lb.launch(gpu.elem_cfg((bh * l) as u32)) }.expect("slow ab");

        assert_close(&dfc_f.to_host(&gpu).data, &dfc_s.to_host(&gpu).data);
        assert_close(&dig_f.to_host(&gpu).data, &dig_s.to_host(&gpu).data);
    }
}

/// The block-per-row gate scans must match the thread-per-row kernels exactly.
#[test]
fn block_scans_match_thread_per_row() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for &(bh, t) in &[(3usize, 7usize), (5, 32), (4, 100), (9, 256), (2, 1100)] {
        let mk = |seed: f32| {
            let data: Vec<f32> = (0..bh * t)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 3.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, t], data))
        };
        let f = mk(0.0);
        let dfc = mk(1.7);

        let fast_fc = gpu.mlstm().cumsum_logsig(&f).to_host(&gpu);
        let fast_df = gpu.mlstm().revcumsum_dlogsig(&dfc, &f).to_host(&gpu);

        // Same inputs through the thread-per-row kernels.
        let (ti, bhi) = (t as i32, bh as i32);
        let mut slow_fc = GTensor::uninit(&gpu, &[bh, t]);
        let func = gpu.kernels.get("cumsum_logsig");
        let mut lb = gpu.stream.launch_builder(&func);
        lb.arg(&f.buf).arg(&mut slow_fc.buf).arg(&ti).arg(&bhi);
        unsafe { lb.launch(gpu.elem_cfg(bh as u32)) }.expect("slow cumsum");

        let mut slow_df = GTensor::uninit(&gpu, &[bh, t]);
        let func = gpu.kernels.get("revcumsum_dlogsig");
        let mut lb = gpu.stream.launch_builder(&func);
        lb.arg(&dfc.buf)
            .arg(&f.buf)
            .arg(&mut slow_df.buf)
            .arg(&ti)
            .arg(&bhi);
        unsafe { lb.launch(gpu.elem_cfg(bh as u32)) }.expect("slow revcumsum");

        assert_close(&fast_fc.data, &slow_fc.to_host(&gpu).data);
        assert_close(&fast_df.data, &slow_df.to_host(&gpu).data);
    }
}

/// The batched slice/unslice must agree element-for-element with the per-tensor
/// kernels, including at differing row widths and a ragged final chunk.
///
#[test]
fn slice_batch_matches_per_tensor_slice() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let (bh, t) = (6, 20);
    let widths = [4usize, 4, 7, 1, 3];
    let srcs: Vec<GTensor<f32>> = widths
        .iter()
        .enumerate()
        .map(|(k, &w)| {
            let data: Vec<f32> = (0..bh * t * w)
                .map(|i| (i as f32) * 0.25 + k as f32 * 1000.0)
                .collect();
            GTensor::from_host(&gpu, &Tensor::new(&[bh, t, w], data))
        })
        .collect();
    let refs: Vec<(&GTensor<f32>, usize)> = srcs
        .iter()
        .zip(widths.iter())
        .map(|(x, &w)| (x, w))
        .collect();

    // A chunk that does not divide T, so the last one is ragged.
    for (c0, len) in [(0usize, 7usize), (7, 7), (14, 6)] {
        let batched = gpu.rows().slice_t_batch(&refs, bh, t, c0, len);
        for (i, x) in srcs.iter().enumerate() {
            let want = gpu.rows().slice_t(x, c0, len).to_host(&gpu);
            assert_close(&batched[i].to_host(&gpu).data, &want.data);
        }

        let mut got: Vec<GTensor<f32>> = widths
            .iter()
            .map(|&w| GTensor::zeros(&gpu, &[bh, t, w]))
            .collect();
        let mut want: Vec<GTensor<f32>> = widths
            .iter()
            .map(|&w| GTensor::zeros(&gpu, &[bh, t, w]))
            .collect();
        {
            let mut pairs: Vec<(&mut GTensor<f32>, &GTensor<f32>, usize)> = got
                .iter_mut()
                .zip(batched.iter())
                .zip(widths.iter())
                .map(|((d, s), &w)| (d, s, w))
                .collect();
            gpu.rows().unslice_t_batch(&mut pairs, bh, t, c0, len);
        }
        for (w, b) in want.iter_mut().zip(batched.iter()) {
            gpu.rows().unslice_t(w, b, c0);
        }
        for (g, w) in got.iter().zip(want.iter()) {
            assert_close(&g.to_host(&gpu).data, &w.to_host(&gpu).data);
        }
    }
}

/// The fused head-norm + o-gate pair against the unfused chain (`RmsNormKernels::forward`,
/// `MlstmKernels::ogate_fwd`, `MlstmKernels::ogate_bwd`, `RmsNormKernels::backward`) on the same inputs.
#[test]
fn headnorm_ogate_matches_unfused() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    if !gpu.kernels.slab_bf16 {
        return;
    }
    let (rows, heads, dhv) = (96usize, 4usize, 40usize);
    let d = heads * dhv;
    let (stride, o_off) = (4 * d, 3 * d);
    let cache = super::super::temp::TempCache::new(&gpu, 1 << 18, 1 << 10, 1 << 10);
    let narrow = |t: &Tensor| {
        let f = GTensor::from_host(&gpu, t);
        let mut b = super::super::GTensor::<u16>::uninit(&gpu, t.dims());
        b.store(&gpu, &f);
        b
    };
    let ytil = SlabBuf::Bf16(narrow(&Tensor::random_seeded(&[rows, d], 1.0, 0xB1)));
    let xh = SlabBuf::Bf16(narrow(&Tensor::random_seeded(&[rows, stride], 2.0, 0xB2)));
    let g: Vec<f32> = Tensor::random_seeded(&[d], 0.4, 0xB3)
        .data
        .iter()
        .map(|v| 1.0 + v)
        .collect();
    let gamma = GTensor::from_host(&gpu, &Tensor::new(&[d], g));
    let dch = GTensor::from_host(&gpu, &Tensor::random_seeded(&[rows, d], 1.0, 0xB4));

    let mut x = GTensor::uninit(&gpu, &[rows, d]);
    let xw = ytil.as_f32(&gpu, &mut x);
    let mut yhat = GTensor::uninit(&gpu, &[rows, d]);
    let mut fwd = GpuRmsForward {
        inv_rms: GTensor::uninit(&gpu, &[rows * heads]),
    };
    gpu.rms().forward_into(
        xw,
        &gamma,
        dhv,
        crate::gpu::rms_norm::EPS,
        &mut yhat,
        &mut fwd,
    );
    let mut hc_old = SlabBuf::Bf16(super::super::GTensor::uninit(&gpu, &[rows, d]));
    gpu.mlstm().ogate_fwd(&xh, &yhat, &mut hc_old, o_off);
    let mut dxh_old = SlabBuf::from_f32(&gpu, GTensor::zeros(&gpu, &[rows, stride]));
    let mut d_yhat = GTensor::uninit(&gpu, &[rows, d]);
    gpu.mlstm().ogate_bwd(&dch, &xh, &yhat, &mut dxh_old, &mut d_yhat, o_off);
    let mut dg_old = GTensor::zeros(&gpu, &[d]);
    let mut dyt_old = GTensor::uninit(&gpu, &[rows, d]);
    gpu.rms().backward_into(
        &d_yhat,
        &fwd,
        WideOrSlab::F32(&yhat),
        &gamma,
        &mut dg_old,
        dhv,
        None,
        &mut dyt_old,
        &cache,
    );

    let mut inv = GTensor::uninit(&gpu, &[rows * heads]);
    let mut yhat_new = GTensor::uninit(&gpu, &[rows, d]);
    let mut hc_new = SlabBuf::Bf16(super::super::GTensor::uninit(&gpu, &[rows, d]));
    gpu.mlstm().headnorm_ogate_fwd(
        &ytil,
        &gamma,
        &xh,
        o_off,
        heads,
        crate::gpu::rms_norm::EPS,
        &mut inv,
        Some(&mut yhat_new),
        &mut hc_new,
    );
    let mut dxh_new = SlabBuf::from_f32(&gpu, GTensor::zeros(&gpu, &[rows, stride]));
    let mut dg_new = GTensor::zeros(&gpu, &[d]);
    let mut dyt_new = GTensor::uninit(&gpu, &[rows, d]);
    let mut dgp = GTensor::uninit(&gpu, &[rows, d]);
    gpu.mlstm().headnorm_ogate_bwd(
        &dch,
        &xh,
        &ytil,
        &inv,
        &gamma,
        &mut dg_new,
        o_off,
        heads,
        &mut dxh_new,
        &mut dyt_new,
        &mut dgp,
        None,
        &cache,
    );

    let widen_dxh = |s: &SlabBuf| {
        let mut t = GTensor::uninit(&gpu, &[rows, stride]);
        s.as_f32(&gpu, &mut t).to_host(&gpu).data
    };
    let widen = |s: &SlabBuf| {
        let mut t = GTensor::uninit(&gpu, &[rows, d]);
        s.as_f32(&gpu, &mut t).to_host(&gpu).data
    };
    let pairs = [
        (
            "inv_rms",
            fwd.inv_rms.to_host(&gpu).data,
            inv.to_host(&gpu).data,
        ),
        ("yhat", yhat.to_host(&gpu).data, yhat_new.to_host(&gpu).data),
        ("hconcat", widen(&hc_old), widen(&hc_new)),
        (
            "dxh",
            widen_dxh(&dxh_old),
            widen_dxh(&dxh_new),
        ),
        (
            "d_ytil",
            dyt_old.to_host(&gpu).data,
            dyt_new.to_host(&gpu).data,
        ),
        (
            "dgamma",
            dg_old.to_host(&gpu).data,
            dg_new.to_host(&gpu).data,
        ),
    ];
    for (name, old, new) in &pairs {
        let differ = old
            .iter()
            .zip(new)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // Relative to the tensor's scale: an element cancelled to near zero carries
        // the same absolute error as a large one.
        let scale = old.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let (mut worst, mut at) = (0.0f32, 0);
        for (i, (a, b)) in old.iter().zip(new).enumerate() {
            let rel = (a - b).abs() / scale;
            if rel > worst {
                (worst, at) = (rel, i);
            }
        }
        println!(
            "{name:<8} {differ:>5}/{:<5} differ  worst rel {worst:.2e} at {at}: {:.9e} vs {:.9e}  first: {:?} vs {:?}",
            old.len(),
            old[at],
            new[at],
            &old[..3],
            &new[..3]
        );
        assert!(
            worst <= 1e-5,
            "{name}: fused differs from unfused by {worst:e}"
        );
    }
}
