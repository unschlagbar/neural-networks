use super::args::{
    ChunkPrepBwd, EntryProds, KronDStates, KronPack, KronProj, KronReadout, KronStates, PostBwd,
    ScanBwd, ScanFwd, ScanTickets,
};
use super::*;
use crate::gpu::arena::TrainingCache;
use crate::tensor::Tensor;

fn test_cache(gpu: &Gpu) -> TrainingCache {
    TrainingCache::new(gpu, 1 << 21, 1 << 16, 1 << 16)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Inputs of the cell between its projections and `lin_out`, in f64.
struct Core {
    s: KronShape,
    xh: Vec<f64>,
    bc: Vec<f64>,
    fpre: Vec<f64>,
    a_log: Vec<f64>,
    gamma: Vec<f64>,
    s0: Vec<f64>,
    /// Rows whose decay is forced to zero.
    resets: Vec<usize>,
    /// Loss weights on `hc` and on the final state.
    w_hc: Vec<f64>,
    w_sf: Vec<f64>,
}

impl Core {
    fn field(&mut self, name: &str) -> &mut Vec<f64> {
        match name {
            "xh" => &mut self.xh,
            "bc" => &mut self.bc,
            "fpre" => &mut self.fpre,
            "a_log" => &mut self.a_log,
            "gamma" => &mut self.gamma,
            _ => &mut self.s0,
        }
    }

    /// `Σ w_hc · hc + Σ w_sf · S_T`, straight from the recurrence's definition.
    fn loss(&self) -> f64 {
        let KronShape {
            batch,
            t,
            heads,
            dh,
        } = self.s;
        let d = heads * dh;
        // SiLU, then the L2 norm.
        let unit = |v: &[f64]| -> Vec<f64> {
            let a: Vec<f64> = v.iter().map(|&x| x * sigmoid(x)).collect();
            let inv = 1.0 / (a.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            a.iter().map(|x| x * inv).collect()
        };
        let softplus = |x: f64| x.exp().ln_1p();
        let mut ytil = vec![0.0; batch * t * d];
        let mut loss = 0.0;
        for b in 0..batch {
            for h in 0..heads {
                let bh = b * heads + h;
                let mut st = self.s0[bh * dh * dh..(bh + 1) * dh * dh].to_vec();
                for ti in 0..t {
                    let n = b * t + ti;
                    let p = &self.xh[n * 4 * d..(n + 1) * 4 * d];
                    let at = |part: usize| &p[part * d + h * dh..part * d + (h + 1) * dh];
                    let (q, k, v) = (unit(at(0)), unit(at(1)), unit(at(2)));
                    let beta = sigmoid(self.bc[n * 2 * heads + h]);
                    let c = sigmoid(self.bc[n * 2 * heads + heads + h]);
                    let a = self.a_log[h].exp();
                    let mut y = 0.0;
                    for i in 0..dh {
                        let decay = if self.resets.contains(&n) {
                            0.0
                        } else {
                            (-a * softplus(self.fpre[n * d + h * dh + i])).exp()
                        };
                        for j in 0..dh {
                            st[i * dh + j] *= decay;
                            y += k[i] * st[i * dh + j] * v[j];
                        }
                    }
                    let u = c - beta * y;
                    for j in 0..dh {
                        let mut o = 0.0;
                        for i in 0..dh {
                            st[i * dh + j] += u * k[i] * v[j];
                            o += q[i] * st[i * dh + j];
                        }
                        ytil[n * d + h * dh + j] = o;
                    }
                }
                for (e, w) in st.iter().zip(&self.w_sf[bh * dh * dh..]) {
                    loss += e * w;
                }
            }
        }
        for n in 0..batch * t {
            for h in 0..heads {
                let y = &ytil[n * d + h * dh..n * d + (h + 1) * dh];
                let r = 1.0 / (y.iter().map(|x| x * x).sum::<f64>() / dh as f64 + 1e-6).sqrt();
                for (e, &yv) in y.iter().enumerate() {
                    let col = h * dh + e;
                    let o = sigmoid(self.xh[n * 4 * d + 3 * d + col]);
                    loss += self.w_hc[n * d + col] * o * self.gamma[col] * yv * r;
                }
            }
        }
        loss
    }
}

fn rand_vec(n: usize, scale: f32, seed: u64) -> Vec<f64> {
    Tensor::random_seeded(&[n], scale, seed)
        .data
        .into_iter()
        .map(f64::from)
        .collect()
}

fn upload(gpu: &Gpu, v: &[f64], dims: &[usize]) -> GTensor<f32> {
    GTensor::from_host(
        gpu,
        &Tensor::new(dims, v.iter().map(|&x| x as f32).collect()),
    )
}

fn host(gpu: &Gpu, t: &GTensor<f32>) -> Vec<f64> {
    t.to_host(gpu).data.into_iter().map(f64::from).collect()
}

/// Sum of a `[rows, w]` tensor over its rows.
fn col_sums(v: &[f64], w: usize) -> Vec<f64> {
    let mut out = vec![0.0; w];
    for row in v.chunks(w) {
        for (o, x) in out.iter_mut().zip(row) {
            *o += x;
        }
    }
    out
}

/// Gradients of the recurrence, head norm and gates from the kernels, against
/// central differences of [`Core::loss`] at a sample of coordinates. `t` spans three
/// checkpoint chunks, so the backward replays from saved states; `dh` leaves a
/// ragged tile; one row restarts its document.
fn check_core_grads(dh: usize) {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let s = KronShape {
        batch: 2,
        t: 150,
        heads: 2,
        dh,
    };
    let (rows, d, h) = (s.rows(), s.d(), s.heads);
    // One reset inside a chunk, one on a chunk's first row.
    let resets = [s.t + 70, 64];
    let mut core = Core {
        s,
        xh: rand_vec(rows * 4 * d, 1.0, 1),
        bc: rand_vec(rows * 2 * h, 2.0, 2),
        fpre: rand_vec(rows * d, 2.0, 3),
        a_log: vec![0.3f64.ln(), 2.0f64.ln()],
        gamma: rand_vec(d, 0.5, 4).into_iter().map(|g| 1.0 + g).collect(),
        s0: rand_vec(s.bh() * s.state(), 0.3, 5),
        resets: resets.to_vec(),
        w_hc: rand_vec(rows * d, 1.0, 6),
        w_sf: rand_vec(s.bh() * s.state(), 1.0, 7),
    };

    let xh = upload(&gpu, &core.xh, &[rows, 4 * d]);
    let bc = upload(&gpu, &core.bc, &[rows, 2 * h]);
    let fpre = upload(&gpu, &core.fpre, &[rows, d]);
    let a_log = upload(&gpu, &core.a_log, &[h]);
    let gamma = upload(&gpu, &core.gamma, &[d]);
    let s0 = upload(&gpu, &core.s0, &[s.bh() * s.state()]);
    let w_hc = upload(&gpu, &core.w_hc, &[rows, d]);
    let w_sf = upload(&gpu, &core.w_sf, &[s.bh() * s.state()]);

    let mut invn = GTensor::zeros(&gpu, &[rows, 3 * h]);
    let mut g = GTensor::zeros(&gpu, &[rows, d]);
    let k = KronKernels::new(&gpu, s);
    k.prep_fwd(&xh, &fpre, &a_log, Some(&mut invn), &mut g, 0);
    gpu.elem()
        .fill_rows(&mut g, &resets, d, 0, d, DOC_RESET_LOGDECAY);
    let mut pack = GTensor::zeros(&gpu, &[s.pack_len()]);
    let mut epk = GTensor::zeros(&gpu, &[s.epk_len()]);
    let mut tinv = GTensor::zeros(&gpu, &[s.tinv_len()]);
    let mut mats = GTensor::zeros(&gpu, &[s.mats_len()]);
    let proj = KronProj {
        xh: &xh,
        invn: &invn,
        g: &g,
        bc: &bc,
    };
    k.chunk_prep(proj, &mut pack, &mut epk, &mut mats, &mut tinv, true);
    let states = GTensor::zeros(&gpu, &[s.saved_states()]);
    let s_final = GTensor::zeros(&gpu, &[s.bh() * s.state()]);
    let mut ytil = GTensor::zeros(&gpu, &[rows, d]);
    let mut u = GTensor::zeros(&gpu, &[s.steps()]);
    let mut p = GTensor::zeros(&gpu, &[s.steps()]);
    let fwd_states = KronStates {
        entry: Some(&s0),
        chunks: Some(&states),
    };
    k.scan_fwd(ScanFwd {
        proj,
        pack: KronPack {
            pack: &pack,
            epk: &epk,
        },
        mats: &mats,
        tinv: &tinv,
        states: fwd_states,
        s_final: Some(&s_final),
        u: &mut u,
        p: &mut p,
        ytil: &mut ytil,
        out: None,
    });

    let mut dytil = GTensor::zeros(&gpu, &[rows, d]);
    let mut dxh = GTensor::zeros(&gpu, &[rows, 4 * d]);
    let mut dgam = GTensor::zeros(&gpu, &[rows, d]);
    let readout = KronReadout {
        ytil: &ytil,
        gamma: &gamma,
        xh: &xh,
    };
    k.out_bwd(readout, &w_hc, &mut dytil, &mut dxh, None, &mut dgam);
    let ds0 = GTensor::zeros(&gpu, &[s.bh() * s.state()]);
    let dstates = GTensor::zeros(&gpu, &[s.saved_states()]);
    let mut dr = GTensor::zeros(&gpu, &[s.steps()]);
    let mut dul = GTensor::zeros(&gpu, &[s.steps()]);
    let mut dg = GTensor::zeros(&gpu, &[rows, d]);
    let mut dbc = GTensor::zeros(&gpu, &[rows, 2 * h]);
    let mut da = GTensor::zeros(&gpu, &[rows, h]);
    let mut vd = GTensor::zeros(&gpu, &[s.tinv_len()]);
    k.chunk_prep_bwd(ChunkPrepBwd {
        proj,
        dytil: &dytil,
        mats: &mut mats,
        rebuild: None,
        pack: &mut pack,
        epk: &mut epk,
        vd: &mut vd,
        dul: &mut dul,
    });
    let packed = KronPack {
        pack: &pack,
        epk: &epk,
    };
    let mut ep = GTensor::zeros(&gpu, &[3 * rows * d]);
    k.entry_prods(EntryProds {
        pack: packed,
        dytil: &dytil,
        states: fwd_states,
        ep: &mut ep,
        after: ScanTickets(0),
    });
    let ds = KronDStates {
        incoming: Some(&w_sf),
        entry: Some(&ds0),
        chunks: Some(&dstates),
    };
    let scanned = k.scan_bwd(ScanBwd {
        proj,
        pack: packed,
        tinv: &tinv,
        dul: &dul,
        dytil: &dytil,
        ds,
        dr: &mut dr,
    });
    k.post_bwd(PostBwd {
        proj,
        pack: packed,
        mats: &mats,
        vd: &vd,
        ep: &ep,
        states: fwd_states,
        u: &u,
        p: &p,
        dr: &dr,
        dytil: &dytil,
        ds,
        a_log: &a_log,
        dxh: &mut dxh,
        dxo: None,
        dg: &mut dg,
        dbc: &mut dbc,
        da: &mut da,
        after: scanned,
    });

    let got: [(&str, Vec<f64>); 6] = [
        ("xh", host(&gpu, &dxh)),
        ("bc", host(&gpu, &dbc)),
        ("fpre", host(&gpu, &dg)),
        ("a_log", col_sums(&host(&gpu, &da), h)),
        ("gamma", col_sums(&host(&gpu, &dgam), d)),
        ("s0", host(&gpu, &ds0)),
    ];
    for (name, analytic) in got {
        let n = analytic.len();
        let picks: Vec<usize> = (0..n.min(24)).map(|i| (i * 7919 + 13) % n).collect();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for &i in &picks {
            let eps = 1e-5;
            let x0 = core.field(name)[i];
            core.field(name)[i] = x0 + eps;
            let up = core.loss();
            core.field(name)[i] = x0 - eps;
            let down = core.loss();
            core.field(name)[i] = x0;
            let numeric = (up - down) / (2.0 * eps);
            worst = worst.max((numeric - analytic[i]).abs());
            scale = scale.max(numeric.abs());
        }
        assert!(
            worst <= 2e-3 * scale.max(1e-2),
            "d{name}: worst |analytic - numeric| {worst:.3e} on scale {scale:.3e}"
        );
    }
}

#[test]
fn kron_grads_match_finite_differences() {
    check_core_grads(20);
}

#[test]
fn kron_grads_match_finite_differences_wide_head() {
    check_core_grads(72);
}

/// The widest head the kernels take.
#[test]
fn kron_grads_match_finite_differences_max_head() {
    check_core_grads(crate::gpu::kron::KRON_MAX_DH);
}

/// The GPU cell against `infer`'s step-by-step cell built from the same weights.
#[test]
fn kron_cell_matches_infer() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (b, t, d, heads) = (2, 90, 64, 4);
    let mut cell = KronLstm::new_rand(&gpu, d, d, heads, 1.0);
    // fp32 GEMMs, so what is left is the order of the sums.
    for l in cell.linears() {
        l.set_fp32();
    }
    let params: Vec<Tensor> = cell
        .param_slots()
        .iter()
        .map(|s| s.param.to_host(&gpu))
        .collect();
    let mut it = params.into_iter();
    let reference = crate::infer::layers::KronLstm::read(d, heads, &mut |dims| {
        let p = it.next().expect("a tensor per slot");
        assert_eq!(p.dims(), dims, "param order");
        Ok(p.data)
    })
    .unwrap();

    let x = Tensor::random_seeded(&[b, t, d], 1.0, 11);
    let xg = GTensor::from_host(&gpu, &x);
    let mut y = GTensor::zeros(&gpu, &[b, t, d]);
    cell.forward(&gpu, &xg, &mut y, &tc);
    let got = y.to_host(&gpu).data;

    let mut st = vec![0.0; b * reference.state_len()];
    let mut tmp = Default::default();
    let mut want = vec![0.0; b * t * d];
    for ti in 0..t {
        let xs: Vec<f32> = (0..b)
            .flat_map(|bi| {
                x.data[(bi * t + ti) * d..(bi * t + ti + 1) * d]
                    .iter()
                    .copied()
            })
            .collect();
        let mut ys = vec![0.0; b * d];
        reference.step(&xs, b, &mut st, &mut ys, &mut tmp);
        for bi in 0..b {
            want[(bi * t + ti) * d..(bi * t + ti + 1) * d]
                .copy_from_slice(&ys[bi * d..(bi + 1) * d]);
        }
    }
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        worst < 1e-3 * scale,
        "worst {worst:.3e} on scale {scale:.3e}"
    );
}

/// A sequence run in two calls that carry the state gives the output and gradients
/// of one call over the whole sequence.
#[test]
fn kron_carry_matches_one_call() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (t, cut, d, heads) = (100, 70, 32, 2);
    let mut cell = KronLstm::new_rand(&gpu, d, d, heads, 1.0);
    let x = Tensor::random_seeded(&[1, t, d], 1.0, 21);
    let dy = Tensor::random_seeded(&[1, t, d], 1.0, 22);
    let rows =
        |v: &[f32], a: usize, z: usize| Tensor::new(&[1, z - a, d], v[a * d..z * d].to_vec());

    let whole = |cell: &mut KronLstm| {
        cell.zero_grad(&gpu);
        let xg = GTensor::from_host(&gpu, &x);
        let mut y = GTensor::zeros(&gpu, &[1, t, d]);
        cell.forward(&gpu, &xg, &mut y, &tc);
        let mut dx = GTensor::zeros(&gpu, &[1, t, d]);
        cell.backward(&gpu, &xg, &GTensor::from_host(&gpu, &dy), &mut dx, &tc);
        let grads: Vec<f32> = cell
            .param_slots()
            .iter()
            .flat_map(|s| s.grad.to_host(&gpu).data)
            .collect();
        (y.to_host(&gpu).data, dx.to_host(&gpu).data, grads)
    };
    let (y1, dx1, g1) = whole(&mut cell);

    cell.zero_grad(&gpu);
    cell.set_carry(true);
    KronLstm::reset_state(&mut cell);
    let parts = [(0, cut), (cut, t)];
    let xs: Vec<GTensor<f32>> = parts
        .iter()
        .map(|&(a, z)| GTensor::from_host(&gpu, &rows(&x.data, a, z)))
        .collect();
    let mut y2 = Vec::new();
    for (xg, &(a, z)) in xs.iter().zip(&parts) {
        let mut y = GTensor::zeros(&gpu, &[1, z - a, d]);
        cell.forward(&gpu, xg, &mut y, &tc);
        y2.extend(y.to_host(&gpu).data);
    }
    KronLstm::reset_bptt(&mut cell);
    let mut dx2 = vec![0.0; t * d];
    for (xg, &(a, z)) in xs.iter().zip(&parts).rev() {
        let mut dx = GTensor::zeros(&gpu, &[1, z - a, d]);
        cell.backward(
            &gpu,
            xg,
            &GTensor::from_host(&gpu, &rows(&dy.data, a, z)),
            &mut dx,
            &tc,
        );
        dx2[a * d..z * d].copy_from_slice(&dx.to_host(&gpu).data);
    }
    let g2: Vec<f32> = cell
        .param_slots()
        .iter()
        .flat_map(|s| s.grad.to_host(&gpu).data)
        .collect();

    for (name, a, b) in [("y", &y1, &y2), ("dx", &dx1, &dx2), ("grads", &g1, &g2)] {
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = a
            .iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(
            worst < 1e-2 * scale,
            "{name}: worst {worst:.3e} on scale {scale:.3e}"
        );
    }
}

/// A cell that recomputes in backward what its frame leaves out gives the output and
/// gradients of one that saves it, bit for bit, across chunks and a carried state.
#[test]
fn kron_recompute_matches_saved() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let tc = test_cache(&gpu);
    let (t, cut, d, heads) = (150, 70, 32, 2);
    let mut cell = KronLstm::new_rand(&gpu, d, d, heads, 1.0);
    let x = Tensor::random_seeded(&[1, t, d], 1.0, 31);
    let dy = Tensor::random_seeded(&[1, t, d], 1.0, 32);
    let rows =
        |v: &[f32], a: usize, z: usize| Tensor::new(&[1, z - a, d], v[a * d..z * d].to_vec());
    let parts = [(0, cut), (cut, t)];

    let mut run = |recompute: bool| {
        cell.set_recompute(recompute);
        cell.zero_grad(&gpu);
        cell.set_carry(true);
        KronLstm::reset_state(&mut cell);
        let xs: Vec<GTensor<f32>> = parts
            .iter()
            .map(|&(a, z)| GTensor::from_host(&gpu, &rows(&x.data, a, z)))
            .collect();
        let mut y = Vec::new();
        for (xg, &(a, z)) in xs.iter().zip(&parts) {
            let mut yg = GTensor::zeros(&gpu, &[1, z - a, d]);
            cell.forward(&gpu, xg, &mut yg, &tc);
            y.extend(yg.to_host(&gpu).data);
        }
        KronLstm::reset_bptt(&mut cell);
        let mut dx = vec![0.0; t * d];
        for (xg, &(a, z)) in xs.iter().zip(&parts).rev() {
            let mut dxg = GTensor::zeros(&gpu, &[1, z - a, d]);
            cell.backward(
                &gpu,
                xg,
                &GTensor::from_host(&gpu, &rows(&dy.data, a, z)),
                &mut dxg,
                &tc,
            );
            dx[a * d..z * d].copy_from_slice(&dxg.to_host(&gpu).data);
        }
        let grads: Vec<f32> = cell
            .param_slots()
            .iter()
            .flat_map(|s| s.grad.to_host(&gpu).data)
            .collect();
        (y, dx, grads)
    };
    let saved = run(false);
    let rebuilt = run(true);
    assert_eq!(saved.0, rebuilt.0, "y");
    assert_eq!(saved.1, rebuilt.1, "dx");
    assert_eq!(saved.2, rebuilt.2, "grads");
}

/// The cell alone at the TinyStories backbone's shape, for profiling its kernels:
/// `nsys profile --trace=cuda <test binary> kron_kernel_timing --ignored`.
#[test]
#[ignore]
fn kron_kernel_timing() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    // KRON_TIMING_SHAPE=t,d,heads[,recompute] times another shape, e.g. the full
    // backbone's 2048,1280,16,1.
    let shape: Vec<usize> = std::env::var("KRON_TIMING_SHAPE")
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1024, 640, 8]);
    let (t, d, heads) = (shape[0], shape[1], shape[2]);
    let tc = TrainingCache::new(&gpu, t * 4 * d, t * 2 * heads, t * 4 * d);
    let mut cell = KronLstm::new_rand(&gpu, d, d, heads, 1.0);
    cell.set_recompute(shape.get(3) == Some(&1));
    let xg = GTensor::from_host(&gpu, &Tensor::random_seeded(&[1, t, d], 1.0, 21));
    let dy = GTensor::from_host(&gpu, &Tensor::random_seeded(&[1, t, d], 1.0, 22));
    let mut y = GTensor::zeros(&gpu, &[1, t, d]);
    let mut dx = GTensor::zeros(&gpu, &[1, t, d]);
    for _ in 0..std::env::var("KRON_TIMING_ITERS")
        .map(|v| v.parse().unwrap())
        .unwrap_or(500)
    {
        cell.forward(&gpu, &xg, &mut y, &tc);
        cell.backward(&gpu, &xg, &dy, &mut dx, &tc);
    }
    gpu.stream.synchronize().unwrap();
}

/// Registers and local memory (spills) of the kron kernels.
#[test]
#[ignore]
fn kron_kernel_resources() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    for name in [
        "kron_pack_mats",
        "kron_vd_dul",
        "kron_scan_fwd",
        "kron_scan_bwd",
        "kron_scan_fwd_cl",
        "kron_scan_bwd_cl",
        "kron_chunk_out",
        "kron_bwd_post",
    ] {
        let Some(f) = gpu.kernels.try_get(name) else {
            continue;
        };
        println!(
            "{name}: {} regs, {} B local",
            f.num_regs().unwrap(),
            f.local_size_bytes().unwrap()
        );
    }
}
