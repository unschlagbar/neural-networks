use super::*;

/// Triple-nested reference multiply with explicit transpose flags.
fn naive(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], at: bool, bt: bool) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                let av = if at { a[p * m + i] } else { a[i * k + p] };
                let bv = if bt { b[j * k + p] } else { b[p * n + j] };
                acc += av * bv;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn assert_close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }
}

#[test]
fn nn_matches_naive() {
    let (m, k, n) = (3, 4, 5);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let got = a.matmul(&b);
    assert_close(&got.data, &naive(m, k, n, &a.data, &b.data, false, false));
}

#[test]
fn nt_matches_naive() {
    // A(M×K), B(N×K) -> A·Bᵀ (M×N)
    let (m, k, n) = (3, 4, 5);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[n, k], 1.0);
    let got = a.matmul_nt(&b);
    assert_close(&got.data, &naive(m, k, n, &a.data, &b.data, false, true));
}

#[test]
fn tn_matches_naive() {
    // A(K×M), B(K×N) -> Aᵀ·B (M×N)
    let (m, k, n) = (3, 4, 5);
    let a = Tensor::random(&[k, m], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let got = a.matmul_tn(&b);
    assert_close(&got.data, &naive(m, k, n, &a.data, &b.data, true, false));
}

#[test]
fn nn_blocked_and_remainder() {
    // M = 10 = 2·MR + 2: exercises both the MR-blocked body and the tail.
    let (m, k, n) = (10, 7, 6);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    assert_close(
        &a.matmul(&b).data,
        &naive(m, k, n, &a.data, &b.data, false, false),
    );
}

#[test]
fn nn_full_register_tiles() {
    let (m, k, n) = (19, 11, 43);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    assert_close(
        &a.matmul(&b).data,
        &naive(m, k, n, &a.data, &b.data, false, false),
    );
}

#[test]
fn tn_blocked_and_remainder() {
    let (m, k, n) = (10, 7, 6); // A is K×M
    let a = Tensor::random(&[k, m], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    assert_close(
        &a.matmul_tn(&b).data,
        &naive(m, k, n, &a.data, &b.data, true, false),
    );
}

/// Large enough to take both parallel paths: the row split and, with two
/// rows, the K split.
#[test]
fn parallel_paths_match_naive() {
    for (m, k, n) in [(203, 61, 47), (2, 4099, 97)] {
        let a = Tensor::random(&[m, k], 1.0);
        let b = Tensor::random(&[k, n], 1.0);
        let want = naive(m, k, n, &a.data, &b.data, false, false);
        let close = |got: &[f32]| {
            for (x, y) in got.iter().zip(&want) {
                assert!((x - y).abs() < 1e-3 * y.abs().max(1.0), "{x} vs {y}");
            }
        };
        let mut c = vec![1.0; m * n];
        Gemm::new(m, k, n).nn(&a.data, &b.data, &mut c, 0.0);
        close(&c);
        let bt = Tensor::random(&[n, k], 1.0);
        let mut c = vec![0.0; m * n];
        Gemm::new(m, k, n).nt(&a.data, &bt.data, &mut c, 0.0);
        let want_nt = naive(m, k, n, &a.data, &bt.data, false, true);
        for (x, y) in c.iter().zip(&want_nt) {
            assert!((x - y).abs() < 1e-3 * y.abs().max(1.0), "nt {x} vs {y}");
        }
        let at = Tensor::random(&[k, m], 1.0);
        let mut c = vec![0.0; m * n];
        Gemm::new(m, k, n).tn(&at.data, &b.data, &mut c, 0.0);
        let want_tn = naive(m, k, n, &at.data, &b.data, true, false);
        for (x, y) in c.iter().zip(&want_tn) {
            assert!((x - y).abs() < 1e-3 * y.abs().max(1.0), "tn {x} vs {y}");
        }
    }
}

#[test]
fn beta_accumulates() {
    let (m, k, n) = (2, 3, 2);
    let a = Tensor::random(&[m, k], 1.0);
    let b = Tensor::random(&[k, n], 1.0);
    let mut c = Tensor::zeros(&[m, n]);
    Gemm::new(m, k, n).nn(&a.data, &b.data, &mut c.data, 0.0);
    Gemm::new(m, k, n).nn(&a.data, &b.data, &mut c.data, 1.0); // add a second time
    let single = a.matmul(&b);
    let doubled: Vec<f32> = single.data.iter().map(|x| 2.0 * x).collect();
    assert_close(&c.data, &doubled);
}
