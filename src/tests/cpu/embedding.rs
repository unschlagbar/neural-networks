use super::*;

#[test]
fn gather_and_scatter_add() {
    let (vocab, dim) = (5, 3);
    let mut emb = Embedding::new(vocab, dim);
    let ids = [1usize, 3, 1]; // id 1 appears twice -> its grad should sum

    let out = emb.forward(&ids);
    // Rows must equal the gathered table rows.
    for (r, &id) in ids.iter().enumerate() {
        assert_eq!(
            &out.data[r * dim..(r + 1) * dim],
            &emb.table.data[id * dim..(id + 1) * dim]
        );
    }

    // Upstream grad of all-ones: id 1 gets +2 per element, id 3 gets +1.
    let dy = Tensor::new(&[3, dim], vec![1.0; 3 * dim]);
    emb.backward(&dy);
    for k in 0..dim {
        assert_eq!(emb.dtable.data[1 * dim + k], 2.0);
        assert_eq!(emb.dtable.data[3 * dim + k], 1.0);
        assert_eq!(emb.dtable.data[0 * dim + k], 0.0);
    }
}

/// FD check: gather grad through a scalar loss L = Σ (out ⊙ G).
#[test]
fn grad_matches_finite_difference() {
    let (vocab, dim) = (6, 4);
    let mut emb = Embedding::new(vocab, dim);
    let ids = [2usize, 5, 2, 0];
    let g = Tensor::random(&[ids.len(), dim], 1.0);

    let out = emb.forward(&ids);
    let _ = out;
    emb.backward(&g);
    let dtable = emb.dtable.clone();

    let loss = |emb: &mut Embedding| -> f32 {
        let o = emb.forward(&ids);
        o.data.iter().zip(&g.data).map(|(a, b)| a * b).sum()
    };
    let eps = 1e-3;
    for i in 0..emb.table.data.len() {
        let orig = emb.table.data[i];
        emb.table.data[i] = orig + eps;
        let lp = loss(&mut emb);
        emb.table.data[i] = orig - eps;
        let lm = loss(&mut emb);
        emb.table.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (num - dtable.data[i]).abs() < 1e-3,
            "dtable[{i}] {num} vs {}",
            dtable.data[i]
        );
    }
}
