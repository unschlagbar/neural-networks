use super::*;

use crate::gpu::{GTensor, ops};
use crate::tensor::Tensor;

/// Consecutive uploads must not corrupt each other's ids.
#[test]
fn uploads_do_not_clobber_each_other() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let rows = 64;
    let table = GTensor::from_host(
        &gpu,
        &Tensor::new(
            &[rows, 4],
            (0..rows).flat_map(|i| [i as f32; 4]).collect::<Vec<_>>(),
        ),
    );

    let mut ids = GroupIds::new(&gpu);
    let mut got = Vec::new();
    // Lists of differing lengths, so every upload writes a different prefix.
    let groups: Vec<Vec<u32>> = (0..8)
        .map(|g| {
            (0..(3 + g * 5))
                .map(|i| ((g * 7 + i) % rows) as u32)
                .collect()
        })
        .collect();

    let busy = GTensor::zeros(&gpu, &[512, 512]);
    let mut sink = GTensor::uninit(&gpu, &[512, 512]);

    for list in &groups {
        ids.upload(&gpu, &[list]);
        ops::matmul_nn_into(&gpu, &busy, &busy, &mut sink, 0.0);
        got.push(ops::embedding_gather_u32(
            &gpu,
            &table,
            &ids.list(0),
            list.len(),
            4,
        ));
    }

    for (list, out) in groups.iter().zip(&got) {
        let host = out.to_host(&gpu).data;
        for (row, &id) in list.iter().enumerate() {
            assert_eq!(
                host[row * 4],
                id as f32,
                "row {row} gathered id {} instead of {id} — a later upload clobbered it",
                host[row * 4]
            );
        }
    }
}

/// Several lists in one upload must come back at their own offsets.
#[test]
fn upload_packs_multiple_lists() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let mut ids = GroupIds::new(&gpu);
    let a: Vec<u32> = vec![5, 1, 9];
    let b: Vec<u32> = vec![7, 7];
    let c: Vec<u32> = vec![0, 3, 2, 8];
    ids.upload(&gpu, &[&a, &b, &c]);

    for (i, want) in [&a, &b, &c].iter().enumerate() {
        let host = gpu.stream.clone_dtoh(&ids.list(i)).expect("dtoh");
        assert_eq!(&host, *want, "list {i} came back wrong");
    }
}

fn rng() -> impl FnMut(usize) -> usize {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    move |n| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    }
}

/// The invariants the encoder and decoder rely on: every word lands in exactly one
/// group, a group holds one length only (so its rectangle has no padding), groups
/// run shortest first — group order fixes the order the per-group losses are summed
/// and the grads are scattered — and no rectangle exceeds the row cap.
#[test]
fn groups_partition_by_exact_length() {
    let mut rng = rng();
    let mut grouping = Grouping::new();
    for case in 0..500 {
        let lens: Vec<usize> = (0..rng(200) + 1).map(|_| rng(MAX_WORD_BYTES) + 1).collect();
        let max_rows = [0, 4, 17, 64, 2048][case % 5];
        grouping.build(&lens, max_rows);

        let mut seen = vec![false; lens.len()];
        let mut prev_tmax = 0;
        for g in 0..grouping.groups.len() {
            let grp = grouping.groups[g];
            assert!(grp.tmax >= prev_tmax, "case {case}: groups not ascending");
            prev_tmax = grp.tmax;
            assert!(
                max_rows == 0 || grp.rows() <= max_rows.max(grp.tmax as usize),
                "case {case}: group of {} rows over cap {max_rows}",
                grp.rows()
            );
            for &w in grouping.words(g) {
                assert!(!seen[w as usize], "case {case}: word {w} in two groups");
                seen[w as usize] = true;
                assert_eq!(
                    lens[w as usize] + 1,
                    grp.tmax as usize,
                    "case {case}: mixed lengths in one group"
                );
            }
        }
        assert!(seen.iter().all(|&s| s), "case {case}: word left out");
    }
}

/// Every rectangle `build` cuts is one `rectangles` lists, so the stacks prepared
/// for those (`Hierarchical::reserve_stacks`) are prepared for every group.
#[test]
fn rectangles_cover_every_group() {
    let cap = crate::config::GROUP_MAX_ROWS;
    let known: std::collections::HashSet<[usize; 2]> = rectangles(cap).into_iter().collect();
    let mut grouping = Grouping::new();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..200 {
        let n = 1 + (seed % WORDS_PER_SEQ as u64) as usize;
        let lens: Vec<usize> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // Short words dominate, as in text.
                1 + ((seed % 1000) as usize).pow(2) * MAX_WORD_BYTES / 1_000_000
            })
            .collect();
        grouping.build(&lens, cap);
        for g in &grouping.groups {
            let shape = [g.padded as usize, g.tmax as usize];
            assert!(
                known.contains(&shape),
                "group {shape:?} is not among the rectangles"
            );
        }
    }
}

/// A capped run is cut into full chunks of `cap / tmax` words, so every chunk of a
/// length has one shape; only the last is padded, up to a multiple of
/// `chunk / PAD_STEPS` words.
#[test]
fn cap_cuts_fixed_chunks() {
    let mut grouping = Grouping::new();
    // 41 three-byte words, tmax 4: chunks of 32 words, padding steps of 2.
    grouping.build(&[3; 41], 128);
    let words: Vec<u32> = grouping.groups.iter().map(|g| g.words).collect();
    let padded: Vec<u32> = grouping.groups.iter().map(|g| g.padded).collect();
    assert_eq!(words, vec![32, 9]);
    assert_eq!(padded, vec![32, 10]);
    assert_eq!(grouping.slots, (32 + 10) * 4);
}
