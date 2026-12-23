use super::*;
use crate::mix::stage_dir;
use crate::rng::Rng;
use crate::shard::Shard;

/// Bucketed reading hands back exactly the plan, in order, whether it runs
/// as one bucket or as one per record, repeats included.
#[test]
fn in_plan_order_follows_the_plan() {
    let dir = format!("{}/test-order", stage_dir());
    let mut readers = Vec::new();
    for s in 0..2 {
        let mut shard = Shard::create(&dir, &format!("s{s}")).unwrap();
        for i in 0..20 {
            shard
                .push(&Record::Doc {
                    text: format!("source {s} record {i} {}", "x".repeat(i)),
                })
                .unwrap();
        }
        readers.push(shard.into_reader().unwrap());
    }
    let mut plan: Vec<(usize, usize)> = (0..20).flat_map(|i| [(0, i), (1, i)]).collect();
    plan.extend([(1, 3), (0, 7)]);
    Rng::new(5).shuffle(&mut plan);
    let want: Vec<String> = plan
        .iter()
        .map(|&(s, i)| readers[s].get(i).unwrap().train_text())
        .collect();

    for bucket_bytes in [1, 64, 1 << 30] {
        let mut got = Vec::new();
        in_plan_order(&plan, &mut readers, bucket_bytes, |n, si, rec| {
            assert_eq!(si, plan[n].0);
            got.push((n, rec.train_text()));
            Ok(())
        })
        .unwrap();
        assert!(
            got.iter().enumerate().all(|(k, (n, _))| k == *n),
            "positions out of order"
        );
        assert_eq!(got.into_iter().map(|g| g.1).collect::<Vec<_>>(), want);
    }
    for r in readers {
        r.remove();
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir(stage_dir());
}
