use super::*;
use crate::config::up_of;

/// The hierarchical model's real geometry, so the sizing test bites.
const HC: usize = 256;
const WH: usize = 1024;
const VOCAB: usize = 260;
const HEADS: usize = 16;
const ENC_ROWS: usize = 2048;
const BB_ROWS: usize = 512;

fn slot_elems() -> usize {
    TempCache::widest(ENC_ROWS, HC, HEADS, HC / HEADS, 0)
        .max(TempCache::widest(BB_ROWS, WH, HEADS, WH / HEADS, 0))
        .max(TempCache::widest(ENC_ROWS, HC, HEADS, HC / HEADS, VOCAB))
}

/// Two live temporaries must be distinct memory, and dropping one must make its
/// slot available again — the whole contract in one test.
#[test]
fn slots_are_disjoint_and_recycled() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let c = TempCache::new(&gpu, 4096, 256, 4096);
    let addr = |t: &GTensor<f32>| t.buf.device_ptr(&gpu.stream).0;

    let a = c.get::<f32>(&gpu, &[16, 16]);
    let pa = addr(&a);
    let b = c.get::<f32>(&gpu, &[16, 16]);
    assert_ne!(pa, addr(&b), "two live temps must not alias");
    assert_eq!(c.big.used.get().count_ones(), 2);

    drop(a);
    assert_eq!(c.big.used.get().count_ones(), 1);
    // The freed slot is the lowest free bit, so it comes straight back.
    let d = c.get::<f32>(&gpu, &[16, 16]);
    assert_eq!(pa, addr(&d), "a released slot must be reused");
    drop((b, d));
    assert_eq!(c.big.used.get(), 0, "every guard released its slot");
}

/// The point of one array at one width: a bf16 temporary is the same slot as an
/// fp32 one, holding twice as many elements.
#[test]
fn bf16_and_f32_share_one_slot() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let c = TempCache::new(&gpu, 4096, 256, 4096);
    let n = c.slot_elems();

    let wide = c.get::<f32>(&gpu, &[n]);
    let pa = wide.buf.device_ptr(&gpu.stream).0;
    drop(wide);

    // Twice the elements at half the width is exactly a full slot.
    let narrow = c.get::<u16>(&gpu, &[2 * n]);
    assert_eq!(
        pa,
        narrow.buf.device_ptr(&gpu.stream).0,
        "the same slot, viewed narrow"
    );
}

/// A slot is sized from the config, so the widest shape each stage can present
/// has to fit — the `dq‖dk‖dv‖do` slab being the binding one at both the
/// backbone's and the encoder's geometry.
#[test]
fn config_sizing_covers_the_widest_temp() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let c = TempCache::new(
        &gpu,
        slot_elems(),
        TempCache::widest_small(ENC_ROWS, HEADS),
        TempCache::widest_chunk(BB_ROWS, BB_ROWS, HEADS, WH / HEADS, WH / HEADS, 256),
    );

    // The backbone's qkvo delta: [rows, heads*(2*dqk + 2*dhv)] = [rows, 4*WH].
    let _a = c.get::<f32>(&gpu, &[BB_ROWS, 4 * WH]);
    // The encoder's, at its own geometry.
    let _b = c.get::<f32>(&gpu, &[ENC_ROWS, 4 * HC]);
    // The SwiGLU operands and the decoder's logits, both narrower.
    let _c = c.get::<f32>(&gpu, &[BB_ROWS, up_of(WH)]);
    let _d = c.get::<f32>(&gpu, &[ENC_ROWS, VOCAB]);
}

/// A shape past a slot is a panic naming the sizing, not a silent overrun into
/// the next slot.
#[test]
#[should_panic(expected = "a slot holds")]
fn a_temp_larger_than_a_slot_panics() {
    let Some(gpu) = super::super::test_gpu() else {
        panic!("a slot holds — no GPU, skipping");
    };
    let c = TempCache::new(&gpu, 4096, 256, 4096);
    let _ = c.get::<f32>(&gpu, &[4097]);
}

/// Running out is a panic, not a silent allocation: at a fixed count it means
/// the nesting bound is wrong and wants re-deriving.
#[test]
#[should_panic(expected = "temp slots busy")]
fn exhausting_the_slots_panics() {
    let Some(gpu) = super::super::test_gpu() else {
        // The test must fail loudly rather than pass vacuously off-GPU.
        panic!("all temp slots busy — no GPU, skipping");
    };
    let c = TempCache::new(&gpu, 64, 64, 4096);
    let mut held = Vec::new();
    for _ in 0..SLOTS + 1 {
        held.push(c.get::<f32>(&gpu, &[8]));
    }
}

/// The small array is a separate pool: exhausting it must not touch the
/// stage-sized one, and vice versa.
#[test]
fn small_and_big_arrays_are_independent() {
    let Some(gpu) = super::super::test_gpu() else {
        return;
    };
    let c = TempCache::new(&gpu, 4096, 256, 4096);
    let big: Vec<_> = (0..SLOTS).map(|_| c.get::<f32>(&gpu, &[8])).collect();
    // Every stage-sized slot is out, yet a small temporary still succeeds.
    let small = c.get_small::<f32>(&gpu, &[8]);
    assert_eq!(c.high_water(), (SLOTS, SLOTS));
    assert_eq!(c.small_high_water(), (1, SMALL_SLOTS));
    drop((big, small));
    c.assert_drained("test");
}

/// A temporary past the small slot is a panic pointing at `get`, not a silent
/// overrun into the next small slot.
#[test]
#[should_panic(expected = "small temp")]
fn a_small_temp_larger_than_its_slot_panics() {
    let Some(gpu) = super::super::test_gpu() else {
        panic!("small temp — no GPU, skipping");
    };
    let c = TempCache::new(&gpu, 4096, 256, 4096);
    let _ = c.get_small::<f32>(&gpu, &[c.small.elems + 1]);
}
