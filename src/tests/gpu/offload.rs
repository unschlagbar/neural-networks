use super::*;
use crate::tensor::Tensor;

/// Push `n` frames through `stack`, frame `i` filled with the value `i` at `lens[i]`
/// floats.
fn push_tagged(gpu: &Gpu, stack: &mut FrameStack, lens: &[usize]) {
    for (i, &len) in lens.iter().enumerate() {
        let mut f = stack.push(gpu, len * 4, true);
        let mut v = f.f32(gpu, &[len]);
        let tag = GTensor::from_host(gpu, &Tensor::new(&[len], vec![i as f32; len]));
        v.copy_from(gpu, &tag);
        stack.pushed(gpu);
    }
}

/// Pop every frame, checking each comes back as it was pushed.
fn pop_checked(gpu: &Gpu, stack: &mut FrameStack, lens: &[usize]) {
    for (i, &len) in lens.iter().enumerate().rev() {
        let mut f = stack.pop(gpu);
        let got = f.f32(gpu, &[len]).to_host(gpu);
        assert!(
            got.data.iter().all(|&v| v == i as f32),
            "frame {i} came back changed"
        );
        stack.popped(gpu);
    }
}

/// Regions are aligned and sequential, and a measuring frame sizes a layout exactly
/// as a real carve lays it out.
#[test]
fn carve_is_aligned_and_measurable() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let carve = |f: &mut Frame| {
        let a = f.f32(&gpu, &[3]);
        let b = f.bf16(&gpu, &[5, 7]);
        let c = f.slab(&gpu, &[2, 2], false);
        (a, b, c)
    };
    let mut m = Frame::measure();
    carve(&mut m);
    assert_eq!(m.bytes(), 2 * ALIGN + 16);

    let mut r = ResidentFrames::default();
    let mut f = r.push(&gpu, m.bytes());
    let (a, b, _) = carve(&mut f);
    let addr = |p: u64| p % ALIGN as u64;
    assert_eq!(addr(a.buf.device_ptr(&gpu.stream).0), 0);
    assert_eq!(addr(b.buf.device_ptr(&gpu.stream).0), 0);
    assert_eq!(f.bytes(), m.bytes());
}

/// A resident stack returns every frame intact, and a steady shape reuses the same
/// device addresses window after window.
#[test]
fn resident_frames_roundtrip_and_reuse() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let lens = [64, 65, 64, 30];
    let mut stack = FrameStack::default();
    let mut first = Vec::new();
    for window in 0..3 {
        push_tagged(&gpu, &mut stack, &lens);
        let FrameStack::Resident(r) = &stack else {
            unreachable!()
        };
        let addrs: Vec<u64> = r.bufs.iter().map(|b| b.device_ptr(&gpu.stream).0).collect();
        if window == 0 {
            first = addrs;
        } else {
            assert_eq!(addrs, first, "window {window} reallocated a frame");
        }
        pop_checked(&gpu, &mut stack, &lens);
    }
}

/// Frames pushed through the ring come back exactly, ragged sizes included, with
/// the compute stream kept busy so the hand-placed events are what orders the copies.
#[test]
fn offload_roundtrip_survives_contention() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let lens: Vec<usize> = (0..11).map(|i| 4096 + 37 * i).collect();
    let off = Offload::shared(&gpu, lens.iter().max().unwrap() * 4);
    let mut stack = FrameStack::Offload(off.clone());
    let busy = GTensor::zeros(&gpu, &[512, 512]);
    let mut sink = GTensor::uninit(&gpu, &[512, 512]);
    for _ in 0..2 {
        for (i, &len) in lens.iter().enumerate() {
            let mut f = stack.push(&gpu, len * 4, true);
            let mut v = f.f32(&gpu, &[len]);
            super::super::ops::matmul_nn_into(&gpu, &busy, &busy, &mut sink, 0.0);
            let tag = GTensor::from_host(&gpu, &Tensor::new(&[len], vec![i as f32; len]));
            v.copy_from(&gpu, &tag);
            stack.pushed(&gpu);
        }
        for (i, &len) in lens.iter().enumerate().rev() {
            super::super::ops::matmul_nn_into(&gpu, &busy, &busy, &mut sink, 0.0);
            let mut f = stack.pop(&gpu);
            let got = f.f32(&gpu, &[len]).to_host(&gpu);
            assert!(
                got.data.iter().all(|&v| v == i as f32),
                "frame {i} came back changed — cross-stream ordering is wrong"
            );
            stack.popped(&gpu);
        }
        assert_eq!(off.borrow().depth(), 0);
    }
    off.borrow().sync();
}

/// The last frames of a sweep are still in the ring when backward starts, so they
/// come back without a copy; every earlier one takes exactly one H2D.
#[test]
fn turnaround_frames_skip_the_upload() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let lens = [256; 8];
    let off = Offload::shared(&gpu, 256 * 4);
    let mut stack = FrameStack::Offload(off.clone());
    push_tagged(&gpu, &mut stack, &lens);
    pop_checked(&gpu, &mut stack, &lens);
    assert_eq!(off.borrow().loads, lens.len() - RING_SLOTS);
}

/// A sweep reserved with its frame count keeps its last `RING_SLOTS` frames in the
/// ring without a D2H, and they still pop with their contents.
#[test]
fn planned_tail_stays_in_the_ring() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let lens = [256, 128, 256, 64, 256, 200, 256, 32];
    let total: usize = lens.iter().map(|&l| align_up(l * 4)).sum();
    let off = Offload::shared(&gpu, 256 * 4);
    let mut stack = FrameStack::Offload(off.clone());
    for _ in 0..2 {
        off.borrow_mut().reset();
        off.borrow_mut().reserve(&gpu, lens.len(), total, 256 * 4);
        push_tagged(&gpu, &mut stack, &lens);
        pop_checked(&gpu, &mut stack, &lens);
    }
}

/// `reserve` sizes both sides once; a sweep inside the reservation grows neither.
#[test]
fn reserved_sweep_does_not_grow() {
    let Some(gpu) = crate::gpu::test_gpu() else {
        return;
    };
    let lens = [100, 300, 200, 300];
    let total: usize = lens.iter().map(|&l| align_up(l * 4)).sum();
    let off = Offload::shared(&gpu, 16);
    off.borrow_mut().reserve(&gpu, 0, total, 300 * 4);
    let (host, dev) = (off.borrow().host_bytes(), off.borrow().device_bytes());
    let mut stack = FrameStack::Offload(off.clone());
    for _ in 0..3 {
        off.borrow_mut().reset();
        push_tagged(&gpu, &mut stack, &lens);
        pop_checked(&gpu, &mut stack, &lens);
    }
    assert_eq!(off.borrow().host_bytes(), host, "host stack grew");
    assert_eq!(off.borrow().device_bytes(), dev, "ring grew");
}
