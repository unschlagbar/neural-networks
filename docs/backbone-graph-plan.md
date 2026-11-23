# One CUDA graph for the whole backbone

Status: BUILT 2026-11-22 (`Hierarchical::sweep_plan` / `run_sweep`, `graph::Sweep`, `Offload` dry mode, `sweep_begin` / `sweep_end`, D2H skipped for the last `RING_SLOTS` frames). Bit-identical to per-block graphs (20 stateful and 30 stateless windows). Per 48 windows: `cuGraphLaunch` 13,248 -> 807, `cuEventRecord` 39,370 -> 8,000, `cuStreamWaitEvent` 36,429 -> 4,924, D2H calls 9,120 -> 1,749. Wall clock and host CPU time unchanged (0.452 s/window, ~49 CPU-s per 51 s): the host's time is in ~11k eager encoder/decoder `cuLaunchKernel` calls per window, which spin on a full launch queue. Still open: P4 (restage in the step; the forward after each step runs per-block).

The rest of this file is the plan as written before building it.

## What runs today, per window

`Hierarchical::run_window` does five phases. Only phases 2 and 4 are the backbone.

1. Encoder forward (eager, data-dependent groups).
2. **Backbone forward** (`backbone_forward`):
   - `bb_front` GEMM `[dw, hc] -> [dw, wh]`.
   - Host work: `backbone_spans`, `reserve_offload` (grows the ring or the host stack only when a window is larger than any before; that path synchronizes).
   - `upload_resets`: one memset of the reset mask, then one `memset_d32` per document start. The number of launches depends on the data.
   - Per block: `set_carry`, `reset_state` or `reset_caches` (host flags only).
   - For each of the 4 spans (1024 words): `set_span_resets` (host), then 48 `Block::forward` calls.
   - `bb_back` GEMM.
3. Decoder forward and backward (eager, groups). Ends with `clone_dtoh` of the loss, the window's one host sync.
4. **Backbone backward** (`backbone_backward`): `bb_back` backward, then the spans in reverse. Before the first one, `reset_bptt` on every block. Then `set_span_resets` and 48 `Block::backward` calls per span, and finally `bb_front` backward.
5. Encoder backward (eager). Every `BATCH_SIZE` windows the optimizer steps.

### Between two graph launches (one block call)

Forward, `Block::forward`:

| step | host work | CUDA calls |
|---|---|---|
| `frames.push` | pick a ring slot (`victim`), host-stack bookkeeping | `cuStreamWaitEvent(compute, slot.ev)` if a D2H may still read that slot |
| `graph_plan` | hash about 20 `u64` parts | none |
| replay | `cell.replayed` | `cuGraphLaunch` |
| `frames.pushed` | host bookkeeping | `cuEventRecord(handoff, compute)`, `cuStreamWaitEvent(xfer, handoff)`, `cuMemcpyDtoHAsync` (the frame, about 9 MB, or more in an FFN-recompute block), `cuEventRecord(slot.ev, xfer)` |

So each forward block call is 1 graph launch plus 4 to 5 driver calls. Over 192 forward calls per window that is about 1000 calls.

Backward, `Block::backward`:

| step | host work | CUDA calls |
|---|---|---|
| `frames.pop` | find the slot holding the frame; if none, load it | per load: `cuEventRecord`, `cuStreamWaitEvent`, `cuMemcpyHtoDAsync`, `cuEventRecord`. Then `cuStreamWaitEvent(compute, slot.ev)`, plus prefetch loads for up to `RING_SLOTS - 1` frames below |
| replay | `cell.replayed` (moves `carry_dstate`/`dstate_spare`) | `cuGraphLaunch` |
| `frames.popped` | host bookkeeping | none |

## Problems in the way of one graph

**P1. Copies live on a second stream.** Capture handles that: an event recorded on the compute stream and waited on by `xfer` pulls `xfer` into the capture, and memcpy to pinned host memory is a legal node. But every forked stream must rejoin before `cuStreamEndCapture`, so **every graph boundary is a join between compute and copies**. With one graph per span, compute would wait for the whole D2H backlog four times per window, and the forward would lose its compute/PCIe overlap. That means graph the whole sweep, not span by span.

**P2. The end-of-graph join exposes the last D2H copies.** Fix: the last `RING_SLOTS` frames of the forward never leave the ring (the backward pops them first, and `pop` already finds them in their slots), so their D2H is not needed at all. Skipping it costs nothing and makes the join free. This is worth doing even without graphs: it saves 3 frame copies per window on the PCIe-bound path.

**P3. Host-side state the calls advance.** A replay must leave the host state as if the calls had run: the offload host stack (`frames`, `slot.holds`, `open`), and the mLSTM's `carry_dstate`/`dstate_spare` swap (`replayed`). Options: run the bookkeeping without the CUDA calls (`Offload` in a "plan only" mode), or snapshot the state after the capture and restore it on replay. The pattern is identical in every full window, so the snapshot is the simpler one.

**P4. The first forward after an optimizer step runs eagerly.** It restages the bf16 weight caches (casts, `b_valid`), host-side conditional work inside `Block::forward`. Fix: restage every backbone weight right after `step` (one batch of cast launches), so the forward never restages and its graph never depends on the weight generation.

**P5. Windows that differ.**
- Fresh vs resumed window: `carry_state` is `None` vs `Some` at span 0, which means other kernels. That gives 2 variants of the forward graph; both stay stable now that a reset keeps its buffers (`state_spare`).
- Short windows (end of a file): different span count or length. They run eagerly, as the per-block graphs already do.
- Document resets: device mask, already graph-safe. The data-dependent memsets of `upload_resets` stay outside, before the launch.

**P6. Graph size.** About 48 × 4 × 28 = 5.4k nodes forward and about 7k backward, plus copy and event nodes. Instantiation is once per variant (maybe 10-50 ms); the exec holds device memory for the node parameters. With the eviction in `graph.rs` that stays bounded.

**P7. Verification.** A capture runs the full host side once. At `VERIFY_EVERY = 64` that is cheap. Hashing 12k nodes is a few ms each time.

## What it would buy

- GPU: the launch gap between consecutive block graphs plus the cross-stream event latency. Estimate 1-4 ms/window (under 1%). **Measure first:** nsys, gaps between `cuGraphLaunch` kernels in the backbone phases.
- Host: the backbone's ~2300 driver calls and 384 host bodies per window drop to 2 launches. CPU% only falls if the host then waits blocking (it spins today because the launch queue is full).

## Order

1. Measure (nsys): gaps between block graphs, and host time in phases 2 and 4.
2. P2, skipping the last frames' D2H (useful on its own).
3. P4, restaging in the step.
4. P3, offload "plan only" mode or snapshot/restore.
5. Capture the forward sweep, then the backward sweep, as `GraphCache` keys of their own (`(variant, span lengths)`), with block graphs kept as the fallback.

## Found on the way (not graph-related)

- `state_slot_copy3` costs 11 µs per block call (carry state into slot 0 or NC, final state out). The dC-scan kernels could read the carried state and write the final state directly, removing those launches.
- `fw_parallel` (47 µs) has not had the `bw_parallel` treatment yet: register-owned accumulators, register prefetch.
- `bw_dqn` (12.8 µs) could be folded into `mlstm_bw_dC_scan`'s row-scalar staging.
