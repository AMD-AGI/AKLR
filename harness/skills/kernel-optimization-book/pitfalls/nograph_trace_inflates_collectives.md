---
title: "A collective's trace time includes each GPU's wait for the others; with CUDA graphs off the wait is expected to grow"
kind: pitfall
scope: [per-kernel tables from multi-GPU traces, aiter's custom allreduce kernels and the allreduce fused with RMSNorm]
gens: [gfx950]
flydsl: 0.3.2
basis: source-semantics
sources:
  - "ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:161"
  - "ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:1945"
---

# A collective's trace time includes the wait for the other GPUs

## Symptom

A per-kernel table from a multi-GPU trace puts a large share of the step on the allreduce
(`cross_device_reduce_1stage`, `allreduce_fusion_kernel_1stage` and the like); the in-kernel wait can give its per-call
times a long tail (inferred from the source, not measured). The sum alone does not show that communication dominates or that
the kernel is slow. A compute kernel's long tail in the same trace is a different case
(`../moe/grouped_measurement.md` §3).

## Root cause

- aiter's one-stage allreduce kernels, the one fused with RMSNorm, and `cross_device_reduce_2stage` (and its
  write-mode variant) spin in-kernel until every GPU's flag has arrived, at least once per call (S1–S4).
- So one GPU's duration includes the wait for the latest GPU: lateness elsewhere is billed to its allreduce.
- Without CUDA graphs (common for per-kernel tables, `profiler_misses_kernels.md`) the ranks drift by their launch
  jitter and the wait grows (inferred). With graphs on, device-side skew (uneven EP expert loads, a slower GPU) is
  still billed the same way.

## How to detect

- Read the per-call distribution, not the sum: a median near the kernel timed alone at the same size, under a far
  longer tail, is waiting.
- Group calls by message size (`Input Dims`) first: speculative decoding runs the draft's and the verify's sizes.
- With a trace of every rank, take each call's minimum over the ranks: the last GPU to arrive waited least.

## Fix or workaround

- Report median × calls per message size beside the sum; if one rank is late at every call, it is an upper bound.
- Drop the gap between sum and median × calls as host jitter only after a graphs-on step, or the per-call minimum
  over ranks, shows the skew is on the host; device-side skew is paid in deployment too. Do not move it to another
  kernel.
- Before working on the allreduce, time it alone at the deployment's size and GPU count
  (`op_tests/multigpu_tests/test_custom_allreduce.py`, `test_fused_ar_rms.py` in aiter); work on it only when
  that time is large.

## Scope

aiter's custom allreduce kernels (S1–S4); an EP dispatch or combine kernel polling other GPUs' flags likewise
(`../communication/ep_dispatch_combine.md`). RCCL's kernels were not read: check them the same way.

## Evidence

- S1 ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:179 `start_sync` spins until every rank's flag for this workgroup index has arrived (written at :174)
- S2 ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:231 `end_sync` spins the same way; `cross_device_reduce_1stage` calls both (:405, :480)
- S3 ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:1979 `allreduce_fusion_kernel_1stage` calls `start_sync`, and `end_sync` at :2059
- S4 ROCm/aiter@dbd8bf5:csrc/include/custom_all_reduce.cuh:518 `cross_device_reduce_2stage` calls `start_sync`, and `end_sync` between its stages (:554); the write-mode variant (:569) calls `end_sync` at :618 and :672
