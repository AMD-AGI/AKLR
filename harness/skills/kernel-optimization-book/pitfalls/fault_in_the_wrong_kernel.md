---
title: "A GPU memory access fault names the kernel that faulted, not the one that wrote out of bounds"
kind: pitfall
scope: [runs of many kernels (a server, an e2e step) with FlyDSL kernels whose buffer descriptors are wider than their buffers]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (written int32 words and host launch times on MI355X, run again on a second GPU); the Symptom and the Unverified records rest on one server's field records
sources:
  - "ROCm/FlyDSL@dd8373349:kernels/common/buffer_ops.py:338"
  - "ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:287"
  - cases/fused_moe_shuffled_16x16.md
---

# A fault in the wrong kernel

## Symptom

`Memory access fault by GPU node-<n>` in a run of many kernels, with a pattern that does not fit one faulty kernel.
In the case recorded (a GLM-5.2 server, four tensor-parallel ranks): all ranks faulted at once at page-aligned
addresses that differed between ranks; it did not reproduce in isolation, and 4096-element canaries caught nothing
*(field, E2)*; guard bands and initialising a suspect table changed nothing; with a host sync after each launch, the
launch the order of launches had blamed returned cleanly.

## Root cause

A buffer access lands past the end of its buffer, inside another live allocation, because the descriptor's bound is
larger than the buffer. The writing kernel exits cleanly; a later kernel that reads the corrupted value (as an index,
say) faults, and the fault names that later kernel.

- FlyDSL's `make_buffer_tensor` bounds nothing by default (`num_records = 0xFFFFFFFF`,
  `../flydsl/language/limits.md` § By design; `../flydsl/gemm.md` § correctness §6).
- aiter's vendored `buffer_ops.create_buffer_resource(t, max_size=False)` bounds nothing, silently: its size probe's
  cast of the `!fly.memref` to `MemRefType` fails even for a static type, so it uses 0xFFFFFFFF (S3; FlyDSL's
  repository copy reads the same in source, S1, not run here). 6 of 6 stores past a 1024-int32 view landed, on 1-D and
  2-D views, static or layout-dynamic, and on a torch tensor passed directly; with `num_records_bytes=` 0 of 6. The wheel's `fx.rocdl.make_buffer_tensor(t,
  max_size=False)` bounds by `cosize(layout)` (S2), 0 of 6; its default `max_size=True` 6 of 6 *(field, E6)*. On
  another aiter or FlyDSL version, run six stores past a view's end before relying on either.
- aiter's baseline FlyDSL MoE sorter (`flydsl_moe_sorting_fwd`) wrote nothing into a 4096-word tail past its outputs
  (capacities 48, 84, 128 and 256, repeated or distinct ids) *(field, E7)*, a tail that does not see an index jumping
  farther; the recorded write came from another sorter (§ Unverified records).

## How to detect

- **Attribute with a host sync, not with the order of launches.** After each launch outside graph capture, call
  `torch.cuda.synchronize()` and print `ok` with the launch's name; the suspect is the last launch with no `ok`
  after it. Skip the sync while `torch.cuda.is_current_stream_capturing()` is true.
- **`AMD_SERIALIZE_KERNEL=3` serializes eager launches only.** An eager launch of a 1 ms sleep kernel returned after
  680 µs with it against 2.8 µs without; a graph replay returned in 3.0 µs with it *(field, E8)*. Kernels inside a
  captured graph are not serialized, and the last printed launch says nothing about them. Test it by the host time
  of one long launch with and without the variable, not by wall time (a GPU-bound eager run showed no
  difference, 1.7%, although every launch blocked) *(field, E8)*. For a graph-captured step, run it outside capture with a sync after each launch.
- **When every kernel returns `ok`, look for the write.** Put poison words after each buffer and check them after
  the kernel; print how many buffers the probe checked (fewer than intended reports a false clean). A canary next to
  the buffer misses an index that jumps far.
- **Give the probe the inputs the deployment makes.** In the recorded case only repeated expert ids within a token
  triggered the write. `torch.topk` repeated no id in a row at any shape measured, even on all-equal scores *(field, E9)*, so a probe
  built on it cannot reach that trigger. `torch.randint(0, E, (tokens, k))` repeats with probability
  1 − ∏_{i<k}(E−i)/E (10.1% of tokens at E=256, k=8) *(field, E9)*; at small token counts check the batch holds a
  repeated row. Better, build the probe from the ids the deployment sees, padded graph rows included.
- Remove the probes before timing anything (`../gemm/correctness.md` §6).

## Fix or workaround

- Bound every access whose index comes from data with the buffer's real size (`num_records_bytes=`, may be a runtime
  value), as `../gemm/correctness.md` §6 describes; derive it from traced arguments (`../flydsl/gemm.md`
  § correctness §6). With the helper of S1 or S3, `max_size=False` is not enough (E6).
- Prove the bound works: feed an out-of-bounds input and check the write lands before the change and is dropped
  after. In-bounds stores write the same words either way, so a passing accuracy test proves nothing; check poison
  words far from the buffer too (unbounded, stores at 2^20 words past the end landed; bounded, constant or runtime
  i32, none did). The bound is per dword: a 4 × i32 store straddling the end kept its 2 in-bounds words
  *(field, E10)*.
- A masked store needs a real bound: aiter's `buffer_store(mask=...)` moves a masked-off store to byte offset
  0x7FFFFFFF, inside the default 0xFFFFFFFF bound, so it lands 2 GiB past the base. An element-index sentinel
  (`ptr_store` at element 0x7FFFFFFF, the baseline sorter's drop idiom) wrote nothing even unbounded, its byte offset
  being past 0xFFFFFFFF *(field, E10)*.

## Scope

- Recorded once, 2026-09, MI355X: aiter's FlyDSL MoE sorting kernel in a GLM-5.2 TP4/EP4 sglang server. S1 and S2
  are read from FlyDSL `v0.3.2` source, S3 from the baseline aiter; E6–E10 ran on probe kernels and the baseline
  sorter (FlyDSL 0.5.0, aiter a6c759b1f).
- Applies to any store or load through a descriptor wider than its buffer, in any kernel of the run.

## Unverified records

Recorded once, no test case; measure before acting.

- Root cause, recorded case: a FlyDSL MoE sorting kernel from a tuning run wrote its row-inverse table 5 int32 past
  its end at capacities 48 and 84 when rows carried repeated expert ids, as padding a batch to the graph size leaves
  *(field, E3)*.
- `AMD_SERIALIZE_KERNEL=3` moved the crash later without lengthening the run *(field, E4)*, consistent with E8.
- With the bound, the canary probe was clean on 350 of 350 *(field, E3)* and two server runs went 342 decode batches
  without a fault *(field, E5)*; a clean server run is weaker evidence than the probe.

## Evidence

- E2 [2026-09, gfx950, FlyDSL ?, N=?, isolated MoE runs] eight shapes, 257 and 258 experts, 300 mixed rounds and memory pressure: no fault; 4096-element tail canaries could not catch the far index
- E3 [2026-09, gfx950, FlyDSL ?, N=350, canary probe over 350 cases] row-inverse table written 5 int32 past its end at capacity 48 and 84 with repeated expert ids inside the token count; out of bounds on 4 of 4 such cases before the descriptor bound, 350 of 350 clean after (GLM-5.2 MoE sorting, FlyDSL)
- E4 [2026-09, gfx950, FlyDSL ?, N=?, server run with AMD_SERIALIZE_KERNEL=3] the fault came later than without it, and wall time did not grow
- E5 [2026-09, gfx950, FlyDSL ?, N=2, e2e server runs P/B/B/P with the fix] 0 memory access faults over 342 decode batches in each run (GLM-5.2 TP4/EP4 decode)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, int32 words changed in a zeroed allocation past a 1024-int32 view and `num_records` read from the descriptor, 3 calls per run, run again on a second GPU] 6 scalar stores past the end through aiter `create_buffer_resource(max_size=False)`: `num_records` 4294967295, 6 of 6 landed on 1-D and 2-D views, static (`flyc.from_dlpack`), layout-dynamic, and a torch tensor passed directly; with `num_records_bytes=4096`: 0 of 6; wheel `make_buffer_tensor(max_size=False)`: 0 of 6; its default `max_size=True`: 6 of 6; control, in-bounds stores through the bounded descriptor: 6 of 6 (FlyDSL probe kernel, n=1024 int32) check: checks/pitfalls__fault_in_the_wrong_kernel__01_root_cause/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, poison int32 words changed in a 4096-word tail past each output, 4 seeds per run, run again on a second GPU] aiter `flydsl_moe_sorting_fwd`, capacity 48/84/128/256 with device token count 43/79/123/251, 257 experts, top-9, unit 32, ids from `torch.randint` (repeats within a token) or `torch.topk` (distinct): 0 words changed at each of the 8 places; control, `num_valid_ids` written: 6112–8224 (baseline FlyDSL MoE sorter) check: checks/pitfalls__fault_in_the_wrong_kernel__01_root_cause/check_2.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11 ROCm, N=3, host perf_counter around launches of a 1 ms sleep kernel, 20 launches per round, child processes with `AMD_SERIALIZE_KERNEL=3` or unset in paired rounds, control unset against unset again 1.000, run again on a second GPU] host time inside one launch call: eager 679.7 µs with the variable, 2.8 µs without; graph replay 3.0 µs with, 4.1 µs without; wall time set against unset, host work between launches: eager 1.68×, graph 0.998 (no difference); GPU-bound: eager 1.017 (no difference), graph 1.000 (torch.cuda._sleep kernel, eager and CUDA graph) check: checks/pitfalls__fault_in_the_wrong_kernel__02_how_to_detect/check_1.py
- E9 [2026-11, gfx950 (MI355X), torch 2.11 ROCm, N=3, fraction of tokens whose k ids hold a repeat, run again on a second GPU] `torch.topk` on randn scores and on all-zero scores: 0 at every shape; `torch.randint`: 0.101 (E=256, k=8, 4096 tokens), 0.104 (E=257, k=8, 4096), 0.212 (E=64, k=6, 4096), 0.124 (E=8, k=2, 4096), 0.180 (E=128, k=8, 64 tokens); the formula 1 − ∏_{i<k}(E−i)/E gives 0.105, 0.104, 0.215, 0.125, 0.200 check: checks/pitfalls__fault_in_the_wrong_kernel__02_how_to_detect/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, nonzero int32 words in a zeroed allocation larger than the view (n + 2^20 + 4096 words; over 2 GiB for the masked store, over 8 GiB for the element sentinel), 3 calls per run, run again on a second GPU] words written outside a 1024-int32 view through aiter `create_buffer_resource` without a bound: 6 scalar stores at n..n+5: 6; at n+2^20: 6; a 4 × i32 store at n−2: 2 (and 2 inside); `buffer_store(mask=False)` (byte offset 0x7FFFFFFF): 2; with `num_records_bytes` as a constant or a runtime i32 argument: 0 on each, the vector's 2 inside words kept; 6 stores at n−6..n−1: 6 inside, 0 outside, either way; `make_buffer_tensor` (`max_size=True` or `False`) + `ptr_store` at element 0x7FFFFFFF: 0 anywhere (one-wave FlyDSL probe kernel) check: checks/pitfalls__fault_in_the_wrong_kernel__03_fix_or_workaround/check_1.py
- S1 kernels/common/buffer_ops.py:343 at ROCm/FlyDSL dd8373349: `max_size=False` without `num_records_bytes` falls back to `0xFFFFFFFF` when the size probe fails (:347)
- S2 python/flydsl/expr/rocdl/universal.py:287 at ROCm/FlyDSL dd8373349: `max_size=False` bounds by `cosize(layout)`
- S3 aiter/ops/flydsl/kernels/buffer_ops.py:373 at ROCm/aiter dbd8bf5: the same fallback to `0xFFFFFFFF` (:376)
