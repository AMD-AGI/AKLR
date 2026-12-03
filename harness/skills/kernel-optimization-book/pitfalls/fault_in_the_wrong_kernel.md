---
title: "A GPU memory access fault names the kernel that faulted, not the one that wrote out of bounds"
kind: pitfall
scope: [runs of many kernels (a server, an e2e step) with FlyDSL kernels whose buffer descriptors are wider than their buffers]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (counts of written int32 words and host launch times on MI355X, every check run again on a second GPU); the Symptom's isolated-run line and the Unverified records rest on field records of one server, each with its N under Evidence
sources:
  - "ROCm/FlyDSL@dd8373349:kernels/common/buffer_ops.py:338"
  - "ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:287"
  - cases/fused_moe_shuffled_16x16.md
---

# A fault in the wrong kernel

## Symptom

`Memory access fault by GPU node-<n>` in a run of many kernels, with a pattern that does not fit one faulty
kernel. In the case recorded, a GLM-5.2 server with four tensor-parallel ranks:

- all four ranks faulted at once, at page-aligned addresses that differed between ranks;
- it did not reproduce in isolation (eight shapes, 257 and 258 experts, 300 mixed rounds, memory pressure), and
  4096-element canaries caught nothing *(field, E2)*;
- guard bands on suspect buffers and initialising a suspect table did not change it;
- with a host sync after each launch, the launch that the order of launches had blamed returned cleanly: the fault
  was elsewhere.

## Root cause

A buffer access lands past the end of its buffer, inside another live allocation, because the descriptor's bound
is larger than the buffer. The writing kernel exits cleanly; a later kernel that reads the corrupted value, for
example as an index, faults, and the fault names that later kernel.

- FlyDSL's `make_buffer_tensor` bounds nothing by default (`num_records = 0xFFFFFFFF`,
  `../flydsl/language/limits.md` § By design; `../flydsl/gemm.md` § correctness §6).
- aiter's vendored `buffer_ops.create_buffer_resource(t, max_size=False)` bounds nothing, without a warning: its
  size probe casts the `!fly.memref` argument to a builtin `MemRefType`, the cast fails even for a fully static type
  (`!fly.memref<i32, global, 1024:1>`, `(2,512):(512,1)`), and the helper uses `num_records` 0xFFFFFFFF. Past a
  1024-int32 view, 6 of 6 stores landed with `num_records` 4294967295, on 1-D and 2-D views, static or
  layout-dynamic, and on a torch tensor passed directly, which arrives layout-dynamic *(field, E6)*. The same
  helper with `num_records_bytes=` (4096 here) let 0 of 6 land. The wheel has no such helper (aiter's copy: S3);
  FlyDSL's repository carries one that reads the same in source (S1), not run here. The wheel's
  `fx.rocdl.make_buffer_tensor(t, max_size=False)` derives the bound from `cosize(layout)` (S2) and let 0 of 6 land;
  its default `max_size=True` let 6 of 6 land *(field, E6)*. On another aiter or FlyDSL version, run six stores
  past a view's end through the descriptor before relying on either.
- aiter's baseline FlyDSL MoE sorter (`flydsl_moe_sorting_fwd`) wrote nothing past any of its outputs at
  capacities 48, 84, 128 and 256 with the device token count 5 below capacity, 257 experts, top-9, unit 32, ids
  repeated within a token or distinct: 0 poison words changed in a 4096-word tail *(field, E7)*. The write of the
  recorded case (§ Unverified records) was made by another sorter; the tail does not see an index that jumps
  farther than 4096 words.

## How to detect

- **Attribute with a host sync, not with the order of launches.** After each launch outside graph capture, call
  `torch.cuda.synchronize()` and print an `ok` line with the launch's name; the suspect is the last launch with no
  `ok` after it. A sync that returns shows that every kernel launched before it finished without faulting. Skip the
  sync while `torch.cuda.is_current_stream_capturing()` is true: a sync inside a capture is an error.
- **Check that `AMD_SERIALIZE_KERNEL=3` serializes before reading its last launch as the culprit.** It serializes
  eager launches only. On MI355X (torch 2.11 ROCm) the host call of an eager launch of a 1 ms sleep kernel returned
  after 680 µs with the variable set, against 2.8 µs without it; a CUDA graph replay returned in 3.0 µs with it and
  4.1 µs without *(field, E8)*. The kernel's duration on the device was not recorded, and 680 µs is under the 1 ms
  it is described by: what shows the eager call blocking is its time with the variable against its time without,
  not against the kernel's length. Kernels inside a captured graph (a graph-captured decode step) are not
  serialized, and the last printed launch says nothing about them. Test it directly: time the host side of one
  launch of a long kernel with the variable set and without it; a call that returns as fast with it as without it
  is not serialized. An unchanged wall time is no test: over 20 launches of that kernel, a GPU-bound eager run
  showed no difference in wall time (1.7%) although every launch blocked, while an eager run with host work between
  launches took 1.68× as long *(field, E8)*. To attribute a fault in a graph-captured step, run that step outside
  capture with a sync after each launch.
- **When every kernel of the suspected chain returns `ok`, look for the write.** Put poison words after each
  buffer and check them after the kernel. Print how many buffers the probe checked: a probe that registered fewer
  buffers than intended reports a false clean. A canary next to the buffer misses an index that jumps far.
- **Give the probe the inputs the deployment makes.** In the recorded case only repeated expert ids within a token
  triggered the write (§ Unverified records). `torch.topk` returns distinct indices in each row, on random scores
  and on all-equal scores (as in a padded row) alike: 0 tokens with a repeated id at every shape measured
  *(field, E9)*, so a probe built on it cannot reach such a trigger. Ids from `torch.randint(0, E, (tokens, k))`
  repeat within a token with probability 1 − ∏_{i<k}(E−i)/E: 10.1% of 4096 tokens at E=256, k=8, 10.4% at E=257,
  k=8, 21.2% at E=64, k=6 and 12.4% at E=8, k=2, each within 4% of the formula *(field, E9)*. At small token counts
  check that the probe batch holds at least one repeated row (64 tokens at E=128, k=8: 18.0%, against 20.0% from
  the formula). Better still, build the probe from the ids the deployment sees, padded graph rows included.
- Remove the probes before timing anything: their host-side cost lands on every call
  (`../gemm/correctness.md` §6 discusses one such reading).

## Fix or workaround

- Bound every access whose index comes from data with the buffer's real size in the descriptor
  (`num_records_bytes=`, which may be a runtime value), as `../gemm/correctness.md` §6 describes; derive it from
  traced arguments (`../flydsl/gemm.md` § correctness §6).
  With the helper of S1 or S3, `max_size=False` is not enough, whatever the shape (E6).
- Prove the bound works before trusting it. Feed an input known to go out of bounds, and check that the write
  lands past the buffer before the change and is dropped after it. On in-bounds stores a bounded and an unbounded
  descriptor write the same words (6 of 6 either way, on a FlyDSL probe kernel through aiter's
  `create_buffer_resource`, 1024 int32), so a passing accuracy test proves nothing *(field, E10)*. Test with the kind
  of access the kernel makes, and check poison words far from the buffer, not only next to it: without a bound, 6
  scalar stores just past the end and 6 at 2^20 words past it all landed; with `num_records_bytes`, as a constant or
  as a runtime i32 kernel argument alike, none did *(field, E10)*. The bound is checked per dword: a 4 × i32 store
  straddling the end kept its 2 in-bounds words and dropped the 2 past it *(field, E10)*.
- A drop by an out-of-range offset needs a real bound. aiter's `buffer_store(mask=...)` moves a masked-off store to
  byte offset 0x7FFFFFFF, which lies inside the default 0xFFFFFFFF bound: through such a descriptor the store landed
  2 GiB past the base (2 words changed), and under `num_records_bytes` it was dropped *(field, E10)*. An element
  index works as a sentinel even without a bound: `ptr_store` at element 0x7FFFFFFF through `make_buffer_tensor`
  (`max_size=True` or `False`), the drop idiom of aiter's baseline sorter, wrote nothing in an 8 GiB allocation,
  because its byte offset, 4 × 0x7FFFFFFF, lies past even the 0xFFFFFFFF-byte bound *(field, E10)*.

## Scope

- Recorded once, in 2026-09, on MI355X: aiter's FlyDSL MoE sorting kernel in a GLM-5.2 TP4/EP4 sglang server; the
  FlyDSL version of that tree is not recorded. S1 and S2 are read from FlyDSL `v0.3.2` source, S3 from the
  baseline aiter.
- Applies to any store or load through a descriptor wider than its buffer, in any kernel of the run.
- The test cases behind E6–E10 ran in 2026-11 on MI355X with FlyDSL 0.5.0 and aiter a6c759b1f, on probe kernels
  and on aiter's baseline sorter, not on the kernel of the recorded case.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- Symptom, in that one server (GLM-5.2 TP4/EP4 decode): the fault came after 90–140 decode batches *(field, E1)*.
  How often the inputs reach the out-of-bounds path and what the stray store hits set that delay, so it is no guide
  for another server.
- Root cause, in the recorded case: a FlyDSL MoE sorting kernel from a tuning run, not kept, wrote its row-inverse
  table 5 int32 past its end at capacities 48 and 84 when rows inside the token count carried repeated expert ids,
  which is what padding a batch to the captured graph size leaves behind *(field, E3)*.
- How to detect, in the recorded server: `AMD_SERIALIZE_KERNEL=3` moved the crash later without lengthening the
  run *(field, E4)*, which fits graph replays that were not serialized (E8).
- Fix, in the recorded case: the canary probe went from out of bounds on every repeated-id case to clean on 350 of
  350 *(field, E3)*, and two server runs went 342 decode batches each without a fault *(field, E5)*. A clean server
  run is weaker evidence than the probe: before the fix the fault had come only after 90–140 batches (E1).

## Evidence

E2, E4 and the rest of the Symptom are written down only in notes from debugging;
E1, E3 and E5 are
in the round's record.

- E1 [2026-09, gfx950, FlyDSL ?, N=?, GLM-5.2 TP4/EP4 server runs with the MoE tuning run's kernels] before the fix the server crashed in a window of 90–140 decode batches (GLM-5.2 TP4/EP4 decode)
- E2 [2026-09, gfx950, FlyDSL ?, N=?, isolated MoE runs] eight shapes, 257 and 258 experts, 300 mixed rounds and memory pressure: no fault; 4096-element tail canaries could not catch the far index
- E3 [2026-09, gfx950, FlyDSL ?, N=350, canary probe over 350 cases] row-inverse table written 5 int32 past its end at capacity 48 and 84 with repeated expert ids inside the token count; out of bounds on 4 of 4 such cases before the descriptor bound, 350 of 350 clean after (GLM-5.2 MoE sorting, FlyDSL)
- E4 [2026-09, gfx950, FlyDSL ?, N=?, server run with AMD_SERIALIZE_KERNEL=3] the fault came later than without it, and wall time did not grow
- E5 [2026-09, gfx950, FlyDSL ?, N=2, e2e server runs P/B/B/P with the fix] 0 memory access faults over 342 decode batches in each run (GLM-5.2 TP4/EP4 decode)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, int32 words changed in a zeroed allocation past a 1024-int32 view and `num_records` read from the descriptor, 3 calls per run, run again on a second GPU] 6 scalar stores past the end through aiter `create_buffer_resource(max_size=False)`: `num_records` 4294967295, 6 of 6 landed on 1-D and 2-D views, static (`flyc.from_dlpack`), layout-dynamic, and a torch tensor passed directly; with `num_records_bytes=4096`: 0 of 6; wheel `make_buffer_tensor(max_size=False)`: 0 of 6; its default `max_size=True`: 6 of 6; control, in-bounds stores through the bounded descriptor: 6 of 6 (FlyDSL probe kernel, n=1024 int32) check: checks/pitfalls__fault_in_the_wrong_kernel__01_root_cause/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, poison int32 words changed in a 4096-word tail past each output, 4 seeds per run, run again on a second GPU] aiter `flydsl_moe_sorting_fwd`, capacity 48/84/128/256 with device token count 43/79/123/251, 257 experts, top-9, unit 32, ids from `torch.randint` (repeats within a token) or `torch.topk` (distinct): 0 words changed at each of the 8 places; control, `num_valid_ids` written: 6112–8224 (baseline FlyDSL MoE sorter) check: checks/pitfalls__fault_in_the_wrong_kernel__01_root_cause/check_2.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11 ROCm, N=3, host perf_counter around launches of a 1 ms sleep kernel, 20 launches per round, child processes with `AMD_SERIALIZE_KERNEL=3` or unset in paired rounds, control unset against unset again 1.000, run again on a second GPU] host time inside one launch call: eager 679.7 µs with the variable, 2.8 µs without; graph replay 3.0 µs with, 4.1 µs without; wall time set against unset, host work between launches: eager 1.68×, graph 0.998 (no difference); GPU-bound: eager 1.017 (no difference), graph 1.000 (torch.cuda._sleep kernel, eager and CUDA graph) check: checks/pitfalls__fault_in_the_wrong_kernel__02_how_to_detect/check_1.py
- E9 [2026-11, gfx950 (MI355X), torch 2.11 ROCm, N=3, fraction of tokens whose k ids hold a repeat, run again on a second GPU] `torch.topk` on randn scores and on all-zero scores: 0 at every shape; `torch.randint`: 0.101 (E=256, k=8, 4096 tokens), 0.104 (E=257, k=8, 4096), 0.212 (E=64, k=6, 4096), 0.124 (E=8, k=2, 4096), 0.180 (E=128, k=8, 64 tokens); the formula 1 − ∏_{i<k}(E−i)/E gives 0.105, 0.104, 0.215, 0.125, 0.200 check: checks/pitfalls__fault_in_the_wrong_kernel__02_how_to_detect/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, nonzero int32 words in a zeroed allocation larger than the view (n + 2^20 + 4096 words; over 2 GiB for the masked store, over 8 GiB for the element sentinel), 3 calls per run, run again on a second GPU] words written outside a 1024-int32 view through aiter `create_buffer_resource` without a bound: 6 scalar stores at n..n+5: 6; at n+2^20: 6; a 4 × i32 store at n−2: 2 (and 2 inside); `buffer_store(mask=False)` (byte offset 0x7FFFFFFF): 2; with `num_records_bytes` as a constant or a runtime i32 argument: 0 on each, the vector's 2 inside words kept; 6 stores at n−6..n−1: 6 inside, 0 outside, either way; `make_buffer_tensor` (`max_size=True` or `False`) + `ptr_store` at element 0x7FFFFFFF: 0 anywhere (one-wave FlyDSL probe kernel) check: checks/pitfalls__fault_in_the_wrong_kernel__03_fix_or_workaround/check_1.py
- S1 kernels/common/buffer_ops.py:343 at ROCm/FlyDSL dd8373349: with `max_size=False` and no `num_records_bytes`, the size probe returns `None` when the value's type does not cast to `ir.MemRefType` (:299, :315) or a dimension is dynamic (:301), and the descriptor falls back to `0xFFFFFFFF` (:347); the pointer extraction before it (:287) takes only a `!fly.memref` (include/flydsl/Dialect/Fly/IR/FlyOps.td:521)
- S2 python/flydsl/expr/rocdl/universal.py:287 at ROCm/FlyDSL dd8373349: `make_buffer_tensor(max_size=False)` sets `num_records_bytes` from `cosize(layout)` times the element size
- S3 aiter/ops/flydsl/kernels/buffer_ops.py:373 at ROCm/aiter dbd8bf5: the same fallback to `0xFFFFFFFF` when the static size cannot be read (:376)
