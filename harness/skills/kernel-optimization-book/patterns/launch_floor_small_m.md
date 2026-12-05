---
title: "Small-M launch floor: an M ≤ 256 row bound by launch, reduction and latency, not by reading B"
kind: pattern
signals: ["M ≤ 256 on a row bound by launch, reduction and memory latency", "a large per-tile intercept F in a K-sweep fit",
  "one CUDA-graph node or an empty kernel costs a large share of the measured time",
  "s_load then lgkmcnt(0) in front of the first B load", ".amdhsa_user_sgpr_kernarg_preload_length = 0"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for the preload bullet (E2, E3); cause 4 on a field record (E1); the rest read from the pages each S line cites"
sources:
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bmm_bf16_one_launch.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/kda_chunked_flydsl.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/mla_query_heads_fp8_pack.md
---

# Small-M launch floor: bound by launch, reduction and latency

## Symptom

- M ≤ 256 on a row bound by launch, reduction and memory latency, not the HBM read of B (S10); a K-sweep at fixed M
  and N fits a large per-tile intercept `F` (S18).
- One graph node's floor can be over half the time at the smallest M on a small weight (S3).
- The ISA's first B load waits behind the `s_load` → `lgkmcnt(0)` round trip for the kernel arguments (S4).

## Likely causes

1. **The launch itself.** On the per-kernel CUDA-graph timer an empty kernel and each extra launch have a floor
   (`../gemm/measurement.md` §1), so a split-K fold in a separate launch adds one (S5).
2. **The host path.** A `@flyc.jit` call re-binds the signature, rebuilds the cache key and re-checks globals on
   every launch (S6, S7).
3. **A per-tile fixed cost `F`** (prologue, epilogue, tail peel, setup, drain); its share grows as K shrinks (S8).
4. **The split-K reduction** (S9): a zeroing node or a second reduce launch adds about one graph-node floor, a fifth
   to under half of an M = 1 call in a Triton split-K GEMM; atomics into C with no zeroing node add 0.1–0.3 µs *(field, E1)*.

## Rule out first

- **The host in the window.** Time flat across sizes can be the host or a launch floor (S11); one call per CUDA
  graph reads the launch floor for a kernel well under it (S12).
- **The wrong span.** `rocprofv3 --kernel-trace` start→end overstates a small kernel (S13). Price aiter through the
  deployed entry and your kernel through its caller's entry (S14).
- **The grid.** Count workgroups against the 256-CU round first (S15); see `low_cu_utilization.md`.
- **A bad `F` fit:** five systematic errors, among them the nominal clock and a tile count that changes with K (S16).

## Candidate techniques

- Classify the call site as streaming or latency-bound (`gemm/small_m.md` §2); the lessons flip sign (S17).
- Measure `F` (`gemm/grid_pricing.md` §6, `gemm/attribution.md` §7): K-sweep fit (S18), trip-count additive probe
  (S19), or N and K swapped at equal FLOPs (S20).
- Kernel-argument preload — `gemm/small_m.md` §6 — saves a near-constant 0.24–0.34 µs per call, so it shows only in
  calls of a few µs: 5–7% on delivered FlyDSL bf16 GEMMs at N 6144, K 1536, M 16–32 (5.06 against 5.40 µs at M 16)
  and N 2048, K 2048, M 64–128; 2.9–5.0% at N 6144, K 1536, M 1 and 128 and on the split-K path of N 1536, K 7168 at
  M 1–64; no difference at a 16.6 µs call, at N 2048, K 2048, M 16 or at N 7168, K 512, M 14–112; slower nowhere
  measured *(field, E2)* *(field, E3)*: leave it on and time it on your own small-M buckets. Pass operands as `fx.Pointer` (`flydsl/gemm.md` § small_m §6, S22) and confirm
  `.amdhsa_user_sgpr_kernarg_preload_length` > 0 in the dumped ISA (S23). FlyDSL 0.5 dumps the ISA with
  `FLYDSL_DEBUG_DUMP_ASM=1` only when `FLYDSL_RUNTIME_ENABLE_CACHE=0`.
- Keep the split-K fold in the GEMM launch, fixed order, done by the last split to arrive on an atomic counter
  (`gemm/small_m.md` §4, S24); a bounded wait with hand-off is another safe form (`attention/split_kv.md` §2).
- Split-K on latency-bound rows and single N-blocks (S26) — `gemm/small_m.md` §4. Elsewhere race the splits with
  split 1 among them (`low_cu_utilization.md` E4, E5), on short K with the zeroing or reduction launch counted (E8,
  E10 there).
- Launch the `flyc.compile` object, not the `@flyc.jit` function (S28); under graph capture, the raw closure or a
  `flyc.compile` object built before the capture — `flydsl/gemm.md` § autotune §6,
  `flydsl/moe.md` § grouped_host_autotune §2 (S29).
- Fewer launches by fusion — `../flydsl/kernels/flydsl_authoring_method.md` — for latency-bound small shapes (S30).
- Other families: fold a small kernel into its consumer (`moe/few_tokens.md` §1–2); split-KV combine
  (`attention/split_kv.md` §1–2); small kernels around MoE expert GEMMs (`moe/grouped_sorted_tokens.md` §7).

## Evidence

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=11, CUDA graph of ≥ 64 calls per timing, arms shuffled every round] reduction cost over an arm in which each split stores its own fp32 partial and nothing is reduced, at M = 1, split-K 4 and 8, three N×K: atomics into C with no zeroing node 0.12–0.29 µs, a `C.zero_()` node before the atomic GEMM 1.64–2.19 µs (21–43% of the call), a second launch summing the partials 1.73–2.32 µs (23–45%) (Triton split-K GEMM, bf16 in, fp32 accumulate)
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] kernarg preload on / off (the same sources with `amdgpu-kernarg-preload-count` 0): split-K path of N=1536, K=7168 (9 SGPRs preloaded) m=1 6.272 / 6.544 µs, m=16 7.147 / 7.422, m=64 9.636 / 9.911, m=240 16.612 / 16.799 (ratio 1.011, no difference); tiled path of the same GEMM (2 SGPRs) m=1030 37.156 / 37.136, m=4100 79.928 / 79.978 (no difference); N=6144, K=1536 (6 SGPRs) m=1 4.621 / 4.859, m=16 5.056 / 5.400, m=32 5.524 / 5.808, m=128 8.156 / 8.404; control, preload on against itself at N=1536 m=16, 1.000 (two delivered FlyDSL bf16 GEMMs) check: checks/patterns__launch_floor_small_m__03_candidate_techniques/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] kernarg preload on / off (the same sources with `amdgpu-kernarg-preload-count` 0): N=2048, K=2048 m=16 4.464 / 4.461 µs (no difference), m=64 4.732 / 5.024, m=128 5.612 / 5.914; N=7168, K=512 m=14 4.216 / 4.214, m=28 4.229 / 4.236, m=112 7.333 / 7.332 (no difference at any m); control, preload on against itself at N=2048 m=16, 0.999 (two delivered FlyDSL bf16 GEMMs) check: checks/patterns__launch_floor_small_m__03_candidate_techniques/check_2.py
- S3 gemm/small_m.md:90 one graph node's floor; a third to a half of the time at M ≤ 16 on a small weight
- S4 gemm/small_m.md:303 preload removes the s_load → lgkmcnt(0) round trip before the first B load
- S5 gemm/small_m.md:93 an empty kernel and a second launch each cost; keep the fold in the launch
- S6 flydsl/gemm.md:474 the jit call re-binds the signature, rebuilds the key, re-checks globals
- S7 flydsl/gemm.md:481 a dispatch layer calling the @flyc.jit closure pays it per call
- S8 gemm/grid_pricing.md:265 F is prologue, epilogue, tail peel, setup, drain; share grows as K shrinks
- S9 gemm/small_m.md:419 one FlyDSL kernel's zero-C + spin + atomic protocol cost 1.5–2.5 µs per launch at M=1
- S10 gemm/small_m.md:116 streaming rows bound by the HBM read of B; latency-bound rows by launch, reduction, latency
- S11 gemm/measurement.md:139 flat time across sizes can be the host or a launch floor
- S12 gemm/measurement.md:142 one call per graph reads the launch floor
- S13 gemm/attribution.md:83 rocprofv3 kernel-trace start→end overstated a small kernel
- S14 gemm/small_m.md:98 price aiter through the deployed entry, your kernel through its caller's
- S15 gemm/small_m.md:126 count workgroups against the 256-CU round first
- S16 gemm/attribution.md:139 a K-sweep fit has five systematic errors
- S17 gemm/small_m.md:117 the lessons flip sign between streaming and latency-bound
- S18 gemm/grid_pricing.md:259 at fixed M and N, sweep K and fit t_tile = a · n_kblocks + F
- S19 gemm/attribution.md:137 trip-count additive probe gives P and F
- S20 gemm/attribution.md:134 same FLOPs, different tile counts: swap N and K
- S22 flydsl/gemm.md:412 pass operands as fx.Pointer; a raw torch.Tensor stops the preload
- S23 gemm/small_m.md:306 the dumped ISA shows .amdhsa_user_sgpr_kernarg_preload_length > 0
- S24 gemm/small_m.md:380 no result may depend on a split that is not running; the last split to arrive folds
- S26 gemm/small_m.md:154 split-K pays on a single N-block and on latency-bound rows
- S28 flydsl/gemm.md:472 call the flyc.compile object, not the @flyc.jit function
- S29 flydsl/gemm.md:477 build a flyc.compile object before graph capture, or launch the raw closure
- S30 ../flydsl/kernels/flydsl_authoring_method.md:48 latency-bound (small shapes): reduce launch count, fusion
