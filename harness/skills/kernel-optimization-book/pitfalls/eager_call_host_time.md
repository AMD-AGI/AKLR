---
title: "A speedup timed in CUDA-graph replays leaves out the host time an eager call pays"
kind: pitfall
scope: [speedups timed in CUDA-graph replays, kernels called outside a CUDA graph, launchers that run Python on every call (FlyDSL `@flyc.jit`)]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (flushed graph timer and back-to-back eager calls timed on the host, rerun on a second GPU); the host cost rests on E1 and source-semantics (S2)
sources:
  - "ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1358"
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/biased_topk_eager_host_time.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_situv2_a8w4_dim3584.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/kda_chunked_flydsl.md
  - cases/kda_conv_bf16_proj1536_width4.md
  - cases/mla_query_heads_fp8_pack.md
  - cases/topk_page_slots_radix_select.md
---

# Host time outside the graph ruler

## Symptom

A kernel faster than its baseline in CUDA-graph replays can be slower where it is called eagerly: when its
launcher's host time per call exceeds both its own GPU time and the baseline's eager cost, and nothing is queued
ahead of the call. The Kimi-K3 biased top-16-of-896 router kernel (FlyDSL 0.5.0) beats aiter's
`biased_grouped_topk` in flushed graph replays at every n_tokens tested, 1.11× at 64 to 2.63× at 16384, but called
eagerly back to back it takes 44.0–45.1 µs per call at every n_tokens, flat, against aiter's 18.6–21.8 µs *(field, E2)*.
Behind GPU work queued ahead of each call (a 4096³ bf16 matmul) the host time is hidden and the graph order returns:
no difference at 2732, router 1.10× faster at 16384 *(field, E2)*.

Re-time the baseline at the version the call site runs: aiter a6c759b1f takes 20.22 µs at 16384 tokens where the
older aiter of E1 took 71.6 µs *(field, E2)*.

An id mismatch between the router and aiter here is tie order (aiter differs from float64 only on tied scores)
*(field, E2)*; whether tie order may differ is the caller's rule, and this op's rule (lower expert first, compared
in order) makes it an error.

## Root cause

- **The recorded speedup is GPU time in CUDA-graph replays** (`../gemm/measurement.md` §1); a replay runs no
  Python, so a launcher's host work is outside it.
- **A `@flyc.jit` launcher does host work on every call:** on FlyDSL 0.3.2 it checks globals, binds and
  rebuilds the cache key (`JitFunction.__call__`, S2); bare on 0.5 it traces again. `flyc.compile[hints]`
  applied to a launcher with no other arguments returns the launcher itself, so it still pays it (S2). The router's
  15-argument launcher: 85.8–96.1 µs per eager call against 5.8–9.5 µs of GPU time per replayed call
  *(field, E1)*. Other argument counts: `../flydsl/attention.md` § measurement §6, `../flydsl/gemm.md` § autotune §6.

The router kernel's launch path, the shape to look for, is in `../cases/biased_topk_eager_host_time.md` §1.

## How to detect

- Ask how the call site runs: in a captured graph, or eagerly. For an eager call site, time eager calls back to back
  against the baseline called the same way, beside the graph ruler.
- Read the launch path: a `@flyc.jit` function called directly, or wrapped by `flyc.compile[hints]` with no other
  arguments, re-binds and rebuilds its cache key on every call (S2); bare on FlyDSL 0.5 it traces again.

## Fix or workaround

- Launch through the object that `flyc.compile` returns when given the launcher and its arguments, built once per
  configuration outside any capture (`../flydsl/gemm.md` § autotune §6, `../flydsl/moe.md` § grouped_host_autotune
  §2); not measured on the router kernel.
- For a kernel whose call site is eager, report the eager reading beside the graph-replay speedup.

## Scope

- Any launcher that runs Python on every call; observed on one FlyDSL kernel.
- Call sites that replay a CUDA graph do not pay it: a replayed router call costs 6.7× (16384) to 17.0× (8) less
  than an eager one, and the lead over aiter holds on both graph rulers while eagerly it loses at every n_tokens,
  0.41–0.48× *(field, E3)*.
- At n_tokens 8–893 a flushed graph timer with a 4 µs floor read the router flat at 4.25–4.32 µs while warm replays read
  2.75–3.25 µs, so small-n_tokens leads on the flushed ruler are lower bounds *(field, E3)*.
- Not this trap: the floor that timing under profiling puts under kernels shorter than about 4.5 µs (`profiled_timer_floor.md`).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=30 rounds (flush row) and 50 calls in one window (replay and eager rows), kernel and baseline in one process, CUDA-event time per call, medians; rows: one eager call after a 1 GiB write and a GPU spin (GPU time); graph replays without a flush; eager calls back to back with nothing queued (host-bound); both checked against a float64 reference (ids exact, weights 1e-4): the kernel passed at both n_tokens, aiter failed at 16384 (ids differing in 8.8e-5 of entries, weights in 7.6e-6)] the router kernel against aiter's `biased_grouped_topk`, kernel / aiter at n_tokens 2732: flush 7.16 / 20.04 µs (2.80×), replay 5.83 / 16.57 (2.84×), eager 85.79 / 15.49 (0.18×); at n_tokens 16384: flush 15.42 / 71.60 (4.64×), replay 9.45 / 67.04 (7.10×), eager 96.13 / 65.48 (0.68×) (FlyDSL top-k, 896 experts, top 16)
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, graph timer with the cache flushed, and eager calls back to back with nothing queued timed on the host (50 calls between two synchronizes, 16 paired rounds), run again on a second GPU] router kernel / aiter in flushed graph replays at n_tokens 64, 893, 2732, 9397, 16384: 4.392 / 4.820, 4.410 / 5.612, 4.481 / 7.108, 6.480 / 13.932, 7.700 / 20.220 µs (1.11, 1.29, 1.60, 2.15, 2.63×); eager per call: 45.13 / 18.76, 44.13 / 18.63, 44.35 / 18.84, 44.11 / 18.79, 44.03 / 21.78 µs (aiter faster at every n_tokens); eager behind a 4096³ bf16 matmul per call (matmul alone 110.1 and 108.1 µs): 117.7 / 118.1 µs at 2732 (no difference), 117.4 / 131.7 µs at 16384 (router 1.10× faster); control, the router eager twice at 2732: 1.017, no difference; ids against a float64 reference: router exact at every n_tokens, aiter differing in 1.5e-4 to 5.6e-4 of ordered ids on ties (FlyDSL router behind a host launch cache against aiter's `biased_grouped_topk`, 896 experts, top 16) check: checks/pitfalls__eager_call_host_time__00_symptom/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, graph timer with the cache flushed; warm graph replays of 100 captured calls with no flush, host time over 5 replays; eager calls back to back timed on the host over 50 calls; 16 shuffled rounds; run again on a second GPU] router / aiter at n_tokens 8, 112, 893, 2732, 9397, 16384: flushed 4.252 / 4.643, 4.314 / 4.848, 4.322 / 5.604, 4.525 / 7.096, 6.484 / 13.930, 7.689 / 20.208 µs (1.09, 1.13, 1.30, 1.57, 2.15, 2.63×); warm 2.752 / 3.935, 2.981 / 4.217, 3.254 / 4.366, 4.164 / 6.017, 6.006 / 13.284, 7.058 / 19.722 µs (1.43, 1.43, 1.35, 1.45, 2.24, 2.85×); eager router 44.71, 44.20, 43.68, 44.84, 43.61, 43.85 µs against aiter 18.85, 18.68, 18.70, 19.15, 18.73, 21.95 µs (0.43, 0.43, 0.41, 0.42, 0.44, 0.48×); router warm replay against eager per call 17.0, 15.5, 14.2, 11.4, 7.4, 6.7× less; control, the router under two labels at 2732: 1.000, no difference (FlyDSL router behind a host launch cache against aiter's `biased_grouped_topk`, 896 experts, top 16) check: checks/pitfalls__eager_call_host_time__04_scope/check_1.py
- S2 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1358 `JitFunction.__call__`: the globals-drift check, `sig.bind`, `_build_full_cache_key`, then the call-state cache (:1377-1400); `CompileCallable.__call__` with no arguments returns the function itself (:1715-1717); `CompiledFunction` at :1613
