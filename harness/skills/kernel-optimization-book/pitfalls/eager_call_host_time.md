---
title: "A speedup timed in CUDA-graph replays leaves out the host time an eager call pays"
kind: pitfall
scope: [speedups timed in CUDA-graph replays, kernels called outside a CUDA graph, launchers that run Python on every call (FlyDSL `@flyc.jit`)]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed and eager calls back to back timed on the host, every check run again on a second GPU) for § Symptom and § Scope; the host cost of § Root cause rests on a field record (E1, its N under Evidence) and on source-semantics (S2)
sources:
  - "ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1358"
  - cases/biased_topk_eager_host_time.md
---

# Host time outside the graph ruler

## Symptom

A kernel faster than its baseline in CUDA-graph replays can be slower where it is called eagerly: when its
launcher's host time per call exceeds both its own GPU time and the baseline's eager cost, and nothing is queued
ahead of the call. What decides is the launcher's host µs per call against the baseline's eager µs per call, and
the GPU work queued ahead of each call against that host time. The Kimi-K3 biased top-16-of-896 router kernel
(FlyDSL 0.5.0, called through a host-side launch cache of another project) beats aiter's `biased_grouped_topk` in
flushed graph replays at every n_tokens tested: 4.39 against 4.82 µs (1.11×) at 64, 1.29× at 893, 1.60× at 2732,
2.15× at 9397 and 7.70 against 20.22 µs (2.63×) at 16384 *(field, E2)*. Called eagerly back to back it takes
44.0–45.1 µs per call at every n_tokens from 64 to 16384, flat, against aiter's 18.6–21.8 µs: 0.42–0.49× of
aiter's speed *(field, E2)*. The eager cost is a constant host cost that does not grow with n_tokens.

Behind GPU work queued ahead of each call the host time is hidden and the graph order returns: with a
4096×4096×4096 bf16 matmul (108–110 µs alone) before each eager call, matmul plus router against matmul plus aiter
is no difference at n_tokens 2732 (117.7 against 118.1 µs per iteration) and the router 1.10× faster at 16384
(117.4 against 131.7 µs) *(field, E2)*.

A speedup over a baseline is tied to the baseline's version: aiter a6c759b1f's kernel takes 20.22 µs at 16384
tokens in flushed graph replays *(field, E2)*, against 71.6 µs for the older aiter of E1, so the router's lead is
the 1.11–2.63× above, well under what was recorded over the older one. Re-time the baseline at the version the call
site runs.

The router's ids match a float64 reference exactly at n_tokens 64–16384; aiter's differ from it in 1.5e-4 to
5.6e-4 of ordered ids, all on tied scores, so an id mismatch between the two is tie order *(field, E2)*. Whether
tie order may differ is the caller's rule: this op puts the lower expert first on a tie and its ids are compared
exactly and in order, so under that rule a tie-order mismatch is an error.

## Root cause

- **The recorded speedup is GPU time in CUDA-graph replays** (a lower-bound speedup, `../gemm/measurement.md` §1;
  `../flydsl/gemm.md` § autotune §6); a replay runs no Python,
  so a launcher's host work is outside it.
- **A `@flyc.jit` launcher does host work on every call:** it checks captured globals, binds the signature and
  rebuilds the cache key before it reaches the cached call state (`JitFunction.__call__`, S2). `flyc.compile[hints]`
  applied to a launcher with no other arguments returns the launcher itself, so one wrapped that way still pays it
  (S2). The router kernel's entry point calls such a launcher with 15 arguments: 85.8–96.1 µs per eager call, close at both token
  counts, against 5.8–9.5 µs of GPU time per replayed call *(field, E1)*. The cost on launchers with other argument
  counts is measured in `../flydsl/attention.md` § measurement §6 and `../flydsl/gemm.md` § autotune §6.
- The eager readings were taken with nothing queued ahead of the calls, so the host set the pace; behind enough
  queued GPU work the host time is hidden.

The router kernel's launch path, the shape to look for, is in `../cases/biased_topk_eager_host_time.md` §1.

## How to detect

- Ask how the call site runs: in a captured graph, or eagerly. For an eager call site, time eager calls back to back
  against the baseline called the same way, as well as the graph ruler (E1's eager reading).
- Read the launch path: a `@flyc.jit` function called directly, or wrapped by `flyc.compile[hints]` with no other
  arguments, re-binds and rebuilds its cache key on every call (S2).

## Fix or workaround

- Launch through the object that `flyc.compile` returns when given the launcher and its arguments, built once per
  configuration outside any capture (`../flydsl/gemm.md` § autotune §6, `../flydsl/moe.md` § grouped_host_autotune
  §2); not measured on the router kernel.
- For a kernel whose call site is eager, report the eager reading beside the graph-replay speedup.

## Scope

- Any launcher that runs Python on every call; observed on one FlyDSL kernel with FlyDSL 0.3.2.
- Call sites that replay a CUDA graph do not pay it. On the router kernel at n_tokens 8–16384 a replayed call
  costs 2.75–7.06 µs with a warm cache and 4.25–7.69 µs with the cache flushed, against 43.6–44.8 µs for an eager
  call: 6.6× (16384) to 17.0× (8) less *(field, E3)*. The kernel's lead over aiter holds on both graph rulers and
  grows with n_tokens: flushed 1.09× at 8, 1.13× at 112, 1.30× at 893, 1.57× at 2732, 2.15× at 9397, 2.63× at 16384;
  warm 1.35–1.45× at 8–2732, 2.24× at 9397, 2.85× at 16384 (7.06 against 19.72 µs) *(field, E3)*. Eagerly it loses
  at every n_tokens, 0.41–0.48× (aiter 18.7–21.9 µs per call) *(field, E3)*. An eager call site with nothing queued
  loses whenever the launcher's host time (44 µs here) exceeds the baseline's eager cost; at another shape or
  launcher, time back-to-back eager calls of both arms beside the graph reading.
- At n_tokens 8–893 the flushed graph timer reads the router flat at 4.25–4.32 µs while warm replays read
  2.75–3.25 µs, so the small-n_tokens leads on the flushed ruler (1.09–1.30×) sit on that ruler's floor and are
  lower bounds *(field, E3)*.
- Not this trap: the floor that timing under profiling puts under kernels shorter than about 4.5 µs (`profiled_timer_floor.md`).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=30 rounds (flush row) and 50 calls in one window (replay and eager rows), kernel and baseline in one process, CUDA-event time per call, medians; rows: one eager call after a 1 GiB write and a GPU spin (GPU time); graph replays without a flush; eager calls back to back with nothing queued (host-bound); both checked against a float64 reference (ids exact, weights 1e-4): the kernel passed at both n_tokens, aiter failed at 16384 (ids differing in 8.8e-5 of entries, weights in 7.6e-6)] the router kernel against aiter's `biased_grouped_topk`, kernel / aiter at n_tokens 2732: flush 7.16 / 20.04 µs (2.80×), replay 5.83 / 16.57 (2.84×), eager 85.79 / 15.49 (0.18×); at n_tokens 16384: flush 15.42 / 71.60 (4.64×), replay 9.45 / 67.04 (7.10×), eager 96.13 / 65.48 (0.68×) (FlyDSL top-k, 896 experts, top 16)
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, graph timer with the cache flushed, and eager calls back to back with nothing queued timed on the host (50 calls between two synchronizes, 16 paired rounds), run again on a second GPU] router kernel / aiter in flushed graph replays at n_tokens 64, 893, 2732, 9397, 16384: 4.392 / 4.820, 4.410 / 5.612, 4.481 / 7.108, 6.480 / 13.932, 7.700 / 20.220 µs (1.11, 1.29, 1.60, 2.15, 2.63×); eager per call: 45.13 / 18.76, 44.13 / 18.63, 44.35 / 18.84, 44.11 / 18.79, 44.03 / 21.78 µs (aiter faster at every n_tokens); eager behind a 4096³ bf16 matmul per call (matmul alone 110.1 and 108.1 µs): 117.7 / 118.1 µs at 2732 (no difference), 117.4 / 131.7 µs at 16384 (router 1.10× faster); control, the router eager twice at 2732: 1.017, no difference; ids against a float64 reference: router exact at every n_tokens, aiter differing in 1.5e-4 to 5.6e-4 of ordered ids on ties (FlyDSL router behind a host launch cache against aiter's `biased_grouped_topk`, 896 experts, top 16) check: checks/pitfalls__eager_call_host_time__00_symptom/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b1f, N=3, graph timer with the cache flushed; warm graph replays of 100 captured calls with no flush, host time over 5 replays; eager calls back to back timed on the host over 50 calls; 16 shuffled rounds; run again on a second GPU] router / aiter at n_tokens 8, 112, 893, 2732, 9397, 16384: flushed 4.252 / 4.643, 4.314 / 4.848, 4.322 / 5.604, 4.525 / 7.096, 6.484 / 13.930, 7.689 / 20.208 µs (1.09, 1.13, 1.30, 1.57, 2.15, 2.63×); warm 2.752 / 3.935, 2.981 / 4.217, 3.254 / 4.366, 4.164 / 6.017, 6.006 / 13.284, 7.058 / 19.722 µs (1.43, 1.43, 1.35, 1.45, 2.24, 2.85×); eager router 44.71, 44.20, 43.68, 44.84, 43.61, 43.85 µs against aiter 18.85, 18.68, 18.70, 19.15, 18.73, 21.95 µs (0.43, 0.43, 0.41, 0.42, 0.44, 0.48×); router warm replay against eager per call 17.0, 15.5, 14.2, 11.4, 7.4, 6.7× less; control, the router under two labels at 2732: 1.000, no difference (FlyDSL router behind a host launch cache against aiter's `biased_grouped_topk`, 896 experts, top 16) check: checks/pitfalls__eager_call_host_time__04_scope/check_1.py
- S2 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1358 `JitFunction.__call__`: the globals-drift check, `sig.bind`, `_build_full_cache_key`, then the call-state cache (:1377-1400); `CompileCallable.__call__` with no arguments returns the function itself (:1715-1717); `CompiledFunction` at :1613
