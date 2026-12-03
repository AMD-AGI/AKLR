---
title: "Grouped GEMM — host path, launch modes and autotune"
kind: method
lever: grouped_host_autotune
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, cuda-graph, autotune, beta-accumulate]
flydsl: 0.3.2
basis: "measured N=3, graph timer with the cache flushed, rerun on a second GPU, where an Evidence line ends with a check; the rest on field records or Primus-Turbo source at ca1fdd67"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_utils.py
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_situv2_a8w4_dim3584.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# Host path and autotune for grouped GEMMs

> Dense rules: `../gemm/autotune.md` (compiled-object launch path: `../flydsl/gemm.md` § autotune §6).
> "FP8", "MX8", "MX4" are Primus-Turbo's `grouped_gemm_{fp8,mxfp8,mxfp4}_kernel.py` under
> `primus_turbo/flydsl/grouped_gemm/` at `ca1fdd67`.

## Route here when
- A grouped call costs more host time than kernel time, or stalls on a device→host copy.
- A kernel behaves differently under CUDA-graph capture than in eager mode.
- A cache grows with every step, or returns another call's result.
- The autotuner picks a configuration that loses on the deployed distribution or token count.

## 1. The steady state reads no device data on the host
- **Group metadata stays on the device.** Turbo builds `group_offs [G+1]` (int64) on the GPU
  (`grouped_gemm_compute_offs`, `grouped_gemm_utils.py:28-33`); grids come from shapes alone
  (`grouped_group_mapping.md` §3); it synchronizes only in the first-call race.
- **The host may read shapes, never contents.** `M_total // G` is free: MX4 picks NT and wgrad blocking from it
  (MX4:1164-1170, 2083-2091), FP8 a coarse regime (`_np_regime`, FP8:2487; §3).
- **Decisions that need the distribution are made in the kernel** (`grouped_variable_k.md` §5, §9).
- **Derived offsets are one device kernel, not a chain of torch ops, while G is small.** ~7 small torch kernels
  cost ~31 µs per call, a single-thread device kernel ~9 µs *(field, E1)*; that thread walks the groups serially,
  so it was 3.2–6.5× cheaper than a six-op torch chain at G = 8–32 but 2.6× dearer at G = 384 *(field, E10)*. Launch it from the
  quantizer's launcher (`grouped_lowprec.md` §5).

## 2. Two launch modes: eager and CUDA-graph capture
- **Make the first call of every key eager.** Under capture nothing runs and nothing can be timed: each of three
  ways of reading a time raised and invalidated the capture, 3 of 3 *(field, E11)*. A tuner checks
  `torch.cuda.is_current_stream_capturing()` and, under capture, returns a static configuration without caching
  it (MX8:1722-1723). A process that captures once and only replays never races: run one eager call per key
  (every static shape and M regime the graphs capture) before capture.
- **Launch helpers from the GEMM's host launcher** (MX8:1101-1120, FP8:4617): stream order for free.
- **A run-time dispatch layer costs host time**; re-measure after adding one (`../gemm/autotune.md` §6).

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune §2.

## 3. Cache compiled objects and launch closures, keyed on static shape
- **Never key on tensor identity alone** (`../gemm/autotune.md` §5). A tensor remade at the same size gets back the freed
  one's `id()`, `data_ptr()` and `_version` *(field, E8)*, so such a key returns the previous step's result. Hold a weak reference to the source and check it is alive and the same object
  (Turbo's `_prov_key` / `check_prebuilt`). A weight-side key `(id(weight), weight._version)` holds until the
  weight is updated; add the weak reference where a weight can be replaced.
- **Key the compiled object and the race on the static shape (op, N, K, G, dtypes, beta, strides/padding) plus at
  most a coarse M regime; never on `M_total`**, which is a run-time int32. A kernel that makes M a compile-time
  constant keys on it anyway: one fused MoE selected 5 tile configurations over 1–65536 tokens yet compiled once
  per distinct count *(field, E8)*. Add a regime only where M changes which body is right, as a rule from the
  grid against the CU count: FP8's `_np_regime` (FP8:2487-2494) is 1 when an NN dgrad grid at `BLOCK_M = 128` fits
  in one round of CUs, `G · ceil(pm/128) · ceil(N/256) ≤ num_CUs` (`pm = M_total // G`) and then takes a fixed `BLOCK_M = 128` body with
  no race (FP8:2553-2555; `grouped_tile_pricing.md` §3). Its key: FP8:2674-2687.
- **Why it matters.** A cache keyed on `M_total` compiles once per distinct count: 0.87 s of host time on each new
  count's first call against 0.33 ms cached, +5.3 MB host RSS per count on that kernel, and the on-disk cache is
  unbounded *(field, E8)*. Bound every compile cache: clearing past 4 entries cut growth to 0.43 MB per count *(field, E8)*;
  MX4 clears past 32 (`_bound_caches`, MX4:1153-1163).
- **A host plan cache keyed on `M_total` grows the same way.**

## 4. Never re-pad weights per call
- Padding the MXFP4 weight `[G, N, K/2]` on every call for a non-256 N copied the whole weight each call
  *(field, E3)*.
- Handle ragged dims in the kernel: a masked store for a free N, descriptor row bounds for a free M, zero scales past
  K for an MXFP4 tail (`k_real`, MX4:364-373). The masked store took one wide-N forward from 0.72–0.89× to
  1.46–1.49× the MXFP8 kernel's speed *(field, E4)*.

## 5. Racing configurations when the distribution is unknown
**The tile size's winner moves inside the served range.** On an MXFP4 fused MoE with balanced routing, BM 128 took 1.15–1.21× BM 32's
time at 4–16 tokens per expert and 0.73–0.87× at 64–256 *(field, E6)*.

**What Turbo's grouped tuners do** (each runs once per static key):

| Kernel | Candidates | Probe | Numeric gate | Adoption |
|---|---|---|---|---|
| fp8 NT/NN (`_autotune_np_dispatch`, FP8:2497) | ≤4, cand[0] a static lead | balanced, 1024 and 8192 tokens per group (FP8:2483) | rel-MSE < (2e-2)² against the base at each point | palindrome ratio < 0.985 at every point (FP8:2622) |
| fp8 wgrad (`_autotune_wgrad_dispatch`, FP8:4743) | geometry-ordered list | balanced only (FP8:4772) | gate all first, then time survivors in one interleaved window set (FP8:4920) | faster by 0.2% at every point (FP8:4664) |
| MXFP8 NT (`_select_nt_cfg`, MX8:1005) | 5 | balanced, 2048 and 8192 (MX8:936-939) | against the base, shared output zeroed first | geomean 1.5% faster (MX8:1057) |
| MXFP8 wgrad (`_select_wgrad_cfg`, MX8:1711) | 9 (MX8:1683) | the first call's own operands and distribution | against the base | 1.5% faster; base config under capture or at beta=1 |
| MXFP4 | static tables, no race | — | — | chosen from host-visible extents (MX4:1099-1170) |

- **Why balanced.** The choice then depends on the static shape only (FP8:2453-2465). That makes it reproducible,
  not right for a skewed deployment: at 64 tokens per expert BM 128 took 0.87× BM 32's time balanced and 1.06×
  with 75% of tokens on 8 experts *(field, E6)*.
- **What balanced cannot see.** BM 64 and BM 128 tie balanced at 64 tokens per expert and BM 128 takes 1.11× BM 64's
  time skewed *(field, E6)*. Either exclude candidates whose rank depends on the distribution by construction and
  race balanced only (Turbo's fp8 wgrad list is all `num_xcd = 1`, FP8:4654-4656), or score each candidate by the
  worse of a balanced and a skewed probe. An XCD remap is not by itself such a candidate: on this kernel it was
  never slower *(field, E6)*; time yours under skew before excluding it (`grouped_scheduling.md` §2).
- **Race points are tokens per group, not the deployment's.** A kernel chosen for a token range can lose inside it:
  a direct per-route kernel chosen for 1–8 tokens was faster than the sorted BM 32 kernel only at 1 token; at 8
  tokens the sorted one took 0.76× its time; the two quantize differently, so part of the 1-token gap can be
  numerics *(field, E13)*. Race, or check a static lead, at both ends of every
  token range its predicate covers and where tokens per expert crosses each candidate's BM
  (`grouped_measurement.md` §8), then time the real entry against both compiled candidates in one process.
- **Zero the probe output before each candidate** (MX8:1040-1042), or one that skips tiles passes the gate.

## 6. beta in the race
Measured facts: `grouped_variable_k.md` §10.
- Run beta=1 candidates on scratch: every timed launch adds another product into the buffer.
- Either zero the probe output before every launch so `C = 0 + acc` matches the beta=0 reference (FP8:2500-2502,
  2598-2599), or gate at beta=0 and time beta=1 builds of the survivors (FP8:4934-4945).

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune §6.

## 7. Price helper kernels by launching them once more
Price each helper by 0/1/2/4 extra launches in one process and the slope (`../gemm/attribution.md` §3), not by trace duration, which overstated them about 2×
(repack) and 3× (tail) *(field, E7)* (`grouped_measurement.md` §6).
- Removing a whole helper launch pays unless the moved work costs more where it lands (folding the MoE sort into
  a wide stage 1: `few_tokens.md` § Counter-signals). Shrinking the work inside a launch-bound helper does not pay
  (`grouped_sorted_tokens.md` §7); a helper bound by its own work does (`grouped_lowprec.md` §2).

## 8. Do not let a race swallow build errors
- A catch-all around candidate builds turns a build bug into "no working config" (`../gemm/autotune.md` §7); log
  `(config, error)` pairs with the winner (FP8:4866, 4950-4954).
- Assert at build time that the grouped geometry fits the smallest G the callers use, or the race silently settles
  on the fallback.
- Compute every candidate's LDS bytes and reject it on the host above 163840 B (gfx950,
  `shared_memory_per_block`) before building or timing it, at the largest tokens or routes per expert the callers
  send. Over the limit a stage-1 launch raised no Python exception, only `hipErrorIllegalState` on stderr; stage 2
  then faulted and ended the process, 3 of 3 runs *(field, E12)*, so one candidate can end the whole race. LLVM's
  "local memory exceeds limit" line appears only on a fresh compile: a stderr scan is not the check (FlyDSL 0.5.0; another toolchain may raise at launch).

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune §8.

## Verify
- A trace of the steady state shows no host-side copy, and host enqueue time is below GPU time.
- The first call of every key is eager, and no race is entered under capture.
- No compile cache is keyed on `M_total` or on tensor identity, and every compile and plan cache is bounded.
- The race's winners were checked on skewed loads and at the deployed tokens per group.
- Every candidate built at least once in a smoke test, with build errors printed.

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune Verify.

## Related
`grouped_group_mapping.md` · `grouped_variable_k.md` · `grouped_lowprec.md` ·
`grouped_measurement.md` · `grouped_correctness.md` · `../gemm/autotune.md` ·
`../gemm/attribution.md` · `../attention/measurement.md` ·
`../flydsl/debug-flydsl-kernel.md`

## Unverified records

Recorded once; no test case covers them.

- §4: emit the layout the kernel reads from the quantizer; a per-call gather repack was an MXFP4 wgrad's largest
  backward overhead *(field, E5)*.
- §5: NT and wgrad must not share a default configuration (`grouped_scheduling.md` §1); a fixed choice per shape
  family can beat a race on synthetic data (`../gemm/autotune.md` §2).

## Evidence

- E1 [2026-07, gfx950, FlyDSL ?, N=?, rocprof kernel trace and wrapper time] grouped MXFP8 quantizer: the padded lengths and offsets computed by ~7 small torch kernels (`ceil` ×2, 2 × `cumsum`, `fill`, `copy`, ~4.4 µs each, launch-bound) ≈31 µs per call; the HIP reference's single-thread `compute_padded_layout_gpu <<<1,1>>>` ~9 µs (Turbo MXFP8 grouped quantization path; recorded by 2026-07-05)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, fp4/fp8 forward ratio against the MXFP8 grouped kernel (E4)] fat-N MXFP4 grouped forward: the entry's per-call `F.pad` of the weight `[G,N,K/2]` for a non-256 N copied the whole weight every call, which the commit names the fat-N bottleneck (gpt-oss MoE shape N5760/K2816; commit:Primus-Turbo@5f0d7fdc, 2026-07-14)
- E4 [2026-07, gfx950, FlyDSL ?, N=?, median; fp4/fp8 forward ratio against the MXFP8 grouped kernel] masked store for a free non-256 N instead of the per-call pad: fat-N N5760/K2816 forward fp4/fp8 0.72–0.89× → 1.46–1.49×, SNR ~15 dB on non-256 N (Turbo MXFP4 grouped GEMM; commit:Primus-Turbo@5f0d7fdc, 2026-07-14)
- E5 [2026-07, gfx950, FlyDSL ?, N=?, full forward+backward vs Triton, median] the quantizer emitting the per-group 512-aligned column-wise layout removed the per-call searchsorted + gather + index_select repack, which the commit names the dominant per-call backward cost; forward+backward vs Triton gate_up 0.79–1.06× → 1.43–1.74×, down 0.64–0.94× → 1.13–1.63× (Turbo MXFP4 grouped wgrad, MoE shapes; commit:Primus-Turbo@6dc9bac9, 2026-07-14)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one MXFP4 fused MoE with one configuration forced at every row count, arms bitwise identical; time ratios at 4 / 16 / 64 / 128 / 256 tokens per expert (1024–65536 tokens), balanced routing: BM 64 / BM 32 1.015 / 1.004 / 0.856 / 0.773 / 0.766, BM 128 / BM 32 1.207 / 1.149 / 0.869 / 0.752 / 0.733, BM 128 / BM 64 1.189 / 1.145 / 1.015 / 0.973 / 0.956, no remap / XCD remap (runs of 16 workgroups) 1.026 / 1.031 / 1.114 / 1.077 / 1.471; skewed (75% of tokens on 8 experts) at 16 / 64 / 128 / 256: BM 64 / BM 32 0.981 / 0.951 / 0.916 / 0.872, BM 128 / BM 32 1.219 / 1.059 / 0.959 / 0.871, BM 128 / BM 64 1.243 / 1.114 / 1.047 / 0.999, no remap / remap 1.007 / 1.010 / 1.015 / 1.039; within 2% of 1 is no difference; control 1.000 (FlyDSL fused MoE, 256 experts, top-1, model dim 4096, inter dim 512) check: checks/moe__grouped_host_autotune__05_5_racing_configurations_when_the_distrib/check_1.py
- E7 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 `--kernel-trace` per cell; in-process additive probe (0/1/2/4 extra launches, slope)] MXFP4 grouped call: the preshuffle `kern_0` 2.08–2.60% of each op and `_grouped_gemm_output_tail_kernel` 0.5–0.9% by the trace, against ~0.15% for the whole steady-state SALU family; additive probe: `kern_0` 20.32 µs traced vs ≈10.2 µs in stream (≈2×; from one duplicated launch with L2 warm, a lower bound), the idle tail kernel 5.10 µs traced vs 1.579 µs (3.2×) (gpt-oss-20b plain MXFP4 grouped MoE GEMMs)
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, host wall time around a synchronized call and process RSS, a fresh FlyDSL disk cache per process; GPU control on the graph timer with the cache flushed; run again on a second GPU] a build cache keyed on the token count and unbounded: 10 entries after 10 distinct counts (64–160 tokens), 23 disk-cache files, first call of a new count 0.87 s against 0.33 ms for a cached one, host RSS +5.3 MB per new count, +0.43 MB per new count with the cache cleared past 4 entries (168–240 tokens); 5 tile configurations selected over 1–65536 tokens; a per-step activation (96 × 4096) freed and made again had the freed one's id(), data_ptr and _version in every step, and a weak reference to the old one was dead in every step; control 1.000 (FlyDSL MXFP4 fused MoE, model dim 4096, 32 experts, top-2, inter dim 4096) check: checks/moe__grouped_host_autotune__03_3_cache_compiled_objects_and_launch_clos/check_1.py
- E10 [2026-11, gfx950 (MI355X), HIP 7.15, torch 2.11.0+rocm10.0.0, N=9 rounds of 50 back-to-back eager calls per arm (median per round), arms in one process and stream] padded group lengths and offsets for two alignments from int64 group lengths, a six-op torch chain against one single-thread HIP kernel, µs per call: G = 8 24.39 / 3.75, G = 32 24.59 / 7.60, G = 384 28.93 / 76.42; every output equal to the reference
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, counters under torch CUDA-graph capture (torch 2.11); graph timer with the cache flushed for the two kernels; run again on a second GPU] captured at 64 tokens: 0 captured kernels executed and 0 output elements written when capture ends, 262144 after one replay; 0 of 3 ways of reading a time gave one under capture, 3 of 3 captures invalidated by the attempt; two independent kernels at 88 tokens 227.2 / 231.2 µs (ratio 1.019, no difference), at 320 tokens 267.1 / 272.3 µs (ratio 1.020); control 1.000 (FlyDSL fused MoE; the two kernels: 513 experts, top-11, model dim 4096, inter dim 512) check: checks/moe__grouped_host_autotune__02_2_two_launch_modes_eager_and_cuda_graph_/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one process per place with a fresh FlyDSL cache, one eager call or the graph timer's rounds; run again on a second GPU] stage-1 route list in LDS, 16384 + 4 · (6 · n_tokens + 1) B, route cap lifted: 256 / 4096 / 6143 tokens (22532 / 114692 / 163820 B) ran, SNR 48.0 / 47.4 / 49.1 dB against aiter's baseline; 6144 / 8192 tokens (163844 / 212996 B): no Python exception, hipErrorIllegalState on stderr, a GPU memory access fault ended the process, on one eager call and (6144) inside the timer's rounds; LLVM's limit line named 163844 / 212996 B; control: the kernel with its 1536-route cap at 256 tokens, 1.000 (FlyDSL fused MoE, 256 experts, top-6, model dim 4096, inter dim 256) check: checks/moe__grouped_host_autotune__08_8_do_not_let_a_race_swallow_build_errors/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] direct per-route kernel (chosen for 1–8 tokens) against sorted two-stage BM 32 kernel (chosen for 16 tokens and up), µs: 9.77 / 11.26 at 1 token, 13.52 / 12.65 at 2, 20.87 / 17.98 at 4, 35.41 / 27.07 at 8, 74.76 / 46.08 at 16, 185.13 / 105.90 at 64, 435.97 / 143.93 at 256; ratio sorted / direct 1.151 / 0.935 / 0.862 / 0.764 / 0.617 / 0.572 / 0.330; SNR against the baseline 26.6 dB (direct) and 33.9–35.6 dB (sorted); routing not varied; control 1.000 (two FlyDSL MXFP4 fused MoE kernels, 256 experts, top-6, model dim 4096, inter dim 512) check: checks/moe__grouped_host_autotune__00_route_here_when/check_1.py
