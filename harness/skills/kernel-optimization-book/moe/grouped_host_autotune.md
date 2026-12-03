---
title: "Grouped GEMM — host path, launch modes and autotune"
kind: method
lever: grouped_host_autotune
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, cuda-graph, autotune, beta-accumulate]
flydsl: 0.3.2
basis: "measured N=3, graph timer with the cache flushed, each check run again on a second GPU, for the statements whose Evidence lines end with a check (§2, §3, §5, §8); the others rest on field records, each with its N under Evidence, or on Primus-Turbo's source at ca1fdd67"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_utils.py
  - cases/fused_moe_shuffled_16x16.md
---

# Host path and autotune for grouped GEMMs

> The host side of a grouped GEMM: keeping the steady state free of device→host copies, launching under CUDA
> graphs and in eager mode, what to cache and under which key, and how to race configurations when the token
> distribution is unknown at dispatch. The dense rules (first-call race, margins, palindrome timing, cache keys,
> the compiled-object launch path) are in `../gemm/autotune.md` (the compiled-object launch path:
> `../flydsl/gemm.md` § autotune §6) and are not repeated. "FP8", "MX8",
> "MX4" are Primus-Turbo's `grouped_gemm_{fp8,mxfp8,mxfp4}_kernel.py` under `primus_turbo/flydsl/grouped_gemm/`,
> at main `ca1fdd67`. FlyDSL facts are v0.3.2.
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use
> them for direction and order of magnitude, not as targets.

## Route here when
- A grouped call costs more host time than kernel time, or stalls on a device→host copy.
- A kernel behaves differently under CUDA-graph capture than in eager mode.
- A cache grows with every step, or returns another call's result.
- The autotuner picks a configuration that loses on the deployed distribution or token count.

## 1. The steady state reads no device data on the host
- **Group metadata stays on the device.** Turbo builds `group_offs [G+1]` (int64) on the GPU from the group
  lengths (`grouped_gemm_compute_offs`, `grouped_gemm_utils.py:28-33`) and the kernels read it from a device
  buffer. Grids come from shapes alone (`grouped_group_mapping.md` §3). Turbo's grouped kernels synchronize
  only inside the first-call race (FP8:2601, 4675).
- **The host may read shapes, never contents.** `M_total` is `tensor.shape[0]` and G is `len(group_offs) − 1`,
  so per-call choices may use `M_total // G`: MX4 picks its NT and wgrad blocking from it (MX4:1164-1170,
  2083-2091), and FP8 adds a coarse M-derived regime to its key (`_np_regime`, FP8:2487; §3).
- **Decisions that need the distribution are made in the kernel.** Reading `group_offs` on the device to choose a
  walk direction or a split (`grouped_variable_k.md` §5, §9) keeps the host path sync-free and graph-safe.
- **Derived offsets are one device kernel, not a chain of torch ops, while G is small.** *(field, E1)* Computing an MX
  quantizer's padded group lengths and offsets with ~7 small torch kernels cost ~31 µs per call (each ~4.4 µs,
  launch-bound); a single-thread device kernel that derives them from the tight int64 offsets (the HIP reference's
  form) takes ~9 µs. That thread walks the groups serially, about 0.2 µs per group, so *(field, E10)* it was
  3.2–6.5× cheaper than a six-op torch chain at G = 8–32 but 2.6× dearer at G = 384 (76 against 29 µs per call).
  Launch it from the quantizer's host launcher. Moving a quantizer's group search to host-side torch ops costs
  the same way (`grouped_lowprec.md` §5).

## 2. Two launch modes: eager and CUDA-graph capture
- **Make the first call of every key eager.** Under CUDA-graph capture nothing runs and nothing can be timed:
  *(field, E11)* on a FlyDSL fused MoE captured at 64 tokens, 0 captured kernels had executed and 0 output elements
  were written when capture ended (262144 after one replay), and each of three ways of reading a time
  (`Event.elapsed_time`, `event.synchronize()`, `torch.cuda.synchronize()`) raised and invalidated the whole
  capture, 3 of 3. A tuner therefore checks `torch.cuda.is_current_stream_capturing()` before it times anything.
  Under capture it returns a static configuration and does not cache it, so a later eager call still races (Turbo's
  MX8 does this, MX8:1722-1723). A process that captures once and then only replays has no later eager call: run
  one eager call per key (every static shape and M regime the graphs will capture) before capture, or the static
  configuration is what runs. What a frozen choice costs depends on the candidates: *(field, E11)* two independent
  FlyDSL fused-MoE kernels (513 experts, top-11, model dim 4096, inter dim 512) showed no difference at 88 tokens and
  a 2.0% gap at 320 tokens. A gain this small can differ by GPU; time it at your own shape before relying on it.
- **Launch helpers from the GEMM's host launcher.** Scale repack then GEMM (MX8:1101-1120), GEMM then split-K reduce
  (FP8:4617): one launcher call, stream order for free.
- **A run-time dispatch layer costs host time**; re-measure the
  host path after adding any dispatch logic (`../gemm/autotune.md` §6).

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune §2.

## 3. Cache compiled objects and launch closures, keyed on static shape
- **Never key on tensor identity alone** (`../gemm/autotune.md` §5). Every grouped call brings new activations, and
  `group_offs` (and gradients, where it computes one) are new at least every step. A tensor freed and made again at
  the same size gets back the freed one's `id()`, `data_ptr()` and `_version`: *(field, E8)* a per-step activation
  of 96 × 4096 on the GPU did so in every step of every run. A key of `(id, data_ptr, _version)` then hits on new
  data each step and returns the previous step's result. Only a weak reference to the old tensor, dead in every
  step, told the two apart, so a cache of quantized activations or derived offsets holds one and checks that its
  source is alive and is the same object. Calls within a step can share one `group_offs` object; Turbo reuses a
  table derived from it only if the object (by weak reference), its `data_ptr` and its `_version` all match
  (`_prov_key` and `check_prebuilt`, in its bf16 grouped kernel for another architecture). A weight-side cache keyed on
  `(id(weight), weight._version)` holds until the weight is updated; add the weak reference where a weight can be
  replaced. Where an optimizer step updates it every step, the forward fills it,
  the backward reuses it and the optimizer bumps the version; its gain there is capped at quantization time over
  step time.
- **Key the compiled object and the race on the static shape plus, at most, a coarse regime derived from M; never
  on `M_total` itself.** The token count is a run-time argument (`m_total`, an int32). The static part is op, N, K,
  G, dtypes, beta and strides/padding. A kernel that makes M a compile-time constant keys on it whether it means to
  or not: *(field, E8)* a FlyDSL MXFP4 fused MoE (model dim 4096, 32 experts, top-2, inter dim 4096) selects only 5
  tile configurations over 1–65536 tokens, yet compiled once for each of 10 distinct counts. Add an M-derived
  regime only where M changes which body is right, as a rule from the grid against the CU count rather than a
  per-M retune: FP8's `_np_regime` (FP8:2487-2494) is 1 when an NN dgrad grid at `BLOCK_M = 128` fits in one round
  of CUs, `G · ceil(pm/128) · ceil(N/256) ≤ num_CUs` with `pm = M_total // G`, and 0 otherwise; regime 1 takes a
  fixed `BLOCK_M = 128` body with no race (FP8:2553-2555; `grouped_tile_pricing.md` §3). Its key is
  `(op, N, K, G, out dtype, operand dtypes, regime, persistent mode, capped CU count, beta, n_stride)`, the CU
  count entering only when the grid is capped (`num_cu if capped else 0`, FP8:2674-2687). Its wgrad key is "never
  per m_total" (FP8:4759); MX8's NT key has no `M_pad` (MX8:933).
- **Why it matters.** `M_total` changes from call to call wherever the token count does; a compile cache keyed on
  it compiles once per distinct count and grows linearly. *(field, E8)* On the fused MoE above, each new count cost
  0.87 s of host time on its first call against 0.33 ms once cached, and added 5.3 MB of host RSS. FlyDSL's on-disk
  cache gained 23 files over the 10 counts, and nothing bounds it. A count first seen while serving stalls that
  call for the length of a compile. Bound every compile cache anyway: *(field, E8)* clearing that cache past 4
  entries cut the growth to 0.43 MB per new count. MX4 clears its caches past 32 entries (`_bound_caches`,
  `_GMXFP4_CACHE_CAP`, MX4:1153-1163). The cost of an entry depends on the kernel: read RSS and first-call time on
  your own kernel over 10 distinct counts.
- **A host plan cache keyed on `M_total` grows the same way.** A per-call plan (output shape, workspace,
  launcher entry) keyed on `M_total` does not recompile, but it gains an entry for every distinct token count.
  Bound it like a compile cache, or keep `M_total` out of its key.

## 4. Never re-pad weights per call
- *(field, E3)* An MXFP4 entry that padded the weight `[G, N, K/2]` on every call for a non-256 N copied the whole
  weight each call, the bottleneck of its wide-N forward.
- Handle ragged dims in the kernel instead: a column mask on the store for a free N (out-of-range columns go to an
  index the descriptor drops), descriptor row bounds for a free M, zero scales past K for an MXFP4 contraction tail
  (`k_real`, MX4:364-373). *(field, E4)* Replacing the per-call N pad with a masked store took one wide-N MXFP4 forward
  from 0.72–0.89× to 1.46–1.49× the speed of the MXFP8 grouped kernel.

## 5. Racing configurations when the distribution is unknown
**The tile size is a configuration whose winner moves inside the served range.** *(field, E6)* On a FlyDSL MXFP4
fused MoE (256 experts, top-1, model dim 4096, inter dim 512, balanced routing), BM 128 took 1.15–1.21× BM 32's
time at 4–16 tokens per expert and 0.73–0.87× at 64–256. BM 32 and BM 64 showed no difference at 4–16 tokens per
expert, so a table that picks BM 32 there has no measured win over BM 64.

**What Turbo's grouped tuners do** (each runs once per static key):

| Kernel | Candidates | Probe | Numeric gate | Adoption |
|---|---|---|---|---|
| fp8 NT/NN (`_autotune_np_dispatch`, FP8:2497) | ≤4, cand[0] a static lead | balanced, 1024 and 8192 tokens per group (FP8:2483) | rel-MSE < (2e-2)² against the base at each point | palindrome ratio < 0.985 at every point (FP8:2622) |
| fp8 wgrad (`_autotune_wgrad_dispatch`, FP8:4743) | geometry-ordered list | balanced only (FP8:4772) | gate all first, then time survivors in one interleaved window set (FP8:4920) | faster by 0.2% at every point (FP8:4664) |
| MXFP8 NT (`_select_nt_cfg`, MX8:1005) | 5 | balanced, 2048 and 8192 (MX8:936-939) | against the base, shared output zeroed first | geomean 1.5% faster (MX8:1057) |
| MXFP8 wgrad (`_select_wgrad_cfg`, MX8:1711) | 9 (MX8:1683) | the first call's own operands and distribution | against the base | 1.5% faster; base config under capture or at beta=1 |
| MXFP4 | static tables, no race | — | — | chosen from host-visible extents (MX4:1099-1170) |

Turbo's backend dispatcher likewise tunes on load-balanced group lengths (`grouped_gemm_utils.py:36-60`).
- **Why balanced.** The choice then depends on the static shape only, never on whichever distribution the first
  call happens to carry (`_balanced_group_offs` docstring, FP8:2453-2465). A race on the first call's own data
  caches a choice made for that one distribution, and a balanced race one made for the balanced distribution:
  *(field, E6)* on the fused MoE above at 64 tokens per expert, BM 128 took 0.87× BM 32's time with balanced routing
  and 1.06× with 75% of the tokens on 8 experts. At 128 tokens per expert BM 128 against BM 64 went from 0.97× to
  1.05×; gaps this small can differ by GPU and are to be timed at your own shape before they are relied on. Racing
  balanced makes the choice reproducible, not right for a skewed deployment.
- **What balanced cannot see.** A configuration that ties on a balanced load can separate under skew: *(field, E6)*
  BM 64 and BM 128 showed no difference at 64 tokens per expert balanced, and BM 128 took 1.11× BM 64's time
  skewed. Turbo keeps such a measured optimum as a static lead because "the online race cannot find it"
  (FP8:2470-2475). A balanced-only race adopts such a candidate. Two designs keep it out, and the owner picks:
  exclude candidates whose rank depends on the distribution by construction and race balanced only (Turbo's fp8
  per-tensor wgrad list is all `num_xcd = 1`, FP8:4654-4656), or score each candidate by the worse of a balanced and
  a skewed probe. An XCD remap is not by itself such a candidate: *(field, E6)* on this kernel the remap (runs of 16
  workgroups per XCD) was faster at every balanced point, by 11% / 7.7% / 47% at 64 / 128 / 256 tokens per expert
  and by 2.6% / 3.1% at 4 / 16 (small: time them at your own shape). Under skew it showed no difference at 16–128
  and was 3.9% faster at 256, never slower. The collapse under skew of a remap on Turbo's wgrad
  (`grouped_scheduling.md` §2) belongs to that remap and kernel: time the remap you have under skew before
  excluding it.
- **Ties under balance flip between runs.** The config key has no distribution, so one cached choice serves both
  balanced and skewed calls; candidates within the race's noise flip across cleared-cache runs unless timed as a
  palindrome (`../gemm/autotune.md` §2).
- **Race points are tokens per group, and they are not the deployment's.** Turbo scores two spread points because
  "the swizzle is not M-invariant" (MX8:936-939). A lead changes sign inside the range a MoE is served at:
  *(field, E6)* on the fused MoE above, BM 128 took 1.15–1.19× BM 64's time at 4–16 tokens per expert, showed no
  difference at 64, and took 0.97× / 0.96× at 128 / 256 (small). A kernel chosen for a token range can lose inside
  it: *(field, E13)* on a FlyDSL MXFP4 fused MoE (256 experts, top-6, model dim 4096, inter dim 512), a direct
  per-route kernel chosen for 1–8 tokens was faster than the sorted two-stage BM 32 kernel chosen for 16 tokens and
  up only at 1 token (the sorted one took 1.15× its time). From 2 tokens on it was slower: the sorted kernel took
  0.94× / 0.86× / 0.76× its time at 2 / 4 / 8 tokens and 0.62× / 0.57× / 0.33× at 16 / 64 / 256. The two quantize
  differently (SNR 26.6 against 33.9–35.6 dB), so part of the 1-token gap can be numerics. Race, or check a static
  lead, at both ends of every token range its predicate covers and where tokens per expert crosses each candidate's
  BM (`../gemm/autotune.md` §2; how the race misses it: `grouped_measurement.md` §8). Then check that the real entry
  lands on the lead, by timing the entry against both compiled candidates in one process.
- **Zero the probe output before each candidate.** Candidates share the buffer; one that skips some of its tiles
  would inherit the base's values there and pass the numeric gate (MX8:1040-1042).

## 6. beta in the race
The measured facts (read-back cost by dtype, ranking differences between beta=0 and beta=1, the extra compile
per surviving candidate) are in `grouped_variable_k.md` §10. The mechanics of timing at beta=1:
- Run beta=1 candidates on scratch: every timed launch adds another product into the buffer.
- A beta=1 probe on an uninitialized buffer reads garbage and fails a finiteness gate, and a rel-MSE comparison
  against a reference fails once results accumulate. Either zero the probe output before every launch so
  `C = 0 + acc` matches the beta=0 reference (FP8's NT/NN race, FP8:2500-2502, 2598-2599), or gate at beta=0 and
  time beta=1 builds of the survivors (FP8's wgrad race, FP8:4934-4945).

In FlyDSL: `../flydsl/moe.md` § grouped_host_autotune §6.

## 7. Price helper kernels by launching them once more
A grouped call carries helper kernels: scale repack, quantizer, padded offsets, split-K reduce, output tail. Price
each by adding 0/1/2/4 extra launches in one process and fitting the slope (`../gemm/attribution.md`
§3), not by its trace duration, which overstated near-idle helpers 2–3× (`grouped_measurement.md` §6).
- *(field, E7)* On an MXFP4 grouped kernel the kernel trace put the scale repack at 2.1–2.6% and an output-tail kernel
  at 0.5–0.9% of each call, an overstatement of about 2× (repack, against a lower bound) and 3× (tail); even so they
  outweigh the whole family of steady-state SALU trims (~0.15%).
- Removing a whole helper launch pays unless the work it moves costs more where it lands: folding the MoE sort into a
  wide stage 1, where every workgroup repeats it, lost (`few_tokens.md` § Counter-signals).
  Shrinking the work inside a launch-bound helper does not pay
  (`grouped_sorted_tokens.md` §7); a helper bound by its own work, like a VALU-bound scale repack, does
  pay (`grouped_lowprec.md` §2).

## 8. Do not let a race swallow build errors
- A catch-all around candidate builds turns a build bug into "no working config" (`../gemm/autotune.md`
  §7). Turbo's fp8 wgrad race collects `(config, error)` pairs and logs them with the winner (FP8:4866, 4950-4954).
- Grouped geometry is derived from G and tiles per group (split pieces, slice heads, tiles per workgroup). Assert
  at build time that it fits the smallest G the callers use; otherwise a small expert count fails every fast
  candidate and the race silently settles on the fallback kernel.
- Compute every candidate's LDS bytes at the shape (the sum of its allocations) and reject it on the host above
  163840 B, the 160 KiB a workgroup has on gfx950 (`shared_memory_per_block` of the device properties), before
  building or timing it (`../gemm/autotune.md` §7). Where LDS grows with the batch (a per-expert route list, tiles
  per group, split pieces), compute it at the largest tokens or routes per expert the callers send, not at the
  probe's shape. *(field, E12)* A FlyDSL fused MoE (256 experts, top-6, model dim 4096, inter dim 256) whose stage 1
  holds the expert's route list in LDS needs 16384 + 4 · (6 · n_tokens + 1) B, over 160 KiB from 6144 tokens on; its cap of
  1536 routes keeps it at 22532 B. With the cap lifted it ran correctly at 6143 tokens (163820 B). At 6144 tokens
  (163844 B) and 8192 (212996 B) the stage-1 launch raised no Python exception, only `hipErrorIllegalState` on
  stderr; stage 2 then read route lists that were never written and a GPU memory access fault ended the process,
  on one eager call and inside timing rounds alike, 3 of 3 runs. One over-limit candidate of a multi-launch grouped
  kernel can so end the whole race, and no try/except or output check catches it. LLVM's "local memory (N) exceeds
  limit" names the exact bytes, but only when the kernel is compiled, not from a warm cache: a stderr scan is not
  the check. This was measured with FlyDSL 0.5.0; another toolchain may raise at launch instead.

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

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §4: produce the layout the kernel reads in the quantizer. *(field, E5)* An MXFP4 wgrad that re-packed column-wise
  operands to per-group 512 alignment with gather ops on every call lost its largest per-call backward overhead once
  the quantizer emitted that layout directly.
- §5: **separate defaults per path.** NT and wgrad must not share a default configuration (a shared one collapsed an
  MXFP4 wgrad, `grouped_scheduling.md` §1); fixing each path's choice per shape family can beat a race on
  synthetic data (`../gemm/autotune.md` §2).

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. "Turbo" is Primus-Turbo. A line whose only reference is a note gives the month of that note ("recorded by"); such notes rarely state N.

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
