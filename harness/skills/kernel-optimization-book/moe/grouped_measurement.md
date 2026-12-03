---
title: "Grouped GEMM — measuring: distributions, the deployment's operating point, trace FLOPs, per-cell noise"
kind: method
lever: grouped_measurement
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, kernel-A/B]
basis: "measured N=3 (graph timer with the cache flushed, or the readings each Evidence line names) where the Evidence line ends with a check; the rest are field records with their N under Evidence"
flydsl: 0.3.2
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:benchmark/ops/training/config.py:487-497
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2453-2467
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2483-2484
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2622
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:4772-4777
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/mxfp4_moe_gluon_dim3072.md
---

# Measuring a grouped GEMM

> The shared protocol is in `../gemm/measurement.md`, probes and power-cap pricing in `../gemm/attribution.md`. This
> card is what the group dimension adds: the token distribution as an axis, the deployment's operating point, FLOPs
> from a model's trace, and per-cell floors.

## Route here when
- Building or inheriting a grouped-GEMM benchmark, scorer or autotune race.
- A kernel-only gain does not show up in the model's step, or the bench and a trace disagree.
- A delta sits near 1% on skewed cells, or two runs of identical code disagree.

## 1. The table: geometries × projections × layouts × distributions

- **Several model geometries, both projections, every layout the deployment runs:** gate_up (N = 2 · intermediate,
  K = hidden) and down (N = hidden, K = intermediate) of at least three models, each layout launched (NT alone
  without gradients; NT, NN, TN with them), at the deployed per-call tokens per group plus one size each side. Score
  the geometric mean across geometries: one geometry lets NT changes overfit (`grouped_workflow.md` §8).
- **Every distribution is a column:** balanced; mild random skew (`grouped_correctness.md` §2); heavy skew (one group
  holds about half the tokens); one-hot; empty groups; the deployment's measured histogram.
- **Time each skew column at each token count; one count does not give the direction at another.** *(field, E28)*
  On a fused MoE (256 experts, top-1), half the tokens on one expert read 102.2 against 135.2 µs balanced at 512
  tokens, 177.5 against 172.3 µs at 4096 (a 3% gap, to be timed at your own shape).
- Report every cell and each pass's skew-to-balanced ratio, not only the geomean (`../gemm/measurement.md` §4).

## 2. Lock the deployment's operating point

Copy these from the deployment, not from a previous bench:

| Condition | What goes wrong when it drifts |
|---|---|
| Groups per call (local experts = experts / EP) | a kernel built for one G can give wrong output at another |
| Per-call tokens per group | the step aggregate is several calls; a bench at the aggregate size reads high |
| Histogram of tokens per group | balanced-only benches miss every skew effect |
| beta and the accumulator dtype | the C read-back of beta=1 scales with the accumulator width |
| Eager or graph replay | host costs are present in one and hidden in the other |
| Every argument the call site passes | one optional argument can select another body |

- **Bench at the deployed G, and check the output there first.** *(field, E24)* A fused MoE built for 32 local
  experts gave 0.3–3.7 dB SNR at 64; the one built for 64 ran correctly at 32 at no time difference at 16, 64 and 256 tokens. That is one pair
  of kernels: time both at the deployed G.
- **Per call, not per step** (`../gemm/measurement.md` §7): with micro-batches each call sees one micro-batch's
  tokens. Confirm the size by matching each kernel's launched grid in a trace exactly.
- **Pad the contraction axis the way the deployment does** (`grouped_lowprec.md` §6); count useful FLOPs unpadded.
- **Accumulator dtype:** time a wgrad with the deployed accumulator dtype; the beta=1 read-back is priced in
  `grouped_variable_k.md` §10.
- **Graph replay hides host enqueue, not kernel boundaries.** *(field, E5)* One extra small kernel on the dependency chain
  (64 and 128 tokens per call) still cost a full launch per call under replay (`grouped_sorted_tokens.md` §7).

## 3. Reading a model's trace: per-call sizes and FLOPs

- **Read sizes, do not reconstruct them.** Pair each GPU kernel with its CPU op through `External id` and read
  `Input Dims`: `A = [M_total, K]`, `B = [G, N, K]` give G and `M_total / G`; the histogram is in `group_lens`.
- **Do not divide by the layer count:** every layer routes every token again (tokens × top-k per layer).
- **One kernel name, several logical GEMMs:** gate_up and down launch the same kernel. Split calls by duration
  cluster and check the parts sum back to the aggregate.
- **A call that overlaps another stream's kernels reads long, in the tail, not the median.** *(field, E29)* Under a
  full-bandwidth HBM copy on a second stream a fused MoE took 1.94–1.97× its alone time; with 1 call in 4 overlapped
  the overlapped calls were 89–100% of those above 1.3× the median while the median barely moved. Mark the
  overlapped calls and compare a bench with the others, minimum with minimum. A copy uses every CU and all of HBM, a
  collective's kernels few CUs, so these slowdowns are an upper end. A ruler summing every kernel of a captured graph
  counts the other stream's work too.
- A trace and a bench differing by an order of magnitude: check the FLOP accounting (layers, top-k, padding) first.

## 4. Timing hygiene

- **Keep compilation out of the timed region.**
- **Keep the host out of the GPU window** (`../gemm/measurement.md` §6) and assert `t_host < 0.9 · t_gpu`.
- **Give beta=1 a fresh accumulator every repetition.** *(field, E25)* After 100 repetitions C held 99.6–100.4× one pass. A
  bf16 C stops growing silently (no inf); an fp16 C overflows. Re-zero or re-copy C each repetition and check the
  last output against one pass. These are the accumulator's contents; their effect on time was not measured.
- **Freeze the denominator.** When a score compares two operating points of one kernel, a live denominator rewards
  slowing it down: use a frozen copy of the base kernel in the same interleaved window plus a live guard. Set the
  guard's tolerance from its reading on unchanged code: *(field, E10)* never below 0.9956 (min of four) or 0.9972
  (geomean of four), on interleaved graph-timed rounds of one fused MoE, so a 0.99 guard passes the baseline on that ruler; prefer the geometric mean.
- **Version A/B in one process** (`../gemm/measurement.md` §1): load each arm as its own module from its own folder
  *(field, E26)*. Bit-identical outputs do not show two binaries ran: two K splits gave identical bits at m = 4 and 1.235×
  the time. When the ratio also reads ~1.0, prove two binaries (ISA hash, kernel name, a knob that must move the time).

In FlyDSL: `../flydsl/moe.md` § grouped_measurement §4.

## 5. Noise per cell and arm order

- **The floor belongs to the cell.** *(field, E12)* A code-identical control read −0.02% on a balanced cell and +1.39%
  on a skewed one. Set thresholds per cell; keep the draw and the autotuned configuration identical across arms.
- **On a paired, graph-timed ruler skew does not widen the floor:** *(field, E28)* a control read 0.9998–1.0003 on
  balanced, heavy and one-hot cells of a fused MoE. A floor near 1% on a skewed cell points at the ruler first.
- **Decide on paired ratios of arms that share tensors.** *(field, E13)* Two builds on the same tensors read
  0.9998–1.0002; a ratio against an arm with its own inputs is no tighter than one arm's absolute time.
- **Detrend with an in-run control arm:** *(field, E14)* a control drifted 1.8% over six runs; normalize each run by
  its own control.
- **Arm order** follows `../gemm/measurement.md` §2–§3. *(field, E15)* Cells a knob could not touch read ~0.5 pp low
  in whichever arm ran first: use the untouched pass's cells as the drift ruler (`../gemm/measurement.md` §4).

## 6. Small kernels and ISA statistics

- **Price small kernels additively** (0, 1, 2, 4 extra launches, fit the slope; `../gemm/attribution.md` §3).
  *(field, E16)* `rocprofv3` start→end gave an idle tail kernel 5.10 µs against a marginal 1.58 µs, and a candidate
  priced at +0.374% from the trace measured +0.107%. The inflation is not a fixed factor *(field, E23)*.
- **Split ISA dumps per kernel before counting.** *(field, E17)* `hipcc -S` puts every `__global__` of a translation
  unit in one `.s`; FlyDSL 0.5.0 (`FLYDSL_DEBUG_DUMP_ASM=1` with `FLYDSL_RUNTIME_ENABLE_CACHE=0`) writes one
  `15_final_isa.s` per `@flyc.kernel`. List the `.amdhsa_kernel` names; with more than one, cut each kernel out.
- **Say which MFMA utilization you report**, wall or steady state (`grouped_workflow.md` §5).

## 7. Power, clocks, and comparisons across precisions

- **Read board power and sclk over a sustained pass before pricing a cycle-saving lever.** Being at the cap does not
  by itself hand a saving back: *(field, E27)* a grouped wgrad at the 1400 W cap, torch tensorwise fp8 against bf16 (not FlyDSL kernels), kept
  the clock within 1% and 0.94–0.98 of its cycle saving reached wall time. How much returns depends on the lever
  (`../gemm/attribution.md` §4): compare cycles (time × sclk) and wall of both arms over sustained passes. Below the
  cap a clock reading does not price time.
- **Compare precisions on equal terms** (`grouped_lowprec.md` §8; `../attention/measurement.md` §5).

## 8. The race is a ruler too

*(field, E30)* Race points at two token counts do not bound the counts between them: on a Triton fp8 blockwise dense GEMM (N 3072, K 1536, m standing for
tokens per group; not a grouped kernel) group_m 4 over 8 read 0.964 at
m = 2048 and 0.942 at 5120, no difference at 3072, 4096 and 8192. Race at the deployed tokens per group and histogram
(`../gemm/autotune.md` §2); remedies in `grouped_host_autotune.md`.

## Verify
- [ ] ≥3 geometries × both projections × every deployed layout × balanced, heavy-skew, one-hot, empty-group columns.
- [ ] G, tokens per group, histogram, padding, beta, accumulator dtype, graph mode and call-site arguments copied from
      the deployment; launched grids match a trace.
- [ ] beta=1 timing uses a fresh accumulator per repetition.
- [ ] Each cell has its own A-vs-A floor from this session; decisions use paired differences.
- [ ] Small-kernel prices come from additive launches, not trace durations.

In FlyDSL: `../flydsl/moe.md` § grouped_measurement Verify.

## Related
`../gemm/measurement.md` · `../gemm/attribution.md` · `grouped_correctness.md` · `grouped_host_autotune.md` ·
`../attention/measurement.md`

## Unverified records

Recorded once on kernels not in this repository; measure before acting.

- §1 **The extreme cells are real:** *(field, E1)* a one-hot cell reproduced the slowest trace wgrad call within 1%.
- §2 **Copy the call site's arguments, not only its shapes.** *(field, E2)* A bench passing a CU count ran the
  persistent body, the deployment the other: every bench win was a loss on the deployed body; with two smaller causes, the bench's 4.3%
  saving was 0.84% in training.
- §2 **Screen with kernel-only, decide in the step:** *(field, E6)* kernel time converted to step time at 81% over one
  series of changes; a probe 0.5% faster on the deployed grid was 0.71% slower in training.
- §3 **A running model's trace carries contention:** *(field, E7)* the median read 4–8% low; *(field, E8)* the
  long-tail calls overlapped collectives.
- §4 **A probe tree goes stale when the tree under test is refactored** *(field, E11)*: re-measure on the tree that
  will land, with every file it changed.
- §6 **Count over a steady-state window:** *(field, E18)* boundary variants put 6.6 instructions per MFMA over the
  whole loop region against 3.2 in the steady state.
- §8 Turbo's fp8 race scores on balanced offsets at 1024 and 8192 tokens per group (`grouped_gemm_fp8_kernel.py:2453-2467`,
  `:2483-2484`), its wgrad race on a balanced load (`:4772-4777`). *(field, E21)* An arm that won at the deployed size
  missed the 1.5% adoption margin (`_NP_RACE_MARGIN`, `:2484`, `:2622`) at the race points.

## Evidence

"FlyDSL ?": the run did not print its version. `Turbo fork <rev>` names the Primus-Turbo fork commit that ran, where the record gives one.

- E1 [2026-08, gfx950, FlyDSL ?, Turbo fork 527e62c7, N=?, bench one-hot cell against the slowest trace call] the frozen wgrad's down projection read 800–804 TF/s on the bench's one-hot cell (three baseline reads); the slowest wgrad down call of the training trace read 797 TF/s (2726.6 µs) (gpt-oss-20b tensorwise fp8, G=32; the training trace's kernel file is that of 527e62c7: Primus-Turbo@c932b278)
- E2 [2026-09, gfx950, FlyDSL ?, Turbo fork rev ?, N=? (two training A/B pairs), training step wall; per commit the same shapes timed on both grids] the bench scored the tuning run at spd 1.0453 (−4.3% time), training −0.84% (750.90 → 744.60 ms); on the deployed grid (`num_cu` not passed) its commits read 1.0107 / 1.0156 / 1.0165 of the base time, on the bench's `num_cu=256` grid 0.9945 / 0.9782 / 0.9656 (gpt-oss-20b fp8 grouped MLP step; spd = 707.1 / step_ms)
- E5 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score under graph replay] launching a MoE sorting kernel once more cost +2.29 µs at 64 tokens and +2.41 µs at 128; the batch sizes that do not run it did not move (a MoE sorting kernel, GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E6 [2026-09, gfx950, FlyDSL ?, Turbo fork rev ?, N=? (two training A/B pairs), training step wall] compute kernels −7.78 ms per step gave −6.31 ms of wall (81%); with the grouped GEMM files reverted, the deployed-grid single-GPU probe read 0.5% faster and training 0.71% slower (gpt-oss-20b)
- E7 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=1 profiled step (24 calls per shape), training trace] the per-shape median took 4–9% longer than the minimum (throughput 4–8% low) from concurrent work; the minimum, a call without contention, gives the kernel's speed (gpt-oss-20b fp8 training trace, EP1, G=32, six grouped GEMM shapes)
- E8 [2026-08, gfx950, FlyDSL ?, Turbo fork 527e62c7, N=? (one rank-0 trace, steps 30–32), training trace, kernels paired with ops by External id] in every layout the long-tail calls (duration above 1.3× the median) overlapped NCCL kernels for 96–100% of their duration on average, the other calls 0–7% (gpt-oss-20b training trace; Primus-Turbo@c932b278)
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, interleaved paired rounds, run again on a second GPU] identical code, a frozen copy in its own module against the live build: frozen/live 0.9983–1.0021 at every place (no difference); 12 guard readings per place and statistic: min of four rounds 0.9956–1.001, geometric mean of four 0.9972–1.003 (delivered fused MoE, model_dim 4096, 32 experts, top-2, inter_dim 4096, 16 / 128 / 512 / 2048 / 8192 tokens, arms on the same or on separate tensors) check: checks/moe__grouped_measurement__04_4_timing_hygiene/check_1.py
- E11 [2026-08, gfx950, FlyDSL ?, Turbo fork, N=3 reads, the tuning run's scoring script] the wgrad half of a band remap, +4.8% on a probe tree copied before a refactor, read 1118.24 / 1115.72 / 1119.97 with one of three changed files synced; with all three, gm 1161.93 → 1165.93 (+0.34%), min 1031.2 → 1042.0 (+1.05%) (gpt-oss bf16 grouped GEMM)
- E12 [2026-09, gfx950, FlyDSL 0.2.4, Turbo fork rev ?, N=4+4 samples, `--diag` gemm-only arms in one run, A-vs-A on a code-identical control arm] the control arm read −0.02% on the balanced cell and +1.39% on the skewed cell (gpt-oss fused GLU/dGLU grouped GEMMs, fc2_dglu)
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] four placements (0 / 1 / 4 / 16 GiB allocated before the inputs) × 3 processes: the delivered kernel's median 28.54–28.67 µs (512 tokens, skewed) and 187.6–188.2 µs (8192 tokens, balanced); a second build of the same sources on the same tensors 0.9998–1.0002; aiter's fused MoE, on tensors of its own, 1.4943–1.5019 and 1.2030–1.2092 of the delivered kernel's time (delivered FlyDSL fused MoE, model_dim 4096, 256 experts, top-1, inter_dim 512) check: checks/moe__grouped_measurement__05_5_noise_per_cell_and_arm_order/check_2.py
- E14 [2026-09, gfx950, FlyDSL 0.2.4, Turbo fork rev ?, N=6 back-to-back runs, code-identical control arm] the control arm drifted from 1.2731 to 1.2505 (−1.8%) (gpt-oss fused GLU/dGLU grouped GEMMs)
- E15 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=5 base→candidate and 3 candidate→base pairs] gate_up wgrad canon +1.70 pp in one order and +2.34 pp in the other; the forward cell the wgrad-only knob cannot touch read ~0.5 pp low in whichever arm ran first (gpt-oss MXFP4 grouped GEMM)
- E16 [2026-09, gfx950, FlyDSL 0.2.4, Turbo fork rev ?, N=4–5 samples per arm (ABBA) for the measured difference; additive probe of 0/1/2/4 extra launches in one process] an idle tail kernel read 5.10 µs from rocprofv3 Start→End against a marginal 1.579 µs; the preshuffle kernel 20.32 against ≈10.2 µs, the latter from one duplicated launch with L2 warm (a lower bound); a candidate priced at gm +0.374% from rocprof was worth +0.121% at the probe's price and +0.107% in the measured difference (gpt-oss MXFP4 grouped MoE MLP GEMMs, fc2_fwd)
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0 and hipcc, N=3, `.amdhsa_kernel` blocks counted in each ISA dump, run again on a second GPU] FlyDSL fused MoE d0d05b32, one `@flyc.jit` launching route, gemm, moe1, moe2 and reduce kernels: five `15_final_isa.s` dumps of one kernel each; `hipcc -S` of a `.hip` file with two `__global__` kernels: one `.s` holding two check: checks/moe__grouped_measurement__06_6_small_kernels_and_isa_statistics/check_2.py
- E18 [2026-07, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, static ISA histograms] whole main-loop region: wgrad 7581 instructions / 1152 MFMA = 6.6 per MFMA, NT 4546 / 1104 = 4.1; steady-state window `mfma[8..40]`: wgrad 106 / 33 = 3.2, NT 111 / 33 = 3.4 (MXFP8 grouped wgrad with four boundary variants, NT with two)
- E21 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=5 palindrome rounds, isolated kernel] the `(num_xcd, group_m) = (8, 4)` arm read +2.5–2.9% at the deployed 4096 tokens per expert and −0.94% / +0.54% at the race's 1024 and 8192 tokens (geomean ≈ +0.2%) (gpt-oss-20b down-projection padN dgrad NN, tensorwise fp8)
- E23 [2026-11, gfx950 (MI355X), HIP 7.15, rocprofv3 1.3.5, N=10 rounds of the additive slope (0/1/2/4 extra launches, one stream) and 3 under `--kernel-trace`] marginal against traced Start→End median, µs: an empty kernel 1.551 / 3.96, a 256-workgroup kernel that returns at once 1.504 / 3.96, a 16 MiB copy 4.216 / 5.36, a dependent-FMA kernel 9.050 / 9.0
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] at 32 local experts, the kernel built for 64 over the one built for 32: 0.9996 / 1.0064 / 0.9971 at 16 / 64 / 256 tokens (native 33.379 / 55.261 / 78.278 µs), no difference; the kernel built for 32, run at 64 local experts, 0.3–3.7 dB SNR against the native kernel's 36 dB, so not timed (two delivered fp8 fused MoE kernels of one model, model_dim 4096, inter_dim 2048, top-6, 256 experts) check: checks/moe__grouped_measurement__02_2_lock_the_deployment_s_operating_point/check_2.py
- E25 [2026-11, gfx950 (MI355X), torch 2.11.0, N=3, accumulator contents read back after R beta=1 repetitions with no reset, run again on a second GPU] max abs C after R repetitions over one pass, C 512 × 512, 2048 tokens of contraction, product in fp32 added into C of the accumulator dtype: R=100 bf16 99.6, fp16 100.4, fp32 100; R=1000 bf16 316.7, fp16 316.6 with 31,930 of 262,144 elements non-finite, fp32 1000; product scale 1e33: bf16 90.34 (R=100) and 411.2 (R=1000), 0 non-finite; scale 1e35: 121,300 bf16 and 118,500 fp32 elements non-finite after 100 check: checks/moe__grouped_measurement__04_4_timing_hygiene/check_2.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 2 waves over 4 waves splitting K: 6.466 / 5.258 µs = 1.2353 at m = 4 with 0 of 4096 output elements differing, 9.270 / 8.632 µs = 1.0751 at m = 64 with 22 of 65,536 differing, 1.0007 at m = 16 (same configuration); the same source from a second folder 1.0005–1.0008; a module edited in place and loaded again under a new name gave the edited kernel's bits at m = 4, 16 and 64 (delivered FlyDSL bf16 GEMM, N 1024, K 7168, both arms loaded in one process) check: checks/moe__grouped_measurement__04_4_timing_hygiene/check_3.py
- E27 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, sustained 7 s passes timed with a wall clock over 8-call batches, sysfs power and sclk per segment, 1400 W cap, run again on a second GPU] medians, fp8 / bf16: gate_up 4096 tokens per group 3100.7 / 3327.1 µs (1.0741), 1398 / 1398 W, 1659 / 1663 MHz, 1402 / 1307 TF/s; gate_up 1024 1033.5 / 1338.2 µs (1.2964), 1400 / 1399 W, 1657 / 1666 MHz, 1052 / 812.4 TF/s; gate_up 256 585.4 / 1009.7 µs (1.7280), 1399 / 1382 W, 1659 / 1680 MHz, 464.2 / 269.2 TF/s; down 4096 1534.1 / 2226.1 µs (1.4505), 1329 / 949 W, 1752 / 2383 MHz, fp8 segments 901–1400 W and 1662–2390 MHz at 1407–1421 TF/s; down at G=8, 256 tokens 70.7 / 166.9 µs (2.3889); share of the fp8 cycle saving reaching wall time, median of 9 segment pairs: 0.94 (gate_up 4096), 0.98 (1024), 0.98 (256), 1.00 (down 4096, segment pairs 0.60–30), 1.00 (G=8) (variable-K grouped wgrad at gpt-oss-20b shapes, G=32 unless stated, gate_up N 5760 K 2880, down N = K = 2880; torch `_scaled_grouped_mm` tensorwise fp8 against `_grouped_mm` bf16) check: checks/moe__grouped_measurement__07_7_power_clocks_and_comparisons_across_pr/check_1.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, 16 paired rounds, run again on a second GPU] code-identical control 0.9998–1.0003 at every cell, pooled bounds inside 0.9987–1.0009; times, 256 experts top-1: 512 tokens balanced / heavy (half the tokens on one expert) / one-hot 135.2 / 102.2 / 24.52 µs, 4096 tokens 172.3 / 177.5 / 48.58 µs; 513 experts top-11, 160 tokens, balanced / one-hot 259.3 / 51.1 µs; SNR against aiter on the same ids 28.6–30.0 dB (256 experts), 45.4 dB (513) (delivered FlyDSL fused MoE kernels, routing rewritten per cell) check: checks/moe__grouped_measurement__00_route_here_when/check_1.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, HIP events around the call on its own stream, cache flushed, an HBM copy on a second stream, run again on a second GPU] alone 190.7 / 350.8 µs at 2048 / 16384 tokens (alone again 1.022 / 0.996); under a full-length copy 367.9 / 699.4 µs (1.939 / 1.974×); under a copy a tenth that size, covering ~1/3 of the call, 219.7 / 369.6 µs (1.166 / 1.048×); at 64 tokens alone 48.6 µs with alone again 1.10, full overlap 111.1 µs (2.28×); median over minimum of clean calls 1.015–1.020, of a series with 1 call in 4 overlapped 1.019–1.026; overlapped share of the calls above 1.3× the median 0.89–1 (delivered FlyDSL fused MoE, model_dim 4096, 32 experts, top-2, inter_dim 4096) check: checks/moe__grouped_measurement__03_3_reading_a_model_s_trace_per_call_sizes/check_1.py
- E30 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] group_m 2 / 4 / 8, µs: m=2048 17.93 / 17.77 / 18.43; 3072 24.57 / 24.67 / 24.82; 4096 25.54 / 25.72 / 25.90; 5120 40.13 / 39.97 / 42.43; 6144 42.65 / 43.10 / 44.35; 8192 47.36 / 47.65 / 47.92; group_m 4 over group_m 8 0.9638 / 0.9936 / 0.9930 / 0.9420 / 0.9714 / 0.9949, over group_m 2 0.9911–1.0100; control 1.0001 (aiter Triton fp8 blockwise GEMM, 1×128 / 128×128 scales, N 3072, K 1536, group_m forced, m 2048–8192) check: checks/moe__grouped_measurement__08_8_the_race_is_a_ruler_too/check_1.py
