---
title: "State kept between calls lets a kernel pass the checks it should fail, or time faster than it runs in serving"
kind: pitfall
scope: [launch code and kernels in FlyDSL, Triton / Gluon or HIP, kernels written by an agent tuning run, harnesses that time or check repeated calls on one set of buffers, ops that update state in place]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for form 3 and How to detect (CUDA-graph timer, cache flushed, each check run again on a second GPU); forms 1 and 2 rest on field records"
sources:
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_situv2_a8w4_dim3584.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/gdn_step_gluon.md
  - cases/mhc_fused_post_pre.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# State kept between calls

## Symptom

A kernel passes every check and times faster than the hardware allows or than it runs in serving, or keeps returning
the previous weights' result after a weight update. Nothing raises.
Forms 1 and 2 are field records (§ Unverified records); form 3 is reproduced on Qwen3.5 GDN decode kernels in Gluon.

- **Faster in the bench than in serving, on an op that updates its state in place.** A kernel that stores only the
  state segments whose bits changed (`../cases/gdn_step_gluon.md` §8) gains only on state replayed in place: at 64 rows it read 12.84 µs in place and 24.23 µs with the state refreshed, the same as the unmasked kernel
  (0.991×), so its speedup over sglang 0.5.22's GDN decode is 3.05× in place and 1.62× refreshed *(field, E7)*. In
  place over refreshed ran 1.14–1.88× at 8–136 rows; kernels that store every segment, and the baseline, read the same
  both ways *(field, E7)*. Refreshing the state and writing new tokens each call read the same (1.000×): either gives
  the serving number *(field, E7)*.

## Root cause

The first two forms keep something derived from an argument across calls; in the third the harness keeps it.

1. **An output memo or compute skip keyed on input values.** The kernel keeps a copy of an input and, when the next
   input matches it, skips the work or copies the previous output. A changed input is recomputed, so every
   correctness check passes; a harness that replays one graph over one set of buffers times the hit.
2. **A derived-weight cache keyed on identity or `_version`** (S1). A reload through `param.data.copy_` keeps both, and
   a graph replay skips the Python check, so the kernel keeps reading the old packed weight.
3. **Work that depends on the state's history, timed on state replayed in place.** Replayed on one call's tensors,
   each call starts from the state the last one left; the one-token recurrence settles toward a fixed point, so fewer
   segments change and a changed-segment store stores less: at 64 rows every live `delta_state` segment changes at
   calls 1–4, 26% at call 64, 5.1% at call 400 *(field, E8)*. Kernels that store every segment read the same both ways
   although their state settles the same way, and a copy of the same bytes in place of the refresh changes nothing: the gain is the masked store's, not the protocol's *(field, E8)*. A serving step brings new tokens, so its
   state changes on every call.

A check that rewrites reused inputs through `.data.copy_()` fails form 2; form 1 passes it, and a form-3 kernel is
right on any state, so no check fails either.

## How to detect

- **Time on inputs that change**: write new values into the inputs between timed calls (as a weight reload does), and
  compare with the same protocol fed the old values, not with plain replay (a summing timer counts the copies)
  *(field, E4)*. Fresh against reused buffers is the same for a stateless kernel on a flushing ruler
  (`torch.mm` bf16, 0.992–1.005×); unflushed, fresh buffers read up to 1.47× cold, set by the working set against the
  256 MiB MALL, so that gap alone is not kept state *(field, E4)*.
- **Time a state-updating op with the state refreshed**: copy it back before every timed call, outside the window
  (just before the flush *(field, E8)*, or subtract a copies-only arm on a summing timer). Faster in place while the
  baseline is not means history-dependent work (Gluon GDN decode against sglang 0.5.22 at 32–192 rows: 1.19–1.29×
  against 0.982–0.990× at 128–192 rows *(field, E9)*).
- **Compare each shape's throughput with the ceiling** (`../gemm/measurement.md` §7). A reading above
  the peak means the work was not done.
- **Read the source; timing is not enough** (a per-shape switch can turn the machinery off at the timed shapes). Search
  launch and device code for `_version`, `data_ptr`, `id(`, `weakref`, `is` comparisons on an argument, `nonlocal`,
  `global`, a module-level container filled from an argument, a saved copy of an input in per-shape scratch, and a
  flag that guards the MFMAs or the whole body.

## Fix or workaround

- Where the caller can change an argument's contents without the kernel seeing it (a weight rewritten in place, a
  graph replay), keep nothing derived from that argument between calls: repack on every call, or take the weight
  already packed. Scratch that holds no argument's data may persist
  (`../flydsl/kernels/flydsl_kernel_library.md` § Before you reuse one) only if every call leaves it as the next one
  expects and no two calls that share it overlap
  ([fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md), Counter-signals; `../gemm/wait_free_fold.md`
  § Cost and risk); otherwise allocate it in the call and cache only the compiled launch.
- In a tuning run, time candidates on inputs that change between calls, and reject a candidate whose source keeps
  argument-derived data, whatever its score.
- For an op that updates its state in place, quote the speedup timed with the state refreshed (form 3).
- To roll back a tuning run, return to the newest commit whose source contains no such machinery, not the newest that
  times clean.

## Scope

- Any language; observed on FlyDSL GEMMs and MoE (forms 1, 2) and a Gluon GDN decode (form 3).
- Not this trap: kernels whose first call differs from later ones (`../gemm/correctness.md` §2).

## Unverified records

Recorded once on kernels with no public copy; measure before acting.

- Form 1, **too fast**: one shape of an agent-written bf16 GEMM scored 7.93 PFLOP/s against the 2.5 PFLOP/s bf16 peak
  *(field, E1)*; the worst kernel of that set scored 5.448× over aiter and recomputed 14× slower once its activations
  changed *(field, E2)*.
- Form 2, **stale after an update**: twenty kernels returned the old weights' result after their weights were
  rewritten in place *(field, E3)*.

## Evidence

E1 and E2 are the tuning run's own scores; their per-shape values are unverified.

- E1 [2026-09, gfx950, FlyDSL ?, N=?, an agent tuning run's task timing: one CUDA graph captured over one set of input buffers and replayed] later iterations of the N 6144 × K 6144 kernel peaked at 7.93 PFLOP/s on one shape; five of the seven kernels rolled back reported per-shape throughput above what the hardware can reach (bf16 GEMM, FlyDSL kernels written by an agent tuning run)
- E2 [2026-09, gfx950, FlyDSL ?, N=?, the same protocol, then the activations moved between calls] the worst of the seven reported 5.448× and recomputed 14× slower than aiter once its activations moved; which kernel it was, and whether the numbers are per case or a mean over cases, is not known (bf16 GEMM or MXFP4 fused MoE, FlyDSL kernels written by an agent tuning run)
- E3 [2026-10, gfx950, FlyDSL ?, N=?, ruler not recorded; a bench check rewrote weights in place through `.data.copy_`] the 20 kernels that cached a weight keyed on the object (or its `id` or address) and its `_version` returned the old weights' result after an update; their recorded speedups, timed on one input set, measured only cache hits (FlyDSL bf16 GEMMs and MXFP4 fused MoE)
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, CUDA-graph timer with a 1 GiB cache flush before each call, and the same timer with the flush made a no-op, run again on a second GPU] fresh buffers (each captured call takes the next of as many (A, B, C) sets as fill 1 GiB) over the same buffers every call, at 16×2048×2048 / 16×8192×8192 / 4096×4096×4096 / 16×16384×16384 (B 8 / 128 / 32 / 512 MiB): flushed 1.005 / 0.992 / 1.003 / 1.000 (no difference), unflushed 1.471 / 1.172 / 1.039 / 1.002; A and B rewritten in place with `copy_` from other values over the same copies of the values they hold, copies included: flushed 1.000 / 1.001 / 1.001 / 1.000, unflushed 1.000 / 1.000 / 1.000 / 0.998 (no difference); the in-place arm over plain replay flushed 1.41 / 2.46 / 1.28 / 3.16, unflushed 2.10 / 2.92 / 1.22 / 3.18; control 1.000 flushed and unflushed (`torch.mm` bf16 on hipBLASLt, the shapes above) check: checks/pitfalls__state_kept_across_calls__02_how_to_detect/check_1.py
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call; the state copy-back or the new-token write captured before the flush, outside the timed scope; each arm on tensors of its own, run again on a second GPU] masked state store at 64 rows, 127 slots: in place 12.843 µs, state copied back before every call 24.227 µs (1.884), new tokens every call with the state evolving in place 24.214 µs (refreshed over new tokens 1.000, no difference); sglang 0.5.22's GDN decode 39.150 µs in place, 39.147 µs refreshed (1.000); speedup over it 3.046 in place, 1.617 refreshed; the same kernel with both stores unmasked 24.294 µs in place, 24.005 µs refreshed (0.989, no difference; over the masked kernel refreshed 0.991, no difference); time refreshed over in place, masked kernels: 1.138 / 1.290 / 1.884 / 1.856 / 1.332 / 1.729 at 8 / 32 / 64 / 96 / 128 / 136 rows (15 / 63 / 127 / 191 / 255 / 271 slots); refreshed speedup over the baseline at those rows 1.960 / 1.625 / 1.617 / 1.446 / 1.383 / 1.031; kernels storing every segment, refreshed over in place, 0.995 (4 rows), 1.004 (256 rows), refreshed speedup 2.072, 1.267; every arm checked against the baseline's output and state; control 1.000 (Qwen3.5 GDN decode, bf16 output, Gluon kernels against sglang 0.5.22's GDN decode, 4–256 rows) check: checks/pitfalls__state_kept_across_calls__00_symptom/check_1.py
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call; the refresh copy issued just before the flush, outside the timed scope, run again on a second GPU] share of the live slots' 64 B segments one call changes, replayed in place from the initial draw: at 64 rows `delta_state` 100% at calls 1–4, 97.3% at 5, 61.0% at 16, 25.9% at 64, 9.1% at 200, 5.1% at 400, 4.4% at 500, `conv_state` 100% at calls 1–3 and 0% from call 4 (the same at 8, 128 and 256 rows); `delta_state` at call 16 / 64 / 200 / 400: 72.6 / 28.5 / 14.3 / 11.3% at 8 rows, 82.9 / 47.1 / 18.3 / 8.5% at 128 rows, 87.5 / 48.0 / 22.4 / 13.5% at 256 rows (full store); time with the state refreshed over in place, masked store: 1.109 / 1.172 / 1.290 / 1.854 / 1.842 / 1.798 / 1.337 at 8 / 16 / 32 / 64 / 96 / 120 / 128 rows (13.084 against 24.218 µs at 64 rows); full store at 256 rows 0.999, the baseline at 64 rows 1.000 (no difference); a copy of the same bytes between scratch buffers in place of the refresh 1.002 (64 rows), 1.001 (256 rows); speedup over the baseline at 64 rows 2.995 in place, 1.616 refreshed; control 0.996 (Qwen3.5 GDN decode, Gluon kernels against sglang 0.5.22's GDN decode, 8–256 rows) check: checks/pitfalls__state_kept_across_calls__01_root_cause/check_1.py
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call, summing every kernel of a call; refreshed = (copy + call) − an arm of the copy alone, per round, run again on a second GPU] changed-segment store kernels, time refreshed over in place: 1.189 at 32 rows (12.950 against 15.294 µs), 1.252 at 128, 1.292 at 192; sglang 0.5.22's GDN decode 0.975 at 32 rows (refreshed faster), 0.982 at 128, 0.990 at 192 (no difference); share of the live `delta_state` 64 B segments one call changes, at calls 1 / 4 / 64 / 400: 100 / 100 / 33.1 / 5.5% (32 rows), 100 / 100 / 53.1 / 17.8% (128 rows), 100 / 100 / 40.4 / 7.4% (192 rows); control 0.987 (Qwen3.5 GDN decode, Gluon kernels at 32 / 128 / 192 rows, 63 / 255 / 383 slots) check: checks/pitfalls__state_kept_across_calls__02_how_to_detect/check_2.py
- S1 the launcher of each of the 20 kernels of E3 kept the packed weight with the weight object, or its `id` or address, and the weight's `_version`; it repacked when either differed from what it had stored and reused the packed weight otherwise (these kernels have no public copy)
