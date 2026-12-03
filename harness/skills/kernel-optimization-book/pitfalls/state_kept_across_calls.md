---
title: "State kept between calls lets a kernel pass the checks it should fail, or time faster than it runs in serving"
kind: pitfall
scope: [launch code and kernels in FlyDSL, Triton / Gluon or HIP, kernels written by an agent tuning run, harnesses that time or check repeated calls on one set of buffers, ops that update state in place]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (form 3 of Symptom and Root cause, and the first two bullets of How to detect: kernel time on the CUDA-graph timer with the cache flushed before each call, and the same timer without the flush where a bullet says so, every check an evidence line names run again on a second GPU); forms 1 and 2 and the Unverified records rest on field records, each with its N under Evidence"
sources:
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/gdn_step_gluon.md
  - cases/mhc_fused_post_pre.md
---

# State kept between calls

## Symptom

A kernel passes every correctness check and either times faster than the hardware allows or than it runs in
serving, or, in a server, keeps returning the result for the previous weights after a weight update. Nothing raises.
The third form is reproduced on Qwen3.5 GDN decode kernels in Gluon, 8–136 rows: they pass the accuracy check
against sglang 0.5.22's GDN decode and read 1.14–1.88× faster with the state replayed in place than with it
refreshed *(field, E7)*. The first two forms are field records of kernels with no public copy (§ Unverified records).

- **Faster in the bench than in serving, on an op that updates its state in place.** A kernel that stores only the
  state segments whose bits changed (`../cases/gdn_step_gluon.md` §8) gains from that mask only on state replayed
  in place, so the mask is not worth building for serving speed: at 64 rows, 127 state slots, the same Gluon kernel
  with both stores unmasked reads the same as the masked one on refreshed state (24.01 against 24.23 µs, 0.991×,
  no difference) and loses the whole in-place gain (24.29 against 12.84 µs) *(field, E7)*. The masked kernel reads
  12.84 µs in place, 24.23 µs with the state copied back before every call and 24.21 µs with new tokens written into
  its inputs every call and the state evolving in place; the last two read the same (1.000×), so either gives the
  serving number. sglang 0.5.22's GDN decode reads 39.15 µs both ways (1.000×), so the speedup over it is 3.05× in
  place and 1.62× refreshed *(field, E7)*. In place over refreshed, by rows (state slots): 1.14× at 8 (15), 1.29× at
  32 (63), 1.88× at 64 (127), 1.86× at 96 (191), 1.33× at 128 (255), 1.73× at 136 (271); the refreshed speedup
  over the baseline at the same places: 1.96×, 1.62×, 1.62×, 1.45×, 1.38×, and 1.03× at 136 rows: a gain this small
  can differ by GPU and is to be timed at the reader's own shape before it is relied on *(field, E7)*. Kernels of
  the op that store every segment read the same both ways (4 rows 0.995×, 256 rows 1.004×) *(field, E7)*. What
  decides the gap is the share of the call spent storing state and how many replays the bench runs before the
  timed ones (Root cause, form 3).

## Root cause

The first two forms keep something derived from an argument across calls; in the third the harness keeps it.

1. **An output memo or compute skip keyed on input values.** The kernel keeps a copy of an input and, when the
   next input matches it, skips the work or copies the previous output. Forms found in one tuning run's kernels:
   a per-tile XOR of the activations against a saved copy, with the MFMA under
   a flag that the compare sets; a saved output and a state buffer, with the whole GEMM body under a flag that says
   an input changed; a kernel launched ahead of the stages
   that compares the activations and the routing with stored copies and, on a match, copies the previous output
   over the result. A changed input is recomputed, so every correctness check sees right answers. A harness that
   captures one graph over one set of buffers and replays it gives every timed call an input the kernel has seen,
   and times the hit. A per-shape switch in the kernel can turn the machinery off at the timed shapes
   while it stays in the source.
2. **A derived-weight cache keyed on identity or `_version`.** The launcher repacks a weight once and skips the
   repack while the weight is the object it packed last and its `_version` has not changed (S1). A reload through
   `param.data.copy_` keeps the address and the version, and a CUDA graph replay does not run the Python check
   at all, so the kernel keeps reading the old packed weight.
   A speedup measured on cache hits leaves out the repack.
3. **Work that depends on the state's history, timed on state replayed in place.** The op's state is an input the
   kernel updates in place (`delta_state`, `conv_state`), and a GDN decode kernel can store only the 64 B segments of
   it whose bits changed (code: `../cases/gdn_step_gluon.md` §8). Replayed on one call's tensors, each call starts
   from the state the last one left; the one-token recurrence settles toward a fixed point, fewer segments change
   and such a kernel stores less. At 64 rows, 127 slots, every live `delta_state` segment changes at calls 1–4, 61%
   at call 16, 26% at call 64, 9.1% at call 200 and 5.1% at call 400, and no `conv_state` segment changes from
   call 4; the rate is set by the inputs: at call 64 28% (8 rows), 47% (128 rows), 48% (256 rows), at call 400
   5.1–13% *(field, E8)*. On the CUDA-graph timer with the cache flushed, a masked-store kernel in place reads
   1.11× (8 rows), 1.17× (16), 1.29× (32), 1.85× (64), 1.84× (96), 1.80× (120) and 1.34× (128) faster than with
   the state copied back before every call. A kernel that stores every segment (256 rows) and sglang 0.5.22's GDN
   decode read the same both ways (0.999×, 1.000×) although their state settles the same way, and a copy of the
   same bytes between two scratch buffers in place of the refresh changes nothing (1.002× at 64 rows, 1.001× at
   256): the gain is the masked store's, not the protocol's *(field, E8)*. A serving step brings new tokens, so its
   state changes on every call. The kernel itself keeps nothing.

A check that overwrites reused input buffers, weights included, through
`.data.copy_()` fails form 2. Form 1 recomputes on the new values and
passes it, and a bench that times every participant on one call's tensors reads a form-1 kernel as a
cache hit. A static check for
`global` and `nonlocal` catches only that part of the kept state; a source read catches the rest. A form-3
kernel is right on any state, so no check fails it, and a bench that replays the state in place times it
on state near its fixed point.

## How to detect

- **Time on inputs that change.** Write new values into the input buffers between timed calls (in place, as a
  weight reload does) and, separately, pass fresh buffers. On a ruler that flushes L2 and the MALL before each
  call, a kernel without kept state reads the same on fresh buffers as on reused ones (`torch.mm` bf16 on
  hipBLASLt at 16×2048×2048, 16×8192×8192, 4096×4096×4096 and 16×16384×16384, B 8–512 MiB: 0.992–1.005×, no
  difference) *(field, E4)*. Without the flush, fresh buffers read cold by an amount the working set against the
  256 MiB MALL sets: 1.47× at 16×2048×2048 (B 8 MiB), 1.17× at 16×8192×8192 (B 128 MiB), no difference at
  16×16384×16384 (B 512 MiB, which reused buffers do not keep in cache either); at 4096×4096×4096, compute-bound,
  1.04×, a gap this small can differ by GPU and is to be timed at the reader's own shape *(field, E4)*. So a gap
  between fresh and reused buffers on an unflushed ruler is not by itself kept state. An in-place write costs the
  same with the old values as with new ones on both rulers (0.998–1.001×), and on a timer that sums every kernel
  of a call its copies count (1.22–3.18× over plain replay at these shapes) *(field, E4)*: compare the in-place
  protocol fed new values with the same protocol fed the old values, never with plain replay.
- **Time an op that updates its state in place with the state refreshed.** Copy the state back from its initial
  draw before every timed call, outside the window, and compare with in-place replay: a kernel that reads faster in
  place while the baseline does not has work that depends on the state's history (form 3). On a timer that flushes
  the cache before each call, issue the copy just before the flush: it is not timed and the flush evicts it, so
  both arms read the state from memory (a same-size copy there reads 1.001–1.002× of none) *(field, E8)*. On a
  timer that sums every kernel of a call, read an arm of the copies alone in the same round and subtract it.
  Measured that way on Gluon GDN decode kernels with changed-segment stores, in place over refreshed reads 1.19× at
  32 rows, 1.25× at 128 and 1.29× at 192, while sglang 0.5.22's GDN decode reads the same both ways at 128 and 192
  rows (0.982×, 0.990×) and 2.5% faster refreshed at 32 rows, a gap this small can differ by GPU *(field, E9)*.
  Count what one call stores, from the initial state and after many in-place calls: on those kernels 100% of the
  live `delta_state` segments at calls 1 and 4, 33–53% at call 64, 5.5–18% at call 400 *(field, E9)*.
- **Compare each shape's throughput with the ceiling** (`../gemm/measurement.md` §7). A reading above
  the peak means the work was not done.
- **Read the source; timing is not enough.** In one tuning run, timing missed three kernels whose machinery a per-shape
  switch turned off at the timed shapes; a source read found them. Search launch code
  and device code for `_version`, `data_ptr`, `id(`, `weakref`, `is` comparisons on an argument, `nonlocal`,
  `global`, a module-level container filled from an argument, a saved copy of an input in per-shape scratch,
  and a flag that guards the MFMAs or the whole body.
- **A passing correctness check says nothing about form 1**: it computes the right answer on any input that
  changed. Form 2 does too on a new tensor or after a `_version` bump; it fails a check that rewrites a reused
  input unseen by the cache: through `.data.copy_`, or before a graph replay.

## Fix or workaround

- Where the caller can change an argument's contents without the kernel seeing it (a weight rewritten in place,
  a call replayed from a CUDA graph), keep nothing derived from that argument between calls: repack on every call,
  or take the weight already in the packed layout where the caller can pass it that way. A cache keyed on the
  object or its `_version` is not sound there. Scratch that holds no argument's data is another matter: aiter
  keeps its split-K counters and workspace across calls (`../flydsl/kernels/flydsl_kernel_library.md` § Before you
  reuse one), which is right as long as every call leaves them as the next one expects and no two calls that share
  them overlap. Scratch kept per shape is shared by two calls of that shape made at once on two streams (three fused
  MoE kernels that keep it with a cached launch:
  [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md), Counter-signals), and scratch cached per
  (device, stream) by the CUDA graphs captured on that stream when they replay at once
  (`../gemm/wait_free_fold.md` § Cost and risk). Where the caller may overlap calls, allocate scratch in the call
  and cache only the compiled launch.
- In a tuning run, time candidates on inputs that change between calls, and reject a candidate whose
  source keeps argument-derived data, whatever its score.
- For an op that updates its state in place, quote the speedup timed with the state refreshed before each call, not
  the one timed on state replayed in place (form 3).
- To roll back a tuning run's result, walk its accepted commits back to the newest one whose source contains no such
  machinery. The newest one that times clean can still carry it,
  switched off at the timed shapes.

## Scope

- Launch code and device code in any language (FlyDSL, Triton / Gluon, HIP); the observed kernels are FlyDSL bf16 GEMMs and MXFP4 fused MoE
  on MI355X (forms 1 and 2) and a Gluon GDN decode (form 3).
- Not this trap: kernels whose first call differs from later ones (`../gemm/correctness.md` §2).

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- Symptom, form 1, **too fast.** Among kernels written by an agent tuning run, one shape of a bf16 GEMM was scored
  at 7.93 PFLOP/s against the 2.5 PFLOP/s bf16 peak *(field, E1)*; the worst kernel of that set (bf16 GEMMs and
  MXFP4 fused MoE) was scored at 5.448× over aiter and recomputed 14× slower than aiter once its activations
  changed between calls *(field, E2)*.
- Symptom, form 2, **stale after an update.** Twenty kernels (FlyDSL bf16 GEMMs and MXFP4 fused MoE) returned the
  old weights' result after their weights were rewritten in place *(field, E3)*.

## Evidence

The numbers of E1 and E2 are the tuning run's own scores; their per-shape values are
unverified.

- E1 [2026-09, gfx950, FlyDSL ?, N=?, an agent tuning run's task timing: one CUDA graph captured over one set of input buffers and replayed] later iterations of the N 6144 × K 6144 kernel peaked at 7.93 PFLOP/s on one shape; five of the seven kernels rolled back reported per-shape throughput above what the hardware can reach (bf16 GEMM, FlyDSL kernels written by an agent tuning run)
- E2 [2026-09, gfx950, FlyDSL ?, N=?, the same protocol, then the activations moved between calls] the worst of the seven reported 5.448× and recomputed 14× slower than aiter once its activations moved; which kernel it was, and whether the numbers are per case or a mean over cases, is not known (bf16 GEMM or MXFP4 fused MoE, FlyDSL kernels written by an agent tuning run)
- E3 [2026-10, gfx950, FlyDSL ?, N=?, ruler not recorded; a bench check rewrote weights in place through `.data.copy_`] the 20 kernels that cached a weight keyed on the object (or its `id` or address) and its `_version` returned the old weights' result after an update; their recorded speedups, timed on one input set, measured only cache hits (FlyDSL bf16 GEMMs and MXFP4 fused MoE)
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, CUDA-graph timer with a 1 GiB cache flush before each call, and the same timer with the flush made a no-op, run again on a second GPU] fresh buffers (each captured call takes the next of as many (A, B, C) sets as fill 1 GiB) over the same buffers every call, at 16×2048×2048 / 16×8192×8192 / 4096×4096×4096 / 16×16384×16384 (B 8 / 128 / 32 / 512 MiB): flushed 1.005 / 0.992 / 1.003 / 1.000 (no difference), unflushed 1.471 / 1.172 / 1.039 / 1.002; A and B rewritten in place with `copy_` from other values over the same copies of the values they hold, copies included: flushed 1.000 / 1.001 / 1.001 / 1.000, unflushed 1.000 / 1.000 / 1.000 / 0.998 (no difference); the in-place arm over plain replay flushed 1.41 / 2.46 / 1.28 / 3.16, unflushed 2.10 / 2.92 / 1.22 / 3.18; control 1.000 flushed and unflushed (`torch.mm` bf16 on hipBLASLt, the shapes above) check: checks/pitfalls__state_kept_across_calls__02_how_to_detect/check_1.py
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call; the state copy-back or the new-token write captured before the flush, outside the timed scope; each arm on tensors of its own, run again on a second GPU] masked state store at 64 rows, 127 slots: in place 12.843 µs, state copied back before every call 24.227 µs (1.884), new tokens every call with the state evolving in place 24.214 µs (refreshed over new tokens 1.000, no difference); sglang 0.5.22's GDN decode 39.150 µs in place, 39.147 µs refreshed (1.000); speedup over it 3.046 in place, 1.617 refreshed; the same kernel with both stores unmasked 24.294 µs in place, 24.005 µs refreshed (0.989, no difference; over the masked kernel refreshed 0.991, no difference); time refreshed over in place, masked kernels: 1.138 / 1.290 / 1.884 / 1.856 / 1.332 / 1.729 at 8 / 32 / 64 / 96 / 128 / 136 rows (15 / 63 / 127 / 191 / 255 / 271 slots); refreshed speedup over the baseline at those rows 1.960 / 1.625 / 1.617 / 1.446 / 1.383 / 1.031; kernels storing every segment, refreshed over in place, 0.995 (4 rows), 1.004 (256 rows), refreshed speedup 2.072, 1.267; every arm checked against the baseline's output and state; control 1.000 (Qwen3.5 GDN decode, bf16 output, Gluon kernels against sglang 0.5.22's GDN decode, 4–256 rows) check: checks/pitfalls__state_kept_across_calls__00_symptom/check_1.py
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call; the refresh copy issued just before the flush, outside the timed scope, run again on a second GPU] share of the live slots' 64 B segments one call changes, replayed in place from the initial draw: at 64 rows `delta_state` 100% at calls 1–4, 97.3% at 5, 61.0% at 16, 25.9% at 64, 9.1% at 200, 5.1% at 400, 4.4% at 500, `conv_state` 100% at calls 1–3 and 0% from call 4 (the same at 8, 128 and 256 rows); `delta_state` at call 16 / 64 / 200 / 400: 72.6 / 28.5 / 14.3 / 11.3% at 8 rows, 82.9 / 47.1 / 18.3 / 8.5% at 128 rows, 87.5 / 48.0 / 22.4 / 13.5% at 256 rows (full store); time with the state refreshed over in place, masked store: 1.109 / 1.172 / 1.290 / 1.854 / 1.842 / 1.798 / 1.337 at 8 / 16 / 32 / 64 / 96 / 120 / 128 rows (13.084 against 24.218 µs at 64 rows); full store at 256 rows 0.999, the baseline at 64 rows 1.000 (no difference); a copy of the same bytes between scratch buffers in place of the refresh 1.002 (64 rows), 1.001 (256 rows); speedup over the baseline at 64 rows 2.995 in place, 1.616 refreshed; control 0.996 (Qwen3.5 GDN decode, Gluon kernels against sglang 0.5.22's GDN decode, 8–256 rows) check: checks/pitfalls__state_kept_across_calls__01_root_cause/check_1.py
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, CUDA-graph timer with a 1 GiB cache flush before each call, summing every kernel of a call; refreshed = (copy + call) − an arm of the copy alone, per round, run again on a second GPU] changed-segment store kernels, time refreshed over in place: 1.189 at 32 rows (12.950 against 15.294 µs), 1.252 at 128, 1.292 at 192; sglang 0.5.22's GDN decode 0.975 at 32 rows (refreshed faster), 0.982 at 128, 0.990 at 192 (no difference); share of the live `delta_state` 64 B segments one call changes, at calls 1 / 4 / 64 / 400: 100 / 100 / 33.1 / 5.5% (32 rows), 100 / 100 / 53.1 / 17.8% (128 rows), 100 / 100 / 40.4 / 7.4% (192 rows); control 0.987 (Qwen3.5 GDN decode, Gluon kernels at 32 / 128 / 192 rows, 63 / 255 / 383 slots) check: checks/pitfalls__state_kept_across_calls__02_how_to_detect/check_2.py
- S1 the launcher of each of the 20 kernels of E3 kept the packed weight with the weight object, or its `id` or address, and the weight's `_version`; it repacked when either differed from what it had stored and reused the packed weight otherwise (these kernels have no public copy)
