---
title: "Grouped GEMM — correctness gates: skewed and empty groups, large G, proven bodies, runtime splits"
kind: method
lever: grouped_correctness
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, split-k]
flydsl: 0.3.2
basis: measured N=3; §2, §4 and the Unverified records rest on source reading and field records
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:651-657
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py:118-197
  - AMD-AGI/Primus-Turbo@ca1fdd67:benchmark/ops/training/config.py:487-497
  - AMD-AGI/Primus-Turbo@ca1fdd67:tests/pytorch/ops/test_grouped_gemm.py:209-224
  - cases/fused_moe_shuffled_16x16.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# Correctness for a grouped GEMM

> What a grouped GEMM's gate must add to a dense one; most cases below passed a gate that reported clean. The general
> rules (gates that reach the changed path, calling twice, bitwise repetition at the timing shapes, waits and
> barriers, inline-asm hazards, random E8M0 exponents) are in `../gemm/correctness.md`. Debugging a kernel already
> known to be wrong: `../flydsl/debug-flydsl-kernel.md`.

## Route here when
- You changed group lookup, tile decode, descriptors, boundary or tail bodies, barriers, waits, fills, or a runtime
  split policy in a grouped kernel, or a dense kernel or helper that grouped kernels import.
- A gate passes on balanced inputs and has not run on skewed ones, empty groups or large G (MoE: skewed routing,
  experts with no route, many experts).

## 1. Determinism is not correctness

A run-to-run check passes an output that is wrong the same way every time: a grouped wgrad whose token tiles
over-ran their group repeated bitwise in 90 of 90 call pairs at every reading down to 0.07 dB *(field, E1)*. Compare
against an fp32 reference built from the dequantized operands, with SNR, on skewed distributions as well as balanced.
- **A token tile that over-runs its group's end stays out of the next group only when every group's length is a
  multiple of the tile's token size.** Group lengths in whole tiles read 55.6 dB, like the correct kernel; 8 balanced
  groups of 509 read 23.0 dB, which passes a 20 dB line; random lengths 11.7 dB *(field, E1)*. Gate with lengths that
  are multiples of no tile size the kernel can pick (a multiple of 64 still fails a 128-token tile), a few tokens
  short of a multiple, and small groups.
- Score each group against the correct kernel's level, not one fixed line: the worst group read 6.4–8.0 dB where the
  whole tensor read 11.7–12.2 dB *(field, E1)*.
- Keep the dense gate's mechanics: at least two calls, NaN-filled outputs between calls, bitwise repetition at the
  shapes you time (`../gemm/correctness.md` §1–§3).

## 2. The distribution set every gate runs

Balanced; mild skew (Turbo's generator, at most 5:1, `benchmark/ops/training/config.py:487-497`); heavy skew (one
group with about half the tokens); near one-hot; one, two and many empty groups
(`tests/pytorch/ops/test_grouped_gemm.py:209-224`); lengths that are multiples of no tile size; the deployment's
measured histogram; sizes whose offset products cross 2^31 elements (§4).

## 3. Empty and zero-length groups

- **Clamp a runtime record count at zero with a signed max before any unsigned clamp or widening.** A per-tile count
  `extent − tile_offset` goes negative for a tile that starts past its group's end; the descriptor then takes its low
  32 bits (or `0xFFFFFFFF` after an unsigned minimum) and the tile reads the next group's or unrelated memory,
  silently while it is mapped. On a FlyDSL grouped load probe the signed max first leaked 0 dwords at every
  distribution; unclamped or unsigned-minimum-only counts leaked 192 to 63,488 dwords; the clamp cost nothing
  measurable on the probe *(field, E2)*. Which inputs expose it depends on the tile layout (only empty groups in the wgrad layout,
  any short group with tiles over a fixed per-group capacity) *(field, E2)*: gate with empty and ragged short groups,
  and check that loads past each group's end return zero, not only that nothing faults.
- **A clamp protects only the descriptor constructions that pass through it.** aiter's
  `create_buffer_resource_from_addr` clamps a count given as a Python int at trace time and passes a runtime count
  through unchanged: built through it the probe leaked like the unclamped construction *(field, E3)*. Search every
  construction (`make_buffer_rsrc`, `make_buffer_ptr` or `make_buffer_tensor` with a record count,
  `buffer_ops.create_buffer_resource*`) and clamp a runtime count where it is computed.
- Check the empty group's output block (`grouped_group_mapping.md` §8, `grouped_variable_k.md` §11).
- **An uninitialized output fakes nondeterminism.** A `torch.empty` output's unwritten region (empty groups, padding
  rows, columns past the real N) holds whatever block the caching allocator recycled, and a whole-buffer fingerprint
  hashes it: it changed in 24 of 24 cells after a nondeterministic scatter-add earlier in the process, even for
  kernels with no split-K *(field, E4)*. Fingerprint only the written region, or prefill the output
  (0 of 24 changed) *(field, E4)*.

## 4. Large G: 64-bit offsets

- A cumulative group offset times a row stride outgrows int32 long before one group does, and the last groups come
  out wrong silently: use a 64-bit descriptor base per group or tile (`gemm_helper.py:118-197`;
  `grouped_group_mapping.md` §7) and check the last groups.
- **A port that raises top-k or the token count multiplies every per-route buffer.** Evaluate each 32-bit element or
  byte offset at the new maximum (routes × row width × bytes per element); where it passes 2^31, divide before
  multiplying or index in 64 bits. The write then lands outside its buffer and the memory fault is reported in
  whichever kernel touches that page next.

## 5. Out-of-bounds reads that only skew exposes

- **Operand layout decides whether the descriptor can clamp a K over-run.** With tokens as the outer dimension
  (`[M_total, R]`), rebase the descriptor at `m_start · R` with `max(M_g · R, 0)` records: the over-run reads zeros.
  With tokens inner (MX wgrad operands `[OUT, M_total]`) one record count covers the row band, so an over-running K
  step accumulates the next group's tokens: guard with a run-time K check (`k < M_g`, `grouped_variable_k.md` §3) or
  pad every group to the K step. Unguarded, the worst group read 4.5–6.4 dB wherever group lengths are not multiples
  of the K step, balanced included, and was exact at balanced 8 × 128 *(field, E20)*: put such lengths in the gate.
- In HIP a record count the compiler cannot prove wave-uniform compiles to a `v_readfirstlane` / `s_and_saveexec`
  waterfall and stays correct *(field, E20)*; a code generator that assumes uniformity takes one lane's value
  (Unverified records).

## 6. Health lines per dtype and reference

- **Separate a test's minimum line from the kernel's clean band.** A correct MXFP4 or fp8 GEMM with bf16 output reads
  about 55.6 dB against fp32 products of its dequantized operands, the bf16 output-rounding floor (aiter's
  `gemm_a4w4`: 55.57–55.58 dB) *(field, E5)*; a 10 dB minimum line sits 45 dB below. Measure the baseline's band per
  gate cell and treat leaving it, or any change between runs, as the failure.
- **Whole-output SNR dilutes a local fault by the output's size.** One K fill dropped from half of the last tile read
  27.5 dB at m 64 but 53.5 dB at m 65,536 *(field, E6)*: on large cells also score the worst group or tile.
- **Pick the reference that can see the error:** against the unquantized operands the MXFP4 GEMM reads 16.0 dB and
  those faults moved it by at most 0.27 dB *(field, E17)*. Use the dequantized operands.
- **The clean band is set by the output dtype, not by the scaling:** fp8 `gemm_a8w8` with bf16 output read
  55.5–55.7 dB against the dequantized operands with rowwise and tensorwise scales alike, 28.5 dB against the unquantized operands *(field, E8)*. A
  kernel well below its band has a cause to find; record the reference beside every SNR reading.
- **Kernel or upstream?** Identical SNR to many digits on a second backend means quantization or the reference.

## 7. Prove a body ran

A boundary or tail body behind a runtime predicate can pass every gate because it never executes: a tail body with
a wrong A address behind a never-true predicate read the clean SNR at every m from 64 to 4159 *(field, E18)*.
- **Poison an address only that body uses** and run the gate on a distribution that triggers the body and on one
  that does not: SNR must fall on the first and stay clean on the second. The fall is about 10·log10(1/s), s the
  share of the output the body writes (13.97 dB at 4 %, 36.07 dB at 0.024 %) *(field, E9)*: pick a triggering
  distribution whose body writes at least 1 % of the output, and compare with the kernel's own clean SNR.
- **A separate tail body can cost more than masking every tile:** unmasked main path plus a runtime tail body was
  36 % slower than masked loads at m 4096 *(field, E19)*; an unmasked main path also needs its row index clamped (an
  unmasked load past the end of A faulted).
- To price a body that does not run, make its predicate false **at run time** (`M < 0` on a runtime argument): a
  constexpr-false body compiles away and measures nothing, a runtime-false one cost 33.1 % at m 4096 (1,024 tiles)
  and nothing up to 256 tiles *(field, E19)*. Price it at the largest grid used.

## 8. Barriers, waits and fills

- **A bit-identical barrier deletion is not a speed-up by itself.** In a FlyDSL skinny-M GEMM a per-K-line rendezvous
  was deletable bit-identically, and the deletion gained 2.0 % at one place of six; deleting the barrier the
  cross-wave K reduction needs changed the output on 10 of 10 calls *(field, E21)*. Gate each deletion by bitwise
  repetition of 10 calls or more at the timing shapes, and time it.
- **A graded `vmcnt(N)` counts outstanding vector-memory instructions, not bytes.** When a fill is narrowed, lower N
  by the instructions removed, keep the issue count (issue the dropped DMA out of bounds), or drain fully: a wait one
  instruction too loose differed on 10 of 10 calls at every place tested, and bought no speed *(field, E11)*. Keeping the issue
  count is not free (9.2 % slower than a matched wait at one shape) *(field, E11)*. Safe in-flight tails:
  `../gemm/correctness.md` §4.

## 9. Runtime splits: cover every split the policy can pick

A kernel that picks a split factor on the device and divides by a precomputed reciprocal table silently drops part
of the contraction when the table lacks a reachable split.
- Assert at compile time that the table covers every reachable split, and gate on a shape that forces the top split:
  a table missing 1/8 read like the full one (126.7–137.8 dB) until a group crossed the top threshold, then 0 dB, and
  passed the determinism gate everywhere *(field, E12)*. What decides is tokens per group against the policy's top
  threshold, not total M.
- **Gate a split hand-off (flag, counter, designated split) on a grid larger than the device holds at once** (256 CUs
  × the variant's workgroups per CU): a racy hand-off was exact up to that capacity and 73–97 % wrong beyond it, and
  its wrong outputs repeated bitwise at 4 of 6 failing places *(field, E13)*. The capacity moves with the tile. Also gate on a stream limited
  to part of the CUs (`../gemm/small_m.md` §4).

## 10. Changes elsewhere break grouped kernels

- **Probes built from contiguous tensors never reach strided branches.** Two of three FlyDSL dense bf16 GEMMs read
  −2.7 to −3.0 dB, with no error, when A or B rows were padded by 64 elements *(field, E22)*. Gate with padded rows on each
  operand separately, or assert stride == K at entry.
- **A fallback `except` in a race must record what it swallowed**, so "never won" and "never built" differ in the log
  (`../gemm/autotune.md` §7, `grouped_host_autotune.md` §8).
- Draw the router's correction biases small and of both signs: large positive ones decide the experts almost alone, and
  close rankings go untested.
- Compare each routed slot with the least of all earlier slots (`cummin`): a check of adjacent picks alone lets the
  ranking slack accumulate.
- Exact ties (zero hidden states, equal biases) must keep the reference's traversal order; a check that accepts any
  distinct experts there passes a wrong router.
- Keep the baseline's order in the routing weight, `own * (scale / total)`: it returns inf only where `scale / total`
  overflows (a scale near the float32 maximum, or a vanishing sum), and normalizing first rounds differently.
- A scan sized for the largest token count needs a capacity check in `run` that raises: with a widened contract it reads
  offsets nothing wrote.
- A path that reads LDS filled by only one gather route needs a gate on a pool past the 2 GiB buffer-load limit, where
  the 64-bit gather leaves it unwritten.
- Flooring the sigmoid sum at `1e-20` breaks renormalization only when every selected logit is below about −47: state
  as a premise that the selected scores sum to at least 1e-20. The same floor keeps four selected scores that all
  underflow to zero at finite zero weights instead of 0/0.
- A sort may write only the valid padded prefix of `sorted_ids`, `sorted_weights` and `sorted_expert_ids`: compare the
  first `num_valid_ids[0]` entries and no more.
- A tie at the top-k cutoff must not exempt the entire row from ID validation: require distinct ids in range, allow
  only cutoff-tied substitutions, and recompute the weights from the ids the kernel chose.
- A float64 sigmoid and bias addition in the reference changes the expert selection near ties against a contract that
  routes in float32: select in float32.
- Converting each weighted route to fp8 before summing loses the low bits where experts nearly cancel: a single such
  column stays inside a whole-output SQNR bound, most columns cancelling alike do not.

## 11. Under contention: fewer CUs, a second call

A gate run with the GPU to itself passes kernels that are right only while every workgroup is resident, that share
scratch between calls, or whose waits hold only on an idle GPU. Run every shape the gate covers (a
fused MoE: every token count) on streams limited to 16 and to 64 CUs and beside a second call of the same shape on
other inputs and another stream, and compare each output with the call made alone (`../gemm/wait_free_fold.md`
§ How to confirm it took effect):

| Differs | Look for | Then |
|---|---|---|
| in every condition, and two runs of the call alone differ as much | not contention: the kernel does not repeat itself. In a fused MoE, a stage 2 that adds into the output with atomics, in arrival order (`grouped_sorted_tokens.md` §6) | sum each token's routes in a fixed order |
| only beside a second call | scratch that outlives the call: buffers kept per shape with a cached launch, or a workspace cached per (device, stream) (`../gemm/wait_free_fold.md` § Cost and risk); with private scratch, a wait that misses a channel (`../gemm/correctness.md` §4) | allocate scratch in the call and cache only the compiled launch; recount the wait |
| only on the CU-limited streams, or the call hangs | a workgroup that waits for or polls another workgroup of the launch (`../gemm/correctness.md` §4; §9 above) | no result may depend on a workgroup that may not have started: fold by arrival, or bound the wait |

- Run the call alone twice first, as the control.
- When a condition differs, record which rows: scattered single elements moved by a rounding step come from
  accumulation order; a whole route row wrong in a few tokens does not.
- A pass in a few tries says little about a rare fault: one in 1 % of calls passes 3 tries 97 times in 100
  (estimated). After a change of tile, sort block or launch count, repeat a few hundred times at the token counts it
  touched.

## Verify
- [ ] The gate runs balanced, heavy-skew, one-hot and empty-group distributions against a dequantized fp32
      reference, at least twice, with bitwise repetition at the timing shapes.
- [ ] Every descriptor path clamps record counts at zero and uses 64-bit bases; a > 2^31 shape is in the gate.
- [ ] Empty groups produce zeros (beta=0) or leave C unchanged (beta=1); fingerprints cover only written regions.
- [ ] Each new runtime-selected body has a poison probe that fails only on the distribution that triggers it.
- [ ] The highest runtime split is forced by a gate shape; reciprocal tables are asserted complete.
- [ ] Dense or helper changes reran the grouped gates and the import smoke.
- [ ] Every shape ran on streams limited to 16 and to 64 CUs and beside a second call, each output against the
      call alone, with two runs alone as the control (§11).

## Related
`../gemm/correctness.md` · `../flydsl/debug-flydsl-kernel.md` · `grouped_group_mapping.md` ·
`grouped_variable_k.md` · `grouped_lowprec.md` · `grouped_measurement.md`

## Unverified records

Recorded once, on kernels this book does not carry; measure before acting.

- §5: values that feed a descriptor, the record count as well as the base, must be wave-uniform
  (`grouped_group_mapping.md` §6); in Turbo's FlyDSL bf16 kernel an unpinned value gave "a non-deterministic wrong
  answer rather than a fault" (`grouped_gemm_bf16_kernel.py:651-657`).
- §8: bisect barrier deletions one at a time: of three rendezvous in an fp8 grouped NT loop, deleting the first or
  third raced, the second was bit-identical but 1.1–2.3 % slower *(field, E10)*.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the same bf16 operands, 3 seeds per process, two calls compared bit for bit, run again on a second GPU] a grouped wgrad whose token tiles are bounded by the total token count read 55.62 dB like the arm bounded by the group's end at 8 × 512 (tiles 64 and 128), 16 × 256 (tile 128) and skewed lengths in whole 64-token tiles; 22.95 dB at 8 × 509 (worst group 22.0); 11.66 dB at 8 groups of random length (worst group 7.97); 12.19 dB at 8 groups, heavy skew (worst 6.36); 6.76 dB at 32 groups (worst 0.74); 3.18 dB at 64 groups of about 64 tokens (worst −2.88); 0.07 dB at 64 × 64 under a 128-token tile; the over-running output equal bit for bit across two calls in 90 of 90 pairs (Triton bf16 grouped wgrad dW_g = dY_gᵀ X_g, n 256, k 256, 4096 tokens)
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, dwords returned from past each group's extent, the buffer filled with a known value; paired graph-replay times with the cache flushed before each call, run again on a second GPU] signed max 0 then unsigned min: 0 dwords at all 10 distributions × 2 tile layouts; unclamped and unsigned-min-only alike: tiles along OUT only (wgrad layout) 0 balanced, 0 ragged with none empty, 192 at 1 empty of 32, 2,496 at 13 empty, 6,144 at all 32 empty; tiles over a fixed per-group capacity along the token dimension 0 balanced, 31,744 ragged with none empty, 1,984 at 1 empty, 42,560 at 13 empty, 63,488 at all empty; clamp cost at 32 groups, 13 empty, 64 rows a group, 8,192 tiles: 4.512 against 4.508 µs, ratio 1.0001, no difference (FlyDSL grouped load probe, 32 groups)
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, dwords returned from past each group's extent, the buffer filled with a known value, run again on a second GPU] a descriptor built with a runtime record count through aiter's `create_buffer_resource_from_addr` leaked what the unclamped inline construction leaked at every place: 0 balanced, 192-63,488 dwords elsewhere, 2,496 at 13 empty of 32 in the wgrad layout; the inline signed-max construction 0 everywhere (FlyDSL grouped load probe, 32 groups, both tile layouts)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, sha1 fingerprint of each cell's output bytes across 4 fresh processes, seed 0, run again on a second GPU] whole `torch.empty` buffer: 24 of 24 cells changed when the recycled block came after a nondeterministic scatter-add, 0 of 24 with a deterministic history (24 of 24 holding stale nonzero bytes), 0 of 24 with fresh memory per tensor (1 of 24 holding stale bytes); written region only and zero-prefilled: 0 of 24 in every setting (grouped GEMM of per-group bf16 torch matmuls, 24 cells with empty groups and padding)
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized operands, 3 seeds per process, run again on a second GPU] clean 55.58 dB at m 2048 × n 6144 × k 3072, m 2048 × n 3072, m 64 × n 3072, m 16,384 × n 6144, m 65,536 × n 6144 (k 3072) and 55.57 dB at m 2048 × n 4096 × k 7168; a second call against the first bitwise equal (aiter MXFP4 GEMM `gemm_a4w4`, bf16 output)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized operands, 3 seeds per process, run again on a second GPU] one K = 256 fill dropped from half (64 columns) of the last 128 × 128 tile of the output: 27.48 dB at m 64 × n 3072, 39.51 at m 2048 × n 3072, 42.54 at m 2048 × n 6144, 44.30 at m 2048 × n 4096 × k 7168, 50.28 at m 16,384 × n 6144, 53.50 at m 65,536 × n 6144 (k 3072 unless given; clean 55.58) (aiter MXFP4 GEMM `gemm_a4w4`, the fault applied to its output)
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized and of the unquantized operands, 3 seeds per process, run again on a second GPU] dequantized reference: rowwise 55.54-55.71 dB, tensorwise 55.53-55.67 dB; unquantized reference: rowwise 28.51-28.64 dB, tensorwise 28.51-28.60 dB; at m 2048 × n 6144 × k 3072, m 64 × n 3072 × k 3072, m 16,384 × n 6144 × k 3072, m 2048 × n 4096 × k 7168, activation rows log-normal with sigma 0, 1.5 and 3 (aiter Triton fp8 e4m3 GEMM `gemm_a8w8`, bf16 output)
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] A row offset +64 in the tail body only, behind the real predicate: 49.01 dB at m 64, 86.01 at m 1024, 87.56 at m 4096 (no ragged rows, clean); 18.06 at m 65 (1.5% of rows in the tail), 13.97 at m 1000 (4%), 36.07 at m 4097 (0.024%), 21.22 at m 4127 (0.75%), 18.19 at m 4159 (1.5%) (Triton bf16 GEMM with a separate ragged-tile body, n 1024, k 7168, 64 × 64 tiles)
- E10 [2026-09, gfx950, FlyDSL 0.2.2, N=? (both arm orders), same-process element-wise cross-check against the base, inert control arm] deleting the opening rendezvous before c00 raced, before c01 stayed bit-identical but ran 1.1–2.3% slower, before c10 raced; deleting every opening rendezvous raced (gpt-oss tensorwise fp8 grouped NT, distance-2 pipeline, 8 waves, 489 barriers per binary)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 10 calls compared bit for bit with the unmodified build; paired graph-replay times with the cache flushed before each call, run again on a second GPU] narrowed A fill with the graded wait one instruction per K line too loose: 10 of 10 calls differing at m 4, 8, 16 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168) and, with the full fill, m 64 (n 1024, k 7168); matched wait and full fill at the same issue count 10 of 10 bit-identical; at m 8, n 1024, k 7168 full fill 6.208 against narrowed 5.688 µs (ratio 1.092), loose against matched wait 5.688 against 5.688 µs, no difference (FlyDSL skinny-M bf16 GEMM, each wave owning an LDS ring)
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against an fp32 reference; 2 calls compared bit for bit, run again on a second GPU] reciprocal table missing 1/8 (0) against the full table: 134.3 / 134.3 dB at 8 × 512, 126.7 / 126.7 at 8 × 2048, 127.1 / 127.1 at 8 × 8192, 137.8 / 137.8 at 64 × 256; 0 against 124.7 dB at 8 × 8193, 0 against 123.7 at 2 × 16,384, 0.32 against 127.3 at 9,700 tokens with one group of 9,000; 1/16 in its place 3.59 dB (8 × 8193) and 3.01 dB (2 × 16,384), 1/4 in its place 124.4 and 123.2 dB; two calls bitwise equal at all 28 place and arm pairs (Triton bf16 grouped wgrad, h 512, i 512, splits 1/2/4/8 at 2048/4096/8192 tokens per group)
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, max |err| / max |ref| against an fp32 reference; 3 calls compared bit for bit, run again on a second GPU] racy hand-off, 64 × 64 tiles: 2.8e-7 at grid 1,024 (m 1, n 2048, k 8192, split 32), 4.6e-7 at 128, 1.4e-6 at 1,024 (m 64, n 8192), 0.97 at 1,280, 0.85 at 1,536, 0.90 at 4,096, 0.84 at 16,384 (m 1024, n 16,384, k 4096, split 4); 128 × 128 tiles: 1.3e-6 at 256, 3.0e-6 at 512, 0.73 at 1,024, 0.86 at 2,048; atomic-add arm 8.9e-7 at 1,280; bitwise repeat at 4 of the 6 failing grids and at none of the exact ones (Triton split-K GEMM, the last split storing plainly and raising a flag the others poll, split 8 unless given)
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized and of the unquantized operands, 3 seeds per process, run again on a second GPU] unquantized reference: clean 15.99-16.00 dB, with the dropped fill 15.72-15.99 dB, with 1% of outputs off by 0.3 rms 15.84-15.85 dB; dequantized reference with the 1% fault 30.33-30.45 dB; at the six shapes of E5 (aiter MXFP4 GEMM `gemm_a4w4`)
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] tail body with the poisoned A offset behind a predicate false at run time: 49.02 dB at m 64, 47.53 at m 65, 86.66 at m 1000, 86.01 at m 1024, 87.56 at m 4096, 87.44 at m 4097, 86.42 at m 4127, 87.10 at m 4159, each within 0.05 dB of the unpoisoned arms (Triton bf16 GEMM with a separate ragged-tile body, n 1024, k 7168, 64 × 64 tiles)
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, instruction count of the compiled kernel; paired graph-replay times with the cache flushed before each call, run again on a second GPU] instructions: no body 239, constexpr-false body 239, runtime-false body 384, masked loads 238; constexpr-false against no body at m 256, 1024, 4096, 4159: ratio 0.9999-1.0003, no difference; runtime-false against no body: no difference at m 256 and 1024, 1.331 at m 4096 (144.9 against 108.9 µs), 1.181 at m 4159; unmasked main plus runtime tail body against masked loads on every tile: no difference at m 256 and 1024, masked at 0.733 of its time at m 4096 (106.3 against 144.9 µs) and 0.846 at m 4159; an unmasked load past the end of A at m 65 faulted (Triton bf16 GEMM, n 1024, k 7168, 64 × 64 tiles)
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, worst-group SNR against an fp32 reference, 3 seeds per process, runs compared bit for bit, run again on a second GPU] token-inner, one descriptor, no K guard: 140.7 dB at balanced 8 × 128, 5.41 at balanced 8 × 100, 6.44 at mild skew (weights 0.2-1.0), 4.46 at heavy skew (one group of 512), 4.79 with 3 empty groups of 8; run-time K guard and token-outer descriptor rebased per group: 140.7, 141.8, 140.2, 135.0, 137.1 dB at the same places; a per-lane record count with the K guard, compiled to a readfirstlane / s_and_saveexec waterfall: the same 135.0-141.8 dB, 9 of 9 bitwise equal (HIP bf16 grouped wgrad with raw buffer descriptors, G 8, OUT = IN = 64, K step 32)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 10 calls compared bit for bit with the unmodified build; paired graph-replay times with the cache flushed before each call, run again on a second GPU] per-K-line rendezvous added against none: 10 of 10 bit-identical at m 4, 8, 64, 128 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168); without it no difference at 5 places (ratios 0.988-1.008) and 0.980 at m 8, n 1024, k 7168 (5.709 against 5.816 µs); the barrier before the cross-wave K reduction deleted: 10 of 10 calls differing at m 8 and 64 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168) (FlyDSL skinny-M bf16 GEMM, each wave owning an LDS ring)
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] contiguous / A rows padded by 64 elements / B rows padded: n 1024 k 4096 m 16 48.85 / −2.74 / −3.04 dB, m 256 87.38 / −2.95 / −2.95; n 1280 k 7168 m 64 76.81 / −2.91 / −3.01, m 2048 77.37 / −2.99 / −2.99; n 1024 k 7168 m 1 47.56 / 46.95 / 47.48, m 128 48.98 / 48.98 / 48.98; no error raised (FlyDSL dense bf16 GEMMs, each built for one n and k)
