---
title: "Grouped GEMM — correctness gates: skewed and empty groups, large G, proven bodies, runtime splits"
kind: method
lever: grouped_correctness
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, split-k]
flydsl: 0.3.2
basis: measured N=3 (SNR, bitwise repetition, leak counts and paired graph-replay times with the cache flushed, every check run again on a second GPU); §2, §4 and the Unverified records rest on source reading and field records, each with its N under Evidence; §11 rests on the evidence of the pages it cites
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

> What a grouped GEMM's gate must add to a dense one. Most cases marked `*(field, E<n>)*` below passed a gate that
> reported clean; use them to design the gate before trusting it. The general rules — gates that reach the changed
> path, calling twice, races found by bitwise repetition at the timing shapes, waits and barriers, inline-asm
> hazards, random E8M0 exponents — are in `../gemm/correctness.md`. Debugging a kernel already known
> to be wrong starts in `../flydsl/debug-flydsl-kernel.md`. Numbers marked `*(field, E<n>)*` are measured
> values; their conditions are listed under Evidence at the end.

## Route here when
- You changed group lookup, tile decode, descriptors, boundary or tail bodies, barriers, waits, fills, or a
  runtime split policy in a grouped kernel.
- A gate passes on balanced inputs and you have not run it on skewed ones, with empty groups, or at large G.
- You changed a dense kernel or a helper that grouped kernels import.
- You are building inputs that gate a MoE expert GEMM: skewed routing, experts with no route, many experts.

## 1. Determinism is not correctness

A run-to-run check passes an output that is wrong the same way every time. Every grouped gate compares against
an fp32 reference built from the dequantized operands, with SNR, on skewed distributions as well as balanced.
*(field, E1)* A grouped wgrad whose token tiles over-ran their group repeated bitwise in 90 of 90 call pairs, at
every reading from 23 dB down to 0.07 dB: a run-to-run check cannot see it.
- *(field, E1)* **A token tile that over-runs its group's end stays out of the next group only when every group's
  length is a multiple of the tile's token size, balanced or skewed.** On a Triton bf16 grouped wgrad (n 256, k 256,
  4096 tokens, 64-token tile) whose tiles were bounded by the total token count instead of the group's end, 8
  groups of 512 and skewed lengths in whole tiles read 55.6 dB, the same as the correct arm; 8 balanced groups of
  509 read 23.0 dB, 8 groups of random length 11.7 dB, 32 groups 6.8 dB, 64 groups of about 64 tokens 3.2 dB, and
  64 balanced groups of 64 under a 128-token tile 0.07 dB. The reading follows about 10·log10(group length / tokens
  over-run), so a few tokens of over-run in large groups pass a loose threshold (23 dB passes a 20 dB line).
  - What decides is each group's length against every token tile the kernel can pick, not balance: a length that
    is a multiple of a 64-token tile still fails a 128-token one. Gate with lengths that are multiples of no tile
    size, including lengths a few tokens short of a multiple, and with small groups.
  - Score each group, against the correct kernel's level (55.6 dB here), not one fixed line: the worst group read
    6.4-8.0 dB where the whole tensor read 11.7-12.2 dB (8 groups, skewed), and −2.9 dB where it read 3.2 dB (64
    groups).
- Keep the dense gate's mechanics: at least two calls, NaN-filled outputs between calls, bitwise repetition at
  the shapes you time (`../gemm/correctness.md` §1–§3).

## 2. The distribution set every gate runs

- Balanced.
- Mild random skew. Turbo's benchmark generator draws per-group weights from 0.2–1.0, at most 5:1 between groups
  (`benchmark/ops/training/config.py:487-497`); that is not heavy skew.
- Heavy skew: one group with about half of the tokens. Near one-hot.
- Empty groups: one, two, and many (Turbo's test generator spreads the tokens over the non-empty groups,
  `tests/pytorch/ops/test_grouped_gemm.py:209-224`).
- Group lengths that are not multiples of any tile size, and the deployment's measured histogram.
- A G and sizes large enough to cross 2^31 elements in any offset product (§4).

## 3. Empty and zero-length groups

- **Clamp a runtime record count at zero with a signed max before any unsigned clamp or widening.** A per-tile
  count of the form `extent − tile_offset` (such as `M_g · OUT − tile_offset`) goes negative for a tile that starts
  past its group's end; the descriptor then takes its low 32 bits, or `0xFFFFFFFF` after an unsigned minimum, stops
  bounding the loads, and the tile reads the next group's or unrelated memory: silently while that memory is
  mapped, a fault where it is not. *(field, E2)* On a FlyDSL grouped load probe (32 groups), the signed max first
  returned 0 dwords from past any group's extent at all 10 distributions and both tile layouts; unclamped and
  unsigned-minimum-only counts returned the same leak as each other, 192 to 63,488 dwords.
  - Which inputs expose it depends on the tile layout. With tiles along a fixed dimension shorter than one group row
    only (a variable-K wgrad, tile offset < OUT), only empty groups do: 2,496 dwords with 13 empty groups of 32, 0
    with balanced or ragged groups and none empty. With tiles over a fixed per-group capacity along the grouped
    dimension, any group shorter than the capacity does: 31,744 dwords with ragged groups and none empty. Gate with
    empty groups and with ragged short groups, and check that loads past each group's end return zero, not only
    that nothing faults.
  - Only a tile that starts strictly past its group's end leaks; one that starts exactly at it (count 0) is bounded
    by every arm, so group lengths in whole tiles expose fewer leaking tiles.
  - The clamp is one scalar op per tile, outside the main loop: no difference on the probe (32 groups, 13 empty, 64
    rows a group, 8,192 tiles: 4.512 against 4.508 µs).
- **A clamp protects only the descriptor constructions that pass through it.** *(field, E3)* aiter's FlyDSL buffer
  helper (`create_buffer_resource_from_addr`) clamps a count given as a Python int at trace time and passes a
  runtime count through unchanged: built through it, the probe leaked exactly what the unclamped inline
  construction leaked at every place (2,496 dwords at 13 empty of 32 in the wgrad layout), while the inline signed
  max leaked 0. Search every construction (`make_buffer_rsrc`, `make_buffer_ptr` or `make_buffer_tensor` with a
  record count, `buffer_ops.create_buffer_resource*`) before declaring the fix done, and clamp a runtime count where
  it is computed.
- **Check the empty group's output block.** Zero for beta=0; unchanged for beta=1 (C += 0). The mechanisms,
  Turbo's included, are in `grouped_group_mapping.md` §8 and `grouped_variable_k.md` §11.
- **An uninitialized output fakes nondeterminism.** A `torch.empty` output's unwritten region (empty groups,
  padding rows past the last group offset, columns past the real N) holds whatever block the caching allocator
  recycled, and a whole-buffer fingerprint hashes it. *(field, E4)* On a grouped GEMM of per-group bf16 matmuls (24
  cells with empty groups and padding, 4 fresh processes, seed 0), the whole-buffer fingerprint changed in 24 of 24
  cells when the recycled block was last written by a nondeterministic scatter-add earlier in the process, including
  cells whose own kernel has no split-K, and in 0 of 24 when that history was deterministic, though all 24 then
  still hashed stale nonzero bytes: a stable fingerprint is no proof either. Fresh device memory per tensor came
  back zeroed in 23 of 24 cells, so the stale bytes come from the allocator's recycled blocks. Fingerprint only the
  region the contract writes (truncate at the last group offset and the real N) or prefill the output: both changed
  in 0 of 24 cells in every setting. Until then, run the baseline against itself at least four times and accept
  differences only on cells that were stable.

## 4. Large G: 64-bit offsets

- A cumulative group offset times a row stride outgrows int32 long before one group does, and the failure is
  silent: the last groups come out wrong with no fault and no error. The measured case and the fix (a 64-bit
  descriptor base per group or tile, bounded by the group's own extent, as Turbo's helpers do per tile,
  `gemm_helper.py:118-197`) are in `grouped_group_mapping.md` §7.
- Gate with a G, a tokens-per-group and an output size whose products exceed 2^31, and check the last groups.
- **A port that raises top-k or the token count multiplies every per-route buffer.** Before the first run, take
  each element or byte offset the source kernel computes in 32 bits and evaluate it at the new maximum: routes ×
  row width × bytes per element. Where it passes 2^31, divide before multiplying or index in 64 bits. A kernel
  that was right at top-2 can be wrong at top-7 with no line of it changed, and here the failure is not silent:
  the write lands outside its buffer, and the GPU memory fault is reported in whichever kernel touches that page
  next, not in the one that wrote out of range.

## 5. Out-of-bounds reads that only skew exposes

- **Operand layout decides whether the descriptor can clamp a K over-run.** With tokens as the outer dimension
  (`[M_total, R]`), rebase the descriptor at `m_start · R` and bound its records by `max(M_g · R, 0)`: the over-run
  reads zeros. With tokens as the inner dimension (MX wgrad operands `[OUT, M_total]`), one record count covers the
  whole row band, so an over-running K step accumulates the next group's real tokens; the guard is a run-time K
  check (`k < M_g`, `grouped_variable_k.md` §3) or padding every group to the K step. *(field, E20)* On a HIP bf16
  grouped wgrad with raw buffer descriptors (G 8, OUT = IN = 64, K step 32), no guard read 4.5-6.4 dB in the worst
  group at every distribution whose group lengths are not multiples of the K step, balanced 8 × 100 included (5.4
  dB), and was exact at balanced 8 × 128; the K guard and the rebased token-outer descriptor read 135-142 dB at the
  same places. What exposes it is a group length that is not a multiple of the K step, skewed or not: put such
  lengths in the gate (§2) and score each group (§1).
- In HIP, a record count the compiler cannot prove wave-uniform (read per lane from memory) compiles to a
  `v_readfirstlane` / `s_and_saveexec` waterfall around every buffer load and stays correct: *(field, E20)*
  135-142 dB and 9 of 9 runs bitwise equal at the same five distributions. A code generator that assumes
  uniformity takes one lane's value instead (Unverified records, §5).

## 6. Health lines per dtype and reference

- **Separate a test's minimum line from the kernel's clean band.** A correct MXFP4 or fp8 GEMM with bf16 output
  reads about 55.6 dB against fp32 products of its dequantized operands, the bf16 output-rounding floor:
  *(field, E5)* aiter's MXFP4 GEMM (`gemm_a4w4`) read 55.57-55.58 dB at m 64-65,536, n 3072-6144, k 3072-7168, and
  repeat calls were bitwise equal. A 10 dB minimum line (fp4 in some test suites) sits 45 dB below that. Measure the
  baseline's band on each gate cell and treat leaving it, or any change between runs, as the failure.
  - Whole-output SNR dilutes a local fault by the output's size. *(field, E6)* One K fill dropped from half of the
    last 128 × 128 tile read 27.5 dB at m 64, n 3072; 39.5 dB at m 2048, n 3072; 42.5 dB at m 2048, n 6144; 50.3 dB
    at m 16,384 and 53.5 dB at m 65,536 (n 6144, 2.1 dB below clean), all far above a 10 dB line. On large cells,
    such as a MoE gate with many rows, also score the worst group or tile, not only the whole output.
- **Pick the reference that can see the error.** *(field, E17)* Against fp32 products of the unquantized operands,
  the MXFP4 GEMM read 16.0 dB at every m, n and k above: quantization loss. The dropped fill moved that reading
  0.01-0.27 dB and 1% of outputs off by 0.3 rms moved it 0.15 dB, while against the dequantized operands the same
  faults read 27.5-53.5 dB and 30.4 dB. Use the dequantized operands.
- **The clean band is set by the output dtype, not by the scaling.** *(field, E8)* An fp8 (e4m3) GEMM with bf16
  output (aiter's Triton `gemm_a8w8`) read 55.5-55.7 dB against the dequantized operands with rowwise and with
  tensorwise scales alike, at m 64-16,384, n 3072-6144, k 3072-7168, with activation rows spread log-normally up to
  sigma 3; against the unquantized operands both read 28.5 dB. A tensorwise kernel well below 55 dB against the
  dequantized reference has a cause to find (a scale applied after a bf16 rounding, a low-precision output, another
  reference) before that reading is its band. A correct fp8 GEMM reads 28.5 dB against the unquantized reference,
  so record the reference beside every SNR reading before calling one a race. Judge each kernel against its own
  measured band (first bullet), not against one line for all fp8 kernels.
- **Kernel or upstream?** Run the same inputs through a second backend. Identical SNR to many digits means the
  difference comes from quantization or the reference path, not from the kernel.

## 7. Prove a body ran

A boundary or tail body guarded by a runtime predicate can pass every gate because it never executes.
*(field, E18)* On a Triton bf16 GEMM (n 1024, k 7168, 64 × 64 tiles) whose ragged last M tile has its own body, that
body with a wrong A address behind a predicate that was never true read the clean SNR, within 0.05 dB, at every m
from 64 to 4159, ragged or not.
- **A separate tail body can cost more than masking every tile.** *(field, E19)* On that GEMM, an unmasked main path plus a tail body
  behind a runtime predicate was 36% slower than masked loads on every tile at m 4096 (144.9 against 106.3 µs) and
  18% slower at m 4159, and no different at m 256 and 1024. An unmasked main path also needs its row index clamped:
  an unmasked load past the end of A at m 65 faulted.
- **Poison an address only that body uses** (a scale offset, a row offset) and run the gate on a distribution that
  triggers the body and on one that does not: SNR must stay at its clean value on the second and fall on the
  first. Both halves prove something: the body runs, and the predicate does not catch the main path.
  *(field, E9)* On that GEMM the poisoned arm read the clean value wherever m is a multiple of 64 (49.0, 86.0 and
  87.6 dB at m 64, 1024, 4096) and fell to about 10·log10(1/s), s the share of the output the body writes: 13.97 dB
  at 4% (m 1000), 18.06-18.19 dB at 1.5% (m 65, 4159), 21.22 dB at 0.75% (m 4127), but only 36.07 dB at 0.024% (one
  row of 4097). Compare with the kernel's own clean SNR at the same case, not with a fixed pass mark, and pick a
  triggering distribution whose body writes at least 1% of the output.
- To price the code a body adds even when it does not run, make its predicate false **at run time** (an expression
  that is always false but not a compile-time constant, such as `M < 0` on a runtime argument). *(field, E19)* A
  constexpr-false body left 0 instructions (239, the same as no body) and timed the same as no body at m 256-4159,
  so that arm measures nothing. A runtime-false body kept 145 instructions; it made no difference at m 256 and 1024
  (at most 256 tiles, one per CU of 256) and cost 33.1% at m 4096 (1,024 tiles; 144.9 against 108.9 µs) and 18.1% at
  m 4159. Price it at the largest grid served, in tiles against 256 CUs.

## 8. Barriers, waits and fills

- **A bit-identical barrier deletion is not a speed-up by itself.** *(field, E21)* In a FlyDSL skinny-M bf16 GEMM
  whose waves each own their LDS ring, a workgroup rendezvous per K line was bit-identical with and without it on 10
  of 10 calls at m 4-128, n 1024-4096, k 2048-7168; deleting it made no difference at 5 places and was 2.0% faster
  at m 8, n 1024, k 7168 (5.709 against 5.816 µs), a gain this small that can differ by GPU and is to be timed at
  the reader's own shape. Deleting the barrier the cross-wave K reduction needs changed the output on 10 of 10 calls
  at every place. Gate each deletion by bitwise repetition of 10 calls or more at the timing shapes, and time it.
- **A graded `vmcnt(N)` counts outstanding vector-memory instructions, not bytes.** When a fill is narrowed (a DMA
  of a boundary tile dropped), lower N by the instructions removed, keep the issue count (issue the dropped DMA out
  of bounds, so it reads zeros), or drain fully. *(field, E11)* On the same GEMM, with the A fill of the 16-row tile
  narrowed and the wait left one instruction per K line too loose, 10 of 10 calls differed from the matched build at
  every place (m 4-64, n 1024-4096, k 2048-7168); a matched wait and a full fill at the same issue count were 10 of
  10 bit-identical. Whether SNR sees it depends on whether the stale rows reach the scored output (§6). The loose
  wait bought no speed (no difference), and keeping the issue count is not free: at m 8, n 1024, k 7168 the full
  fill was 9.2% slower than the narrowed fill with a matched wait (6.208 against 5.688 µs).
- The safe in-flight tail and multi-pool counting are in `../gemm/correctness.md` §4.

## 9. Runtime splits: cover every split the policy can pick

A kernel that chooses a split factor on the device and divides with a precomputed reciprocal table silently drops
part of the contraction when the table lacks a split the policy can reach — no fault, deterministic output.
- Assert at compile time that the table covers every reachable split.
- Build a gate shape that forces the highest split the policy can pick: read the policy, find the per-group size
  that selects the top split, and gate SNR on a workload in which at least one group reaches it. *(field, E12)* In a
  Triton bf16 grouped wgrad whose device policy picks 1, 2, 4 or 8 splits from tokens per group (thresholds 2048,
  4096, 8192), a table with 1/8 missing read the same as the full table (126.7-137.8 dB) at 8 × 512, 8 × 2048, 64 ×
  256 and 8 × 8192 (65,536 tokens), and 0 dB at 8 × 8193 and 2 × 16,384, 0.3 dB at 9,700 tokens with one group of
  9,000. What decides is tokens per group against the policy's top threshold, not total M. The determinism gate
  passed every place, the truncated outputs included.
  - A missing entry is silent only where its fallback under-covers: 1/16 in its place read 3.0-3.6 dB, 1/4 in its
    place (the extra splits masked) read a correct 123.2-124.4 dB.
- Gate a split hand-off (flag, counter, designated split) on a grid larger than the device holds at once: more
  workgroups than 256 CUs × the workgroups per CU the variant's VGPR and LDS use allow. *(field, E13)* In a Triton
  split-K GEMM whose last split stores plainly and raises a flag the others poll, the racy hand-off read the same
  error as a correct one up to that capacity and was 73-97% wrong beyond it: with 64 × 64 tiles exact at 1,024
  workgroups (4 per CU) and wrong from 1,280; with 128 × 128 tiles exact at 512 and wrong at 1,024. Compute the
  capacity for the variant under test, because it moves with the tile. Bitwise repetition is no gate here: the
  wrong outputs repeated bitwise at 4 of 6 failing places, and the exact ones did not. Also gate on a stream
  limited to part of the CUs (`../gemm/small_m.md` §4).

## 10. Changes elsewhere break grouped kernels

- **Probes built from contiguous tensors never reach strided branches.** *(field, E22)* Two of three FlyDSL dense
  bf16 GEMMs built for one (n, k) each (n 1024, k 4096 at m 16 and 256; n 1280, k 7168 at m 64 and 2048) read
  48.9-87.4 dB on contiguous inputs and −2.7 to −3.0 dB, with no error raised, when A or B rows were padded by 64
  elements; the third (n 1024, k 7168) read 47-49 dB either way. If a kernel may be handed a slice or a padded
  buffer, gate it with padded rows on each operand separately; otherwise assert stride == K at its entry, so the
  failure is loud.
- **A fallback `except` in a race must record what it swallowed**, so that "never won" and "never built" look
  different in the log (`../gemm/autotune.md` §7, `grouped_host_autotune.md` §8).

## 11. Under contention: fewer CUs, a second call

A gate run with the GPU to itself passes a kernel that is right only while every workgroup of a launch is resident
at once, one whose calls share scratch, and one whose waits hold only while nothing else runs on the GPU. Run every
shape the gate covers (for a fused MoE, every token count) on streams limited to 16 and to 64 CUs and beside a second
call of the same shape, on other inputs, on another stream, and compare each output with the same call made alone
(`../gemm/wait_free_fold.md` § How to confirm it took effect, which also says how to make the CU-limited stream and
to check that its mask holds). Which condition differs says where to look:

| Differs | Look for | Then |
|---|---|---|
| in every condition, and two runs of the call alone differ as much | not contention: the kernel does not repeat itself. In a fused MoE, a stage 2 that adds into the output with atomics, in arrival order (`grouped_sorted_tokens.md` §6) | sum each token's routes in a fixed order |
| only beside a second call | scratch that outlives the call: buffers kept per shape with a cached launch, which two calls of that shape at once share (three kernels: [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md), Counter-signals), or a workspace cached per (device, stream), which the graphs captured on that stream share (`../gemm/wait_free_fold.md` § Cost and risk). With scratch private to the call: a wait that misses a channel; on a bf16 ring GEMM one passed every run alone and failed beside a second GPU process (`../gemm/correctness.md` §4) | allocate scratch in the call and cache only the compiled launch; recount the wait |
| only on the CU-limited streams, or the call hangs | a workgroup that waits for or polls another workgroup of the launch, which is resident only while the grid fits what the stream holds at once (`../gemm/correctness.md` §4; §9 above) | no result may depend on a workgroup that may not have started: fold by arrival, or bound the wait |

- Run the call alone twice first, as the control. If two runs alone differ beyond the check's tolerance, the check
  measures the kernel's own repeatability, and no condition says anything about contention.
- When a condition differs, record how: the number of differing elements, the largest difference against the
  tolerance, whether a value is non-finite, and which rows. Single elements moved by a rounding step, scattered
  over the output, are what the order of accumulation gives; a whole route row wrong in a few tokens is not: on one
  kernel such rows arose in stage 1 or before it
  ([fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md), Counter-signals).
- A pass in a few tries says little about a rare fault: one in 1% of calls passes 3 tries 97 times in 100, and 300
  tries find it 95 times in 100 (estimated); the fault of that kernel showed in about 0.35% of outputs. After a
  change of tile, sort block or launch count, repeat a few hundred times at the token counts it touched.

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

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §5: Values that feed a descriptor, the record count as well as the base, must be wave-uniform
  (`grouped_group_mapping.md` §6, with the base-only case). In Turbo's FlyDSL bf16 kernel an unpinned value gave
  "a non-deterministic wrong answer rather than a fault" (Turbo's comment, `grouped_gemm_bf16_kernel.py:651-657`):
  gate with SNR on repeated runs, not with a fault check.
- §8: **Bisect barrier deletions one at a time.** *(field, E10)* In a distance-2 hand-pipelined fp8 per-tensor grouped NT
  loop (8 waves), three "opening" rendezvous around MFMA groups: deleting the first raced, the second was
  bit-identical, the third raced, all three raced. The read-only last K steps were the least deletable: the
  cross-wave visibility of fills issued two steps earlier lands there. The safe deletion was also 1.1–2.3% slower.
  Gate each deletion by bitwise repetition at the timing shapes.
- §10: **Rerun the grouped gates after changing a dense kernel or a shared helper.** *(field, E14)* A dense kernel stopped
  importing a module constant that the grouped kernel imported through it, so the grouped module no longer loaded.
  *(field, E15)* Separately, a test suite reported 2108 passes while a grouped module
  failed to import, because its cases ran other backends. Add an import smoke for every grouped module and a build
  smoke for every launch mode.
- §10: *(field, E16)* On a dense MXFP4 GEMM, a rule that took one operand's allocated row stride for both operands
  ran only on rows padded past K/2 bytes, which no contiguous probe has.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. `Turbo fork <rev>` names the Primus-Turbo fork commit that ran, where the record gives one.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the same bf16 operands, 3 seeds per process, two calls compared bit for bit, run again on a second GPU] a grouped wgrad whose token tiles are bounded by the total token count read 55.62 dB like the arm bounded by the group's end at 8 × 512 (tiles 64 and 128), 16 × 256 (tile 128) and skewed lengths in whole 64-token tiles; 22.95 dB at 8 × 509 (worst group 22.0); 11.66 dB at 8 groups of random length (worst group 7.97); 12.19 dB at 8 groups, heavy skew (worst 6.36); 6.76 dB at 32 groups (worst 0.74); 3.18 dB at 64 groups of about 64 tokens (worst −2.88); 0.07 dB at 64 × 64 under a 128-token tile; the over-running output equal bit for bit across two calls in 90 of 90 pairs (Triton bf16 grouped wgrad dW_g = dY_gᵀ X_g, n 256, k 256, 4096 tokens) check: checks/moe__grouped_correctness__01_1_determinism_is_not_correctness/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, dwords returned from past each group's extent, the buffer filled with a known value; paired graph-replay times with the cache flushed before each call, run again on a second GPU] signed max 0 then unsigned min: 0 dwords at all 10 distributions × 2 tile layouts; unclamped and unsigned-min-only alike: tiles along OUT only (wgrad layout) 0 balanced, 0 ragged with none empty, 192 at 1 empty of 32, 2,496 at 13 empty, 6,144 at all 32 empty; tiles over a fixed per-group capacity along the token dimension 0 balanced, 31,744 ragged with none empty, 1,984 at 1 empty, 42,560 at 13 empty, 63,488 at all empty; clamp cost at 32 groups, 13 empty, 64 rows a group, 8,192 tiles: 4.512 against 4.508 µs, ratio 1.0001, no difference (FlyDSL grouped load probe, 32 groups) check: checks/moe__grouped_correctness__03_3_empty_and_zero_length_groups/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, dwords returned from past each group's extent, the buffer filled with a known value, run again on a second GPU] a descriptor built with a runtime record count through aiter's `create_buffer_resource_from_addr` leaked what the unclamped inline construction leaked at every place: 0 balanced, 192-63,488 dwords elsewhere, 2,496 at 13 empty of 32 in the wgrad layout; the inline signed-max construction 0 everywhere (FlyDSL grouped load probe, 32 groups, both tile layouts) check: checks/moe__grouped_correctness__03_3_empty_and_zero_length_groups/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, sha1 fingerprint of each cell's output bytes across 4 fresh processes, seed 0, run again on a second GPU] whole `torch.empty` buffer: 24 of 24 cells changed when the recycled block came after a nondeterministic scatter-add, 0 of 24 with a deterministic history (24 of 24 holding stale nonzero bytes), 0 of 24 with fresh memory per tensor (1 of 24 holding stale bytes); written region only and zero-prefilled: 0 of 24 in every setting (grouped GEMM of per-group bf16 torch matmuls, 24 cells with empty groups and padding) check: checks/moe__grouped_correctness__03_3_empty_and_zero_length_groups/check_2.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized operands, 3 seeds per process, run again on a second GPU] clean 55.58 dB at m 2048 × n 6144 × k 3072, m 2048 × n 3072, m 64 × n 3072, m 16,384 × n 6144, m 65,536 × n 6144 (k 3072) and 55.57 dB at m 2048 × n 4096 × k 7168; a second call against the first bitwise equal (aiter MXFP4 GEMM `gemm_a4w4`, bf16 output) check: checks/moe__grouped_correctness__06_6_health_lines_per_dtype_and_reference/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized operands, 3 seeds per process, run again on a second GPU] one K = 256 fill dropped from half (64 columns) of the last 128 × 128 tile of the output: 27.48 dB at m 64 × n 3072, 39.51 at m 2048 × n 3072, 42.54 at m 2048 × n 6144, 44.30 at m 2048 × n 4096 × k 7168, 50.28 at m 16,384 × n 6144, 53.50 at m 65,536 × n 6144 (k 3072 unless given; clean 55.58) (aiter MXFP4 GEMM `gemm_a4w4`, the fault applied to its output) check: checks/moe__grouped_correctness__06_6_health_lines_per_dtype_and_reference/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized and of the unquantized operands, 3 seeds per process, run again on a second GPU] dequantized reference: rowwise 55.54-55.71 dB, tensorwise 55.53-55.67 dB; unquantized reference: rowwise 28.51-28.64 dB, tensorwise 28.51-28.60 dB; at m 2048 × n 6144 × k 3072, m 64 × n 3072 × k 3072, m 16,384 × n 6144 × k 3072, m 2048 × n 4096 × k 7168, activation rows log-normal with sigma 0, 1.5 and 3 (aiter Triton fp8 e4m3 GEMM `gemm_a8w8`, bf16 output) check: checks/moe__grouped_correctness__06_6_health_lines_per_dtype_and_reference/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] A row offset +64 in the tail body only, behind the real predicate: 49.01 dB at m 64, 86.01 at m 1024, 87.56 at m 4096 (no ragged rows, clean); 18.06 at m 65 (1.5% of rows in the tail), 13.97 at m 1000 (4%), 36.07 at m 4097 (0.024%), 21.22 at m 4127 (0.75%), 18.19 at m 4159 (1.5%) (Triton bf16 GEMM with a separate ragged-tile body, n 1024, k 7168, 64 × 64 tiles) check: checks/moe__grouped_correctness__07_7_prove_a_body_ran/check_1.py
- E10 [2026-09, gfx950, FlyDSL 0.2.2, Turbo fork rev ?, N=? (both arm orders), same-process element-wise cross-check against the base, inert control arm] deleting the opening rendezvous before c00 raced, before c01 stayed bit-identical but ran 1.1–2.3% slower, before c10 raced; deleting every opening rendezvous raced (gpt-oss tensorwise fp8 grouped NT, distance-2 pipeline, 8 waves, 489 barriers per binary)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 10 calls compared bit for bit with the unmodified build; paired graph-replay times with the cache flushed before each call, run again on a second GPU] narrowed A fill with the graded wait one instruction per K line too loose: 10 of 10 calls differing at m 4, 8, 16 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168) and, with the full fill, m 64 (n 1024, k 7168); matched wait and full fill at the same issue count 10 of 10 bit-identical; at m 8, n 1024, k 7168 full fill 6.208 against narrowed 5.688 µs (ratio 1.092), loose against matched wait 5.688 against 5.688 µs, no difference (FlyDSL skinny-M bf16 GEMM, each wave owning an LDS ring) check: checks/moe__grouped_correctness__08_8_barriers_waits_and_fills/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against an fp32 reference; 2 calls compared bit for bit, run again on a second GPU] reciprocal table missing 1/8 (0) against the full table: 134.3 / 134.3 dB at 8 × 512, 126.7 / 126.7 at 8 × 2048, 127.1 / 127.1 at 8 × 8192, 137.8 / 137.8 at 64 × 256; 0 against 124.7 dB at 8 × 8193, 0 against 123.7 at 2 × 16,384, 0.32 against 127.3 at 9,700 tokens with one group of 9,000; 1/16 in its place 3.59 dB (8 × 8193) and 3.01 dB (2 × 16,384), 1/4 in its place 124.4 and 123.2 dB; two calls bitwise equal at all 28 place and arm pairs (Triton bf16 grouped wgrad, h 512, i 512, splits 1/2/4/8 at 2048/4096/8192 tokens per group) check: checks/moe__grouped_correctness__09_9_runtime_splits_cover_every_split_the_p/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, max |err| / max |ref| against an fp32 reference; 3 calls compared bit for bit, run again on a second GPU] racy hand-off, 64 × 64 tiles: 2.8e-7 at grid 1,024 (m 1, n 2048, k 8192, split 32), 4.6e-7 at 128, 1.4e-6 at 1,024 (m 64, n 8192), 0.97 at 1,280, 0.85 at 1,536, 0.90 at 4,096, 0.84 at 16,384 (m 1024, n 16,384, k 4096, split 4); 128 × 128 tiles: 1.3e-6 at 256, 3.0e-6 at 512, 0.73 at 1,024, 0.86 at 2,048; atomic-add arm 8.9e-7 at 1,280; bitwise repeat at 4 of the 6 failing grids and at none of the exact ones (Triton split-K GEMM, the last split storing plainly and raising a flag the others poll, split 8 unless given) check: checks/moe__grouped_correctness__09_9_runtime_splits_cover_every_split_the_p/check_2.py
- E14 [2026-09, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, ?] after a dense MXFP4 kernel stopped referencing `_MXFP4_PRESHUF_BLK`, which the grouped MXFP4 kernel imported through it, the grouped module no longer loaded (dropped in Turbo bafa0326, restored in 13da3f1a)
- E15 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=1 test-suite run, pytest] `tests/pytorch/ops/test_grouped_gemm_fp4.py` reported 2108 passed while `grouped_gemm_mxfp4_kernel.py` failed to import; its cases ran the CK and Triton backends (mxfp4 PR branch)
- E16 [2026-09, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, ?] a dense MXFP4 kernel's row-stride rule took operand A's allocated stride for both operands, on a branch taken only when a row is padded past K/2 bytes (`_row_b = None if Kb_a == K // 2`), which contiguous `torch.randn` probes never are (fixed in Turbo 2c9e65ee)
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against fp32 products of the dequantized and of the unquantized operands, 3 seeds per process, run again on a second GPU] unquantized reference: clean 15.99-16.00 dB, with the dropped fill 15.72-15.99 dB, with 1% of outputs off by 0.3 rms 15.84-15.85 dB; dequantized reference with the 1% fault 30.33-30.45 dB; at the six shapes of E5 (aiter MXFP4 GEMM `gemm_a4w4`) check: checks/moe__grouped_correctness__06_6_health_lines_per_dtype_and_reference/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] tail body with the poisoned A offset behind a predicate false at run time: 49.02 dB at m 64, 47.53 at m 65, 86.66 at m 1000, 86.01 at m 1024, 87.56 at m 4096, 87.44 at m 4097, 86.42 at m 4127, 87.10 at m 4159, each within 0.05 dB of the unpoisoned arms (Triton bf16 GEMM with a separate ragged-tile body, n 1024, k 7168, 64 × 64 tiles) check: checks/moe__grouped_correctness__07_7_prove_a_body_ran/check_1.py
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, instruction count of the compiled kernel; paired graph-replay times with the cache flushed before each call, run again on a second GPU] instructions: no body 239, constexpr-false body 239, runtime-false body 384, masked loads 238; constexpr-false against no body at m 256, 1024, 4096, 4159: ratio 0.9999-1.0003, no difference; runtime-false against no body: no difference at m 256 and 1024, 1.331 at m 4096 (144.9 against 108.9 µs), 1.181 at m 4159; unmasked main plus runtime tail body against masked loads on every tile: no difference at m 256 and 1024, masked at 0.733 of its time at m 4096 (106.3 against 144.9 µs) and 0.846 at m 4159; an unmasked load past the end of A at m 65 faulted (Triton bf16 GEMM, n 1024, k 7168, 64 × 64 tiles) check: checks/moe__grouped_correctness__07_7_prove_a_body_ran/check_1.py
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, worst-group SNR against an fp32 reference, 3 seeds per process, runs compared bit for bit, run again on a second GPU] token-inner, one descriptor, no K guard: 140.7 dB at balanced 8 × 128, 5.41 at balanced 8 × 100, 6.44 at mild skew (weights 0.2-1.0), 4.46 at heavy skew (one group of 512), 4.79 with 3 empty groups of 8; run-time K guard and token-outer descriptor rebased per group: 140.7, 141.8, 140.2, 135.0, 137.1 dB at the same places; a per-lane record count with the K guard, compiled to a readfirstlane / s_and_saveexec waterfall: the same 135.0-141.8 dB, 9 of 9 bitwise equal (HIP bf16 grouped wgrad with raw buffer descriptors, G 8, OUT = IN = 64, K step 32) check: checks/moe__grouped_correctness__05_5_out_of_bounds_reads_that_only_skew_exp/check_1.py
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 10 calls compared bit for bit with the unmodified build; paired graph-replay times with the cache flushed before each call, run again on a second GPU] per-K-line rendezvous added against none: 10 of 10 bit-identical at m 4, 8, 64, 128 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168); without it no difference at 5 places (ratios 0.988-1.008) and 0.980 at m 8, n 1024, k 7168 (5.709 against 5.816 µs); the barrier before the cross-wave K reduction deleted: 10 of 10 calls differing at m 8 and 64 (n 1024, k 7168), m 8 (n 1024, k 2048), m 8 (n 4096, k 7168) (FlyDSL skinny-M bf16 GEMM, each wave owning an LDS ring) check: checks/moe__grouped_correctness__08_8_barriers_waits_and_fills/check_2.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against a bf16 baseline GEMM, run again on a second GPU] contiguous / A rows padded by 64 elements / B rows padded: n 1024 k 4096 m 16 48.85 / −2.74 / −3.04 dB, m 256 87.38 / −2.95 / −2.95; n 1280 k 7168 m 64 76.81 / −2.91 / −3.01, m 2048 77.37 / −2.99 / −2.99; n 1024 k 7168 m 1 47.56 / 46.95 / 47.48, m 128 48.98 / 48.98 / 48.98; no error raised (FlyDSL dense bf16 GEMMs, each built for one n and k) check: checks/moe__grouped_correctness__10_10_changes_elsewhere_break_grouped_kerne/check_2.py
