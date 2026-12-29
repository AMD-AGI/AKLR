---
title: "GEMM — correctness gates that actually exercise the change, races, and silent-wrong traps"
kind: method
lever: gemm_correctness
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, mxfp4, mxfp8]
regimes: [pipelined, split-k, inline-asm]
flydsl: 0.3.2
basis: "measured N=3 for the statements whose evidence lines say N=3 (bitwise output, SNR, final ISA, or flushed graph timer, rerun on a second GPU); E3, E4, E31 and the Unverified records are single records"
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py:362
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:142
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/bmm_bf16_one_launch.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mhc_fused_post_pre.md
---

# Correctness for a GEMM

> A GEMM that is fast and wrong usually passed its gate: each case below is a gate that reported clean on a wrong
> kernel, or the mechanism behind one. Debugging a kernel already known wrong starts in
> `../flydsl/debug-flydsl-kernel.md`. "A16" is FlyDSL's `kernels/gemm/gemm_a16w16_gfx950.py`.

## Route here when
- You changed the pipeline, a wait, a barrier, the LDS layout, register classes or inline asm.
- A gate passes but you have not shown it runs the code you changed.
- Outputs differ between runs, or only on some shapes, or only after the first call.

**Static checks first.** LDS per workgroup and per CU on gfx950 is exactly 163840 B, static or dynamic
*(field, E34)*: LDS-limited occupancy is floor(163840 / LDS per workgroup). Dynamic LDS over the limit fails only in
the launch's return code; a later synchronize returns success and the output keeps its old contents *(field, E34)*.
Check the launch status, or fill the output with NaN before the call. Then check that tile packing and vector widths
match the operand layout, that writer and reader apply the same swizzle or padding (`../flydsl/guides.md` §
gemm-optimization (FlyDSL's §3.4)), that conversions cannot overflow, and that edges hold for shapes that do not
divide the tile.

## 1. A gate must execute the path you changed

- **Coverage first, repetition second.** A path the gate never runs gives a stable clean number; repeating cannot
  change that. A bug in a steady loop's refill read bitwise exact at K = 128 (0 steady trips) and 3.0 dB at K = 256
  *(field, E35)*. Compute for the gate's shapes the trip counts the kernel derives (`k_iters`, phases per tile,
  groups reaching the steady loop): a 0 or 1 is an alarm. Keep a second probe that scales the shape up.
- Include the operands production feeds: padded or strided rows, ragged M/N/K. A GEMM assuming contiguous rows read
  55.6 dB on contiguous A and −3.0 dB, with no error, on a padded leading dimension *(field, E36)*: probe the view or
  assert contiguity.
- A previously kept change is not a trusted baseline until a gate that covers it has passed.

**Shapes every GEMM gate needs:**
1. **The minimum trip count** (e.g. `K = 2·BLOCK_K` after a two-tile prologue): a loose prologue wait that relies on
   the loop to drain it has nothing after it. `s_barrier` orders waves; it does not drain DMA. Turbo's dense fp8
   8-wave kernel special-cases this (`gemm_fp8_kernel.py:257-262`).
2. **More tiles than CUs:** only the second tile on a CU reads what the first left in LDS. Turbo's MXFP4 kernel makes
   skipping the prologue drain an opt-in flag (`k1_watermark`) that is part of the cache key
   (`gemm_mxfp4_kernel.py:1510-1525`, 765).
3. **The deepest branch of every runtime choice** (largest split factor, widest tile, persistent path), from the
   kernel's dispatch table; not always a large shape. A split-K fold bug read clean at M 384 and 6.0 dB at M 100,
   where the table picks split-K 4 *(field, E37)*.
4. **Ragged M, N and K, and K not a multiple of the K tile**, for every layout the kernel accepts.
5. **The same gate for kernels you did not write**: a shipped default configuration is an input to verify.

Run each gate with at least two calls, NaN-fill C between calls, compare against an fp32 reference from the
dequantized operands, and compare repeated outputs bitwise (§3).

## 2. Call twice; compare from the second call

A kernel keeping state only its first launch finds clean (a counter or workspace zeroed once, a launch tag that does
not change) is right on its first call and wrong after: a split-K fold with its launch tag removed read 47.6 dB on
call 0 and wrote nothing on calls 1–7 *(field, E38)*. NaN-fill the output before each call, or a reused buffer shows
call 0's values. Warm work that depends on a first call (atomic counters, semaphores, lazy workspaces) before a probe
counts.

## 3. Races: bitwise repetition, at the timing shape

- Detect a race by comparing repeated outputs **bitwise**, not by SNR: a race flipping 0.17% of runs barely showed in
  SNR *(field, E3)*.
- Repeat enough: 200 runs looked clean where 500 exposed a 1.5e-5 race *(field, E4)*. Make a stale partial differ
  from a fresh one: a race reading the previous call's partials showed 0 of 2000 times with a fixed seed, 114 with
  the workspace NaN-filled each call *(field, E31)*.
- Repeat **at the shapes you time, and scan the tile count:** a race can follow the grid. Split-K partial stores
  without `sc0 sc1` were bit-exact at 16, 64, 128 and 1024 tiles and wrong 20 of 20 at 85 and 100 tiles, where a tile's splits
  land on different XCDs (tile count not a multiple of 8) *(field, E39)*.
- **Test any workgroup-to-workgroup handoff (a split-K fold) with two input sets alternating between calls, at a
  tile count that splits a tile across XCDs:** with one input set the stale partial equals the fresh one and read
  clean *(field, E39)*. Count the tiles whose splits span XCDs (read `XCC_ID` back); if zero, the test proves nothing
  about cross-XCD visibility. Some required waits and cache bits failed no test *(field, E39)*: keep what the ISA
  requires even when the test passes.

## 4. Waits, barriers and the scheduler

- **Read-write distance decides how much may stay in flight:** two buffers (distance 1) drain fully; three
  (distance 2) allow a partial drain.
- **A partial `vmcnt(N)` must count every pool still in flight**, scratch and stores included, in issue order.
  Counting one pool's group as slack left 12–17% of guarded reads stale, one load too many 0.7–2% *(field, E40)*: an
  off-by-one count is not a rare race. Recount after any change of pools, depth or waves.
- **A partial `vmcnt` retires in issue order** (`../hardware/gfx950/cdna4/ch04_program_flow_control.md`, `VM_CNT`;
  *(field, E41)*): when it races, suspect the count or another channel (`ds_read`: `lgkmcnt`), not the hardware.
- **`spill ≠ 0` voids every hand-written partial `vmcnt`** (scratch shares `vmcnt`). Read
  `.private_segment_fixed_size` and the spill counts first (`llvm-readelf --notes`).
- **Waits written as instruction counts break when the wave count changes:** recompute them per tile.
- **A side-effecting inline-asm `s_waitcnt vmcnt(0)` keeps earlier loads above it, but MFMAs move past it**
  (4 of 16 in a hipcc probe) *(field, E42)*. If what follows must not overlap the MFMAs, fence it with
  `sched_barrier(0)`; read the order in the final ISA per toolchain.
- `s_barrier` does not drain `vmcnt`; `lgkmcnt` is 4 bits (max 15), `vmcnt` 6 bits (max 63).
- **A ring barrier that lets a DMA refill a slot the waves have read must also wait `lgkmcnt(0)`:** `vmcnt(N)` alone
  gave wrong output in 83–137 of 300 calls at M 1, 2 and 4 while a second process ran on the GPU, in none at M 16
  or at M 2 and 4 run alone *(field, E43)*. Test a
  ring beside a second GPU process (`datapath.md` §4).
- **No result may depend on a workgroup that may not have started.** A spin on another workgroup holds only while the
  grid fits what the stream holds at once; past that a capped spin writes garbage and an uncapped one hangs (on a
  probe, NaN in every launch exactly past that limit; 4 of 5 beside a second launch) *(field, E44)*. Polling only by the split
  dispatched last never failed *(field, E44)*. Fold split-K by arrival (`small_m.md` §4), or bound the wait
  (`../attention/split_kv.md` §2; `wait_free_fold.md` § Counter-signals).
- **Read another workgroup's data with a load that misses the CU cache:** `sc1` (aux=16), `nt` (aux=2) or `sc0 sc1`.
  A default or `sc0` load hits the stale copy even on one XCD (`../hardware/gfx950/memory_and_sync.md` §2.4);
  `buffer_inv sc0` is a no-op outside TG-split mode.
- **A poll loop with no `s_sleep` or `s_waitcnt` in its body:** hipcc -O3 hoists the flag load out whatever its cache
  bits, and the volatile aux bit (bit 31) only adds a `vmcnt(0)` per load (+45–56% on a split-K reducer at small M)
  *(field, E45)*. An `s_sleep` or `s_waitcnt` in the body, or a monotonic agent-scope atomic load, keeps it in
  *(field, E45)*; confirm a load sits inside the loop in the final ISA.
- When each wave reads a shared sequence word itself, every wave waits `vmcnt(0)` for its load and passes a barrier
  before thread 0 publishes the start word: with a barrier alone the compiler may move the `readfirstlane` below it.
- LDS that one phase reads and the next reuses needs a barrier after the last read: a faster wave overwrites values
  another has not read, accuracy can still pass, and a race detector shows it.
- A fold that clears its flags after use needs a barrier before the clear, or a wave that arrives late polls a cleared
  flag and takes the timeout branch.

In FlyDSL: `../flydsl/gemm.md` § correctness §4.

- Every wave that reads an extra fragment row retires that read before the stage barrier, also the waves that use it
  in no MFMA: retired a step later, it meets the refill of the ring.
- A wave's wait covers only its own `buffer_load … lds` copies: in a pipelined loop put the async-copy wait before the
  stage barrier, or waves read rows that other waves have copied but not yet waited for.
- A sanitizer reports a tail that reuses a tile (`lds_race`) as a read-after-write race on an LDS byte unless its
  zero-fill stores retire (`lgkmcnt(0)`) before the barrier.

## 5. LDS placement and DMA

- **An LDS-DMA `M0` base must never go negative**, even when `M0` plus the immediate is valid: the wave's whole
  write is dropped, not wrapped, with no error; past the top of LDS the drop is per lane *(field, E46)*.
  - A ring that pre-decrements a slot's base by a K step breaks only on the slot at LDS offset 0, only for wave 0: a
    deterministic, wave-0-only corruption that looks unlike a race *(field, E46)*. If one wave's rows are wrong
    repeatably, print each wave's `M0`; keep skewed roles off the slot at offset 0.
- **Separate LDS buffers are laid out by the backend, not in declaration order** (hipcc: largest first), and an array
  the kernel stops using is removed and the others move *(field, E47)*. Read `group_segment_fixed_size` and the
  buffers' addresses before interpreting an LDS-placement result; a pool addressed as one base plus immediates must
  be one allocation.
- Concurrent LDS stores of the same value to one address leave that value, so clamped prologue groups may repeat a store
  while every reader runs after the barrier that follows; stores that differ need a guard. A race detector reports the
  equal ones too, as a write/write race: where lanes hold copies of one (max, sum) pair, let one lane group store it
  and spread only the vector stores; give masked lanes that write −1 to a shared pad word a word each in the wave's
  free area.

In FlyDSL: `../flydsl/gemm.md` § correctness §5.

- A panel with fewer elements than one 16-byte copy per lane of every wave leaves duplicate waves, whose `buffer_load
  … lds` copies Triton predicates off with m0 at 0x7fffffff: narrow such panels to 4-byte copies. A bounds checker's
  LDS access at 0x3ffff outside the allocation is such a copy, not a wrong index.

## 6. Bounds

- **A bf16, f16, int8 or fp8 MFMA ignores EXEC:** it writes all 64 lanes under any EXEC mask, so a divergent
  `if tid < 32:` around it overwrites the "inactive" lanes' accumulators *(field, E48)*. The F32-input MFMAs mask
  uncleanly *(field, E48)* (`../hardware/gfx950/matrix_core.md` §2). Bound ragged tiles through the buffer
  descriptor or select whole tiles; never mask an MFMA with a branch.
- Bound ragged edges and data-derived indices with the descriptor's `num_records` set to the real size: out-of-range
  loads return zero, stores are dropped, at no measurable cost *(field, E49)*. An `if` around stores also cost
  nothing measurable *(field, E50)*; around loads it does (below).
- **A load or store masked by a sentinel byte offset (0x7FFFFFFF, aiter's `buffer_ops` `mask=`) is dropped only when
  `num_records` really bounds it:** under a maximal `num_records` the masked store wrote 2 GiB past the base and the
  load read that byte *(field, E51)*. Give every descriptor serving a mask or ragged edge the real size.
- **Guard a load by its offset, not by `if`:** an `if` around each load serialised them (a `vmcnt(0)` after each),
  10–11% slower at 1 and 16 workgroups with all rows valid and up to 36–39% with half invalid; the offset guard never
  lost *(field, E52)*.
- Prove a grid or index decode is an in-bounds permutation offline before timing it: an out-of-bounds write can look
  like a speedup.
- MFMA loads of LDS rows the launch did not fill are harmless when those rows reach only the output columns of tokens
  past M, which are not stored; unfilled positions along K enter every sum.
- Padded workgroups clamped to the last unit store the same bytes as its real workgroup, whichever lands last, while the
  computation is deterministic with no atomics or read-modify-write on the output.

In FlyDSL: `../flydsl/gemm.md` § correctness §6.

- Masking the global load does not mask the shared-memory read that feeds its address: send the lanes past `total` to
  a sentinel map entry written first.

## 7. Register classes and inline asm

- **asm that writes an MFMA accumulator into AGPRs hides the hazard from the compiler:** put the wait states in the
  asm string, after the tail iteration's MFMAs. LLVM's gfx950 model wants 8 (`16x16x32` bf16, fp4 `16x16x128`), 12
  (fp8 `16x16x128`, fp4 `32x32x64`) or 20 (fp8 `32x32x64`) before a `v_accvgpr_read`; those were exactly the fewest
  that stayed right when the last-written accumulator is read first *(field, E53)*. Read the count for your instruction from an `llc` probe with the intrinsic. Wrong
  values are not only a lost tail contribution: compare bitwise or per accumulator, not by SNR.
- **asm that reads an MFMA destination gets no wait states either:** a split-K GEMM with an asm `v_max3_f32` 3
  instructions after the MFMA left 1.4–1.5% of outputs wrong, bitwise right with 46 in between *(field, E53, E54)*.
  Write the op as plain ops (`math.absf`, `arith.maxnumf`) or put the wait states at the top of the asm string. A
  drop in `s_nop` count after moving code into asm is a red flag.
- **An untied asm pin into AGPRs (`"=a"` and `"v"` as two operands) silently deletes the operand:** no
  `v_accvgpr_write`, 100% wrong; tie it (`"=a"` with `"0"`) *(field, E55)*.
- **An asm output written before all inputs are read needs `&` (early clobber):** without it the allocator placed an
  input in the output range every time *(field, E56)*, so some shapes pass and others fail. `&` combines with a tied
  operand (`"=&v"` with `"0"`, or `"+&v"`).
- In `$n` numbering, tied inputs count: in `"=v,0,v,v"`, `$1` is the tied input.
- Whole-loop asm constraint rules: `mainloop.md` §4; the `amdgpu-agpr-alloc` attribute in FlyDSL:
  `../flydsl/gemm.md` § mainloop §4.

## 8. Reproducibility and tolerance

- **Split-K with atomics is not bitwise reproducible** once an output element receives three or more terms (two
  partials on a preloaded C are three): 4 packed-bf16-atomic partials gave 200 distinct outputs in 200 launches
  *(field, E57)*. Two partials on a zeroed C repeat only because 0 + a is exact. Gate atomic split-K on a calibrated
  tolerance against an independent reference. Where the caller needs the same bytes, reduce in a fixed order (fp32
  partial planes folded in split order by the last-arriving workgroup: one output in 200) *(field, E57)*.
- A changed reduction order is a changed result: compare against a third reference rather than old-vs-new.
- Timed autotuning that picks configurations per run changes summation order across runs; pin the configuration for
  determinism checks.
- Compare only the region the kernel is specified to write, using the harness's own input tensors.
- A split count that follows the batch size changes a request's rounding when another request joins: under a framework's
  batch-invariant mode leave the call to the framework.

In FlyDSL: `../flydsl/gemm.md` § correctness §8.

## 9. Low precision: validate in order

1. conversion and packing; 2. scale handling; 3. the math against a dequantized reference; only then
4. performance. Block-scaled probes need random E8M0 exponents (e.g. `torch.randint(122, 132)`), not scales from
`randn` data: N(0, 1) puts 77.3% of 32-element blocks on one exponent *(field, E58)*, so a wrong scale set can read
almost right.
   - A tail phase reusing stale scales read about 6 dB more leniently with `randn` scales on an exact MXFP4 model, and less
     broken the longer K is (`randn` scales, tail of 128: 12.9 dB at K 1024, 24.9 at 16384) *(field, E58)*: a fixed dB gate tuned at short K passes a broken tail at
     long K. Use random exponents and gate on the right kernel's own SNR against the dequantized reference.
- Applying the row scale after the fp32 dot is safe for a normed activation, since a partial sum past fp32's range needs
  |hidden| near 1e38; an op whose input is not normed has no such bound.
- For unscaled FP8 codes the bound to check is K · max|x| · max|w|, w dequantized, against float32's limit times the
  smallest scale: the sum overflows before the reference only when the true output is within the scale factor of that limit.
- A correct E4M3 group quantizer with power-of-two scales (MXFP8) can read only 24.6 dB (20·log10 17), on a group of equal
  values just above a binade start: an SNR bound above that fails valid inputs. A scale of amax / 448 puts such a group on
  the code 448.
- Neither scale order is safe everywhere: `acc * (a_scale * b_scale)` overflows when both scales are large, `(acc *
  a_scale) * b_scale` when one is large and the other small (2^120 and 2^-120). Two scales of 2^64 overflow as a
  product before a small accumulator (a = b = 2^-9) brings the result back. A per-block fp8 quantizer's scale, amax /
  448, reaches 2^64 at amax 8.3e21, and finite bf16 goes to 3.4e38: state a bound on both inputs as the premise.

## Related
`../flydsl/debug-flydsl-kernel.md` · `mainloop.md` · `datapath.md` ·
`schedule_and_locality.md` · `measurement.md`

## Unverified records

- §1: a grouped MXFP4 steady-state bug passed repeatedly at 55.09 dB and read 19.40 dB at four times the K on one
  of its two GEMMs
  *(field, E1)*.
- §2: a kernel clean on its first call (55.54 dB) was 33 dB from the second on; the harness scored the first call
  *(field, E2)*.
- §3: narrow shapes passed determinism while timing shapes had bad rows *(field, E5)*; M = 32768 failed every time
  where M 2048–8192 was clean *(field, E6)*.
- §3, §4: a deepest-K-only race at a drain seam before an epilogue reusing operand LDS was fixed by
  `sched_barrier(0)` after the drains (about 0.7% of time); its cause is not known *(field, E8)*.
- §5: a negative `M0` showed on an MXFP4 GEMM as one tile index wrong *(field, E11)*, or rows 0–31 of every tile
  *(field, E12)*.
- §6: a max-size descriptor with a masked store faulted in a MoE sorting scatter *(field, E19)*.
- §7: with no wait states after asm MFMAs, two accumulator quads lost the last K iteration at SNR 37–45 dB
  *(field, E14)*.

## Evidence

`FlyDSL ?`: the run did not print its FlyDSL version. "Turbo" is Primus-Turbo.

- E1 [2026-09, gfx950, FlyDSL 0.2.4, N=1, SNR probe built on the gate's own reference with only `m_per` (rows per group, the K of a weight-gradient GEMM) changed; one reading per token distribution] a quarter-M boundary body that reused the N body's half-width steady-state fill: at `m_per=256`, the gate's value (1–2 K blocks per group, so the dispatcher takes the `nval<4` branch and the steady-state loop never runs), fc1_wgrad 55.09 / fc2_wgrad 55.09 dB; at `m_per=1024` 55.46 / 19.40 dB (19.35 on the skewed distribution); the gate had kept reporting 55.09 dB (an MXFP4 grouped GEMM: the two variable-K weight-gradient GEMMs of a MoE MLP)
- E2 [2026-09, gfx950, FlyDSL 0.2.4, N=?, SNR of each call of one compiled closure, the harness's process state rebuilt from its own functions] the `_ROWSPLIT` path (fp4 row pitch ≡ 64 mod 128): first call after compilation 55.537 dB, every later call 33.136 dB (a second probe: call 0 55.54, calls 1 and later 33–34 dB); compiling runs the kernel once and the harness's SNR read that call; 20 of 20 fixed-seed repeats differed bitwise (a dense MXFP4 GEMM, K=2944)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, bitwise repeat test] bit flips at about 0.17% of repeated runs barely show in SNR; only bitwise repeats of 30000 or more runs catch them (Turbo grouped fp8 tensorwise weight-gradient GEMM, 4 waves; unverified)
- E4 [2026-05, gfx950, FlyDSL ?, N=?, bitwise repeat gate (det) over 200, 500 and 1000 runs] the path-J `ds_read_b64_tr_b8` read hint `vmcnt_hint` ≥ 4 raced at det 1.5e-5, which surfaced only at ≥ 500 runs; 200 runs gave a false pass; `vmcnt_hint=3` det 0 over 1000 runs (Turbo dense fp8 tensorwise TN GEMM, 8192×8192×28672; Primus-Turbo 424fe26b)
- E5 [2026-07, gfx950, FlyDSL ?, N=?, repeated runs compared bitwise by a probe; the bench's own det gate on narrow shapes] the A1 pool moved to prefetch distance 2 with `vmcnt(8)`, a whole iteration in flight by issue order, raced; with the `b1` LDS reads also moved before the first barrier, at N=2944 389 and at N=5632 134 of 131072 rows differed, maxabs 16.0, while the bench's det gate on narrow shapes passed; `vmcnt(6)`, one iteration's issue count minus its first group, 4 shapes × 4 repeats bitwise identical (an MXFP8 grouped GEMM, NT forward)
- E6 [2026-09, gfx950, FlyDSL 0.2.4, N=8, fixed-seed bitwise repeat probe, 8 repeats per M] N=5120, K=2944, scanning M: M=32768 (2560 tiles) 8 of 8 differed; M=8192 (640 tiles), 4096 (320) and 2048 (160) 0 of 8 (the kernel and round of E2)
- E8 [2026-09, gfx950, FlyDSL 0.2.4, N=10, corrupted gate readings counted across repeated bench runs (the gate data are identical every run), per arm and token distribution; price from same-session palindrome pairs B A A B B A A B, 4 reads per arm] at K=7168 (K 2880 and 4096 clean): clean tree 1/15 + 2/15 = 3/30 readings corrupted; `sched_barrier(0)` after the two drains, together with an SRD hoist shown bitwise-equivalent, 0/5 + 0/5; the mask `0x40F` on the clean tree 6/11 on the balanced distribution and 0/11 on the skewed one; hoist + `sched_barrier(0)` −0.72 gm (pairs +0.65 / +0.32 / +1.07 / +0.82 on scores of 107–110), the hoist alone +0.03 gm (a fused MoE FC2 dgrad, an MXFP4 grouped GEMM with a dGLU and dual-quantization epilogue)
- E11 [2026-09, gfx950, FlyDSL ?, N=?, correctness bisect probe; wrong outputs bitwise repeatable] a three-slot A ring whose rotation put the role with the base pre-decremented by a K block on the leaf at LDS offset 0: SNR 55.535 → 14.8 dB, exactly 512 of 2048 256×256 blocks wrong (one tile index per workgroup), `block_rel_max` 1.25; with the period-4 slot table ((0,1),(2,1),(0,2),(1,2)) 55.535 dB and `|C|sum` bitwise equal to the baseline (MXFP4 dense NT GEMM, whole-loop kernel)
- E12 [2026-10, gfx950, FlyDSL ?, N=?, correctness probe on the tuning run's shapes] a barrier-free three-slot rotation, static per tile: rel 8e-4, M rows 0..31 of every tile wrong in all N columns (wave 0's first M0 window, 4096 B); slot pairs (0,1), (0,2), (1,2) passed and (1,0), (2,1), (2,0) failed (MXFP4 dense dgrad/wgrad GEMM, training shapes)
- E14 [2026-09, gfx950, FlyDSL ?, N=1, first correctness test of six shapes, then a per-K-iteration probe] inline-asm MFMAs writing their accumulators to AGPRs with no wait states before `v_accvgpr_read`: all six shapes failed at SNR 37–45 dB; the errors sat in 2 accumulator quads per wave, and only the tail K iteration's contribution was lost; with 18 wait states after the tail iteration's MFMAs, five shapes were bitwise equal to the baseline and the sixth within the baseline's own split-K nondeterminism (MXFP8 dense NT GEMM, five production linears with activation quantization)
- E19 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one run] a scatter fused into a MoE sorting kernel, storing through a max-size descriptor with `buffer_store(mask=)`: GPU memory fault, a write to a read-only page; the same kernel with an out-of-range element index instead ran and matched (max_diff 0) (a FlyDSL MoE sorting kernel with a fused scatter, n_tokens 9397 and 16384)
- E31 [2026-11, gfx950 (MI355X), hipcc, N=2000 passes per arm, each output compared bitwise with a race-free reference] a split reduction whose readers, not waiting, pick up slots written by the previous call: one seed every pass exposed the race in 0 passes, a new seed every pass in 57, two seeds alternating in 45, one seed with the slots filled with NaN before each call in 114 (HIP probe kernel)
- E34 [2026-11, gfx950 (MI355X), hiprtc (AMD clang 23), N=3, device attributes read, then kernels launched with a given static or dynamic LDS size, every byte written and read back reversed and checksummed, run again on a second GPU] LDS per workgroup: `hipDeviceAttributeMaxSharedMemoryPerBlock` 163840 B, torch's `shared_memory_per_block` 163840 B, the per-CU attribute 163840 B; dynamic LDS of 163840 B launched and read back at 64, 256 and 1024 threads, 163844 B refused by the launch's return code while the next synchronize returned success and the output was left untouched; static LDS of 163840 B compiled and ran, 163844 B refused at compile time (HIP probe kernels)
- E35 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR of each of 3 calls against the baseline, 200 dB the cap for bitwise equal, run again on a second GPU] a bug in the steady loop's refill (the second stage refills tile k+1 instead of k+2) against the clean kernel, M 384, N 1024, K block 64: K 128 (0 steady trips) 200 / 200 dB on 9 of 9 calls; K 256 (1 trip) 3.0 / 200 dB; K 1024 (7) 0.56 / 89.0 dB; K 4096 (31) 0.14 / 49.0 dB (FlyDSL bf16 GEMM N 1024 × K 4096, register-pipelined main loop with a two-tile prologue)
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against an fp32 reference on the same inputs, 3 calls a process, run again on a second GPU] the unmodified kernel at N 1024, K 1024: contiguous A 55.6 dB at M 384 and M 100; A as a row-strided view with leading dimension K + 64, −3.0 dB at both, no error raised (FlyDSL bf16 GEMM N 1024 × K 4096, its split-K 4 and split-K 1 configurations)
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against the baseline, 3 calls a process, run again on a second GPU] a split-K fold that drops the last wave's partial against the clean kernel: M 100 (split-K 4) K 1024 6.0 / 98.2 dB, K 4096 6.0 / 49.1 dB; M 384 (split-K 1) K 4096 49.05 / 49.05 dB (FlyDSL bf16 GEMM N 1024, its dispatch table: split-K 4 for M ≤ 128, 1 for M > 256)
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 fresh processes, SNR of call 0 after build and of calls 1–7 against the baseline, output filled with NaN before each call, calls compared bitwise, run again on a second GPU] split-K 8 fold with the launch tag removed and its counter workspace zeroed once: call 0 47.6 dB (M 1024) and 49.0 dB (M 2048), calls 1–7 left the NaN fill everywhere, in 3 of 3 processes; the same fold launch-tagged (N 64 × K 7168, M 1024 and 2048), a split-K GEMM with a launch-tagged tile counter (N 1536 × K 7168, M 80 and 336) and an a8w8 blockwise-scaled GEMM whose split-K semaphore is zeroed per call (N 4096 × K 8192, M 16 and 512): calls 0–7 bitwise identical, 47.6–92.7 dB (FlyDSL bf16 and a8w8 GEMMs)
- E39 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, 20 launches a cell compared bitwise with a race-free reference, a warm launch before each cell, `XCC_ID` read back, streams: full GPU, 64 and 16 CUs, full and 16 CUs with a second launch beside, run again on a second GPU] fp32 split-K arrival fold, 8 splits, workgroup = split × tiles + tile, fixed K: partial stores without `sc0 sc1`, two input sets alternating, 20 of 20 launches differed in every cell at 85 and 100 tiles (every tile's splits on several XCDs), 0 of 20 at 16, 64, 128 and 1024 tiles (none); the same bug with one input set repeated, 0 of 20 in every cell at 85 tiles; without the `vmcnt(0)` before the counter, or with the fold loads' cache bits removed, 0 of 300 launches at 64 tiles and 0 of 300 at 85 each (HIP probe kernel)
- E40 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, LDS slots filled with a sentinel, then 16 `global_load_lds_dword` a wave in two pools of two stages, then the wait, then stage 0 of both pools read; loads, waits and reads in inline asm; 2048 workgroups of 4 waves; run again on a second GPU] sentinels found in 6.7e7 reads per run, at three placements of the cold lines: `vmcnt(8)` (both pools' stage 1 counted) 0; `vmcnt(9)` 5.0e5–1.4e6; `vmcnt(12)` (one pool's 4-load group counted as slack) 7.8e6–1.15e7 (HIP probe kernel)
- E41 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, LDS slots filled with a sentinel, 16 LDS-DMA loads a wave, `vmcnt(K)`, then the slots read; loads, waits and reads in inline asm; run again on a second GPU] the oldest load to a cold line of a 1 GiB buffer and the 15 after it hot, K = 0–15, 2048 workgroups of 4 waves, and at K 1, 8 and 15 also all 16 cold and 256 workgroups: 0 sentinels in 4.1e9 reads of slots counted as landed; slots the wait left in flight held sentinels (2.4e3–7.6e7 a cell) (HIP probe kernel)
- E42 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) -O2 and -O3, with and without a `"memory"` clobber, N=3, final ISA of each build read and 200 launches of 256 workgroups each, run again on a second GPU] 4 next-tile `global_load_lds` prefetches into LDS the epilogue reuses, then two side-effecting inline-asm drains `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`: in all four builds the prefetches stayed above the first drain and 4 of 16 MFMAs moved below the drains; 0 prefetched words in the staged tile (HIP probe kernel)
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 300 calls a cell compared with the baseline and two runs of each call compared bitwise, alone or beside a second process running bf16 8192³ matmuls, run again on a second GPU] ring with `vmcnt(N)` only before the barrier, beside the second process: wrong in 83–137 of 300 calls at M 1, 2 and 4, two runs differing in 146–221; at M 16 0 of 300; alone at M 2 and 4 0 of 300; with `vmcnt(N) lgkmcnt(0)` 0 wrong in every cell (FlyDSL bf16 ring GEMM N 8192 × K 4096)
- E44 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) for the probe, FlyDSL 0.5.0 for the GEMMs, N=3, 5 launches a cell on the full GPU, streams of 16, 32, 64 and 128 CUs, and the full GPU and 16 CUs with a second launch beside, run again on a second GPU] fp32 split-K probe, 8 splits, every split polling all the others with a capped poll that then writes NaN: NaN in 5 of 5 launches at 512 workgroups on 16 and 32 CUs (0 on 64, 128 and the full GPU), at 2048 on 16–128 CUs (0 on the full GPU alone, 4 of 5 beside a second launch), at 4096 on every stream, the full GPU alone included; 128 workgroups 0 everywhere; only the split dispatched last polling, 0 in every cell; FlyDSL bf16 split-K GEMM N 6144 × K 7168 whose last split polls (M 16, 64, 112, 512, 893) and arrival-fold bf16 split-K GEMM N 6144 × K 16384 (M 256, 512): 0 launches differing bitwise from the full-GPU output (HIP probe kernel and two FlyDSL GEMMs)
- E45 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) -O3 for the probes, FlyDSL 0.5.0 for the GEMM, N=3; probes: final ISA's poll loop read and 10 launches with the flag set 20 µs after the poller starts, at most 2^20 polls; GEMM: graph timer with the cache flushed, paired rounds; run again on a second GPU] a buffer-load poll with an empty body under aux 0, `sc0`, `nt`, `sc1`, `sc0 sc1`, `sc0 nt sc1`, bit 31 and bit 31 + `sc0 sc1`: no load inside the loop, flag seen in 0 of 10; with `s_sleep 1`, `s_sleep 0` or `s_waitcnt 0` in the body, or a monotonic agent-scope atomic load: loads inside the loop, flag seen in 10 of 10; 8 straight-line loads with bit 31: 7 `vmcnt(0)` between them, without it 0; the GEMM's reducer partial loads with bit 31 added, time over without: M 8 1.559, M 24 1.560, M 64 1.451, M 112 1.157, M 893 1.142, both outputs equal (HIP probe kernels, FlyDSL bf16 split-K GEMM N 144 × K 7168)
- E46 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, all 160 KiB of LDS filled with −1, one `buffer_load_dwordx4 … offen offset:imm lds` a wave, all of LDS read back, run again on a second GPU] one wave: `M0` 0 and 1024, 1024 B landed at `M0` + imm; `M0` −1024 (imm 0 and 2048), −16 (imm 1024), −4 (imm 4): 0 B written anywhere; `M0` 163328: 512 B written, the rest dropped, no wrap; 4-wave ring, wave w at slot × 4096 + w × 1024 with `M0` = window − skew and imm = skew, skews 16 B and 1 KiB: at slot 0 wave 0 (`M0` −16 or −1024) 0 of 256 dwords right, waves 1–3 256 of 256, 0 B outside the windows; at slot 1 every wave 256 of 256 (HIP probe kernels)
- E47 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, three static `__shared__` arrays A, B, C, the kernel writes their LDS addresses back, B used or unused, `group_segment_fixed_size` read, run again on a second GPU] sizes (1, 8, 2) KiB: B 0, C 8192, A 10240, 11264 B total; B unused: C 0, A 2048, 3072 B; (2, 2, 2) KiB: A 0, B 2048, C 4096; B unused: C 2048, 4096 B; (16 B, 8 KiB, 16 B): B 0, A 8192, C 8208; B unused: A 0, C 16, 32 B; (8, 1, 2) and (4 KiB, 16 B, 4 KiB) also largest first, totals the sum of the used arrays (HIP probe kernel)
- E48 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3 processes of 3 launches, EXEC set by inline asm right before the MFMA, results compared with full EXEC, run again on a second GPU] under EXEC = 0x1, lanes 0–31, lanes 32–63, 0xFFFF0000FFFF0000 and 0, `v_mfma_f32_16x16x32_bf16` wrote all 64 lanes with the full-K sum in every element, a `v_mov_b32` in the same block wrote exactly the active lanes; bf16 32x32x16, f16 16x16x32, i8 16x16x64, fp8 f8f6f4 16x16x128 and 32x32x64 the same; F32 16x16x4 and 32x32x2: partial sums and masked lanes of an active group written, nothing written only under EXEC = 0; the HIP builtin under a divergent `if`: masked-off lanes overwritten, 0 of 256 elements the full sum (HIP probe kernel)
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, every arm's output checked against torch first; final ISA counted; run again on a second GPU] 8 unguarded gathered dwords a thread, `num_records` the table's size over maximal, time ratio maximal / real: 1 workgroup of 256 threads 0.999, 16 0.997, 64 1.000, 256 1.012, 2048 0.990; 30 against 29 instructions (FlyDSL probe kernel)
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, outputs checked against torch first; final ISA counted; run again on a second GPU] 8 stores a thread under a per-row `if` over the same stores dropped by the descriptor (offset past the bound), time ratio: all rows valid 0.996 (1 workgroup), 1.002 (64), 1.008 (256), 0.999 (2048); half valid 1.002, 0.999, 1.003, 1.001; 8 `s_cbranch_execz` and 86 against 68 instructions (FlyDSL probe kernel)
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 processes of 3 launches, one 64-lane uint8 `buffer_store` or `buffer_load` into a 64-byte view of a 3 GiB tensor, bytes compared before and after, run again on a second GPU] masked through `mask=` (offset → 0x7FFFFFFF): `num_records` 0xFFFFFFFF, the store wrote 1 byte, the one at base + 0x7FFFFFFF, and the load read it in 64 of 64 lanes; `num_records` 64, 0 bytes written, 0 lanes nonzero; an index past the view: 0xFFFFFFFF 64 of 64 bytes written and 64 lanes nonzero, 64: 0 and 0 (FlyDSL probe kernel through aiter's `buffer_ops`)
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, outputs checked against torch first; final ISA counted; run again on a second GPU] 8 gathered rows a thread, rows 256 B apart, validity divergent: per-row `if` with the value used inside, 8 `s_cbranch_execz` and 8 `vmcnt(0)`; value assigned inside and summed after the last `if`, 8 branches and 1 `vmcnt(0)`; offset past the bound, no branch, `vmcnt(6)`/(4)/(2)/(0). Time of the per-row `if` (use inside) over the offset guard, workgroups of 256 threads 1 / 16 / 64 / 256 / 2048: all rows valid 1.110 / 1.099 / unstable (the two GPUs disagree) / 0.993 / 1.015; half valid 1.365 / 1.393 / 1.364 / 1.127 / 1.053. Time of the offset guard over the use-after form: all valid 1.012 / 1.018 / 1.012 / 1.008 / 1.003; half valid 1.010 / 1.011 / 1.016 / 0.958 / 0.958 (FlyDSL probe kernel)
- E53 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared per accumulator with a reference; compiler-inserted wait states read from the final ISA; wait states swept over 0, 1, 2, 4, 6, 8, 10, 12, 16, 18, 20; run again on a second GPU] a chain of 4 inline-asm MFMAs into AGPRs, then `v_accvgpr_read`: LLVM's count bf16 16x16x32 8, fp4 16x16x128 8, fp8 16x16x128 12, fp4 32x32x64 12, fp8 32x32x64 20; fewest with no wrong output, last-written read first: 8, 8, 12, 12, 20; in register order 8, 8, 12, 6, 8; none between the chained MFMAs always right; with 0 after the tail 43–100% of accumulators wrong, of the wrong ones equal to the chain without its tail 75–100% for the 32x32 forms and 0.3–5% for the 16x16 forms; an asm `v_max3_f32` over the MFMA results: 0 wait states inserted before it against 8, 8, 12, 12, 20 before the same max as plain ops, 82–100% of lanes wrong, 0% with 20 wait states at the asm's top (HIP probe kernels)
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, outputs compared bitwise with the plain-ops build and SNR against the baseline; final ISA read for the instructions between the MFMA and the max; run again on a second GPU] the pack step's max over the accumulators as inline asm `v_max3_f32` against `math.absf` + `arith.maxnumf`: with the schedule that leaves 3 instructions in between, 1.36% (M 256) and 1.48% (M 512) of outputs wrong, 63–70% of them off by a power of two, SNR 19.9 and 17.6 dB against 62.2 and 61.8 dB; with 46 instructions in between 0% wrong at both M (FlyDSL bf16 split-K GEMM N 6144 × K 16384)
- E55 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared with the input value; final ISA counted; run again on a second GPU] a value pinned into AGPRs by asm with output `"=a"` and a separate input `"v"`: 0 `v_accvgpr_write`, 100% of outputs wrong, as a scalar and as an MFMA accumulator; tied (`"=a"` with `"0"`): 1 copy, 0% wrong (HIP probe kernels)
- E56 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared with a reference, registers printed by the asm strings into the final ISA; run again on a second GPU] asm writing its output before reading an input, forms one output, four outputs with a base and an offset input, output tied with `"0"`, `"+"` output: without `&` the allocator put 1, 2, 1 and 1 inputs in output registers and 100% of lanes were wrong; with `&` 0 inputs and 0% wrong (HIP probe kernels)
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, distinct outputs over 200 launches a place, run again on a second GPU] partials added with packed bf16 atomic adds into C, N 1536: K 7168, C zeroed, 2 partials 1 distinct at M 1, 64, 256; 4 partials 200 at M 1, 64, 256; 14 partials 200 at M 1 and 64; K 6144, 3 partials 134–156 at M 1 and 200 at M 64; K 7168, C preloaded with a bias, 2 partials 73–90 at M 1, 200 at M 64, 198 at M 256; 1 partial (control) 1; fp32 partial planes folded in split order by the last-arriving workgroup, 1 at M 1, 64, 256 (FlyDSL bf16 split-K GEMMs N 1536 × K 7168 and K 6144)
- E58 [2026-11, gfx950 (MI355X), torch on the GPU, N=3, deterministic fp64 emulation of an MXFP4 GEMM, SNR of the GEMM with stale tail scales against the right one over 6 seeds a run, run again on a second GPU] share of 32-element blocks on the most common exponent: N(0, 1) 77.3% (99.8% on two), N(0, 1.25) 93.2%, N(0, 0.75) and N(0, 1.5) 78.1%; M = N = 256, both operands' tail scales those of two phases earlier, `randn`-derived / random E8M0 (`torch.randint(122, 132)`): tail 128, K 1024 12.9 / 6.5 dB, K 2880 17.4 / 10.8, K 7168 21.3 / 15.1, K 16384 24.9 / 18.6; tail 256 at K 1024 9.9 / 3.4; tail 1024 at K 7168 12.2 / 5.9; with row and column magnitudes spread by 2^U(−4, 4) 16.9 dB at K 2880; the right GEMM 400 dB (the cap) (MXFP4 GEMM model)
