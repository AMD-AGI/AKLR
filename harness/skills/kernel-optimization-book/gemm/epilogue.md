---
title: "GEMM — the epilogue: what a C store costs on gfx950 and how to make it cheaper"
kind: topic
lever: gemm_epilogue
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [large-M, "M 256-4096 (bf16)", beta-accumulate, fused-epilogue]
flydsl: 0.3.2
basis: measured N=3 (kernel time in a CUDA graph with the cache flushed, every check run again on a second GPU); the lines under Unverified records are field runs
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp8_kernel.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/fp8_paged_mqa_logits.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
---

# The GEMM epilogue

> "GH" is `primus_turbo/flydsl/utils/gemm_helper.py`, and "FP8"/"FP4"/"MX8" are the dense fp8, MXFP4 and
> MXFP8 kernels under `primus_turbo/flydsl/gemm/`, all at Primus-Turbo main `7615a5a2`. "PS" and "A16" are
> FlyDSL's `kernels/gemm/preshuffle_gemm.py` and `kernels/gemm/gemm_a16w16_gfx950.py`. Numbers marked
> `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use them for
> direction and order of magnitude, not as targets.

## Route here when
- The C store, a beta=1 read-back or a fused activation/quantization takes a visible share of the kernel.
- You are choosing a store width, a cross-lane reorder, or an LDS-staged (CShuffle) epilogue.
- An occupancy-1 kernel has an epilogue that nothing overlaps.

## 1. The facts that set the price

- **MFMA output layout.** With A as the first MFMA operand, a lane of a 16×16 accumulator tile holds 4 consecutive
  rows of one column, and neighbouring columns sit in neighbouring lanes. A naive bf16 store therefore writes
  16 lanes × 2 B = **32 B per request**. With the operands swapped (B first), a lane holds 4 consecutive columns of
  one row (8 B): read the operand order before choosing the store.
- **Runs longer than 64 B gain nothing; wider store instructions still pay with 16 MiB of C or more.** On a store-only
  kernel (bf16, 4096 B rows) at equal instruction count, 32 B runs took 8.4–8.7% longer than 64 B runs with 64–512 MiB
  of C and showed no difference at 2–16 MiB; 128 B runs against 64 B runs showed no difference at 2, 16 and 512 MiB
  and took 2.7–4.7% longer at 64 MiB *(field, E58)*. Nothing is gained past 64 B, so pairing two bf16 columns into a
  dword reaches the run-length floor. The instruction count is another matter: with the same bytes in runs of 64 B or
  more, paired dword stores took 4.2–6.1% longer than `dwordx2` and 6.6–11.2% longer than `dwordx4` with 16–64 MiB of
  C, 2.9% and 3.5% longer at 512 MiB, and the three showed no difference at 2 MiB *(field, E58)*. With 16 MiB of C or
  more, store with the widest instruction the layout allows; the 3–5% gaps here can differ by GPU, so time it at your
  own shape.
- **Give each workgroup C column blocks that start and end on 128 B lines, and keep C's base line-aligned.** Off-line
  blocks were slower at every size tested, and the cost grows with the bytes of C. On the store-only kernel, 128 B
  blocks at a 144 B pitch took 4.9–6.3% longer than at a 128 B pitch with 2 MiB of C, 12–13% at 16 MiB, 79–84% at
  64 MiB and 181–182% at 512 MiB; contiguous 128 B blocks shifted 16 B off the lines took 3.0–4.6% longer at
  2–16 MiB, 24% at 64 MiB and 59% at 512 MiB *(field, E59)*. In a bf16 GEMM (N=3072, K=1024, one workgroup per CU),
  the same kernel writing C 16 B off the lines took 4.6% longer at m=512 (96-column tiles, 3 MiB of C), 53% at
  m=4096 (192-column tiles, 16 B register-direct stores, 24 MiB) and 14% at m=16384 (256-column tiles, LDS-staged,
  96 MiB) *(field, E60)*. Tile widths whose bytes are not a multiple of 128 (72 or 96 bf16 columns) put block edges
  mid-line: prefer 64, 128 or 256 columns, or a line-aligned block plus a separate leftover strip. A sliced or offset
  C view is not line-aligned. The 3–5% costs at 2–16 MiB and at m=512 can differ by GPU; the costs from 12% up are
  the ones to build on.
- **Pairing cuts requests only on 16-wide fragments, and saves instructions on both.** A 16-wide fragment's scalar
  store makes 32 B runs and pairing makes them 64 B; a 32-wide fragment's scalar store already makes 64 B runs, so
  there pairing only halves the store instructions. On the store-only kernel, scalar stores took 11–35% longer than
  paired ones on 16-lane runs with 16–512 MiB of C, and on 32-lane runs 34% longer at 16 MiB, 18% at 64 MiB and 4.0%
  at 512 MiB; at 2 MiB neither pairing showed a difference *(field, E58)*. Pair 32-wide fragments too when C is
  16–64 MiB; at 512 MiB the 4.0% is small enough to differ by GPU, so time it there.

## 2. Decide whether the store matters before changing it

Run three ablations of the epilogue:
1. **Delete the whole store.** This gives the total cost.
2. **Same bytes, fewer segments.** This measures the request cost.
3. **Same segments, fewer VALU instructions.** This measures the issue cost.

To delete the store without deleting the work, feed its data to an empty inline asm with side effects, so the MFMAs
and conversions stay; fill C with NaN before the call and check it stays NaN. On a bf16 GEMM (N=2048, K=2048, 4 B
paired stores), (1) took 5.1%, 7.0% and 8.3% off the kernel time at m=512, 2048 and 4096, while (3), the same stores
of constant zero with no conversion or packing, showed no difference at any of them *(field, E62)*: there the store
costs its bytes, not its VALU. Every ablation arm must write the same `M×N×2`
bytes to the same rows.

On four bf16 GEMMs, deleting only the final global C store (LDS staging kept) took this share off the kernel
time *(field, E61)*:

| N, K | m=256 | m=512 | m=1024 | m=2048 | m=4096 |
|---|---|---|---|---|---|
| 2048, 2048 | 4.7% | 5.1% | | 7.0% | 8.3% |
| 3584, 512 | no difference | | 15.9% | 11.0% | 10.1% |
| 6144, 1536 | 4.1% | | | | 7.4% |
| 7168, 512 | 8.9% | 10.6% | 14.4% | | 11.4% |

Read it as the most store work can return there, not as a gain to expect. The share grows as the K steps per tile
fall: with 8 K steps (K=512) it was 10–16% from m=512 to 4096, with 24–32 (K 1536–2048) 7.0–8.3% at m ≥ 2048. At
m=256 it differs by kernel, from no difference at N=3584, K=512 to 8.9% at N=7168, K=512; at m=256 the 2–5% shares
can differ by GPU. On a bf16 GEMM with N=3072 and one workgroup per CU, dropping every C store took 8.7%, 12.8% and
7.5% off at K=1024 (m=512, 4096, 16384), and only 2.8%, 4.2% and 3.2% at K=4096, shares small enough to differ by
GPU *(field, E63)*. At m ≤ 512, or at a shape not listed, measure the deletion on your own kernel before working
on the epilogue.

## 3. Store classes, from free to expensive

FlyDSL's guide describes the two ends (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §7)): a **direct store** from the MFMA
layout, and **CShuffle**, which writes the accumulators to LDS row-major, re-reads them as `(MLane=8,
NLane=32)` after a barrier and stores 4-element vectors, for `tile_n ≥ 128`. Turbo keeps one store class per technique
between those two ends (GH:778-1525). Start from the cheapest class that reaches the 64 B floor, then race it against
CShuffle (below).

| Class | How a lane gets adjacent columns | Cost | Where |
|---|---|---|---|
| Scalar | none: `buffer_store_short` per value, column step in the immediate | baseline, 32 B requests | FlyDSL PS direct store; Turbo `StoreCPerTensor`, GH:778 |
| **Row-permuted feed** | permute the **global rows the B fill fetches** so a lane's two n-fragments become adjacent output columns | **zero instructions**: only the prologue's per-lane global offsets change | `StoreCPerTensorPairCol`, GH:1061; `compute_global_swizzle_pair`, GH:256 |
| DPP pair | `v_cvt_pk_bf16_f32` + one `quad_perm` DPP swap + `v_perm_b32` | 1 cvt + 1 DPP + 1 perm per pair | `StoreCPerTensorPairN`, GH:1113 |
| Row merge | one `v_permlane16_swap_b32` per packed fragment pair moves the second fragment into the other 32-lane half, so one store covers a whole 64 B row run | 1 permlane per pair | `StoreCPerTensorRowN`, GH:1004 |
| Quad/fold | the row permutation folds 4 or 8 columns into one lane: one `dwordx2`/`dwordx4` | offsets only | `StoreCPerTensorQuadN`, GH:1251 |
| Line via LDS | transpose through LDS with `ds_read_b64_tr_b16` into a whole 128 B line per fragment row; scratch borrowed from an operand buffer | LDS traffic + fence | `StoreCPerTensorLineN`, GH:1180 |
| CShuffle | LDS staging, then vector stores | LDS + barriers (Turbo: per-wave LDS and `lgkmcnt` waits, no barrier) | FlyDSL A16 `write_cshuffle_vec_to_global` (A16:331); Turbo `StoreCPerTensorCShuffle`, GH:1335 |
| Transposed accumulator | swap the MFMA operands so the accumulator holds Cᵀ; two `permlane16_swap`s give 8 contiguous columns, one `dwordx4` | 2 permlanes per 8 columns | FP4 `store_tacc_wide`, FP4:513 |

How to choose:
- **First, see whether the reorder can be an address change.** When the output column is the B operand's
  slow axis (NT: output column = B row), permute B's rows in the G2S fill: within each `2W`-row block, LDS row
  `W·t + m` takes global row `2·m + t` (GH:266; a perfect shuffle, not an involution, so the inverse map gives a
  different layout). The fill already takes arbitrary per-lane global offsets,
  and the LDS swizzle key still follows the LDS row, so the reader does not change. A lane's two n-fragments then
  hold adjacent columns and C goes out as dwords instead of shorts, with no added instruction. On a bf16 GEMM
  (N=2048, K=2048, 32 K steps per tile), against the same kernel storing 2 B per value from an in-order fill, it took
  2.0% off at m=2048 (128×128 tiles, 8 MiB of C) and 2.9% at m=4096 (256×128, 16 MiB), gains small enough to differ
  by GPU, and showed no difference at m=512 and 1024 (2–4 MiB) *(field, E64)*. On a bf16 GEMM with N=7168, K=512
  (8 K steps per tile), where the permuted fill turns two 8 B fragment stores into one 16 B store, the in-order fill
  took 5.6% longer at m=64 (32×64 tiles, 0.9 MiB of C) and 17% at m=128 (64×64, 1.8 MiB), and showed no difference
  at m=16 (16×64) *(field, E89)*. The bytes of C do not set the gain alone: the fewer K steps per tile, the larger
  the store's share and the gain. It is a gain over narrower register stores; against an LDS-staged store, race the
  two.
- **When the output column is the operand's fast axis (NN/TN), use the row merge.** The transpose read's addresses
  move columns only in whole 4-element (`tr_b16`) or 8-byte (`tr_b8`) pieces (`../attention/lds.md` §3), and a 16 B
  fill chunk holds 16 whole columns, so neither can interleave single columns. One `permlane16_swap` per fragment pair
  and one 16 B store took 3.6% off an 8 B per-fragment register store at m=256 (a gain small enough to differ by GPU),
  6.4% at m=893, 11% at m=2732 and 22% at m=16384 on a bf16 NT GEMM (N=7168, K=1536, 128×128 to 256×256 tiles) whose
  epilogue was rebuilt as a row merge *(field, E65)*. Swapping packed bf16 dwords (16 swaps per wave at m=893) or f32
  values (32) showed no difference at any m *(field, E65)*: the store width decides, not the swap count. The packed
  form got 12 `s_nop` against 4, because the compiler waits after the `v_cvt_pk_bf16_f32` that writes the swap's
  operand. The row merge is the register store to start from there, not the end of the race: on the same GEMM
  CShuffle beat it from m=2732 (next bullet). Race the two.
- *(field, E65)* An LDS round trip for a wider store is not a loss by itself; what it races decides. On that GEMM
  CShuffle took 3.9% off the 8 B per-fragment register store at m=256 (small enough to differ by GPU), 8.4% at m=893,
  16% at m=2732 and 27% at m=16384, and took 5.2% (m=2732) and 6.1% (m=16384) off the packed row merge, 2.1% at m=893
  (small enough to differ by GPU), with no difference at m=256. A register store that a free address permutation
  already makes contiguous is a different contest: on bf16 GEMMs with K=512, a direct store fed by row-permuted B rows
  showed no difference from LDS staging at N=7168 (m=1024 and 4096) and N=3584 (m=256, and m=1024 with the §4 overlap)
  *(field, E90)*. Race the two on your kernel, and check first that the tile's C fits in LDS: at N=7168, K=512 the m ≤
  2048 tile of that kernel would need 180224 B against the 163840 B of a CU, so it can only store direct.
- CShuffle is not only for `tile_n ≥ 128`: race it against the direct store at every tile width, and say which direct
  store you raced. On the bf16 GEMM N=7168, K=1536, storing each 4-column fragment as 8 B from registers took longer
  than CShuffle on every tile at least 64 wide: 2.1% at m=128 (64×64) and 2.9% at m=256 (128×128), gaps small enough
  to differ by GPU, 9.1% at m=893 (128×128), 20% at m=2732 (160×256) and 37% at m=16384 (256×256); on 32-column tiles
  (16×32 at m=8, 64×32 at m=64) the two showed no difference *(field, E66)*. At K=768 on 256×256 persistent tiles, the
  8 B direct store took 19% longer than per-wave LDS staging at m=6144, 20% at m=9397 and 67% at m=16384
  *(field, E67)*. The gap grows with the bytes of C; measure at the largest m you serve.
- **Feeding CShuffle, swap the MFMA operands:** with B first in the 16×16 MFMA of an NT GEMM a lane holds 4 adjacent
  columns, so each fragment is one 8 B LDS write (64 `ds_write_b16` → 8 `ds_write2_b64` per wave), no cross-lane op.
  On the bf16 GEMM N=7168, K=1536 the natural order showed no difference at m 8–2732 and took 2.0% longer at
  m=16384, a gap small enough to differ by GPU *(field, E68)*. The swap costs no instruction, so take it for the
  LDS writes it saves, not for a time gain.

**Instruction-level rules for cross-lane stores**
- A `permlane16_swap` / `permlane32_swap` needs its wait states before it, not after. A VALU write to its VDST
  needs 2 before the swap (CDNA4 ISA Table 11, `../hardware/gfx950/cdna4/ch04_program_flow_control.md`); on MI355X
  a write to its SRC0, which the table does not list, needs them too. With no wait between a `v_cvt_pk_bf16_f32` and
  an asm `v_permlane16_swap_b32`, 19% of the words were wrong whether the cvt wrote SRC0 or VDST, at 1 and 8
  workgroups per CU; with 2 wait states none were, and a `v_mov_b32` read the swap's results with none
  *(field, E69)*. So FP4:500-502's `v_cvt_pk_bf16_f32` → asm swap → `buffer_store` needs an `s_nop 1` before the
  swap. Only `permlane16_swap` was tested.
- Use the `llvm.amdgcn.permlane16.swap` / `permlane32.swap` intrinsics, not inline asm, whatever consumes the
  result: the hazard recognizer cannot see asm. In compiled HIP it put one `s_nop` before an intrinsic swap and none
  before an asm swap, whichever operand the cvt wrote *(field, E69)*; the asm swaps came out right only because the
  scheduler happened to leave another instruction between the cvt and the swap.
- With intrinsic swaps the compiler places the wait states itself, and the issue order does not reduce them: issuing
  all swaps before all stores raised the `s_nop` count from 12 to 19 (m=893), 51 to 57 (m=2732) and 16 to 21
  (m=16384) on the bf16 GEMM N=7168, K=1536, and left it unchanged in HIP *(field, E70)*. What removes them is
  dropping a hard-coded `s_nop 1` for the intrinsic (8 → 1 in HIP). The two-phase order showed no difference in time
  at m=893, 2732 or 16384 *(field, E70)*: judge it by time, not by the `s_nop` count.
- **Never store the high half of an f32 accumulator as bf16.** That is truncation, not round-to-nearest-even.
  - It cost 5.96–6.03 dB of SNR against round-to-nearest-even on bf16 GEMM outputs from f32 accumulators, K 128–7168,
    normal and positive uniform inputs (6.02 dB in theory) *(field, E71)*.
  - Convert with `v_cvt_pk_bf16_f32`, and store the pair's high half with `buffer_store_short_d16_hi` where the
    toolchain can emit it; otherwise it costs one `v_lshrrev_b32`.
- On gfx950, a multi-dword VGPR tuple (MUBUF loads and stores x2–x4, global stores, `ds_write_b64`) must start at an
  even VGPR: the assembler rejects `v[1:2]` *(field, E72)*. In inline asm, let the compiler allocate tuples instead
  of naming odd registers.

In FlyDSL: `../flydsl/gemm.md` § epilogue §3.

## 4. Overlap the store with the last MFMAs

At one wave per SIMD nothing overlaps the epilogue unless you put it inside MFMA shadows.
- **8-wave.** Store quadrants c00/c01 between the c10/c11 MFMAs of the last iteration (FP8:383-400).
  MXFP8 laps two quadrants into the last K iteration. "Past 2 the store temporaries outlive an MFMA pair
  and VGPRs spill" (`_MX_EPI_LAP`, MX8:91-93).
- **Last K slice, one row group at a time.** Multiply the last K slice one 16-row group at a time and store each
  group, staged through the LDS stage the slice freed, under the next group's MFMAs. The gain is bounded by one K
  block's MFMA time and by the store's cost, so measure both before building it: the store's cost with a no-store
  control (the store compiled behind a branch never taken), one K block's time as the no-store time divided by the
  K blocks (K/64). On bf16 GEMMs with 8-wave 128–256 × 224 tiles the store cost 25–29% of the kernel at K=512
  (N 3584–7168, m 2048–4096) and 8.8% at K=2048 (N=3584, m=4096); the overlap recovered 22–32% of it, 58–98% of one
  K block's time *(field, E73)*.
- On those tiles the overlap, with double-buffered staging, took 5.5% off at N=3584, K=512, m=2048, 7.9% at m=4096,
  8.5% at N=7168, K=512, m=4096 and 2.8% at N=3584, K=2048, m=4096 (a gain small enough to differ by GPU), against
  the same loop storing after the last MFMA, where the tiles make 256–512 workgroups for 256 CUs *(field, E73)*.
  With fewer workgroups than CUs at m=1024 (128 of 128×224, or 224 of a 128×128 4-wave tile) it showed no
  difference, and single- against double-buffered staging showed no difference at m=2048 *(field, E73)*. The gain in
  percent falls as K grows, because one K block is a smaller share of the kernel; race it per m bucket.
- **Keeping the store out of a phase with G2S is the default; race the other placement.** gfx950 has one in-order
  `vmcnt` for loads and stores (CDNA4 ISA), so a store in flight delays every later `vmcnt` wait for operand loads
  unless the counts account for it. FP4 (Primus-Turbo) therefore puts its fused C store in a peeled tail phase
  that issues no fills, and paces it at `_CRATE` lines per MFMA (FP4:776, 1095-1233, 1745). Spent accumulators can
  be recycled as pack registers when the caller never reads them (`acc_dead`, FP4:679).
  - Where in the next loop the store goes decides more than whether it moves. On a persistent bf16 GEMM (N=28672,
    K=512, 256×256 head tiles, 8 waves: 896–7168 tiles for 256 CUs at m 2048–16384), the last of four LDS-staged C
    passes was left in the wave's LDS slice and stored inside the next tile's K loop, with the `vmcnt` counts
    corrected. Issued after the fourth K block it took 5.6% off at m=6144 and 3.4% at m=8192, took 2.0% longer at
    m=4096, and showed no difference at m 2048, 3072 and 16384; the 2–4% gaps can differ by GPU. Issued after the
    first K block it showed no difference at m 2048–4096, 8192 and 16384, and at m=6144 the two arms were within the
    run-to-run spread *(field, E79)*. The gain follows no simple count of tiles per workgroup here: keep the store
    after the tile's own loop, and race a deferred last pass, issued mid-loop with exact `vmcnt` counts, at each m
    bucket where the store is a large share of the tile. Carry the deferred pass staged in LDS (14 more VGPRs, no
    spills on this tile); carried in registers it spilled.
- The trailing `s_nop` pad after asm MFMAs costs no measurable time: removing it from a bf16 GEMM with 16 asm-MFMA
  fragments a wave (N=3648, K=7168, m=16384, 256×320 tiles) changed no output bit in 15 calls and showed no
  difference in time *(field, E91)*. Keep it; removing it buys nothing.

## 5. Cache policy on the store

- **C is write-once: race `sc1` (aux=16) and `nt` (aux=2) against the default per M bucket.** Turbo stores it `nt` so
  it does not evict the A/B band the L2 tile order keeps (FP8:72-73). On a bf16 GEMM with N=1536, K=128, `sc1` beat
  the default by 2.4% at m=16, 7.9% at m=893 and 15.8% at m=16384, and beat `nt` by 2.4%, 6.2% and 42.7%; the m=16
  gains are small enough to differ by GPU *(field, E21)*. On a bf16 GEMM with N=3072, K=512, `sc1` beat the default by
  3.6% at m=35107 and 3.0% at m=342073 and `nt` beat it by 2.5% and 3.2%, gains small enough to differ by GPU, and
  `sc1` against `nt` showed no difference at either m *(field, E22)*. The winner changes with M inside one kernel (the
  sign of `nt` below), so race the policy per M bucket on your own build, and again after the loop changes. Leave
  `sc0` (aux=1) out of the race: it showed no difference from the default wherever it was timed (bf16 GEMMs N=2048,
  K=2048, m 256–4096, and N=6144, K=1536, m 256–1024, where it lost to `sc1` by as much as the default did)
  *(field, E82, E86, E87)*.
  - M 2–64, N=7168, K=512 (a decode kernel with 16 B C stores, about 4.4 µs): `sc1` took 2.4% off the default at
    m=2, 3.7% at m=16 and 5.0% at m=64, and as much off `nt` *(field, E80)*; below m=64 the gain is small enough to
    differ by GPU.
  - M 1–128, N=28672, K=512 (a decode kernel, 16×64 to 64×128 tiles below m=128, 128×128 at m=128): the sign
    follows the tile of the m bucket. `sc1` took 3.4% longer than the default at m=32, the two showed no difference
    at m=1 and 64 and were within the run-to-run spread at m=8, and `sc1` took 5.9% off at m=128; `nt` took 2.4%
    longer than the default at m=32, showed no difference at m 1–8 and 64, and took 5.3% off at m=128
    *(field, E81)*. The 2–4% losses at m=32 can differ by GPU; the m=128 gains are the ones to act on.
  - M 256–1024, N=6144, K=1536: `sc1` took 2.4% off both `sc0` and the default at m=256, and 3.7% off both at
    m=1024, gains small enough to differ by GPU; against `nt` it showed no difference at either m *(field, E82)*.
  - M 256–4096, N=7168, K=512: `sc1` took 5.2% off the default at m=256, 9.2% at m=1024 and 5.1% at m=2048, and
    showed no difference from it at m=4096; against `nt` it took 2.8%, 2.4% and 4.4% off at m=256, 2048 and 4096,
    gaps small enough to differ by GPU, and showed no difference at m=1024 *(field, E83)*. Drop the default up to
    m=2048; race `nt` against `sc1` per bucket.
  - M 512–4096, N=28672, K=512 (persistent, 256×256 head tiles, a head and a tail store, the tail kept `nt`): head
    `nt` took 2.0% longer than head `sc1` at m=1024, a gap small enough to differ by GPU, and showed no difference
    at m=512, 2048 and 4096; the default head store took 6.7%, 4.3% and 8.9% longer than `sc1` at m=512, 2048 and
    4096 and showed no difference at m=1024 *(field, E84)*. Keep the head store off the default; between `nt` and
    `sc1` the round count a workgroup runs does not pick, so race them.
  - M 1024–4096, N=2048, K=2048 (4 B per lane column-pair stores, C 4–16 MiB): no policy beat the default. `nt`
    and `sc0` showed no difference from it at any m; `sc1` took 2.9% longer at m=2048, a gap small enough to differ
    by GPU, and showed no difference at m=1024 and 4096 *(field, E86)*.
  - N=3584, K=512: `sc1` took 6.4% off the default at m=256 (64×64 tiles), 9.9% at m=1024 (128×128,
    register-direct store) and 11.0% at m=2048 (128×224, LDS-staged), and 6.0%, 3.2% and 2.5% off `nt`, the last
    two small enough to differ by GPU *(field, E85)*. A change of store structure is a new race.
  - Narrow N (N=256, K=6144, 96 K steps of 64; m 256–1024): no policy beat the default. On the direct C store at m=256
    `sc1` took 3.0% and `nt` 3.7% longer than the default, gaps small enough to differ by GPU; on the split-K
    last-arrival store at m=512 and 1024 neither differed from it *(field, E77)*. A few KiB of C per tile behind a
    long K loop left the policy nothing to win at N=256. N 64–128 were not raced: race the policy there.
- **On one GEMM no policy beat the default on sub-line stores of 2–4 B per lane; start there and race it on
  yours.** On a bf16 GEMM (N=2048, K=2048, m=256, K split over
  4 waves, 1 MiB of C stored 2 B per lane) `sc1` took 4.0% longer than the default, a gap small enough to differ by
  GPU, and `nt` and `sc0` showed no difference *(field, E87)*. At 4 B per lane on the same GEMM no policy beat the
  default at m 1024–4096 *(field, E86)*. Other N and K were not timed. An unverified record of a HIP store
  microbenchmark has `nt` at 4 B per lane from 38% faster to 30% slower (§ Unverified records, §5): at 4 B per
  lane race `nt` against the default on your kernel.
- **`sc1` on whole-line C stores is a candidate to race, not one to avoid.** It beat the default at every m of both
  GEMMs above: by 2.4–15.8% at N=1536, K=128 (m 16–16384) and by 3.0–3.6% at N=3072, K=512 (m 35107–342073); the gains
  under 5% can differ by GPU *(field, E21, E22)*. Turbo uses system scope `sc0|sc1|nt` (aux=19; agent scope is `sc1`
  alone) only for a beta=1 burst from one tile per workgroup that is too large for L2, switching at 26 MiB of C
  (`_cstore_aux`, FP8:74-77, 1885); its comment places that about where the burst stops fitting in L2 beside the
  operand band.
- **The sign of `nt` is shape-dependent, so race it.** On the N=1536, K=128 GEMM, `nt` against the default showed no
  difference at m=16 and 893 and was 23% slower at m=16384 *(field, E21)*; on the N=3072, K=512 GEMM it was 2.5% and
  3.2% faster at m=35107 and 342073, gains small enough to differ by GPU *(field, E22)*. Turbo's MXFP8 GEMM races it
  at a 1% margin instead of pinning it (MX8:968-974).
- **Do not mark a quantization kernel's data store `nt` without racing it.** On a HIP MXFP8 per-group quantization
  (hidden 7168, 256–65536 tokens, 56 KiB to 14 MiB of scales), `nt` on the 1 B E8M0 scale store showed no
  difference at any token count; `nt` on the 16 B FP8 data store took 13.6% longer at 16384 tokens, 2.0% at 1792 and
  3.6% at 65536 (gaps small enough to differ by GPU), and showed no difference at 256 *(field, E88)*. `nt` was never
  faster on either store.
- **Do not cache split-K partials (aux 0) when one tile's splits can run on different XCDs and fold in the same
  kernel:** the folding workgroup reads stale partials. On a bf16 GEMM (N=144, K=7168, 2–3 splits folded by the
  last-arriving workgroup) aux-0 partials gave wrong output at every m from 40 to 112, SNR 3.7–10.8 dB in every run on
  both GPUs *(field, E78)*. Store them with `sc1` (aux=16) or `sc0|sc1` (aux=17), which showed no difference there.
  On that GEMM adding `nt` lost: aux 18 (`sc1|nt`) took 5.4–7.9% longer than aux 17 at m 40–112 *(field, E78)*.
  This is the spread placement only. With every split of a tile on one XCD the partials can stay XCD-local, and
  on another kernel that pair was ahead by up to 25% at m ≤ 64 (`small_m.md` §4, Where the fold runs). Race the
  placement together with the scope, not the scope on one placement.

In FlyDSL: `../flydsl/gemm.md` § epilogue §5.

## 6. Bounds without per-column masks

- Rebase the C descriptor per row band in i64 and pin base and `num_records` with `readfirstlane`
  (`make_row_band_resource`, GH:2010). A wide store has no per-column mask, so a whole column span is
  dropped by giving its band 0 records. The row-merge and whole-line classes, whose runs span two fragments or a
  whole line, require `N % tile_n == 0` (`col_safe`, GH:1012, GH:1189); the quad/fold and row-permuted pair classes
  mask each run or pair instead (GH:1312, GH:1086).
- When a store is bounded by selecting an out-of-range byte offset (one `v_cndmask` per offset), apply that select
  to the part of the offset that does not depend on the sub-tile, then add the sub-tile row delta. Selecting per
  sub-tile repeats it: on a bf16 GEMM (N=7168, K=512, N passed at run time) `v_cndmask_b32` went from 1 to 8 at
  8 sub-tiles (m=128) and from 1 to 4 at 4 (m=64), and the hoisted form had up to 38 fewer instructions; kernel time
  showed no difference at m 21–128 *(field, E74)*. Take it because it is free and keeps a heavy fused epilogue's VALU
  down. A literal N lets the compiler fold the `col < N` select away whenever the grid proves it (more than one M
  block), so count the selects in the ISA of the build you ship.
- One descriptor per tensor per tile is enough when sub-tiles differ only by a compile-time row offset.
  Carry the row delta in the offset instead of building a descriptor per sub-tile.

In FlyDSL: `../flydsl/gemm.md` § epilogue §6.

## 7. beta = 1 (accumulate into C)

- Pipeline the read-back: load quadrant i+1 of C while quadrant i's store is in flight (`_store_quadrants`, GH:1528).
  Add in f32 so the result is rounded once.
- **Compile and race against a scratch output.** If building the kernel also runs it, a beta=1 build against the
  caller's C accumulates into it twice. Turbo races at beta=0 and rebuilds the winning configuration with the
  accumulate epilogue (FP8:3008-3027).
- A persistent kernel that repeats its last tile for leftover workgroup ids is fine for overwrite stores
  but double-accumulates at beta=1. Turbo forces one tile per workgroup there.

In FlyDSL: `../flydsl/gemm.md` § epilogue §7.

## 8. Fused epilogues (activation, GLU, quantization)

- **Price the fusion before tuning inside it.**
  - **Tax** = fused kernel minus the same-shape bare GEMM, from one kernel trace. The two kernels often
    share a symbol name; group them by `vgpr_count`, `lds_size` and grid.
  - Then compare the tax with the unfused chain.
  - The tax is not a fixed fraction of the pass it replaces. On a bf16 GEMM (N=3072, K=1024, one workgroup per CU)
    with a SiLU epilogue, tax over a standalone SiLU pass was 0.26 at m=512 (64×96 tiles), 0.49 at m=2048
    (128×192) and 1.07 at m=16384 (256×256, 768 tiles: 3 per CU), and varied from run to run at m=8192 (256×192);
    the unfused chain took 42%, 23% and 15% longer at m=512, 2048 and 8192, and at m=16384 the fused kernel took
    3.6% longer, a gap small enough to differ by GPU *(field, E75)*. The
    epilogue runs at the GEMM's occupancy with no other workgroup to hide it, so time fused, bare and bare + pass
    at each new shape before committing.
- **A static VALU instruction count is not a bottleneck diagnosis.** Use it to confirm a mechanism landed, and test
  causality by changing the instructions and timing the kernel. In the K loop of a bf16 GEMM at one workgroup per CU
  (N=3072, K=1024, m 512–16384), 2 dependent FMAs per K step (about 0.9% more static instructions) showed no
  difference at any m, while 8 (about 3.4%) took 4.9% longer at m=512 and 2.2% at m=2048 (a gap small enough to
  differ by GPU), and showed no difference at m=8192 and 16384 *(field, E29)*.
- **Measure how much VALU the main loop hides before moving work into it.** Insert N dependent FMAs per K step with
  a side-effect sink and time N = 0, 8, 16 and 32 at your tile and m. On that GEMM (16 K steps per tile; 64×96 tiles
  at m=512, 128×192 at m=2048, 256×192 at m=8192, 256×256 at m=16384: 256, 256, 512 and 768 workgroups for 256 CUs)
  little was hidden: 8 / 16 / 32 FMAs per K step took 4.9 / 8.9 / 18.8% longer at m=512 and 2.2 / 3.9 / 5.6% at
  m=2048; at m=8192 8 showed no difference and 16 / 32 took 2.4 / 2.9% longer, and at m=16384 8 and 16 showed no
  difference and 32 took 3.6% longer *(field, E30)*; costs under 5% can differ by GPU. FMAs 3–8 cost
  5.1–7.5 cycles each at m 512–8192 (at the 2.4 GHz peak clock), and the cost per FMA did not grow with N (FMAs
  17–32: 0.9–6.4 cycles). Compiler-placed FMAs cost the same or less (32 per K step: 14.4 / 4.0 / 2.5 / 2.7% at
  m 512 / 2048 / 8192 / 16384), so an inline-asm fence is not what makes them cost *(field, E30)*. The share is
  largest on the shortest kernel, so measure at the smallest tile you ship.
- **Two co-resident workgroups (occupancy 2) need `LDS ≤ 80 KiB` per workgroup and
  `arch + AGPR ≤ 256` registers per wave, for 4-wave workgroups.** 512 four-wave workgroups with 80 KiB of LDS, or
  with 128 + 128, 256 + 0 or 64 + 192 arch + AGPR registers, ran in the time of 256; with 81 or 96 KiB, or 136 + 128
  or 64 + 200 registers, they took 1.94–1.95× as long *(field, E76)*. Check both before planning to hide the
  epilogue behind a second workgroup.
- **Make fused operands meet in one lane.** For GLU (B = gate‖up, `[2I, K]`), point the second B pool at the
  *up* band, `I` weight rows further in, instead of at the next columns. `gate[m, j]` and `up[m, j]` then land
  in the same lane at the same fragment index, and the epilogue pairs them without a shuffle (FP4:2281-2283,
  `gemm_mxfp4_glu_quant_flydsl_kernel`).
- Turbo's fused GLU/dGLU + MXFP4 quantization epilogues are bit-exact against the standalone quantizer
  (`primus_turbo/flydsl/utils/gemm_epilogue_helper.py`).

## Related
`mainloop.md` (peeled phases, register plan) · `datapath.md` (row-permuted
fills, i64 descriptors) · `schedule_and_locality.md` (L2 order the `nt` policy protects) ·
`autotune.md` (racing the store policy) · `correctness.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository, and no test case covers them; do not
act on them without measuring.

- §1. **At the power cap, an in-process wall probe saw a deleted store on one kernel and not on another.** *(field, E6)*
  Deleting a grouped fp8 GEMM's whole epilogue moved the probe by 0 ± 1 pp; *(field, E49)* on a bf16 Triton GEMM at the
  same 1400 W cap, deleting the C store read 6.6–22.7% faster with the clock 9% lower at K = 1024, so the saving was
  wall time, not clock. Price store changes with `TCP_TCC_WRITE_REQ` (the mechanism) plus paired timings and the
  real benchmark (the size).
- §2. Only (1) moving means the store is byte- or bandwidth-bound, and width or reorder work will not help.
  *(field, E7)* In one grouped MXFP4 NT GEMM the time changes were (1) −17.7% to −20.3%, (2) +0.8%, (3) −0.5%,
  so its store was byte-bound. *(field, E7)* A probe that collapsed four rows into one segment also cut the written
  bytes about 6×, and read as a false request win.
- §2. *(field, E8, E9)* The "best" epilogue does not carry over between shape families. A permlane wide store was
  optimal on dense 8192²×4096 (16 KB rows, `N % 256 == 0`). The same store was 0.7–4.1% slower on a grouped MXFP4
  NT GEMM with 5888 B output rows.
- §4. **Whole loop.** Stop the asm loop one phase early and hand the last phase's MFMAs back as SSA values
  (`mainloop.md` §3). Issue them row-tile by row-tile and put each row-tile's store after the
  *next* row-tile's MFMAs. *(field, E20)* Distance 1 was best on a grouped GEMM; 2 and 4 were worse.
  - The hazard recognizer cannot see asm MFMAs. Put a `sched_barrier(0)` before each store group and
    trailing `s_nop`s after the last row-tile. Otherwise a VALU can read a stale accumulator: *(field, E57)* on a
    grouped fp8 weight-gradient kernel only the last-closed row-tiles were wrong. *(field, E53)* A minimal HIP
    kernel read no stale value with one wait state before such a read, so a passing test does not show the padding
    can go.
- §5. *(field, E54)* In a HIP C-store microbenchmark (one 64×64 bf16 tile per workgroup, C 64 or 512 MiB), `nt`
  cost 42–187% at 2 B per lane, `sc0` stayed within ±1.4% at every width, and at 4 B per lane `nt` ranged from 38%
  faster to 30% slower. *(field, E32)* On a dense MXFP4 NT GEMM, on the 10 shapes whose A and B fitted the LLC and C
  did not, the default policy and `sc0` both lost to `nt` on every shape, by up to 6.4%. *(field, E34)* On another
  dense MXFP4 GEMM, whose A and B also fit the LLC and C did not (estimated from the shapes), all eight
  `sc0`/`nt`/`sc1` combinations of its folded C stores read within 0.56% and 0.64% on two training shapes, inside the
  2.0% spread of the default's own two reads: fitting A and B in the LLC does not by itself predict that `nt` pays.
- §5. *(field, E24)* A non-temporal hint on byte-granular E8M0 scale stores cost 15–40% in MXFP8 cast kernels.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The Kimi-K3 tuning runs installed `flydsl==0.3.2`. The month is the run's where the record dates it; where it
does not, the line says which date it is. "Turbo" is Primus-Turbo.

- E6 [2026-09, gfx950, FlyDSL 0.2.2, N=?, same-process wall probe with drop and alias arms; benchmark against a same-night baseline; the board at its 1400 W cap, full-load sclk 1723–1743 MHz, the arms' clocks not read] deleting the whole epilogue moved wall by 0% ± 1 pp on four cells (bal/B8 +1.53%, B24 −0.36%, B32 +0.36%); the same step's row-merge store change (`TCP_TCC_WRITE_REQ` 57600 → 29440, −48.89%, on the cells it reached) read +0.7–0.8 pp (gate_up dgrad, balanced) and +0.2–0.3 pp (unbalanced) and about +0.1% on the eight-cell geomean, below the benchmark's 0.35–0.8% resolution (gpt-oss-20b grouped fp8 tensorwise GEMM, non-persistent)
- E7 [2026-08, gfx950, FlyDSL ?, N=?, per-tile time from a 6-point K-sweep fit t_tile = F + n·P and the probe's TF/s at K=2944, all arms in one run] deleting the C store: F 7.943 → 2.598 µs, 4.87 µs = 20.3% of the tile (probe 3721.7 → 4672.2 TF/s); same bytes and rows with write segments 4 → 1: +0.8%; 254 `v_accvgpr_read` + 254 `cvt_pk` removed with all 256 stores kept: −0.5%; a segment probe that folded four rows into one read −2.58 µs but wrote ~6× fewer bytes; a later step's counter run deleting the whole store read 579.2 → 476.5 µs (−17.7%) (gpt-oss MXFP4 grouped GEMM, NT forward, G=32)
- E8 [2026-07, gfx950, FlyDSL ?, N=?, time FlyDSL ÷ AITER, lower is faster] at 8192²×4096 the permlane16_swap + dwordx4 store (TACCW) read 0.998 against 1.039 for the default store (Turbo MXFP4 4-wave dense GEMM, 16 KB output rows; unverified, first recorded 2026-07-05)
- E9 [2026-08, gfx950, FlyDSL ?, N=?, ruler not stated (the tuning run scores gm_ratio against the MXFP8 grouped GEMM)] the TACCW wide store was slower by 1.34% (fwd down), 0.70% (fwd gate_up) and 1.07% (dgrad gate_up); in the next tuning run on the same kernel the tree's `store_tacc_wide` read +4.1% slower in the NT probe of E7, +3.5% with its software pipeline cut to depth 4 (gpt-oss MXFP4 grouped GEMM, NT, G=32, M=131072, N=2944/5760, 5888 B output rows)
- E20 [2026-08, gfx950, FlyDSL ?, N=?, drift-immune same-process probe; bench.sh with 3 + 3 alternating reps; store cost from a no-store control with the cache off] the last K-block peeled out of the whole-loop asm, each row-tile's store after the next row-tile's MFMAs: distance 1 down +1.03 / +1.12 / +0.92%, gate_up +0.95 / +0.72%; distance 2 +0.07 / +0.75 / +0.92%; distance 4 +0.62%; bench best +0.90%, median +0.95%; the store cost 8.31% (gate_up) and 10.16% (down) of the kernel at the deployed shape (gpt-oss-20b grouped fp8 tensorwise weight-gradient GEMM, G=32, per-expert M=4096, 32 K-blocks per tile)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; default over `sc1`, `nt` over `sc1`, `nt` over default: m=16 1.0241 / 1.0242 / 1.0001, m=893 1.0785 / 1.0615 / 0.9842, m=16384 1.1583 / 1.4274 / 1.2323 (bf16 GEMM N=1536, K=128) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_1.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; default over `nt`, default over `sc1`, `sc1` over `nt`: m=35107 1.0249 / 1.0358 / 0.9894, m=342073 1.0316 / 1.0300 / 1.0016 (bf16 GEMM N=3072, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_1.py
- E24 [2026-09, gfx950, FlyDSL ?, N=?, ruler not stated; the month is the commit's] a non-temporal hint on the byte-granular E8M0 scale stores cost −15 … −40% across the thirteen production casts (Turbo MXFP8 dual-cast quantization kernels, `mxfp8_quant_flydsl.py`; Primus-Turbo d522ee0a (Primus-Turbo#505))
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 2 / 8 dependent FMAs per K step in the K loop (side-effect asm) over none: m=512 1.0061 / 1.0489, m=2048 1.0050 / 1.0221, m=8192 1.0037 / 1.0127, m=16384 1.0036 / 1.0098; 2 per K step about 0.9% and 8 about 3.4% more static instructions (bf16 GEMM N=3072, K=1024, one workgroup per CU, 256 / 256 / 512 / 768 tiles) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_1.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 8 / 16 / 32 dependent FMAs per K step over none: m=512 1.0489 / 1.0886 / 1.1877, m=2048 1.0221 / 1.0393 / 1.0557, m=8192 1.0127 / 1.0240 / 1.0290, m=16384 1.0098 / 1.0193 / 1.0356; compiler-placed 8 / 32: 1.0369 / 1.1440, 1.0149 / 1.0402, 1.0122 / 1.0254, 1.0085 / 1.0268; cycles per added FMA at 2.4 GHz, FMAs 3–8: 7.474 / 5.628 / 5.124 (m=512 / 2048 / 8192), FMAs 17–32: 6.372 / 1.894 / 0.914 / 4.112 (bf16 GEMM N=3072, K=1024, one workgroup per CU, tiles 64×96 / 128×192 / 256×192 / 256×256, 16 K steps) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_1.py
- E32 [2026-09, gfx950, FlyDSL ?, N=1, the 18-shape tuning run score, one run per arm; the 8 deep-K shapes, whose code did not change, as in-run control (+0.31% / +0.19%, max drift 1.59% / 0.49%)] C store policy on the 10 shallow-K shapes (K ≤ 6144) set to aux 1 (`sc0`, without `nt`) or aux 0 (default write-back) instead of `nt`: all 10 slower in both arms, worst QKV_dgrad −6.42% / −5.17%, out_proj_fwd −3.56% / −3.24%; A (67 MB) + B (8 MB) fit the 256 MB LLC, C (268 MB) does not (Turbo MXFP4 dense NT GEMM, a GEMM tuning run over 18 shapes; reported 2026-09-26)
- E34 [2026-09, gfx950, FlyDSL ?, N=2, `us_min` per arm, ABBA twice, FlyDSL disk cache cleared before each value, each arm's stores checked in the ISA dump] all eight `sc0`/`nt`/`sc1` combinations (aux 0–3, 16–19) of the folded C stores: linear1_fwd 0.4440–0.4465 ms, a 0.56% spread, against 2.0% between the aux=2 default's own two reads; linear2_dgrad 0.64% spread (Flux MXFP4 dense GEMM, 16384×21504×3072 and 16384×15360×3072)
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=40 probe rounds per shape plus 6 s sustained segments per arm, in-process event timing, A/A 0.57%, sclk read from sysfs, power cap 1400 W] bf16 GEMM, M=N=8192, 256×128×64 tiles, the C store kept in a branch never taken: deleting it, K=1024 −22.74%, sustained clock 0.909–0.911× the store arm's; K=4096 −6.63%
- E53 [2026-11, gfx950 (MI355X), HIP 7.15, N=20 launches at 1 and 10 at 3–5 workgroups per CU per kernel, every element checked exactly, wait states from the device ISA] 18 kernels whose `v_mfma_f32_32x32x16_bf16` accumulators a VALU add reads: the compiler padded builtin MFMAs' reads to at least 12 wait states, asm MFMAs' to as few as 1; 0 wrong elements in every kernel and launch, the 1-wait-state reads included (HIP microbenchmark)
- E54 [2026-11, gfx950 (MI355X), HIP 7.15, N=21 rounds × 30 launches per arm, rotated, Bonferroni 95% t, A/A per group; rocprofv3 counters] HIP C-store microbenchmark, one 64×64 bf16 tile per workgroup, C 64 or 512 MiB, with or without operand reads, same bytes at 2–16 B per lane, only the cache bits differing; over the arms whose A/A resolved, `nt` against the default +41.87% to +187.28% at 2 B, −38.22% to +30.01% at 4 B; `sc0` within ±1.4% at every width and size. L2 write requests to memory at 2 B: default 1049937, `sc0` 1048576, `nt` 2453516, `sc1` 2097152 (none of 64 B)
- E57 [2026-08, gfx950, FlyDSL ?, N=1 run per arm, SNR against an fp32 reference, elements compared with the unpeeled kernel] last K block peeled out of the whole-loop asm, C stores after the asm MFMAs with no `sched_barrier(0)` or `s_nop` pad: 43.05–47.35 dB against 54.24 dB unpeeled, only the last-closed row-tiles wrong; with both, 54.24 dB and bitwise equal at a distance of 16 and 32 MFMAs (gpt-oss-20b grouped fp8 weight gradient, G=4 groups of 4096 tokens)
- E58 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] time ratios, C 2 / 16 / 64 / 512 MiB: at equal instruction count 32 B over 64 B runs 1.0005 / 1.0052 / 1.0838 / 1.0867; 64 B over 128 B runs 1.0002 / 1.0001 / 0.9742 / 1.0185 (paired dword) and 1.0000 / 0.9980 / 0.9554 / 1.0173 (`dwordx4`); `dwordx2` over paired dword 0.9992 / 0.9596 / 0.9421 / 0.9719, `dwordx4` over paired dword 1.0050 / 0.8993 / 0.9384 / 0.9660 (same bytes); scalar over paired, 16-lane runs 0.9990 / 1.3490 / 1.3152 / 1.1099, 32-lane runs 0.9988 / 1.3422 / 1.1822 / 1.0402 (store-only kernel writing bf16 C at a 4096 B row pitch) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_1.py
- E59 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] time ratios, C 2 / 16 / 64 / 512 MiB: 128 B blocks at a 144 B pitch over a 128 B pitch 1.0490 / 1.1207 / 1.7921 / 2.8177 (paired dword) and 1.0625 / 1.1316 / 1.8378 / 2.8083 (`dwordx4`); contiguous 128 B blocks shifted 16 B off the lines over aligned 1.0464 / 1.0305 / 1.2384 / 1.5944 (store-only kernel of E58) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_1.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] C base 16 B off the 128 B lines against line-aligned: m=512 7.124 against 6.808 µs (1.0465), m=4096 33.944 against 22.207 (1.5290), m=16384 88.398 against 77.286 (1.1439) (bf16 GEMM N=3072, K=1024, one workgroup per CU, 96- / 192- / 256-column tiles, C 3 / 24 / 96 MiB) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_3.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] intact over C-store-deleted (the store's data fed to an empty side-effect asm, LDS staging kept, a NaN-filled C left untouched): N=2048 K=2048 m=256 / 512 / 2048 / 4096 1.0494 / 1.0541 / 1.0752 / 1.0910; N=3584 K=512 m=256 / 1024 / 2048 / 4096 1.0144 / 1.1883 / 1.1231 / 1.1125; N=6144 K=1536 m=256 / 4096 1.0427 / 1.0798; N=7168 K=512 m=256 / 512 / 1024 / 4096 1.0977 / 1.1189 / 1.1676 / 1.1286; share = 1 − deleted / intact (bf16 GEMMs) check: checks/gemm__epilogue__02_2_decide_whether_the_store_matters_befor/check_1.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] m=512 / 2048 / 4096: intact over C-store-deleted 1.0532 / 1.0753 / 1.0908; intact over the same stores of constant zero with no conversion or packing 1.0034 / 1.0057 / 1.0127 (bf16 GEMM N=2048, K=2048, 4 B paired stores) check: checks/gemm__epilogue__02_2_decide_whether_the_store_matters_befor/check_2.py
- E63 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] C stored over C store dropped by an out-of-range offset: K=1024 m=512 / 4096 / 16384 1.0950 / 1.1473 / 1.0811; K=4096 1.0288 / 1.0434 / 1.0334 (bf16 GEMM N=3072, one workgroup per CU, C 3 / 24 / 96 MiB) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_2.py
- E64 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 2 B stores from an in-order B fill over 4 B paired stores from a row-permuted fill: m=512 / 1024 / 2048 / 4096 1.0085 / 1.0083 / 1.0205 / 1.0296 (bf16 GEMM N=2048, K=2048, tiles 64×64 / 128×64 / 128×128 / 256×128) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_2.py
- E65 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; instruction counts from the final ISA; run again on a second GPU] m=256 / 893 / 2732 / 16384 (128×128, 128×128, 160×256 and 256×256 persistent 8-wave tiles): f32 over packed row merge 1.0008 / 1.0006 / 0.9999 / 1.0002; 8 B per-fragment register store over packed row merge 1.0377 / 1.0681 / 1.1282 / 1.2822; CShuffle over packed row merge 0.9973 / 0.9789 / 0.9478 / 0.9390; CShuffle over the 8 B register store 0.9610 / 0.9164 / 0.8401 / 0.7323; at m=893 16 against 32 `v_permlane16_swap` and 12 against 4 `s_nop` (packed, f32) (bf16 NT GEMM N=7168, K=1536, its epilogue rebuilt as each arm, all ending in 16 B stores but the 8 B arm) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_7.py
- E66 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 8 B per-fragment register store over CShuffle (16 B stores): m=8 (16×32) 0.9924, m=64 (64×32) 1.0080, m=128 (64×64) 1.0210, m=256 (128×128) 1.0285, m=893 (128×128) 1.0908, m=2732 (160×256) 1.1970, m=16384 (256×256) 1.3682 (bf16 GEMM N=7168, K=1536) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_1.py
- E67 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 8 B per-fragment register store over per-wave LDS staging with 16 B stores: m=6144 86.349 against 72.617 µs (1.1892), m=9397 115.257 against 96.005 (1.2004), m=16384 251.115 against 150.034 (1.6735) (bf16 GEMM N=7168, K=768, 256×256 persistent tiles) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_10.py
- E68 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; LDS write counts from the final ISA; run again on a second GPU] CShuffle fed in the natural operand order (64 `ds_write_b16` per wave) over the swapped order (8 `ds_write2_b64`): m=8 / 64 / 128 / 256 0.9996 / 1.0016 / 1.0045 / 1.0055, m=893 1.0142, m=2732 1.0194, m=16384 1.0200 (bf16 GEMM N=7168, K=1536) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_1.py
- E69 [2026-11, gfx950 (MI355X), HIP, N=3, 5 launches per process at 1 and 8 workgroups of 256 threads per CU, every output word compared with a build with 5 wait states, `s_nop` counted in the device ISA, run again on a second GPU] asm `v_cvt_pk_bf16_f32` → `v_permlane16_swap_b32` with no wait state: 0.191 / 0.190 of the words wrong with the cvt writing SRC0, 0.192 / 0.189 writing VDST (1 / 8 workgroups per CU); 0 with 2 wait states; a `v_mov_b32` reading the swap's results with none: 0; compiled HIP, the compiler's cvt then a swap: 1 `s_nop` before the intrinsic, 0 before the asm swap, 0 words wrong in both (HIP microbenchmark) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_6.py
- E70 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0 and HIP, N=3, `s_nop` counted in the final ISA; time with the ruler of E58; run again on a second GPU] all swaps first against interleaved, packed row merge with intrinsic swaps: `s_nop` 19 / 12 (m=893), 57 / 51 (m=2732), 21 / 16 (m=16384) with 16 / 20 / 32 `v_permlane16_swap`; interleaved over all swaps first 0.9927 / 1.0034 / 1.0154 (bf16 GEMM N=7168, K=1536); HIP, 8 cvt-swap-store groups: 1 `s_nop` in either order with intrinsics, 8 with a hard-coded `s_nop 1`, 0 with asm swaps check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_8.py
- E71 [2026-11, gfx950 (MI355X) host, FlyDSL ?, N=3, CPU: fp32 accumulation in the MFMA's order against an fp64 reference, 3 seeds per place, run again on a second host] SNR lost by truncating the f32 accumulator to bf16 instead of round-to-nearest-even: 5.983 / 5.993 / 5.987 dB at K=128 / 1536 / 7168 with normal inputs, 5.955 / 6.033 / 6.016 dB with positive uniform inputs (bf16 GEMM outputs, m=256, N=512) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_3.py
- E72 [2026-11, gfx950, FlyDSL ?, N=3, LLVM assembler acceptance, run again on a second host] odd-based VGPR tuples rejected for MUBUF x2 / x3 / x4 stores, MUBUF x2 loads, global x2 stores and `ds_write_b64`, even-based accepted check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_4.py
- E73 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; no-store control with the store behind a branch on a workgroup id never launched; run again on a second GPU] C staged through LDS, 8-wave tiles: store cost (after-loop store minus no-store, share of the after-loop kernel) 24.75% (N=3584 K=512 m=2048, 128×224), 27.71% (m=4096, 256×224), 28.54% (N=7168 K=512 m=4096, 256×224), 8.794% (N=3584 K=2048 m=4096), 17.55% (N=3584 K=512 m=1024, 128×224); share of it the overlap recovers 22.24 / 28.45 / 29.65 / 31.97 / 5.523%; overlap gain over one K block's time 58.35 / 87.26 / 94.54 / 98.46 / 9.489%; after-loop store over the double-buffered overlap 1.0584 / 1.0855 / 1.0923 / 1.0289 / 1.0099 (the last tie in one of 3 runs); 128×128 4-wave tile at m=1024 0.9880; single over double buffer 1.0147 (m=2048) (bf16 GEMMs) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_1.py
- E74 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `v_cndmask_b32` and instructions counted in the final ISA; time with the ruler of E58; run again on a second GPU] N passed at run time; per sub-tile / hoisted: `v_cndmask_b32` 2 / 2 (m=21, 1 sub-tile), 4 / 3 (m=35, 2), 6 / 4 (m=70, 3), 4 / 1 (m=64, 4), 8 / 1 (m=128, 8); instructions 321 / 321, 664 / 663, 769 / 755, 851 / 841, 1374 / 1336; time per sub-tile over hoisted 1.0004 / 0.9998 / 0.9985 / 1.0014 / 1.0003; outputs bit-exact (bf16 GEMM N=7168, K=512) check: checks/gemm__epilogue__06_6_bounds_without_per_column_masks/check_1.py
- E75 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] SiLU fused minus bare GEMM against a standalone SiLU pass: m=512 1.212 against 4.715 µs (0.259), m=2048 4.163 against 8.568 (0.486), m=16384 44.3 against 41.32 (1.071); at m=8192 the fused-minus-bare time was unstable across runs; GEMM then SiLU over fused 1.4178 / 1.2299 / 1.1474 / 0.9652 (m=512 / 2048 / 8192 / 16384) (bf16 GEMM N=3072, K=1024, one workgroup per CU, tiles 64×96 / 128×192 / 256×192 / 256×256) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_3.py
- E76 [2026-11, gfx950 (MI355X), HIP, N=3, the ruler of E58, run again on a second GPU] 4-wave sleep kernels with set static LDS and arch + AGPR registers, 512 workgroups: 16 KiB with 128 + 128 over the same at 256 workgroups 1.0026; against it, 80 KiB 0.9999, 256 + 0 0.9999, 64 + 192 1.0001; 81 KiB 1.9433, 96 KiB 1.9528, 136 + 128 1.9479, 64 + 200 1.9481 check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_2.py
- E77 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; `sc1` over default and `nt` over default: m=256 (direct C store) 1.0300 / 1.0370, m=512 (split-K last-arrival store) 0.9974 / 0.9985, m=1024 0.9943 / 0.9973 (bf16 GEMM N=256, K=6144) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_8.py
- E78 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the split-K partial store's aux changed; aux 18 over aux 17 and aux 16 over aux 17: m=40 1.0619 / 1.0046, m=64 1.0539 / 1.0051, m=96 1.0785 / 1.0005, m=112 1.0562 / 1.0045; aux 0 output SNR 3.7–10.8 dB in every run on both GPUs, so its arms were not timed (bf16 GEMM N=144, K=7168, split 2 / 2 / 3 / 2, the last-arriving workgroup folds the partials in the same kernel) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_6.py
- E79 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] deferred over after-loop store, the last of 4 LDS-staged C passes stored in the next tile's K loop after K-block 3 / after K-block 0: m=2048 1.0102 / 1.0005, m=3072 0.9886 / 0.9976, m=4096 1.0202 / 1.0131, m=6144 0.9441 / 0.9690 (the GPUs disagreed on the second), m=8192 0.9664 / 1.0123, m=16384 0.9892 / 1.0035; same-arm control 0.9998; 254 VGPRs against 240, no spills (bf16 persistent GEMM N=28672, K=512, 256×256 head tiles, 8 waves) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_2.py
- E80 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=2 1.0245 / 1.0242, m=16 1.0386 / 1.0390, m=64 1.0528 / 1.0529; `sc1` 4.38–4.41 µs; same-arm control 1.0002 (bf16 decode GEMM N=7168, K=512, 16 B C stores) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_2.py
- E81 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; `sc1` over default and `nt` over default: m=1 0.9976 / 1.0004, m=8 1.0175 (the second GPU disagreed) / 1.0059, m=32 1.0336 / 1.0235, m=64 0.9955 / 1.0126, m=128 0.9409 / 0.9474 (bf16 decode GEMM N=28672, K=512, 128×128 tiles at m=128) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_2.py
- E82 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; `sc0` over `sc1`, default over `sc1`, `sc1` over `nt`: m=256 1.0242 / 1.0242 / 0.9875, m=1024 1.0388 / 1.0384 / 1.0042; same-arm control 1.0001 (bf16 GEMM N=6144, K=1536) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_3.py
- E83 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=256 1.0552 / 1.0284, m=1024 1.1018 / 0.9994, m=2048 1.0541 / 1.0241, m=4096 1.0198 / 1.0455 (bf16 GEMM N=7168, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_3.py
- E84 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the head C store's aux changed, the tail at `nt`; `nt` over `sc1` and default over `sc1`: m=512 1.0052 / 1.0670, m=1024 1.0203 / 1.0008, m=2048 1.0084 / 1.0426, m=4096 1.0141 / 1.0892; same-arm control 1.0000 (bf16 persistent GEMM N=28672, K=512, 256×256 head tiles) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_4.py
- E85 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=256 (64×64) 1.0681 / 1.0639, m=1024 (128×128, register-direct store) 1.1103 / 1.0326, m=2048 (128×224, LDS-staged) 1.1233 / 1.0252 (bf16 GEMM N=3584, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_4.py
- E86 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed, 4 B per lane column-pair stores; default over `nt`, `sc0` over default, `sc1` over default: m=1024 1.0128 / 1.0003 / 0.9816, m=2048 0.9854 / 1.0000 / 1.0292, m=4096 0.9894 / 1.0001 / 1.0187 (bf16 GEMM N=2048, K=2048, C 4 / 8 / 16 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_5.py
- E87 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] only the C-store aux changed, 2 B per lane stores (K split over 4 waves); `nt` over default, `sc1` over default, `sc0` over default: 1.0171 / 1.0398 / 1.0000; same-arm control 1.0003 (bf16 GEMM N=2048, K=2048, m=256, C 1 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_5.py
- E88 [2026-11, gfx950 (MI355X), HIP, N=3, the ruler of E58, run again on a second GPU] `nt` over default on the 1 B E8M0 scale store and on the 16 B FP8 data store: 256 tokens 1.0022 / 0.9901, 1792 1.0130 / 1.0202, 16384 1.0056 / 1.1363, 65536 1.0019 / 1.0363; same-arm control 1.0003 (HIP MXFP8 per-group quantization, hidden 7168, scales 56 KiB to 14 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_7.py

- E89 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] 8 B C stores from an in-order B fill over 16 B stores from a row-permuted fill: m=16 (16×64) 0.9921, m=64 (32×64) 1.0557, m=128 (64×64) 1.1706; same-arm control 1.0003 (bf16 GEMM N=7168, K=512, C 0.2 / 0.9 / 1.8 MiB) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_9.py
- E90 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] C staged through LDS over a register-direct C store fed by a row-permuted B fill: N=7168 m=1024 1.0037, m=4096 1.0078; N=3584 m=256 (64×64) 0.9973, m=1024 (128×128, the direct arm with the last-K overlap) 1.0184; same-arm control 1.0000 (bf16 GEMMs, K=512, C 1.8–56 MiB) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_5.py
- E91 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] no pad over the `s_nop` pad after the asm MFMAs 1.0026, same-arm control 1.0008; output elements differing bitwise, no pad against padded: 0 in 15 calls (bf16 GEMM N=3648, K=7168, m=16384, 256×320 tiles, 16 asm-MFMA fragments a wave) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_3.py
