---
title: "GEMM — the epilogue: what a C store costs on gfx950 and how to make it cheaper"
kind: topic
lever: gemm_epilogue
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [large-M, "M 256-4096 (bf16)", beta-accumulate, fused-epilogue]
flydsl: 0.3.2
basis: measured N=3 (kernel time in a CUDA graph with the cache flushed, every check run again on a second GPU); §5 and the lines whose evidence names no check are field runs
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
  of C and showed no difference at 2–16 MiB; 128 B runs against 64 B runs showed no difference at 2–16 MiB, took
  2.7–4.7% longer at 64 MiB and 1.7–1.8% less at 512 MiB *(field, E58)*. There is no consistent gain past 64 B, so
  pairing two bf16 columns into a dword reaches the run-length floor. The instruction count is another matter: with
  the same bytes in runs of 64 B or more, paired dword stores took 2.9–6.1% longer than `dwordx2` and 3.5–11.2% longer
  than `dwordx4` with 16–512 MiB of C, and the three showed no difference at 2 MiB *(field, E58)*. With 16 MiB of C or
  more, store with the widest instruction the layout allows, and time it.
- **Give each workgroup C column blocks that start and end on 128 B lines, and keep C's base line-aligned.** Off-line
  blocks were slower at every size tested, and the cost grows with the bytes of C. On the store-only kernel, 128 B
  blocks at a 144 B pitch took 4.9–6.3% longer than at a 128 B pitch with 2 MiB of C, 12–13% at 16 MiB, 79–84% at
  64 MiB and 181–182% at 512 MiB; contiguous 128 B blocks shifted 16 B off the lines took 3.0–4.6% longer at
  2–16 MiB, 24% at 64 MiB and 59% at 512 MiB *(field, E59)*. In a bf16 GEMM (N=3072, K=1024, one workgroup per CU),
  the same kernel writing C 16 B off the lines took 4.6% longer at m=512 (96-column tiles, 3 MiB of C), 53% at
  m=4096 (192-column tiles, 16 B register-direct stores, 24 MiB) and 14% at m=16384 (256-column tiles, LDS-staged,
  96 MiB) *(field, E60)*. Tile widths whose bytes are not a multiple of 128 (72 or 96 bf16 columns) put block edges
  mid-line: prefer 64, 128 or 256 columns, or a line-aligned block plus a separate leftover strip. A sliced or offset
  C view is not line-aligned.
- **Pairing cuts requests only on 16-wide fragments, and saves instructions on both.** A 16-wide fragment's scalar
  store makes 32 B runs and pairing makes them 64 B; a 32-wide fragment's scalar store already makes 64 B runs, so
  there pairing only halves the store instructions. On the store-only kernel, scalar stores took 11–35% longer than
  paired ones on 16-lane runs and 4.0–34% longer on 32-lane runs with 16–512 MiB of C; at 2 MiB neither pairing
  showed a difference *(field, E58)*. Pair 32-wide fragments too when C is 16 MiB or more.

## 2. Decide whether the store matters before changing it

Run three ablations of the epilogue:
1. **Delete the whole store.** This gives the total cost.
2. **Same bytes, fewer segments.** This measures the request cost.
3. **Same segments, fewer VALU instructions.** This measures the issue cost.

To delete the store without deleting the work, feed its data to an empty inline asm with side effects, so the MFMAs
and conversions stay; fill C with NaN before the call and check it stays NaN. On a bf16 GEMM (N=2048, K=2048, 4 B
paired stores), (1) took 5.1%, 7.0% and 8.3% off the kernel time at m=512, 2048 and 4096, while (3), the same stores
of constant zero with no conversion or packing, showed no difference at m=512 and 2048 and took 1.3% off at
m=4096 *(field, E62)*: there the store costs its bytes, not its VALU. Every ablation arm must write the same `M×N×2`
bytes to the same rows.

On four bf16 GEMMs, deleting only the final global C store (LDS staging kept) took this share off the kernel
time *(field, E61)*:

| N, K | m=256 | m=512 | m=1024 | m=2048 | m=4096 |
|---|---|---|---|---|---|
| 2048, 2048 | 4.7% | 5.1% | | 7.0% | 8.3% |
| 3584, 512 | 1.4% | | 15.9% | 11.0% | 10.1% |
| 6144, 1536 | 4.1% | | | | 7.4% |
| 7168, 512 | 8.9% | 10.6% | 14.4% | | 11.4% |

Read it as the most store work can return there, not as a gain to expect. The share grows as the K steps per tile
fall: with 8 K steps (K=512) it was 10–16% from m=512 to 4096, with 24–32 (K 1536–2048) 7.0–8.3% at m ≥ 2048. At
m=256 it differs by kernel (1.4–8.9%). On a bf16 GEMM with N=3072 and one workgroup per CU, dropping every C store
took 8.7%, 12.8% and 7.5% off at K=1024 and 2.8%, 4.2% and 3.2% at K=4096 (m=512, 4096, 16384) *(field, E63)*. At
m ≤ 512, or at a shape not listed, measure the deletion on your own kernel before working on the epilogue.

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
  (N=2048, K=2048), against the same kernel storing 2 B per value from an in-order fill, it took 2.0% off at m=2048
  (128×128 tiles, 8 MiB of C) and 2.9% at m=4096 (256×128, 16 MiB), and showed no difference at m=512 and 1024
  (2–4 MiB) *(field, E64)*. The gain grows with the bytes of C. It is a gain over narrower register stores; against
  an LDS-staged store, race the two.
- **When the output column is the operand's fast axis (NN/TN), use the row merge.** The transpose read's
  addresses move columns only in whole 4-element (`tr_b16`) or 8-byte (`tr_b8`) pieces (`../attention/lds.md` §3),
  and a 16 B fill chunk holds 16 whole columns, so neither can interleave single columns. One `permlane16_swap`
  per fragment pair and one 16 B store took 3.6% off an 8 B per-fragment register store at m=256, 6.4% at m=893,
  11% at m=2732 and 22% at m=16384 on a bf16 NT GEMM (N=7168, K=1536, 128×128 to 256×256 tiles) whose epilogue was
  rebuilt as a row merge *(field, E65)*. Swapping packed bf16 dwords (16 swaps per wave at m=893) or f32 values (32)
  showed no difference at any m *(field, E65)*: the store width decides, not the swap count. The packed form got 12
  `s_nop` against 4, because the compiler waits after the `v_cvt_pk_bf16_f32` that writes the swap's operand.
- *(field, E65)* An LDS round trip for a wider store is not a loss by itself; what it races decides. On that GEMM
  CShuffle took 3.9% off the 8 B per-fragment register store at m=256, 8.4% at m=893, 16% at m=2732 and 27% at
  m=16384, and took 2.1% (m=893), 5.2% (m=2732) and 6.1% (m=16384) off the packed row merge, with no difference at
  m=256. A register store that a free address permutation already makes contiguous is a different contest: race it
  against CShuffle on your kernel.
- CShuffle is not only for `tile_n ≥ 128`: race it against the direct store at every tile width, and say which
  direct store you raced. On the bf16 GEMM N=7168, K=1536, storing each 4-column fragment as 8 B from registers took
  longer than CShuffle on every tile at least 64 wide: 2.1% at m=128 (64×64), 2.9% at m=256 (128×128), 9.1% at
  m=893 (128×128), 20% at m=2732 (160×256) and 37% at m=16384 (256×256); on 32-column tiles (16×32 at m=8, 64×32 at
  m=64) the two showed no difference *(field, E66)*. At K=768 on 256×256 persistent tiles, the 8 B direct store took
  19% longer than per-wave LDS staging at m=6144, 20% at m=9397 and 67% at m=16384 *(field, E67)*. The gap grows
  with the bytes of C; measure at the largest m you serve.
- **Feeding CShuffle, swap the MFMA operands:** with B first in the 16×16 MFMA of an NT GEMM a lane holds 4 adjacent
  columns, so each fragment is one 8 B LDS write (64 `ds_write_b16` → 8 `ds_write2_b64` per wave), no cross-lane op.
  On the bf16 GEMM N=7168, K=1536 the natural order took 1.4% longer at m=893, 2.2% at m=2732 and 1.9% at m=16384,
  and showed no difference at m 8–256 *(field, E68)*. It costs nothing; take it.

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
  dropping a hard-coded `s_nop 1` for the intrinsic (8 → 1 in HIP). The two-phase order took 1.5% off at m=16384 and
  showed no difference at m=893 and 2732 *(field, E70)*: judge it by time, not by the `s_nop` count.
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
  8.5% at N=7168, K=512, m=4096 and 2.8% at N=3584, K=2048, m=4096, against the same loop storing after the last
  MFMA, where the tiles make 256–512 workgroups for 256 CUs *(field, E73)*. With 128 workgroups (N=3584, m=1024,
  128×224) it showed no difference, and on a 128×128 4-wave tile at m=1024 it took 1.2% longer. Double
  buffering the staging took 1.4% off the single-buffered overlap at m=2048 *(field, E73)*. The gain in percent
  falls as K grows, because one K block is a smaller share of the kernel; race it per m bucket.
- **Fold the store into a phase with no G2S.** gfx950 has a single in-order `vmcnt` for loads and stores,
  so a store in flight is serialized against operand DMA waits. FP4 therefore puts its fused C store in a
  peeled tail phase that issues no fills, and paces it at `_CRATE` lines per MFMA (FP4:776, 1095-1233,
  1745). Spent accumulators can be recycled as pack registers when the caller never reads them
  (`acc_dead`, FP4:679).
  - *(field, E40)* Moving a persistent bf16 kernel's C store into the next tile's K loop (N=28672, K=512) lost at
    m=4096 (118.7–121.4 against 111.8 µs) and m=1024 (36.8–37.2 against 35.8) and read 57.2–57.7 against 58.0 at
    m=2048 (single bench-harness runs, not paired), so the store stays after the tile's own K loop.

## 5. Cache policy on the store

- **C is write-once: race `nt` (aux=2) and `sc1` (aux=16) against the default.** Turbo stores it `nt` so it does
  not evict the A/B band the L2 tile order keeps (FP8:72-73). *(field, E21)* On a bf16 GEMM with K=128 and N=1536,
  `sc1` won at every M from 8 to 16384 (+3.1% to +20.3% per shape, all 17 faster) and `nt` lost at the largest M.
  *(field, E22)* On another (K=512, M ≈ 35k–340k), `nt` beat `sc1` by 0–10% and the default by 1–17%. On the bf16
  GEMMs below the winner changed with N, with M and between builds of one kernel, and in paired sessions on two
  fixed inputs per M it sometimes changed sign between the inputs. Those inputs ran in separate time windows, so
  neither pool such a reversal away nor put it on the input alone: race the policy per M bucket on your own inputs,
  and again after the loop changes.
  - M 1–128, K=512, N=7168: *(field, E35)* `sc1` with paired 16 B stores gained 5.39% [+4.19, +6.60],
    all 8 M faster, and `sc1` alone was 0.10–0.20 µs faster at every M but m=64. *(field, E48)* On the tuning run's
    final source, paired sessions with the C-store aux the only edit put `sc1` 2.115–5.470% ahead of the default at
    all 8 M on both inputs, m=64 included; the A/A intervals of those sessions spanned −0.227% to +0.240%.
  - M 1–128, K=512, N=28672: `sc1` lost. *(field, E36)* An earlier tuning run build put `sc1` slower than the
    default at 7 of 8 M in single paired readings (+0.3% to +5.5%, four of them above 1%; m=2 −0.4%).
    *(field, E44)* On a later small-M tuning run build, with the C-store aux the only edit
    and the ISA otherwise identical, `sc1` minus default for the two inputs was: m=1 +2.935%/+10.183%;
    m=2 +3.037%/+8.472%; m=4 +3.882%/+12.581%; m=8 +13.363%/+12.190%; m=16 +0.465%/+0.415%;
    m=32 +0.433%/+0.577%; **m=64 −0.992%/+0.615%**; m=128 +2.195%/+1.916%. Every simultaneous 95% interval
    excluded zero (at m=64 [−1.034%, −0.951%] and [+0.561%, +0.669%]); every arm matched the reference and the
    aux arms were bitwise equal to the default.
  - M 256–4096, N=6144, K=1536: `sc1` over `sc0` and the default; `nt` slightly ahead of `sc1` at m 512–1024.
    *(field, E41)* In the tuning run `sc1` won at m=256 (10.90 against 11.17 µs with `sc0`), was within 0.3% of `nt`
    at m=1024, and the default read 2.2% slower at m=4096. *(field, E45)* On the tuning run's final source
    (which dispatches m=256/512/1024/4096 and has no m=2048 path) both inputs put `sc1` ahead of
    `sc0` at m=256 and of the default at m=4096; at m=512 `nt` read under 0.1% faster. At m=1024 `nt` was faster on
    both: 100×(time(nt)/time(sc1)−1) was −0.434645% [−0.467335, −0.401956] and −0.207454% [−0.244206, −0.170701],
    the second within ±0.3%.
  - M 256–4096, N=7168, K=512: `sc1` over the default everywhere; against `nt` it depends on m. *(field, E41)* An
    early race put `sc1` 2.4–2.9% ahead of `nt` at m=256, 2048 and 4096 and tied at m=1024; a later race on the
    kept m ≤ 2048 store put it 1–2% ahead at m 256–512 and tied at m 1024–2048; the default read 5–12% slower at
    m 256–2048 and 0.8% at m=4096. *(field, E46)* On the tuning run's final source `sc1` beat the
    default at all five m on both inputs (3.203–9.924%) and `nt` at m=256/512. time(nt)/time(sc1)−1 was within
    ±0.3% at m=1024 (+0.111912% [+0.071354, +0.152469] and −0.163521% [−0.189426, −0.137616]) and changed sign
    beyond it at m=2048 (+2.036826% [+1.968119, +2.105533] and −0.383761% [−0.429174, −0.338349]); at m=4096
    `sc1` led `nt` by 4.672% and 4.112%.
  - M 512–4096, N=28672, K=512 (persistent, a head and a tail store): the head store's winner changed between
    builds. *(field, E41)* On early builds head `nt` was faster at m=1024 and 4096 (35.83 against 36.83, 112.2
    against 117.5 µs), m=2048 read nearly equal (59.53 against 59.46), and head `sc1` was faster at m=512
    (18.53–18.54 against 18.61–18.62 µs). *(field, E47)* On a later build (at m=2048 a start delay of 3 on
    half of each XCD's workgroups, `grid_pricing.md` §10, and kernel arguments preloaded; the final kernel uses 2 and no preload there), with
    the tail kept at `nt`, head `sc1` was faster at each of m=512/1024/2048/4096 (at m=2048 by an interval that
    crossed ±0.3%); no default arm was timed. The persistent round count alone does not pick the policy.
  - M 512–4096, N=2048, K=2048: *(field, E41)* an early build read the default and `sc0` nearly equal at m=4096
    (`nt` +0.6%, `sc1` +1.9%), and `nt` and the default nearly equal at m=512–2048 (`sc1` not raced there).
    *(field, E47)* On the tuning run's final source the default and `sc0` were within ±0.3% at
    m=4096 (`sc0` 0.027% faster) and `nt`/`sc1` slower by 0.688%/2.325%; `nt` was 0.496%/1.342% faster than the
    default at m=512/1024 and 1.256% slower at m=2048, each beyond ±0.3%.
  - N=3584, K=512: *(field, E41)* `sc1` paid on LDS-staged row stores (the default cost 1.39 µs at m=2048) and
    went both ways on register-direct stores: it lost at m=256 (+0.44 µs), at m=1024 on a 64×224 tile (+0.82) and
    at m=2048 (+1.9 against the default), and won on the kept m=1024 128×128 row-group store (the default +0.76,
    `nt` +0.24 µs against it).
  - Narrow N (64–256, K 4096–6144): *(field, E41)* no policy paid on the output except `sc1` at N=256, m=512 and
    1024 (0.3–0.8% faster before those buckets were split across workgroups, and kept on their split-K output
    store; it lost 1.7% at m=256).
- **Do not give `nt` to sub-line stores of 2 bytes per lane; race it on wider ones.** Their 32 B pieces rely on L2
  to merge them into 64 B writes; `nt` breaks part of that merge and `sc1` all of it, while `sc0` keeps it.
  *(field, E54)* `nt` cost 42–187% at 2 B per lane, `sc0` stayed within ±1.4% at every width, and at 4 B per lane
  `nt` ranged from 38% faster to 30% slower. *(field, E32)* On a dense MXFP4 NT GEMM, on
  the 10 shapes whose A and B fitted the LLC and C did not, the default policy and `sc0` both lost to `nt` on every
  shape, by up to 6.4%. *(field, E34)* On another dense MXFP4 GEMM, whose A and B also fit the LLC and C did not
  (estimated from the shapes), all eight `sc0`/`nt`/`sc1` combinations of its folded C stores read within 0.56% and
  0.64% on two training shapes, inside the 2.0% spread of the default's own two reads: fitting A and B in the LLC does
  not by itself predict that `nt` pays.
- **Scope bits send even whole-line writes past the per-XCD L2 that merges them.** *(field, E33)* On a grouped
  MXFP4 GEMM whose C stores fill whole lines, `sc1` alone or added to `nt` cost 4–5% on all six weight-gradient
  cells. Turbo uses system scope `sc0|sc1|nt` (aux=19; agent scope is `sc1` alone) only for a beta=1 burst from
  one tile per workgroup that is too large for L2, switching at 26 MiB of C (`_cstore_aux`, FP8:74-77, 1885);
  its comment places that about where the burst stops fitting in L2 beside the operand band.
- **The sign is shape-dependent, so race it.** *(field, E23)* In the MXFP8 GEMM, `nt` cut the wide shapes by 4.6%
  and 3.0% and cost 0.9–1.9% on narrow shapes whose slabs were already L2-resident. It is raced at a 1%
  margin, not pinned (MX8:968-974).
- **Never mark byte-granular scale stores (E8M0) non-temporal.** They rely on L2 merging the write masks.
  - *(field, E24)* In the MXFP8 cast kernels that cost 15–40%.
- Start split-K partial stores with `sc1` (aux=16) and measure before caching them; which XCD reduces them did not
  decide it. With the K splits spread across XCDs, `sc1` stores were *(field, E25)* 2–4% faster. *(field, E56)* On a
  bf16 split-K GEMM, caching won by at most 1.5% whichever XCD ran the reduce kernel, and with the last-arriving
  workgroup reducing in the same kernel on the writers' XCD `sc1` was 23–28% faster. Do not mark partials `nt`: aux
  18/19 cost *(field, E26)* 3–6% against aux 17
  (`sc0|sc1`). *(field, E42)* At m=4096 (N=64, K=4096, split 4, the splits presumed on one XCD) aux 16 and 17 tied
  (10.22 µs); after each tile's counter got its own 256 B, aux 18/19 read 10.71–10.72 and the L2-cached aux 0, 1 and 3
  10.79–10.83 against 10.05 with aux 17 (single bench-harness runs): the `sc0|sc1` partials won even with the splits presumed
  on one XCD.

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
    (128×192), 0.58 at m=8192 (256×192) and 1.07 at m=16384 (256×256, 768 tiles: 3 per CU); the unfused chain took
    42%, 23% and 16% longer up to m=8192, and at m=16384 the fused kernel took 5.4% longer *(field, E75)*. The
    epilogue runs at the GEMM's occupancy with no other workgroup to hide it, so time fused, bare and bare + pass
    at each new shape before committing.
  - *(field, E28)* An MXFP4 dGELU + dual-quant epilogue cost 101.9 µs inside the GEMM. The standalone quantizer
    took 100.8 µs, so the fusion broke even.
- **A static VALU instruction count is not a bottleneck diagnosis.** Use it to confirm a mechanism landed,
  and test causality by deleting instructions and watching wall time. *(field, E29)* In the case above, deleting
  192 VALU (2.7% of the kernel) changed nothing.
- **Measure how much VALU the main loop can absorb before moving work into it.** Insert N dependent FMAs in
  the K-loop gaps with a side-effect sink. *(field, E30)* At occupancy 1, the first 8 FMAs were 65% absorbed and the
  next 8 only 25%. The free pool was about 38% of the epilogue, about 4.8× less than a static estimate.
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
- E21 [2026-10, gfx950, FlyDSL 0.3.2, N=?, ablation ladder row marked recorded (the tuning run's paired timing at the keep decision), the run's bench harness; per-shape µs from that step's per-kernel CUDA-graph timer, best of 2 medians of 3] C stored with `sc1` (aux=16) in every M bucket: +4.62% when kept, +5.54% recorded, bounds +4.40 … +6.68%, all 17 cases faster, +3.13% to +20.27% per case; at m=16384 the default read 15.19 µs and `nt` 15.37 (bf16 GEMM N 1536 × K 128, tuning run, K=128)
- E22 [2026-10, gfx950, FlyDSL 0.3.2, N=?, own harness: a CUDA graph of 10 launches, median of 10 replays, noted as noisy; GROUP_M=1] C store default / `sc1` / `nt`: m=35107 0.1286 / 0.1259 / 0.1252–0.1275 ms, m=104093 0.3785 / 0.3510 / 0.3136–0.3201, m=342073 1.1854 / 1.1084 / 1.0774–1.0784 (bf16 GEMM N 3072 × K 512, tuning run, K=512, 256×256 tile)
- E23 [2026-09, gfx950, FlyDSL ?, N=?, kernel-only timing, repeat count not stated; the month is the commit's] `nt` on the MXFP8 GEMM's C store as an autotuned axis: linear1 −4.6%, linear2 −3.0% kernel-only, 0.9–1.9% slower on the narrow shapes whose slabs are already L2-resident; raced at a 1% margin (Turbo MXFP8 dense NT GEMM, the training step's five production linears; Primus-Turbo d522ee0a (Primus-Turbo#505))
- E24 [2026-09, gfx950, FlyDSL ?, N=?, ruler not stated; the month is the commit's] a non-temporal hint on the byte-granular E8M0 scale stores cost −15 … −40% across the thirteen production casts (Turbo MXFP8 dual-cast quantization kernels, `mxfp8_quant_flydsl.py`; Primus-Turbo d522ee0a (Primus-Turbo#505))
- E25 [2026-10, gfx950, FlyDSL 0.3.2, N=3, ablation ladder, 3 pairs, the run's bench harness] split-K workspace partials stored with `sc1` (aux=16) for ma ≥ 3, with the K splits spread across XCDs, in a kept change that also used a 3-wide N tile at m=7: +2.12% [+2.02, +2.22] over its parent; m=35–98 +2.0% to +3.6%; m=14–28, which do not take that path, −0.06% to −0.21%; m=7 +4.5% (bf16 GEMM N 768 × K 7168, tuning run)
- E26 [2026-10, gfx950, FlyDSL 0.3.2, N=4, own A/B races on the per-kernel CUDA-graph timer (rep=20) over the 8 timing input sets, 4–8 alternating rounds, median; the run's head against itself 0.996–1.006] split-K plane stores with aux 18 / 19: 0.947–0.967 of the incumbent's aux 17 at m=8/40/64/112/893/2732; aux 0 0.982–0.998 at m=24/40/64/112 (bf16 GEMM N 144 × K 7168, tuning run, the plane stores' aux 17 held fixed)
- E28 [2026-10, gfx950, FlyDSL ?, N=?, four kernels timed in one run] pure GEMM 132.5, standalone quantizer 100.8, unfused pair 231.1, fused 234.4 µs, so the epilogue costs 101.9 µs inside the GEMM while traffic falls 627 → 294 MiB; the standalone chain up to dGELU took 98.4 µs; the record puts the epilogue's memory efficiency at 4.3 TB/s standalone and 2.9 TB/s inside the GEMM (Flux MXFP4 dgrad GEMM fc2_dgrad 8192×12288×3072 with a fused dGELU + dual MXFP4 quantization epilogue)
- E29 [2026-10, gfx950, FlyDSL ?, N=?, ruler not stated] fp4 pk8 packing removed 192 instructions, 2.7% of the kernel: fc2 changed 0 (the kernel of E28)
- E30 [2026-10, gfx950, FlyDSL ?, N=?, tuning run score (training-time-weighted TF/s of two shapes), ABBA order with a 20 s sleep between arms, runtime cache off] 0, 8 and 16 dependent FMAs in the K-loop gaps with a side-effect sink: 2844.97 TF/s (fc1_double 217.6 µs), 2693.07 (−5.34%, 227.9 µs), 2515.32 (−11.6%, 247.2 µs); about 1.53 cycles per instruction for the first 8 (65% absorbed) and 3.23 for the next 8 (25%); a free pool of about 5.0e4 cycles ≈ 25–28 µs, 38% of the 68 µs epilogue; a static estimate gave about 240k idle VALU issue cycles (A6W4 forward GEMM, 256×384 tile, one wave per SIMD, fused GELU epilogue)
- E32 [2026-09, gfx950, FlyDSL ?, N=1, the 18-shape tuning run score, one run per arm; the 8 deep-K shapes, whose code did not change, as in-run control (+0.31% / +0.19%, max drift 1.59% / 0.49%)] C store policy on the 10 shallow-K shapes (K ≤ 6144) set to aux 1 (`sc0`, without `nt`) or aux 0 (default write-back) instead of `nt`: all 10 slower in both arms, worst QKV_dgrad −6.42% / −5.17%, out_proj_fwd −3.56% / −3.24%; A (67 MB) + B (8 MB) fit the 256 MB LLC, C (268 MB) does not (Turbo MXFP4 dense NT GEMM, a GEMM tuning run over 18 shapes; reported 2026-09-26)
- E33 [2026-08, gfx950, FlyDSL ?, N=3 as reported, interleaved A/B, 3 runs per arm, tuning run score gm_ratio_pct against the large-M reference] on the folded C store whose 16 lanes fill a 128 B line (`buffer_store_dwordx2`) with `nt`: `nt sc1`, `sc1` alone and `sc0 sc1 nt` read 98.32 / 98.31 / 99.43 against 100.49–100.69, all six wgrad cells 4–5% lower; in a later step `sc1`+`nt` read −0.5% to −1.8% on the deploy wgrad cells while the untouched reference cells ran 2.5% faster (gpt-oss-20b MXFP4 grouped GEMM, G=32, per-expert M=4096, skewed routing, wgrad)
- E34 [2026-09, gfx950, FlyDSL ?, N=2, `us_min` per arm, ABBA twice, FlyDSL disk cache cleared before each value, each arm's stores checked in the ISA dump] all eight `sc0`/`nt`/`sc1` combinations (aux 0–3, 16–19) of the folded C stores: linear1_fwd 0.4440–0.4465 ms, a 0.56% spread, against 2.0% between the aux=2 default's own two reads; linear2_dgrad 0.64% spread (Flux MXFP4 dense GEMM, 16384×21504×3072 and 16384×15360×3072)
- E35 [2026-11, gfx950, FlyDSL 0.3.2, N=3, ablation ladder (remeasured), 3 pairs, per-kernel CUDA-graph timer, one-sided 95% bounds; the aux race: a harness running the per-kernel CUDA-graph timer in one process, A-B-B-A over 4 rounds, medians, outputs `torch.equal`] C stores with `sc1` (aux=16) plus paired 16 B stores (B rows permuted in the fill so a lane's two N fragments are 8 adjacent C columns, one `buffer_store_dwordx4`): +5.39% [+4.19, +6.60], 8 / 0 cases, m=1 +4.09% … m=128 +7.42%; aux 0 / 16 / 17 / 18 / 2 at m=128 4.985 / 4.868 / 4.863 / 4.857 / 4.982 µs, at m=16 4.382 / 4.269 / 4.253 / 4.271 / 4.366; across the 8 m, aux=16 0.10–0.20 µs faster except m=64 (4.422 vs 4.411) (bf16 GEMM N=7168, K=512, m 1–128, whole-K LDS-DMA tile)
- E36 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness (warmup 3, 20 iterations), each arm paired with canonical in the same window] C store aux on all kernels at m=1 / 2 / 4 / 8 / 16 / 32 / 64 / 128: `sc1` (16) 6.653 / 6.444 / 6.380 / 6.602 / 6.618 / 7.199 / 8.095 / 10.888 µs, default (0) 6.306 / 6.471 / 6.345 / 6.433 / 6.584 / 7.177 / 7.939 / 10.694, `nt` (2) 6.443 / 6.425 / 6.363 / 6.520 / 6.615 / 7.216 / 8.054 / 10.615, `sc0` (1) 6.301 / 6.412 / 6.346 / 6.422 / 6.576 / 7.184 / 7.935 / 10.675 (bf16 GEMM N=28672, K=512, m 1–128, its skinny, band and row-owner kernels)
- E40 [2026-11, gfx950, FlyDSL 0.3.2, N=1–2, the run's bench harness] N=28672 K=512 epilogue pass 3 deferred into the next tile's K loop: m=4096 118.70 / 118.72 (one store after K-blocks 0–3) and 119.87–121.4 (store after the mid-block barrier) against canonical 111.78; m=1024 36.82–37.24 against 35.81; m=2048 57.22–57.65 against 57.97; 254 VGPRs, no spills
- E41 [2026-11, gfx950, FlyDSL 0.3.2, N=1–5, the run's bench harness and interleaved probes on the per-kernel CUDA-graph timer] C store aux: N=6144 K=1536 aux 1 / 2 / 3 / 16 at m=256 11.17 / 11.04 / 11.05 / 10.90, m=512 16.01 / 15.51 / 15.53 / 15.40, m=1024 22.75 / 21.83 / 21.84 / 21.89; m=4096 aux 0 64.45 against 63.04; N=7168 K=512 aux 2 against 16: m=256 6.11 against 5.94–5.95, m=2048 17.76 against 17.34, m=4096 32.51 against 31.66–31.70; on the kept m ≤ 2048 store aux 2 / 16 at m=256 / 512 / 1024 / 2048 / 4096 5.53 / 7.40 / 10.54 / 16.26 / 29.72 and 5.42 / 7.33 / 10.58 / 16.30 / 29.20; aux 0 at m=4096 31.77 against 31.52; aux 0 against the incumbent: m=2048 17.462 / 16.428, m=1024 12.287 / 10.946, m=512 7.899 / 7.293, m=256 5.835 / 5.536; aux 16 at m=1024 10.957 against 10.946; N=28672 K=512 aux 2 / 16 at m=4096 112.2 / 117.5, at m=2048 59.53 / 59.46, at m=1024 35.83 / 36.83; m=512 `sc1` 0.01853–0.01854 against 0.01861–0.01862 ms; N=2048 K=2048 m=4096 against aux 0: 1 −0.012, 2 +0.195, 16 +0.571, 18 +1.244 µs; `nt` against the default at m=512 / 1024 / 2048 10.639 / 15.389 / 21.009 against 10.659 / 15.389 / 21.009; N=3584 K=512 aux 0 on the canonical m=2048 row +1.391 µs, `sc1` on register-direct stores +0.440 (m=256) and 8.621 → 9.437 (m=1024, 64×224); on the kept m=1024 128×128 register-direct row against its `sc1`: aux 0 +0.758, `nt` +0.236; register-direct at m=2048 against the LDS-staged canonical: aux 0 +1.774, `sc1` +3.694; N=128 K=6144 m=2048 nt / `sc0 sc1` / `sc1` 13.091 / 13.210 / 13.209 against 13.019–13.025; N=256 K=6144 output `sc1` before the split-K rounds: m=512 8.784–8.815 against 8.850–8.882, m=1024 11.697–11.709 against 11.737–11.748, m=256 6.441 against 6.332, later kept only on the split-K output store; N=64 K=4096 output aux 16 / 2 / 17 at m=4096 9.947 / 10.094 / 9.941 against the run's head 9.79–9.94, the other cases tied
- E42 [2026-11, gfx950, FlyDSL 0.3.2, N=1–2, single bench-harness runs] bf16 GEMM N=64, K=4096, m=4096, split 4 (a tile's splits inferred to share an XCD): plane accesses aux 16 10.218 against aux 17 10.220 µs; with 256 B counter spacing (10.05 µs) aux 0 10.830, aux 1 10.823, aux 3 10.793, aux 18 10.720, aux 19 10.714
- E44 [2026-11, gfx950-targeted compilation, FlyDSL 0.3.2, N=20 timing sessions per seed, small-M tuning run build of N=28672 K=512, its decode dispatch at m=1/2/4/8/16/32/64/128, aux0/2/16 C-store-only edits, two fixed seeds 731/1731, 5 readings/arm/session, cyclic order, per-kernel CUDA-graph timer with L2 cold, as of 2026-11-06, rep=20 ms] primary difference = mean of per-session 100*(mean(aux16)/mean(aux0)-1). Simultaneous 95% Bonferroni Student-t intervals (df=19, family=32: 8 M × 2 seeds × primary+AA), all primary signs resolved and all AA intervals inside ±0.15%; aux2 comparisons exploratory, outside the primary family. Per-seed percentages in §5; m=64 seed731 −0.992476% [−1.033694, −0.951258], seed1731 +0.614804% [+0.560733, +0.668875]. Independently compiled full-ISA hashes matched the archived compile hashes and normalized ISA differed only in C-store flags. The op's reference under its dot-product rounding bound, finite-output, aux/default bitwise, alternate-current-stream and corrupt-output rejection checks passed for all eight M × two seeds × three aux, before timing; raw keeps input hashes, PASS markers and timer samples, not output tensors. The two seeds ran in sequential time windows; no GPU idle snapshot or loaded code-object hash recorded.
- E45 [2026-11, gfx950-targeted compilation, FlyDSL 0.3.2, N=2 fixed inputs per M, 20 timing sessions/input, 5 readings/arm/session; timer not recorded in the verdict] tuning run final source (N=6144 K=1536), its m=256/512/1024/4096 dispatch (no m=2048 path), C-store cache-only variants. Effect = mean per-session 100*(time(b)/time(a)-1); a=sc1, b=sc0 at m=256, nt at m=512/1024, default at m=4096. Primary simultaneous 95% Bonferroni Student-t intervals (df=19, family=16, four M × two inputs × primary+AA); every AA interval inside ±0.15%, equivalence = the whole interval inside ±0.3%. m=1024 both inputs nt faster, seed731 beyond ±0.3% and seed1731 within it (effects in §5); m=512 (in the family of 16, marked observation-only): −0.034% [−0.060, −0.007] and −0.078% [−0.119, −0.036]. Reference/allclose, finite sentinel, aux/default bitwise, current-stream and corrupt-output checks passed; source/variant/case hashes matched. Compile summaries only (MFMA counts, LDS allocation, load-cache and store-width histograms); full ISA and output tensors not archived; inputs in sequential windows.
- E46 [2026-11, gfx950-targeted compilation, FlyDSL 0.3.2, N=2 fixed inputs per M, 20 timing sessions/input, 5 readings/arm/session; timer not recorded in the verdict] tuning run final source (N=7168 K=512), its m=256/512/1024/2048/4096 dispatch, C-store cache-only aux0/2/16 variants. Effect = mean per-session 100*(time(b)/time(sc1)-1), b=default or nt; primary simultaneous 95% Bonferroni Student-t intervals (df=19, family=30, five M × two inputs × two primary+AA), every AA interval inside ±0.15%. Both inputs: sc1 over default at all five M and over nt at m=256/512; sc1/nt signs differ between the inputs at m=1024 (both within ±0.3%) and m=2048 (both beyond it), effects in §5; m=4096 sc1/nt (in the family of 30, marked observation-only): +4.672% [+4.491, +4.853] and +4.112% [+4.038, +4.187]. Correctness checks, hash matches and compile summaries as in E45; inputs in sequential windows.
- E47 [2026-11, gfx950, FlyDSL 0.3.2, N=20 sessions per M (inputs drawn anew each session, seed 731 + session, one process), 5 readings per arm per session, arm order rotated; per-kernel CUDA-graph timer with L2 cold (rep=20), as of 2026-11-06; simultaneous 95% Student-t intervals, df=19, Bonferroni families of 8 (N=28672: 4 contrasts + 4 AA) and 10 (N=2048: 6 contrasts + 4 AA); every AA interval inside ±0.15%] effect = mean per-session 100*(time(b)/time(a)-1). N=28672 K=512 tuning run build (K-start stagger 3 and kernel arguments preloaded at m=2048; the final source has stagger 2 and no preload at m=2048), its own dispatch, head C-store aux 2 or 16 with the tail fixed at aux 2, no default arm: time(nt)/time(sc1)-1 m=512 +0.445% [+0.285, +0.606]; time(sc1)/time(nt)-1 m=1024 −2.961% [−3.164, −2.758], m=2048 −0.307% [−0.510, −0.104], m=4096 −0.847% [−0.927, −0.766]. N=2048 K=2048 tuning run final source, C-store aux 0/1/2/16 only: time(nt)/time(default)-1 m=512 −0.496% [−0.561, −0.432], m=1024 −1.342% [−1.428, −1.256], m=2048 +1.256% [+1.118, +1.394]; m=4096 against the default: sc0 −0.027% [−0.050, −0.004], nt +0.688% [+0.362, +1.015], sc1 +2.325% [+2.128, +2.521]. Before timing, every aux output finite, bitwise equal to the baseline arm and within rtol=0.02/atol=0.002 of an fp32 matmul, a corrupted output rejected; the 24 archived ISAs carry the intended store bits, MFMA counts and LDS sizes equal per M.
- E48 [2026-11, gfx950-targeted compilation, FlyDSL 0.3.2, N=2 fixed inputs per M, 20 timing sessions/input, 5 readings/arm/session; timer not recorded in the verdict; simultaneous 95% Bonferroni Student-t intervals, df=19, family=32] tuning run final source (bf16 GEMM N=7168 K=512, decode m=1–128), C-store aux 0/16 only: mean per-session 100*(time(default)/time(sc1)-1) 2.115–5.470% over 8 M × 2 inputs (m=64 +5.425% [+5.264, +5.586] and +5.470% [+5.341, +5.598]), every interval's lower end at or above +1.956%; AA intervals between −0.227% and +0.240%, outside ±0.15% on at least one input at m=1, 2, 4, 8, 32, 64 and 128.
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=40 probe rounds per shape plus 6 s sustained segments per arm, in-process event timing, A/A 0.57%, sclk read from sysfs, power cap 1400 W] bf16 GEMM, M=N=8192, 256×128×64 tiles, the C store kept in a branch never taken: deleting it, K=1024 −22.74%, sustained clock 0.909–0.911× the store arm's; K=4096 −6.63%
- E53 [2026-11, gfx950 (MI355X), HIP 7.15, N=20 launches at 1 and 10 at 3–5 workgroups per CU per kernel, every element checked exactly, wait states from the device ISA] 18 kernels whose `v_mfma_f32_32x32x16_bf16` accumulators a VALU add reads: the compiler padded builtin MFMAs' reads to at least 12 wait states, asm MFMAs' to as few as 1; 0 wrong elements in every kernel and launch, the 1-wait-state reads included (HIP microbenchmark)
- E54 [2026-11, gfx950 (MI355X), HIP 7.15, N=21 rounds × 30 launches per arm, rotated, Bonferroni 95% t, A/A per group; rocprofv3 counters] HIP C-store microbenchmark, one 64×64 bf16 tile per workgroup, C 64 or 512 MiB, with or without operand reads, same bytes at 2–16 B per lane, only the cache bits differing; over the arms whose A/A resolved, `nt` against the default +41.87% to +187.28% at 2 B, −38.22% to +30.01% at 4 B; `sc0` within ±1.4% at every width and size. L2 write requests to memory at 2 B: default 1049937, `sc0` 1048576, `nt` 2453516, `sc1` 2097152 (none of 64 B)
- E56 [2026-11, gfx950 (MI355X), HIP 7.15, N=21 rounds per condition, paired ratios, A/A 0.2–2.0%, cold and graph-hot, XCD read back with `HW_REG_XCC_ID`] only the partial store's cache bits changed, `sc1` against aux 0: separate reduce kernel on the writers' XCD −4.75 to +1.50%, on another XCD −6.79 to +1.41%; the last-arriving workgroup reducing in the same kernel, writers and reducer on one XCD −23.34 to −28.01% (bf16 split-K GEMM in HIP, N=1024, K=8192, 16 splits, m 64 and 128)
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
- E68 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; LDS write counts from the final ISA; run again on a second GPU] CShuffle fed in the natural operand order (64 `ds_write_b16` per wave) over the swapped order (8 `ds_write2_b64`): m=8 / 64 / 128 / 256 0.9995 / 1.0015 / 1.0049 / 1.0049, m=893 1.0144, m=2732 1.0224, m=16384 1.0190 (bf16 GEMM N=7168, K=1536) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_1.py
- E69 [2026-11, gfx950 (MI355X), HIP, N=3, 5 launches per process at 1 and 8 workgroups of 256 threads per CU, every output word compared with a build with 5 wait states, `s_nop` counted in the device ISA, run again on a second GPU] asm `v_cvt_pk_bf16_f32` → `v_permlane16_swap_b32` with no wait state: 0.191 / 0.190 of the words wrong with the cvt writing SRC0, 0.192 / 0.189 writing VDST (1 / 8 workgroups per CU); 0 with 2 wait states; a `v_mov_b32` reading the swap's results with none: 0; compiled HIP, the compiler's cvt then a swap: 1 `s_nop` before the intrinsic, 0 before the asm swap, 0 words wrong in both (HIP microbenchmark) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_6.py
- E70 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0 and HIP, N=3, `s_nop` counted in the final ISA; time with the ruler of E58; run again on a second GPU] all swaps first against interleaved, packed row merge with intrinsic swaps: `s_nop` 19 / 12 (m=893), 57 / 51 (m=2732), 21 / 16 (m=16384) with 16 / 20 / 32 `v_permlane16_swap`; interleaved over all swaps first 0.9927 / 1.0034 / 1.0154 (bf16 GEMM N=7168, K=1536); HIP, 8 cvt-swap-store groups: 1 `s_nop` in either order with intrinsics, 8 with a hard-coded `s_nop 1`, 0 with asm swaps check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_8.py
- E71 [2026-11, gfx950 (MI355X) host, FlyDSL ?, N=3, CPU: fp32 accumulation in the MFMA's order against an fp64 reference, 3 seeds per place, run again on a second host] SNR lost by truncating the f32 accumulator to bf16 instead of round-to-nearest-even: 5.983 / 5.993 / 5.987 dB at K=128 / 1536 / 7168 with normal inputs, 5.955 / 6.033 / 6.016 dB with positive uniform inputs (bf16 GEMM outputs, m=256, N=512) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_3.py
- E72 [2026-11, gfx950, FlyDSL ?, N=3, LLVM assembler acceptance, run again on a second host] odd-based VGPR tuples rejected for MUBUF x2 / x3 / x4 stores, MUBUF x2 loads, global x2 stores and `ds_write_b64`, even-based accepted check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_4.py
- E73 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; no-store control with the store behind a branch on a workgroup id never launched; run again on a second GPU] C staged through LDS, 8-wave tiles: store cost (after-loop store minus no-store, share of the after-loop kernel) 24.75% (N=3584 K=512 m=2048, 128×224), 27.71% (m=4096, 256×224), 28.54% (N=7168 K=512 m=4096, 256×224), 8.794% (N=3584 K=2048 m=4096), 17.55% (N=3584 K=512 m=1024, 128×224); share of it the overlap recovers 22.24 / 28.45 / 29.65 / 31.97 / 5.523%; overlap gain over one K block's time 58.35 / 87.26 / 94.54 / 98.46 / 9.489%; after-loop store over the double-buffered overlap 1.0584 / 1.0855 / 1.0923 / 1.0289 / 1.0099 (the last tie in one of 3 runs); 128×128 4-wave tile at m=1024 0.9880; single over double buffer 1.0147 (m=2048) (bf16 GEMMs) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_1.py
- E74 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `v_cndmask_b32` and instructions counted in the final ISA; time with the ruler of E58; run again on a second GPU] N passed at run time; per sub-tile / hoisted: `v_cndmask_b32` 2 / 2 (m=21, 1 sub-tile), 4 / 3 (m=35, 2), 6 / 4 (m=70, 3), 4 / 1 (m=64, 4), 8 / 1 (m=128, 8); instructions 321 / 321, 664 / 663, 769 / 755, 851 / 841, 1374 / 1336; time per sub-tile over hoisted 1.0004 / 0.9998 / 0.9985 / 1.0014 / 1.0003; outputs bit-exact (bf16 GEMM N=7168, K=512) check: checks/gemm__epilogue__06_6_bounds_without_per_column_masks/check_1.py
- E75 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58, run again on a second GPU] SiLU fused minus bare GEMM against a standalone SiLU pass: m=512 1.212 against 4.715 µs (0.259), m=2048 4.163 against 8.568 (0.486), m=8192 13.65 against 23.58 (0.579), m=16384 44.3 against 41.32 (1.071); GEMM then SiLU over fused 1.4216 / 1.2311 / 1.1594 / 0.9487 (bf16 GEMM N=3072, K=1024, one workgroup per CU, tiles 64×96 / 128×192 / 256×192 / 256×256) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_3.py
- E76 [2026-11, gfx950 (MI355X), HIP, N=3, the ruler of E58, run again on a second GPU] 4-wave sleep kernels with set static LDS and arch + AGPR registers, 512 workgroups: 16 KiB with 128 + 128 over the same at 256 workgroups 1.0026; against it, 80 KiB 0.9999, 256 + 0 0.9999, 64 + 192 1.0001; 81 KiB 1.9433, 96 KiB 1.9528, 136 + 128 1.9479, 64 + 200 1.9481 check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_2.py
