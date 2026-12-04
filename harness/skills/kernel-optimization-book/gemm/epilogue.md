---
title: "GEMM — the epilogue: what a C store costs on gfx950 and how to make it cheaper"
kind: topic
lever: gemm_epilogue
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [large-M, "M 256-4096 (bf16)", beta-accumulate, fused-epilogue]
flydsl: 0.3.2
basis: measured N=3 (flushed CUDA-graph kernel time, rerun on a second GPU); Unverified records are field runs
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp8_kernel.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bmm_bf16_one_launch.md
  - cases/fp8_paged_mqa_logits.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# The GEMM epilogue

> "GH" is `primus_turbo/flydsl/utils/gemm_helper.py`; "FP8"/"FP4"/"MX8" the dense kernels under
> `primus_turbo/flydsl/gemm/` (Primus-Turbo `7615a5a2`). "PS" and "A16" are FlyDSL's `kernels/gemm/preshuffle_gemm.py`
> and `kernels/gemm/gemm_a16w16_gfx950.py`.

## Route here when
- The C store, a beta=1 read-back or a fused activation/quantization takes a visible share of the kernel.
- Choosing a store width, a cross-lane reorder, or an LDS-staged (CShuffle) epilogue.
- An occupancy-1 kernel has an epilogue nothing overlaps.

## 1. The facts that set the price

- **MFMA output layout.** With A first, a lane of a 16×16 accumulator holds 4 rows of one column: a naive bf16 store
  writes **32 B per request**. With B first a lane holds 4 adjacent columns (8 B). Read the operand order first.
- **Runs past 64 B gain nothing; wider instructions still pay from 16 MiB of C.** *(field, E58)* 32 B runs took
  8.4–9.0% longer than 64 B at 64–512 MiB, none at 2–16 MiB; paired dwords took 4.1–6.1% longer than `dwordx2` and
  6.5–11.1% longer than `dwordx4` at 16–64 MiB. From 16 MiB, use the widest instruction the layout allows.
- **C column blocks start and end on 128 B lines; C's base is line-aligned.** *(field, E59)* A 144 B pitch cost 12–13%
  at 16 MiB and 181–182% at 512 MiB; 16 B off the lines 24% at 64 MiB. In a GEMM, C 16 B off cost 52% at m=4096
  *(field, E60)*. Prefer 64, 128 or 256 bf16 columns (72 or 96 put edges mid-line), or an aligned block plus a strip;
  a sliced or offset C view is not aligned.
- **Pairing cuts requests only on 16-wide fragments, and saves instructions on both.** *(field, E58)* Scalar stores
  took 11–34% longer than paired on 16-lane runs at 16–512 MiB, 34% on 32-lane runs at 16 MiB. Pair 32-wide fragments
  too at 16–64 MiB.

## 2. Decide whether the store matters before changing it

Three ablations: (1) **delete the whole store** (total cost); (2) same bytes, fewer segments (request cost); (3) same
segments, fewer VALU (issue cost). Delete without deleting the work: feed the data to an empty side-effect inline
asm, fill C with NaN and check it stays NaN. Every arm writes the same bytes to the same rows. *(field, E62)* On a bf16
GEMM (1) took 5.0–8.3% off and (3) showed no difference: the store cost its bytes, not its VALU.

Deleting only the final C store (LDS staging kept) took this share off *(field, E61)*:

| N, K | m=256 | m=512 | m=1024 | m=2048 | m=4096 |
|---|---|---|---|---|---|
| 2048, 2048 | 4.7% | 5.1% | | 6.6% | 8.3% |
| 3584, 512 | no difference | | 15.8% | 10.7% | 9.9% |
| 6144, 1536 | 4.0% | | | | 7.1% |
| 7168, 512 | 8.8% | 10.8% | 14.0% | | 10.9% |

It is the most store work can return. The share grows as K steps per tile fall (K=4096 on N=3072: 2.7–4.0%
*(field, E63)*). At m ≤ 512 or an unlisted shape, measure the deletion first.

## 3. Store classes, from free to expensive

FlyDSL's two ends (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §7)): a **direct store** from the MFMA layout,
and **CShuffle** (accumulators to LDS row-major, re-read as `(MLane=8, NLane=32)` after a barrier, 4-element vector
stores). Turbo keeps one class per technique between them (GH:778-1525). Start from the cheapest class reaching the
64 B floor, then race CShuffle.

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
- **First try making the reorder an address change.** When the output column is B's slow axis (NT), permute B's rows
  in the G2S fill: in each `2W`-row block, LDS row `W·t + m` takes global row `2·m + t` (GH:266; a perfect shuffle,
  not an involution). The LDS swizzle and the reader do not change; C goes out as dwords for free. *(field, E64)*
  2.0–2.7% at m 2048–4096 on N=2048, K=2048; *(field, E89)* 17% at m=128 on N=7168, K=512 (8 K steps). Fewer K steps
  per tile, larger gain. Against an LDS-staged store, race.
- **When the output column is the fast axis (NN/TN), use the row merge**: transpose reads move only whole 4-element
  or 8-byte pieces (`../attention/lds.md` §3). *(field, E65)* One `permlane16_swap` per pair and a 16 B store took 6.3%
  off an 8 B register store at m=893 and 21% at m=16384 (N=7168, K=1536). Swapping packed or f32 values made no
  difference: store width decides, not swap count.
- **An LDS round trip is not a loss by itself.** *(field, E65)* On that GEMM CShuffle beat the packed row merge by
  5.4–6.5% from m=2732. Against a direct store already made contiguous by the row-permuted feed, no difference
  *(field, E90)*. Check the tile's C fits LDS (N=7168, K=512, m ≤ 2048: 180224 B against 163840 B, direct only).
- **Race CShuffle at every tile width, not only `tile_n ≥ 128`**, and name the direct store raced. *(field, E66)* The
  8 B register store took 9.1% longer at m=893 and 38% at m=16384; no difference on 32-column tiles. At K=768 it took
  69% longer at m=16384 *(field, E67)*. Measure at the largest m served.
- **Feeding CShuffle, swap the MFMA operands** (B first): one 8 B LDS write per fragment (64 `ds_write_b16` → 8
  `ds_write2_b64` per wave), no cross-lane op. Take it for the writes saved; time was about even *(field, E68)*.

**Instruction-level rules for cross-lane stores**
- **A `permlane16_swap` needs 2 wait states after a VALU write to its VDST or its SRC0** (SRC0 not listed in CDNA4 ISA
  Table 11, `../hardware/gfx950/cdna4/ch04_program_flow_control.md`). *(field, E69)* With none, 19% of the words were
  wrong. FP4:500-502's cvt → asm swap → `buffer_store` needs an `s_nop 1`. Only `permlane16_swap` was tested.
- **Use the `llvm.amdgcn.permlane16.swap` / `permlane32.swap` intrinsics, not inline asm**: the hazard recognizer
  cannot see asm *(field, E69)*.
- With intrinsics, issue order does not reduce `s_nop`s and the order showed no time difference *(field, E70)*; judge by
  time, not `s_nop` count.
- **Never store the high half of an f32 accumulator as bf16**: truncation costs 5.96–6.03 dB SNR *(field, E71)*. Convert
  with `v_cvt_pk_bf16_f32`; store the high half with `buffer_store_short_d16_hi` where available.
- On gfx950 a multi-dword VGPR tuple (MUBUF x2–x4, global stores, `ds_write_b64`) must start at an even VGPR
  *(field, E72)*; in inline asm let the compiler allocate tuples.

In FlyDSL: `../flydsl/gemm.md` § epilogue §3.

## 4. Overlap the store with the last MFMAs

At one wave per SIMD nothing overlaps the epilogue unless it sits in MFMA shadows.
- **8-wave.** Store quadrants c00/c01 between the last iteration's c10/c11 MFMAs (FP8:383-400). MXFP8 laps two
  quadrants; "past 2 the store temporaries outlive an MFMA pair and VGPRs spill" (`_MX_EPI_LAP`, MX8:91-93).
- **Last K slice, one row group at a time**, each group's store (staged in the freed LDS stage) under the next group's
  MFMAs. Gain is bounded by one K block's MFMA time and by the store cost: measure both first (no-store control behind
  a never-taken branch; K block = no-store time / (K/64)). *(field, E73)* The store was 25–29% of the kernel at K=512,
  the overlap recovered 22–32% of it, 5.5–8.4% off; none with fewer workgroups than CUs. Race per m bucket.
- **Keep the store out of a G2S phase by default; race the other placement.** One in-order `vmcnt` covers loads and
  stores, so an in-flight store delays operand waits unless counted. FP4 stores in a peeled tail with no fills, paced
  at `_CRATE` lines per MFMA (FP4:776, 1095-1233, 1745); dead accumulators become pack registers (`acc_dead`, FP4:679).
  - *(field, E79)* Deferring the last LDS-staged C pass into the next tile's K loop (exact `vmcnt`) took 5.6% off at
    m=6144 on a persistent N=28672 GEMM, 2.0% longer at m=4096, and nothing at most m. Race it per m bucket where the store is large; carry
    the pass in LDS (in registers it spilled).
- The trailing `s_nop` pad after asm MFMAs costs no measurable time *(field, E91)*; keep it.

## 5. Cache policy on the store

- **C is write-once: race `sc1` (aux=16) and `nt` (aux=2) against the default per M bucket**, and again after the loop
  changes. The winner flips with M inside one kernel. Turbo stores `nt` to protect the L2 band (FP8:72-73).
  - *(field, E21)* N=1536, K=128: `sc1` beat the default by 8.0% at m=893 and 15.8% at m=16384, and `nt` by 42.6% there.
  - *(field, E22)* N=3072, K=512, m ≥ 35107: `sc1` and `nt` both beat the default by 2.5–3.6%.
  - *(field, E80)* decode N=7168, K=512: `sc1` 5.0% off at m=64.
  - *(field, E81)* decode N=28672, K=512: the sign follows the tile; `sc1` 5.7% and `nt` 5.0% off at m=128.
  - *(field, E82, E83, E85)* N 3584–7168: `sc1` beat the default up to 11.0%; `nt` vs `sc1` varies per bucket.
  - *(field, E84)* persistent N=28672 head store: default 4.3–8.9% slower than `sc1`; keep it off the default.
  - *(field, E86, E77)* N=2048 with 4 B stores, and narrow N=256: no policy beat the default. N 64–128 not raced.
- **Leave `sc0` (aux=1) out of the race**: no difference from the default wherever timed *(field, E82, E86, E87)*.
- **Sub-line stores (2–4 B per lane): start from the default and race** *(field, E87)*; a HIP microbenchmark had `nt`
  at 4 B from 38% faster to 30% slower (§ Unverified records).
- Turbo uses system scope `sc0|sc1|nt` (aux=19) only for a beta=1 burst too large for L2, from 26 MiB of C
  (`_cstore_aux`, FP8:74-77, 1885); its MXFP8 GEMM races `nt` at a 1% margin (MX8:968-974).
- **Do not mark a quantization kernel's data store `nt` unraced.** *(field, E88)* `nt` on the 16 B FP8 data store cost
  13.7% at 16384 tokens and never won; on the E8M0 scales no difference.
- **Do not cache split-K partials (aux 0) when a tile's splits can run on different XCDs and fold in the same kernel**:
  the folder reads stale partials. *(field, E78)* aux 0 gave SNR 3.7–10.8 dB; `sc1` or `sc0|sc1` (aux 16/17) were right
  and equal; adding `nt` lost 5.1–7.8%. With all splits on one XCD the partials can stay local (`small_m.md` §4,
  Where the fold runs): race placement and scope together.

In FlyDSL: `../flydsl/gemm.md` § epilogue §5.

## 6. Bounds without per-column masks

- Rebase the C descriptor per row band in i64, pin base and `num_records` with `readfirstlane`
  (`make_row_band_resource`, GH:2010); a band with 0 records drops a column span. Row-merge and whole-line classes
  need `N % tile_n == 0` (`col_safe`, GH:1012, GH:1189); quad/fold and pair classes mask per run (GH:1312, GH:1086).
- Bounding by an out-of-range offset select: select the sub-tile-independent part, then add the row delta.
  *(field, E74)* Per sub-tile it multiplies `v_cndmask_b32` (1 → 8 at 8 sub-tiles); no time difference, but free VALU.
  Count the selects in the shipped ISA (a literal N may fold them away).
- One descriptor per tensor per tile; carry compile-time row offsets in the offset.

In FlyDSL: `../flydsl/gemm.md` § epilogue §6.

## 7. beta = 1 (accumulate into C)

- Pipeline the read-back: load quadrant i+1 while quadrant i's store is in flight (`_store_quadrants`, GH:1528). Add
  in f32, round once.
- **Race against a scratch output**: a build that runs the kernel accumulates into the caller's C twice. Turbo races at
  beta=0 and rebuilds the winner with accumulate (FP8:3008-3027).
- A persistent kernel repeating its last tile for leftover ids double-accumulates at beta=1: one tile per workgroup.

In FlyDSL: `../flydsl/gemm.md` § epilogue §7.

## 8. Fused epilogues (activation, GLU, quantization)

- **Price the fusion before tuning inside it.** Tax = fused kernel − same-shape bare GEMM from one trace (same symbol:
  group by `vgpr_count`, `lds_size`, grid), then compare with the unfused chain. *(field, E75)* A SiLU tax over a
  standalone pass ran from 0.26 at m=512 to 1.08 at m=16384, where fused was slower. Time fused, bare and bare + pass
  at each new shape.
- **A static VALU count is not a diagnosis**; change the instructions and time. *(field, E29)* 8 extra FMAs per K step
  (3.4% more instructions) cost 4.9% at m=512 and nothing at m ≥ 8192.
- **Measure how much VALU the main loop hides before moving work in**: N dependent FMAs per K step with a side-effect
  sink, N = 0, 8, 16, 32. *(field, E30)* 32 cost 18.8% at m=512, 3.6% at m=16384; compiler-placed FMAs cost the same or
  less. Measure at the smallest tile shipped.
- **Occupancy 2 for 4-wave workgroups needs LDS ≤ 80 KiB and arch + AGPR ≤ 256 per wave.** *(field, E76)* 81 KiB or
  136 + 128 registers took 1.94–1.95×.
- **Make fused operands meet in one lane.** For GLU (B = gate‖up, `[2I, K]`) point the second B pool at the *up* band,
  `I` rows further: `gate[m, j]` and `up[m, j]` land in the same lane and fragment (FP4:2281-2283,
  `gemm_mxfp4_glu_quant_flydsl_kernel`).
- Turbo's fused GLU/dGLU + MXFP4 quantization epilogues are bit-exact with the standalone quantizer
  (`primus_turbo/flydsl/utils/gemm_epilogue_helper.py`).

## Related
`mainloop.md` · `datapath.md` · `schedule_and_locality.md` · `autotune.md` · `correctness.md`

## Unverified records

Recorded once on kernels outside this repository; measure before acting.

- §1. At the power cap a deleted store saved wall time, not clock, on one kernel *(field, E49)* and nothing on another
  *(field, E6)*. Price store changes with `TCP_TCC_WRITE_REQ` plus paired timings.
- §2. Only (1) moving means the store is byte-bound. *(field, E7)* Grouped MXFP4: (1) −17.7% to −20.3%, (2) +0.8%,
  (3) −0.5%; a probe that cut segments also cut bytes about 6×, a false request win.
- §2. *(field, E8, E9)* The best epilogue does not carry across shape families: a permlane wide store optimal on dense
  8192²×4096 was 0.7–4.1% slower on a grouped GEMM with 5888 B rows.
- §4. **Whole loop.** Hand the last phase's MFMAs back as SSA values (`mainloop.md` §3) and store each row-tile after
  the *next* one's MFMAs; distance 1 was best *(field, E20)*. Put `sched_barrier(0)` before each store group and
  trailing `s_nop`s, or a VALU reads a stale accumulator *(field, E57)*; a passing HIP test does not show the pad can
  go *(field, E53)*.
- §5. *(field, E54)* HIP C-store microbenchmark: `nt` cost 42–187% at 2 B per lane, ranged 38% faster to 30% slower at
  4 B; `sc0` within ±1.4%. *(field, E32)* A dense MXFP4 GEMM whose A and B fit the LLC and C did not: `nt` won all 10
  shapes by up to 6.4%; *(field, E34)* another such GEMM showed no policy spread, so LLC fit alone does not predict it.
- §5. *(field, E24)* `nt` on byte-granular E8M0 scale stores cost 15–40% in MXFP8 casts.

## Evidence

"Turbo" is Primus-Turbo. Unless stated, "the ruler of E58" lines were rerun on a second GPU.

- E6 [2026-09, gfx950, FlyDSL 0.2.2, N=?, same-process wall probe, 1400 W cap, arms' clocks not read] deleting the whole epilogue moved wall by 0% ± 1 pp on four cells (bal/B8 +1.53%, B24 −0.36%, B32 +0.36%); a row-merge store change (`TCP_TCC_WRITE_REQ` −48.89%) read about +0.1% on the geomean, below the 0.35–0.8% resolution (gpt-oss-20b grouped fp8 tensorwise GEMM, non-persistent)
- E7 [2026-08, gfx950, FlyDSL ?, N=?, per-tile time from a 6-point K-sweep fit t_tile = F + n·P and the probe's TF/s at K=2944, all arms in one run] deleting the C store: F 7.943 → 2.598 µs, 4.87 µs = 20.3% of the tile (probe 3721.7 → 4672.2 TF/s); same bytes and rows with write segments 4 → 1: +0.8%; 254 `v_accvgpr_read` + 254 `cvt_pk` removed with all 256 stores kept: −0.5%; a segment probe that folded four rows into one read −2.58 µs but wrote ~6× fewer bytes; a later step's counter run deleting the whole store read 579.2 → 476.5 µs (−17.7%) (gpt-oss MXFP4 grouped GEMM, NT forward, G=32)
- E8 [2026-07, gfx950, FlyDSL ?, N=?, time FlyDSL ÷ AITER, lower is faster] at 8192²×4096 the permlane16_swap + dwordx4 store (TACCW) read 0.998 against 1.039 for the default store (Turbo MXFP4 4-wave dense GEMM, 16 KB output rows; unverified, first recorded 2026-07-05)
- E9 [2026-08, gfx950, FlyDSL ?, N=?, ruler not stated] the TACCW wide store was 0.70–1.34% slower; in the next run `store_tacc_wide` read +4.1% slower in the NT probe of E7 (gpt-oss MXFP4 grouped GEMM, NT, G=32, M=131072, N=2944/5760, 5888 B output rows)
- E20 [2026-08, gfx950, FlyDSL ?, N=?, same-process probe, 3 + 3 alternating reps] each row-tile's store after the next row-tile's MFMAs: distance 1 down +1.03 / +1.12 / +0.92%, gate_up +0.95 / +0.72%; distance 2 +0.07 / +0.75 / +0.92%; distance 4 +0.62%; store cost 8.31% (gate_up) and 10.16% (down) (gpt-oss-20b grouped fp8 tensorwise weight-gradient GEMM, G=32, per-expert M=4096, 32 K-blocks per tile)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; default over `sc1`, `nt` over `sc1`, `nt` over default: m=16 1.0245 / 1.0242 / 0.9997, m=893 1.0799 / 1.0617 / 0.9831, m=16384 1.1580 / 1.4263 / 1.2317 (bf16 GEMM N=1536, K=128) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_1.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; default over `nt`, default over `sc1`, `sc1` over `nt`: m=35107 1.0248 / 1.0359 / 0.9893, m=342073 1.0313 / 1.0311 / 1.0002 (bf16 GEMM N=3072, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_1.py
- E24 [2026-09, gfx950, FlyDSL ?, N=?, ruler not stated; the month is the commit's] a non-temporal hint on the byte-granular E8M0 scale stores cost −15 … −40% across the thirteen production casts (Turbo MXFP8 dual-cast quantization kernels, `mxfp8_quant_flydsl.py`; Primus-Turbo d522ee0a (Primus-Turbo#505))
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 2 / 8 dependent FMAs per K step in the K loop (side-effect asm) over none: m=512 1.0061 / 1.0489, m=2048 1.0050 / 1.0221, m=8192 1.0037 / 1.0127, m=16384 1.0036 / 1.0098; 2 per K step about 0.9% and 8 about 3.4% more static instructions (bf16 GEMM N=3072, K=1024, one workgroup per CU, 256 / 256 / 512 / 768 tiles) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_1.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 8 / 16 / 32 dependent FMAs per K step over none: m=512 1.0489 / 1.0886 / 1.1877, m=2048 1.0221 / 1.0393 / 1.0557, m=8192 1.0127 / 1.0240 / 1.0290, m=16384 1.0098 / 1.0193 / 1.0356; compiler-placed 8 / 32: 1.0369 / 1.1440, 1.0149 / 1.0402, 1.0122 / 1.0254, 1.0085 / 1.0268; cycles per added FMA at 2.4 GHz, FMAs 3–8: 7.300 / 5.924 / 4.775 (m=512 / 2048 / 8192), FMAs 17–32: 6.357 / 2.090 / 0.970 / 3.981 (bf16 GEMM N=3072, K=1024, one workgroup per CU, tiles 64×96 / 128×192 / 256×192 / 256×256, 16 K steps) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_1.py
- E32 [2026-09, gfx950, FlyDSL ?, N=1, 18-shape tuning score, one run per arm, 8 unchanged shapes as control] C store policy on the 10 shallow-K shapes (K ≤ 6144) set to aux 1 (`sc0`, without `nt`) or aux 0 (default write-back) instead of `nt`: all 10 slower in both arms, worst QKV_dgrad −6.42% / −5.17%, out_proj_fwd −3.56% / −3.24%; A (67 MB) + B (8 MB) fit the 256 MB LLC, C (268 MB) does not (Turbo MXFP4 dense NT GEMM, a GEMM tuning run over 18 shapes; reported 2026-09-26)
- E34 [2026-09, gfx950, FlyDSL ?, N=2, `us_min` per arm, ABBA twice, FlyDSL disk cache cleared before each value, each arm's stores checked in the ISA dump] all eight `sc0`/`nt`/`sc1` combinations (aux 0–3, 16–19) of the folded C stores: linear1_fwd 0.4440–0.4465 ms, a 0.56% spread, against 2.0% between the aux=2 default's own two reads; linear2_dgrad 0.64% spread (Flux MXFP4 dense GEMM, 16384×21504×3072 and 16384×15360×3072)
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=40 probe rounds per shape plus 6 s sustained segments per arm, in-process event timing, A/A 0.57%, sclk read from sysfs, power cap 1400 W] bf16 GEMM, M=N=8192, 256×128×64 tiles, the C store kept in a branch never taken: deleting it, K=1024 −22.74%, sustained clock 0.909–0.911× the store arm's; K=4096 −6.63%
- E53 [2026-11, gfx950 (MI355X), HIP 7.15, N=20 launches at 1 and 10 at 3–5 workgroups per CU per kernel, every element checked exactly, wait states from the device ISA] 18 kernels whose `v_mfma_f32_32x32x16_bf16` accumulators a VALU add reads: the compiler padded builtin MFMAs' reads to at least 12 wait states, asm MFMAs' to as few as 1; 0 wrong elements in every kernel and launch, the 1-wait-state reads included (HIP microbenchmark)
- E54 [2026-11, gfx950 (MI355X), HIP 7.15, N=21 rounds × 30 launches per arm, rotated, Bonferroni 95% t, A/A per group; rocprofv3 counters] HIP C-store microbenchmark, one 64×64 bf16 tile per workgroup, C 64 or 512 MiB, with or without operand reads, same bytes at 2–16 B per lane, only the cache bits differing; over the arms whose A/A resolved, `nt` against the default +41.87% to +187.28% at 2 B, −38.22% to +30.01% at 4 B; `sc0` within ±1.4% at every width and size. L2 write requests to memory at 2 B: default 1049937, `sc0` 1048576, `nt` 2453516, `sc1` 2097152 (none of 64 B)
- E57 [2026-08, gfx950, FlyDSL ?, N=1 run per arm, SNR against an fp32 reference, elements compared with the unpeeled kernel] last K block peeled out of the whole-loop asm, C stores after the asm MFMAs with no `sched_barrier(0)` or `s_nop` pad: 43.05–47.35 dB against 54.24 dB unpeeled, only the last-closed row-tiles wrong; with both, 54.24 dB and bitwise equal at a distance of 16 and 32 MFMAs (gpt-oss-20b grouped fp8 weight gradient, G=4 groups of 4096 tokens)
- E58 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] time ratios, C 2 / 16 / 64 / 512 MiB: at equal instruction count 32 B over 64 B runs 0.9994 / 1.0055 / 1.0837 / 1.0899; 64 B over 128 B runs 0.9999 / 0.9999 / 0.9743 / 1.0184 (paired dword) and 1.0003 / 0.9982 / 0.9553 / 1.0172 (`dwordx4`); `dwordx2` over paired dword 0.9995 / 0.9603 / 0.9426 / 0.9721, `dwordx4` over paired dword 1.0047 / 0.9004 / 0.9388 / 0.9662 (same bytes); scalar over paired, 16-lane runs 0.9986 / 1.3445 / 1.3156 / 1.1127, 32-lane runs 0.9991 / 1.3370 / 1.1828 / 1.0398 (store-only kernel writing bf16 C at a 4096 B row pitch) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_1.py
- E59 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] time ratios, C 2 / 16 / 64 / 512 MiB: 128 B blocks at a 144 B pitch over a 128 B pitch 1.0485 / 1.1198 / 1.7888 / 2.8208 (paired dword) and 1.0630 / 1.1281 / 1.8353 / 2.8114 (`dwordx4`); contiguous 128 B blocks shifted 16 B off the lines over aligned 1.0462 / 1.0289 / 1.2381 / 1.5956 (store-only kernel of E58) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_1.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] C base 16 B off the 128 B lines over line-aligned: m=512 1.0470, m=4096 1.5180, m=16384 1.1429 (bf16 GEMM N=3072, K=1024, one workgroup per CU, 96- / 192- / 256-column tiles, C 3 / 24 / 96 MiB) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_3.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] intact over C-store-deleted (the store's data fed to an empty side-effect asm, LDS staging kept, a NaN-filled C left untouched): N=2048 K=2048 m=256 / 512 / 2048 / 4096 1.0493 / 1.0538 / 1.0711 / 1.0903; N=3584 K=512 m=256 / 1024 / 2048 / 4096 1.0178 / 1.1874 / 1.1203 / 1.1100; N=6144 K=1536 m=256 / 4096 1.0418 / 1.0761; N=7168 K=512 m=256 / 512 / 1024 / 4096 1.0959 / 1.1212 / 1.1626 / 1.1228; share = 1 − deleted / intact (bf16 GEMMs) check: checks/gemm__epilogue__02_2_decide_whether_the_store_matters_befor/check_1.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] m=512 / 2048 / 4096: intact over C-store-deleted 1.0531 / 1.0746 / 1.0904; intact over the same stores of constant zero with no conversion or packing 1.0034 / 1.0057 / 1.0131 (bf16 GEMM N=2048, K=2048, 4 B paired stores) check: checks/gemm__epilogue__02_2_decide_whether_the_store_matters_befor/check_2.py
- E63 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] C stored over C store dropped by an out-of-range offset: K=1024 m=512 / 4096 / 16384 1.0953 / 1.1455 / 1.0816; K=4096 1.0280 / 1.0422 / 1.0319 (bf16 GEMM N=3072, one workgroup per CU, C 3 / 24 / 96 MiB) check: checks/gemm__epilogue__01_1_the_facts_that_set_the_price/check_2.py
- E64 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 2 B stores from an in-order B fill over 4 B paired stores from a row-permuted fill: m=512 / 1024 / 2048 / 4096 1.0085 / 1.0079 / 1.0207 / 1.0277 (bf16 GEMM N=2048, K=2048, tiles 64×64 / 128×64 / 128×128 / 256×128) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_2.py
- E65 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; instruction counts from the final ISA] m=256 / 893 / 2732 / 16384 (128×128, 128×128, 160×256 and 256×256 persistent 8-wave tiles): f32 over packed row merge 1.0009 / 1.0008 / 1.0003 / 1.0000; 8 B per-fragment register store over packed row merge 1.0388 / 1.0676 / 1.1239 / 1.2718; CShuffle over packed row merge 0.9973 / 0.9787 / 0.9459 / 0.9347; CShuffle over the 8 B register store 0.9601 / 0.9167 / 0.8417 / 0.7349; at m=893 16 against 32 `v_permlane16_swap` and 12 against 4 `s_nop` (packed, f32) (bf16 NT GEMM N=7168, K=1536, its epilogue rebuilt as each arm, all ending in 16 B stores but the 8 B arm) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_7.py
- E66 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 8 B per-fragment register store over CShuffle (16 B stores): m=8 (16×32) 0.9927, m=64 (64×32) 1.0083, m=128 (64×64) 1.0204, m=256 (128×128) 1.0336, m=893 (128×128) 1.0911, m=2732 (160×256) 1.1952, m=16384 (256×256) 1.3755 (bf16 GEMM N=7168, K=1536) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_1.py
- E67 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 8 B per-fragment register store over per-wave LDS staging with 16 B stores: m=6144 1.1888, m=9397 1.1989, m=16384 1.6867 (bf16 GEMM N=7168, K=768, 256×256 persistent tiles) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_10.py
- E68 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; LDS write counts from the final ISA] CShuffle fed in the natural operand order (64 `ds_write_b16` per wave) over the swapped order (8 `ds_write2_b64`): m=8 / 64 / 128 / 256 0.9996 / 1.0016 / 1.0045 / 1.0055, m=893 1.0142, m=2732 1.0194, m=16384 1.0200 (bf16 GEMM N=7168, K=1536) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_1.py
- E69 [2026-11, gfx950 (MI355X), HIP, N=3, 5 launches per process at 1 and 8 workgroups of 256 threads per CU, every output word compared with a build with 5 wait states, `s_nop` counted in the device ISA, run again on a second GPU] asm `v_cvt_pk_bf16_f32` → `v_permlane16_swap_b32` with no wait state: 0.193 / 0.190 of the words wrong with the cvt writing SRC0, 0.192 / 0.190 writing VDST (1 / 8 workgroups per CU); 0 with 2 wait states; a `v_mov_b32` reading the swap's results with none: 0; compiled HIP, the compiler's cvt then a swap: 1 `s_nop` before the intrinsic, 0 before the asm swap, 0 words wrong in both (HIP microbenchmark) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_6.py
- E70 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0 and HIP, N=3, `s_nop` counted in the final ISA; time with the ruler of E58] all swaps first against interleaved, packed row merge with intrinsic swaps: `s_nop` 19 / 12 (m=893), 57 / 51 (m=2732), 21 / 16 (m=16384) with 16 / 20 / 32 `v_permlane16_swap`; interleaved over all swaps first 0.9929 / 1.0031 / 1.0155 (bf16 GEMM N=7168, K=1536); HIP, 8 cvt-swap-store groups: 1 `s_nop` in either order with intrinsics, 8 with a hard-coded `s_nop 1`, 0 with asm swaps check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_8.py
- E71 [2026-11, gfx950 (MI355X) host, FlyDSL ?, N=3, CPU: fp32 accumulation in the MFMA's order against an fp64 reference, 3 seeds per place, run again on a second host] SNR lost by truncating the f32 accumulator to bf16 instead of round-to-nearest-even: 5.983 / 5.993 / 5.987 dB at K=128 / 1536 / 7168 with normal inputs, 5.955 / 6.033 / 6.016 dB with positive uniform inputs (bf16 GEMM outputs, m=256, N=512) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_3.py
- E72 [2026-11, gfx950, FlyDSL ?, N=3, LLVM assembler acceptance, run again on a second host] odd-based VGPR tuples rejected for MUBUF x2 / x3 / x4 stores, MUBUF x2 loads, global x2 stores and `ds_write_b64`, even-based accepted check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_4.py
- E73 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58; no-store control with the store behind a branch on a workgroup id never launched] C staged through LDS, 8-wave tiles: store cost (after-loop store minus no-store, share of the after-loop kernel) 24.57% (N=3584 K=512 m=2048, 128×224), 27.79% (m=4096, 256×224), 28.64% (N=7168 K=512 m=4096, 256×224), 8.94% (N=3584 K=2048 m=4096), 17.50% (N=3584 K=512 m=1024, 128×224); share of it the overlap recovers 22.32 / 28.48 / 29.50 / 31.79 / 5.50%; overlap gain over one K block's time 58.29 / 87.55 / 94.50 / 99.80 / 9.22%; after-loop store over the double-buffered overlap 1.0584 / 1.0863 / 1.0921 / 1.0293 / 1.0096; 128×128 4-wave tile at m=1024 0.9876; single over double buffer 1.0141 (m=2048) (bf16 GEMMs) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_1.py
- E74 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `v_cndmask_b32` and instructions counted in the final ISA; time with the ruler of E58] N passed at run time; per sub-tile / hoisted: `v_cndmask_b32` 2 / 2 (m=21, 1 sub-tile), 4 / 3 (m=35, 2), 6 / 4 (m=70, 3), 4 / 1 (m=64, 4), 8 / 1 (m=128, 8); instructions 321 / 321, 664 / 663, 769 / 755, 851 / 841, 1374 / 1336; time per sub-tile over hoisted 1.0003 / 0.9996 / 0.9988 / 1.0011 / 1.0006; outputs bit-exact (bf16 GEMM N=7168, K=512) check: checks/gemm__epilogue__06_6_bounds_without_per_column_masks/check_1.py
- E75 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] SiLU fused minus bare GEMM against a standalone SiLU pass: m=512 1.214 against 4.724 µs (0.258), m=2048 4.204 against 8.592 (0.490), m=16384 44.89 against 41.46 (1.083); at m=8192 the fused-minus-bare time was unstable across runs; GEMM then SiLU over fused 1.4178 / 1.2299 / 1.1474 / 0.9652 (m=512 / 2048 / 8192 / 16384) (bf16 GEMM N=3072, K=1024, one workgroup per CU, tiles 64×96 / 128×192 / 256×192 / 256×256) check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_3.py
- E76 [2026-11, gfx950 (MI355X), HIP, N=3, the ruler of E58] 4-wave sleep kernels with set static LDS and arch + AGPR registers, 512 workgroups: 16 KiB with 128 + 128 over the same at 256 workgroups 1.0028; against it, 80 KiB 0.9998, 256 + 0 1.0000, 64 + 192 0.9999; 81 KiB 1.9426, 96 KiB 1.9522, 136 + 128 1.9473, 64 + 200 1.9472 check: checks/gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz/check_2.py
- E77 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; `sc1` over default and `nt` over default: m=256 (direct C store) 1.0287 / 1.0361, m=512 (split-K last-arrival store) 0.9976 / 0.9988, m=1024 0.9943 / 0.9975 (bf16 GEMM N=256, K=6144) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_8.py
- E78 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the split-K partial store's aux changed; aux 18 over aux 17 and aux 16 over aux 17: m=40 1.0597 / 1.0041, m=64 1.0543 / 1.0043, m=96 1.0783 / 1.0004, m=112 1.0512 / 1.0026; aux 0 output SNR 3.7–10.8 dB in every run on both GPUs, so its arms were not timed (bf16 GEMM N=144, K=7168, split 2 / 2 / 3 / 2, the last-arriving workgroup folds the partials in the same kernel) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_6.py
- E79 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] deferred over after-loop store, the last of 4 LDS-staged C passes stored in the next tile's K loop after K-block 3 / after K-block 0: m=2048 1.0102 / 1.0005, m=3072 0.9886 / 0.9976, m=4096 1.0202 / 1.0131, m=6144 0.9441 / 0.9690 (the GPUs disagreed on the second), m=8192 0.9664 / 1.0123, m=16384 0.9892 / 1.0035; same-arm control 0.9998; 254 VGPRs against 240, no spills (bf16 persistent GEMM N=28672, K=512, 256×256 head tiles, 8 waves) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_2.py
- E80 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=2 1.0245 / 1.0242, m=16 1.0383 / 1.0388, m=64 1.0522 / 1.0523; `sc1` 4.38–4.41 µs; same-arm control 1.0001 (bf16 decode GEMM N=7168, K=512, 16 B C stores) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_2.py
- E81 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; `sc1` over default and `nt` over default: m=1 0.9979 / 1.0006, m=8 1.0183 (the GPUs disagreed) / 1.0063, m=32 1.0349 / 1.0239, m=64 0.9947 / 1.0123, m=128 0.9429 / 0.9496 (bf16 decode GEMM N=28672, K=512, 128×128 tiles at m=128) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_2.py
- E82 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; `sc0` over `sc1`, default over `sc1`, `sc1` over `nt`: m=256 1.0243 / 1.0243 / 0.9875, m=1024 1.0391 / 1.0387 / 1.0040; same-arm control 1.0001 (bf16 GEMM N=6144, K=1536) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_3.py
- E83 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=256 1.0547 / 1.0283, m=1024 1.1015 / 0.9993, m=2048 1.0540 / 1.0237, m=4096 1.0198 / 1.0446 (bf16 GEMM N=7168, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_3.py
- E84 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the head C store's aux changed, the tail at `nt`; `nt` over `sc1` and default over `sc1`: m=512 1.0052 / 1.0670, m=1024 1.0203 / 1.0008, m=2048 1.0084 / 1.0426, m=4096 1.0141 / 1.0892; same-arm control 1.0000 (bf16 persistent GEMM N=28672, K=512, 256×256 head tiles) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_4.py
- E85 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed; default over `sc1` and `nt` over `sc1`: m=256 (64×64) 1.0685 / 1.0642, m=1024 (128×128, register-direct store) 1.1104 / 1.0326, m=2048 (128×224, LDS-staged) 1.1234 / 1.0254 (bf16 GEMM N=3584, K=512) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_4.py
- E86 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed, 4 B per lane column-pair stores; default over `nt`, `sc0` over default, `sc1` over default: m=1024 1.0128 / 1.0003 / 0.9816, m=2048 0.9854 / 1.0000 / 1.0292, m=4096 0.9894 / 1.0001 / 1.0187 (bf16 GEMM N=2048, K=2048, C 4 / 8 / 16 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_5.py
- E87 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] only the C-store aux changed, 2 B per lane stores (K split over 4 waves); `nt` over default, `sc1` over default, `sc0` over default: 1.0168 / 1.0398 / 1.0000; same-arm control 1.0003 (bf16 GEMM N=2048, K=2048, m=256, C 1 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_5.py
- E88 [2026-11, gfx950 (MI355X), HIP, N=3, the ruler of E58] `nt` over default on the 1 B E8M0 scale store and on the 16 B FP8 data store: 256 tokens 1.0021 / 0.9902, 1792 1.0119 / 1.0201, 16384 1.0056 / 1.1365, 65536 1.0017 / 1.0363; same-arm control 1.0002 (HIP MXFP8 per-group quantization, hidden 7168, scales 56 KiB to 14 MiB) check: checks/gemm__epilogue__05_5_cache_policy_on_the_store/check_7.py
- E89 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] 8 B C stores from an in-order B fill over 16 B stores from a row-permuted fill: m=16 (16×64) 0.9921, m=64 (32×64) 1.0557, m=128 (64×64) 1.1706; same-arm control 1.0003 (bf16 GEMM N=7168, K=512, C 0.2 / 0.9 / 1.8 MiB) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_9.py
- E90 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] C staged through LDS over a register-direct C store fed by a row-permuted B fill: N=7168 m=1024 1.0037, m=4096 1.0078; N=3584 m=256 (64×64) 0.9973, m=1024 (128×128, the direct arm with the last-K overlap) 1.0184; same-arm control 1.0000 (bf16 GEMMs, K=512, C 1.8–56 MiB) check: checks/gemm__epilogue__03_3_store_classes_from_free_to_expensive/check_5.py
- E91 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the ruler of E58] no pad over the `s_nop` pad after the asm MFMAs 1.0026, same-arm control 1.0008; output elements differing bitwise, no pad against padded: 0 in 15 calls (bf16 GEMM N=3648, K=7168, m=16384, 256×320 tiles, 16 asm-MFMA fragments a wave) check: checks/gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas/check_3.py
