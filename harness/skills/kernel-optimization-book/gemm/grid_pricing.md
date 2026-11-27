---
title: "GEMM — price the grid, the tile and each structural idea before building it"
kind: topic
lever: gemm_grid_pricing
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp4, mxfp6]
regimes: [small-M, "M 256-4096 (bf16)", ragged-last-round, large-K, padded-K]
flydsl: 0.3.2
basis: measured N=3 (§3, §4 and §5; §7 N=2; the other sections rest on field records, each with its N under Evidence)
sources:
  - ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py:71
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_sparse_fp8_kv_pool.md
---

# Pricing a GEMM's grid and tile

> Many GEMM wins on gfx950 — and many wasted attempts — can be foreseen with arithmetic you can do before
> writing code: how many workgroups there are, how full the last dispatch round is, what a split
> costs, and what a structural change could return at most. Do that arithmetic first; it ranks the
> builds, and the race decides (§9).
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, never as a target for your shape.

## Route here when
- You are choosing `tile_m` / `tile_n`, or deciding whether to widen or narrow a tile.
- A small-M or ragged shape sits far from roofline and the loop itself looks fine.
- You are considering split-K, stream-K, a tail/boundary body, or a K-padding change.
- You are about to build a structural change and want its ceiling first.

**Somewhere else if:** the loop structure is the question → `mainloop.md`; wave placement,
XCD order, scheduling hints or the epilogue → `schedule_and_locality.md`; the arguments of a
shipped kernel → the entry points in `../flydsl/gemm.md` § INDEX Kernel map, and aiter's FlyDSL bf16 rows →
`small_m.md`.

FlyDSL's guide starts the tile choice from `preshuffle_gemm`'s constraints and a table by M
(`../flydsl/guides.md` § gemm-optimization (FlyDSL's §1.3–§1.5)), and its checklist asks for enough blocks to fill the GPU (§13).
This card is the arithmetic behind "enough": dispatch rounds, last-round fill, and what split-K or a different
tile can return.

## 1. Count workgroups and dispatch rounds — before any profile

```
tiles      = ceil(M/tile_m) * ceil(N/tile_n) * split_k
slots      = NCU * wg_per_cu                      # NCU = 256 on gfx950; query it
rounds     = ceil(tiles / slots)
last_round = tiles - (rounds - 1) * slots
eff        = tiles / (rounds * slots)             # fraction of CU slots busy over the launch
```

`wg_per_cu` comes from the occupancy arithmetic (gfx950: 512 registers per SIMD in granules of 8,
160 KiB LDS and 32 wave slots per CU; `W` = waves per workgroup; `regs_per_wave` is the arch VGPRs rounded up
to 4 plus the AGPRs, `mainloop.md` §7; LDS is allocated in 1280-byte blocks):

```
waves_per_simd = min(8, floor(512 / round_up(regs_per_wave, 8)))
wg_per_cu      = min(floor(4 * waves_per_simd / W), floor(163840 / round_up(lds_bytes_per_wg, 1280)), floor(32 / W))
```

*(field, E46)* Measured residency on MI355X matched this at W = 1–4, 8 and 16; at W = 5 and 6 one workgroup fewer
fit per CU (W = 5 at 136 registers: 1, not 2), as `floor(waves_per_simd / ceil(W / 4))` gives, so use that term there.

A register-heavy GEMM is usually 1, which makes `slots = 256`.

How to read it:

| Reading | What it means | Direction |
|---|---|---|
| `tiles < NCU` | every workgroup walks all of K serially; latency is set by K, not M | split K, or shrink the tile |
| `last_round == slots` (`eff ≈ 1`) | no idle slot to recover; intensity is the limit | **widen** the tile, to one that still fills whole rounds |
| `last_round < slots` | CUs idle through the last round | **narrow** the tile (or split) so the last round fills, then race it (below) |

These directions were measured on compute- or feed-bound tiles at large M (E1–E3). On small-M rows that stream a
read-once B from HBM (`small_m.md` §2) a larger grid lost where the base already launched 132–192 workgroups and won
where an untuned base launched 112: *(field, E48)* on aiter's FlyDSL bf16 HGEMM at M 8–16, split-K 2, split-K 4 and a
half-width tile were 7–63% slower on four shapes and 8–11% faster on the fifth. Race a larger grid there.
A full round is what the arithmetic aims at, not a measured optimum: race the grids around it (`small_m.md` §3).

**At M 256–4096 the tuning runs' final kernels for bf16 launched no more workgroups than CUs, one full round wherever
the tile count allowed it.** *(field, E34)* On eight bf16 GEMMs (N 64–28672, K 512–6144; each tuning run started from a
`torch.matmul` call, and the library kernel it dispatched was not recorded) every final configuration launched 224 or
256 workgroups (counted from the final kernels' tile tables); only N=7168 at m=4096 (448
tiles) and N=28672 at m ≥ 1024 walked more tiles than that on a persistent grid of at most 256. Leaving the round
lost both ways *(field, E35)*: two rounds of narrower tiles (N=2048, m=4096: 37.13 against 30.35 µs; N=3584, m=4096:
19.60 against 16.32; N=64, m=2048 on 512 workgroups: 9.68 against 8.61), and half a round of wider ones (N=2048,
m=2048 on 128 workgroups: +7.4 and +7.7 µs, against 19.8 µs for the kernel). At N=7168, m=512 a 128×256 persistent
build on 112 workgroups read 12.46 against 8.09, but the same build also lost 15–18% at m=1024 on a full round, so
that loss cannot be put on the half round alone. At narrow N the round fills with tiles smaller than the MFMA:
*(field, E36)* at N=64, 8×8 and 16×8 output tiles (the MFMA's extra rows and columns alias rows already loaded;
only the real ones are stored) took m=256 and 512 from 64 and 128 workgroups to 256 (estimated from the tiles) and
gained 35.4% and 15.4%.

Narrowing to fill a partial last round paid on an MXFP4 training GEMM (E3 below), but on two bf16 GEMMs at M
256–4096 it lost in all six cases tried: *(field, E37)* at N=7168, K=512, 224-wide tiles that took m=2048 from 224 to
256 workgroups (8 waves in uneven 4/3 column clusters) read 20.71–21.04 against 17.38 µs, and the same with the C
store dropped (14.887 both), so the loss was in the store; at m=4096 (448 to 512 tiles) 37.5–38.5 against 31.7; at
N=28672, 224-wide tiles read 14.99 / 22.22 / 38.22 / 65.67 against 14.71 / 18.55 / 34.22 / 57.89 µs at m=256 / 512 /
1024 / 2048. Race it.
Widening full rounds pays even at the cost of a pipeline stage. *(field, E1)* On a feed-bound bf16 GEMM, halving the
rounds with taller tiles (3 → 2 stages to fit LDS) gained 7–8%: each CU streams fewer A+B bytes.
*(field, E2, E3)* On related MXFP6/MXFP4 GEMM kernels, widening `tile_n` 256→384 on forward shapes was worth
+14.6% on a six-shape score by ablation; narrowing 256→192 gained on exactly the 6 of 12 backward shapes whose last round was
partial and on none of the others (+16% where the last round filled 144 of 256 CUs, +4–6% where it filled 128).

*(field, E4)* A ragged last round can flip the XCD order: grouping won ~7% with a near-full last round and lost 2–6% at
2% more M (12-tile last round); running those rows as a second small-tile launch kept the grouped head (~4% net).
*(field, E5)* On another kernel that head + tail pair lost ~4% to one launch of shorter tiles filling the last round:
race both.

Small-M example: bf16 NT, N=6016, K=7168, tile 128×128, `split_k=1` gives
`ceil(6016/128) = 47` workgroups for every M ≤ 128, on 256 CUs. Read the launched grid
from a trace before reading any counter.

The usual rule of thumb, "≥1024 workgroups and a multiple of 8", is not sufficient: 1152 tiles at one
workgroup per CU needs five estimated dispatch rounds, with 128/256 workgroups in the last
round (4.5 full-round equivalents); this is a grid arithmetic estimate, not measured residency.

A narrower tile also costs reuse: LDS/global reads per tile scale with `tile_m + tile_n`, MFMA work with
`tile_m · tile_n`. A geometry change that helps one shape moves others the other way, so evaluate it
across the whole shape set you are scored on.

## 2. Split-K: gate on wave quantization, then price the reduce

**Gate.** Propose a split `s` only if `eff(tiles · s) > eff(tiles) + 0.05`; on ties take the smaller
`s`, because partial-sum bytes and reduce traffic scale with `s`. Keep `s = 1` in the candidate set and
choose by measurement with a margin, so a split can never regress a shape. "Few tiles" is only one case
of this gate — a grid that is full but ragged (1.5 or 3.5 rounds) qualifies too.

The gate prices a split that adds workgroups. **At a full round a split can instead keep the workgroup count and
widen the tile**. The estimated logical operand loads **per workgroup** are
(64 + 64) · K/4 against (32 + 32) · K, not loads per output. For a 64×64 final output,
32×32/split1 and 64×64/split4 both launch four workgroups: operand elements per final
output per K are 1/16 versus 1/32 (per partial output, 1/16 versus 1/128).
These counts do not establish HBM traffic or a speedup; `eff` does not see this reuse trade-off, so race it. *(field, E38)* On narrow-N bf16 GEMMs at a full round of 256
workgroups, each folded in the same launch (`wait_free_fold.md`): at N=64, K=4096, m=4096, 64×64 tiles with split 4
replaced 32×32 tiles with split 1 — single bench-harness runs read about 10.99 → 10.41 µs. Timed together with the other
changes made with it, it gained +1.9% at m=4096 and +0.22% [−0.77, +1.21] over five sizes, and the fold's own cost
could not be separated. Spacing the tiles' counters 256 B apart added +4.3% at that m to the kernel it was added to
(9.99–10.03 µs); at N=256, K=6144, 32×32 tiles with split 2 replaced 16×32 at m=512 (8.77–8.79 → 8.37,
then 7.95–7.97 µs with exchange arrival and the owner's partial kept in registers) and 64×64 with split 4
replaced 32×32 at m=1024. Those steps also changed rotation/PRO; their gains are not split-alone effects. It lost at N=128,
K=6144, m=2048 (14.37 µs at best against 13.06–13.08), at N=64, m=1024 (6.98 against 5.61) and at N=256, m=256
(6.46 against 6.29–6.31). At N=64, m=2048 it was within the machine's drift (7.40 against 7.52, then 7.51 against
7.48): no clear gain.

**Price.** The split recovers at most the idle part of the launch, `t · (1 − eff)`. The reduce costs
roughly `(s · M · N · partial_bytes + M · N · out_bytes) / BW`. If the reduce costs more than the idle
time it recovers, no split wins. `partial_bytes` can be 3: fp32 rounded to a 16-bit significand, 4 values in
3 dwords (~7% faster at M=893 with split 7, slower where partials were a small share of the bytes
*(field, E7)*), or 2: four 14-bit integers sharing one power-of-two scale, peak error 0.65–0.68 of the accuracy
bound against torch's 0.65–0.67, 0.5–2% faster than the 3-byte form at M 256–512 in single readings *(field, E33)*;
gate it on accuracy. M=4096, N=2880, K=32768 on 256×256 tiles (192 tiles, one round,
`eff` = 0.75): with N and K fixed, that grid took 9.8% more time per tile than a 252-tile grid (`eff` = 0.98)
*(field, E32)*, so filling the round would save an estimated ~15 µs, while an `s=4` bf16 reduce costs an
estimated ~42 µs ⇒ `s=1` is correct; the autotuner that picked it was right.

**How Primus-Turbo implements it** (main `7615a5a2`, files under `primus_turbo/flydsl/gemm/`):
- The gate above is Turbo's MXFP4 gate. `_mxfp4_wave_eff = tiles / (ncu · ceil(tiles/ncu))`; no split
  when `eff > 0.95` or `K < 2048`; a split must raise `eff` by more than 0.05; the race gets `s = 1`
  plus the two best splits (`_ksplit_candidates`, `gemm_mxfp4_kernel.py:3489-3511`).
- **Reduce with pairwise `torch.add(out=)` launched after the GEMM**, not inside it (not at small M:
  `small_m.md` §4). It "runs at the pure write floor where
  `sum(dim=0)` reaches half of it, and the reduce is a sixth of a split launch -- the fold's form decides
  whether a split pays at all" (`_fold_mxfp4_partials`, `gemm_mxfp4_kernel.py:3540-3546`).
- **A bandwidth reduce beats an atomic-fused one** here, "since same-address HBM atomics serialise"
  (`gemm_mxfp4_kernel.py:4536-4538`). Atomic split-K is also not bitwise reproducible once an output receives three
  or more partials, or two on a C that is not zeroed first, since partials are added in arrival order *(field, E50)*;
  bit-identical repeats do not prove that order fixed.
- **MXFP8 splits only the tail round.** `k_split = NCU / tail` when the tail divides the CU count, with
  at least 16 K iterations per slice; head and tail must both be whole rounds (`_mx_ksplit`,
  `gemm_mxfp8_kernel.py:654-672`). *(field, E8)* A uniform split netted out at zero.
- **Dense fp8 TN splits one window.** Only the last partial round's `rem` tiles are sliced s ways
  (s ∈ {2, 3, 4}), choosing the s with the shortest window time (rounds × K/s; the smaller s on a tie) (`_dense_tn_split`,
  `gemm_fp8_kernel.py:1857-1872`). At s=2 the two slices hand off through a flag accessed at system
  scope (`sc0 sc1`) inside the GEMM, so no reduce kernel is launched (`_tn4_handoff_wait`,
  `gemm_fp8_kernel.py:1325`). That hand-off is a wait between workgroups; in your own kernel, fold by arrival
  instead (below).

Refinements, in the order they usually pay:
- **Tail split.** Split only the tiles of the ragged last round. Makespan matches a uniform split, but
  partial bytes cover only the tail. If the whole-wave part and the tail are two launches on one stream
  they run back to back, so **each must be whole rounds by itself** — otherwise the idle round has only
  moved (e.g. 3.5 rounds → 3 + 1 = 4). It lets a wider tile run whole rounds: *(field, E9, E10)* one round of
  256×256 plus a one-round split-K tail beat a near-full two-round launch of 160-row tiles by ~8%.
- **Stream-K** when you want the idle slots without a full reduce: only boundary tiles need a fixup.
- The split must cut K into whole K-blocks the kernel accepts; shipped kernels assert their own
  constraints (for aiter's bf16 HGEMM split-K, `../flydsl/gemm.md` § small_m §4).
- If the scoring harness rejects GPU work from kernels you did not write, the reduce has to be your own
  kernel in the same language, not a framework op.
- **Or reduce in the same launch, without any workgroup waiting for another**: each split publishes its partial and
  counts in on its tile's counter, and the split that arrives last folds every partial in split order, which is
  bitwise reproducible (`small_m.md` §4). A counter-free form tags each partial with the launch and lets a split
  that finds every peer's tag fold; it saves the per-call zeroing launch, and holds only while each split reads
  its peers' tags after its own stores are acknowledged and no leftover scratch word equals this launch's tag
  (`wait_free_fold.md` § Folding without a counter: launch-tagged slots). Forms that wait — reducer workgroups polling their tile's
  flags, or every split summing a share of the tile once all have arrived — rely on the whole grid being resident
  and can fail on a stream limited to part of the CUs. The counter's fold runs on one CU, so race it against a
  separate reduce kernel per shape.

**The reduce kernel itself.** Try one wave per workgroup first, then race 2–8 waves: the wave count decides whether
the sum crosses waves (barriers and LDS round-trips), and it moved the time even where the sum did not cross waves.
*(field, E14)* An attention decode's combine kernel, written in Triton, went
from 4 waves to 1: `s_barrier` 5→0, time −3.7…−6.7%. *(field, E51)* In a Triton split-K reduce, one wave was best or
within 3% in 31 of 48 cells and 5.6–41% slower in 10, all at 4 or more splits. One wave stops paying where each output merges many
partials: race wider workgroups there (`../attention/split_kv.md` §1). A changed reduction tree
is not bit-identical to the old one — gate it against an independent reference, not old-vs-new max diff.

## 3. Asymmetric operand widths: the best tile is not square

Per K element, a workgroup moves `tile_m · A_row_bytes + tile_n · B_col_bytes` to produce
`tile_m · tile_n` MACs:

```
traffic_per_MAC = A_row_bytes / tile_n + B_col_bytes / tile_m
```

Under an accumulator cap `tile_m · tile_n ≤ C`, this is minimized at

```
tile_m : tile_n = B_col_bytes : A_row_bytes
```

With equal operand widths (bf16×bf16, fp8×fp8) that is square, which is where the square-tile habit comes
from. With MXFP6 A (96 B per 128-K row) and MXFP4 B (64 B per 128-K column) the ratio is
`tile_m : tile_n = 2 : 3`, e.g. 256×384; with fp8 A (128 B) and MXFP4 B (64 B) it is 1 : 2, e.g. 128×256.

**The ratio picks the orientation; the tile count against 256 CUs decides whether the ratio tile or a smaller one
wins.** *(field, E56)* In Triton, on aiter's fp8 × MXFP4 GEMM (`gemm_a8wfp4`, BLOCK_K 128), the ratio tile 128×256
beat the same-area 256×128 at four of the five shapes tried (M 512–16384, N 1024–21504, K 2048–12288): 256×128
took 5.7% longer at 512×3072×3072 and up to 53% longer at 16384×21504×3072; at 8192×1024×2048 (256 tiles of either)
there was no difference. It beat the larger square 256×256 (8 warps) everywhere,
which took 11–43% longer. Against the smaller square 128×128 it won only where it still made several rounds of
tiles: 128×128 took 5.5% longer at 8192×3072×12288 (768 tiles of 128×256, 96 K steps per tile) and 8.6% longer at
16384×21504×3072 (10752 tiles); no difference at 8192×3072×3072 (768 tiles, 24 K steps). Where the ratio tile left
at most 256 tiles for the 256 CUs, the smaller tile won: 128×128 took 16% less time at 8192×1024×2048 (512 against
256 tiles) and 35% less at 512×3072×3072 (96 against 48 tiles). At 512×3072×3072 the smallest tile tried, 64×128
(192 tiles), was the fastest of six: 36.2 µs against 43.1 µs for 128×128 and 66.7 µs for 128×256, which is aiter's
default config for that op at every shape tried. Count the ratio tile's tiles at your M and N first; where they are
not several times 256, race it against the next smaller tile.

Then check two things before building it:
- **Divisibility.** `N % tile_n == 0` on your shapes. For `N = 3·2^k`, 192 divides from k = 6, 384 from k = 7 and
  512 only from k = 9, so a non-power-of-two width adds divisibility only at N = 192, 384 and 768; from N = 1536 up
  512 divides as well. Triton tiles are powers of two (`tl.arange`), so 192- and 384-wide tiles need FlyDSL, HIP or
  assembly.
- **Accumulator placement.** A wide tile can exceed the 256-dword AGPR file per lane; see
  `schedule_and_locality.md` §7.

Widening only `tile_n`, which the formula ranks better, pays as long as the grid keeps its rounds. *(field, E57)* On
the same Triton fp8 × MXFP4 GEMM, 64×128 took 7.6–22.8% longer than 64×256 at four of five shapes (8192×3072×12288
915.5 against 761.5 µs, 8192×3072×3072 234.7 against 201.3 µs, 16384×21504×3072, 8192×1024×2048), and 64×256 took
1.60× the time of 64×128 at 512×3072×3072, where it halved the grid from 192 to 96 tiles on 256 CUs. The ratio tile
128×256 beat 64×128 at the same four shapes (64×128 took 1.18–1.65× its time) and lost at 512×3072×3072 (66.7
against 36.2 µs, 48 tiles). Race the widened tile and the ratio tile; the tile count sets which of them can win.

## 4. Occupancy moves in workgroup-sized steps

A workgroup's waves must all be resident on one CU, so occupancy moves in whole-workgroup steps of every per-CU
resource: the register tier (`waves_per_simd` in §1) and the 160 KiB of LDS alike:

```
wg_lds       = floor(163840 / round_up(lds_bytes_per_wg, 1280))
waves_per_cu = W * min(floor(4 * waves_per_simd / W), wg_lds)   # W = waves per workgroup, at most 4 or a multiple of 4 (§1)
```

*(field, E58)* On an 8-wave 128×128 bf16 FlyDSL GEMM (N=28672, K=512, m=1024: 1792 tiles, 8 K steps per tile), 64
and 80 KiB of LDS per workgroup ran two workgroups per CU at 45.05 and 45.06 µs, 81 and 160 KiB one per CU at 54.50
and 54.51 µs: the one KiB that crossed the step cost 20.5%, the 16 and 79 KiB that did not cost nothing. With an
8-wave workgroup only 2/4/6/8 waves per SIMD are reachable, so cutting from 128 to 96 registers (per-SIMD tier
4 → 5) buys nothing (arithmetic; the register step was not timed). Compute the tier before and after a register or
LDS cut; one that does not cross a step buys nothing. To time occupancy alone, launch one code object with extra
dynamic LDS: FlyDSL's `launch(smem=X)` adds X bytes to the kernel's static LDS (on that 64 KiB kernel +16 KiB kept
two workgroups per CU, +17 KiB left one).

**At M 256–4096, two workgroups per CU on a 128×128 tile lost to every tuned kernel it was raced against; on the
same tile it beat one per CU wherever the grid had more tiles than the 256 CUs.** *(field, E39)* A 128×128×64,
8-wave bf16 FlyDSL GEMM at two per CU took 1.20–1.57× the time of the tuned FlyDSL kernel of each shape (256-wide
or persistent tiles, one workgroup per CU) at N 6144–28672, K 512–16384 (N=28672, K=512: 14.32 against 12.03 µs at
m=256, 45.05 against 32.26 at m=1024, 151.61 against 105.01 at m=4096), and 6.67× at N=128, K=6144, m=2048 (88.18
against 13.22 µs), where it made 16 tiles. The same code object at one per CU (LDS padded to 160 KiB) took
1.21–1.82× the time of two per CU at 384–7168 tiles: 1.21–1.32× at N=28672, K=512 (448–7168 tiles, 8 K steps per tile),
1.44–1.52× at N=7168, K=512 (896 and 1792 tiles), 1.67× at N=6144, K=1536, m=1024 (384 tiles, 24 K steps) and
1.82× at N=6144, K=16384, m=1024 (384 tiles, 256 K steps). At 192 tiles (N=6144, K=1536, m=512) and 16 tiles
(N=128) there was no difference, since one workgroup per CU already holds the whole grid. Compare occupancy on one
tile; expect nothing from it when the tile count is at most 256; at these shapes build the larger tile at one
workgroup per CU first. Only this one two-per-CU tile (128×128×64, 8 waves) was timed against the tuned kernels.
Another tile or wave count at two per CU was not: this does not close it.

The compiler's `; Occupancy:` comment in the ISA does **not** apply this quantization. Example:
`llc -mcpu=gfx950` reports a kernel using 96 VGPRs with `amdgpu-flat-work-group-size=512,512` as
occupancy 5; the CU can hold only two such workgroups, i.e. 4 waves per SIMD.

## 5. K granularity: the MFMA decides what a K-tail can save

The MFMA's K is a hard granule. A tail body that skips K padding saves instructions only if

```
ceil(K_real / inst_k) < ceil(K_pad / inst_k)
```

`K_real = 2880`, `K_pad = 2944`, `inst_k = 128` gives 23 and 23 — the tail body saves no MFMA, only the
last iteration's feed bytes. Confirm the granule from counters: `SQ_INSTS_MFMA` should equal
`M·N·K / (m·n·k of the instruction)`.

A bigger MFMA shape was not a throughput lever on the one loop timed here. *(field, E60)* On a bf16 FlyDSL GEMM
(4-stage pipeline, 2×2 waves),
swapping only the main-loop MFMA from 16×16×32 to 32×32×16, on the same tile and pipeline, made no difference at
any of the six places tried: 128×128 tiles at N=6144, K=1536, m 256–4096 (96–1536 tiles, 24 K steps per tile), at
N=6144, K=512, m=4096 (8 K steps; 1.0%, the largest gap) and at N=2048, K=7168, m=1024 (128 tiles, 112 K steps),
and 64×64 tiles at N=6144, K=1536, m=4096. Choose the atom first for K granularity (above) or to fit a tile in the
register file. That is one 4-wave loop: on an 8-wave 256×256 tile the larger atom took 3–5% longer at 384–1536
tiles, and one record at the power cap has the smaller atom 10.8% faster on a grouped GEMM (`mainloop.md` §5). On
another loop, or at the power cap, race the two atoms.

What the larger atom lets you build is a larger tile, and the tile count against the 256 CUs decides whether that
tile pays. *(field, E61)* At N=6144, K=1536 a 256×384 tile (32×32×16, 2×4 waves, C staged through LDS in two halves)
matched aiter's library GEMM at m=4096, where it makes 256 tiles, one per CU (62.58 against 63.60 µs, no
difference). Under one round it lost, and its time stayed at 52.3–53.0 µs whatever m: the library was
1.57× faster at m=2048 (128 tiles), 2.14× at m=1024 (64 tiles) and 3.09× at m=512 (32 tiles). With fewer tiles
than CUs a tile's time does not fall with m; count the tiles at each m you serve before building a tile that fits
only with the larger atom.

Whether an instruction exists on the target is a five-second check:
`echo '<instruction>' | llvm-mc -arch=amdgcn -mcpu=gfx950 -show-encoding`.

## 6. Fit the per-tile fixed cost before polishing the loop

At fixed M and N, sweep K and fit

```
t_tile = a · n_kblocks + F
```

`F` — prologue, epilogue, tail peel, address and descriptor setup, drain — is paid once per tile, and its
share `F / (a · n_kblocks + F)` grows as K shrinks. Across a shape table it can explain much of the TF/s
ranking. *(field, E20, E21)* `F` = 2.21 K-blocks of 256: an estimated 16% of tile
time at K=2944 (11.5 blocks), 1.7% at K=32768, and the table's TF/s order was essentially the inverse of that
share. By the fit, removing one K-block of `F` is worth ~4–5% over that table — a projection, not a measurement,
but already larger than the 1–2% that swizzle and candidate-table changes returned *(field, E22)*.

Kernel-argument preload (`small_m.md` §6) can pay past small M, though not at every M: *(field, E23)* −0.2 to −0.6% at
M ≈ 900–16k.
*(field, E40)* At M 256–4096 the ablation rows that carried it paid +0.7% to +2.8% on each of eight bf16 GEMMs
(several bundled other changes: an XCD remap at N=256, a constant tile map at N=3584, a new m=2048 tile route at
N=2048; at N=7168, K=512 +1.0% at m=4096 to +4.8% at m=256), but at N=28672, K=512, m=2048 it
was slower in every pair (55.90–56.31 against 55.26–55.74 µs) with only the preload block changed in the ISA: time
it per M bucket.

Two traps when reading such a table:
- **Compare absolute µs, not TF/s, across padded shapes.** TF/s counts useful FLOPs, so padding waste
  shows up as "efficiency" instead of as work done.
- **"Divisible ⇒ fast" is not a rule.** *(field, E24)* K=2816 (11 K-blocks) ran slower than K=2944 padded to 12
  blocks; at that odd block count the kernel's gate also turns off the unroll-2 pipeline's store folding, which may
  account for part of it. Before adding a
  shape, evaluate the kernel's own gates (parity of block counts, tail predicates) for it.

## 7. Bound the gain before building: the illegal arm

For any proposal that shortens a wait, removes a transfer or skips work, first build an arm that removes
it entirely — the results are wrong, the time is the ceiling. If the ceiling is under 2%, which this book reads as no
difference, or below what you need, skip the idea. Prove the arm reached the binary from the
compiled ISA — find the changed instruction — not from the output: an absurd checksum proves an arm is live, a
correct one does not prove it dead. *(field, E59)* On a bf16 FlyDSL GEMM (N=3072, one tile per workgroup, an LDS
ring filled by DMA), the entry barrier changed from `s_waitcnt vmcnt(20)` to `vmcnt(63)`, no wait on the first K
block's data, showed no difference in time at any of nine places (K 1024–8192, 16–128 K steps per tile, m
512–16384; time ratio 0.999–1.001), and its output sum equalled the legal arm's at every place in one run and at
eight of nine in the other (the ninth off by 17 in 1.1e8): the DMA had landed before the first reads. A half wait
(`vmcnt(25)`) gave an absurd sum (1.63e17 against 1.14e8) in one of the two runs at K=8192, m=512 and a correct one
in the other. On that kernel the first wait is not worth reorganizing at those shapes. FlyDSL variants that differ
only in a module-level constant and share kernel and launch function names may be served one cached binary: give
each variant its own names, or run each in a new process with `FLYDSL_RUNTIME_ENABLE_CACHE=0`
(`../flydsl/debug-flydsl-kernel.md` § What the cache key sees).

## 8. Boundary variants are not free

Each extra body variant (a quarter-N or quarter-M tail, a half-K body) adds code and a runtime select even when it
never runs. *(field, E26)* On a grouped GEMM, one variant added 739 instructions (+39.5% of the module) and cost 0.32
points on average, inside that bench's A-vs-A noise (p95 0.57). *(field, E55)* On a HIP bf16 GEMM, 4.6–18.4 KB of
never-executed code before, after or inside the K loop cost nothing measurable, while a never-taken branch before the
loop changed the loop's register assignment and start address and cost 1.2–1.6%: the cost came with the branch, not
the code size.

```
net = hit_rate × gain_per_tile × shapes_that_trigger − carry_cost × shapes_in_module
```

Measure the hit rate on the scored input distribution first: a runtime ragged tail can be 0% on balanced
inputs. When a variant does pay, re-assigning waves is an alternative to computing less: a ragged tile wastes
whole waves pinned to an empty region, and re-tiling the waves (e.g. 2×2 → 4×1) serves the N tail, while
the same body rotated 90° serves the M tail. Write the gate as geometry (`m_tail <= rows_per_wave`), not
as shape constants.

## 9. Pricing an alternative tile shape

A second tile shape trades arithmetic intensity for CU fill. Price both sides before adding it to the race.
- **Operand bytes per output cell are `(bm + bn) / (bm · bn)`.** Turbo's dense fp8 whole loop lets its
  narrower 256×192 tile join the race only when its gain in resident workgroups exceeds its loss in
  intensity: `coverage(rect) / coverage(square) > intensity(rect) / intensity(square)` (`_nt4_geoms`,
  `gemm_fp8_kernel.py:2102-2119`).
- **A narrow tile usually pays only where its extra tiles still fit in the same number of dispatch rounds**, so
  each round is shorter. Turbo's MXFP4 picks BLOCK_N=192 over 256 only when the 192 grid needs no more
  rounds and its priced time is lower: a k-block at the pessimistic feed ratio `(BM + BN) / (2·BM)`, plus
  the C store the narrow tile can no longer fold (`_mxfp4_pick_block_n`, `gemm_mxfp4_kernel.py:3426-3445`).
  The store penalty was solved from one measured shape; re-derive it for your kernel. *(field, E54)* At K=8192,
  narrowing that added a round lost 10 of 14 pairs, yet 256×128 in three rounds beat 256×256 in two whose last round
  held 8 tiles (347.3 against 365.0 µs); with no added round it lost on two bf16 GEMMs (E37, §1): race it either way.
- **Dead quadrants still issue their MFMAs.** The descriptor bound drops only their loads and stores. An
  exact tile (e.g. 192 rows when M divides by 192) therefore shortens every workgroup's own path. Turbo
  adds exact tiles only when they fit in one CU pass and cut the per-workgroup MFMAs per K block
  (`gemm_fp8_kernel.py:2066-2070, 2134-2144`).
- **Work freed on only some workgroups returns less than it looks.** The wall follows the path every workgroup
  walks; on a power-capped part Turbo counts idle CUs as coming back only as clock for the others (`_nt4_wg_path`
  docstring, `gemm_fp8_kernel.py:2134`). Whether they do depends on the run's clock state: read each arm's clock
  (`measurement.md` §3).
- **The race decides, not the plan.** An analytic ranking only orders the builds.

## 10. Persistent tiles per workgroup

- With `tiles_per_wg = ceil(tiles / ncu)`, a tile count between two whole CU passes rounds the resident
  workgroup count down, and the rest of the device never gets a wave. "This, not the tile count, is the
  signal" (`_nt4_resident`, `gemm_fp8_kernel.py:2089-2095`).
- Leftover work ids may repeat the last tile. That is harmless for an overwriting store and wrong for
  beta=1, which needs one tile per workgroup (`epilogue.md` §7).
- Turbo's MXFP4 kernel walks up to 4 tiles per workgroup, and only when `tiles % (ncu · tpw) == 0` and
  K/256 ≤ 56; at longer K the per-tile launch is already amortized (`_MXFP4_TPW_*`,
  `gemm_mxfp4_kernel.py:3467-3485`). Stride the persistent loop by the grid
  (`schedule_and_locality.md` §2).
- **Passing that gate is not a win: race it.** *(field, E27)* A small-M bf16 GEMM at K=256 with 2560 tiles lost
  5.5–12.5% at 2 tiles per workgroup under every store placement (and 1–5% as a two-tile walk of another variant
  of the kernel), though a stores-off probe had priced an estimated ~7% gain.
  *(field, E28)* At K=512 a 1-per-CU grid walking 6–60 tiles each, whose last two K-blocks fill the next tile's stages
  and with no workgroup barrier between tiles (C staged per wave), beat one tile per workgroup by 3–5%.
- **Race a start delay on half of each XCD's workgroups** (`s_sleep` before the first fill when
  `pid // 8` is odd; a few thousand clocks). *(field, E29, E30)* +1–3% at 6–20 tiles per workgroup, null at ~60.
  *(field, E41)* At N=28672, K=512 the best delay count moved with M and with other changes: none at m ≤ 512, 1 at
  m=1024, 5 at m=2048 (58.30–58.41 against 59.85–60.03 for 3) until the XCD order changed and 2 won. At N=7168, m=4096
  (448 tiles: 64 workgroups walk one tile fewer), delaying only those 64 took 31.39–31.54 to 29.57–29.9 µs (+6.1% at
  that m in the ablation); the same delay lost at m=2048 and 1024, one tile each.
- **Cut a partial last round into shorter tail items inside the same persistent launch.** *(field, E42)* At
  N=28672, K=512, m=2048 (896 tiles of 256×256, 3.5 rounds): 768 head tiles plus 256 items of 128 rows, 61.91 →
  59.47 µs back to back (+5.3% at that m in an ablation row that also carried a per-m start-delay choice); at
  m=1024 (1.75 rounds), one head tile and one 192-row tail item per workgroup lost alone (34.09–34.14 against
  33.87–33.96 µs) and paid +6.5% once the start delay was raced with it.
- **In a one-round launch, race dropping the next-tile prefetch the persistent body carries.** *(field, E43)* At
  N=28672, K=512, skipping the last two K-blocks' next-tile DMAs and the last block's wait took m=512 from 20.3 to
  19.2 µs and left m=256 unchanged (15.40–15.48 against 15.40).
- **Keeping B resident in LDS gained ~1% or lost in the two FlyDSL kernels tried; B sitting in L2 does not by itself
  rule it out.** *(field, E31)* At K=128 with a sub-MB B, a
  persistent kernel holding each workgroup's B slice gained ~1% at M=16384 and lost 10–22% at M=9397. *(field, E44)*
  At K=512 (N=7168, m=512) keeping the B panel in LDS for two 64-row sub-tiles per workgroup lost 12.5–19.3%; with
  the stores removed it still read 7.37 µs against 6.46 µs for the incumbent with its stores removed, so the loss was
  not in the stores. Whether B already sat in L2 was not measured. *(field, E53)* In a HIP GEMM without software
  pipelining (64×64 bf16 tiles, K=128 and 256), re-reading B every tile hit L2 on 95–100% of the extra requests and
  still took 1.03–1.21× the time of keeping B resident.

In FlyDSL: `../flydsl/gemm.md` § grid_pricing §10.

## Verify
- The tile/round table for every scored shape exists before the first build.
- A split or tile change is judged per shape, with `s = 1` / the old tile still in the race.
- A structural change has an illegal-arm ceiling, and the arm is proven live by a checksum.
- The win does not come from one shape while its neighbours regress.

## Related
`workflow.md` (order of operations) · `schedule_and_locality.md` (wave
placement, XCD order, scheduling) · `autotune.md` (racing the candidates) ·
`small_m.md` (split-K and tiles at M ≤ 256)

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §7, on an MXFP4 dense GEMM: *(field, E25)* removing the whole first prologue wait bounded the gain at 0.72%, so a
  half-wait reorganization was worth at most an estimated ~0.35% and was not built.
- §5, on gpt-oss's MXFP8 grouped GEMM: *(field, E19)* `v_mfma_scale_f32_32x32x64_f8f6f4` occupied the matrix
  pipe exactly twice as long per instruction as `v_mfma_scale_f32_16x16x128_f8f6f4` (`SQ_VALU_MFMA_BUSY_CYCLES /
  SQ_INSTS_MFMA` = 64 vs 32), so pipe time per FLOP was unchanged; swapping only the main-loop MFMA was 0.8–3.0%
  slower on 12 of 12 shapes.
- §5, on the bf16 GEMM at N=6144, K=1536, m=4096: *(field, E45)* the 256×384 tile spilled in its K loop with
  16×16×32 MFMAs (256 VGPRs, 54 `scratch_` instructions, in a timing build that stored C directly) and fitted with
  32×32×16 and C staged through LDS in two halves (254–256 VGPRs, no scratch).

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The Kimi-K3 tuning runs installed `flydsl==0.3.2`. The month is the run's; where the record is a note written
later, the line says the date it gives. "Turbo" is Primus-Turbo; a "K3 tuning run" is a tuning run on
a Kimi-K3 bf16 GEMM of that N and K.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=3–5, own A/B script: CUDA events, L2 flushed before each call, kernels alternated, median over 3–5 repeats of the 30-call median] taller tiles with 2 stages (BK 64) against the port's 3-stage schedule: m=9397 as one round of 416×192 tiles 214.80 against 233.88 µs (−8.2%; 2 rounds → 1), m=16384 as two rounds (one 384-row and one 320-row tile per workgroup) 374.56 against 403.63 µs (−7.2%; 4 rounds → 2; round counts from the run's notes); with the compute removed m=9397 still took 186.4 against 213.4 µs (feed-bound) (bf16 GEMM N 2112 × K 7168, tuning run)
- E2 [2026-10, gfx950, FlyDSL ?, N=?, closing ablation after the tuning run, ruler not recorded] pinning `tile_n` back from 384 to 256 in the delivered A6W4 forward kernel cost 14.58% (`tile_n` 384 worth +14.58% of the tuning run's +16.94%); the ablation is unverified (Turbo A6W4 (MXFP6 A, MXFP4 B) dense forward GEMM, six training shapes, ablation dated 2026-10-11)
- E3 [2026-10, gfx950, FlyDSL ?, N=?, closing ablation after the tuning run, ruler not recorded] narrowing the tile 256 → 192 in the delivered MXFP4 backward kernel: the 6 of 12 shapes whose last round was partial gained and the other 6 moved −0.7% to +0.5%; out_proj_wgrad (last round 144 of 256 CUs → 256) +15.97%, the three with 128 of 256 +6.42%, +6.13% and +3.96%, the two with 64 of 256 +8.29% and +6.91%; the ablation is unverified (Turbo MXFP4 dense backward GEMM, 12 training shapes, ablation dated 2026-10-11)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=?, interleaved in-process per-kernel CUDA-graph timer arms, medians; the two-launch result by the run's bench harness] XCD grouping on 256×256×64 tiles (28 tile columns): m=9216 (1008 tiles, last round 240, computed) 168.1 µs ungrouped against 156.0 µs with group 3 (−7.2%); m=9397 (1036 tiles, last round 12) 173.4–173.6 µs ungrouped against 177.4–183.9 µs for every group size tried (+2.2% to +6.1%); 9216 rows grouped plus the remaining 181 rows as a second launch of 96×64 tiles: the bench harness 172.95 → 166.38 µs (−3.8%) (bf16 GEMM N 7168 × K 1536, tuning run)
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case, warmup 3, 10 iterations] m=9397: one launch of 224×256 tiles (1008 tiles, computed) at group height 4 0.6198 ms; 256×256 for the first 8192 rows, then 128×256 or 160×256 tiles in a second launch, 0.6421 or 0.6438 ms (+3.6%, +3.9%) (bf16 GEMM N 6144 × K 7168, tuning run)
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=5, harness on the per-kernel CUDA-graph timer, cold L2, median of 5 readings, interleaved against canonical] partials rounded to a 16-bit significand and packed 4 per 3 dwords: m=893 at split 7, 29.2 → 27.0 µs (−7.5%); the single-launch small-M rows, whose partials are few bytes, slower (m=16 7.49 → 7.63, m=24 7.9 → 8.01, m=32 8.01 → 8.15 µs); the bench harness's allclose check with max_diff 0 (bf16 GEMM N 1280 × K 7168, tuning run)
- E8 [2026-09, gfx950, FlyDSL ?, N=?, ?] Turbo's commit message on the MXFP8 dense GEMM's tail-round split-K: splitting only the tail tiles refills the last round at a partial-sum cost proportional to the tail, "which is why a uniform split netted out at zero"; shapes and timer not stated (Turbo MXFP8 dense GEMM; Primus-Turbo d522ee0a (Primus-Turbo#505))
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, medians of the run's bench harness, warmup 3, 20 iterations; the incumbent's time is from the previous iteration, not re-measured] m=2732: a 256×256 head of one round (252 tiles, the first 2304 rows) plus the last 428 rows as a one-round split-K tail (2 × 32 tiles × split 4 = 256 workgroups, computed) 1.0436 and 1.0454 ms (1.0465 in the full bench) against 1.129–1.133 ms for 160×256 tiles at GROUP_M 9 (504 tiles, 1.97 rounds, computed) (−7.3% to −7.9%) (bf16 GEMM N 7168 × K 35840, tuning run)
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=3, ablation ladder, 3 pairs, the run's bench harness] the head + tail change against its parent: +8.27% at m=2732, +0.56% [+0.54, +0.58] over all cases (bf16 GEMM N 7168 × K 35840, tuning run)
- E14 [2026-09, gfx950, Triton (sglang `triton_sparse_mla.py`), N=7, isolated paired race: real launcher, HIP graph of 32 calls, min of 7, palindromic order, inert control arm spread ≤ 0.7%] `_sparse_mla_reduce_kernel` `num_warps` 4 → 1: −3.8 / −3.7 / −6.7 / −4.5% at seq 1/2/6/12; ISA: one wave 47 VGPRs and 0 `s_barrier`, two and four waves 27–30 VGPRs and 5 `s_barrier`; e2e +0.318% (floor 0.134%) (GLM-5.2 TP8/EP1 sparse-MLA attention decode, its split-K combine kernel)
- E19 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC; tuning run bench per cell] main-loop MFMA swapped from `v_mfma_scale_f32_16x16x128_f8f6f4` to `v_mfma_scale_f32_32x32x64_f8f6f4` (MFMA count 1104 → 552, the rest of the ISA byte-identical, VGPR 246 → 244, no spill): SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA 32.0 and 64.0, aggregate busy cycles 1.10939e9 on both; all 12 NT cells 0.8–3.0% slower, the 6 wgrad cells unchanged (gpt-oss MXFP8 grouped GEMM, NT kernel)
- E20 [2026-09, gfx950, FlyDSL 0.2.4, N=?, a GEMM tuning run's 18-cell scorer, per-cell TF/s] F solved from four pairs of cells that differ only in K, all at wave efficiency 1.0: 1.85 / 2.72 / 1.95 / 2.33 → F = 2.21 K-blocks of 256 per tile; the step's record converts it to 16.1% of tile time at K=2944, 12.1% at K=4096 and 1.7% at K=32768 (Turbo MXFP4 dense GEMM, 256×256×256 tiles, 6 gpt-oss and 12 Llama training shapes)
- E21 [2026-09, gfx950, FlyDSL 0.2.4, N=?, a GEMM tuning run's 18-cell scorer, per-cell TF/s] the 18 cells' TF/s order (4440 → 5662) was essentially the inverse of F's share; 32768×4096×2944 4448.5 against 32768×4096×4096 5059.3 TF/s (−12.1%); this round writes F's share at K=2944 as 19.2% (F / 11.5 blocks) where the earlier step of E20 wrote 16.1% (F / (11.5 + F)) (same kernel)
- E22 [2026-09, gfx950, FlyDSL 0.2.4, N=?, ?] the step's summary puts swizzle and candidate-table changes at 1–2%; no run is named for that figure (same kernel)
- E23 [2026-10, gfx950, FlyDSL 0.3.2, N=3, per-kernel CUDA-graph timer in the same process as the incumbent, median of 3] kernel-argument preload count 16: m=893 74.21 → 73.92, m=2732 184.03 → 183.64, m=9397 625.45 → 621.71, m=16384 1056.47 → 1053.95 µs (−0.2% to −0.6%) (bf16 GEMM N 6016 × K 7168, tuning run)
- E24 [2026-09, gfx950, FlyDSL ?, N=?, timer not stated] K scan at M=32768, N=4096: K=2816 (11 K-blocks of 256) 190.9 µs, K=2944 (11.5 blocks, padded to 12) 178.2 µs, K=3072 185.4 µs; by the kernel's gate `(ki >= 4) and (ki % 2 == 0 or half_k)` the folded C store is off at ki = 11 (Turbo MXFP4 dense GEMM, 256×256×256 tiles)
- E25 [2026-09, gfx950, FlyDSL 0.2.4, N=1, the step's probe script, one run per arm, per-arm JIT cache directories, absum to prove the arm is live] no wait on the k=0 prefill (wrong output, absum 8.67e35 against 1.06e8): 214.00 → 212.47 µs (−0.72%) (Llama out_proj_dgrad shape; Turbo MXFP4 dense GEMM)
- E26 [2026-09, gfx950, FlyDSL 0.2.4, N=5, tuning run score: frozen-denominator geomean over 8 cells, each cell drift-corrected against 4 inert wgrad cells] a runtime M-tail body compiled into the NT module: module 1870 → 2609 instructions (+739, +39.5%), VGPR 480 / SGPR 96 / LDS 163840 identical across arms; −0.31 and −0.34 points on the two cells where it does not fire (B−A), −0.32 mean over 4 NT cells with the body compiled but its predicate false (C−A, N=2: −0.06 / −0.43 / −0.55 / −0.22); that bench's A-vs-A over 96 cell runs: mean |0.22|, p95 |0.57|, max |0.71| points; gm −0.134 ± 0.045 (gpt-oss plain MXFP4 grouped MoE GEMMs fc2_fwd and fc1_dgrad)
- E27 [2026-10, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer, arms interleaved in one process, 4–6 reps each, medians] persistent 2-tile grid (1280 workgroups) by store placement tail / eager / after_issue: m=14 16.69 / 17.50 / 16.46 µs and m=12 16.42 / 16.54 / 15.73 µs against 15.56 and 14.91 µs with one tile per workgroup (+5.5% to +12.5%); a two-tile walk of the skinny kernel (2560 workgroups): m=8 14.97–15.16 against 14.44 µs, m=12 15.10–15.19 against 14.91, m=14 15.71–15.78 against 15.57 (+0.9% to +5.0%) (bf16 GEMM N 163840 × K 256, tuning run)
- E28 [2026-10, gfx950, FlyDSL 0.3.2, N=1, own CUDA-graph harness, all arms in one process, 10 launches per graph, median of 10 replays] the same 256×256 body as a persistent 256-workgroup grid against one tile per workgroup: m=35107 0.1143 against 0.1200, m=104093 0.3019 against 0.3183, m=342073 0.9738 against 1.0022 ms (−2.8% to −5.2%); 1656 / 4884 / 16044 tiles, about 6.5 / 19 / 63 per workgroup (computed) (bf16 GEMM N 3072 × K 512, tuning run)
- E29 [2026-10, gfx950, FlyDSL 0.3.2, N=3, ablation ladder, 3 pairs, the run's bench harness] the start-delay round (the delay is applied at m ≤ 200k only) against its parent: m=35107 +2.92%, m=104093 +1.06%, m=342073 +0.02%; +1.33% [+1.17, +1.49] over the three (bf16 GEMM N 3072 × K 512, tuning run)
- E30 [2026-10, gfx950, FlyDSL 0.3.2, N=?, own CUDA-graph harness, all arms in one process, 10 launches per graph, median of 10 replays; repeated incumbent runs agreed to about ±1%] start-delay arms: m=342073 every arm 0.9690–0.9841 ms against bases of 0.9743–0.9786; m=104093 0.2789–0.2821 against 0.2837–0.2902 ms; m=35107 0.0960–0.0973 against 0.1012–0.1031 ms (bf16 GEMM N 3072 × K 512, tuning run)
- E31 [2026-10, gfx950, FlyDSL 0.3.2, N=2, per-kernel CUDA-graph timer, best of 2 medians of 3, same process] persistent kernel keeping each workgroup's B slice in LDS against the tiled kernel: m=16384 15.02 µs (repeats 15.04, 15.08) against 15.21 (−1.2%); m=9397 11.44–12.70 against 10.44 µs (+9.6% to +21.6%); B is 1536 × 128 bf16 = 384 KB (computed) (bf16 GEMM N 1536 × K 128, tuning run)
- E32 [2026-09, gfx950, FlyDSL ?, N=5, the step's probe script: CUDA events around 20 back-to-back calls, best of 5 reps after a warm-up loop, no L2 flush] N=2880, K=32768 fixed, M scanned, unsplit at every M (the kernel's own split-K choice): time per tile × 256 = 266.9 µs at 132 tiles (`eff` 0.52), 240.2 at 156, 217.1 at 192 (`eff` 0.75; M=4096, 162.86 µs), 210.7 at 228, 199.9 at 240 (`eff` 0.94), 197.8 at 252 (`eff` 0.98), 311.5 at 264 (two rounds), 289.0 at 288; 217.1 against 197.8 = +9.8%, 199.9 against 197.8 = +1.1% (Turbo MXFP4 dense GEMM, 256×256 tiles, gpt-oss out_proj wgrad shape at M=4096)
- E33 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, the run's bench harness on the per-kernel CUDA-graph timer and its standard inputs, and an in-process probe on randn inputs with an L2 flush before each call] split-K partials as four 14-bit integers on one shared power-of-two scale (2 dwords per 4 values) against 4 values per 3 dwords, on a fold in which every split summed a share of the tile: bench harness m=512 92.97 → 91.44 µs, m=256 59.43 → 59.15; probe 99.98 → 98.19 and 65.07 → 63.76; peak error 0.656 → 0.659 (m=512) and 0.646 → 0.679 (m=256) of the accuracy bound; on the harness's standard inputs the kept kernel read 0.649 / 0.680 against torch's 0.649 / 0.666 (bf16 GEMM n6144 k16384, 256×192 and 256×96 tiles, split 4 and 8)
- E34 [2026-11, gfx950, FlyDSL 0.3.2, N=1 per run (each tuning run's final kernel), code reading; workgroup counts computed from the tables] final per-m tiles at m 256–4096: N=64 K=4096 8×8 / 16×8 / 16×16 / 32×16, and 64×64 split 4 at m=4096; N=128 K=6144 8×16 / 16×16 / 32×16 / 32×32; N=256 K=6144 16×16, 32×32 split 2, 64×64 split 4 (256 workgroups at every m of these three); N=3584 K=512 64×64 / 64×128 / 128×128 (224) and 128×224 / 256×224 (256); N=2048 K=2048 and N=6144 K=1536 256 at every m they cover (N=6144 m=2048 left on the library); N=7168 K=512 224 tiles at m ≤ 2048 with `GRID = min(_CUS, TILES)`; N=28672 K=512 a persistent grid `G` ≤ 256 (bf16 GEMMs, trans_b, each tuning run started from a torch.matmul call whose library kernel was not recorded)
- E35 [2026-11, gfx950, FlyDSL 0.3.2, N=1–5, per-kernel CUDA-graph timer: interleaved in-process probes (5 reps or pairs) except N=64 (one bench-harness run per arm)] N=2048 K=2048: m=4096 on 128×128 tiles (512 workgroups, two rounds) +6.772 µs (37.125 vs 30.353), m=2048 on 256×128 (128 workgroups) +7.707 and +7.364 µs, the kernel's bench reading 19.808 µs at m=2048; N=3584 K=512 m=4096: two-round 128×224 tiles 19.599 vs 16.317 µs; N=64 K=4096 m=2048: 16×16 tiles (512 workgroups) 9.676 vs 8.608 for 16×32 (256); N=7168 K=512 m=512: 128×256 persistent pipe (112 workgroups) 12.46 vs 8.09, the same pipe at m=1024 (224 workgroups) 13.01 / 12.72 vs 11.07
- E36 [2026-11, gfx950, FlyDSL 0.3.2, N=3, ablation ladder (recorded), 3 pairs, the run's bench harness] sub-16 output tiles at m=256/512, with A-first loads at larger m in the same round: +10.78% [+10.66, +10.90], m=256 +35.43%, m=512 +15.40%; the MFMA's rows and columns past the tile alias rows already loaded, and a predicated store writes only the valid lanes (bf16 GEMM N=64, K=4096)
- E37 [2026-11, gfx950, FlyDSL 0.3.2, N=1–3, interleaved in-process probes on the per-kernel CUDA-graph timer] N=7168 K=512, 256×224 persistent pipe (4×2 waves, uneven 4 / 3 column clusters, bitwise equal): m=2048 20.71–21.04 vs canonical 17.375, m=4096 37.54–38.53 vs 31.73; with C stores dropped m=2048 14.887 for both tiles, m=4096 27.839 vs 27.345; N=28672 K=512, TN=224: m=256 14.99 vs 14.71, m=512 22.22 vs 18.55, m=1024 38.22 vs 34.22, m=2048 65.67 vs 57.89
- E38 [2026-11, gfx950, FlyDSL 0.3.2, N=1–10, single bench-harness runs (N=64), interleaved in-process A/B on the per-kernel CUDA-graph timer, medians of 3–10 rounds (N=128, N=256)] N=64 K=4096 m=4096: the run's head (32×32, whole K, 256 workgroups) about 10.99 µs, 64×64 split 4 folded in the launch (grid (m_tiles, 1, S)) 10.409 / 10.411, with 256 B counter spacing 9.986 / 10.025; whole-round ladder rows (3 pairs, the run's bench harness): fold-introducing round +0.22% [−0.77, +1.21] over five m, m=4096 +1.89%; fold-deletion arm reported as not separable, no cost given; a subsequent counter-spacing round against a different parent m=4096 +4.34%; m=1024 best split 6.975 vs 5.61, m=2048 7.399–7.407 early against the run's head 7.52 at the session's start, later 7.507–7.513 against a re-time of the head of 7.478 (the keep decision failed three times); N=256 K=6144 (whole steps also changed rotation/PRO and exchange with own-partial retention; not isolated split effects): m=512 incumbent 16×32 tiles 8.773–8.787, split 2 on 32×32 8.371, with an exchange arrival 7.945–7.968 (incumbent 8.363–8.385 in that run); m=1024 64×32 split 2 11.225–11.242 vs 11.536–11.550, then 64×64 split 4; m=256 best split 6.456 vs 6.29–6.31; N=128 K=6144 m=2048 best split 14.370 vs canonical 13.06–13.08
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 128×128×64 8-wave tile (2 LDS stages, 64 KiB) at two workgroups per CU, the same code object with 96 KiB of dynamic LDS added (one per CU), and the tuned FlyDSL kernel of each shape (one per CU): tuned / two per CU / one per CU N=28672 K=512 m=256 12.028 / 14.324 / 18.971 µs, m=1024 32.256 / 45.051 / 54.505, m=4096 105.005 / 151.614 / 194.591; N=7168 K=512 m=2048 16.324 / 24.200 / 36.769, m=4096 30.320 / 44.249 / 63.502; N=6144 K=1536 m=512 14.992 / 23.287 / 23.292 (192 tiles, no difference), m=1024 21.342 / 26.682 / 44.417; N=6144 K=16384 m=1024 154.078 / 224.601 / 410.046; N=128 K=6144 m=2048 13.220 / 88.175 / 88.186 (16 tiles, no difference); control 0.9998; µs from the first GPU, ratios in the text over all GPUs; every arm SNR ≥ 40 dB against the baseline (bf16 GEMMs, B transposed, M 256–4096) check: checks/gemm__grid_pricing__04_4_occupancy_moves_in_workgroup_sized_ste/check_1.py
- E40 [2026-11, gfx950, FlyDSL 0.3.2, N=3, ablation ladders, 3 pairs, the run's bench harness; the m=2048 pairs by the run's bench harness, 3 alternating pairs] kernarg preload rows: N=64 +2.69% [+1.75, +3.63]; N=128 +2.24% (A's pointer only), then +0.67% with all three pointers; N=256 +1.88% (with a shift-and-mask XCD remap); N=3584 +1.27% (with a constant tile map); N=7168 +2.77% [+2.68, +2.86], m=256 +4.79% … m=4096 +1.02%; N=28672 +0.70% (all m but 2048); N=6144 +1.11%; N=2048 +1.80% (with a routing change); N=28672 m=2048 preload 55.90 / 56.04 / 56.31 vs 55.26 / 55.61 / 55.74, ISA differing only by the preload block and its alignment
- E41 [2026-11, gfx950, FlyDSL 0.3.2, N=1–5, the run's bench harness (N=28672) and an interleaved probe on the per-kernel CUDA-graph timer, 5 readings (N=7168); ablation: 3 pairs] N=28672 K=512 odd workgroups of each XCD sleep a per-m number of times first: table 0 / 0 / 1 / 2 at m=256 / 512 / 1024 / 2048, 3 above; m=2048 stagger 3 60.03 / 59.85, 4 58.94 / 58.92, 5 58.30–58.41, 6 59.56 / 59.65, 7 63.79, 8 65.39; after the strided XCD map, stagger 2 54.38–54.86 vs 55.38; N=7168 K=512 m=4096: workgroups 192–255 sleep before their first DMA, delay 115 29.57, 127 29.6–29.9 vs 31.39–31.54, ablation m=4096 +6.15%; at m=2048 17.32–21.19 vs 17.13 and at m=1024 11.11–13.28 vs 11.08
- E42 [2026-11, gfx950, FlyDSL 0.3.2, N=2–3, the run's bench harness, back-to-back A/B; ablation: 3 pairs] N=28672 K=512 m=2048: plan H=768 head tiles, 256 tail items of 128 rows, 62.08 → 59.99, back to back 59.47 vs 61.91, ablation m=2048 +5.25% (the row also chose the stagger per m); m=1024 fixed plan (one 256-row head, one 192-row tail per workgroup): 34.14 / 34.09 vs 33.96 / 33.87 alone, ablation of the change with its stagger +6.51% at m=1024
- E43 [2026-11, gfx950, FlyDSL 0.3.2, N=3, the run's bench harness (warmup 3, 20 iterations), ms] N=28672 K=512 m=512: next-tile prefetch skipped when every workgroup runs one item (K-blocks 6 and 7 issue no DMA, K-block 7 drops its mid-block wait and barrier) 0.0203 → 0.01920 ms; m=256 0.01540–0.01548 against 0.01540 for the build before it
- E44 [2026-11, gfx950, FlyDSL 0.3.2, N=4–5, interleaved in-process probe on the per-kernel CUDA-graph timer, medians of 5 readings] N=7168 K=512 m=512, B panel kept in LDS for two 64-row sub-tiles per workgroup: −12.5% to −19.3% against the incumbent's 7.296–7.299 µs; with its stores removed (timing only) 7.372, −1.0% against the incumbent with its stores and +14% against the incumbent with its stores removed (6.459)
- E45 [2026-11, gfx950, FlyDSL 0.3.2, N=1, ISA dumps] 256×384 tile at m=4096: first BK 64 build with 16×16×32 MFMAs and a direct per-lane C store (a timing proxy) `.vgpr_count` 256, 164 B scratch, 54 `scratch_` instructions with spills inside the K loop; with 32×32×16 and C staged through LDS in two halves `.vgpr_count` 256, 0 AGPRs, 0 `scratch_`; with the DMA after the first slice and the row-pair swizzle rebuilt at 254 VGPRs, 0 AGPRs, 0 `scratch_` (bf16 GEMM N=6144, K=1536)
- E46 [2026-11, gfx950 (MI355X), HIP 7.15, N=3 repeats, peak resident workgroups per CU counted from `HW_ID` and `XCC_ID` on all 256 CUs] equal to the formula on every CU for 23 configurations at W = 1–4, 8 and 16, chosen to separate each term; one fewer at W = 5 (136 registers: 1 against 2) and W = 6 (80 VGPRs: 3 against 4), both equal to `floor(waves_per_simd / ceil(W / 4))` (occupancy probe kernels)
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=7 rounds, arms rotated in one process, torch profiler kernel time, B read cold] aiter's FlyDSL bf16 HGEMM (`flydsl_hgemm`) at M 8–16, split-K 2, split-K 4 and a half-width tile against the base: +7.2% to +63.5% on the four shapes whose base launched 132–192 workgroups, −7.8% to −10.8% on 8×7168×16384, whose untuned base launched 112 (aiter dbd8bf5 `aiter/ops/flydsl/kernels/splitk_hgemm.py`)
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=120 runs per arm (back to back, after a 512 MiB write, beside a copy on another stream), each compared bit for bit with the arm's first run] FlyDSL's `gemm_a16w16` atomic split-K (split 0 zeroes C, each split adds its partial): bf16 C 119 of 120 runs differed at M=1280, N=64, K=4096, split 8 and at M=512, N=2560, K=6144, split 3 (fp32 C 115 and 44 of 120); M=N=K=2048, split 4 0 of 120 (ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py)
- E51 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=7 rounds of graph replays, arm order rotated per round; tied = within 3% of the best arm, lost = more than 5% behind it in at least 6 of 7 rounds] only `num_warps` 1 / 2 / 4 / 8 changed: one wave best or tied in 31 of 48 cells, lost in 10 by 5.6% to 41.3%, all at S ≥ 4; an element-wise form with no `s_barrier` or LDS access at any wave count moved more than 5% across wave counts in 22 of its 24 cells (Triton kernels reducing fp32 split-K partials into bf16, M 256 / 1024 / 4096, N=4096, S 2 / 4 / 8 / 16)
- E53 [2026-11, gfx950 (MI355X), HIP 7.15, rocprofv3, N=7 rounds, 1 GiB read before each call, kernel-trace time, median of per-round ratios; PMC `TCC_REQ_sum` and `TCC_HIT_sum`] a persistent bf16 GEMM without software pipelining (64×64 tiles, whole K in LDS, K=128 and 256) keeping each workgroup's B block in LDS against re-reading it every tile: resident / re-read time 0.824–0.976 on six shapes (B 384 KB–16 MB), with 0.953–1.000 of the extra B requests hitting L2 (HIP GEMM, M 8192–32768, N 1536–65536)
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=9 rounds of back-to-back calls, arm order rotated, torch profiler kernel time, median of per-round narrow / wide ratios] K=8192, one workgroup per CU, 192×256 or 256×128 against 256×256 tiles on FlyDSL's `gemm_a16w16` and aiter's MXFP4 assembly GEMM: narrow faster in 3 of 3 pairs at the same round count, slower in 10 of 14 that added a round; FlyDSL 256×128 at M×N 8448×2048 (528 tiles in three rounds against 264 in two, 8 in the last) 347.3 against 365.0 µs (ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py)
- E55 [2026-11, gfx950 (MI355X), HIP 7.15, N=31 rounds, each workgroup's `s_memtime` cycles to its C store, median of per-round ratios; A/A within 0.051%] a bf16 GEMM (256×192 tiles, one workgroup per CU, K 1024 and 4096, warm and cold) with a block of inline assembly behind a branch on an always-0 argument: 4624 B or 18448 B before, after or inside the K loop within ±0.04% of a 16 B block; the 16 B block and its branch against no block (MFMA accumulators renumbered, loop start 1332 against 1296) +1.23% to +1.65% (dead-code placement probe kernels)
- E56 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] the ratio tile 128×256 (aiter's default) against 256×128, 128×128 and 256×256 (8 warps; every other arm 4), the rest of aiter's default config (BLOCK_K 128, GROUP_M 16, 2 stages, no split-K), every arm 55.6 dB SNR against an fp32 reference: time of 256×128 / 128×128 / 256×256 over 128×256 at 8192×3072×12288 (556.02 µs) 1.399 / 1.055 / 1.151; 8192×3072×3072 (157.08 µs) 1.298 / 1.003 / 1.227; 16384×21504×3072 (1730.23 µs) 1.531 / 1.086 / 1.108; 512×3072×3072 (66.67 µs) 1.057 / 0.646 / 1.429; 8192×1024×2048 (51.92 µs) 1.020 (no difference) / 0.837 / 1.426; 64×128 at 512×3072×3072 36.20 µs, 128×128 43.07 µs; µs from the first GPU, ratios over all GPUs; control 0.999 (Triton fp8 × MXFP4 GEMM, aiter `gemm_a8wfp4`, M×N×K as listed) check: checks/gemm__grid_pricing__03_3_asymmetric_operand_widths_the_best_til/check_1.py
- E57 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 64×256 and 128×256 against 64×128, conditions of E56: 64×128 over 64×256 at 8192×3072×12288 1.201 (915.53 against 761.52 µs), 8192×3072×3072 1.166 (234.72 against 201.32), 16384×21504×3072 1.076 (2821.44 against 2622.35), 512×3072×3072 0.626 (36.20 against 57.89), 8192×1024×2048 1.228 (61.11 against 49.77); 64×128 over 128×256 1.645 / 1.495 / 1.627 / 0.543 / 1.176 at the same shapes (Triton fp8 × MXFP4 GEMM, aiter `gemm_a8wfp4`) check: checks/gemm__grid_pricing__03_3_asymmetric_operand_widths_the_best_til/check_1.py
- E58 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one 128×128×64 8-wave code object (64 KiB static LDS) launched with 0 / 16 / 17 / 96 KiB of dynamic LDS: 45.051 / 45.056 / 54.497 / 54.505 µs on the first GPU; over all GPUs 80 over 64 KiB 1.0003, 81 over 80 KiB 1.2052, 160 over 81 KiB 1.0001, control 0.9998 (bf16 GEMM N=28672, K=512, m=1024) check: checks/gemm__grid_pricing__04_4_occupancy_moves_in_workgroup_sized_ste/check_1.py
- E59 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, graph timer with the cache flushed, run again on a second GPU] three copies of one kernel differing only in the entry barrier, `vmcnt` 20 (stage 0 complete) / 25 (half of it outstanding) / 63 (none), read from the compiled ISA: no-wait over full time 0.999–1.001 and half over full 1.000 at K=1024 m 512–16384, K=4096 m=2048, K=8192 m=512 and 2048, all no difference, control 1.000 (ratios over all GPUs); output |sum| of the no-wait arm equal to the full arm's at all ten places of a first run and at eight of nine of the recorded run (K=8192, m=512: 113594283 against 113594266); the half arm 1.63e17 against 1.14e8 at K=8192, m=512 in the first run, 113595491 in the recorded one (bf16 GEMM N=3072, one tile per workgroup, LDS ring filled by DMA, 16 / 64 / 128 K steps per tile) check: checks/gemm__grid_pricing__07_7_bound_the_gain_before_building_the_ill/check_1.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of 32×32×16 over 16×16×32 bf16 MFMA, same tile, 4 stages, 2×2 waves, both atoms ≥ 50 dB SNR: 128×128 tile at N=6144, K=1536, m=4096 1.008 (95.40 against 94.55 µs on the first GPU), m=1024 1.000, m=256 1.000; N=6144, K=512, m=4096 1.010; N=2048, K=7168, m=1024 0.995; 64×64 tile at N=6144, K=1536, m=4096 1.007; control 1.000; ratios over all GPUs, every one no difference (one bf16 FlyDSL GEMM with an option that selects the MFMA, N and K as listed) check: checks/gemm__grid_pricing__05_5_k_granularity_the_mfma_decides_what_a_/check_1.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 256×384×64 tile, 2 stages, 2×4 waves, 32×32×16, C through LDS in two halves (the delivered row) against aiter's library bf16 GEMM, library time over the tile's: m=4096 1.020, no difference (63.60 against 62.58 µs), m=2048 0.639 (33.94 against 52.96), m=1024 0.468 (24.35 against 52.33), m=512 0.324 (17.06 against 52.67); µs from the first GPU, ratios over both (bf16 GEMM N=6144, K=1536) check: checks/gemm__grid_pricing__05_5_k_granularity_the_mfma_decides_what_a_/check_1.py
