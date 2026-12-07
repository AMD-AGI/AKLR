---
title: "bf16 GEMM, N 4096 × K 8192 at m 1–8 and its twin N 8192 × K 4096 at m 1–16, and N 2304 × K 8192 at m 7–3073 on the same source — whole-K column strips whose waves read one LDS ring that DMA refills; the ring barrier waits `lgkmcnt(0)` as well as `vmcnt`, or the refill overwrites a slot still being read"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-8 (N 4096 × K 8192)", "M 1-16 (N 8192 × K 4096)", "M 7-3073 (N 2304 × K 8192)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=2000
measured:
  - {metric: "calls with a wrong output, and calls whose two back-to-back runs of one input differ in bits, of 2000 beside a second process running matmuls on the same GPU", value: "m 2: 10 wrong and 26 differing with `vmcnt`-only waits, 0 and 0 with `lgkmcnt(0)` added; m 1 and 4: 0 and 0 in both builds; m 8: 0 and 0 with `lgkmcnt(0)`", gpu: MI355X, workload: "N 4096 × K 8192, m 1, 2, 4, 8, eager calls with a fresh `a` each call", date: "2026-11"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.044–1.618 over 129 sizes, 5 under 1.05 (m 385 and 2480–2560): 1.368–1.476 at m 7–16, 1.286–1.618 at m 21–96, 1.125–1.265 at m 98–128, 1.132–1.223 at m 133–192, 1.21–1.369 at m 196–256, 1.089–1.262 at m 259–384, 1.045–1.194 at m 385–512, 1.084–1.218 at m 1024–2160, 1.044–1.107 at m 2480–3073; kernel time 8.44–104 µs", gpu: MI355X, workload: "N 2304 × K 8192, the same source with a per-m table of its own, m 7–3073 (129 sizes)", date: "2026-12"}
---

# bf16 GEMM at small m, N 4096 × K 8192 and N 8192 × K 4096: the ring barrier waits for the LDS reads too

Two FlyDSL kernels for `out = a @ b.T` on a 64 MiB weight; their sources differ only in N, K and the per-m table.
"m" is M. At m ≤ 8 (N 4096 × K 8192) and m ≤ 16 (N 8192 × K 4096) a workgroup owns 8 or 16 output columns over the
whole K, and all its waves read one LDS ring that DMA refills one K stage at a time, behind a barrier. This page is
about the wait in front of that barrier. [gemm/datapath](../gemm/datapath.md) §4 states the rule and has a second
measurement, on FlyDSL 0.5.0, of both kernels and with times; `../gemm/correctness.md` §4 lists it among the rules
for waits and barriers, and `../flydsl/gemm.md` § datapath §4 says how the wait is written in FlyDSL.

The kernels this page describes are written whole under `sources/bf16_ring_refill_barrier/` from the delivered files
(CONTRIBUTING.md § Code), changed only where a comment, a message or an identifier named the repository they were
delivered in or the kernel's own entry there.

| File under `sources/bf16_ring_refill_barrier/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, N 4096 × K 8192, m 1, 4 and 8 (3 sizes) | 1,297 |
| `kernel_2.py` | FlyDSL, N 8192 × K 4096, m 2, 8, 16, 168 and 176 (5 sizes) | 1,297 |
| `kernel_4.py` | FlyDSL, N 2304 × K 8192, m 7–16 and 2480–3073 (17 sizes): the same source, its table using all three builders: a 9-column ring strip to m 16, split-8 tiles with reducer workgroups to m 192, the four-wave AGPR builder to m 1024 and, in turn with plain tiles, above; only the ring strip and the unsplit tiles are delivered | 1,267 |

## Applies when

- `a` (m, k) and `b` (n, k) bf16, row-major and not preshuffled, `out = a @ b.T`, no bias, bf16 `out`, with
  (N, K) = (4096, 8192) or (8192, 4096).
- m is on the ring builder's rows of the kernel's per-m table: m ≤ 8 for N 4096 × K 8192, m ≤ 16 for
  N 8192 × K 4096. Of the sizes the kernels are written for, m 1, 4 and 8 are on those rows in the first and m 2, 8
  and 16 in the second; the second's other sizes, m 168 and 176, run a tile builder that this page does not describe.
- `kernel_4.py` is delivered for a third shape, N 2304 × K 8192, at m 7–16 and 2480–3073 (17 sizes). It stored 129
  sizes at m 7–3073, 1.044–1.618 over aiter's tuned bf16 GEMM, five under 1.05, one run *(field, E4)*, before its
  split-K sizes were withdrawn (§ N 2304 × K 8192). Only m 7, 8, 14 and 16 run the ring builder; the others ran
  tiles, among them 64 sizes at m 98–512 that stored 1.045–1.369. § N 2304 × K 8192 has its structure and stored
  values per m, and what a move to another N or K has to re-derive.
- More widely: any loop in which the waves of a workgroup read a ring slot and a DMA issued after the next barrier
  refills that slot (`../gemm/datapath.md` §4).
- Both kernels are held to `bitwise` accuracy: two runs on the same inputs must give the same bytes. They use no
  atomics, and the waves' partial sums are added in wave order.
- This page's own measurement, on FlyDSL 0.3.2, gives no time and no speedup for this path: what it measured is
  whether the output is right (§ Result). The one on FlyDSL 0.5.0 in `../gemm/datapath.md` §4 also timed both
  kernels with and without the wait.

## Counter-signals

- **A check that runs the kernel by itself passes the broken wait.** With `vmcnt`-only waits, 300 calls each at
  m 1, 2, 4 and 8, run alone, were all right; the wrong outputs came beside a second process on the same GPU
  *(field, E1)*.
- **One row of this kernel failed, and the book does not say why that one.** In this page's measurement, beside the
  second process, the `vmcnt`-only build was wrong at m 2 and gave 0 wrong and 0 differing outputs of 2000 at m 1
  and at m 4; m 8 is reported beside it only with the wait added *(field, E1)*. In that kernel's table the m 2 row
  differs from the m 1 and m 4 rows, which did not fail, in several things at once: a 3-slot ring against 8, two
  waves against four, four 32-K slices per wave and stage against two and one, and six DMAs per thread and stage
  against three and one. The m 8 row, which has the m 2 row's waves, slices and DMAs on 8 slots, is the one reported
  only with the wait added (§ Mechanism). The measurement separates none of these. In the measurement on
  FlyDSL 0.5.0 (`../gemm/datapath.md` §4) the `vmcnt`-only build of this kernel was also wrong at m 2 and right at
  m 1, 4 and 8, and the twin's was wrong in some calls at m 1, 2, 4 and 8 and in none at m 16.
- **This page's measurement is on N 4096 × K 8192; the code shown is the twin's.** The loop under § Code is from
  N 8192 × K 4096, whose ring builder is the same text; this page's measurement has no run of the twin beside a
  second process. The one on FlyDSL 0.5.0 has (`../gemm/datapath.md` §4): with `vmcnt`-only waits the twin was wrong
  in some calls at m 1, 2, 4 and 8, and with `lgkmcnt(0)` added in none at any m. m 2, the size that failed, has a
  row in the N 4096 × K 8192 table but is not one of the sizes that kernel is written for.
- **A deeper ring does not replace the wait here.** `../gemm/datapath.md` §4 gives a second way to be right: one
  spare ring slot between the slot read and the slot refilled. This loop refills the slot read one stage earlier at
  every ring depth it is built with (3, 4 or 8 slots), so it has no spare slot and rests on the wait.
- **What the wait costs was not measured on these kernels in this page's measurement.** The measurement on
  FlyDSL 0.5.0 timed both with and without it and found no measurable difference at N 4096 × K 8192 m 1, 2 and 8 and
  at N 8192 × K 4096 m 2 and 16 (`../gemm/datapath.md` §4). On another bf16 GEMM in FlyDSL (N 6144 × K 1536, LDS DMA
  rings), a bare `s_barrier` with one spare ring slot was 0.7% faster at m 128 and within 0.2% at m 16, 32 and 64
  than `gpu.barrier()`, which in that build's ISA waited on outstanding memory operations, `lgkmcnt(0)` among them,
  before each loop `s_barrier` *(field, E2, E3)*. In the same probe, at m 128, `lgkmcnt(0)` followed by a bare
  `s_barrier`, the arm nearest to this page's wait, read 8.096 µs against 7.935 for a bare barrier without the spare
  slot, which does not cover the hazard, one number each *(field, E2)*; the spare-slot build was not kept.
- **`kernel_4.py` at m 193–256 has 128-row tiles and K split 8, and each lost at m 256 on another shape.** At
  N 896 × K 7168, `../gemm/small_m.md` §5 measured a 128×64 tile 44% slower and K split 8 24% slower than the
  fastest kernel there on its own table (K split 4), while `kernel_4.py` runs 128×144 tiles with K split 8 and
  stores 1.21–1.369 over aiter's kernel at m 196–256 on N 2304 × K 8192 *(field, E4)*: the two results are of
  different shapes and structures, and neither was timed against the other.

## Mechanism

The ring builder, the same text in both kernels:

- **Column strips over the whole K.** A workgroup owns `ROWS` rows of B (8 or 16), which are `ROWS` output columns,
  and all m rows of A: N / `ROWS` workgroups of two or four waves, with no K split across workgroups and no
  workspace.
- **A K stage fills one ring slot.** A stage is `BK` = 32 · `U` · waves elements of K (128 or 256). Its bytes, the
  workgroup's B rows and then m rounded up to 8 rows of A, go into one slot of the LDS ring as XOR-swizzled 16 B
  chunks, by `buffer_load_dwordx4 … lds` DMAs, B with `sc0 nt` and A at the default cache policy
  (`../gemm/datapath.md` §2, §5). Every wave issues all `PASSES` DMAs of a stage ("so vmcnt counts agree across
  waves", the code's comment); an A row past m is sent to an offset past the buffer descriptor.
- **`issue(st)`** sends the DMAs of stage `st` to slot `st % NS`, `NS` being the ring depth. The K it reads is stage
  `(rot + st) % STAGES`, where `rot` is the workgroup index times the row's K-start step, so that workgroups start
  their K walks at different stages (no step in the m 2 row of N 8192 × K 4096).
- **`frag(slot, chunk0, row, u)`** is a 16 B `ds_read` of a slot: 8 bf16 of one row (a B row at `chunk0` 0, an A row
  at `chunk0` `ROWS * KV`) from the wave's `u`-th 32-K slice of the stage. A wave takes `U` slices, disjoint from the
  other waves', so every wave of the workgroup reads every slot.
- **The loop** over the K stages is unrolled when the kernel is built (`range_constexpr`). Stages 0 to `NS − 2` are
  issued before it. Stage `st` waits until at most `NS − 2` stages of DMAs are in flight and the wave's own LDS reads
  have landed (`s_waitcnt vmcnt(vm) lgkmcnt(0)`), meets the other waves at `s_barrier`, issues stage `st + NS − 1`
  into the slot that stage `st − 1` read, then reads slot `st % NS` and runs `mfma_f32_16x16x32_bf16`, A first, into
  one fp32 accumulator per 16 rows of A.
- **Fold.** After the loop each wave writes its accumulators to an LDS scratch; after a `gpu.barrier()` the threads
  add them over the waves in wave order, round once to bf16 and store. Columns past the strip and rows past m go to
  an offset past the buffer descriptor, where the store is dropped.

The rows of the two tables; a row covers every m above the row before it, up to its own:

| Kernel | m | Waves | K per stage (32-K slices per wave) | K stages | Ring slots | Columns per workgroup (workgroups) | DMAs per thread and stage | K-start step |
|---|---|---|---|---|---|---|---|---|
| N 4096 × K 8192 | 1 | 4 | 256 (2) | 32 | 8 | 16 (256) | 3 | 1 |
| | 2 | 2 | 256 (4) | 32 | 3 | 16 (256) | 6 | 1 |
| | 4 | 4 | 128 (1) | 64 | 8 | 8 (512) | 1 | 3 |
| | 8 | 2 | 256 (4) | 32 | 8 | 16 (256) | 6 | 1 |
| N 8192 × K 4096 | 1 | 4 | 128 (1) | 32 | 8 | 16 (512) | 2 | 3 |
| | 2 | 4 | 256 (2) | 16 | 3 | 8 (1024) | 2 | 0 |
| | 4 | 4 | 128 (1) | 32 | 8 | 16 (512) | 2 | 3 |
| | 8 | 4 | 128 (1) | 32 | 4 | 16 (512) | 2 | 3 |
| | 16 | 4 | 128 (1) | 32 | 8 | 16 (512) | 2 | 1 |

The source has two more builders with a ring and a barrier each: the tile builder of the larger sizes, and one that
no row of these two tables selects. All three barriers wait `vmcnt(N) lgkmcnt(0)` in `kernel_1.py`, `kernel_2.py` and `kernel_4.py` (read from the
sources).

## Code

### 1. Wait for the DMA and for the waves' LDS reads before the ring's barrier (N 8192 × K 4096, m ≤ 16)

The ring loop of the N 8192 × K 4096 kernel, which covers every m up to 16; the loop of the N 4096 × K 8192 kernel
is the same text. `issue(st)` sends the DMAs that fill ring slot `st % NS`, and `frag` is a `ds_read` of a slot;
`NS` is the ring depth, `STAGES` the number of K stages, `PASSES` the DMAs a thread issues per stage, `U` the 32-K
slices a wave reads per stage, `MF` the 16-row groups of A, `ROWS` the B rows a workgroup owns, `KV` the 16 B chunks
of one row in a stage (an eighth of the stage's K elements), and `rb_rd` and `ra_rd[i]` the lane's B row and A rows.
`vmcnt` counts the DMA, and the waves' own `ds_read`s of a slot count in `lgkmcnt`: after `s_waitcnt vmcnt(N)` and
`s_barrier` alone a wave can still have them in flight when the refill is issued, and the DMA overwrites what they
read. The wait therefore names both counters, in one inline-asm string with the barrier.

```python
for st in range_constexpr(NS - 1):
    issue(st)
for st in range_constexpr(STAGES):
    vm = min(NS - 2, STAGES - 1 - st) * PASSES
    llvm.InlineAsmOp(
        None, [], f"s_waitcnt vmcnt({vm}) lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
    )
    if const_expr(st + NS - 1 < STAGES):
        issue(st + NS - 1)  # refills the slot the waves read one stage earlier
    for u in range_constexpr(U):
        bf = frag(st % NS, 0, rb_rd, u)
        afs = [frag(st % NS, ROWS * KV, ra_rd[i], u) for i in range_constexpr(MF)]
        for i in range_constexpr(MF):
            acc[i] = rocdl.mfma_f32_16x16x32_bf16(
                T.vec(4, T.f32), [afs[i], bf, acc[i], 0, 0, 0]
            )
```

Not this: `f"s_waitcnt vmcnt({vm})\n\ts_barrier"`. The `ds_read`s of the stage before can still be in flight when
`issue` refills their slot: with that wait the N 4096 × K 8192 kernel gave wrong output at m 2 in 10 of 2000 calls
(relative error up to 8.7e-2) and different bits for the same input in 26, while another process ran matmuls on the
same GPU *(field, E1)*.

Explained in [gemm/datapath](../gemm/datapath.md) §4.

## Result

One measurement, on the N 4096 × K 8192 kernel on one MI355X with FlyDSL 0.3.2. The calls were eager, with a fresh
`a` each call, and every input was run twice back to back. An output counts as wrong when it is non-finite or its
relative max error against fp32 `a @ bᵀ` is above 2e-2, and as differing when the two runs of its input gave
different bits. The second process ran back-to-back bf16 8192 × 8192 matmuls on its own stream on the same GPU
*(field, E1)*.

| m | Waits before the barrier *(field, E1)* | Beside the second process: wrong, of 2000 | Differing, of 2000 | Alone: wrong, of 300 |
|---|---|---|---|---|
| 1 | `vmcnt` only | 0 | 0 | 0 |
| 2 | `vmcnt` only | 10 (worst relative error 8.7e-2) | 26 | 0 |
| 4 | `vmcnt` only | 0 | 0 | 0 |
| 8 | `vmcnt` only | not reported | not reported | 0 |
| 1, 2, 4, 8 | `vmcnt` and `lgkmcnt(0)` | 0 | 0 | not reported |

This measurement has no time for this path. The measurement on FlyDSL 0.5.0, of both kernels beside a second process
and with their times with and without the wait, is in `../gemm/datapath.md` §4.

## N 2304 × K 8192 at m 7–3073: the same source, with every builder in use

A third delivery of this source (`kernel_4.py`) differs from the N 4096 × K 8192 kernel in N, in its per-m table
and in a strip fixed at 9 rows of B, so that the ring builder launches 256 workgroups. Its table selects all three
builders, among them the one "that no row of these two tables selects" above, and the 129 sizes it stored span
m 7–3073. Read from the source and the values stored with the kernel, one run, the ruler's settings not stored
*(field, E4)*; not timed for this page. `run` builds one kernel per m, from the first row of `_CONFIGS` at or above
`a.shape[0]`; N and K are the module constants `_N` and `_K`. Every K split is folded in a fixed order with flags
that are this launch's dispatch id and queue pointer in a `torch.empty` workspace. The workgroup counts are the
source's expressions evaluated for every m of a row; an MI355X has 256 CUs.

| m (row of the table) | Builder and row | Stored speedup | Kernel, µs |
|---|---|---|---|
| 7–16 (≤ 16) | the ring builder of this page: 4 waves, K 512 a stage (4 slices a wave), 16 stages, 4 slots, K-start step 3, 9 columns a workgroup, 256 workgroups | 1.368–1.476 | 8.44–9.73 |
| 21–96 (17–96) | tiles of 32–96 rows × 96 columns on 2, 3 or 4 waves, K split 8 ways; 192 producer workgroups, then 144–240 reducer workgroups | 1.286–1.618 | 10.8–14.6 |
| 98–128 (97–128) | tiles 64×144 on 3 waves, a 4-slot ring, split 8; 256 producers (2 row blocks × 16 column blocks × 8 splits), then 192 reducers | 1.125–1.265 | 15.2–15.9 |
| 133–160; 161–192 (129–192) | tiles 160×96 on 4 waves and 192×96 on 8, 4 slots, split 8; 192 producers, then 180 and 216 reducers | 1.151–1.223; 1.132–1.214 | 17.6–19.9 |
| 196–256 (193–256) | the four-wave builder with every accumulator pinned to an AGPR: tiles 128×144, 4 slots, split 8, each split folding an eighth of the tile; 256 workgroups (2 × 16 × 8), no reducers | 1.21–1.369 | 19.3–20.5 |
| 259–384; 385–512 (257–512) | the same builder, 192×144 and 256×144, 3 slots, split 8; 256 workgroups | 1.089–1.262; 1.045–1.194 | 24.2–29.6 |
| 1024 (513–1024) | the same builder, 128×288, split 4 | 1.14 | 43.8 |
| 1026–1339 (1025–1344) | tiles 160×256 split 4, 128×192 and 192×128 split 2 | 1.084–1.179 | 47.6–54.4 |
| 1480–1691; 2048 (1345–1691, 1793–2048) | the four-wave builder, 96 or 128 rows × 288, split 2, the last split folds | 1.098–1.218; 1.181 | 59.5–70.9 |
| 2054–2160 (2049–2240) | tiles 224×192, split 2 | 1.106 | 75.8–77.6 |
| 2480–2560; 3072, 3073 (2241–3073) | one tile a workgroup, 192×128 and 224×128, no K split | 1.044–1.054; 1.107, 1.079 | 94.2–104 |

- **m 17–192: producers, then reducers** (`_build`). K is split 8 ways across workgroups, 1024 K a split in 16
  stages of 64, on a one-dimensional grid of 336–448 workgroups. The producers come first, at most 256 by an
  assert; each stores its fp32 partials and one flag per 16×16 fragment. The reducers poll the 8 flags of each of
  their fragments (one a wave to m 80, two from m 81), add the 8 partials in split order and store bf16.
- **m 193–512: every split folds** (`_build_big`). The 256 workgroups, as many as the CUs and the most the builder's
  assert allows, are 4 waves each. A wave stores its 18, 27 or 36 accumulators; the split raises its flag, polls
  until the 8 flags of its tile are raised, then adds the 8 partials over an eighth of the tile and stores bf16.
- **A poll that runs out stores NaN.** A poll is at most 65,536 rounds of `s_sleep 1` and a read of the flags. If
  they are not all raised by then, the reducer or the split stores NaN in place of every sum of its share; a
  comment in `_build` counts on the accuracy check to catch it. Workgroups go to the eight XCDs in turn, so a split
  can wait on one that another stream keeps off the GPU until the poll runs out: the delivered file no longer lists
  the sizes that split K, m 21–2160, which run aiter's kernel; the table's speedups for them are as stored before.
- Five stored sizes are under 1.05, none under 1: m 385 (1.045), the first size of the 256-row split-8 row, and
  m 2480, 2488, 2496 and 2560 (1.044–1.049) on the unsplit tiles.
- The four-wave builder emits its MFMAs in program order and places the stage's DMA issues and the next K step's
  LDS reads at fixed fractions of the stage's MFMAs (the pairs (0.2, 1.8) and (0.3, 0.9) of its rows;
  `../gemm/mainloop.md` §3).
- The module docstring gives that builder m 193..512, 1024 and 1345..2048; the table gives it every m of 513–1024
  as well, and gives m 1692–1792 to a plain 192×192 split-2 tile.
- All three ring barriers wait `vmcnt(N) lgkmcnt(0)`, as in the kernels above. An m above 3073 runs the last row,
  256×288 tiles with no split, which no stored size timed.
- **What is written in for this shape.** `_N`, `_K`, the strip's 9 columns and the rows of `_CONFIGS`, whose tiles
  are 96 columns wide in rows `32`–`96`, `160` and `192`, 144 in rows `128`, `256`, `384` and `512`, and 288 in
  row `1024` (2304 = 24 × 96 = 16 × 144 = 8 × 288). `_build` and the ring builder assert that the width divides N
  and that K divides into whole stages; `_build_big` asserts the second and not the first.
- **Moved to N 1536 × K 7168** (the source's expressions evaluated on a CPU for the rows to `1024`; nothing built
  or timed): K passes every assert (at split 8, 7168 / 8 = 896 is 14 stages of 64) and the 96-wide rows pass
  theirs. The ring builder and row `128` fail the assert on N. Rows `256`–`1024` raise nothing:
  `N_BLOCKS = n // BN` rounds down, the launch covers 1440 columns and the last 96 columns of `out` are never
  stored. A width of 96 in the 144-wide rows passes every assert and gives 16 × 2 × 8 = 256 workgroups at
  m 193–512; it is a candidate, not built, checked or timed.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=2000 calls per m and build under contention, 300 per m alone; eager calls, a fresh A each call, each input run twice back to back and compared bit for bit, the output against fp32 `a @ bᵀ` (wrong: non-finite or relative max error > 2e-2); contention: a second process running back-to-back bf16 8192 × 8192 matmuls on its own stream on the same GPU] the N 4096 × K 8192 kernel under contention, m=2: with `vmcnt`-only waits 10 of 2000 wrong (worst relative error 8.7e-2) and 26 of 2000 with different bits; with `lgkmcnt(0)` added to the waits of both ring barriers, 0 and 0; m=1 and 4: 0 and 0 in both builds; m=8 with `lgkmcnt(0)`: 0 and 0; alone, with `vmcnt`-only waits, m 1, 2, 4, 8: 0 wrong of 300 each (bf16 GEMM n4096 k8192)
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=3, a probe on the per-kernel CUDA-graph timer, the canonical kernel timed alongside in one process in alternating order over 4–6 rounds, medians; then the run's bench harness twice] loop barrier as a bare `s_barrier` with one spare ring slot per operand (rb1s1) against `gpu.barrier()`: m=128 7.945 / 7.908 / 7.909 against 8.007 / 7.955 / 7.962 µs, second bench 7.937 / 7.933 against 8.002 / 7.997; m=64 6.423 / 6.429 against 6.436 / 6.438; m=32 5.389 against 5.384; m=16 5.174 against 5.170; without the spare slot (hazard not covered) m=128 7.935; `lgkmcnt(0)` then a bare `s_barrier` 8.096; ISA of rb1s1 at m=128: at most 3 LDS ops in flight at each loop barrier, all from the most recent tile; not kept (it failed the run's gate) (bf16 GEMM N=6144, K=1536, 16 waves at m=128)
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=1, compile-only probe (`COMPILE_ONLY=1 ARCH=gfx950`, `examples/01-vectorAdd.py` plus an LDS store, `fx.gpu.barrier()` and an LDS read), its IR and ISA dumps; and the ISA of a GEMM build in a tuning run] after convert-gpu-to-rocdl: `llvm.fence syncscope("workgroup") release`, `rocdl.s.barrier`, `llvm.fence syncscope("workgroup") acquire`; final ISA: `global_store_dwordx4` (line 89), then `ds_write_b32`, `s_waitcnt lgkmcnt(0)`, `s_barrier` (lines 96-98), with no `vmcnt` wait in between; the tuning run's record: "The ISA showed that `gpu.barrier()` emits waits on outstanding memory ops, including `lgkmcnt(0)`, before each loop `s_barrier`" (bf16 GEMM N=6144, K=1536)
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] N 2304 × K 8192, 129 stored sizes at m 7–3073: 1.044–1.618, 5 below 1.05 (m 385, 2480, 2488, 2496, 2560) and none below 1; per row of the kernel's table as in § N 2304 × K 8192; m: speedup (µs): 7: 1.464 (8.44); 8: 1.476 (8.51); 14: 1.395 (9.5); 16: 1.368 (9.73); 21: 1.512 (10.8); 24: 1.509 (10.9); 28: 1.511 (11.0); 32: 1.512 (11.1); 35: 1.597 (11.3); 40: 1.578 (11.5); 42: 1.58 (11.5); 48: 1.581 (11.6); 49: 1.302 (12.1); 56: 1.305 (12.2); 64: 1.286 (12.4); 70: 1.532 (12.9); 72: 1.618 (12.8); 77: 1.59 (13.0); 80: 1.604 (13.0); 84: 1.481 (14.3); 88: 1.485 (14.5); 91: 1.466 (14.6); 96: 1.505 (14.6); 98: 1.265 (15.2); 104: 1.263 (15.3); 105: 1.263 (15.4); 112: 1.254 (15.4); 120: 1.125 (15.6); 126: 1.213 (15.9); 128: 1.184 (15.8); 133: 1.178 (17.7); 136: 1.176 (17.6); 140: 1.181 (17.7); 144: 1.199 (17.7); 147: 1.223 (18.0); 152: 1.219 (18.0); 154: 1.219 (18.2); 160: 1.151 (18.1); 161: 1.214 (19.1); 168: 1.208 (19.1); 176: 1.198 (19.5); 182: 1.19 (19.8); 184: 1.185 (19.9); 189: 1.192 (19.9); 192: 1.132 (19.8); 196: 1.21 (20.4); 200: 1.217 (20.4); 203: 1.22 (20.5); 208: 1.227 (20.3); 210: 1.233 (20.4); 216: 1.254 (20.1); 217: 1.254 (20.1); 224: 1.253 (19.6); 232: 1.369 (19.3); 238: 1.345 (19.5); 240: 1.357 (19.3); 245: 1.355 (19.5); 248: 1.322 (20.1); 252: 1.327 (19.9); 256: 1.287 (20.1); 259: 1.089 (25.2); 272: 1.124 (24.8); 273: 1.113 (25.1); 288: 1.133 (24.7); 294: 1.122 (25.0); 304: 1.155 (24.2); 308: 1.159 (24.4); 320: 1.121 (24.4); 322: 1.233 (24.5); 336: 1.244 (24.4); 352: 1.253 (24.5); 357: 1.262 (24.4); 368: 1.26 (24.5); 371: 1.258 (24.7); 384: 1.212 (24.8); 385: 1.045 (28.8); 400: 1.055 (28.9); 406: 1.057 (28.8); 416: 1.061 (29.0); 420: 1.063 (28.9); 432: 1.071 (29.0); 434: 1.077 (29.0); 448: 1.097 (29.2); 464: 1.194 (29.2); 480: 1.187 (29.4); 496: 1.177 (29.5); 512: 1.128 (29.6); 1024: 1.14 (43.8); 1026: 1.129 (47.6); 1032: 1.128 (47.8); 1080: 1.162 (47.9); 1120: 1.094 (53.5); 1128: 1.084 (53.8); 1136: 1.085 (54.0); 1144: 1.101 (54.4); 1152: 1.166 (50.6); 1240: 1.177 (53.2); 1248: 1.179 (53.1); 1256: 1.15 (53.2); 1264: 1.152 (53.3); 1272: 1.149 (52.5); 1280: 1.143 (52.6); 1339: 1.136 (54.1); 1480: 1.218 (59.5); 1488: 1.203 (60.1); 1496: 1.196 (60.6); 1504: 1.197 (61.2); 1512: 1.198 (61.4); 1520: 1.183 (61.6); 1528: 1.18 (62.0); 1536: 1.18 (61.9); 1691: 1.098 (66.2); 2048: 1.181 (70.9); 2054: 1.106 (75.8); 2152: 1.106 (77.6); 2160: 1.106 (77.4); 2480: 1.044 (94.3); 2488: 1.049 (94.2); 2496: 1.047 (94.3); 2504: 1.051 (94.5); 2512: 1.052 (94.7); 2520: 1.051 (94.9); 2528: 1.053 (94.7); 2536: 1.054 (94.6); 2544: 1.054 (94.7); 2552: 1.053 (94.7); 2560: 1.044 (94.8); 3072: 1.107 (104.0); 3073: 1.079 (104.0); the accuracy check stored with every size reads passed
