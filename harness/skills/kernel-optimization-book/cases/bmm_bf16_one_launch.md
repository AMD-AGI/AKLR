---
title: "bf16 batched GEMM (bmm) at m 8–112: N 512 × K 128 with B stored (K, N), batch 96, and N 128 × K 512 with B stored (N, K), batch 12 — one launch, a batch element's tile per workgroup with its whole K in LDS, C stored from registers, per-m tables for the DMA wait and the wave layout"
kind: case
ops: [bmm]
dtypes: [bf16]
regimes: ["M 8-112"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.5.0
basis: "measured N=1"
measured:
  - {metric: "`torch.bmm` time / kernel time, per size, 8 paired rounds on the graph timer with the cache flushed", value: "1.34–1.50 at m 8–112; the kernel takes 4.2–7.2 µs", gpu: MI355X, workload: "N 512 × K 128, B stored (K, N), batch 96, m 8, 12, 16, 24, 32, 40, 48, 56, 60, 64, 80, 96, 112", date: "2026-12"}
  - {metric: "aiter's CK batched bf16 GEMM time / kernel time, per size, 8 paired rounds on the graph timer with the cache flushed", value: "1.12–1.23 at m 8–60 and 2.21–2.25 at m 64–112, where the baseline steps from 5.3 to 9.6 µs; the kernel reads 4.33–4.36 µs at every m", gpu: MI355X, workload: "N 128 × K 512, B stored (N, K), batch 12, m 8, 12, 16, 24, 32, 40, 48, 56, 60, 64, 80, 96, 112", date: "2026-12"}
---

# bf16 batched GEMM at m 8–112, N 512 × K 128 and N 128 × K 512: one launch, the whole K in LDS

Two FlyDSL kernels for the batched multiply, one independent GEMM per batch element `i`, each built for m 8, 12,
16, 24, 32, 40, 48, 56, 60, 64, 80, 96 and 112 ("m" is M, the rows of `a[i]`):

- **N 512 × K 128, `b` stored (batch, K, N), batch 96:** `out[i] = a[i] @ b[i]`. It replaces `torch.bmm(a, b)`,
  which SGLang calls for an MLA layer's absorbed weight products; aiter has no batched GEMM for a `b` stored this
  way. The whole kernel is `sources/bmm_bf16_one_launch/kernel_1.py` (482 lines), "the first kernel" below.
- **N 128 × K 512, `b` stored (batch, N, K), batch 12:** `out[i] = a[i] @ b[i].T`. It replaces aiter's CK batched
  bf16 GEMM (`aiter.ops.batched_gemm_op_bf16.batched_gemm_bf16_CK`). The whole kernel is
  `sources/bmm_bf16_one_launch/kernel_2.py` (362 lines), "the second kernel" below.

Both are one launch with no workspace. A FlyDSL bmm of the second shape is the kernel the profiled-timer page
times to show a ruler's floor ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)): back to
back it runs within half a microsecond of an empty kernel (§ Counter-signals).

## Applies when

- `a` (batch, m, K) and `b` bf16, row-major, not preshuffled; no bias; bf16 `out` (batch, m, N), written into the
  buffer the caller passes. Two runs must give the same bytes: every output element is accumulated in fp32 by one
  wave, K step after K step, and rounded once at the store. No atomics, no scratch.
- Many small multiplies. Per batch element `b` is 128 KiB at both shapes and `a` at most 28 KiB (K 128) or 112 KiB
  (K 512), estimated from the shapes; the batch supplies the workgroups: 768 at N 512 × K 128, 96–240 at N 128 ×
  K 512.
- The whole K of a workgroup's A tile and B tile fits in LDS together, so every load is issued before the first
  MFMA and nothing is refilled: 20–44 KiB of LDS a workgroup at K 128, 32–64 KiB at K 512 (the builders'
  arithmetic).
- m and batch are fixed when the kernel is built: each (batch, m) gets its own build, cached by the entry point.
- `b` is used as the caller stores it. A `b` stored (K, N) is read from LDS with the transposing read, a `b`
  stored (N, K) with plain 16 B reads; neither kernel transposes or packs `b` in a launch of its own.

## Counter-signals

- **The kernel sits near the cost of its launch.** A FlyDSL bmm of N 128 × K 512 at batch 12 ran 1.75, 1.89 and
  2.12 µs at m 8, 64 and 112 back to back in a CUDA graph, where a one-element `zero_` ran 1.70 µs on the same
  rulers (`../pitfalls/profiled_timer_floor.md` E4, E5). N 512 × K 128 at batch 96 was not timed back to back. For a port
  that means:
  - A second launch costs about as much as the kernel: a transposing or packing copy of `b`, a zeroing node or a
    fold in a launch of its own adds about the empty kernel's 1.70 µs back to back and about 4 µs on a profiled
    clock (the same page, E4); in Triton, a second launch that summed split-K partials added 1.73–2.32 µs a call
    (`../patterns/launch_floor_small_m.md` E1). Read `b` in the layout the caller stores and stay in one launch.
  - Whatever delays the first load is paid in full. Both kernels pass the three operands as `fx.Pointer` and
    preload them into SGPRs (`amdgpu-kernarg-preload-count` 6), so that the first DMA does not wait for the
    kernel-argument loads; on other delivered FlyDSL bf16 GEMMs that saved 0.24–0.34 µs a call where it took
    effect (`../patterns/launch_floor_small_m.md`, Candidate techniques), and it was not timed on these two. Keep
    the workgroup decode to masks and divisions by constants (`../gemm/schedule_and_locality.md` §2).
  - On a clock that profiles the GPU queue the kernel reads the clock's floor, about 4 µs, and its margin over
    the baseline reads smaller than it runs: 1.14× at m 8 on a tracer against 1.51× back to back at N 128 × K 512
    (`../pitfalls/profiled_timer_floor.md` E5). Time an empty kernel beside both arms, and time back to back.
- **Whole K in LDS does not scale with K or with the tile.** A workgroup's LDS is K × 128 B + rows × K × 2 B in
  the first kernel (its 64-column B tile and every row of `a[i]`, rounded up to 16) and (tile rows + tile
  columns) × K × 2 B in the second. Estimated from those: the first layout at K 512 passes the 160 KiB of a CU
  above 96 rows, and the second kernel's 32 × 32 tile needs 256 KiB at K 2048. Count the LDS against the
  workgroups a CU must hold (`../gemm/grid_pricing.md` §1); past it the operands need a ring
  (`../gemm/small_m.md` §5). The wait counts, at most 3 and 12 here, must stay within the 63 that
  `s_waitcnt vmcnt` encodes (`../gemm/schedule_and_locality.md` §4). Neither builder checks either limit.
- **The first kernel's tables are keyed by exact m and were set at batch 96 and N 512.** An m that is in no table
  takes each table's default without a message; several rows switch off without a message at another batch; the
  remap is wrong at another N (§ Mechanism, Porting the first kernel). The source records no reason why an m is in
  a table: every row is a result to race again.
- **The second kernel's tile rule is one round of 256 workgroups at batch 12.** `_pick` takes the first tier
  whose grid has at most 256 workgroups and otherwise the 32 × 32 tier, whatever its grid. Estimated from the
  rule: above batch 64 every m gets 32 × 32 tiles, and at N 512 with batch 96 that tier is 1,536 workgroups or
  more, against the first kernel's 768.
- **Only the 13 sizes above, at one batch each, were built and checked.** Both builders accept other m and batch.

## Mechanism

Shared by both kernels:
- **One launch, a batch element's tile per workgroup.** No prologue kernel, no workspace, no reduction across
  workgroups. The entry keeps one compiled launcher per (batch, m, device) and calls that object, not the traced
  function (`../flydsl/gemm.md` § autotune §6).
- **A buffer descriptor per batch element** for A, B and C: base = the tensor's base + element index × element
  bytes, `num_records` = one element's bytes. A rows past m read zero and feed only output rows that are not
  stored (`../gemm/datapath.md` §8, `../gemm/correctness.md` §6). The first kernel computes the element offset in
  64 bits; the second in 32 bits, zero-extended, and asserts batch × the largest element under 2³¹ bytes.
- **Every byte of the A tile and the B tile goes to LDS before the first MFMA**, by `s_mov_b32 m0` and
  `buffer_load_dwordx4 … offen sc0 lds` in inline asm: 16 B a lane, thread t of DMA round r filling 16 B chunk
  r × threads + t, so a wave writes 1 KiB of contiguous LDS per DMA. Each DMA reads eight whole 128 B lines when
  the tensor starts on a line: the XOR swizzle is applied to the global offset and only permutes 16 B chunks
  inside a row's segment (`../gemm/datapath.md` §2, §5, §6). The waits are the kernel's own `s_waitcnt vmcnt(n)`
  and `s_barrier`, also inline asm; no LDS byte is written twice, so they need no `lgkmcnt` term
  (`../gemm/datapath.md` §4).
- **`mfma_f32_16x16x32_bf16` with B as its first operand.** A lane of the accumulator then holds 4 consecutive
  columns of one output row, and C is stored from registers with no shuffle through LDS (`../gemm/epilogue.md`
  §1). Waves that own no output still issue their share of the DMAs and join every barrier.
- **Branches are per wave.** A wave's layout is chosen by a branch on its wave index, so every lane of a wave
  takes the same side; the MFMA and the transposing read ignore EXEC (`../gemm/correctness.md` §6,
  `../hardware/gfx950/memory_and_sync.md` §4.4). The second kernel takes the index through `readfirstlane`.

**The first kernel: N 512 × K 128, `b` stored (K, N)**, 4 waves a workgroup (§ Code 1–5):
- **Grid.** batch × N / 64 workgroups in one dimension, 768 here. A workgroup owns one batch element `bi`, one
  tile `nt` of 64 output columns and all m rows, as `MB` = ⌈m / 16⌉ blocks of 16. Plain order is `bi = p mod
  batch`, `nt = p / batch`. The kernel's comments take workgroups equal mod 8 to share an XCD (measured:
  `../gemm/schedule_and_locality.md` §2) and workgroups p, p + 256 and p + 512 to share a CU (the kernel's own
  statement; no page of this book measures it). With batch a multiple of 8 either order puts all tiles of a
  batch element on one XCD; the remap (§ Code 2) also gives the three workgroups of a CU consecutive tiles, mostly
  of one batch element, where plain order gives them three batch elements.
- **B in LDS.** LDS row r is K-row r of the tile, 128 B (64 columns), 16 KiB in all. B takes 4 DMA rounds, and
  round ii brings K-rows 32·ii to 32·ii + 31: MFMA K step ii. 16 B slot p of row r holds slot p ^ key(r), with
  key = 2·(bit 1 of r) + 4·(bit 3 of r): bit 0 of the slot is not touched, so each 32 B block of 16 columns stays
  whole (the comment of `_b_swz`).
- **A in LDS.** LDS row i is row i of `a[bi]`, 256 B, one DMA round per 16-row block; slot p of row i holds slot
  p ^ (i mod 16). `sc0` on both operands and no `nt`: "B stays in L2 across back-to-back calls" (the comment).
- **Reads.** The MFMA's B operand needs, per lane, 8 K-values of one column, and LDS holds K-rows: two
  `ds_read_tr16_b64` per operand, at K-row 8·g + ⌊L / 4⌋ of the K step and 4 rows further (lane = 16·g + L). The
  four lanes that address one K-row sit at columns 0, 8, 16 and 24 of a 32-column half, plus 4·b, so operand
  b ∈ {0, 1} is the 16 columns made of the b-th 4-column piece of every 8-column group
  (`../hardware/gfx950/memory_and_sync.md` §4.4, Layout). One address serves a lane's eight reads through
  immediates: from a first row with bit 2 clear the others are 4 and multiples of 32 further, and the key uses
  row bits 1 and 3 only. A is read 16 B a lane.
- **Accumulators and stores.** With B first, lane (g, L) of operand b's accumulator holds the b-th piece of
  column group g in row L, so a lane's two accumulators pack to 8 consecutive columns: one 16 B store, `sc0 sc1`.
  `store_half` writes a 32-column half of 16 rows (64 B runs). For `store_lines` A's rows are fed to the lanes in
  the order `R = L // 2 + 8 * (L % 2)`, so lanes L and L ^ 1 hold rows r and r + 8; they swap one packed piece
  by DPP, and each of a block's two store instructions writes eight whole rows of the tile, 128 B each. With
  `bcf` the lanes whose L has bit 1 set read the other 8 B of each 16 B slot, "no LDS bank conflicts" (the
  comment), and the two pieces are swapped back in the lanes with g ≥ 2 before the store.
- **Wave layouts** (§ Code 5). `paired`: wave (wr, wc) owns column half wc of row blocks wr, wr + 2, and so on;
  at one block only two waves compute. `rows4`: wave w owns whole rows of blocks w and w + 4, each block's stores
  issued before the next block's MFMAs. `mixed`: wave w owns whole rows of block w, then column halves of the
  blocks from 4 on, on the B fragments it already holds.
- **Wait.** One `s_waitcnt vmcnt(0)` and `s_barrier`, or a K-split wait: with A issued first a wave's B DMAs are
  its youngest loads, so `vmcnt(left)` with `left` B rounds outstanding publishes A and the first K steps, and
  the fragment reads of each group are issued as it lands. The MFMAs follow the last group, or run one group
  behind the wait (`_MFMA_SKEW_M`). Fragment reads are fenced in front of the MFMAs by `sched_barrier(0)`: "else
  LLVM waits on a read before nearly every MFMA" (the comment).
- **Priority.** Every wave sets `s_setprio 2` after its DMAs; `paired` and `mixed` set 0 before their last
  stores, `rows4` does not. The comment's reason: "on every SIMD the waves still computing win issue over those
  storing". What the priority arbitrates is not in the ISA (`../hardware/gfx950/memory_and_sync.md` §5), and on
  other loops its placement was a per-shape race (`../gemm/mainloop.md` §2).

What each per-m table of the first kernel does, and what it is tied to:

| Table | m in it | Effect | Tied to |
|---|---|---|---|
| `_A_FIRST_M` | 8–64 | A's DMAs are issued before B's; otherwise B's first | required by a K-split wait (asserted) |
| `_KSPLIT` | 8, 12, 16: 4; 24–48: 2 | the B rounds are waited in that many groups along K; otherwise one wait | A first and `paired` (asserted); must divide K / 32 (the build fails otherwise); needs one DMA round = one K step (not checked) |
| `_MFMA_SKEW_M` | 40, 48 | a group's MFMAs are issued after the next group's reads | ignored without a K split |
| `_REMAP_M` | 12, 16, 32, 56, 60, 64, 112 | a CU's workgroups take consecutive tiles | N / 64 = 8; off unless batch × N / 64 is a multiple of 256 |
| `_ROT_M` | 8, 12, 40 | which waves own which row blocks rotates with p / 256 | read only where `MB` is 1 or odd; no effect on a grid of 256 or fewer |
| `_SLOT_DELAY_M` | 8, 16, 80 | workgroup p runs p / 256 times `s_sleep 0` between its DMAs and its wait | no effect on a grid under 512 |
| `_A_TRIM_M` | 40 | A's DMA covers m rows, not the tile rounded up to 16; the last round is issued by the lanes below the count | changes nothing at a multiple of 16 |
| `_MIX4_M` | 60, 64 | waves 0–1 `rows4` on blocks 0 and 2, waves 2–3 `paired` on blocks 1 and 3 | `MB` = 4 (asserted) |
| `_MIXED_M`, `_ROW4_M` | 80, 96; 112 | `mixed`; `rows4` | 4 < `MB` ≤ 8; `MB` > 4 and not a multiple of 4 (asserted) |

The ISA gives `s_sleep 0` as no sleep (`../hardware/gfx950/memory_and_sync.md` §5), so what `_SLOT_DELAY_M` buys
is not explained by the source. What the tables give at each delivered m, computed from the constants:

| m | `MB` | LDS | First | K-split | Wave layout | Remap | Also |
|---|---|---|---|---|---|---|---|
| 8 | 1 | 20 KiB | A | 4 | `paired`, two waves compute | no | rotation, slot delay |
| 12 | 1 | 20 KiB | A | 4 | `paired`, two waves compute | yes | rotation |
| 16 | 1 | 20 KiB | A | 4 | `paired`, two waves compute | yes | slot delay |
| 24 | 2 | 24 KiB | A | 2 | `paired`, one block a wave | no | |
| 32 | 2 | 24 KiB | A | 2 | `paired`, one block a wave | yes | |
| 40 | 3 | 28 KiB | A | 2, skewed | `paired`, two waves on blocks 0 and 2, two on block 1 | no | rotation, A trimmed |
| 48 | 3 | 28 KiB | A | 2, skewed | `paired`, two waves on blocks 0 and 2, two on block 1 | no | |
| 56 | 4 | 32 KiB | A | 1 | `paired`, two blocks a wave | yes | |
| 60, 64 | 4 | 32 KiB | A | 1 | `_MIX4_M` | yes | |
| 80 | 5 | 36 KiB | B | 1 | `mixed`: waves 0–1 also take a half of block 4 | no | slot delay |
| 96 | 6 | 40 KiB | B | 1 | `mixed`: every wave also takes a half of block 4 or 5 | no | |
| 112 | 7 | 44 KiB | B | 1 | `rows4`: waves 0–2 two blocks, wave 3 one | yes | |

**The second kernel: N 128 × K 512, `b` stored (N, K)** (§ Code 6–8):
- **Grid.** Three dimensions, (N / tile columns, ⌈m / tile rows⌉, batch): a workgroup owns one block of rows and
  one block of columns of one batch element. There is no XCD or CU logic. `_pick` takes the first tier whose
  grid has at most 256 workgroups:

  | Tier | Tile, rows × columns | Waves: compute / all | LDS | m at batch 12 | Workgroups | LDS reads |
  |---|---|---|---|---|---|---|
  | `_TINY` | 16 × 16 | 1 / 2 | 32 KiB | 8–32 | 96 (m ≤ 16), 192 | `hoist` |
  | `_SMALL` | 16 × 32 | 2 / 2 | 48 KiB | 40–80 | 144, 192 (m 56–64), 240 (m 80) | `hoist` |
  | `_LARGE` | 32 × 32 | 4 / 4 | 64 KiB | 96, 112 | 144, 192 | `pipe` |

  A compute wave owns one 16 × 16 fragment of the output in every tier. In `_TINY` the second wave only issues
  DMAs and joins the barriers: it halves the DMA rounds of a wave to 8 per operand.
- **LDS.** A's tile, then B's, each `[panel][row][chunk]`: 8 K panels of 64, a row's panel being 128 B, 8 chunks
  of 16 B. LDS chunk c of a row holds chunk c ^ key of that row's panel, key = (row / 2) mod 8, which "spreads
  the rows of one fragment read over distinct bank slots" (the comment; `../gemm/datapath.md` §3). A and B are
  filled and read by the same two functions, 16 B a lane per read. `sc0` on both; the tiers carry an `nt` switch
  for B that every tier leaves off.
- **Order and waits.** The DMA rounds of A and B are sorted by the first panel they touch, so the operands arrive
  panel by panel. Two waits: when panels 0–3 are in, `s_waitcnt vmcnt(n)` with n the rounds issued after them (8,
  12 and 8 in the three tiers) and `s_barrier`, then K steps 0–7 are read and multiplied while panels 4–7 are in
  flight; then `vmcnt(0)`, `s_barrier` and K steps 8–15 (the docstring: "so the first half's MFMAs overlap the
  rest"). Each wait is fenced by `sched_barrier(0)` on both sides.
- **LDS-read schedule.** `hoist`: the 16 fragment reads of a wait group are fenced in front of its 8 MFMAs.
  `pipe`, with four compute waves: 8 reads, then four times one MFMA and 2 reads, then 4 MFMAs, by
  `sched_group_barrier` (`../gemm/schedule_and_locality.md` §3). The comment's reason: "Four waves sharing LDS
  read bandwidth 'pipe' their reads instead of hoisting them."
- **Store.** One 8 B store a lane per fragment, `sc1`, 32 B runs; rows at or past m are skipped by a per-lane
  `if`. Which cache bits win on C is a per-m race (`../gemm/epilogue.md` §5).

**How the two differ, and why.**
- **`b`'s storage decides the B path.** Stored (N, K), a row of `b` is K-contiguous for one output column, which
  is the MFMA's operand order: A and B share one LDS layout and one 16 B read. Stored (K, N), the operand is a
  column of the stored matrix: LDS rows are K-rows, the read is the transposing one at 8 B an instruction
  (`../gemm/datapath.md` §9), and the swizzle may only move whole 32 B blocks. Changing `trans_b` changes the
  fill, the swizzle and the read of B; a transposed copy of `b` is a second launch (§ Counter-signals).
- **K decides the wait.** At K 128 there are 4 K steps and B's 4 DMA rounds are those steps, so the wait is 1, 2
  or 4 groups of rounds, per m. At K 512 there are 16 steps, laid out as 8 panels and waited in two halves.
- **N and batch decide the grid, and the grid decides the rest.** N 128 at batch 12 fits one round of 256
  workgroups with 16- or 32-column tiles and rows split across workgroups; the kernel has one rule and no
  placement logic. N 512 at batch 96 is 768 workgroups even at 64 columns with all m rows in one workgroup, three
  to a CU by the kernel's comment: the tables keyed to p / 256 (remap, rotation, delay) and the per-m division of
  the row blocks among the 4 waves exist only there.

**Porting the first kernel** (`b` stored (K, N)). Re-derive, then print what each m runs before timing
([gemm/workflow](../gemm/workflow.md), Step 0):
- **N.** The grid is batch × (N // 64) and the store offsets use `_N`. Not asserted: an N that is not a multiple
  of 64 leaves its last columns unwritten.
- **The remap is written for N / 64 = 8.** `t & ~(_N_TILES - 1)` stands for (t / tiles per element) × 8 XCDs and
  `t & (_N_TILES - 1)` for t mod tiles per element, which they are at 8 tiles. Run on the CPU at 2, 4, 12 and 16
  tiles, the map is no permutation of (batch element, tile): with fewer tiles some pairs come twice and others
  not at all, with more it names batch elements past the tensors. Nothing asserts it. Write the division and
  the remainder and check that the map is a permutation of the grid you launch
  (`../gemm/schedule_and_locality.md` §2, Mechanics), or empty `_REMAP_M`. The remap runs only when batch × N / 64
  is a multiple of 256: otherwise plain order runs, with no message.
- **K.** `issue_a` has the 16 B slots of a row of A as the literal 16 (`row = gt // 16`,
  `slot = (gt % 16) ^ (row % 16)`): it is K × 2 / 16, and the key needs at least 16 slots a row (K ≥ 128). Neither
  is checked. K must be a multiple of 32 (`STEPS = _K // 32`, not asserted), and `_KSPLIT` values divide K / 32.
- **Tile width or thread count.** `kwait` counts DMA rounds and the reads after it take K steps: they match
  because 256 threads × 16 B is 32 K-rows of a 64-column tile. With another ratio `left` no longer covers the K
  steps read after the wait, with no assert: keep 64 columns on 256 threads or rewrite `kwait`.
- **m.** Every table is keyed by exact m. For a new m compute `MB`, take the rows of the delivered m with the
  same `MB` as the first candidate, then race `_A_FIRST_M`, `_KSPLIT` with and without the skew, the layout the
  asserts allow at that `MB`, and the remap.
- **Batch.** Rotation and slot delay do nothing on a grid of one round or less. LDS a workgroup, 16 KiB + 256 B
  a row here, sets how many workgroups a CU holds (`../gemm/grid_pricing.md` §1).

**Porting the second kernel** (`b` stored (N, K)):
- Set `_N` and `_K`, and `_K_PANELS` so that K / `_K_PANELS` is 32, 64 or 128 (asserted through the K steps per
  panel and the chunks per panel row); the swizzle key and both wait counts follow from it.
- Each tier must make both operand tiles a whole number of DMA rounds, with no round across the middle wait, and
  N a multiple of the tile's columns: all asserted. LDS and the wait counts are not (§ Counter-signals).
- Recompute where `_pick` changes tier at your batch and N, and add a wider tier where the 32 × 32 one passes a
  round: the rule falls through to it without a message.
- The entry rejects `trans_b` false and a bias. For a `b` stored (K, N) take the first kernel's B path.

## Code

The two whole kernels are in this book: `sources/bmm_bf16_one_launch/kernel_1.py` (N 512 × K 128, `b` stored
(K, N)) and `sources/bmm_bf16_one_launch/kernel_2.py` (N 128 × K 512, `b` stored (N, K)), the delivered files with
the kernel function and one error message renamed. Port from those files; the entries are the tables and the
pieces a port has to touch. `tid` is the thread in the workgroup, `wid` its wave, `pid` the workgroup.

### 1. First kernel: the constants, the per-m tables and the plan `_build` makes of them

N 512 × K 128, `b` stored (K, N). `MB` is the tile's 16-row blocks, `GRID` the workgroups, `B_LOADS` and `A_LOADS`
the DMA rounds, `N_RB` the row blocks a `paired` wave owns. `REMAP` and `SKEW` are the two rows that switch off
without a message.

```python
_N = 512
_K = 128
_TILE_N = 64
_N_TILES = _N // _TILE_N
_WARP = 64
_WARPS = 4
_THREADS = _WARP * _WARPS
_DMA = 16
_B_ROW_BYTES = _TILE_N * 2  # 128
_A_ROW_BYTES = _K * 2  # 256
_B_LDS_BYTES = _K * _B_ROW_BYTES  # 16 KiB
_CUS = 256  # workgroups p, p + _CUS, ... share a CU
_XCDS = 8  # workgroup p runs on XCD p % _XCDS
_C_STORE_AUX = 17  # sc0 sc1
_DMA_BITS = "sc0"  # no nt: B stays in L2 across back-to-back calls
_A_FIRST_M = frozenset({8, 12, 16, 24, 32, 40, 48, 56, 60, 64})  # A DMA issued before B
_KSPLIT = {8: 4, 12: 4, 16: 4, 24: 2, 32: 2, 40: 2, 48: 2}  # DMA-wait chunks along k
_MFMA_SKEW_M = frozenset({40, 48})  # MFMAs one chunk behind the DMA wait
_REMAP_M = frozenset({12, 16, 32, 56, 60, 64, 112})  # a CU takes consecutive tiles
_ROW4_M = frozenset({112})  # every wave stores whole rows of every fourth row block
_MIXED_M = frozenset({80, 96})  # whole rows of block w, then halves of the rest
_MIX4_M = frozenset({60, 64})  # a whole-row and a half-row wave pair
_ROT_M = frozenset({8, 12, 40})  # the waves' row blocks move with the CU slot
_SLOT_DELAY_M = frozenset({8, 16, 80})  # later CU slots start their wait late
_A_TRIM_M = frozenset({40})  # A DMA moves only the m real rows
```

```python
def _build(batch, m):
    MB = (m + 15) // 16
    TILE_M = MB * 16
    A_LDS_OFF = _B_LDS_BYTES
    LDS_BYTES = _B_LDS_BYTES + TILE_M * _A_ROW_BYTES
    B_LOADS = _B_LDS_BYTES // (_THREADS * _DMA)  # 4
    A_DMA_TOTAL = (m if m in _A_TRIM_M else TILE_M) * _A_ROW_BYTES // _DMA  # vectors
    A_LOADS = (A_DMA_TOTAL + _THREADS - 1) // _THREADS
    A_PARTIAL = A_DMA_TOTAL % _THREADS != 0
    LdsArr = fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]
    GRID = batch * _N_TILES
    A_FIRST = m in _A_FIRST_M
    N_RB = (MB + 1) // 2  # row blocks per wave
    STEPS = _K // 32
    KSPLIT = _KSPLIT.get(m, 1)
    REMAP = m in _REMAP_M and GRID % _CUS == 0
    SKEW = m in _MFMA_SKEW_M and KSPLIT > 1
    ROW4 = m in _ROW4_M
    MIXED = m in _MIXED_M
    MIX4 = m in _MIX4_M
    assert KSPLIT == 1 or (A_FIRST and not (ROW4 or MIXED or MIX4))
    assert not ROW4 or (MB > _WARPS and MB % _WARPS != 0)
    assert not MIXED or _WARPS < MB <= 2 * _WARPS
    assert not MIX4 or MB == _WARPS
```

### 2. First kernel: workgroup to (batch element, column tile), with and without the remap

`q` is the CU's place in the round and `slot` the round, by the kernel's comment; `t` counts the tiles of one XCD
class, a batch element's 8 tiles being consecutive.

```python
if const_expr(REMAP):
    # A CU's workgroups take consecutive tiles t of its XCD; bi % _XCDS stays the XCD, so a batch keeps its L2.
    q = arith_d.remui(pid_i, i32(_CUS))
    slot = arith_d.divui(pid_i, i32(_CUS))
    xcd = arith_d.remui(q, i32(_XCDS))
    cu = arith_d.divui(q, i32(_XCDS))
    t = arith_d.addi(arith_d.muli(cu, i32(GRID // _CUS)), slot)
    bi_i = arith_d.addi(xcd, arith_d.andi(t, i32(~(_N_TILES - 1))))
    nt_i = arith_d.andi(t, i32(_N_TILES - 1))
    bi = fx.Index(arith.index_cast(T.index, bi_i))
    nt = fx.Index(arith.index_cast(T.index, nt_i))
else:
    bi = fx.Index(arith.index_cast(T.index, arith_d.remui(pid_i, i32(batch))))
    nt = fx.Index(arith.index_cast(T.index, arith_d.divui(pid_i, i32(batch))))
bi64 = fx.Int64(bi)
a_rsrc = _rsrc(A, bi64 * (m * _A_ROW_BYTES), m * _A_ROW_BYTES)
b_rsrc = _rsrc(B, bi64 * (_K * _N * 2), _K * _N * 2)
c_rsrc = _rsrc(C, bi64 * (m * _N * 2), m * _N * 2)
```

Not this, at another N: the two masks with a tile count other than 8. The map is then not a permutation of the
grid (§ Mechanism, Porting the first kernel). Tile order across XCDs: `../gemm/schedule_and_locality.md` §2.

### 3. First kernel: B's swizzle, B's fill and the K-split wait

`gt` is the 16 B chunk a thread fills in DMA round `ii`: K-row `gt // 8`, slot `gt % 8`. `dma` is the inline-asm
`s_mov_b32 m0` and `buffer_load_dwordx4 … lds`. `kwait(c)` waits until the first c + 1 of the `KSPLIT` groups of
B rounds are in.

```python
def _b_swz(row):
    # XOR on 16-byte slot bits 1-2 only, so each 32-byte (16-column) block stays whole for the transposed read.
    return (((row >> 1) & 1) << 1) | (((row >> 3) & 1) << 2)
```

```python
def issue_b():
    # B: LDS row r (k) holds the tile's 64 columns; physical 16 B slot p holds logical slot p ^ swz(r).
    b_lds = _gep(lds_ptr3(lds_i64), warp_offset)
    nt_bytes = nt * _B_ROW_BYTES
    for ii in range_constexpr(B_LOADS):
        gt = _THREADS * ii + tid
        row = gt // 8
        slot = (gt % 8) ^ _b_swz(row)
        goff = row * (_N * 2) + nt_bytes + slot * _DMA
        if const_expr(ii > 0):
            b_lds = _gep(b_lds, static_byte_offset=_THREADS * _DMA)
        dma(b_rsrc, b_lds, arith.index_cast(T.i32, fx.Index(goff)), _DMA_BITS)
```

```python
def kwait(c):
    # With A issued first, each wave's B DMAs are its youngest VMEM ops and B DMA ii holds k-step ii, so
    # vmcnt(left) retires A and the B chunks up to c; the barrier makes every wave's share visible.
    left = B_LOADS - (c + 1) * (B_LOADS // KSPLIT)
    llvm.InlineAsmOp(
        None,
        [],
        f"s_waitcnt vmcnt({left})\n\ts_barrier",
        "",
        has_side_effects=True,
    )
    if const_expr(KSPLIT > 1):
        rocdl.sched_barrier(0)

if const_expr(KSPLIT == 1):
    kwait(0)
```

Not this: a tile width or a thread count at which one DMA round is not one MFMA K step, with `kwait` unchanged
(§ Mechanism, Porting the first kernel). Waits around LDS DMA: `../gemm/datapath.md` §4, §5.

### 4. First kernel: the transposing read of B

`g` and `L` are the lane's 16-lane group and its place in it, and `r_lane = 8 * g + L // 4` the K-row its first
read addresses within a K step; `s` is the K step, `half` the 32-column half of the tile, `b` the 4-column piece,
`bcf` the variant in which half the lanes read the other piece.

```python
def b_frag(s, half, b, bcf=False):
    if const_expr(bcf):
        slot = (half * 4 + L % 4) ^ _b_swz(r_lane)
        off = r_lane * _B_ROW_BYTES + slot * 16 + 8 * (b ^ ((L // 2) % 2))
    else:
        colb = (half * 32 + (L % 4) * 8 + 4 * b) * 2
        slot = (colb // 16) ^ _b_swz(r_lane)
        off = r_lane * _B_ROW_BYTES + slot * 16 + colb % 16
    rd = _gep(lds_ptr3(lds_i64), fx.Int64(off))
    lo = rocdl.ds_read_tr16_b64(
        v4bf16, _gep(rd, static_byte_offset=(32 * s) * _B_ROW_BYTES)
    ).result
    hi = rocdl.ds_read_tr16_b64(
        v4bf16, _gep(rd, static_byte_offset=(32 * s + 4) * _B_ROW_BYTES)
    ).result
    lo = fx.Vector(lo, (4,), fx.BFloat16)
    hi = fx.Vector(hi, (4,), fx.BFloat16)
    return lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7])
```

Transposing reads: `../gemm/datapath.md` §9 and `../hardware/gfx950/memory_and_sync.md` §4.4.

### 5. First kernel: which wave owns what, per m

`wcr` is the wave index rotated by the CU slot for the m of `_ROT_M`. `paired(wr, wc, nrb)`, `rows4(w, nrb)` and
`mixed(w)` are the three layouts of § Mechanism; their bodies, and the stores `store_half` and `store_lines`, are
in the file.

```python
wcr = wid
if const_expr(m in _ROT_M):
    wcr = (wid + _WARPS - fx.Index(pid) // _CUS) % _WARPS
if const_expr(MIXED):
    for w in range_constexpr(_WARPS):
        if wid == w:
            mixed(w)
elif const_expr(MIX4):
    if wid < 2:
        rows4(wid * 2, 1, bcf=True)
    else:
        paired(1, wid - 2)
elif const_expr(ROW4):
    if wid < MB % _WARPS:
        rows4(wid, MB // _WARPS + 1)
    else:
        rows4(wid, MB // _WARPS)
elif const_expr(MB == 1):
    if wcr < 2:
        paired(0, wcr)
    elif const_expr(KSPLIT > 1):
        # Idle waves still take part in every chunk barrier.
        for c in range_constexpr(KSPLIT):
            kwait(c)
elif const_expr(MB % 2 == 1):
    if wcr < 2:
        paired(0, wcr)
    else:
        paired(1, wcr - 2, N_RB - 1)
else:
    paired(wid // 2, wid % 2)
```

### 6. Second kernel: the tiers and the rule that picks one

N 128 × K 512, `b` stored (N, K). A tier is (tile rows, tile columns, compute waves along rows, compute waves along
columns, `nt` on B, waves in the workgroup, LDS-read schedule).

```python
_N = 128
_K = 512
_C_STORE_SC1 = 16

_K_PANELS = 8
_WAIT_PANELS = (_K_PANELS // 2, _K_PANELS)
_SCHED_MFMA = 0x008
_SCHED_DS_READ = 0x100

# (TILE_M, TILE_N, BLOCK_M_WARPS, BLOCK_N_WARPS, B_NT, DMA waves, LDS-read schedule); waves past the compute
# waves only issue DMAs. Four waves sharing LDS read bandwidth "pipe" their reads instead of hoisting them.
_TINY = (16, 16, 1, 1, False, 2, "hoist")
_SMALL = (16, 32, 1, 2, False, 2, "hoist")
_LARGE = (32, 32, 2, 2, False, 4, "pipe")
_ROUND_WGS = 256


def _pick(batch, m):
    for tier in (_TINY, _SMALL):
        if batch * -(-m // tier[0]) * (_N // tier[1]) <= _ROUND_WGS:
            return tier
    return _LARGE
```

Grid size against the round of 256: `../gemm/small_m.md` §3, `../gemm/grid_pricing.md` §1.

### 7. Second kernel: K panels, the order of the DMA rounds and the two wait counts

`RB` is a row's bytes in one panel, `CH` its 16 B chunks, `rounds` one entry per DMA round with the first and the
last panel it touches, `WAIT_COUNT[p]` the rounds issued after the rounds of panels below p.

```python
assert WARP_K_STEPS % _K_PANELS == 0
K_STEPS_PER_STAGE = WARP_K_STEPS // _K_PANELS
RB = k * DTYPE_BYTES // _K_PANELS
CH = RB // DMA_BYTES
assert WMMA_M % CH == 0
rounds = []
for kind, rows, count in (
    (0, BLOCK_M, LDG_REG_A_COUNT),
    (1, BLOCK_N, LDG_REG_B_COUNT),
):
    stage_chunks = rows * CH
    for r in range(count):
        first = r * BLOCK_THREADS // stage_chunks
        last = ((r + 1) * BLOCK_THREADS - 1) // stage_chunks
        rounds.append((first, kind, r, last))
rounds.sort()
ROUND_ORDER = [(kind, r) for _, kind, r, _ in rounds]
for p_hi in _WAIT_PANELS:
    assert all(
        not (first < p_hi <= last) for first, _, _, last in rounds
    ), "a DMA round straddles a wait"
WAIT_COUNT = {
    p_hi: sum(1 for first, _, _, _ in rounds if first >= p_hi)
    for p_hi in _WAIT_PANELS
}
```

Counting a partial `vmcnt`: `../gemm/correctness.md` §4.

### 8. Second kernel: the swizzle, a DMA round and a fragment read

One pair of functions serves A and B: `rows` and `row_offset` are the tile's rows and its first row in the
tensor, `kk` the K step, `ldmatrix_k_vec_idx` the lane's 8 K-values within the step.

```python
def swz_key(row):
    # Chunk XOR key: spreads the rows of one fragment read over distinct bank slots.
    return (row // (WMMA_M // CH)) % CH

def dma_round(rsrc, lds_i64, rows, row_offset, r, bits):
    # Thread t moves chunk r*BLOCK_THREADS + t of the [panel][row][chunk] region: contiguous LDS.
    f = BLOCK_THREADS * r + tid
    st = f // (rows * CH)
    row_local_idx = f // CH % rows
    chunk = f % CH
    g_chunk = chunk ^ swz_key(row_local_idx)
    global_offset = (
        (row_offset + fx.Index(row_local_idx)) * (k * DTYPE_BYTES)
        + fx.Index(g_chunk * DMA_BYTES)
        + fx.Index(st * RB)
    )
    global_offset = arith.index_cast(T.i32, global_offset)
    lds_ptr = _gep(
        llvm.IntToPtrOp(
            ir.Type.parse("!llvm.ptr<3>"),
            fx.arith.unwrap(lds_i64 + fx.Int64(r * BLOCK_THREADS * DMA_BYTES)),
        ).result,
        warp_offset,
    )
    buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits)

def load_frag(region_ptr, rows, row, kk):
    stage = kk // K_STEPS_PER_STAGE
    kin = kk % K_STEPS_PER_STAGE * WMMA_K + ldmatrix_k_vec_idx
    q = kin * DTYPE_BYTES // DMA_BYTES
    byte_off = stage * rows * RB + row * RB + (q ^ swz_key(row)) * DMA_BYTES
    return fx.ptr_load(
        region_ptr + fx.Int64(byte_off // DTYPE_BYTES), result_type=bf16x8_ty
    )
```

## Result

Each kernel against the entry it replaces, per size; the ruler is in E1 and E2. On a clock that profiles the
queue (§ Counter-signals), a size whose kernel time equals the empty kernel's reading is at the clock's floor,
and its ratio understates what back-to-back calls gain.

N 512 × K 128, `b` stored (K, N), batch 96, against `torch.bmm` *(field, E1)*:

| m | 8 | 12 | 16 | 24 | 32 | 40 | 48 | 56 | 60 | 64 | 80 | 96 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `torch.bmm`, µs | 6.10 | 6.16 | 6.15 | 6.73 | 6.57 | 7.28 | 7.08 | 8.46 | 8.56 | 8.07 | 8.90 | 9.82 | 9.63 |
| Kernel, µs | 4.27 | 4.20 | 4.44 | 4.54 | 4.92 | 4.92 | 5.24 | 5.82 | 5.70 | 5.76 | 6.27 | 6.93 | 7.19 |
| `torch.bmm` / kernel | 1.43 | 1.46 | 1.39 | 1.48 | 1.34 | 1.48 | 1.35 | 1.45 | 1.50 | 1.40 | 1.42 | 1.41 | 1.34 |

N 128 × K 512, `b` stored (N, K), batch 12, against aiter's CK batched bf16 GEMM *(field, E2)*:

| m | 8 | 12 | 16 | 24 | 32 | 40 | 48 | 56 | 60 | 64 | 80 | 96 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aiter CK, µs | 4.86 | 4.89 | 4.93 | 5.09 | 5.14 | 5.20 | 5.26 | 5.32 | 5.33 | 9.59 | 9.71 | 9.77 | 9.81 |
| Kernel, µs | 4.33 | 4.33 | 4.33 | 4.34 | 4.35 | 4.35 | 4.35 | 4.35 | 4.34 | 4.35 | 4.35 | 4.36 | 4.36 |
| aiter CK / kernel | 1.12 | 1.13 | 1.14 | 1.18 | 1.18 | 1.20 | 1.21 | 1.22 | 1.23 | 2.21 | 2.23 | 2.24 | 2.25 |

The second kernel reads the same 4.33–4.36 µs at every m while its baseline doubles at m 64: on this clock it
sits at what one kernel costs (`../pitfalls/profiled_timer_floor.md`), and the ratios of the second table say
more about the baseline than about the kernel. No empty kernel was timed in these two runs. Every output of the
first kernel is bitwise equal to `torch.bmm`'s; the second kernel's differ from its baseline's by at most 0.25,
an SNR of 82 dB or more *(field, E1, E2)*. Back to back, aiter's
CK batched GEMM took 1.51, 4.05 and 3.67 times the time of a FlyDSL bmm of the second shape at m 8, 64 and 112
(`../pitfalls/profiled_timer_floor.md` E5).

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, N=1, paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, kernel and baseline in one process on one GPU] N 512 × K 128, `b` stored (K, N), batch 96, m 8 / 12 / 16 / 24 / 32 / 40 / 48 / 56 / 60 / 64 / 80 / 96 / 112, µs: `torch.bmm` 6.10 / 6.16 / 6.15 / 6.73 / 6.57 / 7.28 / 7.08 / 8.46 / 8.56 / 8.07 / 8.90 / 9.82 / 9.63; kernel 4.27 / 4.20 / 4.44 / 4.54 / 4.92 / 4.92 / 5.24 / 5.82 / 5.70 / 5.76 / 6.27 / 6.93 / 7.19; ratio 1.34–1.50; outputs bitwise equal to `torch.bmm`'s at every size (FlyDSL bf16 bmm against `torch.bmm`)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] N 128 × K 512, `b` stored (N, K), batch 12, m 8 / 12 / 16 / 24 / 32 / 40 / 48 / 56 / 60 / 64 / 80 / 96 / 112, µs: aiter's CK batched bf16 GEMM 4.86 / 4.89 / 4.93 / 5.09 / 5.14 / 5.20 / 5.26 / 5.32 / 5.33 / 9.59 / 9.71 / 9.77 / 9.81; kernel 4.33 / 4.33 / 4.33 / 4.34 / 4.35 / 4.35 / 4.35 / 4.35 / 4.34 / 4.35 / 4.35 / 4.36 / 4.36; ratio 1.12–1.23 at m 8–60, 2.21–2.25 at m 64–112; outputs within 0.25 of the baseline's, SNR 81.8 dB or more (FlyDSL bf16 bmm against aiter's CK batched GEMM)
