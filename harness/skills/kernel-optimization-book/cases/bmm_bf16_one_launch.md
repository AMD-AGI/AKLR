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

Two FlyDSL kernels, one independent GEMM per batch element `i`, each built for m 8, 12, 16, 24, 32, 40, 48, 56, 60,
64, 80, 96 and 112 ("m" is the rows of `a[i]`):

| File under `sources/bmm_bf16_one_launch/` | Kernel |
|---|---|
| `kernel_1.py`, "the first kernel" | FlyDSL, N 512 × K 128, `b` stored (batch, K, N), batch 96: `out[i] = a[i] @ b[i]`. Replaces `torch.bmm(a, b)` (SGLang, an MLA layer's absorbed weight products); aiter has no batched GEMM for this `b` layout |
| `kernel_2.py`, "the second kernel" | FlyDSL, N 128 × K 512, `b` stored (batch, N, K), batch 12: `out[i] = a[i] @ b[i].T`. Replaces aiter's CK batched bf16 GEMM (`aiter.ops.batched_gemm_op_bf16.batched_gemm_bf16_CK`) |

Both are one launch with no workspace. A FlyDSL bmm of the second shape is the kernel
[pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md) times to show a ruler's floor.

## Applies when

- `a` (batch, m, K) and `b` bf16, row-major, not preshuffled, used as the caller stores them; no bias; bf16 `out`
  (batch, m, N) in the caller's buffer. Bitwise repeatable: each output is accumulated in fp32 by one wave and rounded
  once. No atomics, no scratch.
- Many small multiplies: the batch supplies the workgroups (768 at N 512 × K 128, 96–240 at N 128 × K 512).
- The whole K of a workgroup's A and B tiles fits in LDS together, so every load is issued before the first MFMA: 20–44
  KiB a workgroup at K 128, 32–64 KiB at K 512 (the builders' arithmetic).
- m and batch are build constants: one build per (batch, m), cached by the entry point.

## Counter-signals

- **The kernel sits near the cost of its launch; stay in one launch.** Back to back in a CUDA graph a FlyDSL bmm of
  N 128 × K 512 at batch 12 ran 1.75, 1.89 and 2.12 µs at m 8, 64 and 112, an empty `zero_` 1.70 µs
  (`../pitfalls/profiled_timer_floor.md` E4, E5); N 512 × K 128 at batch 96 was not timed back to back. So a transposing or packing copy of `b`, a zeroing node or a fold
  in its own launch costs about as much as the kernel (a Triton split-K sum launch added 1.73–2.32 µs a call,
  `../patterns/launch_floor_small_m.md` E1): read `b` as the caller stores it. Keep kernel-argument preload
  (`amdgpu-kernarg-preload-count` 6; not timed on these two) and the workgroup decode to masks and divisions by
  constants (`../gemm/schedule_and_locality.md` §2).
- **On a profiled clock the margin reads smaller:** the kernel read the earlier tracer's floor, about 4 µs; 1.14× at
  m 8 on it against 1.51× back to back at N 128 × K 512 (`../pitfalls/profiled_timer_floor.md` E5). The ruler's timer,
  since it signals only the timed kernels, reads a one-workgroup empty kernel at about 2.2 µs, rising with the grid
  (the same page, E9). Time an empty kernel beside both arms, and time back to back. The second table of § Result,
  timed on the earlier tracer, is at its floor.
- **Whole K in LDS does not scale with K or the tile.** LDS a workgroup is K × 128 B + rows × K × 2 B (first) and
  (tile rows + tile columns) × K × 2 B (second): the first layout at K 512 passes 160 KiB above 96 rows, the second's
  32 × 32 tile needs 256 KiB at K 2048 (estimated). Count LDS against the workgroups a CU must hold
  (`../gemm/grid_pricing.md` §1); past it use a ring (`../gemm/small_m.md` §5). Wait counts (3 and 12 here) must stay
  within the 63 of `s_waitcnt vmcnt` (`../gemm/schedule_and_locality.md` §4). Neither builder checks either.
- **The first kernel's tables are keyed by exact m, set at batch 96 and N 512.** Another m takes each table's default
  silently; several rows switch off silently at another batch; the remap is wrong at another N (§ Mechanism, Porting
  the first kernel). No reason is recorded for any row: race them again.
- **The second kernel's tile rule is one round of 256 workgroups at batch 12.** Above batch 64 every m gets 32 × 32
  tiles; at N 512, batch 96 that is 1,536 workgroups or more, against the first kernel's 768 (estimated).
- **Only the 13 sizes, at one batch each, were built and checked.**

## Mechanism

Shared by both kernels:
- **One launch, a batch element's tile per workgroup**, no reduction across workgroups; the entry keeps one compiled
  launcher per (batch, m, device) (`../flydsl/gemm.md` § autotune §6).
- **A buffer descriptor per batch element** (`num_records` = one element's bytes): A rows past m read zero
  (`../gemm/datapath.md` §8, `../gemm/correctness.md` §6). The second kernel's element offset is 32-bit (asserts
  batch × the largest element under 2³¹ bytes).
- **Every byte of A and B goes to LDS before the first MFMA** by inline-asm `buffer_load_dwordx4 … offen sc0 lds`,
  16 B a lane, a wave writing 1 KiB of contiguous LDS per DMA; the XOR swizzle is applied to the global offset and
  only permutes 16 B chunks inside a row segment (`../gemm/datapath.md` §2, §5, §6). Waits are inline-asm
  `s_waitcnt vmcnt(n)` + `s_barrier`, no `lgkmcnt` term (`../gemm/datapath.md` §4).
- **`mfma_f32_16x16x32_bf16` with B as its first operand**, so a lane holds 4 consecutive columns of one row and C is
  stored from registers with no LDS shuffle (`../gemm/epilogue.md` §1).
- **Branches are per wave** (on the wave index; the second kernel through `readfirstlane`), since the MFMA and the
  transposing read ignore EXEC (`../hardware/gfx950/memory_and_sync.md` §4.4).

**The first kernel: N 512 × K 128, `b` stored (K, N)**, 4 waves (§ Code 1–5):
- **Grid.** batch × N / 64 = 768 workgroups; one owns a batch element, 64 output columns and all m rows (`MB` =
  ⌈m / 16⌉ blocks). The comments take workgroups equal mod 8 to share an XCD (`../gemm/schedule_and_locality.md` §2)
  and p, p + 256, p + 512 to share a CU (not measured in this book); the remap (§ Code 2) gives a CU's three
  workgroups consecutive tiles of one batch element.
- **B in LDS.** LDS row r = K-row r, 128 B; 4 DMA rounds, round ii = MFMA K step ii. Slot p of row r holds p ^ key(r),
  key from row bits 1 and 3, so each 32 B block stays whole for the transposing read. **A**: one round per 16-row
  block, slot p ^ (i mod 16). `sc0`, no `nt`: "B stays in L2 across back-to-back calls".
- **Reads.** B by two `ds_read_tr16_b64` per operand (`../hardware/gfx950/memory_and_sync.md` §4.4, Layout), one
  address and immediates for a lane's eight reads; A 16 B a lane. Two accumulators pack to 8 consecutive columns: one
  16 B store, `sc0 sc1`. `store_lines` feeds rows so lanes L and L ^ 1 swap one piece by DPP and each store writes
  eight whole 128 B rows; `bcf` avoids LDS bank conflicts (the comment).
- **Wave layouts** (§ Code 5): `paired` (column halves of alternating row blocks; at one block only two waves
  compute), `rows4` (whole rows of blocks w, w + 4), `mixed` (whole rows of block w, then halves from block 4).
- **Wait.** One `vmcnt(0)`, or a K-split wait: with A issued first, `vmcnt(left)` publishes A and the first K steps
  and each group's fragment reads issue as it lands; `sched_barrier(0)` fences reads in front of the MFMAs, "else LLVM
  waits on a read before nearly every MFMA".
- **Priority.** `s_setprio 2` after the DMAs; `paired` and `mixed` set 0 before their last stores ("the waves still
  computing win issue over those storing"); not explained by the ISA (`../hardware/gfx950/memory_and_sync.md` §5),
  a per-shape race elsewhere (`../gemm/mainloop.md` §2).

| Table | m in it | Effect | Tied to |
|---|---|---|---|
| `_A_FIRST_M` | 8–64 | A's DMAs are issued before B's; otherwise B's first | required by a K-split wait (asserted) |
| `_KSPLIT` | 8, 12, 16: 4; 24–48: 2 | the B rounds are waited in that many groups along K; otherwise one wait | A first and `paired` (asserted); must divide K / 32 (the build fails otherwise); needs one DMA round = one K step (not checked) |
| `_MFMA_SKEW_M` | 40, 48 | a group's MFMAs are issued after the next group's reads | ignored without a K split |
| `_REMAP_M` | 12, 16, 32, 56, 60, 64, 112 | a CU's workgroups take consecutive tiles | N / 64 = 8; off unless batch × N / 64 is a multiple of 256 |
| `_ROT_M` | 8, 12, 40 | which waves own which row blocks rotates with p / 256 | read only where `MB` is 1 or odd; no effect on a grid of 256 or fewer |
| `_SLOT_DELAY_M` | 8, 16, 80 | workgroup p runs p / 256 times `s_sleep 0` (no sleep, per the ISA) between its DMAs and its wait | no effect on a grid under 512 |
| `_A_TRIM_M` | 40 | A's DMA covers m rows, not the tile rounded up to 16; the last round is issued by the lanes below the count | changes nothing at a multiple of 16 |
| `_MIX4_M` | 60, 64 | waves 0–1 `rows4` on blocks 0 and 2, waves 2–3 `paired` on blocks 1 and 3 | `MB` = 4 (asserted) |
| `_MIXED_M`, `_ROW4_M` | 80, 96; 112 | `mixed`; `rows4` | 4 < `MB` ≤ 8; `MB` > 4 and not a multiple of 4 (asserted) |

**The second kernel: N 128 × K 512, `b` stored (N, K)** (§ Code 6–8):
- **Grid** (N / tile columns, ⌈m / tile rows⌉, batch), no XCD or CU logic; `_pick` takes the first tier with at most
  256 workgroups:

  | Tier | Tile | Waves: compute / all | LDS | m at batch 12 | Workgroups | LDS reads |
  |---|---|---|---|---|---|---|
  | `_TINY` | 16 × 16 | 1 / 2 | 32 KiB | 8–32 | 96 (m ≤ 16), 192 | `hoist` |
  | `_SMALL` | 16 × 32 | 2 / 2 | 48 KiB | 40–80 | 144, 192 (m 56–64), 240 (m 80) | `hoist` |
  | `_LARGE` | 32 × 32 | 4 / 4 | 64 KiB | 96, 112 | 144, 192 | `pipe` |

  A compute wave owns one 16 × 16 fragment; `_TINY`'s second wave only issues DMAs (halving a wave's rounds).
- **LDS** `[panel][row][chunk]`, 8 K panels of 64; chunk c holds c ^ ((row / 2) mod 8), which "spreads the rows of one
  fragment read over distinct bank slots" (`../gemm/datapath.md` §3). A and B share one fill and one read function.
- **Two waits.** DMA rounds are sorted by first panel; wait for panels 0–3 (`vmcnt` 8, 12, 8 by tier), multiply K steps
  0–7 while 4–7 land, then `vmcnt(0)` and steps 8–15.
- **LDS-read schedule.** `hoist`: a group's 16 reads before its 8 MFMAs. `pipe` (four compute waves): reads interleaved
  by `sched_group_barrier` (`../gemm/schedule_and_locality.md` §3).
- **Store.** 8 B a lane per fragment, `sc1`; C cache bits are a per-m race (`../gemm/epilogue.md` §5).

**How the two differ.** `b`'s storage decides the B path: stored (N, K) it is already in MFMA operand order (one LDS
layout, 16 B reads); stored (K, N) it needs the transposing read at 8 B (`../gemm/datapath.md` §9) and a swizzle that
moves only whole 32 B blocks. K decides the wait (K 128: 4 steps = B's 4 rounds, waited in 1, 2 or 4 groups; K 512: 8
panels, two halves). N and batch decide the grid: N 128 at batch 12 fits one round with rows split across workgroups;
N 512 at batch 96 is 768 workgroups, three to a CU, hence the p / 256 tables and per-m wave layouts.

**Porting the first kernel** (`b` stored (K, N)). Re-derive, then print what each m runs before timing
([gemm/workflow](../gemm/workflow.md), Step 0):
- **N.** Grid batch × (N // 64), stores use `_N`; an N not a multiple of 64 leaves columns unwritten (not asserted).
- **The remap is written for N / 64 = 8.** `t & ~(_N_TILES - 1)` and `t & (_N_TILES - 1)` stand for the division and
  remainder by 8; at 2, 4, 12 and 16 tiles (run on the CPU) the map is no permutation. Write the division and the
  remainder and check the map is a permutation of the grid (`../gemm/schedule_and_locality.md` §2, Mechanics), or
  empty `_REMAP_M`. It runs only when batch × N / 64 is a multiple of 256.
- **K.** `issue_a` writes the 16 slots of an A row as the literal 16 (= K × 2 / 16; the key needs K ≥ 128); K a
  multiple of 32, `_KSPLIT` values divide K / 32. None checked.
- **Tile width or thread count.** `kwait` assumes 256 threads × 16 B = 32 K-rows of a 64-column tile = one K step;
  keep that or rewrite `kwait` (no assert).
- **m.** For a new m compute `MB`, start from the delivered m with the same `MB`, then race `_A_FIRST_M`, `_KSPLIT`
  with and without skew, the allowed layout, and the remap.
- **Batch.** Rotation and slot delay do nothing on a grid of one round or less.

**Porting the second kernel.** Set `_N`, `_K`, and `_K_PANELS` so K / `_K_PANELS` is 32, 64 or 128 (asserted); the
swizzle key and wait counts follow. Tiers must give whole DMA rounds with none across the middle wait and N a multiple
of the tile columns (asserted; LDS and wait counts are not). Recompute where `_pick` changes tier at your batch and N,
and add a wider tier where 32 × 32 passes a round. The entry rejects `trans_b` false and a bias.

## Code

The delivered files with the kernel function and one error message renamed. `tid` the thread, `wid` its wave, `pid`
the workgroup.

### 1. First kernel: the constants, the per-m tables and the plan `_build` makes of them

`kernel_1.py`: constants from line 19, the tables from line 34 (§ Mechanism), `_build` at line 92. `REMAP` and `SKEW`
switch off without a message:

```python
    REMAP = m in _REMAP_M and GRID % _CUS == 0
    SKEW = m in _MFMA_SKEW_M and KSPLIT > 1
```

### 2. First kernel: workgroup to (batch element, column tile), with and without the remap

`kernel_1.py`, line 128. The two masks are valid only at 8 tiles (§ Mechanism, Porting the first kernel).

```python
            t = arith_d.addi(arith_d.muli(cu, i32(GRID // _CUS)), slot)
            bi_i = arith_d.addi(xcd, arith_d.andi(t, i32(~(_N_TILES - 1))))
            nt_i = arith_d.andi(t, i32(_N_TILES - 1))
```

### 3. First kernel: B's swizzle, B's fill and the K-split wait

`kernel_1.py`: `_b_swz` line 71, `issue_b` line 180, `kwait` line 231 (`../gemm/datapath.md` §4, §5).

```python
def _b_swz(row):
    # XOR on 16-byte slot bits 1-2 only, so each 32-byte (16-column) block stays whole for the transposed read.
    return (((row >> 1) & 1) << 1) | (((row >> 3) & 1) << 2)
```

```python
            left = B_LOADS - (c + 1) * (B_LOADS // KSPLIT)
```

### 4. First kernel: the transposing read of B

`kernel_1.py`, `b_frag`, line 253 (`../gemm/datapath.md` §9).

```python
            lo = rocdl.ds_read_tr16_b64(
                v4bf16, _gep(rd, static_byte_offset=(32 * s) * _B_ROW_BYTES)
            ).result
```

### 5. First kernel: which wave owns what, per m

`kernel_1.py`, from line 434: the dispatch to `paired`, `rows4` and `mixed`; idle waves still join every K-split wait.

```python
            elif const_expr(KSPLIT > 1):
                # Idle waves still take part in every chunk barrier.
                for c in range_constexpr(KSPLIT):
                    kwait(c)
```

### 6. Second kernel: the tiers and the rule that picks one

`kernel_2.py`, tiers from line 29, `_pick` line 35 (`../gemm/small_m.md` §3, `../gemm/grid_pricing.md` §1).

```python
def _pick(batch, m):
    for tier in (_TINY, _SMALL):
        if batch * -(-m // tier[0]) * (_N // tier[1]) <= _ROUND_WGS:
            return tier
    return _LARGE
```

### 7. Second kernel: K panels, the order of the DMA rounds and the two wait counts

`kernel_2.py`, from line 127 (`../gemm/correctness.md` §4).

```python
    WAIT_COUNT = {
        p_hi: sum(1 for first, _, _, _ in rounds if first >= p_hi)
        for p_hi in _WAIT_PANELS
    }
```

### 8. Second kernel: the swizzle, a DMA round and a fragment read

`kernel_2.py`: `swz_key` line 213, `dma_round` line 217, `load_frag` line 239.

```python
        def swz_key(row):
            # Chunk XOR key: spreads the rows of one fragment read over distinct bank slots.
            return (row // (WMMA_M // CH)) % CH
```

## Result

Per size against the entry each kernel replaces; ruler in E1 and E2.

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

The second kernel reads 4.33–4.36 µs at every m (the earlier tracer's floor of about 4 µs, `../pitfalls/profiled_timer_floor.md`;
no empty kernel was timed in these runs; the ruler's timer since it signals only the timed kernels no longer holds a kernel
there), so these ratios say more about the baseline; back to back aiter's CK took 1.51, 4.05 and 3.67 times a FlyDSL bmm of this shape
at m 8, 64 and 112 (the same page, E5). The first kernel's outputs are bitwise equal to `torch.bmm`'s; the second's
differ from its baseline's by at most 0.25, SNR 82 dB or more *(field, E1, E2)*. Stored with the kernels, one later
run each: `kernel_1.py` 1.303–1.534 and `kernel_2.py` 1.104–2.24 at 13 sizes each, none under 1.05 *(field, E3)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, N=1, paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, kernel and baseline in one process on one GPU] N 512 × K 128, `b` stored (K, N), batch 96, m 8 / 12 / 16 / 24 / 32 / 40 / 48 / 56 / 60 / 64 / 80 / 96 / 112, µs: `torch.bmm` 6.10 / 6.16 / 6.15 / 6.73 / 6.57 / 7.28 / 7.08 / 8.46 / 8.56 / 8.07 / 8.90 / 9.82 / 9.63; kernel 4.27 / 4.20 / 4.44 / 4.54 / 4.92 / 4.92 / 5.24 / 5.82 / 5.70 / 5.76 / 6.27 / 6.93 / 7.19; ratio 1.34–1.50; outputs bitwise equal to `torch.bmm`'s at every size (FlyDSL bf16 bmm against `torch.bmm`)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] N 128 × K 512, `b` stored (N, K), batch 12, m 8 / 12 / 16 / 24 / 32 / 40 / 48 / 56 / 60 / 64 / 80 / 96 / 112, µs: aiter's CK batched bf16 GEMM 4.86 / 4.89 / 4.93 / 5.09 / 5.14 / 5.20 / 5.26 / 5.32 / 5.33 / 9.59 / 9.71 / 9.77 / 9.81; kernel 4.33 / 4.33 / 4.33 / 4.34 / 4.35 / 4.35 / 4.35 / 4.35 / 4.34 / 4.35 / 4.35 / 4.36 / 4.36; ratio 1.12–1.23 at m 8–60, 2.21–2.25 at m 64–112; outputs within 0.25 of the baseline's, SNR 81.8 dB or more (FlyDSL bf16 bmm against aiter's CK batched GEMM)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 2 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 8: 1.372 (4.37); 12: 1.413 (4.38); 16: 1.372 (4.5); 24: 1.454 (4.65); 32: 1.354 (4.91); 40: 1.452 (5.02); 48: 1.361 (5.24); 56: 1.506 (5.65); 60: 1.534 (5.58); 64: 1.416 (5.69); 80: 1.378 (6.45); 96: 1.346 (7.29); 112: 1.303 (7.42); `kernel_2.py`, m: speedup (µs): 8: 1.104 (4.43); 12: 1.107 (4.46); 16: 1.114 (4.45); 24: 1.152 (4.44); 32: 1.159 (4.42); 40: 1.179 (4.43); 48: 1.186 (4.42); 56: 1.197 (4.44); 60: 1.196 (4.45); 64: 2.158 (4.44); 80: 2.24 (4.42); 96: 2.199 (4.45); 112: 2.209 (4.45); the accuracy check stored with every size reads passed
