---
title: "bf16 GEMM, N 256–2048 × K 4096, and later kernels built from the same designs for other N, K and m — K split over waves or workgroups, folded in a fixed order"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-256", "M 512-4096"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size, one-sided lower bound over 16 rounds of CUDA-graph replays", value: "1.360–1.508; all 5 sizes at or above 1.03", gpu: MI355X, workload: "N 64 × K 4096, measured on the build before the current one, which differs only in passing the stream of the input's device; m 256, 512, 1024, 2048, 4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size, one-sided lower bound over 16 rounds of CUDA-graph replays", value: "1.433–1.886; all 8 sizes at or above 1.03", gpu: MI355X, workload: "N 2048 × K 2048, m 1, 2, 4, 8, 16, 32, 64, 128", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.069, 1.134, 1.054 at m 1, 2, 256; 0.526–0.973, each under 1.0, at the other ten sizes; kernel time 4.49–39.6 µs", gpu: MI355X, workload: "N 1024 × K 4096, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-12"}
---

# bf16 GEMM at N 256–2048 × K 4096, and kernels built from the same designs: split K, fold in a fixed order

`out = a @ b.T`, `a` (m, k) and `b` (n, k) bf16 row-major, not preshuffled, no bias, bf16 `out`; "m" is M. Bitwise:
every reduction run at a size where they beat aiter is in a fixed order, so two runs give the same bytes. Baseline: aiter's tuned bf16 GEMM (this page
measured against aiter `dbd8bf5`, the stored values E68, E69 do not say which; a task runs aiter 0.1.30, whose tables name FlyDSL kernels at many GEMM shapes, so
time the baseline at your shape). The first sections cover four DeepSeek-V4 kernels, K 4096 with N 256, 512, 1024,
2048, each built for m = 1, 2, 4, …, 4096; the later sections add kernels from the same designs for other shapes.

| File under `sources/bf16_k4096_splitk_hgemm/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | N 2048 × K 4096, m 1–4096. m 1–8: 8×8 tile, K over 8 waves. m 16, 32: K over 4 waves, private 6-slot LDS ring each. m 64–256: K split 4 ways across workgroups, fp32 workspace, last arriver folds in index order. m 512–4096: no split across workgroups | 1,429 |
| `kernel_2.py` | N 64 × K 4096, m 256–4096. m 256–2048: K over 8 or 4 waves, private rings, wave 0 folds in wave order. m 4096: K split 4 ways across workgroups, launch-tagged counter, last arriver folds | 482 |
| `kernel_3.py` | N 512 × K 4096, m 1–64: both operands straight into registers, K over two waves, packed MFMA operands, 256 workgroups | 396 |
| `kernel_4.py` | N 2048 × K 2048, m 1–128 (also delivered for m 6, 12, 18, 24, 30): K over 4 waves, whole K quarter in LDS at m ≤ 8, private ring per wave from m 9 | 470 |
| `kernel_5.py` | N 1024 × K 4096, m 1–4096; weak at ten sizes (§ Counter-signals). m 1, 2: one column per wave, no MFMA. m 8–256: K over 8 or 4 waves, 4-slot rings. m 4, 512–2048: a pack launch rewrites `b` every call, then the K split. m 4096: no K split | 1,820 |

Not carried: N 256 × K 4096, the N 512 × K 4096 kernel for m 1–4096, N 128 × K 6144, N 256 × K 6144, N 64 × K 7168.
At N 512 × K 4096, m 256–2048, run `kernel_3.py` of [bf16_narrow_n_k7168_m_bands](bf16_narrow_n_k7168_m_bands.md) unchanged
(§ Unverified records there).

## Applies when

- K = 4096 with N = 256, 512, 1024 or 2048 (2–16 MiB of weight), or the shapes of the later sections.
- Sizes at 1.03 or more in the latest of three runs: N 2048 m 1–256; N 1024 m 1, 2, 64–256; N 256 m 4–4096;
  N 512 m 128–512 and 2048 (m 4096 at 1.004) *(field, E64)*.

## Counter-signals

**N 1024 × K 4096 (`kernel_5.py`), ten of thirteen sizes not served; repacking the weight on every call does not
pay.** Stored values, one run *(field, E69)*; baseline µs estimated as stored speedup × stored kernel time.

| m | Stored speedup (kernel µs) | Baseline µs, est. | What the kernel runs | Try first, not timed |
|---|---|---|---|---|
| 4 | 0.526 (9.69) | 5.10 | Two launches: a pack copies the whole 8 MiB `b` into MFMA lane order (2,048 workgroups), then 64 workgroups of 16×16 tiles, K over 4 waves. Slower than m 8 (5.83). The docstring describes a cached relayout; the code repacks on every call (`../pitfalls/state_kept_across_calls.md`) | The file's own m 4 row of the m 8–256 path on `b` as stored, one launch (the packed table is tested first, so no size reaches it). The fp8 kernel of this N × K runs this tile, split and grid without a pack in 4.4 µs (`a8w8_small_n_large_k.md` E6); `kernel_3.py` stores 4.59 µs at N 512 |
| 8, 16, 32, 64, 128 | 0.872 (5.83), 0.788 (6.69), 0.911 (6.59), 0.882 (6.53), 0.973 (8.17) | 5.08, 5.27, 6.00, 5.76, 7.95 | One launch, in-workgroup K split, 4-slot ring per wave, 16×16 tiles (16×32 at m 128) on 64–256 workgroups; 6.53–6.69 µs from m 16 to 64 while the grid grows fourfold | At m 8–32 a grid of 256 workgroups: 64 took 38% longer than 256 on another such kernel (N 1024, K 7168, m 16; `../gemm/small_m.md` §3); this builder needs tiles of 16+ columns. `kernel_3.py`'s design stores 4.51–4.94 µs at m 8–64 at N 512 (its N is a literal; at N 1024 its tiles give 512 workgroups unless their columns double). `kernel_1.py` stores 5.28 µs at m 8 at N 2048 but 0.879–0.968 at m 16–64 |
| 512, 1024, 2048 | 0.82 (18.1), 0.86 (21.9), 0.926 (29.8) | 14.8, 18.8, 27.6 | The pack, then 256 workgroups of 32×64 / 64×64 / 128×64 tiles, K over 4 waves | The file's own m 4096-path rows at these m (no pack, one launch; a comment gives 10.1 µs at m 512), unreachable for the same reason; reading the weight as stored: `../patterns/delivered_kernel_under_bar.md` § Candidate techniques. The fp8 kernel stores 8.64 µs at m 512 on this tile (`a8w8_small_n_large_k.md` E6). `kernel_1.py` stores 0.931–1.012 at N 2048: no better text |
| 4096 | 0.957 (39.6) | 37.9 | One launch, no K split, 128×128 tiles, 8 waves on one shared 4-slot ring | 4.3% under 1.0; rule out first: `../patterns/delivered_kernel_under_bar.md` § Rule out first; loop designs to race: `../gemm/mainloop.md` §1. `kernel_1.py` stores 0.859 at N 2048 |

- **N 512 m ≤ 64 (0.793–0.941) *(field, E4)* and N 1024 m 8–32 (0.907–0.980) *(field, E2)*: K split only inside the
  workgroup on 32–128 workgroups stays below aiter; two kernels, not a rule.** N 256 at m 4–64 on 64 workgroups with
  K split 8 or 4 across workgroups read 1.036–1.130 in the same run *(field, E3)*. For N 512 m 1–64 use `kernel_3.py`
  (§ N 512 at m 1–64).
- **m ≥ 512: N 2048 (0.858–1.026) *(field, E1)* and N 1024 (0.819–0.973) *(field, E2)* below 1.03.** These runs do
  not isolate the K split (N 256 m 512–4096 and N 512 m 512, 2048, 4096 were at 1.03+ in that run *(field, E3, E4)*): compare
  split and unsplit versions of one pipeline before blaming or crediting the split. N 512 ported to narrower N:
  `../gemm/mainloop.md` §11.
- **Arrival counters kept across calls** (N 2048 zeroes them once per shape; N 256 allocates them on the first
  call); the reducing block resets each. For a new kernel, zero counters on every call (`../gemm/small_m.md` §4).
  N 2048's partials use system scope (`sc0 sc1`); §4 there found agent scope enough across XCDs on other kernels; not raced here.
- **Code no measured size runs** (not measured): N 512's cross-workgroup split-K with a reduce kernel; N 1024's
  register path with a last-arriver split at m ≤ 32 and its unreachable table rows; N 256's bf16-atomic split-K.

## Mechanism

Shared by the four kernels:

- **`mfma_f32_16x16x32_bf16` into fp32** (`../gemm/mainloop.md` §5); N 1024 at m 1, 2 runs none (`v_dot2_f32_bf16`,
  a `ds_bpermute` butterfly).
- **Operands into LDS by buffer→LDS DMA** in XOR-swizzled 16 B chunks (`../gemm/datapath.md` §2, §5); not N 1024 at m 1,
  2, nor its packed copy of `b`, which go straight into registers.
- **K split for parallelism at small M, fp32 partials summed in a fixed order, one bf16 rounding**
  (`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4, §5, `../gemm/correctness.md` §8). N 2048 ports aiter's
  split-K HGEMM but replaces its arrival-order bf16 atomic adds into C with an fp32 workspace and a last-arriver
  fold; the slice holding ticket 3 adds slices 0–3 in index order, rounds once, resets the counter:

  ```python
  for f in range_constexpr(C_FRAGS_LEN):
      acc = parts[f * SPLIT_K]
      for sk in range_constexpr(1, SPLIT_K):  # slices 0, 1, 2, 3 in index order, whichever arrived last
          acc = std_arith.AddFOp(_unwrap(acc), _unwrap(parts[f * SPLIT_K + sk])).result
  ```

- **64, 256 or 512 workgroups at every size at 1.03+** (N 256 m 128 runs 128; `../gemm/grid_pricing.md` §1,
  `../gemm/small_m.md` §3), a per-m configuration table compiled on first call in an `lru_cache`.

Per kernel, at its sizes at 1.03+:

| | N 2048 × K 4096 | N 1024 × K 4096 | N 256 × K 4096 | N 512 × K 4096 |
|---|---|---|---|---|
| Path, tile, waves | m 1–8: 8×8 tile, 8 waves. m 16, 32: 16×8 / 16×16, 4 waves, 6-slot ring per wave. m 64–256: split-K port, 32×32 / 32×64 / 64×64, 4 waves | m 1, 2: one column per wave, 4 waves, `b` vector feeding both rows at m 2. m 64–256: 16×16 / 16×32 / 32×32, 4 waves | m 4–64: 16×32, 1 wave (m ≤ 16), or 32×32, 2 waves. m 128–1024: 32×32, 2 waves. m 2048, 4096: 32×64 / 64×64, 2 along N × 2 along K | m 128–512: 16×16 / 16×32 / 32×32, 4 waves along K, 4-stage ring per wave. m 2048, 4096: 64×64 / 128×64, ping-pong |
| K split and fold | m ≤ 32 in the workgroup, LDS in slice order; m 64–256 split 4 across workgroups, agent-scope ticket, last arriver folds | m 64–256: a contiguous K quarter per wave, no `s_barrier` in the loop, fold in fixed order | split 8 (m ≤ 32) or 4 (m 64–512) across workgroups, `sc1` stores, last arriver folds in index order; m ≥ 2048 two K waves via LDS | m 128–512: wave 0 folds the 4 partials in wave order; m 2048, 4096 none |
| Workgroups | 256 (m ≤ 32), 512 (m 64–256) | 256 | 64 (m 4–64), 128 (m 128), 256 (m 256, 1024–4096), 512 (m 512) | 256 |
| Tile order (`../gemm/schedule_and_locality.md` §2, `../gemm/small_m.md` §6) | m 32: pairs sharing a `b` tile on one XCD; else linear | linear | m ≥ 512: each XCD a contiguous eighth of M tiles | m 128–512: each XCD a box of 8 × 4 tiles |

**Porting** (read from the source): `kernel_1.py`, `kernel_2.py`, `kernel_4.py`, `kernel_5.py` build for the call's
m, N, K; `kernel_4.py` runs only where `n == 2048 and k == 2048` (else `torch.matmul`), `kernel_5.py`'s m 1, 2 and
packed paths only where `n == 1024 and k == 4096`; `kernel_3.py` has N and K as literals (`N_DIM`, `K_DIM`), not
compared with the call's. Plans per m: `_select_config` (`kernel_1.py`, `kernel_4.py`), `_CONFIGS` + `_FOLD`
(`kernel_2.py`), `_PTABLE` (`kernel_3.py`), three exact-m tables then thresholds (`kernel_5.py`). Not asserted: K a
multiple of waves × BK in `kernel_2.py` and of BK at `kernel_5.py` m 4096 (a remainder of K is dropped); at m ≤ 8 in
`kernel_1.py` and `kernel_4.py`, a workgroup's LDS (128 KiB at K 4096 on 8 waves, 64 KiB at K 2048 on 4; estimated).
A port to a neighbouring N or K re-derives those LDS sums, the literals, the gates, and each row's grid against one
round of 256 workgroups (`../gemm/grid_pricing.md` §1).

## Code

### 1. The plan per m of the N 2048 × K 4096 kernel

`kernel_1.py`, `_select_config`. `("skw", W, TM, TN, R)`: K over `W` waves on a `TM`×`TN` tile, `R` ring slots; other
rows are `(TILE_M, TILE_N, TILE_K, STAGES, SPLIT_K, BM_WARPS, BN_WARPS, B_TO_LDS[, …])`. The rows from m 512 are the
ones below 1.03.

```python
    if m <= 8:
        return ("skw", 8)
    # ...
    if m <= 16:
        return ("skw", 4, 16, 8, 6)
    if m <= 32:
        return ("skw", 4, 16, 16, 6)
```

### 2. K over the waves of one workgroup: a private ring per wave, and the fold in wave order (N 2048 × K 2048, m 16–128)

`kernel_4.py`, `_compile_skw_av`: each wave waits on its own `vmcnt` and refills a slot once its reads of it retire;
the one barrier is before the fold, where wave `f % W` adds fragment `f` over the waves in order
(`../gemm/small_m.md` §5, `../gemm/datapath.md` §4, §5). `kernel_1.py` m 16, 32 is the same design with 6 slots.

```python
for jj in range_constexpr(J):
    _wait_vmcnt(DL * (min(J, jj + R) - jj - 1))
    rocdl.sched_barrier(0)
    sl_off = (jj % R) * LB
    # ... (bfs, afs: the 16 B fragment reads of this line's B and A from slot jj % R)
    if const_expr(jj + R < J):
        # This line's ds_reads must land before the DMA reuses its slot.
        issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
```

### 3. The plan per m of the N 64 × K 4096 kernel, its K walk and the bucket rule

`kernel_2.py`, `_CONFIGS` and `_launcher`: the table, and the K tile each workgroup starts at.
`k_tiles = K // KW // BK` is a floor and nothing asserts K a multiple of `KW * BK`. Per-column worth at these shapes:
`../gemm/mainloop.md` §11.

```python
_CONFIGS = {
    256: (8, 8, 128, 8, 3, 5),
    512: (16, 8, 128, 8, 2, 5),
    1024: (16, 16, 128, 8, 2, 5),
    2048: (32, 16, 64, 4, 4, 11),
}
_FOLD = (64, 64, 4, 6)  # (BM, BK, S, STAGES) of the split-K fold kernel
```

### 4. The plan per m of the N 512 × K 4096 kernel for m 1–64, and its workgroup decode

`kernel_3.py`, `_PTABLE` (m → TM, M-blocks, TN, waves, R): each MFMA operand holds R real rows × 16 / R K slices; the
M-blocks of one B tile get workgroup ids 8 apart (`../gemm/small_m.md` §3, `../gemm/schedule_and_locality.md` §2).

```python
_PTABLE = {
    1: (1, 1, 2, 2, 1),
    2: (2, 1, 2, 2, 2),
    4: (4, 1, 2, 2, 2),
    8: (4, 2, 4, 2, 4),
    16: (8, 2, 4, 2, 4),
    32: (8, 4, 8, 2, 4),
    64: (16, 4, 8, 2, 4),
}
```

## Result

Lower bound of the CUDA-graph time ratio aiter / kernel, one run; bold: 1.03+. FlyDSL 0.3.2 pinned over an image that
ships 0.3.4.1 (`../pitfalls/measured_a_different_build.md`).

| Kernel | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N 2048 *(field, E1)* | **1.394** | **1.395** | **1.400** | **1.373** | **1.278** | **1.197** | **1.205** | **1.151** | **1.076** | 1.026 | 1.002 | 0.988 | 0.858 |
| N 1024 *(field, E2)* | **1.288** | **1.290** | 0.584 | 0.980 | 0.907 | 0.973 | **1.163** | **1.190** | **1.208** | 0.819 | 0.884 | 0.973 | 0.944 |
| N 256 *(field, E3)* | 1.000 | 1.002 | **1.101** | **1.081** | **1.130** | **1.071** | **1.036** | 0.992 | **1.109** | **1.207** | **1.153** | **1.172** | **1.057** |
| N 512 *(field, E4)* | 0.925 | 0.898 | 0.877 | 0.850 | 0.793 | 0.851 | 0.941 | **1.187** | **1.194** | **1.237** | 1.025 | **1.116** | **1.059** |

29 of 52 sizes at 1.03+ in that run and 29 in the latest, not the same (N 256 also at m 128, N 512 not at m 4096)
*(field, E64)*.

## N 64–256 at m 256–4096: N 512 × K 4096's K split over waves, ported

N 512's m 128–512 path (K over the waves of one workgroup, private LDS ring per wave) ported to N 64 × K 4096
(m 256–4096), N 128 × K 6144 (m 256–2048) and N 256 × K 6144 (m 256–1024); narrow N at small m is on
[bf16_glm52_narrow_n.md](bf16_glm52_narrow_n.md), N 2048 × K 2048 at m 256–4096 on
[bf16_large_m_whole_k_tiles.md](bf16_large_m_whole_k_tiles.md). Except at N 64 m 4096 (waves split the tile on one shared
ring), each wave streams its K part through its own ring, waits only on its own counters, no `s_barrier` in the K loop; after one barrier the fp32 partials meet in LDS in a
fixed order; one bf16 rounding; 256 workgroups at every size (`../gemm/grid_pricing.md` §1).

| | N 64 × K 4096 | N 128 × K 6144 | N 256 × K 6144 |
|---|---|---|---|
| Tile, K waves, BK, slots | m 256: 8×8, 8 waves, BK 128, 3; m 512: 16×8, m 1024: 16×16, 8 waves, BK 128, 2; m 2048: 32×16, 4 waves, BK 64, 4; m 4096: 64×64, 2 × 2 waves over the tile, BK 64, six shared slots | m 256: 8×16, 8 waves, 2; m 512: 16×16, 8 waves, 2; m 1024: 32×16, 4 waves, 3; m 2048: 32×32, 3 waves, 3; BK 128 | 4 waves, 2 slots; m 256: 16×16, BK 128; m 512: 32×32, BK 128; m 1024: 64×64, BK 64 |
| K walk | start tile (x + R·y) mod tiles, R 5 (11 at m 2048) | start rotated by tile; odd column tiles walk K backwards at m 512, 2048 | wave w takes BK tiles w, w + 4, …; start per XCD |
| Fold in the workgroup | wave 0 in wave order; m 4096 none | pairwise tree at m 256–1024, wave order at m 2048 | every thread over the four waves in order; m 1024 needs a barrier first (the tile overruns the wave's ring) |
| Across workgroups | m 4096, split 4 | none | m 512 split 2, m 1024 split 4 |

**The folds across workgroups** keep fp32 partial planes and arrival words in a `torch.empty` workspace allocated by
each call; no workgroup waits for another. N 64 m 4096: each tile's 64-bit counter word carries a 56-bit launch tag
(hash of dispatch id and queue pointer) above an 8-bit count; a stale word is compare-and-swapped to `tag << 8`, and
the split that gets back `tag << 8 | 3` adds the four planes in split order. N 256 m 512 / 1024: a 59-bit tag
(dispatch id · H1 + queue address · H2, odd H1, H2) exchanged into each wave's word; the last arrival adds in split
order.

```python
  tag = _std_arith.AndIOp(
      _std_arith.AddIOp(did, _std_arith.MulIOp(qpi, _i64c(_TAG_MUL)).result).result, _i64c(_TAG_MASK)
  ).result
  tag_word = _std_arith.ShLIOp(tag, _i64c(_COUNT_BITS)).result
```

Counter-signals:
- **These folds read scratch the call has not written.** The output is right only while no leftover word carries
  this launch's tag. Every size of the three kernels, under CU-limited streams, concurrent calls, graph replays with
  rotated inputs and two streams at once, gave the output of the call alone *(field, E63)*; not checked: a full
  model's decode graph, dispatch-id wraparound, a garbage word equal to the tag.
- **Do not use the bare dispatch id as the tag**: each queue counts its own from small integers, so a first arriver
  can fold before its partner wrote. The queue-address hash makes that improbable, not impossible (a tag below 2^32
  about 2^-27, estimated). No cost of the hash resolved: bare-id tag 1.394, 1.625, 1.460, intervals overlapping
  *(field, E62)*.
- **Not covered:** N 128 m 4096, N 256 m 2048–4096: the other K 6144 kernel
  ([bf16_glm52_narrow_n.md](bf16_glm52_narrow_n.md)).

Result: N 64 1.360–1.508 *(field, E60)*, N 128 1.207–1.308 *(field, E61)*, N 256 1.379–1.627 *(field, E62)*, each
on the build before the current one (N 256 without the m 1024 barrier), highest at m 512, every size accurate; a
separate run, its ruler not recorded, read 1.211–1.624 *(field, E65)*.

**N 64 × K 7168 at m 256–2048** is `kernel_2.py` with a table by exact (m, N, K) (else `torch.matmul`): m 256 on 8×8
(BK 64, 4 slots), m 512 on 16×8 (BK 128, 2 slots), m 1024, 2048 on the m 4096 fold, split 8. Stored: 1.124, 0.994,
1.08, 1.049 at m 256, 512, 1024, 2048 (5.17–10.2 µs) *(field, E68)*: **m 512 (6.56 µs) under 1, m 2048 under 1.05**,
estimated baseline 6.52 and 10.7 µs. At K 4096 `kernel_2.py` stores 1.154 on the same m 512 row and 0.958 on its
m 2048 row *(field, E69)*: no better stored row at m 2048; at m 512 try BK 64 with 4 slots as at m 256, not timed
(`../gemm/mainloop.md` §11).

## N 512 at m 1–64: both operands in registers, K split over two waves

`kernel_3.py`, for m 1–64 where the first N 512 kernel stays below aiter; other m go to `torch.matmul`.

- **One round of small tiles:** 256 workgroups of two waves at every size (2-, 4-, 8-column tiles; 1, 2, 4
  M-blocks, ids 8 apart so they share an XCD).
- **Packed MFMA operands:** each 16-row operand holds R real rows × S = 16 / R K slices, no padding loaded; only
  entries (i, j) with i mod S = j mod S of the result are real partials. B is the first operand.

  ```python
  lr = l % 16  # the lane's row of the 16-row MFMA operand
  g = l // 16
  q = lr // S  # which of the R real rows
  sg = lr % S  # which of the S K slices
  ```
- **No LDS ring:** 16 B `buffer_load`s straight into registers, against `../gemm/small_m.md` §5 (B to registers
  2.6× slower on o_proj, m 8, N 6144, K 16384); at m 64 DMA-ing A into a per-wave ring instead (not read back; no full
  ring built) read 5.11 against 4.90 µs *(field, E9)*. At m 64 loads run 10 of 16 K windows ahead; odd M-blocks start 8 windows later.
- **Fold in a fixed order:** LDS at m ≤ 32 (K slices ascending, then the two waves); at m 64 DPP within a lane quad,
  wave 1 to wave 0 through LDS (`../gemm/correctness.md` §8). Pointer arguments preloaded (`../gemm/small_m.md` §6).

Result: 1.153–1.269, highest at m 32 *(field, E5)*; a separate run (ruler not recorded) 1.139–1.269
*(field, E66)*. At m 1–8 kernel
4.20–4.38 µs, aiter 4.86–5.33 *(field, E6)*; a timer floor near there was not ruled out
(`../pitfalls/profiled_timer_floor.md`). Stress: every size gave the output of the call alone *(field, E8)*.

## N 2048 × K 2048 at m 1–128: N 2048 × K 4096's in-workgroup K split at K 2048

`kernel_4.py`: one launch of 256 workgroups of four waves, each wave a 512-wide K quarter; B first in the MFMA so a
lane stores four adjacent columns in one 8 B write; partials added in wave order in LDS. Other m: `torch.matmul`.

- m ≤ 8: 8×8 tiles; each wave DMAs its whole K quarter of A and B into its own LDS area, wave 0 folds.
- m 16–128: private ring per wave, no `s_barrier` in the K loop (§ Code 2). Tile and slots: 16×8 and 8 (m 16),
  16×16 and 8 (m 32), 16×32 and 3 (m 64), 32×32 and 2 (m 128). At m 64, 128 workgroup (m-tile, n-group) starts at
  K line 2·m-tile + 3·n-group mod 8 (`../gemm/small_m.md` §6).

Result: 1.433–1.886, highest at m 32 *(field, E7)*; a separate run (ruler not recorded) 1.410–1.856
*(field, E67)*. Stress: every size
gave the output of the call alone *(field, E8)*.

## Evidence

- E60 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 64 × K 4096 on the build before the current one, which differs only in passing the stream of the input's device: 1.431, 1.508, 1.502, 1.414, 1.360 at m 256, 512, 1024, 2048, 4096; accuracy passed
- E61 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E60] N 128 × K 6144 on the build before the current one, which differs only in passing the stream of the input's device: 1.258, 1.308, 1.253, 1.207 at m 256, 512, 1024, 2048; accuracy passed
- E62 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E60] N 256 × K 6144 on the build before the current one, which lacks the barrier before the fold stores at m 1024 (m 256 and 512 compile to the same code): 1.379, 1.627, 1.449 at m 256, 512, 1024, kernel medians 6.35, 7.98, 10.95 µs, worst violation fraction 0; intervals 1.379–1.398, 1.627–1.635, 1.449–1.469. The same kernel with the bare dispatch id as its tag, same ruler, two runs: 1.394 and 1.393, 1.625 and 1.625, 1.460 and 1.453; intervals 1.394–1.405, 1.625–1.634, 1.460–1.482 in the first; kernel medians 6.33, 7.98, 10.72 µs
- E63 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] the N 64 × K 4096, N 128 × K 6144 and N 256 × K 6144 builds of E60–E62, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ, no hang
- E64 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for these runs), N=1, repeat measurements of E1–E4, the later one with the ruler of E60] sizes at or above 1.03: N 2048 m 1–256 (0.875–1.401), N 1024 m 1, 2, 64–256 (0.579–1.214), N 256 m 4–4096 (1.000–1.233; m 128 1.031) in the later run; N 512 m 128–512 and 2048 (0.792–1.248; m 4096 1.004) from the run before it, whose N 512 values the later run kept
- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, lower bound of the CUDA-graph time ratio aiter / kernel] speedup over aiter per size 0.858–1.400, 9 of 13 sizes ≥ 1.03 (m 1–256) (N 2048 × K 4096, m 1–4096)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.584–1.290, 5 of 13 sizes ≥ 1.03 (m 1, 2, 64, 128, 256) (N 1024 × K 4096, m 1–4096)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.992–1.207, 10 of 13 sizes ≥ 1.03 (m 4–64, 256–4096) (N 256 × K 4096, m 1–4096)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.793–1.237, 5 of 13 sizes ≥ 1.03 (m 128, 256, 512, 2048, 4096) (N 512 × K 4096, m 1–4096)
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 512 × K 4096, the kernel for m 1–64: 1.166, 1.153, 1.158, 1.189, 1.210, 1.269, 1.263 at m 1, 2, 4, 8, 16, 32, 64; accuracy passed at every size
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the run of E5] per-round times at m 1, 2, 4, 8: kernel 4.20–4.31, 4.22–4.38, 4.21–4.36, 4.23–4.38 µs; aiter 4.97–5.07, 4.86–5.20, 4.88–5.15, 4.98–5.33 µs
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E5] N 2048 × K 2048: 1.485, 1.561, 1.567, 1.583, 1.596, 1.886, 1.748, 1.433 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E8 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] the N 512 × K 4096 kernel for m 1–64 and N 2048 × K 2048, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ; a full model's decode graph was not run
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=3, an in-process probe, 2–3 alternating rounds, each the median of 10 graph readings; outputs wrong by design] N 512 × K 4096 at m 64, the kernel for m 1–64 as it stood at the time: base 4.901–4.905 µs; A DMA'd into a per-wave LDS ring (`buffer_load_dwordx4 … lds`, 10 deep) instead of registers, never read back, 5.109–5.113
- E65 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 64 × K 4096: 1.333, 1.414, 1.480, 1.445, 1.386 at m 256, 512, 1024, 2048, 4096; N 128 × K 6144: 1.261, 1.310, 1.263, 1.211 at m 256, 512, 1024, 2048; N 256 × K 6144: 1.396, 1.624, 1.452 at m 256, 512, 1024; all 12 sizes at or above 1.03, accuracy passed at each
- E66 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 512 × K 4096, the kernel for m 1–64: 1.141, 1.139, 1.142, 1.174, 1.184, 1.268, 1.269 at m 1, 2, 4, 8, 16, 32, 64; accuracy passed at each
- E67 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 2048 × K 2048: 1.410, 1.517, 1.515, 1.535, 1.544, 1.856, 1.752, 1.437 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed at each
- E68 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] N 64 × K 7168: 1.124, 0.994, 1.08, 1.049 at m 256, 512, 1024, 2048 (5.17, 6.56, 7.18, 10.2 µs); the accuracy check stored with each size reads passed
- E69 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_5.py` (N 1024 × K 4096), m: speedup (µs): 1: 1.069 (4.58); 2: 1.134 (4.49); 4: 0.526 (9.69); 8: 0.872 (5.83); 16: 0.788 (6.69); 32: 0.911 (6.59); 64: 0.882 (6.53); 128: 0.973 (8.17); 256: 1.054 (10.1); 512: 0.82 (18.1); 1024: 0.86 (21.9); 2048: 0.926 (29.8); 4096: 0.957 (39.6). Beside it at the same m: `kernel_1.py` (N 2048 × K 4096): 4: 1.599 (4.95); 8: 1.158 (5.28); 16: 0.952 (6.18); 32: 0.879 (7.14); 64: 0.968 (8.55); 512: 1.012 (18.9); 1024: 0.931 (29.1); 2048: 0.958 (39.1); 4096: 0.859 (68.4); `kernel_3.py` (N 512 × K 4096): 4: 0.97 (4.59); 8: 1.047 (4.51); 16: 1.027 (4.61); 32: 1.164 (4.76); 64: 1.131 (4.94); `kernel_2.py` (N 64 × K 4096): 512: 1.154 (4.52); 2048: 0.958 (7.64); the accuracy check stored with each size reads passed
