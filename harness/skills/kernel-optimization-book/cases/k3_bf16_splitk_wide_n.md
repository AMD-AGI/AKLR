---
title: "bf16 GEMM, N 6016–8448 × K 7168 and N 7168 × K 35840 (Kimi-K3) — split K 2–8 ways at m ≤ 112 with an in-launch fixed-order fold, a 4-wave AGPR tile or a split tail at large m; N 6144 × K 30720 at m 1–640 with the fold as a second launch; N 8448 × K 7168 on tile classes to m 384"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 8-112", "M 893-16384", "M 1-640 (N 6144 × K 30720)", "M 1-480 (N 8448 × K 7168, tile classes)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, lower bound of the CUDA-graph time ratio, one run, per size", value: "0.875–2.000 (2.000 is the bound's cap) over the five kernels; 62 of 79 sizes ≥ 1.03 in a repeat measurement", gpu: MI355X, workload: "K 7168 with N 6016, 6144, 6288, 8448, and N 7168 × K 35840, m 8–16384", date: "2026-10-26"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.005–1.415 at m 1–256 (47 sizes; 1.001 at m 209–224, which run torch.matmul), 1.013–1.256 at m 268–640 (0.994–1.006 at m 2856–32768, which run torch.matmul; 35 sizes)", gpu: MI355X, workload: "N 6144 × K 30720, K split 8 or 4 ways, folded by a second launch", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run per stored copy", value: "0.983–1.36 at m 8–384; 0.639–0.654 at m 385–480, which run a default configuration", gpu: MI355X, workload: "N 8448 × K 7168, tile classes with m read at run time (54 sizes, m 8–480)", date: "2026-12"}
---

# bf16 GEMM at N 6016–8448, K 7168 and at K 35840 (Kimi-K3): a few K splits folded inside the launch

FlyDSL kernels for `out = a @ b.T` on Kimi-K3 shapes, one kernel per (N, K), each built for a list of m. The four
K 7168 kernels are named by N (n6016, n6144, n6288, n8448); k35840 is N 7168 × K 35840. n6016, n6144 and n8448
share the structure of the n2112 kernel of [k3_bf16_splitk_narrow_n.md](../cases/k3_bf16_splitk_narrow_n.md);
n6144 is not carried (structure of n6016).

| File under `sources/k3_bf16_splitk_wide_n/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | n6016, m 8–16384 (17 sizes): split 2–4 at m ≤ 112 folded in the launch (tagged chunks m ≤ 32, last-split flags m 40–96, appended reducers m 112); split 2 at 893; unsplit at 2732; 4-wave AGPR tile at 9397, 16384 (persistent at 16384) | 1,105 |
| `kernel_2.py` | n6288, m 8–16384 (13 sizes): 256 column strips at m 8–24; 128 strips × 2 K halves swapping tagged pairs at m 32–60; 8-wave tiles at 893, 2732; 4-wave AGPR 192×320 tile at 9397, 16384 | 1,003 |
| `kernel_3.py` | n8448, m 8–16384 (17 sizes): split 7 with appended reducers at m ≤ 112 (24-bit partials at m 24–112); unsplit 128×256 at 893; own 4-wave AGPR tile at 2732–16384 | 988 |
| `kernel_4.py` | k35840, m 8–16384 (15 sizes): split 8, one K slice per XCD, at m ≤ 112; split 2 at 893; unsplit 256×256 plus a split-K tail launch at 2732, 9397; unsplit at 16384 | 789 |
| `kernel_5.py` | N 6144 × K 30720, m 268–640: `kernel_4.py`'s tile builder, split 8 or 4 by XCD, 24-bit packed planes, fold as a second launch | 642 |
| `kernel_6.py` | N 6144 × K 30720, m 1–256 (42 stored sizes): split 8 by XCD on one 64–256-row tile, fp32 planes, B `nt`, fold as a second launch | 606 |
| `kernel_7/` (3 files, entry `kernel.py`) | N 8448 × K 7168, m a kernel argument in nine classes to m 384: 128-column tiles split 3 to m 256 folded on a launch-tagged counter; four-wave 128×128 tiles at m 257–384; a default configuration for any other m | 2,018 |
| `kernel_8.py` | N 6144 × K 7168, m 1–384 in four run-time row classes (m 144–384: 1.074–1.285 *(field, E21)*): `kernel_7/`'s split-K tile, split 4 on 256 workgroups, counter fold; other shapes and m > 384 raise | 481 |

At N 8448 × K 7168 run `kernel_3.py` to m 112 (21.1, 24.9, 28.5 µs at m 8, 64, 112 against `kernel_7/`'s 23.6,
29.0, 35.2 *(field, E18)*); m 115–384 only `kernel_7/` stores; m 385–480: neither as it is (§ Counter-signals).

## Applies when

- `a` (m, k), `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`. Two runs give the
  same bytes; SQNR ≥ 45 dB against fp32. Every fold adds its terms in an order fixed by index.
- K 7168 with N 6016–8448 (82–115.5 MiB weight), N 7168 × K 35840 (490 MiB), N 6144 × K 30720 (360 MiB). At
  m ≤ 112 a grid of 48–256-wide column tiles has 28–128 tiles per row block, so a split of 2–8 fills the 256 CUs
  (`../gemm/small_m.md` §3, §4).
- Yardstick: aiter's tuned bf16 GEMM; a size counts as won from 1.03. 62 of the five K 7168 and K 35840 kernels' 79 sizes at or
  above 1.03 in a repeat measurement *(field, E16)*.

## Counter-signals

- **N 8448 × K 7168, m 385–480 (`kernel_7/`): 0.639–0.654, 138–140 µs flat, where m 384 is 69.5 µs (1.214)**
  *(field, E18)*. The class table ends at m 384; any other m but 16384 gets `_default_cfg`: 128×64 tiles on 2
  waves, 132 × 4 = 528 workgroups, 256 // 528 = 0 so K is not split, built per m without preload
  (`../gemm/grid_pricing.md` §1). With one split the builder still stores each tile's fp32 plane (16.5 MiB nothing
  reads) and counts in on a counter before staging C; which cost dominates was not timed. 1.05 needs 84.6–86.6 µs
  (baseline estimated as stored speedup × kernel time). To try, none timed: (1) a class row past 384 on the
  four-wave tile (60.7–69.5 µs at m 320–384 on 198 workgroups); 160×128 makes 198 workgroups to m 480 (128×128
  makes 264), i.e. the N 8448 row with `BM=160` of the entry's N 3584 class, with `GROUP_N=1` (`GROUP_N=4` fails
  `tiled.py`'s assert: 66 column blocks; with 1 the size asserts pass, evaluated, not built). (2) `kernel_3.py` as
  it is: unsplit 128×256 on 8 waves, no workspace, 132 workgroups (106.0 µs at m 893, 0.918; 28.5 µs at m 112,
  1.313 *(field, E18)*). (3) the family's one-split branch, "no plane, counter or fold".
- **`kernel_7/` at m 8, 64, 144, 176, 224, 245–256: 0.983, 0.997, 0.985, 1.034, 0.988, 1.0–1.019** *(field, E18)*.
  A class computes the row tile of its largest m, so time steps by class and the ratio moves with the baseline;
  at m 245–256, 1.05 needs 47.5–48.6 µs (3.0–4.8% under stored). At m 8 and 64 use `kernel_3.py`. To try, not
  timed: B `sc0 nt` in these classes (5–7% over `sc0` at m 8 on a streamed N 6144 weight, `../gemm/small_m.md` §2,
  its E153; no difference at m 128, §6, its E193); split-7 rows past m 112 in `kernel_3.py` (28.5 µs at m 112
  against 35.2).
- **`kernel_7/` at m 115–125 and 325–380: 1.068–1.081 and 1.211–1.346** *(field, E18)*. To try, not timed:
  N 3648's split-K class for m 257–480 (160×192 split 4; 1.282–1.478 at m 325–430 on
  [bf16_n3648_k7168_tile_classes](bf16_n3648_k7168_tile_classes.md)), 528 workgroups here.
- **Below 1.03 in the one-run measurement:** n6016 m 9397 (1.025), 16384 (0.969); n6144 9397 (1.021), 16384
  (0.952), on the 4-wave AGPR tile *(field, E1, E2)*; n8448 2732 (0.985), 9397 (0.949), its own AGPR tile without a
  persistent walk *(field, E4)*; k35840 m 80 (1.013), 893 (0.875), 9397 (0.989), 16384 (0.927) *(field, E5)*;
  k35840's final kernel is slower than its starting kernel at m 893 (−13.1%) and 16384 (−7.9%) *(field, E10)*.
- **Texts not carried that hold the best stored value at weak sizes** (speedup (µs)) *(field, E19)*:
  - n6144: m 8 1.035 (16.1), 40 1.049 (17.8), 48 1.048 (18.0), 2732 0.921 (182.0), 9397 1.013 (571.0), 16384
    0.968 (955.0). To try: n6016's tagged chunks at m 8 (+0.8–2.0% at m ≤ 32 on n6016 *(field, E6)*); at large m
    the four-wave rows `kernel_7/`'s entry holds for this shape.
  - N 6288 at m 7680, 8192, 10240: 0.969 (461.0), 1.02 (490.0), 1.001 (605.0), four-wave tiles of `kernel_7/`'s
    family; at m 16384 1.058 (940.0) against `kernel_2.py`'s 0.955 (1060.0). `kernel_7/`'s entry holds later rows.
  - N 6288 at m 80, 100: 1.027 (23.1), 1.029 (25.2), 80×128 / 112×128 split 5, 250 workgroups; the m 4–64 text
    stored 1.065 (20.1) at m 64 on 80-column tiles split 3 (`kernel_2/` of `bf16_n3648_k7168_tile_classes.md`).
    A row carried to N 8448 is recounted against 256 CUs (66 column blocks): 240×128 split 4 and 192×128 split 2
    would be 264 workgroups.
- **Waits that run out** (correctness):

  | Kernel | Fold | Tag matched | Poll bound | On timeout | All splits resident? |
  |---|---|---|---|---|---|
  | n6016 | tagged chunks (m ≤ 32); last split (40–96, 893); reducers (112) | `dispatch.id ^ queue.ptr` (m ≤ 32); else the same every call | 65536, `s_sleep 1` | NaN | no |
  | n6144, n8448 | last split; reducers (n8448) | the same every call | 65536 | NaN | no |
  | n6288 | two K halves swap output halves (m 32–60) | this launch's tag | 2²², `s_sleep 0` | adds the stale slot | each strip's pair |
  | k35840 | every split waits for all (split 8, 4, 2) | this launch's tag | 2²², `s_sleep 0` | sums stale planes | yes, 224–256 |

  A grid not resident at once can make the last two silently wrong (every value finite): n6288 on a stream limited
  to 64 or 16 CUs or beside a kernel holding half of every XCD; k35840 beside a kernel holding one XCD; a ~8 ms
  matmul chain on another stream left both bit-exact *(field, E15)*. An idle GPU hides a broken hand-off
  (`../gemm/small_m.md` §4).
- **Flags read before this call writes them:** where the tag is the same every call (n6016 above m 32, n6144,
  n8448) the workspace is `torch.empty` and the fold clears flags at the end, so a call depends on the previous
  call's clear, and a timed-out fold leaves late flags set for the next. Write scratch in the same call before
  reading it.
- **n8448 rounds partials to 24 bits at m 24–112** (round to nearest, ties away) before the fp32 fold: added
  error ≤ 2⁻¹⁶ of each partial, about 96 dB under it against the 45 dB bound (computed).

## Mechanism

- **MFMA `mfma_f32_16x16x32_bf16` into fp32**; A and B by buffer→LDS DMA into XOR-swizzled multi-stage rings
  (`../gemm/datapath.md` §2, §5); k35840's 8-wave tiles use the pipeline of `../gemm/mainloop.md` §2.
- **At most 8 splits at m ≤ 112** (none in n6288 at m ≤ 24), fp32 partials in a per-call `torch.empty`
  workspace, folded in the same launch and rounded once; no atomics on data (`../gemm/small_m.md` §4,
  `../gemm/correctness.md` §8).
- **XCD-aware orders:** grouped tile runs per XCD at large m; n8448's producers split-major; n6288's two K halves
  of a strip on one XCD; k35840's K slices one per XCD at split 8, `split_idx = x // XPS` (`kernel_4.py` line 283;
  `../gemm/schedule_and_locality.md` §2).
- **Pointer arguments preloaded into SGPRs** in n6144 and n8448 (`fx.Pointer`, 8 dwords). n6016 and n6288 take
  `fx.Tensor` arguments, with which preloading stops after the first pointer
  ([k3_bf16_short_k_large_m.md](k3_bf16_short_k_large_m.md) § Mechanism; `../gemm/small_m.md` §6).
- **The AGPR tile** gets its accumulators into AGPRs by an LLVM option (`kernel_2.py`, `_compiled4`, line 734):
  `opts = {"amdgpu-kernarg-preload-count": 12, "amdgpu-mfma-vgpr-form": False}`.

| | m ≤ 112 | m 893 | m 2732 | m 9397 | m 16384 |
|---|---|---|---|---|---|
| n6016 | m ≤ 32: 16×48 / 32×48, split 2, 252 WGs, tagged chunks; m 40–96: 48–96 × 96, split 4, last split; m 112: 128×96 split 4, 252 producers + 252 reducers; B `nt` | 224×192, 8 waves, split 2; 256 | 352×192 unsplit, grouped; 256 | AGPR 224×256, 4 waves, B-first MFMA, C `nt`; 1008 | AGPR 256×256 persistent, 256 × 6 tiles |
| n6144 | 16–128 × 48/96, split 2 (m ≤ 40) or 4, last split; 256 | 224×192, split 2; 256 | 352×192 unsplit; 256 | as n6016 | as n6016 |
| n6288 | m 8–24: 256 strips of 24–25 columns, K over 4 waves, LDS fold; m 32–60: 128 strips × 2 K halves, each publishes the partner's half first | 128×192, 8 waves; 231 | 288×256, 8 waves; 250 | AGPR 192×320, 4 waves; 980 | same; 1720 |
| n8448 | 16–112 × 256, split 7 (K 1024), 231 producers + 132–231 reducers | 128×256 unsplit; 231 | AGPR 192×256, A-first, C via LDS `nt`; 495 | 256×256; 1221 | 224×256; 2442 |
| k35840 | 32–128 × 256, split 8 (K 4480), one slice per XCD; 224; B `nt` | 256×224 split 2; 256 | 256×256 over 2304 rows + split-4 tail over 428 | 256×256 over 9216 rows + split-8 tail over 181 | 256×256 unsplit; 1792 |

**What each part bought** (paired ablations, per kernel in E6–E11): the port of the n2112 structure +8.6–71.5% at
m ≤ 112; tagged chunks +0.8–2.0% (n6016) *(field, E6)*; n6288's tagged pair exchange instead of flags +2.6–7.6%
*(field, E8)*; n8448's appended reducers +0.8–5.3% and 24-bit planes with padding masks −0.3% to +4.6% *(field, E9)*; k35840's
in-launch fold with one K slice per XCD +2.8–8.1% at m ≤ 112 and +10.4% at 893, its 2732 tail +8.3% *(field, E10)*;
the 4-wave AGPR tile +6.0–7.2% at m 9397 / 16384 (n6016, n6144) *(field, E11)*; n6144's split 2 at 893 +13.0%
*(field, E7)*.

**Porting `kernel_1.py`–`kernel_4.py`** (read from the source):

- They take m only from the call: N and K are literals `_N`, `_K`, never compared with the call's. Each takes the
  first row of its per-m tables whose bound is ≥ m (§ Code 1, 3, 4).
- The fold is derived in `kernel_1.py`: split 2 on a tile of ≤ 32 rows → tagged chunks; a `red` row → appended
  reducers; else last-split poll (§ Code 2). `kernel_3.py`: reducers on every split row; `kernel_2.py`: 1 or 2
  splits; `kernel_4.py`: split is the row's last field.
- 256 CUs and 8 XCDs are literals; asserted: K a multiple of split × BK, `vmcnt` counts under 63, LDS within
  160 KiB, producers ≤ 256 where reducers are appended. `kernel_1.py` takes an N its tiles do not divide;
  `kernel_3.py`, `kernel_4.py` assert N a multiple of the tile.
- A port to a neighbouring N or K re-derives: tiles × splits (+ reducers) against 256 CUs per row; K / split in
  whole 64s (112 blocks at K 7168; 70 a slice at K 35840 split 8); and which fold to keep (§ Counter-signals: the
  ones whose tag is the same every call).

**`kernel_7/` is another design**, of the family of
[bf16_n3648_k7168_tile_classes](bf16_n3648_k7168_tile_classes.md) (modules there, fold in its §2). It takes m, N and
K from the call; (N, K) picks the class table; m is a kernel argument and each of nine classes compiles once for
its largest m. m 1–256: split 3 (K's 112 blocks as 38 + 37 + 37), one row tile × 128 columns, 66 × 3 = 198
workgroups, fp32 planes; the split whose atomic add on a launch-tagged counter comes last folds in order: no
waits, no NaN path. m 257–384: four-wave 128×128 AGPR tiles, grid ⌈m / 128⌉ × 66.

## Code

### 1. The plan per m, and the fold each row gets (N 6016 × K 7168)

`kernel_1.py`: `_CONFIGS` from line 25, the fold choice in `_build` from line 199, `_CONFIGS4` from line 786.

```python
# m upper bound -> (tile_m, tile_n, m_warps, n_warps, stages, split_k, b_cache_policy[,
# xcd_group, red]); xcd_group > 1 walks each XCD's tile run in groups of that many block
        16: (16, 48, 1, 1, 8, 2, _NT),
        112: (128, 96, 2, 2, 4, 4, _NT, 1, True),
        960: (224, 192, 2, 4, 3, 2, _NT),
    TAGD = SPLIT == 2 and BM <= 32 and not RED
```

When a few splits fill the CUs: `../gemm/small_m.md` §3, §4, `../gemm/grid_pricing.md` §2.

### 2. The last-split fold: fp32 partials behind flags, a bounded poll, the sum in split order (N 6016 × K 7168, m 40–96 and 893)

`kernel_1.py`, from line 729: the last split polls `_count_ready` up to `_MAX_POLLS` (65536) times, adds planes
0 … `NPROD − 1` in order and its own accumulators last, stores NaN where the poll gave up, clears the flags;
producers store with `sc0 sc1`, wait, and thread 0 stores a flag.

```python
while (nready != fx.Int32(NPROD)) & (polls < fx.Int32(_MAX_POLLS)):
    rocdl_d.s_sleep(1)
    nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, bid, NPROD))
# ...
tag = std_arith.XOrIOp(
    fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + bid)
).result
```

Not this: `tag` is the same every call on a `torch.empty` workspace, so the poll can match a word an earlier call
left (§ Counter-signals). Folds without a wait: `../gemm/wait_free_fold.md`.

### 3. The plan per m with split-K tails (N 7168 × K 35840)

`kernel_4.py`: `_CONFIGS` from line 27, `_TAIL_SPLITS` from line 80, `_launcher` from line 111. A ninth field
above 1 splits K in one launch; an unsplit row with a tail entry runs its tile over the largest multiple of the
entry's rows and the rest as a second, split-K launch.

```python
    main = m // split[0] * split[0]
    head = _build_tiled(main, *cfg)
    tail = _split_launcher(m - main, split[1])
```

Tiles against whole rounds: `../gemm/grid_pricing.md` §1, §2.

### 4. Column strips: one workgroup per CU, or two K halves per strip (N 6288 × K 7168, m 8–60)

`kernel_2.py`: `_SKINNY` from line 22, `_build_skinny` from line 131; the tagged exchange from line 360. With two
splits, workgroups `bid` and `bid + STRIPS` are the K halves of strip `t`, on one XCD. The partner's value is added
whether or not its tag matched (§ Counter-signals).

```python
    STRIPS = _CUS // SPLIT
    SW = _N // STRIPS
    WIDE = _N - SW * STRIPS
        is_wide = t < fx.Int32(WIDE)
        n_off = t * SW + arith.select(is_wide, t, fx.Int32(WIDE))
```

One workgroup per CU on a streamed weight: `../gemm/small_m.md` §2, §3.

## Result

One run each on MI355X, FlyDSL 0.3.2, lower bound of the CUDA-graph time ratio aiter / kernel, capped at 2.000;
the large-m rework's small-m code compiles to the earlier ISA *(field, E12)*. The last column is a separate repeat
run on FlyDSL 0.3.2, not its image's 0.3.4.1 (`../pitfalls/measured_a_different_build.md`), ruler not stated
*(field, E16)*.

| Kernel | m ≤ 112 | m 893 | m 2732 | m 9397 | m 16384 | ≥ 1.03, one run | ≥ 1.03, repeat |
|---|---|---|---|---|---|---|---|
| n6016 *(field, E1)* | 1.134–1.441 | 1.161 | 1.096 | 1.025 | 0.969 | 15 of 17 | 15 of 17 |
| n6144 *(field, E2)* | 1.060–1.871 | 1.123 | 1.091 | 1.021 | 0.952 | 15 of 17 | 15 of 17 |
| n6288 *(field, E3)* | 1.223–1.552 (m ≤ 60) | 1.109 | 1.085 | 1.102 | 1.146 | 13 of 13 | 10 of 13 |
| n8448 *(field, E4)* | 1.165–2.000 | 1.085 | 0.985 | 0.949 | 1.127 | 15 of 17 | 13 of 17 |
| k35840 *(field, E5)* | 1.013–1.195 | 0.875 | 1.231 | 0.989 | 0.927 | 11 of 15 | 9 of 15 |

## N 6144 × K 30720 at m 1–640: k35840's tile builder, K split by XCD, the fold a second launch

Each split stores a row-major plane [split, m, n] to a `torch.empty` workspace; a second launch adds the planes in
split order and rounds once: no waits, two launches (`../gemm/grid_pricing.md` §2).

- **m 1–256** (`kernel_6.py`): 192-column tiles, split = workgroup id mod 8 (one K slice per XCD), 32 × 8 = 256
  workgroups; row tile 64 / 128 / 192 to m 64 / 128 / 192; 256 rows only at m 204–208, 232–240, 248, 256 (B 3
  stages, A 2). B `sc0 nt`, fp32 planes.
- **m 268–640** (`kernel_5.py`): one 320- or 352-row tile split 8 to m 352; from m 364 two row tiles of 192–320 rows
  split 4 over XCD pairs (B not `nt`: its second reader hits L2); partials rounded to 24 bits, four in three dwords.
- **Every other m runs `torch.matmul`** (m 209–224 and 2856–32768: 1.001 and 0.994–1.006).

| Kernel | m | Row tile, split | Stored speedup | µs |
|---|---|---|---|---|
| `kernel_6.py` | 1–32; 40–48; 56, 64 | 64, 8 | 1.005–1.023; 1.05–1.059; 1.023, 1.014 | 62.9–65.1 |
| | 76–128 | 128, 8 | 1.016–1.071 | 66.5–75.4 |
| | 140–160; 168–192 | 192, 8 | 1.042–1.062; 1.163–1.267 | 79.8–88.4 |
| | 204–208; 232–240; 248, 256 | 256, 8 | 1.012–1.03; 1.405–1.415; 1.012, 1.016 | 92.0–101.0 |
| `kernel_5.py` | 268–320; 332–352 | 320, 352, 8 | 1.05–1.256; 1.025–1.061 | 106–126 |
| | 364–384; 408–448; 464–512 | 2 × 192–256, 4 | 1.015–1.053; 1.071–1.12; 1.121–1.21 | 135–162 |
| | 576; 640 | 2 × 288, 320, 4 | 1.078; 1.013 | 184; 195 |

Counter-signals:
- **28 of `kernel_6.py`'s 47 sizes under 1.05, none under 1** *(field, E20)*: 12 of 15 on the 64-row tile (not
  m 40–48), 4, 1 and 6 of 9 on the 128-, 192-, 256-row tiles, and the 5 fallback sizes. `kernel_5.py`: m 352, 368,
  384 (1.025, 1.015, 1.027), 640 (1.013) and the six fallback sizes.
- **m 1–64: both sit on the 360 MiB weight's stream**: 62.9–65.1 µs is 5.80–6.00 TB/s; the baseline 63.6–68.0 µs
  (both estimated); 1.05 needs 60.6–62.9 µs, 6.00–6.23 TB/s (estimated). A card measured a FlyDSL kernel and the baseline at 5.90 and 5.91 TB/s at m 8 on this shape,
  the baseline's median moving up to 5.8% between processes (`../gemm/small_m.md` §1). **To try, not timed: the fold
  inside the launch**: `kernel_4.py`, same builder, 490 MiB weight, reads B at 6.27–6.47 TB/s at m 8–32 and
  5.95–6.15 at m 40–64 (estimated) *(field, E20)* on 32-row 4-wave tiles to m 32; in-launch fold with XCD slices
  +2.8–8.1% at m ≤ 112 *(field, E10)*. That fold waits for every split; `kernel_7/`'s counter fold does not.
- **The ratio steps inside a row tile with the baseline** (estimated): 84.6–90.0 µs at m 140–160, 102.1–109.3 at
  168–192, 93.9–95.2 at 204–208, 137.0–137.7 at 232–240, 100.3–102.6 at 248, 256.
- **m 193–203, 207, 209–231 and other unlisted m have no kernel**: the 256-row tile is keyed by exact m; a missing
  m is a `torch.matmul` call.

## Evidence

"One-run ratio bound" is a lower bound of the CUDA-graph time ratio aiter / kernel per size, capped at 2.000, from
one run on MI355X.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n6016 (the version with the large-m rework): m 8 1.134, 12 1.161, 16 1.182, 24 1.176, 32 1.212, 40 1.274, 48 1.340, 56 1.364, 60 1.378, 64 1.371, 80 1.427, 96 1.427, 112 1.441, 893 1.161, 2732 1.096, 9397 1.025, 16384 0.969
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n6144: m 8 1.060, 12 1.090, 16 1.104, 24 1.158, 32 1.190, 40 1.851, 48 1.871, 56 1.823, 60 1.804, 64 1.314, 80 1.600, 96 1.506, 112 1.466, 893 1.123, 2732 1.091, 9397 1.021, 16384 0.952
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n6288: m 8 1.504, 12 1.282, 16 1.255, 24 1.223, 32 1.278, 40 1.319, 48 1.269, 56 1.552, 60 1.515, 893 1.109, 2732 1.085, 9397 1.102, 16384 1.146
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n8448: m 8 1.165, 12 1.237, 16 1.253, 24 2.000, 32 1.342, 40 1.885, 48 1.881, 56 1.824, 60 1.844, 64 1.398, 80 1.703, 96 1.688, 112 1.700, 893 1.085, 2732 0.985, 9397 0.949, 16384 1.127
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k35840: m 8 1.069, 16 1.053, 24 1.062, 32 1.073, 40 1.078, 48 1.063, 56 1.036, 64 1.035, 80 1.013, 96 1.078, 112 1.195, 893 0.875, 2732 1.231, 9397 0.989, 16384 0.927
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n6016: port +18.5–71.4% at m ≤ 112 (recorded); grouped tiles + 256-wide tiles at 9397 / 16384 +10.7, 7.7, 8.1, 11.7% at 893–16384 (recorded); split 2 + 224×192 +4.1 / +1.6 / +7.4% at 24 / 32 / 893; one-wave tiles +3.0, 4.1, 5.2% at m 8–16; preload +1.1–1.6% at m ≤ 96; tagged chunks +1.7, 1.9, 2.0, 0.8, 0.9% at m 8–32
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n6144: port +20.4–71.5% at m ≤ 112 (recorded); grouped order + 256×256 + last split +15.3, 14.0, 4.3, 13.3% at 893–16384 (recorded); 224×192 split 2 +13.0% at 893; three N-waves +3.1% at 80
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n6288: two kernels +12.8–47.0% at m ≤ 60 (recorded); split 2 + early scratch touch +1.0, 2.0, 5.5, 5.3, 4.6% at m 32–60; tagged exchange +2.6, 6.1, 5.0, 7.6, 6.7% at m 32–60; partner first +0.6–1.2%
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n8448: port +8.6–50.5% at m ≤ 112 (recorded); appended reducers +0.8–5.3%; 24-bit planes + masks +1.1, 0.5, −0.3, 1.8, 1.1, 3.1, 1.8, 0.4, 0.4, −0.0, 1.7, 3.8, 4.6% at m 8–112; deeper A +5.9% at 2732
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] k35840: split-K tiled kernel +3.3, 1.1, 2.4, 2.4, 5.2, 2.4, 2.4, 0.4, 9.7, 2.2, 17.2% at m 8–112; in-launch fold + XCD slices +2.8–8.1% at m ≤ 112 and +10.4% at 893 (recorded); regrouping + 9397 tail +3.6, 3.6, 2.3% at 2732, 9397, 16384; 2732 tail +8.3%; all changes off +5.3–24.6% at m ≤ 112, −13.1% at 893, +7.2% at 2732, +6.3% at 9397, −7.9% at 16384
- E11 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] 4-wave AGPR tile n6016 +7.2 / +7.1%, n6144 +6.0 / +6.7% at m 9397 / 16384 (recorded); n6288 192×320 +1.4 / +2.5%; n8448 `nt` C + regrouping +6.5 / 3.0 / 2.1% at 2732 / 9397 / 16384
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] earlier → final at m 2732 / 9397 / 16384: n6016 1.099 → 1.096, 0.923 → 1.025, 0.876 → 0.969; n6144 1.092 → 1.091, 0.927 → 1.021, 0.850 → 0.952; n6288 1.079 → 1.085, 1.076 → 1.101, 1.145 → 1.146; n8448 0.914 → 0.985, 0.894 → 0.949, 1.109 → 1.127; outputs bit-identical, same ISA up to m 893
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=1–10 tries per condition, eager calls compared byte for byte with a call on the idle GPU] wrong output, every value finite, no hang: n6288 at m 32 and 60 in every try on a stream limited to 64 or 16 CUs and while another kernel held half the CUs of every XCD for 3 s; k35840 at m 8, 112 and 893 in 4 of 6 tries while another kernel held all of one XCD for 3 s; both 0 of 10 per size beside a ~8 ms matmul chain on another stream
- E16 [2026-11, gfx950, FlyDSL 0.3.2, N=1, a separate run; ruler not stated in the record] sizes at or above 1.03, of 79: n6016 15 of 17 (0.926–1.458; not m 2732 0.926, 9397 0.970), n6144 15 of 17 (0.926–1.808; not m 2732 0.926, 9397 0.960), n6288 10 of 13 (0.937–1.331; not m 2732 0.937, 9397 0.943, 16384 0.951), n8448 13 of 17 (0.911–2.118; not m 893 0.911, 2732 0.917, 9397 0.972, 16384 0.951), k35840 9 of 15 (0.890–1.320; not m 8 1.027, 32 1.027, 64 1.016, 893 0.905, 9397 0.996, 16384 0.890): 62; accuracy passed at each
- E17 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each of the 2 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] N 6144 × K 30720: the kernel for m 1–256, 47 stored sizes, 28 below 1.05 and none below 1, 5 of the 47 (m 209, 210, 212, 216, 224) on its `torch.matmul` fallback; the kernel for m 268–640, 35 stored sizes, 10 below 1.05 and 2 below 1, 6 of the 35 (m 2856, 3672, 12896, 19992, 19996, 32768) on the fallback; per row as in § N 6144 × K 30720; the accuracy check stored with every size reads passed
- E18 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per stored copy; the ruler's settings are not stored with the values] N 8448 × K 7168, `kernel_7/` in its two stored copies (15 sizes at m 8–384 and 39 at m 115–480; 29 of the 54 below 1.05 and 24 below 1), m: speedup (µs): 8: 0.983 (23.6); 64: 0.997 (29.0); 112: 1.075 (35.2); 115: 1.068 (36.0); 120: 1.081 (36.2); 125: 1.081 (36.6); 128: 1.101 (36.0); 144: 0.985 (37.5); 160: 1.124 (38.4); 176: 1.034 (40.3); 192: 1.071 (40.8); 208: 1.052 (43.7); 224: 0.988 (44.9); 240: 1.195 (48.7); 245: 1.0 (49.9); 250: 1.012 (50.0); 255: 1.019 (50.1); 256: 1.004 (49.8); 320: 1.36 (60.7); 325: 1.346 (61.2); 330: 1.333 (61.9); 335: 1.315 (62.8); 340: 1.293 (63.8); 345: 1.28 (64.8); 350: 1.259 (65.9); 352: 1.256 (66.0); 355: 1.248 (66.9); 356: 1.246 (66.3); 360: 1.245 (66.6); 365: 1.228 (67.2); 370: 1.222 (68.0); 375: 1.211 (68.5); 380: 1.217 (68.9); 384: 1.214 (69.5); 385: 0.639 (139.0); 390: 0.642 (139.0); 395: 0.643 (139.0); 400: 0.64 (140.0); 405: 0.643 (139.0); 410: 0.643 (139.0); 415: 0.644 (139.0); 420: 0.643 (139.0); 425: 0.643 (139.0); 430: 0.641 (139.0); 435: 0.645 (139.0); 440: 0.646 (139.0); 445: 0.647 (139.0); 450: 0.647 (139.0); 455: 0.647 (139.0); 460: 0.649 (139.0); 465: 0.65 (138.0); 470: 0.65 (139.0); 475: 0.654 (139.0); 480: 0.652 (139.0); `kernel_3.py` at the same shape, m: speedup (µs): 8: 1.095 (21.1); 64: 1.158 (24.9); 112: 1.313 (28.5); 893: 0.918 (106.0); the accuracy check stored with every size reads passed
- E19 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per stored copy; the ruler's settings are not stored with the values] texts not carried, m: speedup (µs). N 6144 × K 7168 (n6144), 17 stored sizes, 6 below 1.05: 8: 1.035 (16.1); 40: 1.049 (17.8); 48: 1.048 (18.0); 2732: 0.921 (182.0); 9397: 1.013 (571.0); 16384: 0.968 (955.0). N 6288 × K 7168: the four-wave text for m 7680–16384, 4 sizes: 7680: 0.969 (461.0); 8192: 1.02 (490.0); 10240: 1.001 (605.0); 16384: 1.058 (940.0), where `kernel_2.py` stored 16384: 0.955 (1060.0); the split-K text for m 80–336, 7 sizes, 2 below 1.05: 80: 1.027 (23.1); 100: 1.029 (25.2); the text for m 4–64 at m 64: 1.065 (20.1); the accuracy check stored with every size reads passed
- E20 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per stored copy; the ruler's settings are not stored with the values] N 6144 × K 30720, `kernel_6.py`, its 47 stored sizes, m: speedup (µs): 1: 1.006 (63.4); 2: 1.008 (63.3); 4: 1.011 (63.1); 5: 1.011 (63.3); 8: 1.016 (63.3); 9: 1.023 (62.9); 12: 1.021 (63.0); 16: 1.022 (63.3); 24: 1.007 (63.2); 32: 1.005 (63.8); 40: 1.05 (64.0); 44: 1.056 (64.0); 48: 1.059 (64.2); 56: 1.023 (64.6); 64: 1.014 (65.1); 76: 1.071 (66.5); 80: 1.067 (67.0); 88: 1.032 (67.9); 96: 1.023 (69.0); 104: 1.056 (69.9); 108: 1.071 (70.9); 112: 1.055 (72.5); 120: 1.031 (73.2); 128: 1.016 (75.4); 140: 1.06 (79.8); 144: 1.042 (83.0); 152: 1.062 (83.3); 160: 1.054 (85.4); 168: 1.178 (87.0); 172: 1.163 (87.8); 176: 1.168 (88.4); 184: 1.267 (86.0); 192: 1.259 (86.8); 204: 1.03 (92.0); 205: 1.026 (92.3); 206: 1.027 (92.7); 208: 1.012 (92.8); 209: 1.001 (90.4); 210: 1.001 (90.7); 212: 1.001 (91.1); 216: 1.001 (92.6); 224: 1.001 (93.1); 232: 1.409 (97.2); 236: 1.415 (97.3); 240: 1.405 (98.0); 248: 1.012 (99.1); 256: 1.016 (101.0); `kernel_4.py` (N 7168 × K 35840) at m 8–64, m: speedup (µs): 8: 1.106 (79.4); 16: 1.101 (80.2); 24: 1.085 (81.1); 32: 1.076 (82.0); 40: 1.075 (83.6); 48: 1.071 (84.4); 56: 1.206 (85.6); 64: 1.237 (86.4); the accuracy check stored with every size reads passed
- E21 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] N 6144 × K 7168, `kernel_8.py`, m: speedup (µs): 144: 1.269 (30.1); 160: 1.28 (30.8); 176: 1.179 (34.2); 208: 1.1 (35.3); 224: 1.096 (36.3); 240: 1.098 (37.3); 256: 1.074 (38.2); 320: 1.226 (46.1); 352: 1.256 (46.2); 384: 1.285 (47.4)
