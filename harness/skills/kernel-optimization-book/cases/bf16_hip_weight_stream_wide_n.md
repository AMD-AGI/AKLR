---
title: "bf16 GEMM at very wide N in HIP, N 19360 × K 6144, N 25256 × K 8192, N 62080 × K 4096 and N 124160 × K 4096 at m ≤ 256 — the weight read once: a run of B rows per workgroup, B and A in two LDS DMA rings filled by different waves, the product computed transposed, K split in two on one XCD past m 64; N 19360 × K 6144 also as a FlyDSL column strip"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-64", "M 65-256", "M 1-128 (N 62080 and N 124160)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.4.0
hip: 7.15
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "0.995–1.362 over 87 sizes: 1.274–1.361 at m 6–32, 1.202–1.362 at m 33–64, 1.159–1.232 at m 65–96, 0.995–1.175 at m 133–192 (under 1.05 at m 140, 144, 147, 152, 154), 1.033–1.128 at m 196–256 (under 1.05 at m 216, 217); kernel time 61.4–114 µs", gpu: MI355X, workload: "N 25256 × K 8192, HIP, m 6–256 (87 sizes, none at m 97–132)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.159–1.185 at m 1–12, 1.258 and 1.255 at m 14 and 16, 1.291 and 1.27 at m 56 and 64, 1.006 and 1.004 at m 88 and 96, 1.182–1.22 at m 104–128; kernel time 74.1–84.1 µs", gpu: MI355X, workload: "N 62080 × K 4096, HIP, m 1–128 (20 sizes)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.185–1.206 at m 1–14, 1.495 at m 16, 1.292–1.295 at m 52–64, 1.08 and 1.069 at m 88 and 96, 1.351–1.367 at m 104–128; kernel time 146–172 µs", gpu: MI355X, workload: "N 124160 × K 4096, HIP, m 1–128 (22 sizes)", date: "2026-12"}
---

# bf16 GEMM at very wide N, m ≤ 256, in HIP: the weight streamed once through LDS rings

`out = a @ b.T` where `b` is an output projection over a vocabulary split across 8, 4 or 2 GPUs: 238 MB to 1017 MB
of weight against at most 256 rows of `a` ("m" is M). Four HIP kernels share one templated body (`gemm_stream.h`),
each with its own tile table by m; a FlyDSL kernel covers N 19360 × K 6144 as a column strip. One launch a call.

| File under `sources/bf16_hip_weight_stream_wide_n/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (2 files, entry `kernel.hip`) | HIP, N 25256 × K 8192, m 6–256 (87 sizes): 14 tiles by m; 243 workgroups to m 64, then K split in two on one XCD with a fold that waits for the partner slice | 440 |
| `kernel_2/` (2 files, entry `kernel.hip`) | HIP, N 19360 × K 6144, m 72–192 (6 sizes): the same 14 tiles; its fold waits only for a partner slice that has started | 469 |
| `kernel_3/` (2 files, entry `kernel.hip`) | HIP, N 62080 × K 4096, m 1–128 (20 sizes): three tiles on 512, 486 and 243 workgroups, no K split | 416 |
| `kernel_4/` (2 files, entry `kernel.hip`) | HIP, N 124160 × K 4096, m 1–128 (22 sizes): three tiles on 486, 256 and 256 workgroups, no K split | 416 |
| `kernel_5.py` | FlyDSL, N 19360 × K 6144, m 1–180 (34 sizes): 242 workgroups, each an 80-column strip of B over all K, A and B rings of separate depths; built per m | 362 |

## Applies when

- **Op.** `a` (m, k), `b` (n, k) bf16, row-major, contiguous, not preshuffled; `out` (m, n) bf16; no bias. The HIP
  entries reject a bias, an untransposed `b` and m above 256 (128 at K 4096).
- **Shape.** N in the tens of thousands with m ≤ 256: reading `b` once is nearly all the work, so a workgroup owns a
  run of B rows and all m rows of `a`, and no B byte is read twice (`../gemm/small_m.md` §2, §3).
- **Baseline.** aiter's tuned bf16 GEMM (`gemm_a16w16`), its own kernel per size.
- **Accuracy.** `bitwise`; SQNR ≥ 45 dB against fp32. Sums fp32 in MFMA order; split-K partials added in slice
  order. Passed at all 169 stored sizes. HIP 7.15+, FlyDSL 0.4.0+.

## Counter-signals

- **N 62080 × K 4096, m 88 and 96: 1.006 and 1.004; N 124160 × K 4096 there: 1.08 and 1.069** (m 104–128 read
  1.182–1.22 and 1.351–1.367) *(field, E1)*. m 65–128 is one 128-row tile whose kernel time hardly moves (81.4, 81.6 µs
  against 82.2–84.1; 165, 167 against 168–172): the ratio follows the baseline's time, not the kernel's (not timed).
- **N 25256 × K 8192, m 140–154 and 216–217 under 1.05:** 1.044, 1.045 at m 140, 144; 0.995, 1.013, 1.02 at m 147,
  152, 154; 1.033, 1.042 at m 216, 217 *(field, E1)*. From m 129 each 16-row tile adds kernel time (79.9–83.8 µs at
  m 133–144, 89.1–89.3 at 147–160, 93.8–95.9 at 161–192) while the estimated baseline (speedup × time) is 87.3–93.8 µs
  to m 160 and 110.2–110.7 at 161–192; at m 216, 217 it is 110.5, 111.5 against 112.8–117.3 at m 196–210. How the
  delivered tables were chosen is not recorded.
- **Margins step inside one tile:** N 25256 stores 1.347–1.361 at m 6–16 and 1.274–1.29 at m 17–32 at 61.4–62.2 µs;
  the FlyDSL kernel 1.11 at m 24 between 1.294–1.312 *(field, E1)*. Time the baseline at your m.
- **`kernel_1/`'s fold waits without a bound** (§ Code 3): with part of the grid not resident the polling wave spins.
  Use `kernel_2/`'s header, which waits only for a started partner (§ Code 4); `kernel_3/`, `kernel_4/` carry the
  waiting version but do not split K. Not run for this page.
- **Scratch is `at::empty`:** flags count only when equal to this launch's tag (dispatch id × odd constant + queue
  pointer); a leftover equal word would read as an arrival, untested (`../gemm/wait_free_fold.md` § Counter-signals).
- **The FlyDSL kernel compiles per m** (each of its 192 accepted sizes on first call); HIP takes m as an argument
  (14 instances at N 19360 and N 25256, 3 at K 4096).
- **The FlyDSL K-loop barrier waits `vmcnt` only;** every HIP barrier also waits `lgkmcnt(0)`. Not checked in the ISA
  ([bf16_ring_refill_barrier](bf16_ring_refill_barrier.md)).
- **No stored value:** N 25256 at m 1–5 and 97–132; N 62080 at m 17–55 and 65–87; N 124160 at m 17–51 and 65–87.
- **The two N 19360 kernels were not timed side by side:** HIP 43.8, 47.2, 47.4, 48.7, 58.2 µs, FlyDSL 43.9, 46.6,
  49.1, 50.8, 61.9 at m 72, 96, 108, 120, 180 *(field, E1)*.
- **Not covered:** m above 256 (128 at K 4096; 192 in FlyDSL); a bias; fp32 `out`; N not a multiple of 8.

## Mechanism

**The HIP body** (§ Code 1, 2), a tile `Cfg<N, K, MT, G, SK, SB, SA, WM, WN, WA, KROT>`:
- **Grid:** `G / SK` tiles of contiguous B rows × `SK` K slices; with `SK` = 2 the two slices of tile t are workgroups
  16 · (t >> 3) + (t & 7) and that + 8, on one XCD (`../gemm/schedule_and_locality.md` §2).
- **Two rings, two sets of waves:** B and `a` go to LDS by `buffer_load_dwordx4 … lds` in 64-wide K tiles,
  XOR-swizzled (`../gemm/datapath.md` §2, §5). The first `W − WA` waves issue B (`nt`) into a ring `SB` deep, the last
  `WA` waves `a` into a ring `SA` deep: "each wave's vmcnt covers one stream only and b can run further ahead than a".
  Wait to `SB − 2` / `SA − 2` stages, `s_waitcnt lgkmcnt(0)`, `s_barrier`, issue the next stage
  ([bf16_ring_refill_barrier](bf16_ring_refill_barrier.md)).
- **Transposed product:** `mfma_f32_16x16x32_bf16(b, a, acc)`: a lane ends with four adjacent columns of one output
  row, stored as 8 bytes. All fragments of a stage are read before its first MFMA.
- **K start rotated** per tile, "so that workgroups do not hit the same HBM channels together"; rows past the data
  reload the last row and are not stored.

| Kernel | m | Tiles × K slices | B rows a tile | Waves (B, `a`) | Ring stages B, `a` |
|---|---|---|---|---|---|
| N 25256 × K 8192, N 19360 × K 6144 | ≤ 32 | 243 × 1 | 104, 80 | 2 (1, 1) | 5, 3 |
| | 33–48 | 243 × 1 | 104, 80 | 3 (2, 1) | 4, 5 |
| | 49–64 | 243 × 1 | 104, 80 | 4 (3, 1) | 4, 4 |
| | 65–80, 97–112 | 128 × 2 | 200, 152 | 10, 14 (8 and 12, 2) | 3, 3 |
| | 81–96, 129–176, 193–208 | 128 × 2 | 200, 152 | 7 (5, 2) | 3 or 4 (2 at m 193–208), 3 |
| | 113–128, 177–192, 225–256 | 128 × 2 | 200, 152 | 8 (6, 2) | 4, 3, 2; 3 |
| | 209–224 | 128 × 2 | 200, 152 | 7 (5, 2) | 2, 3 |
| N 62080 × K 4096 | ≤ 16; 17–64; 65–128 | 512; 486; 243 × 1 | 128; 128; 256 | 8 (6, 2) | 2, 3; 2, 2; 3, 4 |
| N 124160 × K 4096 | ≤ 16; 17–64; 65–128 | 486; 256; 256 × 1 | 256; 488; 488 | 8; 4 (2, 2); 8 | 4, 2; 2, 3; 2, 2 |

The row tile `MT` is the bucket's largest m (N 124160's m 17–64 tile has 80); `KROT` is 16 from m 129, 8 below.

**Past m 64 at N 19360 and N 25256, K splits in two** "within an XCD (halving the a traffic per CU)"; each slice
finalizes every other block and adds the partner's fp32 partial in slice order.
- **`kernel_1/`:** a slice stores the blocks it does not finalize, waits `vmcnt(0)`, stores its tag, polls the
  partner's flag, then `buffer_inv sc0` and the loads.
- **`kernel_2/`:** a slice stores a "started" word before its loop. If the partner has not started, it publishes all
  partials, stores `tag ^ 1` and exits, "and the partner finalizes the tile"; else it publishes the partner's half and
  polls a partner that is resident. Partials are read non-temporal; each tile's flags have 128 B of their own.

**The FlyDSL strip** (§ Code 5): 242 workgroups of four waves, each an 80-column strip of B over all K, the design of
[bf16_small_m_column_strip](bf16_small_m_column_strip.md) with separate ring depths. A `sc0`, B `sc0 nt`. Workgroups
dealt together to the XCDs start on the same K tile. Partials go to an LDS scratch over the rings, behind a barrier
waiting `lgkmcnt(0)` and `vmcnt(0)`, added in wave order.

**Porting to another N, K or m** (the header's `static_assert`s, § Code 1): N a multiple of 8; K a multiple of 64 ·
`SK`; `MT` a multiple of 16 · `WM`; at most 16 waves; `G` a multiple of 16 with K split; ring depths ≥ 2 and ≤ a
slice's K tiles, `(SB − 2) · LB` and `(SA − 2) · LA` under 64 (`vmcnt`); `SB` + `SA` stages within 160 KiB (N 25256 at
m 145–160 and N 62080 at m 65–128 use exactly that). Re-derive the tile count from N (243 workgroups unsplit, 256
split), then wave shape and ring depths per m. N and K are entry-file constants checked against the tensors; m is a
kernel argument (HIP) or build constant (FlyDSL); split-K scratch is `at::empty` per call.

## Code

### 1. One tile's sizes from its template arguments (HIP header, every kernel)

`gemm_stream.h` of `kernel_1/`, `struct Cfg`: `NT` B rows a tile, `LB`/`LA` DMAs a wave issues per stage, `LDS` the
rings' bytes; its `static_assert`s are the porting rules.

```cpp
    static_assert(SK == 1 || G % (8 * SK) == 0, "split-K groups share an XCD");
    static_assert(K % (SK * BK) == 0 && KT >= SB && KT >= SA && SA >= 2 && SB >= 2, "pipeline depth");
    static_assert((SB - 2) * LB < 64 && (SA - 2) * LA < 64, "vmcnt");
    static_assert(LDS <= 160 * 1024, "LDS");
```

### 2. The K loop: a wave refills one ring, every wave reads both (HIP header, every kernel)

`gemm_stream.h` of `kernel_1/`, the main loop: each wave waits on its own ring, `barrier_lds()` (`lgkmcnt(0)` then
`s_barrier`), refills, then reads all fragments before the MFMAs (`../gemm/datapath.md` §4, §5).

```cpp
        if (b_wave) {
            wait_stages<C::LB, SB - 2>(short_wave, KT - 1 - it);
        } else {
            wait_stages<C::LA, SA - 2>(short_wave, KT - 1 - it);
        }
        barrier_lds();
        if (it + ahead < KT) issue(si, it + ahead);
```

### 3. The fold that waits for the partner slice (N 25256 × K 8192, m 65–256)

`gemm_stream.h` of `kernel_1/`, the `SK` > 1 epilogue: tag store, then an unbounded poll.

```cpp
        if (threadIdx.x < SK && threadIdx.x != kh) {
            while (__hip_atomic_load(flags + tile * SK + threadIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != tag) {
            }
        }
```

Not this, where part of the grid may not be resident: the `while` has no bound (`../gemm/wait_free_fold.md`).

### 4. The fold that waits only for a partner that has started (N 19360 × K 6144, m 65–256)

`gemm_stream.h` of `kernel_2/`, the `SK` > 1 epilogue: a slice whose partner has not started finalizes the whole tile
and tags `tag ^ 1`; else it polls for `tag` or `tag ^ 1`. By the source's comment at least one slice sees the other's
"started" word.

```cpp
        if (!peer_started) {
            // the partner may not be resident, so it cannot be waited for: it finalizes the whole tile
            publish(kh);
            wait_vm<0>();
            barrier_lds();
            if (threadIdx.x == 0)
                __hip_atomic_store(flag + 2 + kh, tag ^ 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            return;
        }
```

### 5. The FlyDSL strip's table and the wait of two rings of different depths (N 19360 × K 6144)

`kernel_5.py`: `_STRIP` by m bound, (K tile, A stages, B stages, waves splitting K, waves splitting rows); below it
`_ring_waits` gives each K iteration's `vmcnt`, the DMAs issued after the later of its A and B stages.

```python
        32: (128, 5, 5, 4, 1),
        48: (128, 4, 4, 4, 1),
        64: (128, 3, 3, 4, 1),
        96: (128, 3, 4, 2, 2),
        192: (128, 2, 3, 2, 2),
```

## Result

aiter's time over the kernel's, as stored with each kernel, one run per kernel, the ruler's settings not stored
*(field, E1)*:

| Kernel | m: stored speedup (kernel µs) |
|---|---|
| HIP, N 25256 × K 8192 | 6–32: 1.274–1.361 (61.4–62.2); 33–48: 1.267–1.362; 49–64: 1.202–1.244 (63.4–65.0); 65–80: 1.224–1.232 (68.0–68.3); 81–96: 1.159–1.165; 133–160: 0.995–1.092 (79.9–89.3); 161–192: 1.15–1.175 (93.8–95.9); 196–224: 1.033–1.128 (104–107); 232–256: 1.059–1.076 (113–114) |
| HIP, N 19360 × K 6144 | 72, 96, 108, 120, 180, 192: 1.422, 1.456, 1.206, 1.172, 1.218, 1.194 (43.8–58.2) |
| FlyDSL, N 19360 × K 6144 | 1–32: 1.11–1.463 (36.1–37.7); 36–60: 1.218–1.32; 72–96: 1.257–1.427; 108–180: 1.119–1.213 (49.1–61.9) |
| HIP, N 62080 × K 4096 | 1–16: 1.159–1.258 (74.1–75.0); 56, 64: 1.291, 1.27; 88, 96: 1.006, 1.004 (81.4, 81.6); 104–128: 1.182–1.22 |
| HIP, N 124160 × K 4096 | 1–16: 1.185–1.495 (146–150); 52–64: 1.292–1.295; 88, 96: 1.08, 1.069 (165, 167); 104–128: 1.351–1.367 |

Nine of 169 sizes under 1.05, one under 1 (§ Counter-signals). Not timed: kernels side by side, part of the grid busy,
ablations of the two rings, the K rotation or the K split, the first call at a size.

## Evidence

- E1 [2026-12, gfx950 (MI355X), HIP 7.15 or later and FlyDSL 0.4.0 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 5 kernels, one run per kernel; the ruler's settings are not stored] baseline aiter's tuned bf16 GEMM; 169 stored sizes, of which 9 are below 1.05 (N 62080 × K 4096 at m 88 and 96: 1.006, 1.004; N 25256 × K 8192 at m 140, 144, 147, 152, 154, 216 and 217: 1.044, 1.045, 0.995, 1.013, 1.02, 1.033, 1.042) and one below 1 (m 147 of N 25256 × K 8192); per kernel and m as in § Result; the accuracy check stored with every size reads passed
