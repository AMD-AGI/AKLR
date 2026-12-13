---
title: "bf16 GEMM at M ≤ 64 in plain Triton, N 6144 × K 2048 and N 2624 × K 6144 — one N tile per workgroup over all rows of `a`, the row-major weight read once with `.cg`, N tiles in runs per XCD; split-K 6 with a fixed-order reduce kernel at N 2624 × K 6144, M 64"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 2-64 (N 6144 × K 2048)", "M 2-8 and 64 (N 2624 × K 6144)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over aiter's `gemm_a16w16`, per size, one reference run of the ruler", value: "1.048 (N 2624 × K 6144, M 2) to 1.292 (N 6144 × K 2048, M 8)", gpu: MI355X, workload: "N 6144 × K 2048 at M 2, 4, 8, 16, 32, 64; N 2624 × K 6144 at M 2, 4, 8, 64", date: "2026-11"}
  - {metric: "call time on the ruler's timer (Kineto), over 4 runs, beside a plain read of the weight", value: "N 6144 × K 2048: 5.94–6.38 µs at M 2–16, 8.53–8.56 µs at M 64, read 5.53–5.61 µs; N 2624 × K 6144: 7.98–8.40 µs at M 2–8, 12.49–12.65 µs at M 64, read 6.90–7.02 µs", gpu: MI355X, workload: "N 6144 × K 2048 (25.17 MB weight) at M 2–64; N 2624 × K 6144 (32.24 MB) at M 2, 4, 8, 64", date: "2026-11"}
---

# bf16 GEMM at M ≤ 64 in plain Triton (N 6144 × K 2048, N 2624 × K 6144)

Two plain `@triton.jit` kernels, one per weight shape, of the library of
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md) (with [cases/rmsnorm_triton_hidden6144](rmsnorm_triton_hidden6144.md)'s
two norms, its four `@triton.jit` kernels). Explained in [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md);
[triton/authoring](../triton/authoring.md) §2; what Triton 3.8.0 compiles them to: [triton/gemm](../triton/gemm.md) §9.

| File under `sources/bf16_triton_small_m/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Triton, N 6144 × K 2048, m 2–64 (6 sizes) | 201 |

The N 2624 × K 6144 kernel is not carried: § Code 1, 2, 4 hold its code.

## Applies when

- `out = a @ b.T`, `a` (M, K) and `b` (N, K) bf16, row-major, not preshuffled, no bias, bf16 `out`, at N 6144 × K
  2048 (25 MB) or N 2624 × K 6144 (32 MB), GLM-5.2's output and QKV projections (FlyDSL kernels for both:
  [cases/bf16_glm52_wide_n](bf16_glm52_wide_n.md)). Baseline: aiter's tuned `gemm_a16w16`.
- M 2, 4, 8, 16, 32, 64 at N 6144 × K 2048; 2, 4, 8, 64 at N 2624 × K 6144. M = 1, N 2624 × K 6144 at M 16 and
  32, and M ≥ 128 are outside these kernels.
- `bitwise`: same bytes run to run, SQNR ≥ 45 dB ([triton/numerics](../triton/numerics.md) §1), so K is split only
  where a second kernel adds the partials in a fixed order ([triton/gemm](../triton/gemm.md) §1, §9). No atomics;
  one output over 50 runs at each size, including the split size *(field, E1)*. A new tile, split or K rotation
  changes bits and stays correct ([triton/numerics](../triton/numerics.md) §8).

## Counter-signals

- **Thinnest: N 2624 × K 6144 M 2, 4, 8 (1.048, 1.070, 1.062), N 6144 × K 2048 M 32 (1.064)** *(field, E2)*.
- **Other languages: time aiter beside any candidate at N 6144 × K 2048, M 1–32.** In a 2026-11 reference run the
  FlyDSL kernels were best at M = 1 (1.191 at N 6144 × K 2048, 1.134 at N 2624 × K 6144) and read 0.360–1.045 at
  the Triton sizes *(field, E3)*. As stored since the 2026-12 re-measure: the FlyDSL N 6144 × K 2048 kernel 0.934 at
  M 1 and 0.317–0.845 at M 2–64; `kernel_1.py` 0.91–0.95 at M 2–32 and 1.081 at 64 (this page's own runs read
  otherwise, E2); the N 2624 × K 6144 kernels store no value. By the stored values aiter is fastest at M 1–32.
- **M = 1 was not tuned:** both kernels run a 16-row MFMA tile carrying one row. The FlyDSL kernels took 0.975× the
  Triton time at N 6144 × K 2048 (5.86 against 6.01 µs) and 0.933× at N 2624 × K 6144 (7.27 against 7.79 µs), lower
  in every round *(field, E4)* ([triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §7).
- **Host branches reach M that are not sizes:** an M between sizes takes the next threshold's branch, M = 1 the
  M ≤ 16 branch with its own `BLOCK_K` (§ Code 6); N 2624 × K 6144 at M = 16 and 17–63 take the no-split and split
  branches, not tuned there (M = 32 never; M = 16 only on copies, [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §6).
- **Nothing guards M > 64 or another shape:** at M = 96 and 128 both ran but left rows above 63 uncomputed, and the
  reduce read unwritten scratch rows ([triton/gemm](../triton/gemm.md) §9); neither host asserts the shape
  ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §1); at another N `kernel_1.py`'s remaps
  need not be permutations (§ Code 3).
- **`.cg` and the XCD remap pay behind a flush and cost with a warm weight.** Without `.cg`: 1.1–3.4% more time
  flushed (no stable difference at N 6144 × K 2048, M = 32) but 0.58–0.95× the time when calls re-read the weight, 1 run
  *(field, E5)*. Program order instead of the remap: up to 1.8% more flushed, but 5–16% less at N 6144 × K 2048,
  M ≤ 16 with a warm weight, 1 run *(field, E6)*. The ruler flushes before each call ([triton/tuning](../triton/tuning.md) §1).
- **The split's reduce is a second launch:** at N 2624 × K 6144, M = 64 the call read 12.49–12.65 µs *(field, E7)*,
  4.2 µs more than its GEMM alone under Kineto (that timer's per-kernel cost) *(field, E8)* and 1.87 µs more under a
  device-graph event timer *(field, E9)* ([triton/authoring](../triton/authoring.md) §7); the ruler's timer since it
  signals only the timed kernels reads an empty kernel at about 2.2 µs (`../pitfalls/profiled_timer_floor.md` E9).
  Its XCD runs (30 or 31 tiles) cross the 41-tile splits: five XCDs straddle two (computed;
  [triton/gemm](../triton/gemm.md) §9).

## Mechanism

One workgroup per N tile (192 at N 6144 × K 2048, 164 at N 2624 × K 6144) over all rows of `a` (one M tile of 16,
32 or 64 rows), all of K (a sixth at N 2624 × K 6144, M 64), fp32 `tl.dot`, one store: the weight is read once by
construction ([triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §1), in the layout `tl.dot` takes, with
`.cg` (§ Code 1). Split 6 at M 64 was the fastest of seven split counts, split 4 at 1.11–1.15× its time
([triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §6).

| Shape | M | Tile M × N, `BLOCK_K` | Workgroups × warps | N tiles per XCD | K phase | Launches |
|---|---|---|---|---|---|---|
| N 6144 × K 2048 | 2, 4, 8, 16 | 16 × 32, 256 | 192 × 2 | one run of 24 | none | 1 |
| | 32 | 32 × 32, 64 | 192 × 4 | 3 runs of 8 | `KROT` 1 | 1 |
| | 64 | 64 × 32, 256 | 192 × 4 | 3 runs of 8 | `KROT` 1 | 1 |
| N 2624 × K 6144 | 2, 4, 8 | 16 × 16, 512 | 164 × 4 | one run of 20 or 21 | `KROT` 1 | 1 |
| | 64 | 64 × 64, 128, K split 6 | 246 × 8, then reduce 164 × 4 | one run of 30 or 31 | `KROT` 0 | 2 |

- **Sizes by host branches on M** in a `@functools.cache` compile function (§ Code 6); M is a runtime argument,
  so M = 2, 4, 8 share one binary ([triton/gemm](../triton/gemm.md) §9).
- **K phase:** where `KROT` is 1 a workgroup starts its K walk at step `(pid // NXCD) % n_kb` (`pid` before the
  remap). `KROT = 0` took 11.6% more at N 6144 × K 2048, M 64, 1.1% at M 32, 1.6–2.4% at N 2624 × K 6144, M 2–8;
  `KROT = 1` at N 2624 × K 6144, M 64 took 0.4% more, inside its A/A threshold *(field, E10)*.
- **`num_stages = 3` on every GEMM launch** pipelines `tl.dot` with direct-to-LDS copies (none at `num_stages=1`,
  [triton/gemm](../triton/gemm.md) §9). With 1: 2.2–2.3× the time on N 2624 × K 6144's M ≤ 16 launch (18.33–18.61
  against 7.97–8.36 µs) *(field, E11)*, and 1.533–1.625× on N 6144 × K 2048 at M 2–16 *(field, E13)*
  ([triton/authoring](../triton/authoring.md) §2).
- **Warps beyond the tile replicate it:** N 2624 × K 6144, M ≤ 8, 16 × 16 on 4 warps is `warpsPerCTA = [4, 1]`,
  every wave issuing all 192 MFMAs: copy bandwidth, not MFMA parallelism (kept, not separated).
- **Resources** *(field, E14)*: 7 compiled kernels, `num_warps` 2, 4 or 8, `waves_per_eu` 2 in 6, VGPR 26–106, LDS
  up to about 148 KiB, `v_mfma_f32_16x16x32_bf16`; every kernel but the split-K reduce holds `buffer_load_dwordx4 … lds`.

## Code

### 1. The weight tile loaded as `[BLOCK_K, BLOCK_N]`, with no `tl.trans` (N 2624 × K 6144)

The N 2624 × K 6144 kernel's GEMM function (all four sizes) builds the `[BLOCK_K, BLOCK_N]` tile of a row-major
(N, K) weight directly, so `tl.dot(a, b)` needs no `tl.trans`, and loads it `.cg`. `pid_k` is the K split, `kphase`
the first step of this workgroup's K walk, `EVEN_M` set when M fills the tile.

```python
offs_m = tl.arange(0, BLOCK_M)
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
offs_k = tl.arange(0, BLOCK_K)
row_ok = offs_m[:, None] < M
a_offs = offs_m[:, None] * K + offs_k[None, :] + pid_k * k_chunk
b_offs = offs_k[:, None] + offs_n[None, :] * K + pid_k * k_chunk  # [BLOCK_K, BLOCK_N], as tl.dot takes it
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for i in tl.range(0, n_kb):
    kb = ((i + kphase) % n_kb) * BLOCK_K
    if EVEN_M:
        a = tl.load((A + kb) + a_offs)
    else:
        a = tl.load((A + kb) + a_offs, mask=row_ok, other=0.0)
    b = tl.load((B + kb) + b_offs, cache_modifier=".cg")
    acc = tl.dot(a, b, acc=acc)
```

Not this: `[BLOCK_N, BLOCK_K]` and `tl.trans`: 12 and 16 `ds_bpermute_b32` against 0 *(field, E15)*, 1.09–1.17× the
time at M 2–8 and 1.01× at M 64 *(field, E16, E15)*. [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §2.

### 2. An XCD remap that is a permutation for any grid size (N 2624 × K 6144)

`per` tiles on the first `tall` XCDs, `per - 1` on the rest; `GRID` 164 at M ≤ 8, 246 at M 64. It relies on
workgroup `i` running on XCD `i % 8` on the default stream *(field, E17)* (a new stream rotates the index by a
constant). Enumerated, a permutation for every grid of 1–4096 tiles.

```python
@triton.jit
def _xcd_remap(pid, GRID: tl.constexpr, NXCD: tl.constexpr):
    per: tl.constexpr = (GRID + NXCD - 1) // NXCD
    tall: tl.constexpr = GRID % NXCD if GRID % NXCD else NXCD
    xcd = pid % NXCD
    local = pid // NXCD
    if xcd < tall:
        tile = xcd * per + local
    else:
        tile = tall * per + (xcd - tall) * (per - 1) + local
    return tile
```

Not this: `tile = xcd * (GRID // 8) + local` on a grid 8 does not divide: on 164 tiles at M 8 it skipped tiles
160–163 (columns 2560–2623 stayed NaN) and computed four tiles twice, yet timed 0.999× and 0.993× *(field, E18)*:
timing does not flag unwritten tiles. [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §3.

### 3. Runs of N tiles per XCD on a 192-tile grid (N 6144 × K 2048)

`kernel_1.py`: the M ≤ 16 function's remap at line 45 (one run of 24 per XCD); the M 32/64 function's at line 91
(runs of `CHUNK` 8, 3 per XCD), its K phase taken from the unmapped pid at line 90.

```python
    pid = (pid % NXCD) * (N_TILES // NXCD) + (pid // NXCD)
    kphase = ((pid // NXCD) * KROT) & (n_kb - 1)
    pid = (local // CHUNK) * blk + (pid % NXCD) * CHUNK + (local % CHUNK)
```

Not this: either remap on 164 tiles: neither is a permutation (the `CHUNK` remap misses 12 tiles and sends 12
programs past the grid). Check bijectivity per grid size. [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §3.

### 4. Split-K into fp32 scratch and a fixed-order reduce kernel (N 2624 × K 6144, M 64)

At M 64, 41 N tiles × 6 splits = 246 workgroups each store an fp32 partial into plane `pid_k` of a `[split][m][n]`
scratch; a second kernel adds planes 0 to 5 in order and rounds to bf16 once. With one split the GEMM rounds and
stores to the output, which the host passes as `W`. The host helper (cached per operand shapes) launches the
reduce with 1024 outputs a program and returns the scratch size; the host entry allocates it per call with
`torch.empty`, every element written by the GEMM before the reduce reads it.

```python
if SPLIT_K == 1:
    c_ptrs = W + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(W.dtype.element_ty), mask=row_ok)
else:
    w_ptrs = W + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(w_ptrs, acc, mask=row_ok)

@triton.jit
def _reduce_kernel(W, C, TOTAL, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < TOTAL
    acc = tl.load(W + offs, mask=ok, other=0.0, cache_modifier=".cg")
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(W + s * TOTAL + offs, mask=ok, other=0.0, cache_modifier=".cg")
    tl.store(C + offs, acc.to(C.dtype.element_ty), mask=ok)
```

Not this: a float atomic add of each split into `out`: on a test GEMM of these M 64 shapes, 100 different outputs in
100 runs, the fixed-order reduce one, bit-equal to a sequential sum *(field, E1)*
([triton/numerics](../triton/numerics.md) §8). [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §6.

### 5. The launch options, kept and not separated (N 6144 × K 2048, M 32)

`kernel_1.py`, the 16 < M ≤ 32 launch from line 149: 32-row tile, `BLOCK_K` 64, `CHUNK` 8, `KROT` 1, `UNROLL` 4;
`waves_per_eu = 2`, `num_stages = 3` on every GEMM launch, `matrix_instr_nonkdim = 16` on all but the M ≤ 16 one.
Only `num_stages` was timed alone: 1 in place of 3 on all three of this kernel's launches took 3.246–3.258× the time at M 32 and 1.469–1.473× at M 64
*(field, E28)*. `schedule_hint` does nothing on Triton 3.8.0 (S1; byte-identical AMDGCN *(field, E19)*), and at
k 2048 the K loop is fully unrolled (64 MFMAs) with `UNROLL` 4 or 1 *(field, E21)*. To keep 3.7.0's `iterative-ilp`
scheduler on 3.8.0 pass `llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]` *(field, E19)* and refuse
Triton older than 3.8 ([triton/tuning](../triton/tuning.md) §9).

```python
                UNROLL=4,
                KROT=1,
                num_warps=4,
                num_stages=3,
                waves_per_eu=2,
                matrix_instr_nonkdim=16,
                schedule_hint="memory-bound-attention",
```

[triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §9.

### 6. A `@functools.cache` compile function that returns the launch closure (N 6144 × K 2048)

`kernel_1.py`, `_launch_for` from line 116, `run` at line 199: host branches on M pick the function, constexprs and
options once per (a_shape, b_shape); M is passed at run time; `block_k` 512 serves M = 1. The cache holds compiled
code and constants, no scratch (a cached workspace is § Code 7's counter-example).

```python
@functools.cache
def _launch_for(a_shape, b_shape):
    m, k = a_shape
    n = b_shape[0]
    grid = (n // 32,)
    if m <= 16:
        even_m = m == 16
        block_k = 512 if m == 1 else 256
```

Not this: `@triton.autotune` or `@triton.heuristics`: an autotuner times its configurations at a key's first miss
per process, so its pick among equal-cost ones is a timing artifact: 16 processes split 10 and 6 between two
*(field, E22)*. [triton/authoring](../triton/authoring.md) §5.

### 7. Not this: a split-K workspace cached per (device, stream) (another kernel: N 32 × K 6144, M 6–96)

From a third Triton bf16 GEMM, N 32 × K 6144 at M 6–96, which folds its K split in one launch (last split to count
in adds in order, [gemm/wait_free_fold](../gemm/wait_free_fold.md)). It keeps partials and counters in a
`functools.cache` keyed on device and current stream. Under capture the key is the one capture stream per process,
so concurrent replays share them: 30–33 of 400 outputs wrong beside eager calls, 164–214 of 400 with two graphs on
two streams (relative error up to 2.2); eager calls gave none *(field, E24)*. Use scratch each call owns (§ Code 4).
Allocating and zeroing per captured call fixed it, but the captured zeroing runs on every replay: 0.77–1.10 over
aiter against 1.33–1.95 with the cached workspace *(field, E25)*; a slice of a region zeroed once before capture was not tested.

```python
@functools.cache
def _workspace(device, stream):
    p = torch.empty(_MAX_PART, device=device, dtype=torch.float32)
    cnt = torch.zeros(_MAX_TILES, device=device, dtype=torch.int32)
    return p, cnt
```

## Result

Speedup over aiter's `gemm_a16w16` per size *(field, E2)*, 1.048–1.292 *(field, E26)*; call time on Kineto over 4
runs beside a plain read of the weight *(field, E7)*. Earlier ruler: 1.09–1.31, 1.085–1.106, 1.236 *(field, E27)*;
another run: [cases/bf16_glm52_wide_n](bf16_glm52_wide_n.md); the ruler: [triton/tuning](../triton/tuning.md) §1.

| | M 2 | 4 | 8 | 16 | 32 | 64 | Read of the weight |
|---|---|---|---|---|---|---|---|
| N 6144 × K 2048 | 1.116 | 1.129 | 1.292 | 1.138 | 1.064 | 1.116 | |
| µs | 5.94–6.38 (M 2–16) | | | | 7.16–7.22 | 8.53–8.56 | 5.53–5.61 |
| N 2624 × K 6144 | 1.048 | 1.070 | 1.062 | no kernel | no kernel | 1.174 | |
| µs | 7.98–8.40 (M 2–8) | | | | | 12.49–12.65 | 6.90–7.02 |

## Evidence

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, repeated calls compared bitwise] the N 6144 × K 2048 kernel at m = 2 – 64 and the N 2624 × K 6144 kernel at m = 2, 4, 8: one distinct output in 50 runs at each of the 9 sizes, inside the accuracy bound, 0 atomics in the sources; a test GEMM with 6 fp32 partial planes [6, 64, 2624] summed in split order by a second kernel: one output in 100 runs, bit-equal to the sequential sum (reverse order differs in 90,596 values), a float-atomic K split 100 distinct outputs in 100 runs; the N 2624 × K 6144 kernel itself at m = 64: one output in 50 runs; captured into a CUDA graph and timed there at m = 64 with its per-call scratch, no finding other than speed
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per value, the ruler (Kineto), speedups as [triton/tuning](../triton/tuning.md) §1 defines them, against aiter's `gemm_a8w8_blockscale` for the fp8 block-scaled GEMMs and `gemm_a16w16` for bf16] one measurement per size, from five measurement runs: n3072 m = 1, 2, 4, 8, 16, 32, 128: 1.429, 1.397, 1.307, 1.435, 1.406, 1.418, 1.477 and n7168 m = 1, 2, 8, 16: 1.664, 1.811, 1.840, 1.725 (one run); n3072 m = 64, 256, 8193: 1.412, 1.199, 1.486, N 2624 × K 6144 m = 2, 4, 8, 64: 1.048, 1.070, 1.062, 1.174 and N 6144 × K 2048 m = 2, 4, 8, 16, 32, 64: 1.116, 1.129, 1.292, 1.138, 1.064, 1.116 (a second); n3072 m = 6144, 8192: 1.246, 1.298 (a third); n3072 m = 1024, 2048, 4096: 1.191, 1.339, 1.356 and n7168 m = 32, 64, 128, 256: 1.759, 1.488, 1.114, 1.138 (a fourth); n7168 m = 4: 1.679 (a fifth); a later run read n7168 m = 1 at 1.728
- E3 [2026-11, gfx950 (MI355X), FlyDSL ? and HIP kernels beside Triton 3.8.0 ones, N=1, a reference run of the ruler, stored speedup against the op's baseline] one run: the FlyDSL bf16 GEMM N 6144 × K 2048 M 1 1.191, M 2, 4, 8, 16, 32, 64 1.045, 0.403, 0.445, 0.392, 0.361, 0.360, M 128–4096 0.450–0.864; the FlyDSL bf16 GEMM N 2624 × K 6144 M 1 1.134, M 2, 4, 8, 16, 32, 64 0.420, 0.415, 0.419, 0.396, 0.410, 0.553, M 128–4096 0.623–0.998; the HIP add + RMSNorm (hidden size 6144) 1.038 at 32 tokens, 1.067 at 128, 1.040–1.072 at 512–8192; the Triton add + RMSNorm 1.035 at 32, 1.062 at 128
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (Kineto), 4 alternated rounds per arm; GEMV against MFMA under the same timer, 5 alternated rounds] the N 6144 × K 2048 and N 2624 × K 6144 Triton kernels run at m = 1 and 2 against FlyDSL kernels for N 6144 × K 2048 and N 2624 × K 6144 run at m = 1, 2: FlyDSL / Triton time at m = 1 0.9754 (5.86 against 6.01 µs; pairs 0.973–0.979) and 0.9332 (7.27 against 7.79 µs; pairs 0.926–0.944), FlyDSL lower in every round; at m = 2 Triton / FlyDSL 0.9167 at the N 6144 × K 2048 shape (5.97 against 6.51 µs) and 0.40 at the N 2624 × K 6144 shape (8.03–8.05 against 19.98–20.09 µs per round); a plain-Triton GEMV (fp32 `tl.sum` over all K, `.cg` on B, six (BN, BK) tiles) against the 16-row MFMA tile at m = 1 on five shapes: best GEMV / best MFMA 0.972 at N 6144 × K 2048, 1.174 at (2624, 6144), 1.049 at (4096, 2048), 1.090 at (2048, 7168), 1.019 at (6144, 4096), max error 3.5e-03
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, CUDA events, median of 40 calls × 15 rounds; cold: a 1 GiB flush before each call; warm: one call after the flush, then a spin kernel before each call; graph: 20 back-to-back calls] the two kernels without `cache_modifier=".cg"` on the B load, time over the kernels with it, N 6144 × K 2048 m = 2–64 and N 2624 × K 6144 m = 2, 4, 8, 64: cold 1.011–1.034 (N 6144 × K 2048 m = 32 1.000, not stable), warm 0.728–0.947, graph 0.585–0.875
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the three timers of E5] the two kernels with program order (`pid = raw`) in place of the XCD remap, time over the remapped kernels: cold at most 1.018 (N 6144 × K 2048 m = 2–64, N 2624 × K 6144 m = 2, 4, 8, 64); N 6144 × K 2048 m = 2, 4, 8, 16 warm 0.913–0.949, graph 0.838–0.910
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler's timer (Kineto), in runs of the ruler for the GEMMs; a Gluon read-and-sum of the same bytes under the same timer for the plain read] over 4 runs: N 6144 × K 2048 (25.17 MB weight) at m = 2–16 5.94–6.38 µs (3.95–4.23 TB/s), m = 32 7.16–7.22, m = 64 8.53–8.56 µs, plain read 5.53–5.61 µs (4.48–4.55 TB/s); N 2624 × K 6144 (32.24 MB) at m = 2–8 7.98–8.40 µs, m = 64 12.49–12.65 µs, plain read 6.90–7.02 µs; m = 64 over the same run's read 1.52–1.54 (N 6144 × K 2048) and 1.78–1.83 (N 2624 × K 6144). Two of the runs per m: N 6144 × K 2048 m = 2, 4, 8, 16, 32, 64 5.95 / 5.98, 5.98 / 5.98, 6.05 / 6.07, 6.36 / 6.34, 7.21 / 7.19, 8.56 / 8.54 µs, read 5.61 / 5.59; N 2624 × K 6144 m = 2, 4, 8, 64 8.03 / 8.01, 8.12 / 8.09, 8.39 / 8.35, 12.49 / 12.62 µs, read 7.02 / 6.97
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (Kineto), median of 3; Kineto trace of a graph replay for the kernel list] the N 2624 × K 6144 kernel at m = 64: whole call 12.57 µs, its GEMM kernel alone 8.374 µs, difference 4.2 µs; the replay runs the GEMM kernel and the reduce kernel at m = 64, the GEMM kernel only at m = 2
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run, one size, bf16, preallocated device graphs timed by events, 1 GiB flush outside each event window; confirmation by 99 % family-corrected paired-log Student-t intervals against the larger of the local and global A/A floors plus the AB/BA order gap] (M, N, K) = (64, 2624, 6144), `BLOCK_M` 64, `BLOCK_K` 128, `KROT` 0, 8 warps, 3 stages, `waves_per_eu` 2: all 21 split × `BLOCK_N` configurations accurate on 3 seeds and byte-identical over 100 repeats; competitor / split 6 (`BLOCK_N` 64) time 1.744 / 1.242 / 1.085 / 1.215 / 1.178 for splits 1 / 2 / 3 / 8 / 12, 1.095 (1.068–1.123) for split 4, unresolved; split 6 whole / partial 16.140 / 14.273 µs, difference 1.868 µs (1.466–2.269); clocks and package versions not recorded (plain-Triton copies of the N 2624 × K 6144 kernel)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the ruler's timer (rocprofiler-sdk), 30 random-order rounds] each kernel's `KROT` flipped, outputs within the accuracy bound, flipped over unflipped time: N 6144 × K 2048, 1 → 0: 1.116 at m = 64, 1.011 at m = 32; N 2624 × K 6144, 1 → 0: 1.016, 1.024, 1.019 at m = 2, 4, 8; m = 64, 0 → 1: 1.004, under that size's A/A threshold of 1.7 %
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 (the toy MoE and phase launches N=4), Gluon kernels in CUDA graphs: a split reduction of 16 splits × 16384 fp32 outputs, 200 replays per arm, compared bitwise with a partial + merge launch pair; one stream writing a 16,777,216-float region, reading it last, then overwriting it, 20 eager calls and 20 replays; the ruler on one GPU, a kernel (A) and a copy with one change (B) alternated, 4 runs per arm, median kernel time; a Gluon stream reading a 1 GiB bf16 tensor, timed with CUDA events; small Triton kernels timed as a CUDA graph replayed back to back (wall time) and by the ruler's timer (Kineto)] fold with its counter zeroed earlier in the same graph: 200 of 200 replays equal with `acq_rel` and 200 of 200 with `relaxed`, whose scratch the reference replay had just filled with the same partials (E12); without the zeroing node wrong from the second replay on, 199 of 199; replay time 76.73 µs (zero + fold) against 7.6 µs (partial + merge); the last reader saw the values from before the overwrite in 20 of 20 eager calls and 20 of 20 replays; the N 2624 × K 6144 bf16 GEMM with `num_stages` 3 → 1 on the m ≤ 16 launch, A against B at m = 2, 4, 8: 7.97, 8.11, 8.35 against 18.34, 18.43, 18.49 µs; 8.03, 8.13, 8.36 against 18.45, 18.53, 18.61 µs; 8.00, 8.08, 8.34 against 18.33, 18.43, 18.49 µs; speedup B/A 0.433–0.453 (2.21–2.30× the time), the unchanged m = 64 launch 1.003, 1.000, 0.9948, both arms accurate in every run; the stream at 96 programs × 4 warps with one 16-byte load per lane in flight (0.375 MB) against eight (3 MB): 885.2 against 3995, 876 against 3945, 885.9 against 3985 GB/s; a toy decode MoE (32 experts, top-4, hidden 256, intermediate 128, 2 tokens) recomputing top-k in its 40 consumer programs against a selection launch, the other two fusions on in both arms, same output (relative L2 0): 9.67 / 9.69 against 11.41 / 12.76, 9.89 / 9.52 against 11.13 / 12.75, 9.67 / 9.78 against 11.47 / 12.68, 9.875 / 9.793 against 11.621 / 13.193 µs (replayed / the ruler's timer); removing one of two elementwise phase launches saved 1.15, 1.87, 1.79; 1.61, 1.88, 1.80; 1.84, 1.74, 1.76; −0.102, 1.587, 0.325 µs of replay time at 16384, 131072, 1048576 elements, outputs equal, and 4.19, 4.19, 4.17, 4.17 µs on the ruler's timer at 131072 elements (the N 2624 × K 6144 bf16 GEMM and probe kernels)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, Gluon fold kernels in CUDA graphs, 3000 replays per arm and size, the partials set to NaN before every replay, counters zeroed by an earlier node] 8 and 32 splits × 16384 and 262144 fp32 outputs: `relaxed` 3000 of 3000 replays wrong at each size, `acq_rel` and `relaxed` with `.wt` partial stores 0 of 3000; one `buffer_wbl2` and one `buffer_inv` in each `acq_rel` fold, none in the `relaxed` ones (Gluon fold probes)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler on one GPU: `num_stages` A/B 4 runs per arm, the Gluon bf16 GEMM skeleton of [triton/authoring](../triton/authoring.md) §10 against the plain-Triton N 6144 × K 2048 GEMM and the skeleton with one-step K prefetch 3 runs per arm in a fixed order; Gluon fp8 GEMMs against aiter's plain-Triton kernel in 5 flushed graph rounds in one process; the skeleton's direct calls against the op's reference, 20 eager calls, 20 replays and a second process per input] fewer stages: the N 6144 × K 2048 bf16 GEMM at m = 2, 4, 8, 16 1.533–1.625× slower, RMSNorm at 1024, 2048, 4096 tokens 1.047–1.120×, 1.092–1.095×, 1.051–1.052× slower; unshuffled E4M3 fp8 GEMMs with fp32 block scales (N 3072, K 1536) at m = 2, 8, 16 0.777–0.781×, 0.755–0.764×, 0.759–0.768× of aiter's time, both within bounds; the skeleton at N 6144, K 2048 and M = 2, 3, 4, 8, 12, 16, 17, 32, 33, 48, 64 with one positive and one signed input each: bitwise stable, 0–1 bf16 ulp on the positive input, 0.960–0.984 of the bound on the signed one, 8192 B of `metadata.shared` passed at every launch while the amdgcn's group segment read 0; checked and timed at m = 2, 4, 8, 16, 32, 64: no correctness, build or capture failure, all six sizes in each of 3 runs at speedup 0.373–0.434 over the baseline; 2.882–3.158× the time of the plain-Triton N 6144 × K 2048 GEMM at m = 2, 4, 8, 16, and 1.695–1.729× faster with one-step K prefetch
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, each with its own `TRITON_CACHE_DIR`, on 4 GPUs; the cached `.amdgcn` and `.json` read] `num_warps`, `waves_per_eu`, VGPR (`.vgpr_count`, AGPRs included), AGPR, LDS, spills, MFMA opcodes and the count of every opcode (loads, stores and atomics included, buffer loads into LDS apart) of every kernel function of the library (a `@gluon.jit` or `@triton.jit` def of a kernel's sources) compiled while running each of the library's 154 kernels once: 897 compiled-cache records among 1709 compiled kernels, one per compilation, not deduplicated; N 3072 fp8 GEMM LDS 9, 9, 12, 36, 48, 49 KiB at M 1, 2, 4, 8, 16, 32; N 7168 at M 16, 32, 64 64.0, 66.1, 72.0 KiB; MM64-FP4 at 2048, 4096, 6144, 8192, 16384 tokens: 0 atomic instructions (global, buffer, flat, ds), popcounts (`s_bcnt`) 4, 2, 4, 8, 8; every GDN prefill kernel (26) holds `v_mfma_f32_16x16x32_bf16` and `v_mfma_f32_16x16x4_f32`; 45 GDN decode compiled kernels, 0 MFMA; RMSNorm loads with the nt bit, stores sc0 sc1 only, 16 B of LDS (all 154 Triton kernels)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the ruler's timer (rocprofiler-sdk), 30 random-order rounds; ISA of the kernels the N 2624 × K 6144 kernel launches] the N 2624 × K 6144 kernel with B loaded as `[BLOCK_N, BLOCK_K]` and `tl.trans` against its direct tile: time ratio 1.155, 1.148, 1.087, 1.009 at m = 2, 4, 8, 64; `ds_bpermute_b32` 12 (m = 2, 4, 8 tile) and 16 (m = 64 tile) against 0; at m = 2, 4, 8, 48 against 192 `v_mfma_f32_16x16x32_bf16` and one loop back-branch against none
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, A/B on the ruler's timer (Kineto), 4 alternated rounds; ISA of a stand-alone `tl.dot` test kernel with the two tiers' tile sizes, not of the N 2624 × K 6144 kernel] the N 2624 × K 6144 kernel with B loaded as `[BLOCK_N, BLOCK_K]` and `tl.trans` against its direct tile: time ratio 1.172, 1.163, 1.121, 1.009 at m = 2, 4, 8, 64; the test kernel with B loaded the same two ways, 16 × 16 × 512 tile, 2 warps: 509 against 350 instructions (16 against 0 `ds_bpermute_b32`); 64 × 64 × 128 tile, 8 warps: 331 against 261 (6 against 0)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, XCC and CU ids read from the hardware in each workgroup, launched on the default stream] XCD = workgroup id % 8 with no mismatch on 1-D grids of 8, 100, 2048 and 4096 workgroups and on 6 multi-axis grids (3 launches each), and with offset 0 in 5 further launches of 4096, in each of 3 runs; 256 CUs (`multi_processor_count`, and 32 distinct CU ids on each of 8 XCCs) in each run; the N 2624 × K 6144 kernel's m ≤ 16 grid read from its source: 164
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, CUDA events over 20 back-to-back calls (no flush), median of 9, 5 alternated rounds] the N 2624 × K 6144 kernel at m = 8 with the remap `xcd * (GRID // 8) + local` on 164 tiles: columns 2560 – 2623 NaN in all 8 rows, bitwise equal elsewhere; broken remap / the kernel's own remap 11.93 / 11.94 µs (0.999×; round ranges 11.90 – 12.05 and 11.88 – 12.53), the other run 12.59 / 12.69 µs (0.993×; 12.53 – 12.73 and 12.55 – 12.72)
- E19 [2026-11, gfx950 (offline), Triton 3.8.0 and 3.7.0, N=4, offline compiles of the two kernels] the m = 1 tiles (`BLOCK_M` 16) compiled with M a runtime i32 and `matrix_instr_nonkdim` 16 on both, not as the kernels' launches call them at m = 1 (E20): 64 (N 6144 × K 2048) and 48 (N 2624 × K 6144) `v_mfma_f32_16x16x32_bf16`, 0 `v_dot2`, in each of 4 runs; the N 6144 × K 2048 kernel's m = 32 kernel on 3.8.0 with and without `schedule_hint="memory-bound-attention"`: byte-identical AMDGCN; on 3.7.0 (3.7.0+gitb4e20bbe.rocm7.14.0a20260608) the hinted LLIR differs only in `"amdgpu-sched-strategy"="iterative-ilp"`, the TTGIR is identical and the AMDGCN differs; `llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]` gives that attribute on 3.8.0 and none on 3.7.0
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=2, the `.amdgcn` of the JIT entry each call compiled; the ruler's timer (rocprofiler-sdk), 30 random-order rounds] the kernels' launches at m = 1 compile M as the constant 1: the N 2624 × K 6144 kernel 192 `v_mfma_f32_16x16x32_bf16` with no loop back-branch, the N 6144 × K 2048 kernel 64, 0 `v_dot2` in both; the N 2624 × K 6144 kernel with `do_not_specialize=['M']`: 48 with one back-branch, outputs bitwise equal, 1.077× the specialized time
- E21 [2026-11, gfx950 (offline), Triton 3.8.0, N=1, compiled-kernel census of an offline build] the N 6144 × K 2048 kernel's m = 32 kernel (`BLOCK_M` 32, `BLOCK_N` 32, `BLOCK_K` 64, k 2048, 4 warps) built with `UNROLL` 4 and 1: 64 `v_mfma` in each, no backward branch in either
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, CUDA-graph captures and JIT probes on one GPU, with a tripwire on `JITFunction._do_compile` during each capture; the captured checks of E23 on an RMSNorm copy whose JIT key changed per call; an autotuner probe in 16 fresh processes] a constexpr warmed at 16 and launched at 32 inside a capture compiled there with one `_do_compile` call, and the tripwire raised "compiled in the capture"; the RMSNorm copy failed at every size; two fresh processes sharing a warm `TRITON_CACHE_DIR` each called `_do_compile` once (first launches 0.5631 s and 0.001563 s); an autotuner with two equal-cost configurations, listed in alternating order, timed both at its first call and neither afterwards in each of 16 processes run four at a time, 6 picking the first-listed configuration and 10 the second; a `torch.empty` tensor allocated in a capture kept its address over 3 replays and held the third replay's values; `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()` and `torch.nonzero`, each called alone on a CUDA tensor in a fresh process, failed the capture (a plain-Triton RMSNorm copy and probe kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the two-phase grid N=4), launches of small Gluon probe kernels with the binaries counted in the JIT cache; planted copies on one GPU checked against the op's reference in captured graphs with poisoned outputs (a first capture and two replays with new inputs, fresh captures per input set, a repeat, a check after the timing) and timed by the ruler, and direct calls against the op's reference; two toy Triton elementwise phases of 131072 elements as two launches and as one grid split by program id, timed as a CUDA graph replayed back to back (wall time) and by the ruler's timer (Kineto)] `INSTR=[16, 16, 32]` as a constexpr failed at the launch with `unhashable type: 'list'` while `triton.compile` of the same kernel succeeded, and a tuple launched; scales 0.5, 1e-6, 3.0, 2^-20 with flags True and False: 1 binary; a 1 KiB view at offset 0 of a 4 KiB buffer got `tt.divisibility = 16` and `tt.pointer_range = 32`, at offset 8 only the range, a 2 GiB + 16 KiB tensor only the divisibility, 3 binaries, `is_within_2gb` called twice per launch of a two-tensor kernel, cache hits included; an RMSNorm copy with `epsilon` hard-coded to 1e-5 passed every check at its sizes, and called with `epsilon` 1e-3 on 64 × 6144 inputs scaled by 0.01 had a maximum relative error of 2.235, the original kernel 0; a copy of an fp8 GEMM (N 3072, m = 16) storing 8 of its 16 rows: wrong values at the first capture with 24576 = 8 × 3072 non-finite mismatches, the original none (one run); the poison filled uint8, int32 and fp4 outputs with 0xFF bytes, fp32 and bf16 with NaN; a `run` keeping its first output in a module-level dict passed a source scan and gave wrong values at the first capture, the fresh captures, the repeat and the check after the timing; a math error: wrong values at the captures and after the timing; a changed reduction order: the same in one run, only a slower time in the other; state kept across calls: wrong values after the timing only; no difference between repeated runs in any; the two phases as one grid 6.33 / 4.30, 5.66 / 4.38, 5.66 / 4.33, 9.191 / 4.443 µs (replayed / the ruler's timer) against two launches 7.42 / 8.49, 7.39 / 8.57, 7.43 / 8.50, 8.471 / 8.610 µs, replay ratio 0.854, 0.766, 0.762, 1.085, outputs equal in every run (copies of a plain-Triton RMSNorm at hidden 6144 and of an fp8 GEMM, probe kernels)
- E24 [2026-11, gfx950 (MI355X), Triton of the sglang 0.5.22 image (no FlyDSL kernel), N=400 outputs per m and arm (200 rounds of one call on each of two streams), 2000 calls per m beside the matmul process; each output against fp32 `a @ bᵀ` (wrong: non-finite or relative max error > 2e-2) and bit for bit against a serial call; counters zeroed before each arm] a split-K kernel with the cached workspace at m 6–96: eager calls on a capture stream alternating with replays, on another stream, of a graph captured on it: 30–33 wrong of 400; two graphs captured on that one stream, replayed on two streams: 164–214 wrong of 400, worst relative error 2.2; eager on one stream, eager on two streams, and beside a second process running bf16 8192 × 8192 matmuls on the same GPU: 0 wrong (bf16 GEMM n32 k6144, Triton)
- E25 [2026-11, gfx950 (MI355X), Triton of the sglang 0.5.22 image (no FlyDSL kernel), N=1 run per build, lower-bound speedup over aiter's tuned bf16 GEMM per size, one MI355X] the kernel of E24 at m 6–96 with the cached workspace 1.33–1.95 per size; a copy that allocates and zeroes the partials and counters for each call made under capture and keeps them for that graph's replays 0.77–1.10, with 0 wrong outputs in E24's graph arms (bf16 GEMM n32 k6144, Triton)
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] bf16 GEMM at M ≤ 64: lowest 1.048 at N 2624 × K 6144, M 2, highest 1.292 at N 6144 × K 2048, M 8, both in one run
- E27 [2026-10, gfx950 (MI355X), Triton version not recorded, N=?, an earlier form of the ruler: lower bound of the aiter / kernel time ratio over 32 rounds, 8 rotated input sets, graph replay, 1 GiB flush per call] lower bounds against aiter's `gemm_a16w16`: the N 6144 × K 2048 kernel at m = 2–64 1.09–1.31; the N 2624 × K 6144 kernel at m = 2, 4, 8 1.085–1.106, at m = 64 1.236; recorded as ranges only, raw reports not kept
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 for the N 6144 × K 2048 kernel and N=3 for the N 2624 × K 6144 kernel, the ruler (Kineto) on one GPU, the kernel (A) and a copy with `num_stages` 1 in place of 3 (B), 4 runs per arm alternated A, B, A, B, kernel time as the mean of an arm's 4 runs] the N 6144 × K 2048 kernel with all three of its launches changed, B/A time in the 4 pairs: 1.61–1.625 at m = 2, 1.611–1.62 at m = 4, 1.599–1.604 at m = 8, 1.533–1.542 at m = 16, 3.246–3.258 at m = 32 and 1.469–1.473 at m = 64 (A 5.96, 5.97, 6.05, 6.36, 7.18, 8.53 µs against B 9.63, 9.65, 9.69, 9.77, 23.32, 12.55 µs), no accuracy finding in either arm; the N 2624 × K 6144 kernel with only its m ≤ 16 launch changed, A against B at m = 2, 4, 8 in the three runs: 7.97, 8.11, 8.35 against 18.34, 18.43, 18.49 µs; 8.03, 8.13, 8.36 against 18.45, 18.53, 18.61 µs; 8.00, 8.08, 8.34 against 18.33, 18.43, 18.49 µs (2.21–2.30× the time), its unchanged m = 64 launch 1.003, 1.000, 0.9948 in speedup B/A, no accuracy finding in either arm
- S1 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:104 `schedule_hint`: "Experimental; right now no effect", the field (:105) the only mention of `schedule_hint` in Triton 3.8.0's Python
