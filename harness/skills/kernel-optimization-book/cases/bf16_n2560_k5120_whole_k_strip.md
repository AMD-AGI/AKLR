---
title: "bf16 GEMM, N 2560 × K 5120 at m 1–16384: a column strip per workgroup and whole K at small m"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-16", "M 32-1024", "M 2048-16384"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.5.0
basis: measured N=1
measured:
  - {metric: "speedup over hipBLASLt (torch.matmul), each kept kernel timed beside the baseline in one process on the graph timer with the cache flushed, 8 paired rounds, per size", value: "1.61–1.66 at m 1–8; 1.29–1.44 at m 16–128; 1.05–1.20 at m 256–2048; 0.95–1.03 at m 4096–16384", gpu: MI355X, workload: "N 2560 × K 5120, m 1, 2, 4, …, 16384", date: "2026-11-29"}
---

# bf16 GEMM at N 2560, K 5120: a column strip per workgroup and whole K at small m

A FlyDSL kernel for `out = a @ b.T` at N 2560, K 5120, m 1–16384, written from scratch by a forge run with no
book: one tiled builder with a table indexed by m. Its small-m rows are the point: the fastest any run reached at
m 1–8 on this shape (§ Unverified records).

## Applies when

- A bf16 GEMM whose call at small m streams B once and is bound by how fast the workgroups pull B, not by MFMAs.
- N divides into a column strip per workgroup that gives a whole number of 256-CU rounds (N 2560 / 10 = 256).
- K is long enough that one wave per workgroup can keep a four-stage ring of 512-element K blocks in flight.
- m ≤ 2048: the table's rows up to there are the ones to port (§ Counter-signals for the last row).

## Counter-signals

- **m ≥ 4096: the table's large tiles only tie the baseline; at m 16384 the kernel is 5% slower.** Route those sizes
  to another kernel; do not port the last row (one 256×160 tile a workgroup on 2 × 2 waves, a three-stage ring)
  above m 2048. `../gemm/mainloop.md` §1 has two designs measured on bf16 at N 3072 and N 6144 (aiter's 8-wave two-stage half-tile ping-pong, a four-wave
  one-tile ring with K-start rotation, on 256-row tiles in whole rounds) timed against each other, not hipBLASLt:
  time both beside the baseline at your shape.
- **A strip width that leaves a partial last round**: count workgroups (`../gemm/small_m.md` §3).

## Mechanism

- **m ≤ 8:** each workgroup owns `N_ROWS = 10` output columns of a 16-wide tile, so 2560 / 10 = 256 workgroups cover
  every CU once. One wave per workgroup walks all of K in 512-element blocks through a four-stage LDS ring filled by
  16-byte global-to-LDS DMAs (XOR-swizzled rows), reads fragments up to four K slices ahead (`PF_D = 4`), and loads
  B non-temporal. There is no K split and no reduction across workgroups: each output has one fixed summation
  order, so the result is bitwise deterministic and nothing is kept between calls.
- **Above m 8** (`_CONFIGS`): 10- or 20-column strips to m 64, whole 32×32 tiles to 128, a 40-column strip of a
  64×48 tile on two waves to 256, whole tiles (64×80 to 256×160) on four waves above. The interleaved schedule
  (`SCHED` 2) only at m 513–1024 and m > 2048.
- **A table row is shared by every m up to its bound, not a binary**: `_compiled(m)` builds for the exact m (buffer
  bounds, grid, A DMAs and rows stored follow it), so a build launched at a smaller m would touch rows the tensors
  do not have. Rows past m read zero and store nothing; with one partial tile, A DMAs reaching no row below m are
  not issued (`A_LOADS`), and strip columns past `N_ROWS` get no B DMA (their LDS rows hold stale data, feeding
  only outputs never stored).

## Code

### 1. The per-m table (`_CONFIGS`) and how a row is picked

The kept kernel of round 6 passed the driver's correctness and stress checks (streams limited to 16 and 64 CUs, and
beside a second call on another stream). The book keeps only its table: the run is unverified and has no test case.
To rebuild it, write the strip mainloop from `## Mechanism` with the strip width changed so that N / `N_ROWS` is a
whole number of 256-CU rounds, rows for m ≤ 2048 only, and time it. A delivered column-strip kernel with its whole
source (N 6144, other K): [bf16_small_m_column_strip.md](bf16_small_m_column_strip.md).

```python
# m upper bound -> (BLOCK_M, BLOCK_N, BLOCK_K, STAGES, M waves, N waves, GROUP_M, B non-temporal, unroll by STAGES,
# schedule: 0 = per-slice fenced burst, 2 = DMAs and next-slice reads spread over the MFMAs,
# optional: fenced-schedule fragment prefetch depth in K slices, default 1;
# optional: output columns per workgroup when fewer than BLOCK_N, default BLOCK_N)
_CONFIGS = (
    (8, 16, 16, 512, 4, 1, 1, 1, True, True, 0, 4, 10),
    (16, 16, 16, 512, 3, 1, 1, 1, True, False, 0, 4, 10),
    (32, 16, 32, 512, 3, 1, 1, 1, True, True, 0, 4, 20),
    (64, 32, 32, 256, 4, 2, 1, 1, True, False, 0, 4, 20),
    (128, 32, 32, 128, 5, 1, 1, 1, False, True, 0, 2),
    (256, 64, 48, 128, 4, 2, 1, 1, False, False, 0, 2, 40),
    (512, 64, 80, 128, 4, 4, 1, 1, False, False, 0, 2),
    (1024, 128, 80, 128, 3, 4, 1, 4, False, True, 2),
    (2048, 128, 160, 64, 3, 2, 2, 2, False, True, 0),
    (1 << 62, 256, 160, 64, 3, 2, 2, 4, False, True, 2),
)


def _config(m):
    return next(row[1:] for row in _CONFIGS if m <= row[0])
```

## Result

Measured once, in one process, with no test case; do not act on it without measuring: § Unverified records.

## Unverified records

- **m 1, 2, 4, 8: 5.74, 5.86, 5.98, 6.37 µs against 9.50, 9.61, 9.79, 10.24 µs for hipBLASLt (1.61–1.66×)**
  *(field, E1)*. Two runs with this book from the delivered split-K kernel of N 2112 × K 7168 ended at 1.29–1.57× on
  the same sizes; one built a direct-to-register skinny kernel and a 256-workgroup grid, both slower, and reverted.
- **The rest of the table.** *(field, E1)* m 16–1024: 7.93, 9.17, 11.71, 14.46, 20.50, 26.38, 38.26 µs (1.05–1.44×);
  m 2048–16384: 54.59, 82.01, 162.80, 325.51 µs (0.95–1.09×).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=1, one forge run of 6.5 h without this book, every kept kernel timed beside hipBLASLt in one process on the graph timer with the cache flushed, 8 paired rounds, driver stress check PASS; no test case] N=2560 K=5120 bf16, m 1–16384 (FlyDSL bf16 GEMM)
