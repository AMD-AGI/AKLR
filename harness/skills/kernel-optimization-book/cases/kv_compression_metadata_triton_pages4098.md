---
title: "Per-step metadata of ratio-4 and ratio-128 compressed KV caches with the ratio-128 page indices, in one plain-Triton launch (SGLang's `init_compression_metadata`): a page table of 4098 pages a row, 8196 int32 index columns — a program per (row, 1024-column block) instead of one per row; stored 6.397–13.945 at 1–768 rows"
kind: case
ops: [attention, cache_metadata]
dtypes: [int32, int64]
regimes: ["rows 1-768, 4098 pages, 8196 index columns"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernel, one run; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over SGLang 0.5.23's `init_compression_metadata` with its page indices, as stored with the kernel, one run", value: "12.683–13.945 at 1–48 rows (4.27–4.43 µs), 11.742–12.854 at 60–204 (4.44–4.96 µs), 9.433–11.43 at 216–384 (5.17–6.32 µs), 6.397–9.231 at 432–768 (6.48–9.84 µs)", gpu: MI355X, workload: "4098 pages a row, 8196 ratio-128 index columns, 42 row counts from 1 to 768, every row writing", date: "2026-12"}
---

# Compressed-KV-cache metadata with ratio-128 page indices in one plain-Triton launch

One short `@triton.jit` kernel for the integer bookkeeping a sparse-attention backend does every step
before it attends over KV caches compressed 4 and 128 to 1: per row, where the row writes in each cache, its
position and length there, and the row of ratio-128 slots that its page table gives. All of it is index
arithmetic; the only wide output is the page-index row, 8196 int32 a row here. The kernel spreads that row over
the grid, a program per 1024 columns, where the path it replaces runs one program per row. The same slot formula,
`page · page size + offset`, closes the top-k of
[cases/topk_page_slots_radix_select](topk_page_slots_radix_select.md).

The kernels this page describes are written whole under `sources/kv_compression_metadata_triton_pages4098/` from the delivered files
(CONTRIBUTING.md § Code):

| File under `sources/kv_compression_metadata_triton_pages4098/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Triton, compressed-cache metadata with ratio-128 page indices: one launch on a (rows, 9) grid, a program per 1024 index columns, the row's eight scalars from the first; 4098 pages and 8196 columns a row, 1–768 rows | 53 |

## Applies when

- **Op.** Per row b and ratio r of 4 and 128: `out_loc_r` = `raw_out_loc // r` when `seq_len % r == 0`, else 0,
  for the first `n_write` rows; `positions_r` = the position with its low log2 r bits cleared;
  `seq_lens_raw_r` = `seq_len // r`; `seq_lens_clamp1_r` = max of that and 1. And
  `c128_page_indices[b, j]` = `page_table[b, j // P] · P + j % P` for j below `seq_len // 128`, else −1, with P the
  ratio-128 slots a page: the index columns over the pages, 2 here.
- **Operands.** `seq_lens`, `positions` (rows) and `raw_out_loc` (writing rows), int32 as delivered; `page_table`
  int32 (rows, 4098). Outputs: the two `out_loc` int64 (writing rows), six int32 vectors (rows), the page indices
  int32 (rows, 8196).
- **Path replaced, and the baseline.** SGLang 0.5.23's `init_compression_metadata` called with a 2-D int32 page
  table and page indices asked for; by the kernel's docstring that path runs one program per row.
- **Sizes.** 42 row counts: 1–6, every 6 to 48, every 12 to 216, every 24 to 384, every 48 to 768; every row
  writes at all of them.
- **Accuracy.** `bitwise`; every output is held exact.

## Counter-signals

- **Up to about 200 rows the stored time is the launch.** 1–48 rows store 4.27–4.43 µs and 60–204 rows
  4.44–4.96 µs *(field, E1)*, where a timer that reads about 4 µs for the shortest kernel puts one launch
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)): the 11.742–13.945 there is the
  baseline's time over a floor. The speedup falls as the kernel's own time appears, to 6.397 at 768 rows
  (9.84 µs), the lowest stored.
- **The ninth program of a row writes 4 columns.** 8196 columns in blocks of 1024 are 8 full blocks and 4
  columns; the grid is rows × 9, 6912 programs at 768 rows. A width that is a multiple of the block wastes
  none.
- **No stored size has a row that does not write.** The mask for rows at or past `n_write` is in the source;
  every stored size has `n_write` equal to the row count.
- **Offsets are not widened.** `b * MAX_PAGES + cols // PAGE` and `b * width + cols` are formed from the program
  id and constexprs with no cast to 64 bits; rows × width is 6,294,528 at the largest stored size. A port to a
  larger table has to hold that product against 2³¹; the router kernel of
  [cases/moe_router_sqrtsoftplus_shared_slot_triton](moe_router_sqrtsoftplus_shared_slot_triton.md) §2 widens its
  row offsets.
- **int64 inputs were not delivered.** The op allows int32 or int64 lengths, positions and slots; the stored
  sizes pass int32.

## Mechanism

One launch on a 2-D grid, (rows, ⌈width / block⌉) with block = min(1024, the width's next power of two) and
`num_warps` 4: (rows, 9) here. Program (b, c) loads the row's length. Program (b, 0) also loads the position and,
under the write mask, the row's slot, and stores the eight per-row values. Every program then builds its 1024
column indices, loads the page of each column below `seq_len // 128` (a masked load, 0 elsewhere), forms
`page · P + column % P` or −1, and stores under the width's mask. There is no loop, no LDS, no atomic and no
state between programs: a row's length is loaded by each of its nine programs.

**What is taken from the call, what is written in** (read from the source; no port was made or timed). From the
call: rows and the page count (the grid and `MAX_PAGES`), the index width and with it P and the block,
`n_write` as a runtime value the kernel is not specialized on. Written in: the two ratios with their shifts and
masks (`// 4`, `& ~3`, `// 128`, `& ~127`), the 1024-column block and four warps.

- **Another page count or page size.** Nothing to change: `MAX_PAGES`, P and the block follow the shapes, at a new
  binary per (pages, P, block).
- **Another ratio pair.** The eight scalar stores and `raw128` are written per ratio.
- **A narrow table.** Below 1024 columns the block is the width's next power of two and each row is one program,
  the form of the replaced path; that was not run.

## Code

### 1. The kernel: per-row scalars from program (b, 0), 1024 page-index columns from every program

`PAGE` is P, `BLOCK` 1024 here; `n_write` is the number of writing rows.

```python
@triton.jit(do_not_specialize=["n_write"])
def _metadata_kernel(
    seq_lens_ptr, positions_ptr, raw_out_loc_ptr, page_table_ptr,
    c4_out_loc_ptr, c4_positions_ptr, c4_raw_ptr, c4_clamp_ptr,
    c128_out_loc_ptr, c128_positions_ptr, c128_raw_ptr, c128_clamp_ptr, c128_pages_ptr,
    n_write, MAX_PAGES: tl.constexpr, PAGE: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + b)
    raw128 = seq_len // 128
    if c == 0:
        position = tl.load(positions_ptr + b)
        writes = b < n_write
        loc = tl.load(raw_out_loc_ptr + b, mask=writes, other=0)
        tl.store(c4_out_loc_ptr + b, tl.where((seq_len % 4) == 0, loc // 4, 0), mask=writes)
        tl.store(c4_positions_ptr + b, position & (~3))
        raw4 = seq_len // 4
        tl.store(c4_raw_ptr + b, raw4)
        tl.store(c4_clamp_ptr + b, tl.maximum(raw4, 1))
        tl.store(c128_out_loc_ptr + b, tl.where((seq_len % 128) == 0, loc // 128, 0), mask=writes)
        tl.store(c128_positions_ptr + b, position & (~127))
        tl.store(c128_raw_ptr + b, raw128)
        tl.store(c128_clamp_ptr + b, tl.maximum(raw128, 1))
    width: tl.constexpr = MAX_PAGES * PAGE
    cols = c * BLOCK + tl.arange(0, BLOCK)
    inside = cols < width
    valid = cols < raw128
    pages = tl.load(page_table_ptr + b * MAX_PAGES + cols // PAGE, mask=valid, other=0)
    slots = tl.where(valid, pages * PAGE + cols % PAGE, -1)
    tl.store(c128_pages_ptr + b * width + cols, slots, mask=inside)
```

### 2. The launch: the block from the width, the grid from rows and blocks

```python
rows, max_pages = page_table.shape
width = c128_page_indices.shape[1]
block = min(1024, triton.next_power_of_2(width))
_metadata_kernel[(rows, triton.cdiv(width, block))](
    seq_lens, positions, raw_out_loc, page_table,
    c4_out_loc, c4_positions, c4_seq_lens_raw, c4_seq_lens_clamp1,
    c128_out_loc, c128_positions, c128_seq_lens_raw, c128_seq_lens_clamp1, c128_page_indices,
    raw_out_loc.shape[0], MAX_PAGES=max_pages, PAGE=width // max_pages, BLOCK=block, num_warps=4,
)
```

## Result

Speedups are the baseline's time over the kernel's, per size, as stored with the kernel: one run, the ruler's
settings not stored *(field, E1)*. A range is over the sizes of its row.

| Rows | Sizes | Programs | Stored speedup | Kernel, µs |
|---|---|---|---|---|
| 1–48 | 13 | 9–432 | 12.683–13.945 | 4.27–4.43 |
| 60–204 | 13 | 540–1836 | 11.742–12.854 | 4.44–4.96 |
| 216–384 | 8 | 1944–3456 | 9.433–11.43 | 5.17–6.32 |
| 432–768 | 8 | 3888–6912 | 6.397–9.231 | 6.48–9.84 |

No stored size is under 1.05. Not timed: eager calls, another table width, a row count above 768.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] int32 lengths, positions and slots, a page table of 4098 int32 pages a row, 8196 ratio-128 index columns, every row writing, baseline SGLang 0.5.23's `init_compression_metadata` with page indices; rows: speedup (µs): 1: 13.945 (4.31); 2: 13.444 (4.27); 3: 13.5 (4.37); 4: 13.443 (4.36); 5: 13.641 (4.33); 6: 13.515 (4.33); 12: 13.382 (4.37); 18: 12.931 (4.38); 24: 12.872 (4.38); 30: 12.835 (4.4); 36: 12.786 (4.41); 42: 12.753 (4.42); 48: 12.683 (4.43); 60: 12.538 (4.49); 72: 12.662 (4.44); 84: 12.444 (4.52); 96: 12.441 (4.54); 108: 12.266 (4.6); 120: 12.146 (4.63); 132: 12.854 (4.68); 144: 12.783 (4.72); 156: 11.995 (4.76); 168: 12.058 (4.8); 180: 11.742 (4.86); 192: 12.001 (4.93); 204: 11.934 (4.96); 216: 11.43 (5.17); 240: 10.324 (5.58); 264: 10.032 (5.81); 288: 9.88 (5.96); 312: 9.594 (6.16); 336: 9.685 (6.17); 360: 9.602 (6.19); 384: 9.433 (6.32); 432: 9.231 (6.48); 480: 8.616 (6.98); 528: 8.393 (7.36); 576: 7.883 (7.89); 624: 7.415 (8.38); 672: 7.114 (8.72); 720: 6.732 (9.29); 768: 6.397 (9.84); the accuracy check stored as passed at all 42
