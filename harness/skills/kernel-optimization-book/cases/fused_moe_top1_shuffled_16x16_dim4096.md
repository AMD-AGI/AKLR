---
title: "MXFP4 fused MoE with one expert a token (top-1), 256 experts, hidden 4096, inter 512, 16×16-shuffled weights, 8–65536 tokens — no combine and no atomic into `out`; up to 384 tokens two or three launches whose workgroups each sort the rows in LDS, above a prep launch and two tiled GEMMs"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 8-384", "tokens 448-4096", "tokens 8192-65536"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernel, one run; the forced tile sizes and the second readings are the cited cards', N=3; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over aiter's fused MoE, as stored with the kernel, one run", value: "0.796–1.525 over 68 sizes; 25 of 68 sizes under 1.05, 4 of them under 1 (§ Result)", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, SiLU on separate gate and up rows, MXFP4 activations, hidden 4096, 256 experts, top-1, inter 512; 68 token counts from 8 to 65536", date: "2026-12"}
---

# MXFP4 fused MoE with one expert a token (top-1, 256 experts, hidden 4096, inter 512)

One FlyDSL kernel for a fused MoE layer in which a token goes to a single expert: stage 2 stores each row's
weighted result straight into the token's output row, so there is no atomic into `out`, no zeroing launch and no
route-sum launch. Up to 384 tokens every workgroup sorts the rows by expert in its own LDS; above, one launch sorts
and quantizes and two tiled GEMMs follow. Several routes a token:
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md).

| File under `sources/fused_moe_top1_shuffled_16x16_dim4096/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (2 files, entry `kernel.py`) | FlyDSL, top-1 MoE, hidden 4096, 256 experts, inter 512: `kernel.py` (1,124 lines) with both plans, and its buffer-descriptor helpers (`buffer_ops.py`, 368 lines); 8–65536 tokens (68 stored sizes) | 1,492 |

## Applies when

- **Op.** A token's row is rounded to MXFP4 (fp4 e2m1, one E8M0 scale per 32 values). In its one expert: gate = x
  · W1[rows 0–511], up = x · W1[rows 512–1023]; y = SiLU(gate) · up, rounded to bf16 and again to MXFP4; `out` =
  routing weight × (y · W2), in bf16.
- **Operands.** `hidden_states` bf16 (tokens × 4096); `w1` fp4 e2m1 (256 × 1024 × 4096) and `w2` (256 × 4096 × 512)
  in aiter's 16×16 preshuffle, an E8M0 scale per 1 × 32; `topk_ids` int32, `topk_weights` fp32 (tokens × 1); no
  expert mask; `out` bf16.
- **Baseline.** aiter's `fused_moe` with SiLU, `per_1x32`, separated gate and up rows, MXFP4 activations.
- **Sizes.** 68 token counts: 8, 16, 32, 64, 128, every 64 from 192 to 2048, every 128 from 2176 to 4096, and 17
  counts from 8192 to 65536.
- **Accuracy.** `bounded`: SQNR of at least 10 dB against a float32 reference with the rounding points above; the
  LDS-atomic order decides only where a row sits in a tile. Every stored size reads passed. FlyDSL 0.3.2 or later.

## Counter-signals

- **8–64 tokens, under the baseline (0.868, 0.865, 0.796, 0.861 at 14.0, 17.1, 31.3, 43.9 µs)** *(field, E1)*.
  1.05 needs 11.6, 14.1, 23.7 and 36.0 µs, 17–24% less time (estimated: stored speedup × kernel time, over 1.05).
  In the source, two launches at 8 and 16 tokens (up to 256 workgroups of 512 threads, up to 512 of 256), each
  workgroup first running a counting sort of all rows in LDS, six barriers, before it loads a weight; from 17
  tokens a quantization launch precedes them. Try first: **read the baseline.** The book's estimate
  (`../moe/INDEX.md` § Bottleneck by regime: touched experts' bytes at 6.5 TB/s plus 4.2 µs a launch;
  256 · (1 − (255/256)^tokens) experts at 3.34 MB) gives a two-launch kernel 12.5, 16.4, 23.9 and 37.6 µs, under
  what 1.05 needs at none of the four (at 32 tokens over it by 0.2 µs); the baseline's own 12.2 and 14.8 µs at 8 and 16 tokens are under
  it too, so the estimate does not carry to the stored ruler as it stands.
- **256–1536 tokens, under 1.05: 1.021–1.042 at 256–384, 1.005–1.033 at 448–1024, 1.018–1.04 at 1088–1536**
  *(field, E1)*. 1.05 needs 0.8–2.8% less time at 256–384, 1.6–4.3% (2.2–6.4 µs) at 448–1024, 1.0–3.0% at
  1088–1536 (estimated as above). Three launches; every load on the default cache policy (`_ld4`, `_ld1` pass no
  `aux`); an expert holds 1 to 6 rows on average (tokens / 256), its weights read once a call. Try, in order (none
  timed on this kernel; numbers are the cited cards'):
  1. **Non-temporal weight loads.** With one block per expert they won 5.6% and 7.9% in stage 1 of aiter's MXFP4
     fused MoE at 512 and 1024 tokens (hidden 6144, 128 experts, top-4, inter 768) and 4.3% at 2048 on hidden
     4096, 513 experts, top-11, inter 512; cached won by 3.6% at 1.47 blocks per expert
     (`../moe/grouped_sorted_tokens.md` §4, its E52). On an fp8 × MXFP4 fused MoE W1 gained 2.5–5.8% and W2 up to
     3.3% while an expert held one block, and cost 3–20% above (§8 there, its E62); a read-only HIP kernel over the
     touched experts' bytes ran 1.10–1.12× faster with them (`../patterns/memory_bound.md` § Symptom).
  2. **Two launches instead of three.** A one-workgroup empty launch reads about 2.2 µs on the ruler's timer since it
     signals only the timed kernels, more for larger grids, and read about 4.2 µs on the earlier tracer
     (`../pitfalls/profiled_timer_floor.md` E9); folding the sort into stage 1 saved 8.7 and 13.5 µs at 256 and 512 tokens on a 257-expert, top-9 layer (hidden 6144, inter
     256; `../moe/few_tokens.md` §1, its E12 and E14); a sort, quantization and zeroing launch took 6.9–9.7 µs on a
     513-expert, top-11 layer of this hidden and inter (`../moe/grouped_sorted_tokens.md` §7, its E47). The small
     plan's stage 1 quantizes inline when `_dec_config`'s first value is 0.
  3. **Move the 384-token switch** (`_DEC_MAX`): the stored time steps 9.0 µs from 384 to 448 tokens, against 3.0
     and 5.0 µs over the 64 tokens before and after, and the speedup falls from 1.037 to 1.011.
  4. **Port the delivered two-launch kernel for 513 experts, top-11 at this hidden and inter**, whose weight loads
     are non-temporal (`_NT = 2`): at equal touched weight bytes its stored times are 8–17% under this kernel's at
     128–1024 tokens (estimated by interpolation), on 112–342 rows against 128–1024. Its expert count, top-k and
     token table are literals: `fused_moe_shuffled_16x16_dim4096_experts513_top11.md`.
- **Second readings** (FlyDSL 0.5.0, graph replays, cache flushed, N=3, a second GPU): `../moe/grouped_measurement.md`
  §5, its E13: 187.6–188.2 µs at 8192 tokens, the baseline at 1.203–1.209 of it (stored 187.0, 1.215); 28.54–28.67
  µs at 512 with skewed routing, the baseline at 1.494–1.502. §1 there, its E28: 135.2 and 172.3 µs at 512 and 4096
  (stored 134.0, 172.0), 102.2 at 512 with half the tokens on one expert. Routed evenly, no size under 1.05 has a
  second speedup.
- **Tile picks** (forced, balanced, N=3, a second GPU; `../moe/grouped_host_autotune.md` §5, its E6). At 1024 and
  4096 tokens 64-row tiles tied the 32-row ones (1.015, 1.004 of their time), 128-row took 1.207 and 1.149: tile
  height is not where the time goes at 1024. At 16384 64-row took 0.856 of the 32-row time; 128-row over 64-row
  read 1.015 there, 0.973 at 32768, 0.956 at 65536, 1.047 at 32768 with 75% of tokens on 8 experts (small). Without
  the XCD remap: 1.026 and 1.031 of its time at 1024 and 4096 (small), 1.077–1.471 from 16384. No arm lies between
  4096 and 16384 or is the pick from 40000: the step to 1.215 at 8192 and 1.331 at 8256 *(field, E1)* is
  unexplained.
- **Shapes are literals.** `_D` 4096, `_I` 512, `_E` 256 are module constants, `run` reads only the row count, and
  an expert id is masked to 8 bits (`& 255`): an id of 256 or more is taken for another expert without an error.
  `run` reads none of activation, quantization, gate mode or mask.
- **Top-1 is the design**: with two routes a token the second store would replace the first.
- **The launcher is a jitted function called in every call**, the workspace one `torch.empty` a call: graph-replay
  timing leaves that host time out (`../pitfalls/eager_call_host_time.md`).
- **Not covered, not timed:** 1–7 tokens and counts between the stored ones; an expert mask; any port; the two
  plans against each other; a 16-row tile.

## Mechanism

| Tokens | Launches | Stage 1 | Stage 2 |
|---|---|---|---|
| 8, 16 | 2 | one unit a workgroup, 512 threads, rows quantized inline | one unit a workgroup, 256 threads |
| 17–384 | 3 | 256 workgroups walking units | 512 workgroups walking units |
| 385–8191 | 3 | 32-row tiles | 32-row tiles, 16 column groups a tile |
| 8192–16384 | 3 | 64-row tiles | 64-row tiles, 16 column groups |
| 16385–32768 | 3 | 128-row tiles | 128-row tiles, 4 column groups |
| 32769–39999 | 3 | 64-row tiles | 64-row tiles, 16 column groups |
| from 40000 | 3 | 64-row tiles, two column blocks a workgroup | 64-row tiles, 2 column groups |

**Up to 384 tokens** (`_plan_dec`). From 17 tokens `_quant_kernel` writes the rows as MXFP4 first.

- **Every workgroup sorts** (`_route_all`, § Code 3): loads all row ids, counts per expert with LDS atomics, scans
  counts and touched flags over its waves, writes the touched experts and the rows grouped by expert, all in LDS;
  no workgroup waits on another, nothing of the routing goes to memory.
- **A unit** is one touched expert × a column group: stage 1, 2 gate and 2 up 16-column tiles on 8 waves that split
  K = 4096; stage 2, 128 output columns on 4 waves with the whole K = 512. From 17 tokens workgroup b walks units b,
  b + grid, … (§ Code 4), loading the next unit's weights and first 16 rows under the reduction and epilogue. Rows
  past an expert's first 16 take a slow path.
- Stage 1 runs `mfma_scale_f32_16x16x128_f8f6f4`, reduces the waves through LDS, stores SiLU(gate) · up as MXFP4;
  stage 2 applies the routing weight and stores bf16 into the token's row.

**From 385 tokens** (`_plan`):

- **Prep** (§ Code 2): workgroup 0 alone sorts (histogram of the 256 experts, 8-step scan of row and tile counts,
  the tile list to memory, scatter from per-expert LDS cursors); the others quantize rows to MXFP4.
- **Stage 1** (`_up_kernel`): BM sorted rows × 256 columns (128 gate, 128 up), K in steps of 256; A through a
  double-buffered LDS tile, weights and scales loaded a stage ahead in registers.
- **Stage 2** (`_down_kernel`): BM rows × a share of the 16 blocks of 256 output columns; with several blocks the
  weights are loaded ahead across them. The epilogue weighs each row and stores 16 bytes a thread: one writer per
  row, no atomics.
- **Grids** (§ Code 1): tile bound ⌈rows / BM⌉ + min(256, rows), rounded up to a multiple of 128 so the XCD remap
  gives each XCD runs of 16 consecutive units, tiles sharing an expert's weights in one L2
  (`../gemm/schedule_and_locality.md` §2).

**Porting** (read from the source; no port was made or timed). From the call: only the row count (plan and
workspace) and the addresses. Written in: hidden 4096, inter 512, 256 experts, one route a row, SiLU, the 16×16
preshuffle's offsets, the 384-token switch, the thresholds of `_config`.

- **More experts:** re-derive the LDS layouts of `_route_all` and of the prep (offsets 1024, 2048 and 3072 are 256
  words apart), the 8-step scan and the id mask.
- **Another hidden or inter dim:** `_D` and `_I` enter the K steps, column groups and workspace, but the two
  quantizing kernels write `_D` / 8 as 512 and `_D` / 32 as 128, both stage 2 kernels write K = 512 as two steps of
  256, and only the small plan's stage 1 asserts its wave count against K.
- **The small plan's stage-1 wave count W** (`_up_dec_kernel`): each wave takes NI = K / (256 · W) steps of 256 K
  values; the assert is `NI · W · 256 == K`, `W ≥ 4` and, with pre-quantized rows, NI even. The scale read is
  stricter (read from the source, not run): a wave loads the word at scale byte `wave · 16 + lane group · 4` and
  picks byte `(2i + u) & 3`, and the quantizer packs 16 groups, 512 K values, into each 16-byte block, so each wave
  must span exactly 512 K values: NI = 2, W = K / 512, here W = 8. The assert would also pass W = 4, whose waves
  would read other K's scales. With rows quantized inline (8 and 16 tokens) only the assert binds.
- **Several routes a token:** stage 2 needs a sum over routes (`../moe/grouped_sorted_tokens.md` §6).

## Code

Port from `sources/fused_moe_top1_shuffled_16x16_dim4096/kernel_1/kernel.py`. `_ld1`, `_ld4`, `_st` are buffer
loads and stores at a byte offset; `_lds_ld`, `_lds_st`, `_lds_add` an LDS word, the add returning the old value.

### 1. The plans by token count, and tiles placed by XCD

`_dec_config` and `_config` (lines 1018, 1024; `_DEC_MAX` at 1015), `_xcd_block` (line 140). Not this: the picks
at another expert count, which are stated in rows an expert (tokens / 256 here).

```python
    if rows < 8192:
        return 32, 1, 1, 16, 1
    if 16384 < rows <= 32768:
        return 128, 1, 1, 4, 1
    if rows < 40000:
        return 64, 1, 1, 16, 1
    return 64, 1, 1, 2, 2
```

### 2. The prep launch: workgroup 0 writes the tile list and scatters the rows

`_prep_kernel`, from line 206; the LDS words from byte 1024 are the per-expert cursors. Sort launch against
per-workgroup sort: `../moe/few_tokens.md` §2.

```python
            for chunk in range(0, R, PT * 16):
                for idx, eid in _load_ids(ids, chunk, tid, R, PT):
                    p = _lds_add(base, 1024 + eid * 4, (idx < R).select(fx.Int32(1), fx.Int32(0)))
                    if idx < R:
                        _st(stok, p * 4, idx)
```

### 3. The sort every workgroup runs up to 384 tokens

`_route_all` (line 612). Every workgroup repeats it, where the kernel is under the baseline at 8–64 tokens.

```python
    for k in range_constexpr(P):
        r = tid * P + k
        ok = r < R
        eid = ok.select(_ld1(ids, ok.select(r, fx.Int32(0)) * 4) & 255, fx.Int32(256))
        items.append((r, eid, _lds_add(lb, eid * 4, 1)))
```

### 4. Stage 2 up to 384 tokens: one store a row, and a workgroup walking units

`store` in `_down_dec_kernel` (line 966); the persistent loop from line 1003. With more than one route a token the
second store replaces the first.

```python
                if r < c:
                    _st(out, row * (N * 2) + (ncol[t] + 4 * lg) * 2, ov)
```

```python
            for iu, state in range(bid, nunits, G, init=load(first)):
                nxt = unit_body(fx.Int32(iu), state)
                yield nxt
```

## Result

aiter's time over the kernel's, as stored with the kernel, one run, ruler settings not stored *(field, E1)*:

| Tokens | Plan | Stored speedup | Kernel, µs |
|---|---|---|---|
| 8–64 | sort in every workgroup | 0.796–0.868 | 14.0–43.9 |
| 128–384 | the same | 1.021–1.076 | 67.8–120.0 |
| 448–1024 | prep and 32-row tiles | 1.005–1.033 | 129.0–154.0 |
| 1088–4096 | the same | 1.018–1.149 | 156.0–172.0 |
| 8192–16384 | 64-row tiles | 1.215–1.364 | 187.0–234.0 |
| 24584, 28864 | 128-row tiles | 1.492, 1.486 | 282.0, 299.0 |
| 49984–65536 | 64-row tiles, two column blocks a workgroup | 1.448–1.525 | 450.0–535.0 |

From 1088 to 4096 tokens the time grows 156.0 to 172.0 µs for 3.8 times the tokens; from 8192 to 65536, 187.0 to
535.0 µs for 8 times.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 4096, 256 experts, top-1, inter 512, baseline aiter's fused MoE with SiLU and MXFP4 activations; 68 sizes, tokens: speedup (µs), 8: 0.868 (14.0); 16: 0.865 (17.1); 32: 0.796 (31.3); 64: 0.861 (43.9); 128: 1.065 (67.8); 192: 1.076 (86.9); 256: 1.021 (98.7); 320: 1.042 (117.0); 384: 1.037 (120.0); 448: 1.011 (129.0); 512: 1.007 (134.0); 576: 1.033 (135.0); 640: 1.018 (140.0); 704: 1.019 (146.0); 768: 1.005 (150.0); 832: 1.006 (150.0); 896: 1.01 (151.0); 960: 1.013 (154.0); 1024: 1.009 (154.0); the 32 sizes from 1088 to 4096: 1.018–1.149 (156.0–172.0), 1088: 1.024 (156.0), 4096: 1.114 (172.0); 8192: 1.215 (187.0); 8256: 1.331 (187.0); 8640: 1.336 (189.0); 9152: 1.358 (189.0); 10712: 1.364 (195.0); 16384: 1.345 (234.0); 24584: 1.492 (282.0); 28864: 1.486 (299.0); 49984: 1.448 (450.0); 57352: 1.511 (480.0); 57416: 1.504 (483.0); 57664: 1.493 (495.0); 57672: 1.487 (489.0); 58184: 1.481 (497.0); 59144: 1.464 (508.0); 65032: 1.513 (533.0); 65536: 1.525 (535.0); 25 sizes under 1.05, 4 of them under 1; the accuracy check stored with every size reads passed (MXFP4 fused MoE, top-1, hidden 4096)
