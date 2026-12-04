---
title: "MXFP4 fused MoE, hidden 6144, top-9, 16×16-shuffled weights (257 experts at inter 256 or 512, 65 and 33 experts) — no sort and two launches at 1–2 tokens; the sort folded into stage 1 or one prelude launch, mostly with an atomic stage 2, at 4–128; from 256 tokens sorted row tiles whose bf16, fp8 or MXFP4 route rows a separate launch sums in a fixed order, or an atomic stage 2"
kind: case
ops: [moe]
dtypes: [mxfp4]
regimes: ["tokens 1-2", "tokens 4-128", "tokens 256-4096"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's fused MoE, per token count", value: "257 experts inter 256: all-m 0.137–2.489 (≥ 1.03 at m 1, 2 only), fold 1.079–1.113 (m 8–64), large-m 1.246–1.800 (m 512–4096)", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, MXFP4 activations, hidden 6144, top-9; m 1–4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's fused MoE, per token count", value: "65 experts inter 2048: all-m 0.811–1.316, mid-m 1.123–1.193 (m 4–128), large-m 1.230–1.365 (m 256, 2048, 4096); 33 experts: 0.973–1.670", gpu: MI355X, workload: "the same, 65 or 33 experts, inter 2048", date: "2026-11-09"}
  - {metric: "speedup over aiter's fused MoE, per token count", value: "257 experts inter 512: fold 1.049 (m 32), large-m 1.069–1.668 (m 512–4096)", gpu: MI355X, workload: "the same, 257 experts, inter 512; earlier builds, same GPU code", date: "2026-11-09"}
---

# MXFP4 fused MoE with 16×16-shuffled weights, hidden 6144, top-9

Nine FlyDSL kernels, named by layer (experts / inter dim) and the token counts m they are built for: 257/256 all-m
(1–4096), fold (8–64), large-m (512–4096); 257/512 fold (32; no longer delivered with its source), large-m
(512–4096); 65-expert all-m (1–4096), mid-m (4–128), large-m (256, 2048, 4096); 33-expert (1–4096). A route is one
(token, expert) pair, 9m a call. The 257/256 fold kernel's code: [fused_moe_shuffled_16x16_few_tokens.md](fused_moe_shuffled_16x16_few_tokens.md);
the 65-expert mid-m and 257/512 fold are not carried. The five newer kernels replace earlier builds that imported
aiter, with the same GPU code but for two changes of the 257/512 large-m kernel (Counter-signals); their measurements
are of the earlier builds, but for E18 and E22.

| File under `sources/fused_moe_shuffled_16x16/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, the 257/256 all-m kernel: hidden 6144, 257 experts, top-9, inter dim 256, 1–4096 tokens (13 sizes); per route with no sort up to 16 tokens, two launches at 1 and 2; routes grouped per expert from 32 | 828 |
| `kernel_2.py` | FlyDSL, the 33-expert kernel: hidden 6144, 33 experts, top-9, inter dim 2048, 1–4096 tokens (13 sizes); per route at 1 token, 16-row expert tiles at 2–32, gathered tiles of 32–128 rows above; a route-sum launch from 2 tokens | 1,620 |
| `kernel_3.py` | FlyDSL, the 65-expert all-m kernel: hidden 6144, 65 experts, top-9, inter dim 2048, 1–4096 tokens (13 sizes); per route at 1 and 2 tokens; above, expert-major tiles, bf16 route rows and a route-sum launch | 1,577 |
| `kernel_4.py` | FlyDSL, the 65-expert large-m kernel: hidden 6144, 65 experts, top-9, inter dim 2048, 256, 2048 and 4096 tokens; tiles derived from the expert counts, MXFP4 route rows, a route-sum launch | 3,237 |
| `kernel_5/` | FlyDSL, the 257/256 large-m kernel: hidden 6144, 257 experts, top-9, inter dim 256, 512–4096 tokens (4 sizes); its `kernel.py` (5,518 lines) beside 15 files copied from aiter's modules | 20,031 |
| `kernel_6/` | FlyDSL, the 257/512 large-m kernel: hidden 6144, 257 experts, top-9, inter dim 512, 512–4096 tokens (4 sizes); its `kernel.py` (1,417 lines) beside 19 files, three of them edited copies of aiter's two-stage GEMM module | 27,882 |

At 512 tokens and more with 257 experts start from `kernel_5/` or `kernel_6/`, not `kernel_1.py`.

## Applies when

- `w1` (experts, 2 × inter, 6144) and `w2` (experts, 6144, inter) fp4 e2m1 in aiter's 16×16 preshuffle, an E8M0
  scale per 1×32 shuffled and padded to (256, 8); bf16 `hidden_states`, fp32 `topk_weights`, int32 `topk_ids` with a
  token's 9 ids distinct; no expert mask; SiLU on separate gate and up rows, routing weight in stage 2, activations
  quantized to MXFP4; bf16 `out`.
- Accuracy `bounded`: SQNR ≥ 10 dB on the whole output against a bf16 reference; atomics allowed. Model: GLM-5.2's
  MXFP4 MoE (inter 256 and 512 are its 2048 split 8 and 4 ways, 65 and 33 experts 64 or 32 routed plus the shared).
- Yardstick: aiter's `fused_moe` per token count, a count won from 1.03 (the book's entry page and
  `../patterns/delivered_kernel_under_bar.md` count from 1.05, so 1.03 to under 1.05 is named); where two kernels of
  a layer cover a count, the faster is the other's yardstick. By § Result *(field, E1, E4, E5, E6, E7, E8)*:

  | Layer | At or above 1.03 | Below 1.03, or not measured |
  |---|---|---|
  | 257 experts, inter 256 | m 1, 2 (all-m); m 8–64 (fold; m 32 is 1.025 as stored, § Result); m 512–4096 (large-m) | m 4, 128, 256 |
  | 257 experts, inter 512 | m 32 (fold: 1.049, under 1.05, and no longer delivered with its source); m 512–4096 (large-m) | m 64, 128; m 1–16 and 256 not measured (§ Counter-signals) |
  | 65 experts, inter 2048 | m 1, 2, 1024 and m 4 (1.031, under 1.05) (all-m); m 4–128 (mid-m); m 256, 2048, 4096 (large-m) | m 512 |
  | 33 experts, inter 2048 | m 1, 2, 4, 64–4096 | m 8, 16, 32 |

## Counter-signals

**By size: what is weak, what the source runs there**

- **257 experts, inter 256, m 4, 128, 256: no kernel reaches 1.03.** The all-m kernel reads 0.137, 0.314, 0.855
  *(field, E1)*; the fold kernel starts at 8, the large-m at 512. At m 4, 16, 128, 512 and 1024 it repacks `w1`,
  `w2` and their scales into a record layout on every call (two extra launches): about 0.64 GB read and as much
  written per call (estimated; `../moe/grouped_host_autotune.md` §4); those five read 0.137–0.431, its other counts
  under 1.03 0.741–0.925 *(field, E1)*. A kernel that keeps nothing between calls cannot keep a repacked weight
  (`../pitfalls/state_kept_across_calls.md`); the 16×16-preshuffled layout is the one its stages read unrepacked.
- **257 experts, inter 256, m 8–64: use the fold kernel** (1.079–1.113, the all-m kernel 0.180–0.925, so 1.20–6.0×
  faster, estimated) *(field, E1)*. Its m 32 is stored at 1.025 (§ Result): time aiter at m 32 before counting on it.
- **257 experts, inter 512, below 512 tokens: no source of this layer** (by token count, *(field, E22, E6, E18, E5,
  E20)*):

| m | Start from | Stored or measured for this layer | Not timed |
|---|---|---|---|
| 512–4096 | `kernel_6/` | stored 1.054, 1.145, 1.393, 1.658 (226, 249, 293, 363 µs) *(field, E22)*; m 512 is the thinnest, stored 0.004 over 1.05, 1.069 and 1.067 in two runs of the earlier build and 1.061 in one of the kernel *(field, E6, E18)* | another token count: `kernel_6/` raises (§ Mechanism, last list) |
| 32–256 | no source of this layer: the fold kernel is no longer delivered with its source, and `kernel_6/` raises below 512; `kernel_1.py` takes the inter dim from the call, and at inter 256 it stores 0.79, 0.833, 0.309 and 0.828 at m 32, 64, 128 and 256 *(field, E22)* | m 32: the fold kernel's earlier build 1.049 and 1.040 in two runs, the second 0.010 above 1.03, and 1.043 in a separate run of the fold kernel, all under 1.05, with no other kernel of the layer measured there; m 64: that build 1.025 (181.7 µs against aiter's 186.2); m 128: the large-m kernel's earlier build 1.014 (203.9 against 207.0 µs) *(field, E5, E20, E6)* | m 256; the 257/256 fold kernel (m 8–64) at inter 512: its entry holds inter 256 as a constant and passes it to both builders (code read) |
| 1–16 | no source of this layer; `kernel_1.py` takes the inter dim from the call | nothing for this layer. At inter 256 `kernel_1.py` stores 2.488 and 2.005 at m 1 and 2 and 0.109, 0.917 and 0.182 at m 4, 8 and 16, and the fold kernel 1.139 and 1.099 at m 8 and 16 *(field, E22)*: at m 4 no delivered kernel of 257 experts stores a value at or over aiter | `kernel_1.py` at inter 512. At m 1 and 2 its stage 2 then quantizes 8 values a lane, not 4 (the `else` of `FUSED_QUANT4 and I <= 256`), a branch no delivered size runs; at m 4 and 16 it repacks the weights on every call at any inter dim (code read) |

- **33 experts, m 8, 16, 32 below 1.03; m 2, 4, 64 near it**: latest 1.021, 0.973, 1.022 (m 4 1.052, m 64 1.053)
  *(field, E1)*, the run before 1.024, 0.967, 1.018 (1.031, 1.031) *(field, E17)*; five earlier runs per count in
  E2 *(field, E2)*. Which reach 1.03 depends on the run read (m 1 read 0.921 in one of five and 1.258–1.279 in four).
- **65 experts, m 512: no newer kernel is built for it; the all-m kernel crosses 1.03 between runs** (1.020 latest,
  1.007 before, 1.012–1.147 in five earlier) *(field, E1, E17, E2)*. At m 2 and 4 it reads 1.085 and 1.031 latest,
  1.050 and 0.979 before, and 0.794–1.049 at m 2 across five earlier runs *(field, E1, E17, E2)*. Elsewhere the
  mid-m and large-m kernels cover it (its own 0.811–1.012 there).
- **The 65-expert large-m kernel reuses the 33-expert pipeline's 2048-token constants at 256, 2048 and 4096
  tokens** (§ Code 2); the routes per expert match that row only at 4096 (9m / experts about 567 against 558; about
  284 at 2048 and 35 at 256, estimated).
- **The 65-expert mid-m kernel splits stage 1's last round across workgroups at m 32–128** (6 K parts, coherent
  stores, the last to count in on a prelude-zeroed counter folds in part order); no workgroup waits, and a stress run
  on CU-limited streams and beside a second call agreed with the call alone *(field, E14)*.

**Every regime**

- **Output bits vary where stage 2 adds with atomics**: the 257/256 fold (m 8–64), 257/512 fold (m 32), 65-expert
  mid-m (m 4–128) and 257/512 large-m at m 512 add into `out` with bf16 atomics in arrival order; the 257/256 fold
  kernel read a run-to-run SQNR of 48.4–51.9 dB *(field, E3)*. Where two runs must match bytes use a fixed-order stage
  2 (`../moe/few_tokens.md`, Counter-signals); the other kernels sum each token's routes in a fixed order.
- **Precision spent where the bound allows**: the 33-expert kernel stores stage-2 rows as unscaled fp8 e4m3 at m 16,
  32, 64 and 128–4096; the 65-expert all-m kernel truncates (`bits >> 16`) its weighted rows and output; the 257/256
  all-m kernel stores int8 rows with a scale per 32 at m ≥ 512; the 257/256 large-m, 257/512 large-m (m 1024–4096)
  and 65-expert large-m kernels store MXFP4 route rows. Against a bound relative to aiter's error (not used here),
  the 33-expert fp8 rows fail at 31.4–31.5 dB against aiter's 46.9–47.3 (fp32 or bf16 rows pass), the 65-expert
  all-m kernel at 26.5–30.3 dB, and rounding instead of truncating moves it under 0.1 dB *(field, E19)*.
- **Concurrent calls of the three all-m kernels give wrong output**: per-shape scratch in a module-level dict is
  shared by two calls of one shape on two streams. In 20 tries per count: 33-expert wrong at every count in 16–20,
  65-expert all-m from m 2 in 18–20 (m 1 on shared CUs), 257/256 all-m at m 2 (3), m 8 (20) on shared CUs and at m 4
  and from m 16 in 19–20, a GPU memory access fault at m 4096; the fold kernel and the five newer kernels' earlier
  builds 0 of 20 *(field, E16, E15)*. The other six use `functools.cache` and per-call workspace.
- **Two kernels differ from their own output alone under contention**: 257/512 large-m at m 512 (CU-limited streams
  and beside a second call; alone its repeats move rows by up to 2.5, its atomic stage 2 the likely source,
  inferred), 257/256 all-m at m 64–2048 beside a second call *(field, E21, E18)*. A port of either: scratch allocated
  in the call, a fixed-order stage 2, and this check on its first build (`../moe/grouped_correctness.md` §11).
- **No aiter at run time in the five newer kernels** (copied modules, knobs fixed at defaults; another m raises). If
  the measured runs' unrecorded environment set one of those knobs, what they ran differs (code read).
- **The 257/512 large-m kernel's two changes**: its head launch bounds the sorted-id reads that at m 2048 and 4096 ran
  9 past the end (`../pitfalls/fault_in_the_wrong_kernel.md` § Root cause); the output does not change (code read).
  At 1024 tokens stage 1 re-sorts the activation scales: with the token-order read, two concurrent calls gave wrong
  route rows in about 0.35% of outputs (cause inside stage 1 not found); re-sorted, 0 of 1000 at the same speed,
  1.161; m 512 keeps the token-order read, 0 of 1200 off by more than 4 *(field, E18)*.
- **Unmeasured code**: routing and split-partial variants of the all-m kernels, the fold's split-K, other branches.

## Mechanism

Shared: `mfma_scale_f32_16x16x128_f8f6f4` with fp4 on both operands and the E8M0 scale bytes as operands (the
33-expert kernel also 32×32×64 in stage 2 at m 64, 256, 512), fp32 accumulation (`../gemm/mainloop.md` §5);
preshuffled weights from global straight into MFMA registers by 16-byte loads (`../gemm/datapath.md` §10, §11). The
input rows and the SiLU(gate)·up intermediate are both quantized to MXFP4 on the GPU; configuration per m is constants.

**1–2 tokens: no sort, one route per workgroup set** (`../moe/grouped_sorted_tokens.md` §3, the few-M-block shape,
taken to one route per workgroup). At m 1 the three all-m kernels run two launches: the expert read from `topk_ids`,
the row quantized inside each stage-1 workgroup, K split and added in a fixed order, stage 2 one wave per route
adding a token's 9 weighted rows in LDS in route order; of each 16-row MFMA tile only row 0 is kept.
- 257/256 all-m, m 1 and 2: stage 1 8 column blocks of 64 × 9m routes × 4 K parts (288, 576 workgroups); stage 2 192
  blocks of 32 columns × m tokens, 9 waves; each wave adds its route's 4 partials, applies SiLU·up, quantizes and
  moves the packed words into MFMA operand order with `ds_bpermute` (`kernel_1.py` from line 377), so the
  intermediate never reaches memory; 32 threads add 9 routes × weight in route order (from line 392).

  ```python
      stride = 2 if FUSED_QUANT4 and I <= 256 else 1
      av = fx.Vector.from_elements([
          fx.Int32(rocdl.ds_bpermute(T.i32, _raw((k * 4 + j) * (4 * stride)), _raw(packed)))
          for j in range_constexpr(4)], fx.Int32)
  ```
- 65-expert all-m, m 1: stage 1 9 routes × 64 tiles (576 workgroups), 4 waves each a K quarter added in LDS before
  SiLU·up and MXFP4; stage 2 9 waves. At m 2 per route, no K split, a separate route-sum launch.

**4–128 tokens: sorted expert blocks, the sort inside stage 1 or in one prelude launch.**
- 257/256 fold, m 8–64 (`../moe/few_tokens.md` describes the fold): stage 1 on 16-row expert blocks × 2 blocks of
  128 gate + 128 up columns, K in 24 tiles of 256, weights non-temporal into a 2-stage register ring, hidden rows
  gathered two loop bodies ahead and quantized inline into a 3-stage XOR-swizzled LDS ring, MFMAs at raised
  priority (`s_setprio`), tile order per XCD at m 32 (`../gemm/schedule_and_locality.md` §2); stage 2 is aiter's
  `mxfp4_gemm2.py` with a CK-style tile remap and `amdgpu-kernarg-preload-count` 16 (`../gemm/small_m.md` §6), bf16x2
  `atomicrmw fadd` into `out`, upper-bound grids whose excess exits (`../moe/grouped_sorted_tokens.md` §2, §6;
  epilogue: [fused_moe_shuffled_16x16_few_tokens.md](fused_moe_shuffled_16x16_few_tokens.md) §7). Not where two runs
  must match bytes: a token's routes land in arrival order.
- 257/512 fold, m 32: the same fold of its own, atomic stage 2; +3.9% against the version before *(field, E11)*.
- 65-expert mid-m, m 4–128: aiter's builders copied (32-row tiles; w1 two K tiles ahead; MXFP4 in stage 1's
  epilogue; atomic stage 2 with K split over two workgroups, w2 non-temporal in 64-column tiles). m 4–16: stage 1
  sorts, quantizes into LDS and zeroes `out` itself. m 32–128: a prelude sorts, quantizes and zeroes; stage 1's last
  round is split six ways in K, the last part to count in adding the parts:

  ```python
    old = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        cnt_ptr,
        _fc(1),
        llvm.AtomicOrdering.monotonic,
    ).result
    # `arrived` is that value read back from LDS: the last part to arrive sums all parts in part order
    if_last = scf.IfOp(arith.cmpi(CmpIPredicate.eq, arrived, _fc(tail_parts - 1)))
  ```
  Paired: the FlyDSL prelude in place of aiter's sort, quantization and zeroing +3.1% to +3.8%, non-temporal w2 in
  64-column tiles +2.3% to +3.1% *(field, E12)*.

**256–4096 tokens: sorted row tiles whose route rows a separate launch sums in a fixed order, or an atomic stage 2.**
- 257/256 large-m, m 512–4096: a routing launch sorts and quantizes in token order (prefetching W1 at 512, 1024);
  stage 1 builds sorted A-scale tiles in LDS; stage 2 (aiter's a4w4 down GEMM, ported) writes MXFP4 route rows,
  256-column tiles sharing w2 in L2 at 2048, 4096; a route sum per token in route order. Paired (a step may bundle
  more than the change named): MXFP4 rows with the FlyDSL sum +5.0, +6.1, +7.8% at 1024–4096; in-LDS scale tiles +2.2% to +4.2% *(field, E9)*.
- 257/512 large-m, m 512–4096: a routing kernel (and at 512 the zeroing of `out`); stage 1 by three edited copies of
  aiter's builder (at 1024–4096 a head launch fused with the scale re-sort, then whole dispatch rounds; 192-row tiles
  at 4096); stage 2 at 512 aiter's v2 atomic kernel, at 1024–4096 its own persistent expert-stationary kernel on 512
  workgroups (a w2 panel in registers, the expert's rows streamed 32 at a time, experts in descending route count at
  2048, 4096: `../moe/grouped_scheduling.md` §5), then a route sum; the persistent stage 2, paired: +1.5, +6.1, +4.7% *(field, E10)*.
- 65-expert large-m: the 33-expert pipeline at its 2048-token constants with 65-expert branches: tiles from the
  expert counts, stage-1 LDS panels filled from the routed rows, short-tile copies (`../moe/grouped_tile_pricing.md`
  §5), a software-pipelined stage 2 writing MXFP4 route rows. The direct LDS copy with the first weight slice a step ahead: +7.0, +7.2% at 2048, 4096 *(field, E13)*.
- 65-expert all-m, m 512, 1024: five launches (collect, compact into 64-row expert blocks, stage 1 with two
  alternating LDS pages and a loop-carried prefetch (`../flydsl/guides.md` § prefetch-data-load), stage 2 with the
  tile's whole K = 2048 panel in LDS so the MFMA loop needs no cross-wave barrier, a route sum). No atomics on data at
  any count at or above 1.03.
- 33-expert, all regimes: every GEMM maps its workgroup id to a contiguous run of tiles per XCD (`_chiplet_order`,
  `kernel_2.py` line 156; `../gemm/schedule_and_locality.md` §2); one aligned scale dword serves two 16-column halves
  and two K slices; stage-1 weights non-temporal at m 2–256. Per m:

| m | Launches | Routing | Stage 1 | Stage 2 rows and route sum |
|---|---|---|---|---|
| 1 | 2 | none | 144 workgroups of 16 waves, 8 per K half; each quantizes the token row into LDS; halves added in order, SiLU, MXFP4 | a wave per route, the weighted rows added in LDS in route order |
| 2 | 4 | one launch: the grid quantizes the input; workgroup 0 ranks each expert's routes with ballots in input order and writes the 16-row tile table | 16-row tiles, 2 K halves × 4 waves | fp32 rows; a route-sum launch |
| 4, 8, 16, 32 | 4 | the same | 16-row tiles gathered from the quantized input by route; 64 + 64 columns and 4 waves (m 4), 128 + 128 and 8 waves (8, 16), 4 waves with K steps in pairs (32) | fp32 rows and a route-sum launch at m 4, 8; fp8 rows through LDS and a route sum of fp8 rows at 16, 32 |
| 64–1024 | 5 | one launch: one workgroup per expert compacts its routes in input order while the rest of the grid quantizes the input | a gather launch (a coalesced XOR-swizzled LDS transpose from m 256) copies each tile's rows in tile-major order; stage 1 with 32-, 48- or 96-row tiles (m 64, 128, 256–1024) staged through LDS two K steps at a time, the next weights prefetched at m 64, 128, the quantized output staged in LDS for 16-byte stores except at m 128; groups of 2–3 row tiles of one expert per column sweep at m 512, 1024 | fp8 rows, a route sum of fp8 rows; 32×32×64 MFMA at m 64, 256, 512 |
| 2048, 4096 | 6 | the same plus a tile-list launch | 96- and 128-row tiles, in groups of 3 and 9 | the same, 16×16 MFMA |

**Porting** (read; not timed). `kernel_1.py`–`kernel_4.py` read tokens, hidden, inter, experts and top-k from the
call and build once per tuple; none checks hidden 6144 or its expert count; configuration comes from named constants
keyed mostly to exact token counts. The expert count sets the tile bookkeeping: `kernel_2.py` one wave, an expert a
lane, at most 64 experts, unchecked (§ Code 1); `kernel_4.py` two a lane, 128; `kernel_1.py` one workgroup of 512
threads; `kernel_3.py` one workgroup up to 256 experts and 128 tokens. `kernel_4.py`'s branches name 65 experts (§
Code 2). A port to another expert count re-derives that bookkeeping, the tile bound and the row tiles; to another
hidden or inter dim, the K parts and column tiles. `kernel_5/` and `kernel_6/` take only the token count: hidden,
experts, top-k and inter are literals, `_plan` raises outside 512–4096, and a new token count needs a row in every
table keyed by it (`_BLOCK_M`, `_STAGE1_KERNEL`, `_STAGE2_KERNEL`, `_SORT_CFG` in `kernel_5/`; `_OVERRIDE`, `_ROUTE`,
`_ROUTE_QUANT`, `_S1_GATHER`, `_S1_SPLIT`, `_FP4_REDUCE`, `_ES_PEEL` in `kernel_6/`), a stage-1 name the carried
`moe_kernels.py` knows or `_S1_LOCAL` maps; `kernel_6/`'s `_route_kernel` refuses 1 and 2 tokens (`(n * _TOPK) % 4
== 0`), and `kernel_5/`'s `_plan` asserts a sort block equal to stage 2's tile and sort experts + 64 ≤ 512.

## Code

### 1. 33-expert kernel: the lookup from a tile to its expert

`_map_expert_tile` (`kernel_2.py` line 519): a wave finds a tile's expert and first row from the expert counts
alone, lane l standing for expert l. Not above 64 experts: experts 64 and up get no tiles, unasserted; up to 128,
`_derive_tile` in `kernel_4.py`. Tile-to-group lookups: `../moe/grouped_group_mapping.md` §5.

```python
    prefix = _prefix64(prefix, lane)
    total = fx.Int32(gpu.shuffle_idx(prefix, 63, 64))
    mask = fx.Uint64(rocdl.ballot(T.i64, prefix > tile))
    expert = fx.Int32(64) - fx.Int32(fx.ctpop(mask))
```

### 2. 65-expert large-m kernel: the token counts it owns, what it reads from the call, a 65-expert switch

`_OWNED` (`kernel_4.py` line 3194; the entry reads tokens, experts and dims from the shapes); `PIPE2` (line 2724)
is one switch that names 65 experts. The comment holds at 4096 tokens only (§ Counter-signals).

```python
# Token count -> the batch size whose tuned constants ``build_moe_module`` applies: the owned pipeline's constants
# were chosen for a 33-expert layer, so a 65-expert batch takes those of the batch with the same routes per expert.
_OWNED = {256: 2048, 2048: 2048, 4096: 2048}
```

## Result

**The three all-m kernels** (latest run) **and the 257/256 fold kernel** (its one, earlier run) *(field, E1)*.
Bold: 1.03 or above; of those 1.031 alone is under 1.05. "–": not built for that count.

| Kernel | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 257 experts, inter 256, all-m | **2.489** | **2.016** | 0.137 | 0.925 | 0.180 | 0.820 | 0.813 | 0.314 | 0.855 | 0.372 | 0.431 | 0.793 | 0.741 |
| 257 experts, inter 256, fold | – | – | – | **1.113** | **1.079** | **1.112** | **1.094** | – | – | – | – | – | – |
| 33 experts | **1.272** | **1.109** | **1.052** | 1.021 | 0.973 | 1.022 | **1.053** | **1.186** | **1.237** | **1.285** | **1.670** | **1.090** | **1.072** |
| 65 experts, all-m | **1.316** | **1.085** | **1.031** | 0.984 | 0.965 | 0.998 | 1.012 | 0.898 | 0.958 | 1.020 | **1.238** | 0.868 | 0.811 |

The fold kernel's stored values are 1.139, 1.099, 1.025, 1.106 (32.9, 48.0, 76.0, 93.4 µs), m 32 under 1.03
*(field, E22)*; a later paired check on two GPUs read 1.030 there (`../moe/few_tokens.md` §2).

**The five newer kernels' earlier builds** (FlyDSL 0.3.2, aiter 0.1.21.dev66+gdbd8bf5bd, torch 2.11.0+rocm10.0.0;
the first of two runs, the second in its evidence line). The 257/512 large-m kernel with its two changes read 1.061,
1.161, 1.425, 1.649 *(field, E18)*. Bold: 1.03 or above; 1.049 alone under 1.05.

| Kernel | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 257 experts, inter 256, large-m *(field, E4)* | – | – | – | – | – | – | – | **1.246** | **1.505** | **1.587** | **1.800** |
| 257 experts, inter 512, fold *(field, E5)* | – | – | – | **1.049** | 1.025 | – | – | – | – | – | – |
| 257 experts, inter 512, large-m *(field, E6)* | – | – | – | – | – | 1.014 | – | **1.069** | **1.161** | **1.409** | **1.668** |
| 65 experts, mid-m *(field, E7)* | **1.193** | **1.135** | **1.123** | **1.156** | **1.179** | **1.152** | – | – | – | – | – |
| 65 experts, large-m *(field, E8)* | – | – | – | – | – | – | **1.230** | – | – | **1.365** | **1.276** |

Medians against aiter's (µs): 257/256 large-m 120.9, 247.2 at 512, 4096 (150.8, 445.1); 257/512 large-m 225.8,
363.6 (241.4, 607.0); 65 mid-m 96.7 at 4, 212.9 at 128 (115.6, 245.3); 65 large-m 234.8 at 256, 855.4 at 4096
(289.0, 1093.5); 257/512 fold 132.9 at 32 (139.9) *(field, E4, E5, E6, E7, E8)*. Every count passed the check.

## Evidence

Ruler of every run: a one-sided Student-t lower bound of aiter's time over the kernel's (E1). E4–E15 measured the earlier builds of the five newer kernels, which keep their GPU code, the 257/512 large-m kernel
but for its head launch's sorted-id bound and its scale path at m 1024 (E18); E22 quotes values stored with kernels.

- E1 [2026-11, gfx950, FlyDSL ?, N=1, one-sided Student-t lower bound of aiter's time over the kernel's after 16 or 32 rounds of CUDA-graph replays with L2 flushed before each call, kernel times from a rocprofiler-sdk tracer (the 257/256 fold kernel: through Kineto), one MI355X] speedup over aiter in the latest run, per token count m 1–4096: 257/256 all-m 2.489, 2.016, 0.137, 0.925, 0.180, 0.820, 0.813, 0.314, 0.855, 0.372, 0.431, 0.793, 0.741; 33-expert 1.272, 1.109, 1.052, 1.021, 0.973, 1.022, 1.053, 1.186, 1.237, 1.285, 1.670, 1.090, 1.072; 65-expert all-m 1.316, 1.085, 1.031, 0.984, 0.965, 0.998, 1.012, 0.898, 0.958, 1.020, 1.238, 0.868, 0.811; 257/256 fold at m 8, 16, 32, 64: 1.113, 1.079, 1.112, 1.094, from an earlier run and not re-measured in the latest
- E2 [2026-10, gfx950, FlyDSL 0.3.2 (a pin installed over the image's FlyDSL, not read from the runs' logs; `../pitfalls/measured_a_different_build.md`), N=5, five separate runs made before the runs of E1 and E17; ruler not stated in the record] the five measurements of an unchanged kernel, in order: 33 experts m 1 0.921, 1.279, 1.261, 1.278, 1.258; m 2 1.011, 1.039, 1.033, 1.046, 1.049; m 8 0.994, 1.031, 1.009, 1.012, 1.019; m 16 0.983, 1.045, 1.036, 1.043, 1.039; m 32 0.974, 1.024, 1.003, 1.002, 0.991; m 64 1.008, 1.033, 1.025, 1.022, 1.030; 65 experts m 2 0.794, 1.049, 0.989, 1.014, 1.024; m 256 1.034, 0.968, 0.917, 1.026, 1.023; m 512 1.147, 1.092, 1.012, 1.107, 1.113 (the 33-expert and 65-expert all-m kernels)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=3, three of the ruler's input sets per token count, SQNR of the bf16 output between two runs] 48.35–51.87 dB at m 8, 16, 32, 64 (the 257/256 fold kernel's sources, byte-identical)
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=2, two runs of the ruler of E1 with the rocprofiler-sdk tracer, 16 timing rounds each] speedup over aiter 1.246, 1.505, 1.587, 1.800 at m 512, 1024, 2048, 4096; median kernel 120.85, 134.01, 179.83, 247.16 µs, aiter 150.82, 201.94, 285.59, 445.12 µs; accuracy passed, worst violation fraction 0 (257 experts, inter 256, the earlier build of the large-m kernel); a second run of the same build read 1.248, 1.473, 1.592, 1.812
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=2 at m 32, two runs of the ruler of E1 with the rocprofiler-sdk tracer, 16 timing rounds each; N=1 at m 64, 32 timing rounds] speedup over aiter 1.049 at m 32, 1.025 at m 64; median kernel 132.86 and 181.68 µs, aiter 139.94 and 186.19 µs; accuracy passed, worst violation fraction 0 (257 experts, inter 512, the kernel of the earlier build of the fold kernel, measured as a build that also ran m 64); a second run of that earlier build read 1.040 at m 32
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=2 at m 512–4096, two runs of the ruler of E1 with the rocprofiler-sdk tracer, 16 timing rounds each; N=1 at m 128, 16 timing rounds] speedup over aiter 1.014, 1.069, 1.161, 1.409, 1.668 at m 128, 512, 1024, 2048, 4096 (m 128 recorded as not faster than aiter); median kernel 203.92, 225.77, 247.51, 290.50, 363.60 µs, aiter 206.97, 241.43, 287.56, 410.69, 607.03 µs; accuracy passed, worst violation fraction 0 (257 experts, inter 512, the kernel of the earlier build of the large-m kernel, measured as a build that also ran m 128); a second run of that earlier build read 1.067, 1.147, 1.393, 1.662
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=2, two runs of the ruler of E1 with the rocprofiler-sdk tracer, 16 timing rounds each] speedup over aiter 1.193, 1.135, 1.123, 1.156, 1.179, 1.152 at m 4, 8, 16, 32, 64, 128; median kernel 96.73, 139.97, 179.29, 203.78, 206.31, 212.87 µs, aiter 115.55, 158.94, 201.43, 235.75, 243.53, 245.31 µs; accuracy passed, worst violation fraction 0 (65 experts, the earlier build of the mid-m kernel); a second run of the same build read 1.182, 1.137, 1.117, 1.151, 1.173, 1.150
- E8 [2026-11, gfx950, FlyDSL 0.3.2, N=2, two runs of the ruler of E1 with the rocprofiler-sdk tracer, 16 timing rounds each] speedup over aiter 1.230, 1.365, 1.276 at m 256, 2048, 4096; median kernel 234.80, 487.23, 855.38 µs, aiter 288.96, 665.60, 1093.51 µs; accuracy passed, worst violation fraction 0 (65 experts, the earlier build of the large-m kernel); a second run of the same build read 1.183, 1.382, 1.274
- E9 [2026-11, gfx950, FlyDSL ?, N=?, paired timing while the kernel was tuned: the version without the change over the version with it, minus one] the earlier build of the 257/256 large-m kernel: fp8 route rows and aiter's reduction in place of MXFP4 route rows and the FlyDSL route sum +0.0, +5.0, +6.1, +7.8% at m 512, 1024, 2048, 4096; a separate scale-shuffle launch in place of the sorted A-scale tiles built in LDS +4.2, +3.4, +3.3, +2.2%
- E10 [2026-11, gfx950, FlyDSL ?, N=?, paired timing, as E9] the earlier build of the 257/512 large-m kernel: the version before the persistent expert-stationary stage 2 with next-panel prefetch +1.5, +6.1, +4.7% at m 1024, 2048, 4096
- E11 [2026-11, gfx950, FlyDSL ?, N=?, paired timing, as E9] the earlier build of the 257/512 fold kernel: the routing sort and zeroing of `out` outside stage 1 +3.9% at m 32
- E12 [2026-11, gfx950, FlyDSL ?, N=?, paired timing, as E9] the earlier build of the 65-expert mid-m kernel: aiter's sort, quantization and zeroing in place of one FlyDSL prelude +3.8, +3.1, +3.1, +3.3, +3.3, +3.3% at m 4, 8, 16, 32, 64, 128; cached stage-2 weights without the 64-wide tiles +2.8, +2.5, +2.6, +2.8, +3.1, +2.3%
- E13 [2026-11, gfx950, FlyDSL ?, N=?, paired timing, as E9] the earlier build of the 65-expert large-m kernel: stage-1 activations not copied straight into LDS and the first weight slice not loaded a step ahead +7.0, +7.2% at m 2048, 4096
- E14 [2026-11, gfx950, FlyDSL ?, N=3, stress check, 3 tries per condition] every token count, including m 64 and m 128, on a stream limited to 16 and to 64 CUs and beside a second call on another stream agreed with the call alone within the accuracy bound: passed for the five kernels, byte-identical to the sources of the newer kernels' earlier builds
- E15 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count (24 graph replays), stress checks on MI355X] 0 differing tries for the earlier builds of the five newer kernels at every token count they are built for under (a) a stream limited to 16 CUs, one limited to 64 CUs, a second call with the same inputs on another stream, replays of one captured graph; (b) one CUDA graph replayed 24 times with three input sets copied into its buffers, each replay compared with an eager call on the same inputs; (c) two calls at once on two streams, each with its own input set and outputs, on unrestricted streams and on two streams limited to the same first 64 CUs, each compared with an eager call alone
- E16 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count, check (c) of E15 on the unmodified kernels] wrong output, tries out of 20 on unrestricted streams / on the shared 64 CUs: 33-expert m 1 16/20, m 2 19/20, m 4 18/20, m 8 19/20, m 16 19/20, m 32–4096 20/20; 65-expert all-m m 1 0/20, m 2 18/20, m 4–32 19/20, m 64–4096 20/20; 257/256 all-m m 1 0/0, m 2 0/3, m 4 20/20, m 8 0/20, m 16 20/20, m 32 19/20, m 64–128 20/20, m 256 19/20, m 512–2048 20/20, m 4096 20 of 20 unrestricted, then a GPU memory access fault in one of its grouped GEMM kernels; 257/256 fold 0 at every token count
- E17 [2026-11, gfx950, FlyDSL ?, N=1, the ruler of E1 with kernel times through Kineto, one MI355X] speedup over aiter in the run before the latest, per token count m 1–4096: 257/256 all-m 2.460, 2.024, 0.136, 0.909, 0.178, 0.827, 0.828, 0.311, 0.861, 0.372, 0.426, 0.808, 0.758; 33-expert 1.217, 1.090, 1.031, 1.024, 0.967, 1.018, 1.031, 1.192, 1.170, 1.263, 1.720, 1.073, 1.077; 65-expert all-m 1.282, 1.050, 0.979, 0.960, 0.941, 0.967, 0.969, 0.863, 0.954, 1.007, 1.221, 0.867, 0.803
- E18 [2026-11, gfx950, FlyDSL 0.3.2, N=500 tries per run (two streams, different inputs, the timing ruler's inputs), each output compared with the call alone, bitwise at m 1024, rows off by more than 4 at m 512] the 257/512 large-m kernel's build before at m 1024: 8, 6 and 8 wrong outputs of 2000 in three runs, one route row wrong per affected token, up to 45.75 off; stage 2 rerun alone on the captured stage-1 output reproduced them; the same without the split stage 1 at 1024: 2 of 1000; the kernel 0 of 1000, and the ruler of E1 (rocprofiler-sdk tracer, 16 rounds) 1.061, 1.161, 1.425, 1.649 at m 512, 1024, 2048, 4096, accuracy passed; the kernel at m 512: 0 of 1200 outputs with a row off by more than 4, worst 3.0, alone repeats up to 2.5
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=3 input sets per token count; SQNR of the bf16 output against the reference rounded to bf16, and a bound relative to the error of aiter's `fused_moe`] the 33-expert kernel with its fp8 stage-2 rows: 31.44–31.52 dB at m 16, 64, 512, 4096, the bound violated; with fp32 or bf16 rows instead, within the bound; aiter 46.93–47.34 dB. The 65-expert all-m kernel: 26.46–30.33 dB at m 1, 16, 512, violated; its truncations rounded to nearest even change SQNR by −0.053 to +0.078 dB and still fail. Every reading passes the 13 dB SQNR bound the accuracy check used then, and so the 10 dB bound it uses now
- E20 [2026-11, gfx950, FlyDSL ?, N=1, a separate run; ruler not stated in the record] the 257/512 fold kernel at m 32: 1.043, accuracy passed
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, every token count on streams limited to 16 and to 64 CUs and beside a second call of the same shape on another stream (the same inputs, outputs of its own), up to 3 tries a condition, each output against the kernel's own output alone: it differs when an element turns non-finite or lies further than 8 × 2^-8 × (|a| + mean |a|), 8 half-ulps of bf16, from the call alone's value a; no test case] the 257/512 large-m kernel (m 512–4096): differs at m 512 on 16 CUs, on 64 CUs and beside a second call; the 257/256 all-m kernel (m 1–4096): differs beside a second call at m 64, 128, 256, 512, 1024 and 2048 (FlyDSL fused MoE, hidden 6144)
- E22 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with each of three delivered kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] 257 experts, hidden 6144, top-9, m: speedup (µs): the 257/512 large-m kernel 512: 1.054 (226.0); 1024: 1.145 (249.0); 2048: 1.393 (293.0); 4096: 1.658 (363.0); the 257/256 fold kernel 8: 1.139 (32.9); 16: 1.099 (48.0); 32: 1.025 (76.0); 64: 1.106 (93.4); the 257/256 all-m kernel 1: 2.488 (10.7); 2: 2.005 (15.0); 4: 0.109 (240.0); 8: 0.917 (40.7); 16: 0.182 (290.0); 32: 0.79 (99.2); 64: 0.833 (125.0); 128: 0.309 (368.0); 256: 0.828 (159.0); the accuracy check stored with every one of these sizes reads passed
