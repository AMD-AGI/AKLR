---
title: FlyDSL — the kernels the baseline aiter ships, so you don't rewrite one
kind: topic
lever: flydsl_kernel_library
ops: [gemm, moe, attention]
dtypes: [any]
regimes: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 for the statements whose Evidence lines end with a check, each run again on a second GPU (on aiter 0.1.30 or 285579b62 with FlyDSL 0.5.0, as each sentence says); the rest is source-semantics, read from aiter dbd8bf5, and from aiter a6c759b1f (0.1.30.dev236) for the fp8 block-scaled 8-wave kernel; the Unverified record rests on a field record
sources:
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/hgemm_dispatch.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/small_m_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/preshuffle_gemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_epilogue.py
  - ROCm/aiter@dbd8bf5:aiter/ops/gemm_op_a8w8.py
  - ROCm/aiter@dbd8bf5:aiter/tuned_gemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/moe_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/mxfp4_kname.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/fhmoe.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/moe_sorting.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/moe_reduce.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/linear_attention_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/linear_attention_prefill_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/mla_reduce_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/fused_moe.py
  - ROCm/aiter@dbd8bf5:aiter/mla.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_a8w8_blockscale.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
---

# The FlyDSL kernels in the baseline aiter

**This is about reading or copying aiter's kernels, not writing your own.** The kernels below are in
`aiter/ops/flydsl/` of the baseline aiter: host wrappers there, kernel bodies under
`kernels/`. A path given in full is from aiter's root; after that a file is named without its directory, and
`kernels/…` is `aiter/ops/flydsl/kernels/…`. Read them to know what you
are racing, and copy code out of them if you reuse it. The dense GEMMs come first; the other FlyDSL families in
that directory (MoE, linear attention, MLA reduce, EP dispatch/combine and smaller fused ops) are mapped in
§ Other FlyDSL families below.

## Route here when
- You are about to write a FlyDSL GEMM and should first check what aiter's tuned table runs at your (m, n, k):
  where a row names FlyDSL, that HGEMM is the baseline you race.
- You need to know which aiter FlyDSL GEMM a tuned row runs, and how its split-K reduces.
- You need to find the FlyDSL kernel behind a non-GEMM aiter op, what selects it, and whether it is
  reproducible run to run.

**Go to `flydsl_authoring_method.md`** once you have established that nothing here fits, and to
`../../gemm/INDEX.md` for writing a dense GEMM.

What decides is whether a bf16 row names `flydsl` at your M or a padded M (§ How the bf16 path is reached, step 2;
`get_GEMM_A16W16_config(M, N, K, bias, dtype, otype)` returns its `libtype`), not whether aiter has a FlyDSL
kernel for the dtype. Where one does, aiter's `flydsl_hgemm` called with that row's configuration took the
baseline's time within 2% at N 1024 × K 7168 m 1, 16 and 128, N 4096 × K 4096 m 1 and N 7168 × K 2048 m 1, and
2.6% less at N 4096 × K 4096 m 128, a gain this small can differ by GPU and is to be timed at your own shape
*(field, E2)*: reusing it gains nothing, your kernel races it. A deterministic GEMV / wave-split-K FlyDSL kernel
written for N 1024 × K 7168 (not in aiter) took 0.74x the HGEMM's time at m 1, 0.96x at m 16 (a gap this small
can differ by GPU: time it at your shape) and 1.17x at m 128 *(field, E2)*. Where no row names FlyDSL, the HGEMM
at the nearest row's configuration is far behind: at N 7168 × K 2048 m 4096 the baseline, a non-FlyDSL kernel,
took 0.55x its time *(field, E2)*; at N 1024 × K 7168 m 512, where the baseline is an asm kernel, the HGEMM at the
m 256 row's configuration was within 2% of it *(field, E2)*. Read aiter's kernel there as code, and tune its configuration at your shape
before you race against it. Measured on aiter 0.1.30 with FlyDSL 0.5.0, whose gfx950 HGEMM body is
`kernels/gemm_a16w16_gfx950.py`, not the files of the table below.

## Dense GEMM families (gfx950)

| Family | Entry → body | Reached from |
|---|---|---|
| bf16/fp16 HGEMM | `flydsl_hgemm` (`aiter/ops/flydsl/gemm_kernels.py:859`) → `compile_flydsl_hgemm_kernel` (`kernels/hgemm_dispatch.py:10`) → `compile_hgemm_kernel` (`kernels/splitk_hgemm.py:98`) | a `libtype=flydsl` row of the bf16 tuned table, through `flydsl_gemm` (`aiter/tuned_gemm.py:474`) |
| bf16 small-M HGEMM | the same entry with `kernel_family="small_m"` → `compile_small_m_hgemm_kernel` (`kernels/small_m_hgemm.py:386`) | only a tuned row whose name carries the `_small_m` suffix; the catalog does not generate them (`gemm_kernels.py:652-685` is disabled) and the shipped tables name none |
| fp8/int8 per-token × per-channel, B preshuffled | `flydsl_preshuffle_gemm_a8` (`gemm_kernels.py:1022`) → `compile_preshuffle_gemm` (`kernels/preshuffle_gemm.py:127`) | a `flydsl_bpreshuflle_…` row of an a8w8 bpreshuffle table, through `gemm_a8w8_bpreshuffle_flydsl` (`aiter/ops/gemm_op_a8w8.py:164`); the op takes fp8 B only (`gemm_op_a8w8.py:730`) |
| fp8 8-wave, B preshuffled | `run_gemm_a8w8_bpreshuffle_8wave` (`aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py:265`) → `compile_fp8_gemm_8w` (`kernels/gemm_a8w8_8wave.py:326`) | the same tables, rows named `flydsl_bpreshuffle_8w_…` (`gemm_op_a8w8.py:181`) |
| fp8 block-scaled 8-wave, B plain or 16×16-shuffled (aiter 0.1.30; not in dbd8bf5) | `run_gemm_a8w8_blockscale` (`aiter/ops/flydsl/gemm_a8w8_blockscale.py:108` there) → `compile_gemm_fp8_8wave` (`kernels/gemm_a8w8_blockscale_8wave.py:42` there) | rows of the a8w8 block-scale tables named `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0` (plain B) or `…_ps1` (shuffled B) (`aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py:19-38` there) |

The small-M family is bf16 only, fixes `tile_m` 16 and one wave along M, and launches `ceil(M / 16)` row
blocks (`gemm_kernels.py:781-791`, `small_m_hgemm.py:403-409, 1402-1407`); its disabled catalog only
enumerated M ≤ 16.

The block-scaled 8-wave kernel has one tile, 256×256×128 (an assert, `gemm_a8w8_blockscale_8wave.py:60` there), and
launches ⌈M / 256⌉ · ⌈N / 256⌉ workgroups of eight waves (`:988`), each running its tile's whole K loop: the loop a
workgroup runs does not shorten as M falls below 256. Count those workgroups against the 256 CUs before porting it:
on a per-row-scaled fp8 GEMM a 4-wave kernel was faster with 160 or fewer 8-wave workgroups and the 8-wave one with
200 or more (`../../moe/grouped_tile_pricing.md` §2). Its limits are in `flydsl_knob_space.md`.

## How the bf16 path is reached

1. `aiter.tuned_gemm.gemm_a16w16` (`aiter/tuned_gemm.py:290`) is the entry: time aiter through it.
2. The lookup (`get_GEMM_A16W16_config`, `tuned_gemm.py:130`) matches `(gfx, cu_num, M, N, K, bias, dtype,
   outdtype, scaleAB, bpreshuffle)`, with M as is, then padded twice by `get_padded_m` (the padding is in
   `../../gemm/small_m.md` §7).
3. A `flydsl` row is used only if FlyDSL is importable on an architecture it supports
   (`is_flydsl_available`, `aiter/ops/flydsl/utils.py`) and its `kernelName` is in the catalog or parses with
   `_HGEMM_KERNEL_RE` (`gemm_kernels.py:45, 579`); otherwise the lookup moves on, with a logged warning when
   only the name failed (`tuned_gemm.py:163-175`).
4. Without a tuned row the default is hipBLASLt, asm, skinny, Triton or torch, never FlyDSL: **a FlyDSL GEMM
   runs only where a tuned row names it.** The lookup says which in its log: `shape is M:…, N:…, K:… … not found
   tuned config in <the bf16 table>, will use default config! using <libtype> solution:<n>` (`tuned_gemm.py:231-232`).
   `using torch solution:0` means the baseline at that (M, N, K) is `torch.matmul` and none of aiter's FlyDSL
   kernels: run the baseline once per workload and read that line before planning.
5. In aiter 0.1.30 `flydsl_gemm` (`tuned_gemm.py:713` there) hands the bias to the kernel only when the row's
   policy is not skinny (`sk`), the output dtype is the input dtype and the bias has that dtype; otherwise it
   adds the bias after the GEMM as `result.to(bias.dtype) + bias` *(field, E3)*. On gfx950 a row with an fp32
   `outdtype` (all 55 shipped fp32 rows are `ft`) writes fp32 from the kernel: at m 1, N 6144, K 2048 every
   output element was off the bf16 grid and the relative error against an fp32 reference was 3.1e-7, against
   about 4e-3 for a bf16 output *(field, E3)*. Moving a shape from a bf16 row to an fp32 row so changes precision
   and doubles the output bytes. With an fp32 output and a bf16 bias the add after the GEMM rounds the result to
   bf16 first: no output element kept fp32 precision *(field, E3)*; no shipped row has that combination. Only the
   skinny policy writes the input dtype and casts it; it never fuses a bias, and `get_flydsl_hgemm_kernel_params`
   rejects `sk` names with `bias1` or a non-bf16 output (`gemm_kernels.py:134-144` there).

## How the fp8 block-scaled path is reached

Read from aiter dbd8bf5; the dispatch of aiter 0.1.30 was not read here, so check each step on your build.

1. `aiter.ops.gemm_op_a8w8.gemm_a8w8_blockscale_bpreshuffle` (`aiter/ops/gemm_op_a8w8.py:913`) is the entry for a
   shuffled B: time aiter through it.
2. It looks (M, N, K) up in the block-scale bpreshuffle table with `get_CKGEMM_config` (`gemm_op_a8w8.py:453`,
   called at `:1062`), M as given and then padded twice (`:480`).
3. A row runs the kernel its `libtype` names: Triton, CK-Tile, CK, asm, Opus or FlyDSL (`:1067-1121`). In aiter
   0.1.30 the FlyDSL rows are the `flydsl_blockscale_8w_…` names of § Dense GEMM families.
4. Without a row the lookup logs `shape is M:…, N:…, K:…, not found tuned config in <table>, will use default
   config!` (`:491-492`) and the call runs the CK kernel's default instance (`:1123`), not a FlyDSL kernel. Run the
   baseline once per workload and read that line: where it appears, a FlyDSL kernel aiter ships for the op is not
   the baseline but a kernel to time beside it.

## Split-K: how each family reduces

| Family | Reduction | Run to run |
|---|---|---|
| HGEMM | split 0 writes zero (or the bias) into C with `sc0 sc1` stores and raises a per-tile signal; the other splits spin on it; every split rounds its partial to the output dtype and adds it into C with a bf16x2/f16x2 `atomicrmw fadd` at agent scope; the last arrival resets the tile's counter and signal (`splitk_hgemm.py:401-504, 1015, 1059-1066`). No workspace. aiter 0.1.30's gfx950 HGEMM differs: it adds the bias into the first K slice's fp32 accumulator, and its semaphore is a ticket that advances by split-K per launch and is never reset *(field, E5)*. | **not bitwise reproducible** once an output element receives 3 or more adds; a bias preloaded into C counts as one. On aiter dbd8bf5's `splitk_hgemm.py`, bf16, K 6144, m 1–64, N 512–16384: 399 of 400 launches differed from the first at split-K 2 with a bias and at 3, 4 and 8, at all 13 places; none at split-K 1, or 2 without a bias (16 × 2048) *(field, E4)*. On aiter 0.1.30's HGEMM split-K 2 with a bias differed in none of 400 (16 × 2048), split-K 3, 4 and 8 in 345–399 *(field, E4)*. Count distinct outputs: at 16 × 16384, split-K 3, 400 launches gave only 2, so a short run can look reproducible. Each split rounds its partial to bf16: SNR against fp32 is 55.6, 52.2, 50.9, 50.0 and 47.9 dB at split-K 1, 2, 3, 4 and 8 (16 × 2048 × 6144) *(field, E4)*. For identical bytes use split-K ≤ 2 with no bias preloaded into C, or a fixed-order fold (the preshuffle row). |
| fp8 8-wave | no split-K: its kernel names carry only the tile, `waves_per_eu` and `xcd_swizzle` (`gemm_a8w8_bpreshuffle_8wave.py:247-262`). | — |
| fp8/int8 preshuffle | each split writes its own fp32 plane; the last split to arrive at a tile sums the planes in a fixed pairwise order and resets the tile's counter (`splitk_epilogue.py:29-161`). Workspace and counters are a persistent per-stream buffer (`gemm_kernels.py:989-1003`). | bitwise reproducible. Measured: no difference in 400 repeats at split-K 2, 4, 8 and 16. |

## Before you reuse one
- **It is dispatched only through a tuned row, at M or at a padded M.** On aiter 0.1.30, of bf16 calls through
  `gemm_a16w16`, 24 of 24 shapes with a FlyDSL row at their M ran FlyDSL, and so did 12 of 12 with a row only at a
  padded M (M 38 at N 12 × K 7168, M 75 at N 12 × K 2560); 0 of 18 with no row at M or at either padded M did
  (12 ran torch, 6 skinny) *(field, E5)*. Read `libtype` from `get_GEMM_A16W16_config` at your shape rather than
  looking for your M in the CSV.
- **Copy, do not import.** For a kernel that carries its own code, copy what you reuse into its sources and
  import it relatively.
- **Persistent buffers are an aiter choice.** aiter keeps its split-K scratch alive across calls: in aiter 0.1.30
  the HGEMM semaphore and signal and the preshuffle semaphore are cached per CUDA-graph capture
  (`capture_scoped_cache`) and the preshuffle workspace in a `functools.cache`; both builders returned the same
  buffers on the second call *(field, E5)*. Correctness there comes from the protocol, not from zeroing: the
  preshuffle reduce hands its semaphore back zeroed, and the HGEMM semaphore advances by split-K per launch (48
  words nonzero after 3 launches at m 32, N 1024, K 4096, split-K 2) *(field, E5)*. A kernel that allocates
  scratch per call, or reuses it across calls or graph replays, must zero its flags on every call or compare
  them against a value only that launch writes, such as the per-dispatch tag of the N 1536 × K 7168 kernel
  below. With that tag replaced by a constant, that kernel gave wrong outputs (SNR under 30 dB) in 22–29 of 80
  calls at m 16 and 3–5 of 80 at m 120 (eager only) with the input alternating between calls, and none at m 1 or
  384; with the tag, none at any of the four *(field, E5)*. A clean run proves nothing: test such a scheme with
  inputs that change between calls, eagerly and in graph replay, at every m path the kernel has.
- **Re-measure on your hardware and your shapes.** A tuned row was chosen on one machine's timing, and its lookup
  key (step 2 above) holds nothing of the build (`tuned_gemm.py:147-159`).

## bf16 GEMM kernels described in the case pages

FlyDSL bf16 GEMM kernels written for one (N, K) each. All are deterministic (no atomics): the nearest worked
designs for a new bf16 GEMM. Each row names the case page and section that describes the kernel, with code
excerpts. The case pages: `../../cases/k3_bf16_splitk_narrow_n.md` (K 7168 with N 144–3584),
`../../cases/k3_bf16_splitk_wide_n.md` (K 7168 with N 6016–8448, and N 7168 × K 35840),
`../../cases/k3_bf16_band_stream.md` (N 7168 at K 768–4224, N 18432 × K 1536, N 20480 × K 7168) and
`../../cases/k3_bf16_short_k_large_m.md` (N 1536 × K 128, N 163840 × K 256, N 2304 × K 1536, N 3072 × K 512).

| Kernel | Read it for | Case page, section |
|---|---|---|
| N 144 × K 7168 | split-K at every m with an in-launch fixed-order reduce; flags polled through an atomic monotonic `llvm.LoadOp` | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 768 × K 7168 | flag-gated reducer workgroups in the same launch, one reducer wave per sub-tile; K splits spread over the XCDs | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 1280 × K 7168 | reducer workgroups at m 16–112; 24-bit packed partials, 3 dwords per 4 values | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 1536 × K 7168 | flags compared against a per-dispatch tag (`llvm.amdgcn.dispatch.id`), so nothing is reset per call | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 2112 × K 7168 | reducer workgroups for mid m; a split-major XCD order for the m=893 fold | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 3584 × K 7168 | every split reduces its share of the tile's rows from planes laid out on whole cache lines | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism; its wait in § Counter-signals |
| N 7168 × K 768 | short K split across a workgroup's waves and summed in LDS; a per-wave LDS DMA ring for m 17–32 | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 7168 × K 1536 | aiter's async-LDS HGEMM without split-K; operand-swapped MFMAs for vector epilogue stores; a tail launch | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 7168 × K 1792 | kernel arguments preloaded into SGPRs (`amdgpu-kernarg-preload-count`) on a multi-stage LDS DMA ring | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 1536 × K 128 | K = 128 in one LDS tile, with no ring and no K loop; per-m tiles and `sc1` C stores | [k3_bf16_short_k_large_m.md](../../cases/k3_bf16_short_k_large_m.md) § Mechanism |
| N 6016 × K 7168 | split-K 2 folded through dispatch-tagged chunks, no flags, at m ≤ 32; N-tail tiles | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism; its wait in § Counter-signals |
| N 6144 × K 7168 | the last split by index (split count − 1), not by arrival, waits on the other splits' flags and reduces mid-m tiles; three N-waves; 48-column split-2 tiles at small m | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism; its wait in § Counter-signals |
| N 6288 × K 7168 | two workgroups per column strip, each half of K, polling each other's launch-tagged partials | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism; its wait in § Counter-signals |
| N 7168 × K 3584 | the N 7168 × K 1792 streaming design at K = 3584, plus a tiled path for m ≥ 893 | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 8448 × K 7168 | appended reducer workgroups with 24-bit packed partials switched per row | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism; its wait in § Counter-signals |
| N 18432 × K 1536 | one workgroup per CU storing a 72-column line-aligned block plus a strip slice, computed as a 96-wide tile | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 163840 × K 256 | very wide N, short K: K over a workgroup's waves summed in LDS; the kernel's pointer arguments all preloaded into SGPRs | [k3_bf16_short_k_large_m.md](../../cases/k3_bf16_short_k_large_m.md) § Mechanism |
| N 20480 × K 7168 | one workgroup per CU streaming an 80-column band of B at m ≤ 112, with a per-m K stagger; waves with no rows below m skip the last A DMA | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 7168 × K 35840 | split-K 8 or 2 with each slice on its own XCDs, folded in the same launch; whole-row-multiple head tiles plus a split-K tail launch at m = 2732 and 9397 | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism; its wait in § Counter-signals |
| N 7168 × K 4224 | the N 7168 × K 3584 design at K = 4224, with split-K over one M block folded in fixed order at m 49–112 | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 2304 × K 1536 | a per-row LLVM scheduler strategy (`amdgpu-sched-strategy`); two tiles per persistent workgroup, the second walking K in reverse | [k3_bf16_short_k_large_m.md](../../cases/k3_bf16_short_k_large_m.md) § Mechanism |
| N 3072 × K 512 | a persistent grid with no barrier between tiles: the K-block barrier mid-block, C staged per wave, the ragged last round as smaller tail items; half of each XCD's workgroups start late | [k3_bf16_short_k_large_m.md](../../cases/k3_bf16_short_k_large_m.md) § Mechanism |

Three of these designs timed against aiter v0.1.29's tuned bf16 GEMM, as aiter's time over the kernel's: N 768 ×
K 7168 (split-K 16 with appended reducers) 0.85, 0.89 and 0.80 at m 7, 56 and 98, so aiter is faster there; N
18432 × K 1536 (72-column band) within 2% at m 8, 64 and 112; N 20480 × K 7168 (80-column band) within 2% at m 7
and 112 and 1.13 at m 56 *(field, E6)*.

## FlyDSL MoE kernels described in the case pages

FlyDSL fused-MoE kernels of `../../cases/fused_moe_interleave_swiglu.md` (clamped SwiGLU on gate/up-interleaved
weights, hidden 4096, top-6) and `../../cases/fused_moe_shuffled_16x16.md` (16×16-shuffled weights, hidden 6144,
top-9). All take MXFP4
weights with E8M0 scales per 32 and are held to an error bound, not to bitwise equality; each picks its configuration per
token count and compiles it on that count's first call, and a stage configured alike for several token counts is
compiled once for all of them (stage 2 of the 257-expert kernel for 8–64 tokens). Copy their techniques, not their
host structure: three of them (the 257-expert kernel for 1–2 tokens, the 33-expert and the 65-expert kernel) cache
their launch in a module-level dict filled from the launch function, and the first reads its own file there:
compile in a `functools`-cached compile function instead, and keep I/O out of launch code. Stage 2 either adds the routing-weighted rows into `out` with atomics or sums each token's
routes in a fixed order; the form differs between kernels and, within some, between token counts or between rows
(one kernel writes a token with exactly one local route directly and adds the others atomically; with top-1 a row
has one writer). The case pages say which form runs at each token count; in a kernel of your own, look
for atomic adds to `out` in its stage-2 epilogue. How the kernels map work and what moved them:
`../../moe/grouped_sorted_tokens.md`. Several items below run only at token counts where their kernel is not the
one to use (aiter or another kernel is faster there); the rows give the token counts.

| Kernel | Read it for | Case page, section |
|---|---|---|
| clamped SwiGLU, gate/up interleaved, hidden 4096, top-6, at 1–8 tokens (256 experts at inter dim 256 or 512, 32 or 64 local of 256 at inter dim 2048: one source) | when M·topk ≤ 64, no routing launch: each route finds its local expert from `expert_mask` with `ballot` + `ctpop`, and K is split over 4 waves and summed in LDS; bf16 MFMA on fp4 weights converted with `cvt_scalef32_pk_bf16_fp4`; non-temporal stage-1 weight loads only under expert parallelism; stage 2 sums the routes in LDS | [fused_moe_interleave_swiglu.md](../../cases/fused_moe_interleave_swiglu.md) § Mechanism, 1–8 tokens |
| the same four layers at 16–256 tokens (one source each; the 32-local, 64-local and inter-512 kernels with copies of the aiter FlyDSL modules they build on, no aiter import at run time) | the routing rebuilt inside stage 1 by every workgroup up to 128 tokens (ballot ranks, or an LDS histogram and a prefix scan), `out` zeroed in stripes for an atomic stage 2; expert blocks cut to the routes (16-row blocks, or 32-row blocks holding at most 8 or 16 routes with the MFMAs of rows 16–31 skipped); each block's K loop started at a staggered K tile; MX-fp8 activations quantized inside stage 1's A loader (the 32-local kernel at 32–128 tokens) | [fused_moe_interleave_swiglu.md](../../cases/fused_moe_interleave_swiglu.md) § Mechanism, 16–256 tokens |
| 16×16-shuffled weights, hidden 6144, top-9, 257 experts, inter dim 256, at 8–64 tokens | the routing sort folded into stage 1, rebuilt per workgroup with an LDS histogram and a DPP scan (`../../moe/few_tokens.md`); MXFP4 quantization of the activations inside stage 1; a bf16x2 atomic stage 2 ported from aiter's `mxfp4_gemm2.py`, with kernel arguments preloaded into SGPRs | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 4–128 tokens (the 257/256 fold kernel) |
| the same layer (257 experts, inter dim 256), the kernel for 1–2 tokens | `ds_bpermute` gathering packed MXFP4 activations into MFMA lane order (m 1, 2) | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 1–2 tokens (the 257/256 all-m kernel) |
| hidden 6144, top-9, 33 experts, inter dim 2048 | one XCD remap for every GEMM, with several row tiles grouped inside an expert (m ≥ 512); one aligned scale dword reused across column halves and K slices; stage-2 route rows stored as fp8 and summed in a fixed order (m 16, 32, 64 and m ≥ 128) | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, the 33-expert kernel's table |
| hidden 6144, top-9, 65 experts, inter dim 2048 (the kernel built for every m) | at m = 1, split-K over the waves of one workgroup with SiLU and requantization after the LDS sum; the whole stage-2 K panel in LDS so the MFMA loop needs no cross-wave barrier (m 512, 1024) | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 1–2 tokens and 256–4096 tokens (the 65-expert all-m kernel) |

On the 257-expert layer (hidden 6144, top-9, inter dim 256), as aiter's fused-MoE time over the kernel's: the
8–64-token kernel 1.13, 1.11, 1.03 and 1.11 at 8, 16, 32 and 64 tokens (the 3% at 32 tokens can differ by GPU: time
it at your count); the all-m kernel 2.46 and 2.00 at 1 and 2 tokens, but 0.93, 0.18, 0.75, 0.82, 0.31 and 0.85 at
8, 16, 32, 64, 128 and 256 tokens, its configurations at 16 and 128 tokens being far off *(field, E7)*
*(field, E8)*. Removing the 8–64-token kernel's stage-2 kernel-argument preload makes no difference (under 1% at
8–64 tokens) *(field, E7)*. The all-m kernel matches aiter's output only to 19.9 dB SNR at 1 token (27–30 dB at
2–256) *(field, E8)*.

## Other FlyDSL families in the baseline aiter

Same layout as the GEMMs: host wrapper in `aiter/ops/flydsl/`, body under `kernels/`, and nothing runs unless
`is_flydsl_available()` (`aiter/ops/flydsl/utils.py:72`). `aiter.fused_moe.fused_moe` (`aiter/fused_moe.py:470`) is
the entry: price aiter's MoE through it, in sglang's environment. Only what § Not for gfx950 lists is kept off gfx950 by its source; the families were not each run on
gfx950.

### MoE (grouped GEMM)

How these kernels map work and what moved them: `../../moe/grouped_sorted_tokens.md`; how they relate to FlyDSL
v0.3.2's own `kernels/moe/`: `../moe.md` § grouped_sorted_tokens §1.

| Family | Computes | Entry → body | Reached from |
|---|---|---|---|
| 2-stage MoE, fp4/fp8 weights | stage 1: gate+up GEMM over expert-sorted rows plus the activation, optionally quantizing its output to fp4/fp8; stage 2: down GEMM, router-weighted | `flydsl_moe_stage1` (`aiter/ops/flydsl/moe_kernels.py:1884`), `flydsl_moe_stage2` (`moe_kernels.py:2277`) → `compile_mixed_moe_gemm1` / `compile_mixed_moe_gemm2` (`kernels/mixed_moe_gemm_2stage.py:30, 91`) → `compile_mixed_moe_gemm1_common` / `compile_mixed_moe_gemm2_common` (`kernels/mixed_moe_gemm_2stage_common.py:127, 3425`) | `fused_moe` → `get_2stage_cfgs` (`aiter/fused_moe.py:2142`): a tuned row whose `kernelName1`/`kernelName2` start with `flydsl_` (`fused_moe.py:2571-2579`) |
| 2-stage MoE, bf16 activations × fp4/int4 weights | the same two stages | the same entries; `compile_flydsl_moe_stage1/2` (`moe_kernels.py:641, 728`) send this dtype pair to `compile_gemm1_a16w4_port` (`kernels/moe_2stage_a16wmix/gemm1.py:375`) / `compile_gemm2_a16w4_port` (`kernels/moe_2stage_a16wmix/gemm2.py:304`) | as above |
| a4w4 "mxmoe" | the two stages for MXFP4 activations and weights, N and K tiles fixed at 256 | `flydsl_mxfp4_gemm1` (`aiter/ops/flydsl/mxfp4_gemm1_kernels.py:70`) → `compile_gemm1_a4w4_port` (`kernels/mxfp4_gemm1.py:775`); `flydsl_mxfp4_gemm2` (`mxfp4_gemm2_kernels.py:102`) → `compile_gemm2_a4w4_port` (`kernels/mxfp4_gemm2.py:86`) | rows named `flydsl_mxmoe_g{1,2}_a4w4_<BM>x256x256[_flag…]` (`fused_moe.py:2522`; grammar `aiter/ops/flydsl/mxfp4_kname.py:7-9`) |
| v2 stage 2 | stage 2 only, behind whichever stage 1 the row names, mxmoe included | `mxfp4_moe_gemm2` (`kernels/mxmoe_dispatcher.py:616`) → `gemm2_body_v2` (`kernels/mxmoe_gemm_v2.py:221`) | `kernelName2` = `flydsl_moe2_layout_…` (`fused_moe.py:1899, 2612-2617`; grammar `mxfp4_kname.py:19-24`) |
| FHMoE | the 2-stage MoE over MXFP4 routed experts plus one FP8 E4M3 shared expert, id `E - 1` (`aiter/fhmoe.py:74-89`) | `flydsl_fhmoe_stage1` / `flydsl_fhmoe_stage2` (`aiter/ops/flydsl/fhmoe.py:253, 339`) → `compile_mixed_fhmoe_gemm1/2` (`kernels/fhmoe.py:17, 85`) → the same `_common` builders | `fused_moe` with `shared_w1`… or `shared_expert_id` set (`fused_moe.py:507-516`) → `aiter/fhmoe.py`; rows of `aiter/configs/tuned_fhmoe.csv` (`AITER_CONFIG_FHMOE`) |
| MoE sorting | counting sort of the `(slot << 24) \| token` ids into expert blocks: `sorted_token_ids`, `sorted_weights`, `sorted_expert_ids`, `num_valid_ids` | `flydsl_moe_sorting_fwd` (`aiter/ops/flydsl/moe_sorting.py:19`) → `moe_sorting_flydsl` (`kernels/moe_sorting_kernel.py:1934`) | `AITER_USE_FLYDSL_MOE_SORTING=1`; the default is Opus (`fused_moe.py:63-66, 368-377`) |
| top-k reduce | `Y[t] = Σ_k X[t, k]` over a token's per-slot rows, with optional EP mask and weights | `_run_moe_reduction` (`moe_kernels.py:1017`) → `compile_moe_reduction` (`kernels/moe_reduce.py:206`) | stage 2 in `reduce` mode; the v2 stage 2 `reduce` epilogue (`fused_moe.py:2125`) |
| split-K stage-1 activation | activation × up over split-K partials, then optional fp4/fp8 quant and the sorted e8m0 scale write; SwiGLU variant for the interleaved layout | `_get_compiled_silu_fused` (`moe_kernels.py:1319`) → `build_silu_and_mul_fq_module` (`kernels/silu_and_mul_fq.py:32`); `flydsl_swiglu_and_mul_interleaved` (`moe_kernels.py:1348`) → `build_swiglu_and_mul_module` (`kernels/swiglu_and_mul.py:33`) | FlyDSL stage 1 with `k_batch` > 1 and interleaved gate/up or fp4 output (`moe_kernels.py:1763-1847`; other split-K stage 1 runs aiter's HIP `silu_and_mul`/`swiglu_and_mul`, `:1849-1871`); CK-Tile split-K stage 1 on interleaved weights (`fused_moe.py:4036-4061`) |
| MegaMoE v2 | dispatch, GEMM1, GEMM2 and combine in one launch over mori shmem | class `MegaMoEV2` (`kernels/mega_moe/mega_moe_v2.py:25`) | no aiter op; import it directly |
| EP dispatch/combine, intranode | expert-parallel token dispatch and weighted combine between the GPUs of one node | `FlyDSLDispatchCombineIntraNodeOp` (`kernels/flydsl_dispatch_combine_intranode_op.py:548`; `dispatch` :1086, `combine` :1415) → `make_dispatch_kernel` / `make_combine_kernel` (`kernels/flydsl_dispatch_combine_intranode_kernel.py:68, 420`) | `all2all_backend == "flydsl"` (`aiter/dist/device_communicators/communicator_cuda.py:134`) → `FlyDSLAll2AllManager` (`aiter/dist/device_communicators/all2all.py:116`); needs mori |

**A FlyDSL MoE can run without a FlyDSL row.** When no tuned row names a FlyDSL kernel, `get_2stage_cfgs` still
picks FlyDSL for per-1x32 fp4/fp8 activations and weights (pre-shuffled, fused gate+up, no stage-1 weighting),
with tiles chosen by token count and stage 2 in `atomic` mode (`fused_moe.py:2748-2851`; `AITER_FLYDSL_FORCE`,
default `1`, admits activations other than SwiGLU/SiTUv2), and for int4 weights through the a16wi4 port
(`:2707-2747`). SwiGLU with interleaved gate/up and non-fp8 weights goes to CK-Tile before either check
(`:2672-2699`). The fmoe table is `aiter/configs/tuned_fmoe.csv` merged with every
`aiter/configs/model_configs/*tuned_fmoe*.csv`, unless `AITER_CONFIG_FMOE` names a file (`aiter/jit/core.py:116-119,
419-440`).

| Family | Main knobs | Run to run |
|---|---|---|
| 2-stage, stage 1 | name `flydsl_moe1_a{A}_w{W}_{out}_t{M}x{N}x{K}` plus `_w{n}` waves per EU, which pads stage-1 LDS to 160 KiB / (n + 1) + 1 bytes, unless the tile's own LDS is larger, so that at most n workgroups share a CU (`mixed_moe_gemm_2stage_common.py:341-348`). It caps no registers, but the compiler sizes VGPRs for the occupancy the LDS allows: on FlyDSL 0.5.0, 144, 136, 132 and 132 VGPRs at n 1, 2, 4 and 8 for a 32×128×256 tile (LDS 82048, 55424, 33792 and 25600 B), 172, 158 and 158 at n 1, 3 and 8 for 64×128×256 *(field, E9)*; read `.vgpr_count` in the ISA (`FLYDSL_DEBUG_DUMP_ASM=1`) to change occupancy by registers. n is a timing choice: on a fused MoE of 896 experts, top-16, model dim 3584, inter dim 384 (a kernel with its own copy of this builder), n 4 took 0.86x the time of n 1 at 128 tokens and n 3 0.90x at 2732 tokens *(field, E9)*. The `rocdl.waves_per_eu` attribute is set only on heterogeneous-B (FHMoE) builds (`:158, 3307-3311`), and there by a walk before `.launch()`, which FlyDSL v0.3.2 loses (`../language/limits.md`, Unclassified), `_kb{n}` split-K, `_bnt{n}` B cache mode, `_go` mock gate-only, `_gui` interleaved gate/up (fp8 A), `_xcd{n}` XCD swizzle, `_kw{n}` intra-block K waves, `_fp4`/`_fp8` fused output quant, `_sbm{n}` sort block (`moe_kernels.py:59-76, 162-284`). With fp8 activations × fp4 weights, a row's `tile_n` 256 runs as 128 when `inter_dim % 256 != 0` (`:140-159, 1569-1570`). With fp8 activations `tile_k` 128 does not build: `pack_K` is fixed at 2 (`mixed_moe_gemm_2stage_common.py:190`), so one 128-byte K step leaves no MFMA in the phase plan (`:371, 394`) and the plan divides by its zero phase count (`ZeroDivisionError`, `:405`); stage 2 takes `pack_K = min(2, tile_k // 128)` (`:3498`) | `_kb` > 1 adds partials into a zeroed bf16/f16 buffer with `atomicrmw fadd` (`mixed_moe_gemm_2stage_common.py:2733-2747`, buffer `moe_kernels.py:1601-1605`): arrival order is not fixed, so not bitwise reproducible once three or more partials meet. Without split-K: plain stores. |
| 2-stage, stage 2 | tiles; `atomic` or `reduce`; `_persist`, `_bnt{n}`, `_xcd{n}` (`moe_kernels.py:287-338`). `tile_k` 256 runs as 128 when `inter_dim % 256 != 0` (`:119-137, 2099`). `AITER_FLYDSL_FORCE_REDUCE=1` forces `reduce`, and so does an output above 4 GiB (`:2084-2092`) | `atomic`: every (token, slot) row is added into the output with a bf16/f16 atomic fadd (`mixed_moe_gemm_2stage_common.py:5210, 5348-5374`), so a token's top-k contributions meet in no fixed order: not bitwise reproducible at top-k ≥ 3. `reduce`: per-slot rows, then `moe_reduce` sums the slots in index order (`moe_reduce.py:165-181`). |
| a16w4 / a16wi4 stage 2 | `TILE_N`, `TILE_K`, `xcd_swizzle`, `b_cache_mod` (`moe_2stage_a16wmix/gemm2.py:446` in aiter 285579b62); `persist` only when `flydsl_a16w4_gemm2` is called directly. `waves_per_eu` is passed as a `rocdl.waves_per_eu` attribute and changes nothing on FlyDSL 0.5.0: with 8 the ISA is byte-identical to the one without (110 VGPRs with int4 weights, 154 with fp4) *(field, E10)* | with fp4 weights (a16w4), always the bf16 atomic scatter, the name's `reduce` ignored; with int4 weights (a16wi4) the name's `reduce` reaches the builder (`moe_kernels.py:793, 2082-2127` there): per-(token, slot) rows stored with no atomic instruction (0 in the ISA against 16 in the `atomic` build), then `moe_reduce` in slot order *(field, E10)*. Read `epilog` in the builder of your aiter version. |
| mxmoe gemm1 | `BM` with `nt` and `f16in` (inline activation quant) from the legal set (`mxfp4_gemm1_kernels.py:11-17`); `xcd{n}` (`mxfp4_kname.py:53-63`) | no atomics in `kernels/mxfp4_gemm1.py` |
| mxmoe gemm2 | `BM`; `atomic` (else non-atomic), `nt`, `f4out`, `cshuffle` (`mxfp4_kname.py:66-87`; legal set `mxfp4_gemm2_kernels.py:11-23`) | `atomic`: bf16 `atomicrmw fadd` (`kernels/mxfp4_gemm2.py:787-866`), order not fixed; non-atomic: per-sorted-row output, then the HIP op `aiter.mxfp4_moe_scatter_reduce` (`fused_moe.py:1799`) |
| v2 stage 2 | tiles; `atomic` or `reduce`; `_persist`, `_nt`, `_sbm{n}`, `_bf16lds`, `_sp{n}` (`mxfp4_kname.py:19-24`) | `atomic`: packed bf16 buffer atomic add (`kernels/mxmoe_gemm_v2.py:888, 967`); `reduce`: `moe_reduce` as above |
| sorting, top-k reduce, split-K activation | sorting picks a one-shot or a 2- or 4-kernel multiphase path by token count (`moe_sorting_kernel.py:12-15`) | no atomics in their bodies |
| EP dispatch/combine | launch geometry per EP size and GPU from `kernels/mega_moe_tuning_config/` (`flydsl_dispatch_combine_intranode_op.py:138-208`; ships `flydsl_gfx950_mi355x_IntraNode_ep8.json`) | dispatch takes each token's receive slot from an integer atomic (`flydsl_dispatch_combine_intranode_kernel.py:173`), so the receive order varies run to run; combine adds a token's slots in fixed order (`:948-1000`) |

### Attention, linear attention and fused pre-attention ops

| Family | Computes | Entry → body | Reached from |
|---|---|---|---|
| GDR decode | one gated-delta-rule decode step: updates the per-sequence state and writes the output | `flydsl_gdr_decode` (`aiter/ops/flydsl/linear_attention_kernels.py:85`) → `create_vk_gdr_decode_kernel` (`kernels/gdr_decode.py:23`) | no aiter op, and `aiter.ops.flydsl` does not export it (`aiter/ops/flydsl/__init__.py:63, 80` are commented out); import the module directly |
| GDN prefill, hidden state ("K5") | the chunked gated-delta hidden-state recurrence: per-chunk `h` snapshots, `v_new`, final state | `chunk_gated_delta_rule_fwd_h_flydsl_opt` (`aiter/ops/flydsl/linear_attention_prefill_kernels.py:952`) → `compile_chunk_gated_delta_h_opt` (`kernels/chunk_gated_delta_h_opt.py:76`) | `chunk_gated_delta_rule_opt_vk(..., use_chunk_flydsl=True)` (`aiter/ops/triton/gated_delta_net/gated_delta_rule.py:446`; default `False`) → `aiter/ops/triton/_triton_kernels/gated_delta_rule/prefill/chunk.py:425-427`; bf16 with K = V = 128 |
| GDN prefill, prepare | the fused prepare stage (`w`, `u`, cumulative `g`) | `gdn_prepare_fwd_flydsl` (`linear_attention_prefill_kernels.py:1455`) → `compile_gdn_prepare` (`kernels/gdn_prepare.py:215`) | the same op with `use_prepare_flydsl=True`, when `gdn_prepare_flydsl_supported` (`:1434`) holds |
| causal conv1d, split q/k/v | the GDN/Mamba prefill depthwise causal conv, split into q, k and v | `causal_conv1d_split_qkv_flydsl_fn` (`aiter/ops/flydsl/causal_conv1d_flydsl.py:470`) → `build_causal_conv1d_flydsl_module` (same file, :31) | no aiter op; the framework picks the backend (`aiter/ops/triton/gated_delta_net/causal_conv1d_prefill.py:6-17`) |
| MLA decode reduce | combines the split-KV partial outputs and LSEs of MLA decode | `flydsl_mla_reduce_v1` (`aiter/ops/flydsl/mla_reduce_kernels.py:272`) → `compile_mla_reduce` / `compile_mla_reduce_splitk` (`kernels/mla_reduce.py:239, 1025`) | `aiter.mla.mla_decode_fwd` (`aiter/mla.py:537`) with `AITER_MLA_REDUCE_FLYDSL=1` (default off, `mla.py:93-116`), only for H 16, Dv 512, one query token, fp32 partials, bf16/fp16 output, on the two architectures `mla.py:19` lists, gfx950 one of them (`mla.py:19-21, 35-90`); `mla_reduce_kernels.py:240` calls gfx950 "permitted but unvalidated" |
| QK RMSNorm + RoPE + FP8 quant | per-token RMSNorm and GPT-J RoPE on Q and KV, optional FP8 group quant and SWA KV scatter, in one launch | `flydsl_qk_norm_rope_quant` (`kernels/qk_norm_rope_quant.py:1403`) | exported from `aiter.ops.flydsl`; no aiter op calls it |
| FP8 MQA logits | DeepSeek indexer logits, `Σ_h ReLU(⟨Q[m,h], K[n]⟩ · kv_scale[n]) · w[m,h]` | `flydsl_fp8_mqa_logits` (`kernels/mqa_logits/fp8_mqa_logits.py:451`) | exported; a drop-in for the Triton `fp8_mqa_logits`; no aiter op calls it |
| FP4 paged MQA logits | the same logits from an FP4 paged cache, decode and prefill/varlen | `flydsl_pa_mqa_logits_fp4` (`kernels/mqa_logits/pa_mqa_logits_fp4.py:638`); `flydsl_pa_mqa_logits_fp4_prefill` / `_varqlen` (`kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py:651, 810`) | exported; no aiter op calls them |
| fused compress attention | the V4 compressor boundary: online-softmax pool, RMSNorm, RoPE, optional FP8/FP4 cache scatter | `flydsl_fused_compress_attn` (`kernels/fused_compress_attn.py:2641`); HCA variant `flydsl_hca_compress_attn` (`kernels/fused_compress_attn_hca.py:1106`) | no aiter op; torch reference in `aiter/ops/torch_ref/fused_compress_attn.py` |

| Family | Main knobs | Run to run |
|---|---|---|
| GDR decode | `NUM_BLOCKS_PER_V_DIM`, `NUM_WARPS`, `WARP_THREADS_K`, defaults 1, 4, 8 (`linear_attention_kernels.py:37-40`), overridden from `aiter/ops/flydsl/gdr_decode_tuned.csv` keyed on dtype, state dtype, arch, batch, sequence length, K/V heads and K/V head dims (`:41-79`); the table holds gfx950 rows | one block per (batch, V head, V slice), reductions are warp shuffles (`gdr_decode.py:288-364, 419`); no atomics |
| GDN prefill | `BV` ∈ {16, 32, 64}: from `aiter/configs/chunk_gdn_h_opt_tuned.csv` merged with `aiter/configs/model_configs/*chunk_gdn_h_opt_tuned.csv` (`AITER_CONFIG_GDN_K5_OPT`), keyed on gfx, CU count and shape, else a CU-occupancy rule; `FLYDSL_K5_OPT_BV` overrides both (`linear_attention_prefill_kernels.py:1245-1270`). `aiter/ops/flydsl/chunk_gdn_h_tuned.csv` is read by nothing | no atomics in `chunk_gated_delta_h_opt.py` or `gdn_prepare.py` |
| MLA reduce | tier (`Tier.ALL` picks per tile on the device), split-K engaged from `num_kv_splits` and the largest split count, `waves_per_eu` | the split-K variant writes scratch in one kernel and combines in a second (`mla_reduce.py:1025-1040`); no atomics |
| QK norm/RoPE, MQA logits, compress attention, causal conv1d | — | no atomics in `qk_norm_rope_quant.py`, `mqa_logits/`, `fused_compress_attn.py`, `fused_compress_attn_hca.py`, `causal_conv1d_flydsl.py` |

### Not for gfx950
- **`flydsl_batched_gemm_mxfp4`** (`aiter/ops/flydsl/batched_gemm_mxfp4.py:27`): its gfx950 branch imports
  `kernels/mxfp4_preshuffle.py` (`:77`), which this tree does not ship, and nothing in aiter calls it.

Ahead-of-time compilation for the GEMM, MoE, mxmoe, FHMoE and GDN prefill kernels is in
`aiter/aot/flydsl/`.

## Related
`flydsl_knob_space.md` (the arguments these families accept) ·
`flydsl_authoring_method.md` (if none of them fit) ·
`../../gemm/small_m.md` (small-M use of the HGEMM kernels and the tuned table) ·
`../../moe/grouped_sorted_tokens.md` (MoE expert GEMMs: mapping, cache policy, stage 2) ·
`../moe.md` (the FlyDSL side of the MoE cards)

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- **small-M HGEMM split-K** (aiter dbd8bf5, `small_m_hgemm.py:674-730, 1010-1017`): the first split to arrive at a
  tile zeroes C and publishes it; partials are added with the HGEMM's bf16x2 atomic. Not bitwise reproducible at
  split-K ≥ 3 or at split-K 2 with a bias, measured as for the HGEMM *(field, E1)*.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=400 repeats per cell, eager, each output compared bitwise with the first call's] aiter's `flydsl_hgemm` (HGEMM and small-M), bf16, K=6144: split-K 1, and 2 without a bias, 0 of 400 differed at every shape; split-K 2 with a bias and 3, 4 and 8, 400 of 400 at 16×2048, and 323–400 of 400 at 1×2048, 16×512 and 16×16384 except the HGEMM at 16×16384, split-K 3 without a bias, 0 of 400
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=3, CUDA-graph replay time with the cache flushed, paired rounds, run again on a second GPU] baseline `gemm_a16w16` through the tuned table over aiter's `flydsl_hgemm` called with the configuration of aiter's gfx950 tuned row for the shape (nearest m not above): 1.010, 1.004 and 1.001 at N 1024 × K 7168 m 1, 16 and 128, and 1.009 at m 512 (asm baseline, the m 256 row's configuration); 0.997 and 1.026 at N 4096 × K 4096 m 1 and 128; 0.997 at N 7168 × K 2048 m 1 and 0.545 at m 4096, where no row names FlyDSL and the baseline runs another kernel; a deterministic GEMV / wave-split-K FlyDSL kernel for N 1024 × K 7168 over the HGEMM 0.745, 0.957 and 1.175 at m 1, 16 and 128; control 1.000 (bf16, every arm ≥ 40 dB SNR against the baseline) check: checks/flydsl__kernels__flydsl_kernel_library__00_route_here_when/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=3, `flydsl_gemm` called through tuned rows with the kernel's arguments recorded, outputs checked against an fp32 reference, run again on a second GPU] bias passed to the kernel at bf16 output with a bf16 bias (m 1, N 128, K 2880), not with an fp32 bias, not at fp32 output with a bf16 bias (m 1, N 6144, K 2048); share of outputs off the bf16 grid 1 at fp32 output without a bias (relative error 3.1e-7), 0 at fp32 output with a bf16 bias and at every bf16 output (m 1–128, N 128–7168, K 2048–12288); control of the timed fp32 row 1.001 check: checks/flydsl__kernels__flydsl_kernel_library__02_how_the_bf16_path_is_reached/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 processes of 400 launches per cell, each output compared bitwise with the first launch's and distinct outputs counted, every cell ≥ 30 dB SNR against fp32, run again on a second GPU] bf16, K 6144: aiter dbd8bf5's `splitk_hgemm.py` 0 of 400 launches differing at split-K 1 and 2 without a bias (16 × 2048), 399 of 400 at split-K 2 with a bias and 3, 4 and 8 at 13 places (m 1–64, N 512–16384), with 2 (16 × 16384, split-K 3) to 400 distinct outputs; aiter 0.1.30's gfx950 `flydsl_hgemm` 0 of 400 at split-K 1, 2 and 2 with a bias (16 × 2048), 345–399 of 400 at 3, 4 and 8 (m 1–16, N 2048–16384); SNR 55.6, 52.2, 50.9, 50.0 and 47.9 dB at split-K 1, 2, 3, 4 and 8 (16 × 2048) check: checks/flydsl__kernels__flydsl_kernel_library__03_split_k_how_each_family_reduces/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=3, dispatch recorded at `solMap['flydsl']`, buffers compared by identity, outputs checked at 30 dB SNR over 80 calls with the input alternating (40 eager, 40 graph replays), run again on a second GPU] bf16 `gemm_a16w16`: FlyDSL ran at 24 of 24 shapes with a row at M, 12 of 12 with a row only at a padded M, 0 of 18 with neither; split-K buffer builders returned the same buffers on the second call (2 of 2); HGEMM semaphore 48 words nonzero after 3 launches (m 32, N 1024, K 4096, split-K 2); a bf16 N 1536 × K 7168 kernel with flags compared against a per-dispatch tag 0 wrong of 80 at m 1, 16, 120 and 384; the same kernel with a constant tag 22–29 wrong at m 16, 3–5 at m 120 (eager only), 0 at m 1 and 384; timing control 1.000 (m 16, 7.08 µs) check: checks/flydsl__kernels__flydsl_kernel_library__04_before_you_reuse_one/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replay time with the cache flushed, paired rounds, run again on a second GPU] aiter v0.1.29's tuned bf16 GEMM over three bf16 FlyDSL kernels of the case pages: N 768 × K 7168 (split-K 16, appended reducers) 0.850, 0.892 and 0.803 at m 7, 56 and 98; N 18432 × K 1536 (72-column band) 1.007, 0.996 and 0.994 at m 8, 64 and 112; N 20480 × K 7168 (80-column band) 0.999, 1.128 and 0.997 at m 7, 56 and 112; control 1.000 check: checks/flydsl__kernels__flydsl_kernel_library__05_bf16_gemm_kernels_described_in_the_case_/check_3.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replay time with the cache flushed, paired rounds, outputs > 20 dB SNR against aiter, run again on a second GPU] fused MoE, MXFP4 weights, 257 experts, hidden 6144, top-9, inter dim 256, at 8, 16, 32 and 64 tokens: aiter over the 8–64-token kernel (routing sort folded into stage 1, bf16x2 atomic stage 2) 1.132, 1.113, 1.030 and 1.106; aiter over the all-m kernel 0.927, 0.183, 0.755 and 0.823; the 8–64-token kernel without its stage-2 kernel-argument preload over it 1.008, 1.006, 1.004 and 1.003; control 1.000 check: checks/flydsl__kernels__flydsl_kernel_library__06_flydsl_moe_kernels_described_in_the_case/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replay time with the cache flushed, paired rounds, outputs > 15 dB SNR against aiter, run again on a second GPU] the same layer, aiter over the all-m kernel (`ds_bpermute` activation gather at m 1–2): 2.464, 2.004, 0.309 and 0.846 at 1, 2, 128 and 256 tokens; its SNR against aiter 19.9 dB at 1 token, 27–30 dB at 2–256; control 1.000 check: checks/flydsl__kernels__flydsl_kernel_library__06_flydsl_moe_kernels_described_in_the_case/check_2.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 285579b62, N=3, CUDA-graph replay time of the whole fused MoE with the cache flushed, paired rounds, ISA read from the compiled code, arms ≥ 40 dB SNR, run again on a second GPU] fused MoE stage 1, 896 experts, top-16, model dim 3584, inter dim 384: tile 32×128×256 at `_w` 1, 2, 4, 8 LDS 82048, 55424, 33792, 25600 B and 144, 136, 132, 132 VGPRs; tile 64×128×256 at `_w` 1, 3, 8 LDS 8.218e4, 5.018e4, 5.018e4 B and 172, 158, 158 VGPRs; `_w4` over `_w1` 0.859 (291.7 against 339.6 µs, 128 tokens), `_w3` over `_w1` 0.901 (469.4 against 520.7 µs, 2732 tokens); controls 1.000 check: checks/flydsl__kernels__flydsl_kernel_library__08_moe_grouped_gemm/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter 285579b62, N=3, the builder's arguments recorded and the ISA read from the compiled code, run again on a second GPU] a16wmix MoE stage 2, model dim 2048, inter dim 512, 16 experts, top-4, 64 tokens, tile 32×256×256: name `reduce` reaches the builder as `epilog='reduce'` with int4 weights, as `atomic` with fp4; atomic instructions 0 in the int4 `reduce` build, 16 in each `atomic` build; VGPRs 110 (int4 atomic), 116 (int4 reduce), 154 (fp4), the same with `waves_per_eu` 8, byte-identical ISA check: checks/flydsl__kernels__flydsl_kernel_library__08_moe_grouped_gemm/check_2.py
