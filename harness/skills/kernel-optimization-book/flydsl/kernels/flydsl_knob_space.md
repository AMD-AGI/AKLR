---
title: FlyDSL — what is tunable on the baseline aiter's FlyDSL GEMMs, and what is fixed
kind: topic
lever: flydsl_knob_space
ops: [gemm]
dtypes: [bf16, fp8]
regimes: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (E1–E5, graph timer with the cache flushed, raise-or-run probes, bitwise repeats and source reads by the test case, every check run again on a second GPU); the rest is read from aiter dbd8bf5, FlyDSL v0.3.2 and aiter 0.1.30.dev236 source
sources:
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/hgemm_dispatch.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/small_m_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/preshuffle_gemm.py
  - ROCm/aiter@dbd8bf5:csrc/gemm_a16w16/gemm_a16w16_tune.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/autotune.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_a16w16_policy.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_a16w16_band.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a16w16_gfx950_utils.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_a8w8_blockscale.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py
  - ROCm/aiter@a6c759b1f:aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py
  - cases/k3_bf16_short_k_large_m.md
---

# The tunable surface of aiter's FlyDSL GEMMs

## Route here when
You are reading a tuned row for, or racing against, a FlyDSL GEMM that the baseline aiter ships
(`flydsl_kernel_library.md`), and want to know which arguments exist, which values are legal, and which ones
will raise.

**Not here if you are authoring.** In your own kernel, knobs are the last thing you touch;
`flydsl_authoring_method.md` explains why reaching for them early wastes the run.

A path given in full is from aiter's root; after that a file is named without its directory, and
`kernels/…` is `aiter/ops/flydsl/kernels/…`. The signatures and the validation functions named below are the
specification; nothing else is.

## bf16/fp16 HGEMM: `flydsl_hgemm` (`aiter/ops/flydsl/gemm_kernels.py:859`)

This section describes aiter dbd8bf5's builder (`kernels/splitk_hgemm.py`). aiter 0.1.30.dev236 (FlyDSL 0.5.0)
has another `flydsl_hgemm`: `block_m`, `block_n`, `block_k`, `m_waves`, `n_waves`, `k_waves` and `policy`
(`ft`, `ht`, `sk`, `bs`, …), dispatching to `kernels/gemm_a16w16_gfx950.py`, with no `b_to_lds`, no
`splitk_hgemm.py` and no `hgemm_dispatch.py`. On that build read the signature there; Failure modes below gives
what was checked on it.

**On the dbd8bf5 builder set `b_to_lds=True`.** At the same tile and 2 stages, B through LDS took 21% less time
than B straight to registers at N=K=4096, M 32 (16.4 against 20.8 µs, tile 32×32×256), 16% less at N 3584,
K 512, M 128 (tile 32×64×128), 10% less at N=K=8192, M 64 (41.7 against 46.3 µs, tile 32×32×256) and half the
time at N=K=4096, M 2048 (69.2 against 140.8 µs, tile 128×128×64) *(field, E1)*. It was never slower. The two
made no difference only at N 3584, K 512, M 32–64 (tile 32×32×256, 2 K steps per tile, about 4.4 µs), where
the call is launch-bound *(field, E1)*.

| Argument | Default | What it is |
|---|---|---|
| `tile_m`, `tile_n`, `tile_k` | 128, 128, 64 | output tile and K step |
| `stages` | 2 | LDS pipeline depth |
| `split_k` | 1 | K partitions across workgroups, added into C by atomics |
| `block_m_warps`, `block_n_warps`, `block_k_warps` | 2, 2, 1 | waves along M, N and K; `block_k_warps > 1` reduces through LDS inside the workgroup |
| `b_to_lds` | False | B through LDS; False loads B straight into registers and allows only 2 stages (an assert, `kernels/splitk_hgemm.py:949`: 3 stages raise) *(field, E2)*, and was never faster than True (above). The catalog always sets True. |
| `kernel_family` | `None` (generic) | `"small_m"` selects the small-M kernel |
| `n_tile_repeat`, `persistent_n_tiles`, `waves_per_eu`, `b_to_lds_unroll` | 1, 1, 0, 0 | small-M kernel only |
| `out`, `bias` | — | `out` in the input dtype; `bias` is `[N]` in the input dtype (`gemm_kernels.py:249-301`) |

**Accepted but without effect, or rejected:** `async_copy` is dropped by the dispatcher
(`kernels/hgemm_dispatch.py:37`), and the kernel always uses 16-byte DMA on gfx950
(`splitk_hgemm.py:128-137`); `pack_n` must be 1; `b_preshuffle=True`, `auto_shuffle_b=True` and
`c_to_lds=True` raise `ValueError`. A kernel name is stricter: `flydsl_kernel_name` fixes its `async_copy` field
to `True` on gfx950 (it is derived from `get_rocm_arch()`) and raises `ValueError` on any other value
(`gemm_kernels.py:42, 98-116`).

**Fixed by the kernel:** bf16 or fp16 in, the same dtype out; the 16×16×32 MFMA on gfx950; at most 16 waves
per workgroup, an assert: 16 waves (4×4×1) run, 17 (17×1×1) and 32 (4×4×2) raise (`splitk_hgemm.py:113, 128-137`) *(field, E2)*.

**Legality** (`_validate_hgemm_tiling`, `gemm_kernels.py:346-486`, and the kernel's own asserts,
`splitk_hgemm.py:113-186`):
- `tile_k ≥ 32` and a multiple of 32; `tile_m` a multiple of `block_m_warps·16`, `tile_n` of
  `block_n_warps·16`; `tile_k / block_k_warps` a multiple of 32.
- **N ≥ `tile_n` and N a multiple of `tile_n`**: there is no N tail (N=200 with `tile_n` 128 raises; N=192 with
  `tile_n` 64 runs).
- **`split_k` divides K**, and `K / split_k` is a multiple of `tile_k` holding at least `stages` K tiles (the
  last is a bare `AssertionError` from `splitk_hgemm.py:155`).
- `tile_m·tile_k`, `tile_n·tile_k` and `tile_m·tile_n` are each a whole multiple, at least 1, of 8 × the
  workgroup's thread count (16-byte vectors per thread; `splitk_hgemm.py:176-182`, an `AssertionError` without a
  message). 4 waves need every product ≥ 2048: tile 32×64×64 runs, 16×64×64 raises (16·64 = 1024); 16 waves
  need ≥ 8192: 64×64×64 raises *(field, E2)*.
- LDS: `max(stages·(tile_m + tile_n·[b_to_lds])·tile_k·2, block_k_warps·tile_m·tile_n·2)` within the device
  limit.
- A 256×256 tile needs `tile_k` 64, `split_k` 1 and 2 stages (`splitk_hgemm.py:115-116`, an `AssertionError`):
  256×256×64 with 2 stages and split 1 runs; `tile_k` 128, 3 stages or `split_k` 2 each raise *(field, E2)*. In
  dbd8bf5's tuner, `selection_filter` (`gemm_kernels.py:304-343`) keeps only that tile, with waves 2×4×1, when
  M, N and K are all ≥ 4096; that filters the search and says nothing about speed.
- Split-K: `ceil(M / tile_m)·(N / tile_n) ≤ 256` tile counters, checked at launch
  (`gemm_kernels.py:712-724`).

Most violations raise `ValueError` naming the rule; the kernel's asserts raise `AssertionError`, some without
a message.

**The small-M kernel** (`kernel_family="small_m"`, `kernels/small_m_hgemm.py:386`) is bf16 only, fixes
`tile_m` 16 and one wave along M, needs N a multiple of `tile_n` and `split_k` dividing K, and launches
`ceil(M / 16)` row blocks (`gemm_kernels.py:781-791`, `small_m_hgemm.py:403-445, 1402-1407`). Its catalog,
which only enumerated M ≤ 16, is disabled.

### What the tuner searches

`get_flydsl_splitk_hgemm_kernels` (`gemm_kernels.py:589`) enumerates

| Knob | Values |
|---|---|
| `tile_m` | 16, 32, 48, 64, 80, 96, 128, 256, capped at `max(96, align_up(2M, 16))` (:209-214) |
| `tile_n` | 64, 128, 256, dividing N |
| `tile_k` | 64, 128, 256 |
| `stages` | 2–8 |
| `split_k` | 1–13, dividing K with `K / split_k` a multiple of `tile_k` (:216-226) |
| waves (M, N, K) | each of 1, 2, 4, product ≤ 16 |
| `b_to_lds` | True |

The generic kernel only; the small-M family is not generated (:652-685). The offline tuner
(`csrc/gemm_a16w16/gemm_a16w16_tune.py:723-790`) builds FlyDSL candidates for bf16 input without `scaleAB`,
then drops every `tile_m` above `max(M, smallest tile_m)`, every `tile_n` not dividing N, and every split-K
candidate with more than 128 tile counters; it accepts a candidate within 5e-2 of the reference for a bf16
output (:109-112). Measured, at N=6144 and K=4096: M=1, 16 and 24 keep only `tile_m` 16; M=72 keeps 16–64;
M=104 keeps 16–96; `split_k` is 1, 2, 4 or 8 throughout.

The winner is written as `flydsl_gemm{stages}_a{dt}_w{dt}_{out}_t{tm}x{tn}x{tk}_split_k{s}_
block_m_warp{m}_block_n_warp{n}_block_k_warp{k}_async_copy{…}_b_to_lds{…}_b_preshuffle{…}_c_to_lds{…}_{gfx}`
(`flydsl_kernel_name`, `gemm_kernels.py:118-175`; the small-M family adds `_small_m` and its knobs before the
arch). The launched kernel is named like `hgemm_bf16_16x64x128x4_SPK4_W1x2x1_BLDS1_TN_AS1_0`.

## bf16/fp16 HGEMM in aiter 0.1.30.dev236: `flydsl_hgemm` (`gemm_kernels.py:224` there)

Read from that build's source (aiter `a6c759b1f`), not from dbd8bf5; what was run on it is under Failure modes.
"A16" is `kernels/gemm_a16w16_gfx950.py` and "POL" `aiter/ops/flydsl/gemm_a16w16_policy.py`, both there.

- **Two tiled bodies behind one builder.** `policy` `ft` runs the full-tile body `gemm_a16w16_gfx950_kernel`
  (A16:551); `ht` and `hti` both run the half-tile-interleaved body `gemm_a16w16_hti_gfx950_kernel` (A16:941; chosen
  at A16:1438-1442). The half-tile body takes only 2 stages, `m_waves` 2, `n_waves` ≥ 2 and `k_waves` 1
  (A16:158-164), and an even number of K tiles, at least two, in each split (A16:1558-1567). `sk` is the skinny
  kernel and `bs` the band kernel (`../../gemm/small_m.md`, scope; `../../analysis/aiter_kernels.json` names the
  files).
- **LDS:** max(`stages`·(`block_m` + `block_n`)·`block_k`·2, `k_waves`·`block_m`·`block_n`·output bytes) within
  163,840 B (A16:185-198); `stages` ≥ 2, at most 16 waves.
- **What the tuner offers** (`get_flydsl_a16w16_configs`, POL:335): `block_m` 16, 32, 48, 64, 80, 96, 128, 256;
  `block_n` 16, 32, 64, 80, 96, 128, 160, 256; `block_k` 64, 128, 256; `stages` 2–9; `split_k` 1–9; `m_waves` and
  `n_waves` 1, 2, 4; `k_waves` 1, 2; `group_m` 0, 4; both bodies (POL:361-372), pruned before they are validated.
- **Two of its filters say nothing about speed.** With m, n and k all ≥ 4096 it keeps only the half-tile body at
  256×256×64, 2 stages, waves 2×4, no split (POL:392-406). Otherwise it drops a full-tile candidate with more than
  4 MFMA repeats per wave along M or along N, 8 along N where m ≤ 128 fits one M block (POL:407-414).
- **`group_m` acts only from 256 tiles, in a count that is a multiple of 8**
  (`kernels/gemm_a16w16_gfx950_utils.py:89`, threshold set at A16:607); otherwise tiles run in launch order.
- **`k_stagger` starts workgroup b at K tile (b · `k_stagger`) mod the K tiles of its split** (A16:624-627): a start
  per workgroup, not per XCD. The tuner offers it (1 and 3), and `b_non_temporal`, only where m ≤ 128 and
  m ≤ `block_m` (POL:437-442).
- **`sk` is offered for m ≤ 128 with bf16 in and out and no bias**, `block_m` being m rounded up to 8 (POL:445-468);
  **`bs` only for (N, K) of (18432, 1536) and (20480, 7168) at m ≤ 128 on a 256-CU device**
  (`aiter/ops/flydsl/gemm_a16w16_band.py:26`, POL:469-473).

## fp8/int8 preshuffle: `flydsl_preshuffle_gemm_a8` (`gemm_kernels.py:1022`)

| Argument | Default | Rule |
|---|---|---|
| `tile_m`, `tile_n`, `tile_k` | required | N a multiple of `tile_n` |
| `use_async_copy` | 0 | DMA of A into LDS; 8-bit inputs only |
| `waves_per_eu` | 0 | ≤ 0 means no occupancy hint |
| `xcd_swizzle` | 0 | XCD-aware tile order |
| `lds_stage` | 2 | 1 or 2 |
| `enable_scheduler` | True | hot-loop scheduling hints |
| `split_k` | 1 | divides K, with `(K / split_k) % tile_k == 0` |

Further rules (`gemm_kernels.py:1005-1060`, `kernels/preshuffle_gemm.py:148-183`): M ≤ 65536; split-K needs at
most 256 tiles and `split_k·M·N ≤ 4·256·32·128` fp32 workspace elements. The kernel can fuse a bias and
ReLU/SiLU/GELU, but not under split-K, and the aiter wrapper does not pass an epilogue.

## fp8 8-wave: `run_gemm_a8w8_bpreshuffle_8wave` (`aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py:265`)

Configured only through its kernel name (`parse_8wave_kernel_name`, :247-262): `block_m`, `block_n`, `block_k`,
the A/W/output dtypes, `waves_per_eu` and `xcd_swizzle`. It has no split-K.

## fp8 block-scaled 8-wave in aiter 0.1.30.dev236: `run_gemm_a8w8_blockscale` (`aiter/ops/flydsl/gemm_a8w8_blockscale.py:108` there)

Read from that build's source (aiter `a6c759b1f`). "B8" is the kernel file, `kernels/gemm_a8w8_blockscale_8wave.py`,
and "TUNE" `aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py`, both there.

- **Nothing is tunable by name.** The tune table holds two kernels, one for a plain B and one for a 16×16-shuffled
  B (TUNE:35-38). The tile 256×256×128 is an assert (B8:60), the XCD remap groups 4 M tiles by a literal (B8:149),
  and `opt_level` 2 is set by the adapter, not in the kernel file (`gemm_a8w8_blockscale.py:104`): a copy of the
  kernel file compiled without that hint is another build.
- **Shapes:** K a multiple of 256, N a multiple of 16 with a shuffled B and of 8 with a plain one, any M ≥ 1
  (TUNE:48-52; B8:62, B8:69).
- **Scales:** fp32; `x_scale` as `[K/128][M]` bytes, `w_scale` as `[⌈N/128⌉][K/128]` (`gemm_a8w8_blockscale.py:40-77`).
- **LDS 136 KiB** (eight operand buffers of 16,896 B and two S_a buffers of 2,048 B, TUNE:42-45), so one workgroup
  a CU; eight waves (B8:134); ⌈M / 256⌉ · ⌈N / 256⌉ workgroups (B8:988). Which m that grid suits:
  `flydsl_kernel_library.md` § Dense GEMM families.

## FlyDSL's built-in autotuner

FlyDSL v0.3.2 ships a Triton-shaped autotuner (`python/flydsl/autotune.py`):

```python
from flydsl import Config, autotune
Config(num_warps=4, waves_per_eu=3, maxnreg=128, **kernel_kwargs)
```

`Config.compiler_opts()` separates the compiler options (`waves_per_eu`, `maxnreg`) from the kwargs injected
into the `@jit` call; `@autotune` times the candidates and caches the winner on disk. In v0.3.2 `maxnreg` reaches
only the binary's options and leaves the code unchanged (`../language/limits.md`).

**aiter does not use it for GEMM.** It sweeps offline and writes the per-shape CSV that `tuned_gemm` reads at
dispatch: decide offline, bake the answer, never search in the serving path.

The search runs only when `Autotuner.resolve_config` finds no in-memory or on-disk cache entry, no
`FLYDSL_AUTOTUNE_CONFIG_DIR` artifact and no `default=` heuristic, or when `FLYDSL_AUTOTUNE=1` forces it
(FlyDSL 0.5.0): a kernel given `default=` runs that heuristic in production, not a search *(field, E3)*. In aiter
0.1.30.dev236 no GEMM module imports `flydsl.autotune`; `tuned_gemm` reads its per-shape config with
`pd.read_csv` (338 FlyDSL rows ship in the tuned GEMM CSVs) and never times anything at dispatch. The only
importer is `ops/flydsl/pa_decode_tuning.py`, which sets paged-attention decode's workgroup budget before graph
capture; with no cache it takes the CU count for gfx950 head-256 pipe shapes and twice the CU count otherwise
*(field, E3)*.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| N is not a multiple of the N tile, and the call runs | aiter 0.1.30.dev236 (FlyDSL 0.5.0) masks the last N tile of the gfx950 HGEMM: N 200 with `block_n` 128 (`ft`, `ht`, split-K 2; M 64, K 1024) and N 1000 with `block_n` 64 (M 64, K 1024; M 16, K 7168) ran and matched an fp32 reference within 0.0044 relative *(field, E4)* | nothing on that build; the dbd8bf5 builder still needs N a multiple of `tile_n` (Legality above) |
| `ValueError: Invalid split-K` / `Invalid K for this kernel` | `split_k` does not divide K, or a split is not whole `tile_k` steps | change `split_k` or `tile_k` |
| bare `AssertionError` at compile | a kernel assert, e.g. fewer K tiles per split than `stages` | lower `stages` or `split_k` |
| `ValueError: Split-K semaphore capacity exceeded` | more than 256 tiles with `split_k > 1` | larger tiles or `split_k` 1 |
| The shape still runs another backend | no tuned row, or a row whose name does not parse | a FlyDSL GEMM runs only from a tuned row (`flydsl_kernel_library.md`) |
| Outputs differ between identical runs | HGEMM split-K writes C first (zero, or the bias) and adds each split's partial by atomics in arrival order, so split-K ≥ 3, or split-K 2 with a bias, depends on that order | split-K 1, or 2 without a bias, where runs must match bitwise: on aiter 0.1.30.dev236 (`policy` `ft`) 0 of 100 repeats differed at M 1–256, N 1024–8192, K 4096–8192, bf16 and fp32 out *(field, E5)*. A few equal repeats do not prove another config deterministic: split-K 2 with a bias differed in 94–100 of 100 repeats at M 1, N 1024, K 7168 but in 0–3 at M 16, N 1024, K 8192 and 0–1 at M 64, N 4096, K 4096 (bf16 out); split-K 3 without a bias in 23–42 of 100 at M 1, N 1024, K 7168 *(field, E5)* |
| A tuned row regressed after an upgrade | the CSV was raced on another build or machine | re-tune for the build you deploy |

## Related
`flydsl_kernel_library.md` (which family to call in the first place) ·
`flydsl_authoring_method.md` (what to do when no knob setting is enough) ·
`../../gemm/small_m.md` (choosing these arguments at small M)

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] B through LDS over B straight to registers, same tile, 2 stages: 0.792 at N=K=4096, M 32 (16.4 against 20.8 µs, 32×32×256 w1×2×1); 0.836 at N 3584, K 512, M 128 (32×64×128 w1×4×1); 0.903 at N=K=8192, M 64 (41.7 against 46.3 µs, 32×32×256 w1×2×1); 0.492 at N=K=4096, M 2048 (69.2 against 140.8 µs, 128×128×64 w2×2×1); 1.003 and 1.000 at N 3584, K 512, M 32 and 64 (4.4 µs, 32×32×256 w1×2×1; no difference); control 1.000 (aiter dbd8bf5 `splitk_hgemm.py` HGEMM builder, bf16) check: checks/flydsl__kernels__flydsl_knob_space__01_bf16_fp16_hgemm_flydsl_hgemm_aiter_ops_f/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, raise-or-run probes, run again on a second GPU] on the same builder (M 16–272, N 512, K 512–1024, bf16 unless named): `b_to_lds` False runs with 2 stages and raises with 3, True runs with 3; fp16 in and out runs; 16 waves (4×4×1, tile 128×128×64) run, 17 (17×1×1) and 32 (4×4×2) raise; tile 32×64×64 with 4 waves runs, 16×64×64 with 4 waves and 64×64×64 with 16 waves raise; 256×256×64 with 2 stages and split 1 runs, `tile_k` 128, 3 stages or split 2 raise (aiter dbd8bf5 `splitk_hgemm.py` HGEMM builder) check: checks/flydsl__kernels__flydsl_knob_space__01_bf16_fp16_hgemm_flydsl_hgemm_aiter_ops_f/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, source read by the test case, run again on a second GPU] aiter 0.1.30.dev236: 0 GEMM modules import `flydsl.autotune`, 1 module of any op does (`ops/flydsl/pa_decode_tuning.py`); `tuned_gemm.py` reads its config with `pd.read_csv` and references neither autotune nor do_bench; 338 FlyDSL rows in the shipped tuned GEMM CSVs (332 a8w8_bpreshuffle, 6 bf16); FlyDSL `Autotuner.resolve_config` returns the cached, artifact or default config unless `FLYDSL_AUTOTUNE` is set (aiter and FlyDSL source) check: checks/flydsl__kernels__flydsl_knob_space__05_flydsl_s_built_in_autotuner/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, raise-or-run probes against an fp32 reference, run again on a second GPU] 0 of 5 N-tail calls raised, all within 0.0044 relative of an fp32 reference: N 200 with `block_n` 128 under `ft`, `ht` and `ft` split-K 2 (M 64, K 1024), N 1000 with `block_n` 64 (M 64, K 1024; M 16, K 7168); control N 192 with `block_n` 64 runs (aiter 0.1.30.dev236 `flydsl_hgemm`, gfx950 a16w16 kernel, bf16) check: checks/flydsl__kernels__flydsl_knob_space__06_failure_modes/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, bitwise repeats, run again on a second GPU] repeats of 100 calls on the same tensors not bitwise equal to the first, at M 1 / N 1024 / K 7168, M 16 / N 1024 / K 8192, M 64 / N 4096 / K 4096 and M 256 / N 8192 / K 8192, bf16 and fp32 out: split-K 1 and split-K 2 without a bias 0 everywhere; split-K 2 with a bias 94–100 (bf16) and 76–100 (fp32) at M 1, 0–3 (bf16) and 100 (fp32) at M 16, 0–1 at M 64, 100 at M 256; split-K 3 without a bias 23–42 (bf16) and 19–39 (fp32) at M 1, 75–100 elsewhere; split-K 4 and 8 76–100 everywhere; timing control split-K 1 against itself 1.000 (aiter 0.1.30.dev236 `flydsl_hgemm`, `policy` `ft`) check: checks/flydsl__kernels__flydsl_knob_space__06_failure_modes/check_1.py
