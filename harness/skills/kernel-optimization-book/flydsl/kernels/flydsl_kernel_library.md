---
title: FlyDSL — the kernels the baseline aiter ships, so you don't rewrite one
kind: topic
lever: flydsl_kernel_library
ops: [gemm, moe, attention]
dtypes: [any]
regimes: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 on two GPUs where an Evidence line ends with a check, otherwise source-semantics read from aiter dbd8bf5 (a6c759b1f for the fp8 block-scaled 8-wave kernel)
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

**This is about reading or copying aiter's kernels, not writing your own.** Host wrappers are in `aiter/ops/flydsl/`,
bodies under `kernels/` (= `aiter/ops/flydsl/kernels/`). Read them to know what you are racing; copy code you reuse.
Dense GEMMs first; MoE, linear attention, MLA reduce and EP dispatch/combine in § Other FlyDSL families.

## Route here when
- You are about to write a FlyDSL GEMM and should first check what aiter's tuned table runs at your (m, n, k).
- You need to know which aiter FlyDSL GEMM a tuned row runs, and how its split-K reduces.
- You need the FlyDSL kernel behind a non-GEMM aiter op, what selects it, and whether it is reproducible.

**Go to `flydsl_authoring_method.md`** if nothing fits; `../../gemm/INDEX.md` for a dense GEMM.

What decides is whether a bf16 row names `flydsl` at your M or a padded M (§ How the bf16 path is reached, step 2;
`get_GEMM_A16W16_config(M, N, K, bias, dtype, otype)` returns its `libtype`). Where one does, aiter's `flydsl_hgemm`
with that row's configuration *is* the baseline (within 2–2.6%) *(field, E2)*: reusing it gains nothing, your kernel
races it. Where no row names FlyDSL, the HGEMM at the nearest row's configuration can be far behind (the baseline took
0.55x its time at N 7168 × K 2048 m 4096) *(field, E2)*: tune its configuration at your shape before racing it.
Measured on aiter 0.1.30 (gfx950 HGEMM body `kernels/gemm_a16w16_gfx950.py`).

## Dense GEMM families (gfx950)

| Family | Entry → body | Reached from |
|---|---|---|
| bf16/fp16 HGEMM | `flydsl_hgemm` (`aiter/ops/flydsl/gemm_kernels.py:859`) → `compile_flydsl_hgemm_kernel` (`kernels/hgemm_dispatch.py:10`) → `compile_hgemm_kernel` (`kernels/splitk_hgemm.py:98`) | a `libtype=flydsl` row of the bf16 tuned table, through `flydsl_gemm` (`aiter/tuned_gemm.py:474`) |
| bf16 small-M HGEMM | `kernel_family="small_m"` → `compile_small_m_hgemm_kernel` (`kernels/small_m_hgemm.py:386`); `tile_m` 16, `ceil(M / 16)` row blocks | only a row named `…_small_m`; the catalog does not generate them (`gemm_kernels.py:652-685` disabled), shipped tables name none |
| fp8/int8 per-token × per-channel, B preshuffled | `flydsl_preshuffle_gemm_a8` (`gemm_kernels.py:1022`) → `compile_preshuffle_gemm` (`kernels/preshuffle_gemm.py:127`) | a `flydsl_bpreshuflle_…` row of an a8w8 bpreshuffle table, via `gemm_a8w8_bpreshuffle_flydsl` (`aiter/ops/gemm_op_a8w8.py:164`); fp8 B only (`:730`) |
| fp8 8-wave, B preshuffled | `run_gemm_a8w8_bpreshuffle_8wave` (`aiter/ops/flydsl/gemm_a8w8_bpreshuffle_8wave.py:265`) → `compile_fp8_gemm_8w` (`kernels/gemm_a8w8_8wave.py:326`) | the same tables, rows `flydsl_bpreshuffle_8w_…` (`gemm_op_a8w8.py:181`) |
| fp8 block-scaled 8-wave (aiter 0.1.30; not in dbd8bf5) | `run_gemm_a8w8_blockscale` (`aiter/ops/flydsl/gemm_a8w8_blockscale.py:108` there) → `compile_gemm_fp8_8wave` (`kernels/gemm_a8w8_blockscale_8wave.py:42` there) | rows `flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0` (plain B) or `…_ps1` (shuffled B) (`aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py:19-38` there) |

The block-scaled 8-wave kernel has one 256×256×128 tile and launches ⌈M / 256⌉ · ⌈N / 256⌉ workgroups each running
all of K: count them against the 256 CUs before porting it (`../../moe/grouped_tile_pricing.md` §2;
`flydsl_knob_space.md`).

## How the bf16 path is reached

1. `aiter.tuned_gemm.gemm_a16w16` (`aiter/tuned_gemm.py:290`) is the entry: time aiter through it.
2. `get_GEMM_A16W16_config` (`tuned_gemm.py:130`) matches `(gfx, cu_num, M, N, K, bias, dtype, outdtype, scaleAB,
   bpreshuffle)`, M as is, then padded twice by `get_padded_m` (`../../gemm/small_m.md` §7).
3. A `flydsl` row is used only if FlyDSL imports and its `kernelName` parses (`gemm_kernels.py:45, 579`); otherwise
   the lookup moves on with a warning (`tuned_gemm.py:163-175`).
4. Without a tuned row the default is hipBLASLt, asm, skinny, Triton or torch, never FlyDSL. **Read the log**:
   `… not found tuned config in <the bf16 table>, will use default config! using <libtype> solution:<n>`
   (`tuned_gemm.py:231-232`); `using torch solution:0` means the baseline is `torch.matmul`. Run the baseline once per
   workload and read that line before planning.
5. **Bias and fp32 output (aiter 0.1.30, `tuned_gemm.py:713` there).** The bias reaches the kernel only when the policy
   is not skinny and output and bias have the input dtype; otherwise it is added after the GEMM *(field, E3)*. An fp32
   `outdtype` row (all 55 shipped are `ft`) writes true fp32 (at m 1, N 6144, K 2048 relative error 3.1e-7 against about 4e-3 for bf16)
   *(field, E3)*: moving a shape to an fp32 row changes precision and doubles output bytes. **Trap:** fp32 output with a
   bf16 bias rounds the result to bf16 in the post-GEMM add *(field, E3)*; no shipped row has that combination. Skinny never fuses a bias
   (`gemm_kernels.py:134-144` there).

## How the fp8 block-scaled path is reached

Read from aiter dbd8bf5; check it on your build.

1. `aiter.ops.gemm_op_a8w8.gemm_a8w8_blockscale_bpreshuffle` (`aiter/ops/gemm_op_a8w8.py:913`) is the entry for a
   shuffled B: time aiter through it.
2. `get_CKGEMM_config` (`gemm_op_a8w8.py:453`, called at `:1062`) looks (M, N, K) up, M as given, then padded twice
   (`:480`).
3. A row runs the kernel its `libtype` names: Triton, CK-Tile, CK, asm, Opus or FlyDSL (`:1067-1121`).
4. Without a row the call logs `not found tuned config` (`:491-492`) and runs the CK default instance (`:1123`): a
   FlyDSL kernel aiter ships is then a kernel to time beside the baseline, not the baseline.

## Split-K: how each family reduces

| Family | Reduction | Run to run |
|---|---|---|
| HGEMM | split 0 writes zero (or the bias) into C and raises a per-tile signal; the others spin on it, round their partial to the output dtype and add it with a bf16x2/f16x2 `atomicrmw fadd`; the last arrival resets counter and signal (`splitk_hgemm.py:401-504, 1015, 1059-1066`). No workspace. aiter 0.1.30's gfx950 HGEMM adds the bias into the first K slice's accumulator and its semaphore is a ticket never reset *(field, E5)* | **not bitwise reproducible** once an element receives 3 or more adds (a preloaded bias counts as one): on aiter dbd8bf5's `splitk_hgemm.py` 399 of 400 launches differed at split-K 2 with a bias and at 3, 4, 8; on aiter 0.1.30's HGEMM split-K 2 with a bias differed in none (16×2048), 3, 4 and 8 in 345–399 *(field, E4)*. Count distinct outputs: one shape gave only 2 in 400, so a short run can look reproducible. Each split rounds to bf16: SNR 55.6 dB at split-K 1, 47.9 at 8 *(field, E4)*. For identical bytes use split-K ≤ 2 with no bias in C, or a fixed-order fold |
| fp8/int8 preshuffle | each split writes its own fp32 plane; the last arrival sums them in fixed pairwise order and resets the counter (`splitk_epilogue.py:29-161`); workspace and counters persist per stream (`gemm_kernels.py:989-1003`) | bitwise reproducible (400 repeats at split-K 2, 4, 8 and 16) |

## Before you reuse one
- **It is dispatched only through a tuned row, at M or at a padded M**: on aiter 0.1.30 FlyDSL ran at 24 of 24 shapes with a row at M,
  12 of 12 with a row only at a padded M, 0 of 18 with neither *(field, E5)*. Read `libtype` from
  `get_GEMM_A16W16_config` at your shape rather than looking for M in the CSV.
- **Copy, do not import**: put what you reuse into the kernel's own sources.
- **Persistent scratch needs a per-launch protocol.** aiter caches its split-K semaphores, signals and workspace across
  calls (`capture_scoped_cache`, `functools.cache`) *(field, E5)*; correctness comes from the protocol (the preshuffle
  reduce hands its semaphore back zeroed; the HGEMM semaphore advances per launch). A kernel of yours must zero its
  flags every call or compare them against a value only that launch writes, like the per-dispatch tag of the
  N 1536 × K 7168 kernel below. **Trap:** with that tag replaced by a constant, 22–29 of 80 calls were wrong at m 16
  and none at m 1 or 384 *(field, E5)*: test with inputs that change between calls, eagerly and in graph replay, at
  every m path.
- **Re-measure on your hardware and shapes** (`tuned_gemm.py:147-159`).

## bf16 GEMM kernels described in the case pages

FlyDSL bf16 GEMMs written for one (N, K) each, all deterministic (no atomics): the nearest worked designs for a new bf16
GEMM. Narrow-N and wide-N split-K waits fail under contention: § Counter-signals of the page.

| Kernel | Read it for | Case page, section |
|---|---|---|
| N 144 × K 7168 | split-K at every m, in-launch fixed-order reduce; flags polled by an atomic monotonic `llvm.LoadOp` | [k3_bf16_splitk_narrow_n.md](../../cases/k3_bf16_splitk_narrow_n.md) § Mechanism |
| N 768 × K 7168 | flag-gated reducer workgroups in the same launch; K splits spread over XCDs | same |
| N 1280 × K 7168 | reducers at m 16–112; 24-bit packed partials, 3 dwords per 4 values | same |
| N 1536 × K 7168 | flags compared against a per-dispatch tag (`llvm.amdgcn.dispatch.id`), nothing reset per call | same |
| N 2112 × K 7168 | reducers for mid m; split-major XCD order for the m=893 fold | same |
| N 3584 × K 7168 | every split reduces its share of rows from cache-line-aligned planes | same |
| N 6016 × K 7168 | split-K 2 folded through dispatch-tagged chunks, no flags, at m ≤ 32; N-tail tiles | [k3_bf16_splitk_wide_n.md](../../cases/k3_bf16_splitk_wide_n.md) § Mechanism |
| N 6144 × K 7168 | the last split by index waits on the others' flags and reduces mid-m tiles; 48-column split-2 tiles at small m | same |
| N 6288 × K 7168 | two workgroups per column strip, each half of K, polling each other's launch-tagged partials | same |
| N 8448 × K 7168 | appended reducers with 24-bit packed partials switched per row | same |
| N 7168 × K 35840 | split-K 8 or 2 with each slice on its own XCDs, folded in-launch; split-K tail launch | same |
| N 7168 × K 768 | short K split over a workgroup's waves summed in LDS; per-wave LDS DMA ring at m 17–32 | [k3_bf16_band_stream.md](../../cases/k3_bf16_band_stream.md) § Mechanism |
| N 7168 × K 1536 | aiter's async-LDS HGEMM without split-K; operand-swapped MFMAs for vector stores | same |
| N 7168 × K 1792 / 3584 / 4224 | kernel arguments preloaded into SGPRs (`amdgpu-kernarg-preload-count`) on a multi-stage LDS DMA ring; tiled path for m ≥ 893 (K 3584, 4224); K 4224's split-K at m 56–112 (withdrawn) | same |
| N 18432 × K 1536 | one workgroup per CU storing a 72-column line-aligned block | same |
| N 20480 × K 7168 | one workgroup per CU streaming an 80-column band of B at m ≤ 112, per-m K stagger | same |
| N 1536 × K 128 | K = 128 in one LDS tile, no ring and no K loop; `sc1` C stores | [k3_bf16_short_k_large_m.md](../../cases/k3_bf16_short_k_large_m.md) § Mechanism |
| N 163840 × K 256 | very wide N, short K over waves summed in LDS; all pointer arguments in SGPRs | same |
| N 2304 × K 1536 | per-row `amdgpu-sched-strategy`; two tiles per persistent workgroup, the second walking K in reverse | same |
| N 3072 × K 512 | persistent grid with no barrier between tiles; ragged last round as smaller tail items | same |

Against aiter v0.1.29 (aiter's time over the kernel's): N 768 × K 7168 0.80–0.89, aiter faster; N 18432 × K 1536 and N 20480 × K 7168 within 2% except 1.13 at m 56 *(field, E6)*.

## FlyDSL MoE kernels described in the case pages

MXFP4 fused-MoE kernels, held to an error bound. Copy their techniques, not their host structure (three cache their
launch in a module-level dict, one reads its own file at launch): compile in a `functools`-cached function, keep I/O
out of launch code. Stage 2 either adds routing-weighted rows into `out` atomically or sums routes in fixed order, varying by
kernel and token count: look for atomic adds to `out` in the stage-2 epilogue. Work mapping:
`../../moe/grouped_sorted_tokens.md`.

| Kernel | Read it for | Case page, section |
|---|---|---|
| clamped SwiGLU, hidden 4096, top-6, 1–8 tokens | M·topk ≤ 64 with no routing launch: each route finds its local expert by `ballot` + `ctpop`; K over 4 waves summed in LDS; bf16 MFMA on fp4 weights via `cvt_scalef32_pk_bf16_fp4` | [fused_moe_interleave_swiglu.md](../../cases/fused_moe_interleave_swiglu.md) § Mechanism, 1–8 tokens |
| the same layers, 16–256 tokens | routing rebuilt inside stage 1 per workgroup (ballot ranks or LDS histogram + scan); expert blocks cut to the routes; staggered K start; MX-fp8 activations quantized in stage 1's A loader | [fused_moe_interleave_swiglu.md](../../cases/fused_moe_interleave_swiglu.md) § Mechanism, 16–256 tokens |
| 257 experts, inter dim 256, 8–64 tokens | routing sort folded into stage 1 (LDS histogram, DPP scan; `../../moe/few_tokens.md`); MXFP4 activation quantization in stage 1; bf16x2 atomic stage 2 from aiter's `mxfp4_gemm2.py` | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 4–128 tokens |
| the same layer, 1–2 tokens | `ds_bpermute` gathering packed MXFP4 activations into MFMA lane order | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 1–2 tokens |
| 33 experts, inter dim 2048 | one XCD remap for every GEMM; one aligned scale dword reused; stage-2 route rows stored as fp8 and summed in fixed order | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, the 33-expert kernel's table |
| 65 experts, inter dim 2048 | at m = 1 split-K over waves with SiLU and requantization after the LDS sum; whole stage-2 K panel in LDS (m 512, 1024) | [fused_moe_shuffled_16x16.md](../../cases/fused_moe_shuffled_16x16.md) § Mechanism, 1–2 tokens and 256–4096 tokens |

On the 257-expert layer, aiter's time over the kernel's: the 8–64-token kernel 1.03–1.13 (the 3% at 32 tokens can differ by GPU and run) *(field, E7)*; the all-m kernel
2.46 and 2.00 at 1 and 2 tokens but 0.18–0.93 from 8 tokens *(field, E7)* *(field, E8)*, and only 19.9 dB SNR against
aiter at 1 token *(field, E8)*. Removing the 8–64-token kernel's stage-2 kernel-argument preload changes under 1% *(field, E7)*.

## Other FlyDSL families in the baseline aiter

Nothing runs unless `is_flydsl_available()` (`aiter/ops/flydsl/utils.py:72`). Price aiter's MoE through
`aiter.fused_moe.fused_moe` (`aiter/fused_moe.py:470`). Only § Not for gfx950 is kept off gfx950 by its source; the
families were not each run on gfx950.

### MoE (grouped GEMM)

Work mapping: `../../moe/grouped_sorted_tokens.md`; relation to FlyDSL v0.3.2's `kernels/moe/`: `../moe.md`
§ grouped_sorted_tokens §1.

| Family | Entry → body | Reached from |
|---|---|---|
| 2-stage MoE, fp4/fp8 weights (gate+up + activation, optional fp4/fp8 output quant; down, router-weighted) | `flydsl_moe_stage1` (`aiter/ops/flydsl/moe_kernels.py:1884`), `flydsl_moe_stage2` (`:2277`) → `compile_mixed_moe_gemm1/2` (`kernels/mixed_moe_gemm_2stage.py:30, 91`) → `…_common` (`kernels/mixed_moe_gemm_2stage_common.py:127, 3425`) | `fused_moe` → `get_2stage_cfgs` (`aiter/fused_moe.py:2142`): a row whose `kernelName1/2` start with `flydsl_` (`:2571-2579`) |
| 2-stage MoE, bf16 × fp4/int4 weights | `compile_flydsl_moe_stage1/2` (`moe_kernels.py:641, 728`) → `compile_gemm1_a16w4_port` (`kernels/moe_2stage_a16wmix/gemm1.py:375`) / `compile_gemm2_a16w4_port` (`…/gemm2.py:304`) | as above |
| a4w4 "mxmoe" (N, K tiles 256) | `flydsl_mxfp4_gemm1` (`aiter/ops/flydsl/mxfp4_gemm1_kernels.py:70`) → `compile_gemm1_a4w4_port` (`kernels/mxfp4_gemm1.py:775`); `flydsl_mxfp4_gemm2` (`mxfp4_gemm2_kernels.py:102`) → `compile_gemm2_a4w4_port` (`kernels/mxfp4_gemm2.py:86`) | rows `flydsl_mxmoe_g{1,2}_a4w4_<BM>x256x256[_flag…]` (`fused_moe.py:2522`; `aiter/ops/flydsl/mxfp4_kname.py:7-9`) |
| v2 stage 2 | `mxfp4_moe_gemm2` (`kernels/mxmoe_dispatcher.py:616`) → `gemm2_body_v2` (`kernels/mxmoe_gemm_v2.py:221`) | `kernelName2` = `flydsl_moe2_layout_…` (`fused_moe.py:1899, 2612-2617`; `mxfp4_kname.py:19-24`) |
| FHMoE (MXFP4 routed + one FP8 shared expert `E - 1`, `aiter/fhmoe.py:74-89`) | `flydsl_fhmoe_stage1/2` (`aiter/ops/flydsl/fhmoe.py:253, 339`) → `compile_mixed_fhmoe_gemm1/2` (`kernels/fhmoe.py:17, 85`) | `fused_moe` with `shared_w1`… or `shared_expert_id` (`fused_moe.py:507-516`); `aiter/configs/tuned_fhmoe.csv` (`AITER_CONFIG_FHMOE`) |
| MoE sorting | `flydsl_moe_sorting_fwd` (`aiter/ops/flydsl/moe_sorting.py:19`) → `moe_sorting_flydsl` (`kernels/moe_sorting_kernel.py:1934`) | `AITER_USE_FLYDSL_MOE_SORTING=1`; default Opus (`fused_moe.py:63-66, 368-377`) |
| top-k reduce | `_run_moe_reduction` (`moe_kernels.py:1017`) → `compile_moe_reduction` (`kernels/moe_reduce.py:206`) | stage 2 `reduce` mode; v2 `reduce` epilogue (`fused_moe.py:2125`) |
| split-K stage-1 activation | `_get_compiled_silu_fused` (`moe_kernels.py:1319`) → `kernels/silu_and_mul_fq.py:32`; `flydsl_swiglu_and_mul_interleaved` (`:1348`) → `kernels/swiglu_and_mul.py:33` | FlyDSL stage 1 with `k_batch` > 1 and interleaved gate/up or fp4 output (`moe_kernels.py:1763-1847`); CK-Tile split-K stage 1 on interleaved weights (`fused_moe.py:4036-4061`) |
| MegaMoE v2 (dispatch, GEMM1, GEMM2, combine in one launch over mori shmem) | class `MegaMoEV2` (`kernels/mega_moe/mega_moe_v2.py:25`) | no aiter op; import it directly |
| EP dispatch/combine, intranode | `FlyDSLDispatchCombineIntraNodeOp` (`kernels/flydsl_dispatch_combine_intranode_op.py:548`) → `make_dispatch_kernel` / `make_combine_kernel` (`kernels/flydsl_dispatch_combine_intranode_kernel.py:68, 420`) | `all2all_backend == "flydsl"` (`aiter/dist/device_communicators/communicator_cuda.py:134`) → `FlyDSLAll2AllManager` (`…/all2all.py:116`); needs mori |

**A FlyDSL MoE can run without a FlyDSL row.** With no row naming one, `get_2stage_cfgs` still picks FlyDSL for
per-1x32 fp4/fp8 activations and weights (pre-shuffled, fused gate+up), stage 2 `atomic` (`fused_moe.py:2748-2851`;
`AITER_FLYDSL_FORCE`, default `1`), and for int4 weights (`:2707-2747`). The fmoe table is
`aiter/configs/tuned_fmoe.csv` merged with every `aiter/configs/model_configs/*tuned_fmoe*.csv` unless
`AITER_CONFIG_FMOE` names a file (`aiter/jit/core.py:116-119, 419-440`).

| Family | Main knobs | Run to run |
|---|---|---|
| 2-stage, stage 1 | `flydsl_moe1_a{A}_w{W}_{out}_t{M}x{N}x{K}` plus `_w{n}`, `_kb{n}` split-K, `_bnt{n}`, `_go`, `_gui`, `_xcd{n}`, `_kw{n}`, `_fp4`/`_fp8`, `_sbm{n}` (`moe_kernels.py:59-76, 162-284`). `_w{n}` pads LDS so at most n workgroups share a CU (`mixed_moe_gemm_2stage_common.py:341-348`); the compiler then sizes VGPRs for that occupancy *(field, E9)*; read `.vgpr_count` (`FLYDSL_DEBUG_DUMP_ASM=1`). n is a timing choice: on an 896-expert fused MoE with its own copy of this builder, n 4 took 0.86x n 1's time at 128 tokens *(field, E9)*. `rocdl.waves_per_eu` is set only on FHMoE builds, and FlyDSL v0.3.2 loses it (`../language/limits.md`). **Traps:** fp8 × fp4 `tile_n` 256 runs as 128 when `inter_dim % 256 != 0` (`:140-159, 1569-1570`); fp8 activations with `tile_k` 128 raise `ZeroDivisionError` (`pack_K` fixed at 2, `mixed_moe_gemm_2stage_common.py:190, 405`) | `_kb` > 1 adds partials with `atomicrmw fadd` (`:2733-2747`): not bitwise reproducible once three meet |
| 2-stage, stage 2 | tiles; `atomic` or `reduce`; `_persist`, `_bnt{n}`, `_xcd{n}` (`moe_kernels.py:287-338`); `tile_k` 256 runs as 128 when `inter_dim % 256 != 0` (`:119-137, 2099`); `AITER_FLYDSL_FORCE_REDUCE=1`, or an output above 4 GiB, forces `reduce` (`:2084-2092`) | `atomic`: bf16/f16 atomic fadd per (token, slot) (`mixed_moe_gemm_2stage_common.py:5210, 5348-5374`), not bitwise reproducible at top-k ≥ 3; `reduce`: `moe_reduce` sums slots in index order (`moe_reduce.py:165-181`) |
| a16w4 / a16wi4 stage 2 | `TILE_N`, `TILE_K`, `xcd_swizzle`, `b_cache_mod` (`moe_2stage_a16wmix/gemm2.py:446` in aiter 285579b62); `waves_per_eu` changes nothing on FlyDSL 0.5.0 *(field, E10)* | fp4 weights: always atomic, the name's `reduce` ignored; int4: `reduce` honoured, no atomics *(field, E10)*. Read `epilog` in your aiter's builder |
| mxmoe gemm1 | `BM`, `nt`, `f16in` (`mxfp4_gemm1_kernels.py:11-17`); `xcd{n}` (`mxfp4_kname.py:53-63`) | no atomics |
| mxmoe gemm2 | `BM`; `atomic`, `nt`, `f4out`, `cshuffle` (`mxfp4_kname.py:66-87`; `mxfp4_gemm2_kernels.py:11-23`) | `atomic`: bf16 fadd, order not fixed (`kernels/mxfp4_gemm2.py:787-866`); else `aiter.mxfp4_moe_scatter_reduce` (`fused_moe.py:1799`) |
| v2 stage 2 | `atomic`/`reduce`, `_persist`, `_nt`, `_sbm{n}`, `_bf16lds`, `_sp{n}` (`mxfp4_kname.py:19-24`) | `atomic`: packed bf16 buffer atomic (`kernels/mxmoe_gemm_v2.py:888, 967`); `reduce` as above |
| sorting, top-k reduce, split-K activation | sorting: one-shot or 2/4-kernel multiphase by token count (`moe_sorting_kernel.py:12-15`) | no atomics |
| EP dispatch/combine | geometry per EP size from `kernels/mega_moe_tuning_config/` (`flydsl_dispatch_combine_intranode_op.py:138-208`) | dispatch takes receive slots from an integer atomic (`flydsl_dispatch_combine_intranode_kernel.py:173`): receive order varies; combine sums in fixed order (`:948-1000`) |

### Attention, linear attention and fused pre-attention ops

| Family | Entry → body | Reached from | Run to run |
|---|---|---|---|
| GDR decode step | `flydsl_gdr_decode` (`aiter/ops/flydsl/linear_attention_kernels.py:85`) → `create_vk_gdr_decode_kernel` (`kernels/gdr_decode.py:23`); knobs from `aiter/ops/flydsl/gdr_decode_tuned.csv` (`:37-79`) | not exported (`aiter/ops/flydsl/__init__.py:63, 80`); import directly | no atomics |
| GDN prefill hidden state ("K5") | `chunk_gated_delta_rule_fwd_h_flydsl_opt` (`aiter/ops/flydsl/linear_attention_prefill_kernels.py:952`) → `compile_chunk_gated_delta_h_opt` (`kernels/chunk_gated_delta_h_opt.py:76`); `BV` from `aiter/configs/chunk_gdn_h_opt_tuned.csv` (`AITER_CONFIG_GDN_K5_OPT`), `FLYDSL_K5_OPT_BV` overrides (`:1245-1270`) | `chunk_gated_delta_rule_opt_vk(..., use_chunk_flydsl=True)` (`aiter/ops/triton/gated_delta_net/gated_delta_rule.py:446`); bf16, K = V = 128 | no atomics |
| GDN prefill prepare | `gdn_prepare_fwd_flydsl` (`linear_attention_prefill_kernels.py:1455`) → `compile_gdn_prepare` (`kernels/gdn_prepare.py:215`) | the same op with `use_prepare_flydsl=True` (`:1434`) | no atomics |
| causal conv1d, split q/k/v | `causal_conv1d_split_qkv_flydsl_fn` (`aiter/ops/flydsl/causal_conv1d_flydsl.py:470`) | framework picks (`aiter/ops/triton/gated_delta_net/causal_conv1d_prefill.py:6-17`) | no atomics |
| MLA decode reduce | `flydsl_mla_reduce_v1` (`aiter/ops/flydsl/mla_reduce_kernels.py:272`) → `compile_mla_reduce` / `_splitk` (`kernels/mla_reduce.py:239, 1025`) | `aiter.mla.mla_decode_fwd` (`aiter/mla.py:537`) with `AITER_MLA_REDUCE_FLYDSL=1` (default off), only H 16, Dv 512, one query token (`mla.py:19-21, 35-116`); gfx950 "permitted but unvalidated" (`mla_reduce_kernels.py:240`) | split-K: scratch then a second kernel; no atomics |
| QK RMSNorm + RoPE + FP8 quant | `flydsl_qk_norm_rope_quant` (`kernels/qk_norm_rope_quant.py:1403`) | exported; no aiter op calls it | no atomics |
| FP8 MQA logits; FP4 paged MQA logits | `flydsl_fp8_mqa_logits` (`kernels/mqa_logits/fp8_mqa_logits.py:451`); `flydsl_pa_mqa_logits_fp4` (`kernels/mqa_logits/pa_mqa_logits_fp4.py:638`), `…_prefill` / `_varqlen` (`pa_mqa_logits_fp4_prefill.py:651, 810`) | exported; no aiter op calls them | no atomics |
| fused compress attention (V4 compressor boundary) | `flydsl_fused_compress_attn` (`kernels/fused_compress_attn.py:2641`); `flydsl_hca_compress_attn` (`kernels/fused_compress_attn_hca.py:1106`) | no aiter op; reference `aiter/ops/torch_ref/fused_compress_attn.py` | no atomics |

### Not for gfx950
- **`flydsl_batched_gemm_mxfp4`** (`aiter/ops/flydsl/batched_gemm_mxfp4.py:27`): its gfx950 branch imports
  `kernels/mxfp4_preshuffle.py` (`:77`), which this tree does not ship; nothing calls it.

## Related
`flydsl_knob_space.md` · `flydsl_authoring_method.md` · `../../gemm/small_m.md` · `../../moe/grouped_sorted_tokens.md`
· `../moe.md`

## Unverified records

- **small-M HGEMM split-K** (aiter dbd8bf5, `small_m_hgemm.py:674-730, 1010-1017`): first arrival zeroes C, partials
  added with bf16x2 atomics; not bitwise reproducible at split-K ≥ 3 or 2 with a bias *(field, E1)*. Measure first.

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
