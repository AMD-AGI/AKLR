# Qwen3.5 (FP8, MXFP4) and Qwen3.8-Next on SGLang: fusion map

**Scope.** Qwen3.5-397B-A17B FP8 at TP4; its MXFP4 checkpoint (MXFP4 experts, per-channel FP8 projections) at TP4
and TP2; Qwen3.8-Next (`qwen4_exp`) MXFP4 at TP1. SGLang on MI355X with MTP: every decode-phase step is a
TARGET_VERIFY step, 4 rows per request at TP4 (inferred: `aiter_backend.py:4172-4195`, and bs 2-4 steps switch
routers at 8 rows; unknown for TP2, TP1). Traces: 2026-11-18 dev images, AKLR off, rank 0; chains at concurrency 8
(Qwen3.5 TP4) and 16 (Qwen3.8-Next); TP2: step totals only. Read: sglang v0.5.23 (297e54fd; file names are unique
tails of paths under `python/sglang/`), aiter a6c759b1f (`A/`), AKLR main bbf6a308 (`K/` =
`aklr/plugins/sglang/models/`) and its launch census. "Tag only" = in the tag, not in the traces: the images' builds
are not in source, nor is `kernel_kernel`. Chain shares use 1.7 us a launch (trace tool), candidate floors 1.6 us.

## The step at a glance

| point (concurrency) | step kind, requests | steps | kernels / step | step ms (tracer removed) | launch-bound kernels | saved: runs of light kernels | saved: tier A (kinds guessed from names) | saved: each light run inside the heavy kernel beside it (upper bound) |
|---|---|---|---|---|---|---|---|---|
| FP8 TP4 (8) | VERIFY, bs 1 | 1589 | 1089 | 7.43 | 80% | 15.0% | 11.9% | 18.9% |
| FP8 TP4 (8) | VERIFY, bs 5-8 | 240 | 1304 | 11.75 | 78% | 12.4% | 9.7% | 14.1% |
| FP8 TP4 (64) | VERIFY, bs 33-64 | 1490 | 1511 | 56.41 | 77% | 2.7% | 2.8% | 3.5% |
| MXFP4 TP4 (8) | VERIFY, bs 1 | 2685 | 1319 | 6.34 | 87% | 26.6% | 20.0% | 28.0% |
| MXFP4 TP4 (16) | VERIFY, bs 9-16 | 138 | 1430 | 12.62 | 76% | 11.5% | 11.3% | 14.6% |
| MXFP4 TP2 (1) | VERIFY, bs 1 | 2064 | 1498 | 7.59 | 81% | 21.3% | 20.7% | 27.3% |
| MXFP4 TP2 (40) | VERIFY, bs 17-32 | 1389 | 1625 | 27.30 | 74% | 5.8% | 6.1% | 7.5% |
| Qwen3.8-Next TP1 (16) | VERIFY, bs 1 | 650 | 1818 | 11.86 | 87% | 19.6% | 18.5% | 22.8% |

69-87% of a step's kernels are launch-bound at every batch size. Tier A+ (kinds guessed from names) would save
19-29% of the step at bs 1, 12-19% at bs 5-8, 9-15% at bs 9-16, 6-11% at bs 17-32, under 7% above. At bs 1 MXFP4
launches 230 more kernels than FP8: separate norm and per-token quantizer kernels, and a three-launch router.

## Qwen3.8-Flash-Next's daily recipe on main 7ce3f948 (2026-12-02)

`qwen38next-fp4` (SGLang 0.5.23, TP1, NEXTN 3 steps of 4 tokens, the daily command), AKLR on.

| Requests | Kernels / step | Step ms (tracer removed) | Light kernels | Tier A / B |
|---|---|---|---|---|
| 1 | 1986 | 14.47 | 89% | 15.3% / 21.8% |
| 8 | 2238 | 18.26 | 87% | 14.2% / 19.5% |

- Served: nothing in the step. `Qwen3_5GatedDeltaNet.forward` and `Qwen2MoeSparseMoeBlock.forward` are
  `out_of_contract`, `_forward_router_experts` is `no_workload` at these rows (the GDN verify, the hyper-connection
  mix and the MoE block came to main on 2026-12-04 as #399 (70a376f8e), #401 (c71d70b4f) and #413 (43c6b8b47);
  `_hc_mix_persistent_kernel` alone is 43 us, about 100 times a step).
- Left for an operand prologue: `_per_token_group_quant_8bit` 3.3 -> `kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle`
  6.5, 115 times a step (7.7% of the step as it runs; `stretch`: 1.3% by the launches, up to 2.6% with the
  quantizer's work), and -> `Cijk_Alik_Bljk_F8BS...` 6.6, 36 times (0.4%, up to 0.9%).

### Built the same day: the FP8 linears as one bundle (built and measured, not in AKLR)

The stretch above as two ops on one kernel (`ptpc_fp8_linear`, and `ptpc_fp8_linear_pair` for the GDN's
`in_proj_qkvz` and `in_proj_ba`, which read the same rows; [method.md](../method.md), "A quantizer as the
prologue"). The main model is 54 layers a verify pass (36 GDN, 18 attention), so the pair runs 36 times a pass.

- Routes: `apply_fp8_linear` (every per-channel linear) and `Qwen3_5GatedDeltaNet._forward_input_proj` (the
  pair; only when both linears are Quark W8A8 FP8 column-parallel linears that do nothing but that call).
- Validation (MI355X, 50 workloads, none demoted): the pair 1.41-2.23x at 1-64 rows, the 16384-column linear
  alone 1.15-1.47x at 1-16, 13312 columns 1.27-1.58x at 1-12, 2560 x 6144 1.37-1.84x at 1-8, 640 columns
  1.55-2.22x and the row-major 96 columns 1.59-2.36x at 1-16.
- Same node, same build, the measured files laid over or not (40 / 40 / 80 requests; the draft's accepted
  length 2.32 in both arms):

| Requests | Median inter-token ms, off -> on | Tokens/s, off -> on |
|---|---|---|
| 1 | 14.70 -> 13.90 (-5.4%) | 149.5 -> 161.3 |
| 2 | 15.71 -> 15.06 (-4.1%) | 279.3 -> 289.3 |
| 8 | 16.96 -> 16.71 (-1.5%) | 906.9 -> 921.1 |

  At 8 requests a verify pass is 32 rows: only the pair still serves there, and it returns what its 36 calls
  save (8 us each). The first build (single linears up to 8 rows, no pair) measured -1.4% at 1 request and
  nothing at 2 and 8.
- Measured and not built: the gated norm before `out_proj` (`_layer_norm_fwd_1pass_kernel`, 36 a pass) and
  `_fused_sigmoid_mul` before `o_proj` (18 a pass) as first stages of those linears. Timed in front of the fused
  linear from a graph, each costs what a launch costs and little more: the norm +1.81 / +1.86 / +1.90 us at
  1 / 4 / 8 rows, the sigmoid-mul +1.72 / +1.80 / +1.95. A fused form has to redo the rows in every GEMM
  workgroup or hand them over through a mailbox, about a microsecond either way, so the two together return
  under 0.3% of the step at one request.

## Chains of a decode step

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| GDN, FP8: `CK-bs` -> `wv_splitk_small_fp16_bf16_kernel` (12-16 rows `_gemm_a16_w16_kernel`, 20+ `Cijk_Alik_Bljk_BBS_...`) -> `fused_qkvzba_split_reshape_cat_contiguous_kernel` -> `compare_scalar_kernel` -> `_causal_conv1d_update_kernel` -> `fused_sigmoid_gating_delta_rule_update_kernel` -> `_layer_norm_fwd_1pass_kernel` -> `dynamic_per_group_scaled_quant_kernel` -> `CK-bs` | x45; 8.05% / 6.65% / 5.09% | `Qwen3_5GatedDeltaNet.forward` (`srt/models/qwen3_5.py:979`); state kernels in `GDNAttnBackend.forward_extend` (`srt/layers/attention/linear/gdn_backend.py:948`) | heavy, heavy, each, each (layer-invariant), each, heavy, whole, whole, heavy; cut before by the fused all-reduce + norm + quant, after by the stage all-reduce |
| GDN, MXFP4: `_gemma_fused_add_rmsnorm_kernel` -> `_per_token_group_quant_8bit` -> `CK-pc` (qkvz and ba packed) -> split -> conv -> recurrence -> `_layer_norm_fwd_1pass_kernel` -> `_per_token_group_quant_8bit` -> `kernel_gemm_0` or `CK-pc` | x45; 9.44% / 7.74% / 6.40% | same | whole, whole, heavy, each, each, heavy, whole, whole (one scale per token over 16 heads), heavy |
| MoE, FP8: up to 8 rows `smallm_router_r1` -> `smallm_f8_p1` -> `smallm_f8_p2`; 12-20 rows `local_device_load_rmsnorm_naive` -> `hgemm_bf16` -> `_router_triton_kernel` -> `_fused_append_shared_experts_with_weights_kernel` -> `smallm_f8_p1` -> `smallm_f8_p2`; above 20, after the append: `opus_moe_sorting_entry` x2 -> `dynamic_per_group_scaled_quant_kernel` -> `fmoe_bf16_blockscaleFp8_...` | x60; 2.7% / 2.1% / 3.7% | `Qwen2MoeSparseMoeBlock._forward_router_experts` (`srt/models/qwen2_moe.py:693`); the norm in the layer's `ffn_boundary.prepare` (`qwen3_5.py:1223`) | whole (the local half of the all-reduce + norm), heavy, whole, each, heavy, heavy |
| MoE, MXFP4 (up to 40 rows): `_gemma_fused_add_rmsnorm_kernel` -> `hgemm_bf16` -> `_router_triton_kernel` -> `_fused_append_shared_experts_with_weights_kernel` -> `smallm_p1` -> `smallm_p2` | x60; 8.04% / 5.28% / 4.36% | same | whole, heavy, whole, each, heavy, heavy |
| Attention front: (MXFP4 only: `_gemma_fused_add_rmsnorm_kernel` -> `_per_token_group_quant_8bit` ->) GEMM -> `_fused_qk_gemma_rmsnorm_gate_kernel` -> `_triton_mrope_forward_fused` -> `reshape_and_cache_flash` -> `CUDAFunctorOnSelf_add` -> (bs 2+: `_vattn_seg_plan_kernel` ->) `vattn_asm` | x15; FP8 1.71% / 1.70% / 1.30%; MXFP4 2.81% / 2.64% / 2.18% | `Qwen3_5AttentionDecoderLayer.self_attention` (`qwen3_5.py:1620`): `forward_prepare_fused_gate` (`:1516`), `AiterAttnBackend` (`srt/layers/attention/aiter_backend.py:3793, 4197-4205`) | heavy, whole, each, each, each (layer-invariant), whole (layer-invariant), heavy |
| Attention tail: `vattn_asm` -> `vred_asm` -> `_fused_sigmoid_mul_kernel` -> `dynamic_per_group_scaled_quant_kernel` (MXFP4 `_per_token_group_quant_8bit`) -> GEMM | x15; FP8 1.37% / 1.13% / 0.87%; MXFP4 1.61% at bs 1 | same (`:1633-1644`) | heavy, whole, each, whole, heavy; the stage all-reduce follows |
| Qwen3.8-Next HC tail: `hc_combine_gate_kernel` -> `hc_combine_apply_kernel` -> `grouped_gemma_rmsnorm_kernel` -> `_hc_mix_persistent_kernel` | x102 (twice a layer) | `GatedResidual.combine`, then the next `mix` (`srt/layers/hyperconnection.py:353-393, 236-299`) | heavy (split GEMV), whole (folds its 8 partials), whole, heavy |
| Qwen3.8-Next GDN: `_per_token_group_quant_8bit` -> `CK-pc` -> `_per_token_group_quant_8bit` -> `Cijk_Alik_Bljk_F8BS_...` -> split -> `compare_scalar_kernel` -> conv -> `gdn_replayssm_spec_circular_kernel` | x36; 3.3% / 2.9% / - | `Qwen3_5GatedDeltaNet.forward`; `_replayssm_target_verify` (`gdn_backend.py:1441`) | whole, heavy, whole, heavy, each, each, each, heavy |

Per step: count, then the step's share if the chain were one launch, at bs 1 / 2-4 / 5-8. `CK-bs`, `CK-pc`:
`kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle`, `..._multi_d_b_preshuffle`; kinds in
`qwen.catalogue.json`. Not in the table: the draft layer's attention (x1 FP8, x2 MXFP4; about 31 launches, a floor of
0.4% and 1.0%; mRoPE is fused only for 2-D positions, `mrope.py:266-268`) and Qwen3.8-Next's QSA attention (x11,
1.88% + 1.41% at bs 1, owning function at `qwen4_exp.py:1912`).

## Already fused: do not redo

- MoE: `smallm_router_r1` is the gate GEMV, top-10 and shared slot in one launch at 1-8 rows (FP8 trace only;
  `smallm_router_gfx950/__init__.py:18, 37-48, 106-121`); `smallm_p1/p2` (MXFP4, to 40 rows) and `smallm_f8_p1/p2`
  (FP8, to 20) are the experts in two launches, TP4 shape only (`smallm_moe_gfx950/__init__.py:39-43`).
- Attention (both traces): q/k norm + gate split is one kernel (`qwen3_5.py:1527`); `vattn_asm` + `vred_asm` is the
  verify attention in two launches (conditions: `aiter_backend.py:4172-4195`).
- All-reduce + RMSNorm (+ 1x128 quant) is one cross-GPU kernel for block-FP8 inputs; at 20-32 rows the FP8 trace has
  the two-kernel form, its second kernel local (`A/csrc/include/custom_all_reduce.cuh:1566-1583, 6104-6184`).
- GDN input projections: one GEMM on weights packed at load, up to 64 rows, for BF16 and per-channel FP8
  (`qwen3_5.py:697-797, 815-851`): the MXFP4 trace takes it; `qwen4_exp` is excluded (`:166-167, 705-709`).
- Tag only: `smallm_fp8_blockscale_gfx950`, the 1x128 quantizer inside the block-FP8 GEMM (`fp8_utils.py:1707-1713`);
  `_fp8_tuple_input`, the gated norm or gate emitting per-token FP8 (`qwen3_5.py:318-331, 1098-1109, 1636-1637`).
- Not for HIP: split + conv in one kernel is CUDA-only (`qwen3_5.py:184-186`; `supports_packed_verify` is undefined).
- Qwen3.8-Next: `_hc_mix_persistent_kernel` holds both mix GEMMs (`hc_mix.py:1-27`), 4.5 ms of the bs-1 step's traced
  time: a kernel-speed target. Apply + next norm in one launch: sm_100, 1 row (`hyperconnection.py:187-196, 302-307`).

## AKLR today

- Version policy: a route lists the sglang releases it hooks, exact ones or PEP 440 ranges, matched against the
  installed public version (`sglang_route` in `aklr/plugins/sglang/hook.py`); on any other build sglang runs its own
  code. In `K/qwen3_5/api.py` the GDN `forward` and the attention `self_attention` routes list `("1.0.0",)`, so on
  0.5.23 they do not hook; the GDN `_forward_input_proj` route and the two `Qwen2MoeSparseMoeBlock` routes
  (`K/qwen2_moe/api.py`) list `("0.5.22", "0.5.23", "1.0.0")`.
- The route bullets below were read at main bbf6a308, the commit their `K/` line numbers belong to; since then the
  GDN `forward` route also routes TARGET_VERIFY steps (`_verify` in `K/qwen3_5/api.py`).
- GDN route: DECODE and EXTEND only (`K/qwen3_5/api.py:184-189`): all 45 calls of a verify step fall back; so do
  ReplaySSM rings (`:298-301`) and, in any mode, the MXFP4 checkpoint's per-channel FP8 projections (`:192-197`).
  Census: `gdn_decode_group_fp8_quant` 2 launches (rows 1, 2, 4, 8, 16); `gdn_decode` 2, 1 from 56 rows.
- Attention route: `spec_info is None` only (`:378`): no verify or draft step. Census: 4 launches for
  `gated_attention_decode_group_fp8_quant` (rows 1, 2, 4 ... 64), 3 for `gated_attention_decode`.
- MoE: `_forward_router_experts` has no mode or `spec_info` condition (`K/qwen2_moe/api.py:124-137`): the one Qwen
  route that can serve a verify step (no served log to confirm). Census, `qwen2_moe_fp8_router_experts`: 3 launches
  at rows 1-8, as upstream; 6 at 10-64 (no workload at 36), where upstream has 5 up to 20 rows and 7 above. `qwen2_moe_mxfp4_router_experts` has unmeasured kernels for rows 4, 8 (three launches)
  and 12-40 (four): none serves. `qwen2_moe_mxfp4_moe` needs an unfused shared expert (`:209`). Provider `fused_moe`
  (MXFP4, 513 experts): 2 launches against 5 at rows 48, 56 ... 128.
- Other shapes: no TP2 or TP1 scenario (GDN caps a rank at 16 value heads, `K/qwen3_5/contract.py:96-99`) except
  provider `fused_moe...inter_dim512`. Qwen3.8-Next's GDN layers and MoE blocks are Qwen3.5's classes
  (`qwen4_exp.py:1748-1773`): their routes are entered and fall back; its `self_attention` override is not hooked.

## Candidates, ranked

| # | Run | Kind | Launches now -> tier A / with waits | Floor saving (share of the step, at which rows) | Technique (row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | GDN verify chain, Qwen3.5, x45 | across a framework function (AKLR's GDN ops are decode-only: a verify op and route) | FP8 9 -> 4 (5 with the GEMMs untouched) / 1; MXFP4 9 -> 3-4 / 1 | MXFP4 -5..-6: 360-432 us = 5.7-6.8% (bs 1), 4.7-5.6% (bs 2-4), 3.9-4.6% (bs 5-8); FP8 -4..-5: 288-360 us = 3.9-4.8%, 3.2-4.0%, 2.5-3.1% | prologue (split + conv redone by the recurrence's workgroups; quant in the out GEMM); epilogue (norm + quant by the workgroup that owns a head); hoist the compare; start from AKLR's `gdn_decode*` kernels and aiter's one-for-one verify recurrence `flydsl_gdr_mtp_sglang`, which sglang does not call | high | verify state: draft windows, state snapshots, tree drafts, ReplaySSM (`gdn_backend.py:1041-1163`); the conv shifts state other workgroups read (`causal_conv1d_triton.py:785`) |
| 2 | MoE front, MXFP4, up to 40 rows, x60 | coverage gap (not fusion): AKLR's kernels for this contract are unmeasured; upstream's one-launch router is not taken | 5 in the function -> 3 (rows 4, 8), 4 (12-40) | -2: 192 us = 3.0% (bs 1); -1: 96 us = 1.2% (bs 3-4), 1.0% (bs 5-8) | none; then last finisher for the 12-40 kernel's second router launch, prologue for the boundary norm (-1 each) | low | numerics: upstream keeps BF16 activations up to 40 rows, the op quantizes them to MXFP4 |
| 3 | Quantizer kernels before GEMMs: MXFP4 x120, FP8 x60 (out_proj, o_proj) | coverage gap (not fusion) where the tag has it: FP8, and the MXFP4 60 after the gated norm and gate; across a framework function for the MXFP4 60 after the input norm | 2 -> 1 each | MXFP4 -120: 192 us = 3.0% (bs 1), 2.5% (bs 2-4), 2.1% (bs 5-8); FP8 -60: 96 us = 1.3%, 1.1%, 0.8% | prologue: the quantizer inside the GEMM that reads its rows, the design techniques.md names | low; medium for the input norm | a per-token scale needs the whole row's maximum in every workgroup; the norm readout hands FP8 only to block-FP8 linears (`qwen3_5.py:310-315, 1184-1194`); AKLR's FP8 ops hand o_proj quantized rows |
| 4 | `qwen2_moe_fp8_router_experts` at rows 10-64, FP8, x60 | inside an AKLR op | 6 -> 3 (as its own kernel at rows 1-8) / 2 | -3: 288 us = about 3% (bs 3-4), 2.5% (bs 5-8), 1.7% (bs 9-16) | last finisher (select after the router GEMV, finish after the down GEMM); epilogue (activate + quantize) | medium | at 12-20 rows it launches one more kernel than upstream: `opcheck` on both clocks first |
| 5 | HC tail, Qwen3.8-Next, x102 | across a framework function | gate, apply, norm: 3 -> 2 / 1 | -1: 163 us = 1.4% (bs 1), 1.2% (bs 2-4); -2: 326 us = 2.8%, 2.5%, 2.0% (bs 5-8) | last finisher (the gate's split GEMV and its fold); norm after a heavy kernel | medium | upstream keeps the reference's summation order (`hc_combine.cuh:203-205`); PLE layers add between combine and norm |
| 6 | GDN chain, Qwen3.8-Next, x36 | across a framework function | 8 -> 3 / 1: pack the in-projections (-2), split + conv into the ReplaySSM kernel (-2), drop the compare (-1) | -5: 288 us = 2.4% (bs 1), 2.2% (bs 2-4), 1.8% (bs 5-8) | one GEMM on weights concatenated at load; prologue | low (packing) to high | upstream excludes `qwen4_exp` from packing; the ring protocol |
| 7 | Attention front + tail, Qwen3.5, x15 | across a framework function (AKLR's attention ops are decode-only) | FP8 10 (11 from bs 2) -> 5 / 3; MXFP4 12 (13) -> 6 / 3 | MXFP4 -6..-7: 144-168 us = 2.3% (bs 1), 2.2% (bs 2-4); FP8 -5..-6: 120-144 us = 1.6%, 1.6%, 1.2% (bs 5-8) | epilogue (RoPE + cache write on the norm's rows); last finisher (`vred_asm` into `vattn_asm`, gate + quant on the folder); hoist | medium; high for the asm pair | the cache write must precede the read of the 4 draft rows; the asm kernels' argument layout |
| 8 | MoE front, Qwen3.8-Next, x51 | across a framework function | 7 -> 4 | -3: 245 us = 2.1% (bs 1), 1.8% (bs 2-4) | prologue (sort + MX quant into the first expert stage, as `g1_fold.py`) | medium | no AKLR scenario at TP1 shapes |
| 9 | Hoists: `compare_scalar_kernel` x45; in the 15 main layers `seq_lens + 4` and `_vattn_seg_plan_kernel` | across a framework function | 45 -> 0; 15 -> 1; 15 -> 1 | FP8 94 us = 1.3% (bs 1), 117 us = 1.3% (bs 2-4); MXFP4 0.4-0.6% | layer-invariant kernels (method.md) | trivial | the compare's result is unused unless `SGLANG_ENABLE_PP_SPEC` (`linear/utils.py:16-17, 111-115`) |
| 10 | AKLR's decode ops, plain decode only | inside an AKLR op | `gated_attention_decode_group_fp8_quant` 4 -> 3 (quant into the merge, as `qwen3_next_...`'s `_merge_gate_quantize`); `gdn_decode*` 2 -> 1 at rows up to 32 | 96 us, about 1% of a step; nothing under MTP | epilogue; last finisher | low | no value while the recipe is MTP |

Tier A: `launches_without_waits` by hand on the traced chains with `qwen.catalogue.json`. #9: the plan is cached per forward by the address of `seq_lens` (`vattn_asm_gfx950/__init__.py:465-492`)
and each layer passes a fresh `seq_lens + max_q_len` (`aiter_backend.py:4203-4205`): hoist the add (inferred).

## Open questions

- Which sglang and aiter builds (version string) the daily recipe serves: decides whether any route hooks, and
  whether #3, the MXFP4 router miss (#2) and the MXFP4 trace's missing compare are old code or switches.
- #1: does the verify commit (`fused_conv_window_scatter_multi`, `mamba_state_scatter_triton.py:709`) rewrite
  conv_state from the draft windows? Then the conv's in-place shift is dead in verify and the hazard goes.
- #2, #4: `fuse_kernel served` on an AKLR-on MTP run: is the FP8 MoE route served at rows 4-32, and why do the MXFP4
  router-experts kernels carry no measurement?
- Rows per request at TP2, TP1; a TP2 chain brief; kinds of Qwen3.8-Next's QSA chain.
