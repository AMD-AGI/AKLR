---
title: "EP against TP for a MoE layer at a few tokens per GPU: what EP's dispatch costs, and what removed part of it"
kind: topic
ops: [moe]
dtypes: [mxfp4, fp8]
regimes: ["few tokens per GPU", "tokens per GPU 1-96"]
gens: [gfx950]
flydsl: 0.3.2
sources:
  - https://github.com/ROCm/aiter/issues/5322
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/
  - xiaobochen-amd/aiter@40ae5ad7f (branch kyle/megamoe-ep8-campaign-20260910)
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
---

# EP dispatch and combine at a few tokens per GPU

## Route here when

- Choosing expert (EP) or tensor parallelism (TP) for a MoE layer at a few tokens per GPU (decode).
- An EP MoE layer is slower than its GEMMs explain.
- Writing a dispatch between GPUs. **Trap:** `MegaMoEV2`'s stage 1, and the fused EP MoE kernels taken
  from it, wait inside one launch on flags other workgroups write (whether bounded was not checked); such a wait hangs or reads garbage when not all
  workgroups are resident (`../gemm/correctness.md` §4). Bound it with hand-off (`../attention/split_kv.md` §2, Bounded
  wait), or use a separate launch or a last-arriver count; what carries over from §2 is the layout and where the acquire
  goes. Three such kernels whole:
  [cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8](../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md).

Kernel files: `../flydsl/kernels/flydsl_kernel_library.md`; MoE GEMMs: `../moe/INDEX.md`.

## Where this holds

- One node of eight MI355X; GLM-5.2 (hidden 6144, 256 routed experts, top-8, one shared expert, MXFP4) on sglang with
  TP8 attention and EAGLE (acceptance 3.61); 75 MoE layers per verify forward.
- 14 concurrent requests: a verify forward has 84 tokens; under EP8 `MegaMoEV2` gets about 11 per GPU after the
  reduce-scatter (S10; not checked at run time), under TP8 all 84.
- Not measured: other concurrencies, prefill token counts, DP attention, EP across nodes, other dispatch kernels.

## 1. What EP costs against TP

- **The layouts differ by more than the all-to-all.** EP8 also reduce-scatters and all-gathers around each MoE layer
  instead of TP's allreduce fused with RMSNorm (S10), runs the shared expert unfused on the same stream unless
  `SGLANG_ROCM_USE_MULTI_STREAM` is set (S11), and keeps the whole shared expert on every GPU (S15).
- EP8 with `MegaMoEV2` served 20.7–22.5% fewer output tok/s than TP8/EP1 *(field, E1)* *(field, E2)*.
- **The GEMM shapes were not the difference**: aiter's two-stage MoE kernel on one GPU, EP8 shape 2.1% slower
  *(field, E3)*; `MegaMoEV2`'s own GEMMs were not compared.
- **Most of the gap is not in an isolated timing of the dispatch**: the dispatch was about 2.6 ms of an ~8 ms per-cycle
  gap (estimated). After §2 EP8 was still about 3.9 ms per cycle behind (estimated, arms timed in different
  sessions) *(field, E11)*.
- **`MegaMoEV2`'s time grows far slower than its tokens** (2.2× from 1 to 96) *(field, E4)*.
- **What is left after §2**: a probe cutting GEMM1's K from 24 steps to 2 gained about 3.5 ms per cycle (estimated)
  *(field, E11)*, against about 4.5 ms to read those weights (estimated): most of GEMM1's weight read overlaps nothing.

## 2. What the dispatch protocol pays for

| State | Layout for GLM-5.2's decode | Barrier between the GPUs at each launch | Consumer's system-scope acquire |
|---|---|---|---|
| Baseline `dbd8bf5` | compact | yes | per tile, in every wave |
| r3 `a40fd4980` | direct fixed slots | yes | per wave, after the workgroup barrier |
| r4 `40ae5ad7f` | direct fixed slots, two parity halves | compact layout only | once per workgroup, before the workgroup barrier |
| aiter main `790fae18f` | compact (fixed slots only at 8 GPUs × 48 experts, S4) | fixed-slot path only (S4) | not read |

r3 and r4 are not upstream.

- **A packed layout waits for every GPU's counts.** With a fixed region per expert a producer claims a row with one
  system-scope atomic on the destination's counter (S5) and writes without waiting. `MegaMoEV2` uses fixed slots only
  at ≤ 255 reserved tokens per GPU (S1) and direct dispatch only at 8 GPUs × 48 experts (S2), so GLM-5.2 (256 reserved,
  32 experts per GPU) ran compact. Opening the direct path gained 4.87% *(field, E8)*, together with retuned
  configurations (share of each not measured); the same commit fixed direct-path defects (capacity check, a one-element `group_done`, agent-scope
  acquire, S6) and bounded fixed slots by buffer bytes (S17). Cost: worst-case room on every destination, twice with
  parity halves (about 384 MiB per half here, estimated); it does not fit at prefill token counts.
- **A barrier between the eight GPUs opens every launch** (S3), so a launch does not overwrite rows a peer still reads.
  Two parity halves remove it: a launch writes the half its parity selects (S7), and `count_done` already keeps the
  GPUs within one launch of each other (S8). Without that bound, dropping the barrier is a data race.
- **A system-scope acquire per wave**: issue it once per workgroup, in order **wait for the plan's flag, acquire, then
  the workgroup barrier** (S9). After the barrier from one wave leaves the others reading stale lines; in every wave it
  is the per-wave cost again. With the barrier gone and the acquire per workgroup the dispatch went from 37.4 to 19.4 µs
  per layer, +4.72% throughput *(field, E9)*; with both commits EP8 trailed TP8 by 15% instead of 22.5% *(field, E10)*.

## 3. Changes that did not move it

- **More CUs for the dispatch**: 1.1% at best *(field, E5)*; dispatch workgroups share the launch with GEMM1 and join it
  when done (S12, S13).
- **Launch geometry from the tuning table**: `MegaMoEV2` does not read it; only the standalone
  `FlyDSLDispatchCombineIntraNodeOp.dispatch()` does (S14). Six added rules changed nothing *(field, E6)*.
- **Chunking the payload** (`payload_chunk_rows`): stage 1 65% slower *(field, E7)*.

## 4. Measuring it

- Time the operator at the tokens per GPU it gets in the deployment (about 11 per verify forward under EP8, not 84): the
  count picks the configuration bucket (S16), and the best `num_dispatch_cu` changed with it (E5).
- Judge EP against TP end to end at the deployment's concurrency: `MegaMoEV2` 4.6–11.5% faster alone gave 2.7–3.5% more
  output tokens at concurrency 8 and 16 *(field, E12)*.
- A collective's traced time includes waiting for peers: `../pitfalls/nograph_trace_inflates_collectives.md`.

## Evidence

- E1 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2 per aiter's pin, N=3 (median of three after a discarded warm-up; the first EP8 repeat was a cold outlier), sglang serving bench, 32 prompts, 1024 in / 256 out, concurrency 14, EAGLE 5 steps / 6 draft tokens, simulated acceptance length 3.61, decode reserve 256 tokens per GPU] TP8/EP1 1372.68 output tok/s, TPOT 7.13 ms; tuned EP8 `MegaMoEV2` 1089.03 tok/s, 9.21 ms (https://github.com/ROCm/aiter/issues/5322)
- E2 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=3, E1's protocol, aiter 70f50bb10 plus the environment commit 4ba4205c6 on the tuning run's branch, sglang b96766116] TP8/EP1 1372.10 tok/s, 7.18 ms; EP8 1063.75 tok/s, 9.40 ms
- E3 [2026-09, gfx950, FlyDSL 0.3.2, N=?, one GPU, a MoE minibench: aiter's `flydsl_moe_stage1`/`stage2` with FP4 activations and FP4 weights, replayed from a CUDA graph, 75 layers at M = concurrency and at M = 6 × concurrency, concurrency not recorded (the tool's default is 10)] EP8 shape 8112 µs, TP8 shape 7946 µs; the report's bandwidth column does not follow from its bytes and times and is not used
- E4 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=?, operator timing of the whole operator per layer; the tool is not named in the cited lines (the issue's validation runs `test_mega_moe_v2.py --network glm52 --max-tok-per-rank 256`)] 1 → 96 tokens per GPU: 2.2× the time
- E5 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=?, `tune_mega_moe_v2.py --sweep dispatch-cu`, aiter version and token counts not recorded] best `num_dispatch_cu` 1.1% faster than the default; at 32 tokens per GPU the default was best
- E6 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=?, `test_mega_moe_v2.py` operator timing, token count not recorded; that timing's noise 0.64% at 84 tokens] six dispatch geometries for hidden size 6144: stage-1 times within 0.31% of each other, no different from no rule
- E7 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=?, operator timing, token count not recorded] `payload_chunk_rows`: stage 1 65% slower
- E8 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=1 (one bench per candidate, scored against the best recorded in an earlier batch of runs, not a paired arm; the same commit measured 1053.33 and 1063.08 in two sessions), the tuning run's ruler (E1's workload; three warm-ups, median of 3, of the middle 3 of 5 when the spread exceeds 3%; spread 0.92%), the version r3 and r4 ran not recorded] direct fixed-slot dispatch for GLM-5.2 and the commit's other changes: 1063.08 → 1114.86 tok/s, +4.87% (xiaobochen-amd/aiter@a40fd4980, its message and diff)
- E9 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=1 (one bench per candidate), E8's ruler; the per-layer dispatch time from operator timing, N=?] parity halves without the launch barrier, acquire per workgroup: 1114.86 → 1167.52 tok/s, +4.72%; dispatch 37.4 → 19.4 µs per layer (xiaobochen-amd/aiter@40ae5ad7f)
- E10 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=1 (one bench per candidate), E8's ruler; TP8/EP1 from E2, a separate measurement and protocol] EP8 1063.08 → 1167.52 tok/s against TP8/EP1's 1372.10
- E11 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2, N=1 (one bench per arm), E8's ruler, a subtractive probe] GEMM1 K 24 → 2 steps: 1167 → 1308 tok/s, TPOT 8.27 → 7.29 ms
- E12 [2026-09, gfx950 (MI355X ×8), FlyDSL 0.3.2 per aiter's pin, N=?, E1's workload at concurrency 8 and 16; in isolation, the operator's cross-rank maximum per token bucket] tuned against untuned `MegaMoEV2`: 4.6–11.5% faster in isolation; 898.08 → 922.45 output tok/s at concurrency 8, 1491.59 → 1543.57 at 16 (https://github.com/ROCm/aiter/issues/5322)
- S1 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py:52 `compact = self.mtpr > FIXED_SLOT_MAX_MTPR`, with `FIXED_SLOT_MAX_MTPR = 255` at `mega_moe_config.py:27`; the reserve must be a power of two (`mega_moe_v2.py:37-38`)
- S2 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:42 `_use_direct_fixed_slot` is true only with fixed slots enabled and `npes == 8 and experts_per_rank == 48 and cap == required_cap`
- S3 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:251-252 the owner workgroup's first `npes` threads store this launch's epoch into each peer's `launch_ready` slot, then wait until the peer's has arrived; the other workgroups wait at the owner's gate (:277)
- S4 ROCm/aiter@790fae18f:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:59 fixed slots other than eight GPUs with 48 experts per GPU raise; `launch_ready` is set up (:327-329) and the barrier run (:364-394) only on the fixed-slot path
- S5 xiaobochen-amd/aiter@40ae5ad7f:aiter/ops/flydsl/kernels/mega_moe/dispatch.py:288-292 a producer claims its row with `atomic_add_system` on the destination's per-expert counter
- S6 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py:127 `group_done` has one element, while the direct path's reset writes `fz_npes` of them (`mega_moe_stage1.py:263-264`); its consumers take `fence_agent_acquire` (:402), and the per-tile `fence_system_acquire` runs only off the direct path (:450-451); fixed in xiaobochen-amd/aiter@a40fd4980
- S7 xiaobochen-amd/aiter@40ae5ad7f:aiter/ops/flydsl/kernels/mega_moe/dispatch.py:260-261 "Parity mirrors the slot region, so this launch never overwrites rows the destination is still consuming for the previous launch."
- S8 xiaobochen-amd/aiter@40ae5ad7f:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:152-154 "Direct fixed slots mirror the payload region per epoch parity and the count_done handshake already bounds the launch skew to one epoch, so only the single-buffered compact layout still needs the cross-rank launch barrier" (`launch_barrier = not direct_fixed_slot`, :155)
- S9 xiaobochen-amd/aiter@40ae5ad7f:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:412-424 thread 0 waits for the plan's flag, then `fence_system_acquire()` ("acquire once per block instead of per work item", :418-420), then `fx.barrier()`
- S10 xiaobochen-amd/sglang@b96766116:python/sglang/srt/layers/communicator.py:386-394 a sparse layer with an all-to-all backend runs its MoE `SCATTERED`; `_scatter_hidden_states_and_residual` (:1182-1195) reduce-scatters attention's output to `1/attn_tp_size` per GPU before it, and `_scattered_to_tp_attn_full` (:931, :944) gathers it back
- S11 xiaobochen-amd/sglang@b96766116:python/sglang/srt/layers/moe/mega_moe.py:137-151 the shared expert and the MegaMoE call run on two streams only under graph capture, with the shared expert unfused and `moe.alt_stream` set; `python/sglang/srt/models/deepseek_v2.py:2638-2646` creates `alt_stream` on ROCm only with `SGLANG_ROCM_USE_MULTI_STREAM`
- S12 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:106 `launch_grid_x = planner_blocks + dispatch_blocks + grid_x`
- S13 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mega_moe/mega_moe_stage1.py:425 "Control CTAs join the work pool after dispatch."
- S14 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_op.py:1100 `dispatch()` resolves its block count and warps per block from the table (`_resolve_launch_geometry("dispatch", …)`)
- S15 xiaobochen-amd/sglang@b96766116:python/sglang/srt/models/deepseek_v2.py:737-757 under the megamoe all-to-all backend the shared expert is built with `tp_size=1`
- S16 xiaobochen-amd/aiter@70f50bb10:aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:90-100 `nearest_token_bucket` picks the nearer configuration bucket
- S17 xiaobochen-amd/aiter@a40fd4980:aiter/ops/flydsl/kernels/mega_moe/mega_moe_config.py:31 `FIXED_SLOT_MAX_RESERVED_BYTES = 512 << 20`, used by `use_fixed_slot_dispatch()` (:110-124)
