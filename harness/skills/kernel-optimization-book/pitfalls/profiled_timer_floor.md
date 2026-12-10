---
title: "Timing a kernel under profiling puts a floor of about 4 µs under short kernels (about 2.2 µs on a tracer that signals only the timed kernels)"
kind: pitfall
scope: [rulers that profile the GPU queue on MI355X (Kineto and CUDA events with queue profiling forced, a rocprofiler-sdk kernel tracer that signals every packet), any kernel or baseline shorter than about 4.4 µs back to back; the tracer signalling only the timed kernels, about 2.2 µs and more by the grid]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_k1536_n2304_n7168_m_bands.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/bf16_n6144_n6288_k7168_n7168_short_k_m_bands.md
  - cases/bf16_narrow_n_k7168_m_bands.md
  - cases/bf16_triton_small_m.md
  - cases/bmm_bf16_one_launch.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_speculative_steps.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/gated_attention_gluon.md
  - cases/gdn_step_gluon.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/kv_compression_metadata_triton_pages4098.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/mla_query_heads_fp8_pack.md
  - cases/moe_router_sqrtsoftplus_shared_slot_triton.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
  - cases/topk_page_slots_radix_select.md
---

# The profiled timer's floor

## Symptom

A candidate and its baseline that differ a lot read about the same, or much closer than they run, on a ruler that
profiles the GPU queue. On MI355X an empty kernel (a one-element `zero_`) reads 1.69 µs replayed back to back in a
CUDA graph with CUDA events, 3.93 µs on the same ruler with `GPU_FORCE_QUEUE_PROFILING=1`, and 4.29 µs on a kernel
tracer built on rocprofiler-sdk that flushes the cache before each call and signals every packet, the flush's too
*(field, E6)*; signalling only the timed kernels, that tracer reads a one-workgroup empty kernel at about 2.2 µs, more
for a larger grid (§ Unverified records). A kernel shorter than a ruler's floor reads at it; under about 10 µs back
to back, an arm's profiled reading is not its cost. The excess fades with
length: a 16 MiB fp32 `zero_` (4.11 µs back to back) reads +35% forced and +43% on the tracer, at 64 MiB (10.09 µs)
no difference forced and +9% on the tracer *(field, E6)*.

## Root cause

The floor is the ruler's, not a cost a deployment pays per kernel. Back to back with CUDA events and no forced
queue profiling the empty kernel takes 1.70 µs; forced queue profiling reads it at 3.97 µs and the tracer at
4.36 µs, and a Triton spin kernel that runs 1.91–3.70 µs reads 4.16–4.27 µs forced and 4.47–4.51 µs on the tracer.
The floor ends between 4.4 and 5.4 µs: from 5.39 to 18.6 µs back to back both read at most 2.1% above, no difference
*(field, E4)*; another test case of the same tracer read the spin kernel 2.3–4.5% above from 5.34 to 21.6 µs
(§ Scope) *(field, E8)*.

An arm under the floor reads at it, whatever it runs, so a ratio is understated even when the other arm is far above
the floor. A FlyDSL bf16 bmm of N 128 × K 512 at batch 12 against aiter's CK batched GEMM *(field, E5)*:

| m | back to back | queue profiling forced | tracer |
|---|---|---|---|
| 8 | 1.75 vs 2.64 µs, 1.51× | 4.06 vs 4.03 µs, no difference | 4.26 vs 4.85 µs, 1.14× |
| 64 | 1.89 vs 7.67 µs, 4.05× | 4.11 vs 7.72 µs, 1.86× | 4.27 vs 9.62 µs, 2.25× |
| 112 | 2.12 vs 7.80 µs, 3.67× | 4.05 vs 7.85 µs, 1.90× | 4.28 vs 9.81 µs, 2.29× |

The CK baseline at m = 64 and 112 reads 25–26% more on the tracer than back to back, where forced queue profiling
reads it within 0.06 µs: that is cache state after the tracer's flush or the CK launch's several kernels, not the
floor *(field, E5)*.

## How to detect

- A baseline or a candidate that reads 4–5 µs on one of these timers may be at that ruler's floor.
- Time an empty kernel on the same timer beside both: a side that reads about the same as the empty kernel is at the
  floor.
- Time the call in a process without `GPU_FORCE_QUEUE_PROFILING`, replayed back to back in one CUDA graph with CUDA
  events. If both sides drop well below the profiled reading, the gap is the ruler's.

## Fix or workaround

- Before deciding that a size has no headroom, time the candidate and the baseline in pairs on the ruler that will
  judge them, with an empty kernel as the floor reference.
- Report a gain with the ruler that measured it: a back-to-back gain is not a gain on the profiled timer.

## Scope

All four profiled rulers measured (Kineto of a graph replay with queue profiling forced; CUDA events with it forced;
the tracer with and without the flush) have the floor: the empty kernel of 1.58 µs back to back reads 3.98–4.47 µs
on them, and it does not depend on the workgroup count (a 1-workgroup spin of 1.96 µs reads 4.46 µs) *(field, E8)*.
A kernel or baseline shorter than about 4.4 µs back to back reads at the floor of whichever of these rulers times it.

Above the floor, the tracer with the flush and Kineto read 2–5% high from 5.35 to 21.6 µs even on a spin kernel that
touches no memory (small gaps that can differ by GPU; CUDA events forced and the tracer without the flush read within
1.5%); the excess is about the same in µs for arms of similar length, so a 2–5% gap there between arms of
very different length does not show their costs differ *(field, E8)*. Another profiler-based timer may have another
floor or none: time an empty kernel and a kernel of about 10 µs on it beside back-to-back replay before trusting a
gap. What a deployment's graph pays per call is the back-to-back time.

## Unverified records

No test case covers these records; time an empty kernel on your own timer before acting on them.

- The kernel tracer of § Symptom, once it gives a completion signal only to the timed kernels, not to the cache
  flush before them, read a one-workgroup empty kernel at 2.22–2.29 µs behind the flush where it runs 1.76 µs back to
  back *(field, E9)*. The floor rises with the grid: an empty kernel of 256 workgroups read 2.44 µs against 1.92 back
  to back, one of 4096 workgroups 3.24 against 2.56 *(field, E10)*. With the flush signalled as well, the kernel read
  4.36 µs, its start stamped at the flush's end *(field, E9)*.

## Evidence

- E4 [2026-11, gfx950 (MI355X), torch 2.11.0, Triton 3.8.0, N=3, three rulers on the same kernels: a kernel tracer built on rocprofiler-sdk over CUDA-graph replays with the cache flushed before each call; 100 back-to-back calls in one CUDA graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.702 µs back to back, 3.969 µs forced, 4.364 µs on the tracer; Triton spin kernel back to back / forced / tracer, tracer over back to back: 1.907/4.181/4.472, 2.34; 1.945/4.163/4.478, 2.30; 2.343/4.178/4.476, 1.91; 3.018/4.192/4.482, 1.49; 3.704/4.273/4.508, 1.22; 4.378/4.454/4.596, 1.048, the forced reading no difference; 5.385/5.461, 1.021, no difference; 7.434/7.517, 1.020, no difference; 13.295/13.464, 1.016, no difference; 18.559/18.724, 1.003, no difference µs (one-element `zero_`; spin kernel of 256 workgroups × 256 lanes, 0–5000 dependent FMAs) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E4, run again on a second GPU] FlyDSL against baseline, baseline over FlyDSL, back to back / forced / tracer: m = 8: 1.749 vs 2.642 µs, 1.514 (1.506–1.522); 4.056 vs 4.028 µs, 0.990, no difference; 4.260 vs 4.852 µs, 1.139 (1.136–1.142); m = 64: 1.889 vs 7.667 µs, 4.047; 4.109 vs 7.723 µs, 1.864; 4.272 vs 9.616 µs, 2.250; m = 112: 2.117 vs 7.800 µs, 3.669; 4.048 vs 7.847 µs, 1.903; 4.284 vs 9.814 µs, 2.291 (FlyDSL bf16 bmm against aiter's CK batched GEMM, N 128 × K 512, batch 12, m 8, 64 and 112) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed three ways: a kernel tracer built on rocprofiler-sdk with the cache flushed before each call; 100 back-to-back calls in one graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.69 µs back to back, 3.93 µs with queue profiling forced, 4.29 µs on the tracer; `zero_` of 16/64/128/256 MiB fp32 4.11/10.09/17.91/33.35 µs back to back, tracer over back to back 1.430/1.089/1.024/1.001 (5.88/10.99/18.34/33.38 µs; the last no difference), forced over back to back 1.354/1.002/1.001/1.000 (5.58 µs at 16 MiB; the last three no difference) (`zero_` of 1 element to 256 MiB fp32) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
- E8 [2026-11, gfx950 (MI355X), torch 2.11.0, Triton 3.8.0, N=3, four rulers on the same kernels against 200 back-to-back calls in one CUDA graph replayed between CUDA events in a process with no profiler: Kineto kernel durations of one replay of a 40-call graph with GPU_FORCE_QUEUE_PROFILING=1; the back-to-back timing with GPU_FORCE_QUEUE_PROFILING=1; a kernel tracer built on rocprofiler-sdk over graph replays with the cache flushed before each call, and the same without the flush; run again on a second GPU] one-element `zero_` 1.576 µs back to back, 3.979 Kineto, 3.998 forced, 4.466 tracer with flush, 4.072 without; 256-workgroup spin 2.381 and 3.369 µs back to back read 4.239/4.249 Kineto, 4.291/4.297 forced, 4.584/4.596 with flush, 4.368/4.368 without; profiled over back to back, Kineto / forced / with flush / without: 4.410 µs 1.016 / 1.008 / 1.061 / 1.012; 5.352 µs 1.024 / 1.002 / 1.031 / 0.999; 6.341 µs 1.037 / 1.003 / 1.043 / 1.010; 7.278 µs 1.032 / 1.001 / 1.045 / 1.011; 9.695 µs 1.026 / 1.001 / 1.039 / 1.008; 21.602 µs 1.031 / 1.000 / 1.023 / 1.003 (22.116 µs with flush); gaps under 2% no difference; 1-workgroup spin 1.956 µs reads 4.456 µs with flush, 9.357 µs reads 9.567 µs, 1.022; control: the same arm twice on the tracer, 1.000 (Triton spin kernel, 256 or 1 workgroup × 256 lanes, 300–6000 dependent FMAs; one-element `zero_`) check: checks/pitfalls__profiled_timer_floor__04_scope/check_1.py
- E9 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=2 GPUs × 3 readings of a kernel tracer built on rocprofiler-sdk that gives a completion signal only to the timed kernels, the cache flushed before each call, against N=3 GPUs of back-to-back graph replay with CUDA events; N=3 GPUs of a copy of the tracer giving chosen packets a completion signal] one-workgroup empty kernel 1.76 µs back to back, 2.22–2.29 µs on the tracer; flush and kernel both signalled: the kernel reads 4.36 µs, starting at the flush's end time; only the kernel signalled: 2.12–2.24 µs
- E10 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, medians; a spin kernel (0 iterations: an empty kernel) replayed 1024 times back to back, read with 1 kernel in 16 signalled and by CUDA events with no packet signalled, and the same kernel as the only signalled one behind a 1 GiB read, 128 times, on the tracer of E9 signalling only the timed kernels] one workgroup, 0–60 iterations: 1.72–1.76, 1.67–1.72, 2.20–2.24 µs; 256 workgroups, 0 iterations: 1.92, 1.85, 2.44; 4096 workgroups, 0 iterations: 2.56, 2.56, 3.24
