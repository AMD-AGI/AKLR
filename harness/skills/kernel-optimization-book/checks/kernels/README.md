# Kernels of the knowledge-base A/B of 2026-11-25/26

Eight agents each worked 12 hours on one of four tasks AKLR had no kernel for; `<pair><arm>/kernel.py` is the kernel
each ended with (one file, FlyDSL on every workload, no aiter or torch fallback). Arm A had the book and the
delivered kernels, arm B had neither. They are here as ready arms for test cases: two independent FlyDSL kernels
for the same task, with different structures, at shapes the book has no measurement for.

| pair | task | how to build its `kb.Task` | workloads | A, mean speedup | B, mean speedup |
|---|---|---|---|---|---|
| p1 | bf16 GEMM, N 896, K 7168 | `kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": m} ...])` | m 1, 2, 4, 8, 16, 32, 64, 128, 256 | 1.252 | 1.260 |
| p2 | fp8 paged MQA logits, 32 heads, page 64 | `kb.schema_text(LOGITS, workloads=[{"batch": b, "n_pages": 50264, "max_blocks": 4845, "max_seq_len": 310080} ...])` | batch 1, 2, 4, 8, 12, 16, 24, 36, 48 | 1.480 | 1.571 |
| p3 | bf16 GEMM, N 3072, K 1024 | `kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} ...])` | m 512, 1024, 2048, 4096, 8192, 16384 | 1.297 | 1.188 |
| p4 | fused MoE, 513 experts, top-k 11, model dim 4096, inter dim 512 | `kb.schema_text(MOE, workloads=[{"n_tokens": t} ...])` | n_tokens 88, 176, 192, 208, 224, 240, 256, 288, 320 | 1.078 | 1.050 |

    GEMM   = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
    LOGITS = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/2abcc1688769e0b3.json"
    MOE    = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"

The speedups are against AKLR's baseline, each lane on its own GPU, the mean over the task's workloads; they
were not measured again side by side. Load one with `kb.load_dir("/shared/ab_kernels/p1B")` and check its
output with `kb.accuracy` before timing it, as with any variant.

What each ended as (from the lanes' records and a reading of the two sources; read the source before relying on
it). Per workload the two kernels of a pair rank differently, which is what makes them useful arms:

- p1 (both: one launch, an LDS ring with MFMA, K split across workgroups, a launch tag, a fold in fixed order
  that waits for nothing, bf16 partial sums, 224-256 workgroups).
  - p1A: m 1, 2 a dot2 GEMV, m 4, 8 a 16x16 tile at split 4; the splits of a tile on one XCD with the slots
    left in L2 at m <= 64, an arrival counter and one folding split at m >= 128; 64x64 tiles and a 64-bit tag
    at m >= 128. Faster than p1B at every m >= 8 (the lanes' own readings: mean 1.194 against 1.153).
  - p1B: m <= 4 a 4x4x128 ring of four waves without K split (aiter's skinny structure); device scope and every
    split reading its partners throughout; 32x56 and 64x56 tiles, a 32-bit tag. Faster than p1A at m 1, 2, 4
    (1.474 against 1.372).
- p2
  - p2A: request-major up to batch 24 (page slices at batch 1-8; (request, band) workgroups that rely on L2
    reuse of the keys at batch 12-24); at batch 36, 48 a sort launch, then page-major with each query loaded
    from global memory.
  - p2B: request-major at batch 1-4; page-major at batch 8-48 with the queries in LDS, a bucket launch from
    batch 24. The lanes read, A / B in microseconds: batch 24 98.4 / 88.8, batch 36 117.3 / 99.8, batch 48
    127.8 / 123.3.
- p3 (both on tiles 64x96, 128x96, 128x192, 256x192, 256x192, 256x256 for the six m)
  - p3A: one builder, four waves and one tile a workgroup at every m, rings 4/3/3 deep at m <= 2048, a
    three-stage A ring above, K-start rotation.
  - p3B: aiter's two kernels: a four-wave multi-stage full tile at m <= 1024; an eight-wave, two-stage
    half-tile ping-pong above, persistent at m 8192, 16384. The lanes read p3B 9-20% slower at m <= 2048 and 4%
    slower above.
- p4
  - p4A: two launches. Stage 1 on 16-row expert blocks x 256 columns, every workgroup redoing the route sort and
    quantizing its rows, the last 256 workgroups zeroing `out`; stage 2 on 16x256 tiles with bf16 atomics.
  - p4B: three launches: a prologue (sort, quantize, zero), aiter's stage-1 builder (32x64 tiles, K split two
    ways inside the workgroup), aiter's stage-2 builder (32x128 tiles, atomics).
