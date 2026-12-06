---
title: "The HIP kernels delivered with the case pages: what the eleven are made of, by construct"
kind: topic
ops: [gemm, quant, mla, indexer_logits, kda, topk, mhc]
dtypes: [bf16, fp8, fp32]
regimes: ["one launch", "several launches on one stream", "LDS rings filled by DMA", "sums across lanes and waves", "atomics and launch tags across workgroups"]
gens: [gfx950]
flydsl: 0.3.2
hip: 7.15
basis: "measured N=1 for the speedups and kernel times stored with the kernels on the case pages; the rest is read from the kernels' source"
sources:
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/kda_chain_verify_hip.md
  - cases/mhc_fused_post_pre.md
  - cases/topk_page_slots_radix_select.md
---

# What the delivered HIP kernels are made of

Six case pages carry eleven whole kernels written in HIP; one table per question of someone writing a HIP kernel.
A statement is a case page's or is read from the kernel's source under `cases/sources/` (written by
`python maintenance/book_sources.py <page>`), named by function or symbol. Nothing was built or timed for this
page, and the tables do not rank the kernels. Building and calling: `SKILL.md` § Build and timing. The chain verify
pair requires HIP 7.0 or later, the others the front matter's `hip`.

## Route here when

- You write a HIP kernel and look for the delivered kernel nearest in construct (an LDS ring, a sum across a wave,
  an atomic across workgroups, an MFMA form): §8.
- You need what a delivered HIP entry checks, how it takes the stream and what it allocates per call (§1), or how
  many launches a call makes and on which grid (§2).
- You have a HIP kernel beside a FlyDSL or Triton kernel of the same op on a case page and need what the page says
  of the two (§7).

## The eleven kernels

A row's label names the kernel in every table below; a name in code font is the function or symbol of its
`kernel.hip`, or of `gemm_stream.h` where said.

| Label | Files under `cases/sources/` | Op and delivered sizes | Case page |
|---|---|---|---|
| GEMM 25256 | `bf16_hip_weight_stream_wide_n/kernel_1/`: `kernel.hip`, `gemm_stream.h` | bf16 GEMM, N 25256 × K 8192, m 6–256 | [cases/bf16_hip_weight_stream_wide_n](../cases/bf16_hip_weight_stream_wide_n.md) |
| GEMM 19360 | `bf16_hip_weight_stream_wide_n/kernel_2/`: the same two names | N 19360 × K 6144, m 72–192 | the same page |
| GEMM 62080 | `bf16_hip_weight_stream_wide_n/kernel_3/` | N 62080 × K 4096, m 1–128 | the same page |
| GEMM 124160 | `bf16_hip_weight_stream_wide_n/kernel_4/` | N 124160 × K 4096, m 1–128 | the same page |
| quant 128 | `group_quant_fp8_hip_and_gemm_epilogue_triton/kernel_1/kernel.hip` | bf16 → e4m3 per 128 values, fp32 scales stored group-major; hidden 7168 and 16384, 448–16384 tokens | [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) |
| quant 32 | `group_quant_fp8_hip_and_gemm_epilogue_triton/kernel_2/kernel.hip` | bf16 → e4m3 per 32 values, an e8m0 exponent byte; hidden 7168, 1792–16384 tokens | the same page |
| logits | `fp8_paged_mqa_logits_32_heads/kernel_2/kernel.hip` | fp8 paged MQA logits, 32 heads, page 64; batch 2–30 | [cases/fp8_paged_mqa_logits_32_heads](../cases/fp8_paged_mqa_logits_32_heads.md) |
| verify 5 | `kda_chain_verify_hip/kernel_1/kernel.hip` | Kimi Delta Attention's chain verify with ring writes, 12 heads; 5 tokens a request, 6–20 requests | [cases/kda_chain_verify_hip](../cases/kda_chain_verify_hip.md) |
| verify 8 | `kda_chain_verify_hip/kernel_2/kernel.hip` | the same device kernel behind an entry that takes strided rows; 8 tokens a request, 1–48 requests | the same page |
| top-k | `topk_page_slots_radix_select/kernel_2/kernel.hip` | top-2048 of 310,080 fp32 scores as page-table slots; 1–48 rows | [cases/topk_page_slots_radix_select](../cases/topk_page_slots_radix_select.md) |
| mHC | `mhc_fused_post_pre/kernel_3/kernel.hip` | mHC fused post + pre with a norm weight, hidden 7168; 1, 2, 4, 7, 8, 16 tokens | [cases/mhc_fused_post_pre](../cases/mhc_fused_post_pre.md) |

## 1. Entry and build

The four GEMMs keep the device kernel in `gemm_stream.h` (one text in `kernel_1/`, `kernel_3/`, `kernel_4/`;
`kernel_2/`'s differs in the K-split fold, §5) and N, K, the m limit and the tile table in `kernel.hip`. Every
`kernel.hip` ends with a macro expanding `TORCH_EXTENSION_NAME` before `TORCH_LIBRARY`, then
`m.def("run(…) -> ()", &run)`; `run` writes the tensors its schema marks `!`. All eleven take
`at::hip::getCurrentHIPStream()`; no `run` synchronizes or reads a result back.

| Kernel | Schema of `run` | `TORCH_CHECK`ed | Not checked | Device guard, launch | Allocated per call |
|---|---|---|---|---|---|
| GEMM (all four) | `(Tensor a, Tensor b, bool trans_b, Tensor? bias, ScalarType? out_dtype, Tensor(a!) out)` | `trans_b`, no bias, bf16 out, shapes against N and K, bf16, contiguity, one device, m ≤ 256 (128 at K 4096); m 0 returns | — | none; stream's device checked against `a`'s; `gemm_kernel<C><<<dim3(C::G), dim3(C::T), 0, stream>>>` | with K split, one uninitialized `at::empty` int64: flag words then fp32 planes |
| quant 128, quant 32 | `(Tensor x, Tensor(a!) quantized, Tensor(b!) scales)` | nothing | everything: flat `data_ptr()` indexing, so a non-contiguous tensor is read as contiguous and a hidden size not a multiple of the group is not rejected | none | nothing |
| logits | `(q, kv_cache, weights, context_lens, block_tables, Tensor(a!) logits, int page_size, bool preshuffled)` | page 64, preshuffled keys, one 32-head query a row, contiguity | dtypes and devices; a page id's range (a page loads from the pool's base + page id · 8448) | `OptionalHIPGuardMasqueradingAsCUDA`; `hipLaunchKernelGGL` with one `Params` by value; `C10_HIP_CHECK(hipGetLastError())` | nothing; reads `multiProcessorCount` |
| verify 5, verify 8 | 16 tensors, `float scale`, three `float?` gates; six `Tensor(a!)`; verify 8 adds an unread `str storage` | dtype and device of each (`check_tensor`), shapes, unit inner strides, 16-byte-aligned channel octets, ring sizes, contiguous output, gate arguments, int32 range, 2–8 tokens (`launch_steps`) | the index vectors' upper bound | guard; `<<<grid, dim3(256), 0, stream>>>` with a params struct; `C10_HIP_CHECK` | nothing; verify 8 copies unaligned convolution rows dense |
| top-k | `(score, lengths, page_table_size_1, cu_seqlens_q, Tensor(a!) out_page_indices)` | output 2048 wide, contiguity | dtypes and devices; a length past the table's width "would read past the sequence's table row" | guard; `hipLaunchKernelGGL`; `C10_HIP_CHECK` on memset and launch | above 16,384 scores a row, one byte tensor, 165,120 bytes a row |
| mHC | 18 arguments: seven inputs, five floats, an int, `Tensor? norm_weight`, four `Tensor(a!)`–`Tensor(d!)` | nothing | everything: `norm_weight` dereferenced unconditionally; hidden 7168 a literal | none; `<<<…>>>` twice | two fp32 `at::empty`: (112, tokens, 32) partials, (112, tokens) sums of squares |

## 2. Launches

No launch asks for dynamic shared memory; LDS is declared `__shared__` (§3).

| Kernel | Launches a call | Grid | Threads | Grid chosen from | Attributes |
|---|---|---|---|---|---|
| GEMM (all four) | 1 | 1-D, `G / SK` tiles × `SK` K slices: 243, or 128 × 2 past m 64 (N 25256, 19360); 512, 486, 243 (N 62080); 486, 256 (N 124160) | 64 × 2 to 14 waves | an `if` chain on m picks one `Tile<…>` per m bucket (14 at N 19360 and 25256, 3 at K 4096); m is a kernel argument | `__launch_bounds__(C::T)`; `__restrict__` |
| quant 128 | 1 | ⌈rows / band rows⌉ × (groups / band columns), or ⌈rows × groups / 16⌉ flat (`launch`) | 256 or 64 | one of four traversals from rows, columns, groups | `__launch_bounds__(Threads)` |
| quant 32 | 1 | ⌈(elements / 16) / threads⌉ | 256 below 2²⁵ elements, 128 from there | element count | `__launch_bounds__(Threads)` |
| logits | 1 | 2-D (row groups of 1, or 6 when the batch is a multiple of 6; column blocks up to 2 × CUs / row groups): 510–512 blocks on 256 CUs | 512 | batch, table width, CU count per call | `__launch_bounds__(WAVES * 64)` |
| verify 5, verify 8 | 1 (verify 8 one more when it copies) | (4 / C) × requests × heads, C value columns a lane: 1 up to 5 requests, 2 up to 10, 4 above | 256 | tokens, C and gate kind are template arguments | `__launch_bounds__(256)` |
| top-k | 1 up to 16,384 scores a row (`row_kernel`); above, `hipMemsetAsync` (34,048 bytes a row) and 4 | rows; or (rows, split / 2) then (rows, split) ×3, split the row's share of 1024 workgroups, 21–85 slices, at most ⌈scores / 2048⌉ | 1024; 256 | score width picks the path, rows the split | `__launch_bounds__(THREADS)`, `(ROW_THREADS)` |
| mHC | 2 | (⌈T / 16⌉, 2, 112), then 16 T | 256, then 64 | token count; 112 slices, 14 chunks literal | `__launch_bounds__(256, 1)`, `(64, 1)` |

## 3. Inside a workgroup

| Kernel | LDS | Barriers | Work split | Wave-level constructs | Sums across lanes and waves |
|---|---|---|---|---|---|
| GEMM (all four) | one `char smem[C::LDS]` at 1024 B: `SB` stages of B then `SA` of `a`, asserted ≤ 160 KiB; GEMM 19360 adds two `__shared__ int` | `barrier_lds`: `s_waitcnt lgkmcnt(0)` + `s_barrier` in one asm, per K tile and around the fold; no `__syncthreads()` | first `W − WA` waves DMA B, last `WA` DMA `a`; `WM × WN` waves own `MS` × `NSW` 16-row blocks | `readfirstlane` on wave id, descriptor words, `m0`, K offset; `sched_barrier(0)` between a stage's LDS reads and MFMAs | none; K slices add through global memory (§5) |
| quant 128 | none | none | four lanes a 128-value group | asm `v_maximum3_f32` with abs operands; `__shfl_xor(x, 1)`, `(x, 2)` | amax by `fmaxf` over the shuffles |
| quant 32 | none | none | two lanes a 32-value group, flat walk | `__builtin_amdgcn_mov_dpp(x, 0xB1, 0xF, 0xF, true)` (neighbour swap); `__builtin_elementwise_max` on 16-bit patterns | the pair's integer max |
| logits | `s_q[6][32 × 144]` bytes, `s_w[6][32]` fp32 | `__syncthreads_or` (blocks past every context return), one `__syncthreads()` | wave w takes page columns w, w + waves, …; lane 8k + r holds row r's k-th page; two heads over 32 of 128 dims a lane | `__ballot`, `__builtin_ctzll`, `readlane` walk live entries; `sched_barrier(0)` on the short path; `#pragma unroll 1` | head sum by two `permlane32_swap` and one `permlane16_swap` (`page_logits`) |
| verify 5, verify 8 | nine `__shared__` fp32 arrays, 16,280 B at 5 tokens, 26,912 B at 8 (case page's estimate) | four: `s_waitcnt lgkmcnt(0)` then `s_barrier()`, as "`__syncthreads()` would also wait for the ring and window stores" | phase 1: 16 DPP rows of 16 lanes, a token each; phase 2: a lane 16 key rows of its C columns | `update_dpp(0, x, ctrl, 0xf, 0xf, false)`, ctrl 0xb1, 0x4e, 0x141, 0x140 (`dpp_add`, `group_sum`) | DPP butterflies over 16 and 8 lanes, then 8 partials from LDS; no atomic |
| top-k | histograms: 4096 bins + scan scratch; scatter: 2048 winners, 1024 ties, 256 bins; `row_kernel`: about 144 KiB (case page's estimate) | `__syncthreads()` only | 32 scores a thread a trip (8 in `row_kernel`); 16 bins a thread (4) | LDS `atomicAdd`; `wave_slot`: `__ballot`, `__popcll`, one `atomicAdd`, `__shfl`; `above_of`: six `__shfl_down` | wave scan, then one LDS word a wave; the straddling thread publishes the threshold (`threshold`) |
| mHC, first launch | `s_acc[3][64][4]`, `s_aux[4][16][8]` fp32 | one `__syncthreads()` | four waves of 16 rows × 16 hidden; waves 1–3 leave MFMA sums in LDS for wave 0 | `readfirstlane`; `sched_barrier(0)` after loads and after `next_residual` stores | `permlane16_swap` / `permlane32_swap` under `#if defined(__gfx950__)`, else `__shfl_xor` (`mhc_sum_xor16_32`), then LDS |
| mHC, second launch | none | none | one wave a workgroup, role from block index | `mhc_wave_sum_all`: `update_dpp` 0xb1, 0x4e, 0x141, 0x140, 0x142 (row mask 0xa), 0x143 (0xc), `readlane(x, 63)`; `ballot_w64`; `ds_bpermute` | the 112 slice partials, then a whole-wave sum |

## 4. Memory access

| Kernel | Global loads | Global stores | Order, waits and pins |
|---|---|---|---|
| GEMM (all four) | B and `a` straight to LDS: asm `s_mov_b32 m0`, `s_nop 0`, `buffer_load_dwordx4 … offen lds`, 16 B a lane, B with `nt` (`dma16`); descriptor from `make_rsrc`; rows past the data reload the last row | `out`: 8 bytes a lane; K-slice partials 16-byte stores, read back after `buffer_inv sc0` (GEMM 25256) or by `__builtin_nontemporal_load` (GEMM 19360) | a DMA is "counted by vmcnt only, so the compiler never waits on it": the kernel waits itself (`wait_vm`, `wait_stages`); an assert keeps DMAs in flight under 64; N a multiple of 8 asserted |
| quant 128 | two 32-byte loads a lane | 16-byte codes; 4-byte scale by lane 0 of a group | in a band one contiguous 64 values a load |
| quant 32 | one 32-byte load a thread | 16-byte codes; 1-byte exponent by the even lane | — |
| logits | eight 16-byte key loads and one fp32 scale a lane a page (`load_page`) | one fp32 a lane per (row, page), −inf past the context | first page id and query loads pinned by an empty `asm volatile` with `"v"` operands; `sched_barrier(0)` before the first MFMA on the short path, else the next page loads into a second register set |
| verify 5, verify 8 | `load_as<T>`: 16-, 8-, 4-, 2-byte loads | `store_as<T>`: 16-byte window and ring rows, 8-byte gate pairs, 2-byte values | every global load before the first global store: an empty `asm volatile("" ::: "memory")`, and `"+v"` on each state register, "because the one memory counter also counts stores" |
| top-k | scalar fp32, 32 a thread a trip; 16-byte bin loads; a gather `table[position]` | scalar int32 slots; 8-byte (key, position) candidates | — |
| mHC | 4 bf16 / 4 fp32 vectors a lane (first launch), 8 bf16 / 4 fp32 (second) | the same widths; scalar fp32 mixes | loads, `sched_barrier(0)`, combine, `next_residual` stores, `sched_barrier(0)`, MFMAs; second launch: empty asm with `"s"` operands on five unused arguments |

None of the eleven stores with cache bits, prefetches or warms a buffer; DMA into LDS and non-temporal forms are
the GEMMs' alone. System-scope store bits on an MXFP8 quantization in HIP:
[cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md)
§ Counter-signals.

## 5. Across workgroups

| Kernel | What workgroups share | Atomics and tags | Waits |
|---|---|---|---|
| GEMM 25256 (same header in 62080 and 124160, which do not split K) | the call's scratch: a 64-bit flag a workgroup and fp32 planes; a tile's two slices are workgroups 8 apart, one XCD under round-robin | `__hip_atomic_store` / `__hip_atomic_load`, `__ATOMIC_RELAXED`, `__HIP_MEMORY_SCOPE_AGENT`; the value is a launch tag: dispatch id (`llvm.amdgcn.dispatch.id` via `__asm`) times an odd constant plus `__builtin_amdgcn_queue_ptr()` | store partials, `vmcnt(0)`, store tag; one thread polls the partner's flag with no bound. With fewer free CUs than workgroups the partner may not be running and the wave spins (not run) |
| GEMM 19360 | the same planes; per tile a "started" and a "partials out" word a slice, in 128 B of their own | the same | a partner that has not started is not waited for: the slice publishes its partials, stores `tag ^ 1` and exits, and the partner finalizes; a started partner is polled |
| quant 128, quant 32, logits, verify 5, verify 8 | nothing | none | none |
| top-k | the row record (two 4096-bin histograms, one of 256, four counters) zeroed by the memset, and the candidates | global `atomicAdd`: bins, output and candidate ranges (`scatter_kernel`), one slot atomic a wave in the refine; no tag | none: each launch reads what the one before left; winners land by atomics, so a full row's order varies |
| mHC | two scratch tensors and `next_residual` | none | none; the second launch compares each slice's stored sum of squares bit for bit with its Gram diagonal and, on a mismatch, takes it from `next_residual` (`gram_ok`) |

No kernel keeps state between calls: every scratch is an `at::empty` of the call. A GEMM flag "counts only when it
equals this launch's tag", and a leftover word equal to the tag "would be read as an arrival; no test here forces
that" ([cases/bf16_hip_weight_stream_wide_n](../cases/bf16_hip_weight_stream_wide_n.md) § Counter-signals).

## 6. Arithmetic

| Kernel | MFMA | Conversions and rounding | Reciprocal, rsqrt, exp | FMA |
|---|---|---|---|---|
| GEMM (all four) | `__builtin_amdgcn_mfma_f32_16x16x32_bf16(b, a, acc, 0, 0, 0)`, B first: the product is transposed, a lane ends with four adjacent columns of one row | fp32 → bf16 in integer arithmetic, nearest even (`pack_bf16x2`); K-slice partials added in slice order | — | — |
| quant 128 | none | bf16 → fp32 by shifts and masks; `__builtin_amdgcn_cvt_pk_fp8_f32` | `__builtin_amdgcn_rcpf(scale)` + one Newton step "where the op's reference divides"; agreement at every scale not checked | `__builtin_fmaf` in the Newton step |
| quant 32 | none | amax on bf16 bit patterns, signs cleared (not for NaN inputs); scale exponent from the product's bits, +1 for a non-zero mantissa; `cvt_pk_fp8_f32` | `1.0f / scale`, exact for a power of two | — |
| logits | `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, zero, 0, 0, 0, 127, 0, 127)`, "unit block scales"; eight issued before a result is read | relu by `__builtin_fmaxf`; the key's scale multiplies after relu and the head sum, equal to the reference only for non-negative scales | — | `__builtin_elementwise_fma` on fp32 pairs |
| verify 5, verify 8 | none | bf16 ↔ fp32 in integer arithmetic, nearest even, "inputs are finite" (`f32_to_bf16`) | `1.0f / sqrtf(ss + 1e-6f)`, rescaled by 2⁻¹⁰⁰ on overflow; sigmoid and SiLU as `1.0f + __expf(-x)` divisions; `expf`, `logf`, `log1pf` for an infinite exp(`a_log`) | `__builtin_elementwise_fma` on fp32 pairs with the state |
| top-k | none | fp32 → order-preserving 32-bit key (`key_of`) | — | — |
| mHC | `__builtin_amdgcn_mfma_f32_16x16x4f32(f, x, acc, 0, 0, 0)` on fp32 values before bf16 rounding | `__bf16` casts, "a round-to-nearest cast on ROCm clang >= 20"; off-diagonal Gram sums packed as int16 pairs (`mhc_gram_pack2`: `rintf`, ±32767) | `rcpf` unrefined in sigmoids and Sinkhorn; `rsqrtf`; `__expf`; `fmaxf` clamp before rsqrt | none written |

The build is `-O3` without fast math (`SKILL.md` § Build and timing); no source sets an fp pragma, fast-math
attribute or denormal mode. A HIP kernel that does, to match a fast-math baseline bit for bit: `memory_bound.md` §3.

## 7. What the case pages say of these kernels' sizes

Speedups are the baseline's time over the kernel's, as stored with each kernel: one run per kernel, ruler settings
not stored (timer floor: `SKILL.md` § Build and timing).

| Kernel | Stored sizes, baseline | Under or near the baseline | The same op in FlyDSL or Triton on the page |
|---|---|---|---|
| GEMM 25256 | 87 sizes, m 6–256; aiter's tuned bf16 GEMM | under 1.05 at seven: five at m 140–154 (lowest 0.995), where each 16-row tile adds time, two at m 216, 217; no stored value at m 1–5 and 97–132 *(field, E1)* | none |
| GEMM 19360 | 6 sizes, m 72–192 | none under 1.05 (lowest 1.172) *(field, E1)* | a FlyDSL column strip at the same N and K, m 1–180 (1.11–1.463); "were not timed side by side" *(field, E1)* |
| GEMM 62080 | 20 sizes, m 1–128 | 1.006 and 1.004 at m 88 and 96, against 1.182–1.22 at m 104–128 on the same tile: "the ratio falls with the baseline's time at those m, not with the kernel's (read from the stored values and the source; not timed)" *(field, E1)* | none |
| GEMM 124160 | 22 sizes, m 1–128 | 1.08 and 1.069 at m 88 and 96, 1.351–1.367 at m 104–128 *(field, E1)* | none |
| quant 128 | hidden 7168 and 16384; aiter's `per_group_quant_hip` | lowest 1.051 at 448 tokens of hidden 7168, 4.87 µs, near a timer's floor *(field, E2)* | none |
| quant 32 | hidden 7168, 1792–16384 tokens; aiter's `per_1x32_mx_quant_hip` | lowest 1.058 *(field, E2)* | the page's Triton grouped GEMM epilogue, another op; not compared |
| logits | 10 sizes, batch 2–30; aiter's `deepgemm_fp8_paged_mqa_logits` | under 1.0 at batch 2, 4, 8 (0.948–0.962); 1.079–1.295 at the other seven *(field, E3)* | FlyDSL at batch 24–192 (1.501–4.637): "separate runs, … not timed at one batch on one ruler" *(field, E3)* |
| verify 5 | 15 sizes, 6–20 requests; a copy of SGLang's HIP kernel | 1.128–1.393 *(field, E4)* | FlyDSL is vLLM's form of the window, against Triton: another form, "nothing timed for this page" *(field, E4)* |
| verify 8 | 23 sizes, 1–48 requests; SGLang 0.5.23's two launches | 1.642–3.526; "the two sets of speedups do not compare" *(field, E4)* | as verify 5 |
| top-k | 15 sizes, 1–48 sequences; SGLang `fast_topk_transform_fused` | five under 1.05, none under 1; 31.4 µs at 1 sequence, a memset and four launches *(field, E5)* | FlyDSL for another form of the op (1.847); "Not timed: either kernel against the other" *(field, E5)* |
| mHC | T 1–16; aiter's `mhc_fused_post_pre` | 1.243–1.258 *(field, E6)* | FlyDSL stores 1.264–1.521 at T 1–16, one run per kernel, not run together *(field, E6)* |

## 8. Starting a HIP kernel from these

| Construct | File under `cases/sources/`, function or symbol | Case page section |
|---|---|---|
| An entry that checks dtype, device, shape and strides of every tensor | `kda_chain_verify_hip/kernel_1/kernel.hip`, `run`, `check_tensor` | [cases/kda_chain_verify_hip](../cases/kda_chain_verify_hip.md) § Mechanism (what is taken from the call) |
| An entry that views strided rows and copies only when they are not 16-byte aligned | `kda_chain_verify_hip/kernel_2/kernel.hip`, `run` | the same page, §6 |
| One device kernel instantiated per size bucket from template arguments, the tile's limits as `static_assert`s | `bf16_hip_weight_stream_wide_n/kernel_1/gemm_stream.h`, `Cfg`; `kernel_1/kernel.hip`, `run` | [cases/bf16_hip_weight_stream_wide_n](../cases/bf16_hip_weight_stream_wide_n.md) §1 |
| LDS rings filled by DMA from different waves, with the kernel's own `vmcnt` waits | `bf16_hip_weight_stream_wide_n/kernel_1/gemm_stream.h`, `dma16`, `wait_stages`, `gemm_kernel` | the same page, §2 |
| A split-K fold between two workgroups by launch tags, waiting for the partner | `bf16_hip_weight_stream_wide_n/kernel_1/gemm_stream.h`, `gemm_kernel` | the same page, §3 |
| The same fold without a wait for a partner that has not started | `bf16_hip_weight_stream_wide_n/kernel_2/gemm_stream.h`, `gemm_kernel` | the same page, §4 |
| A barrier that waits on LDS only; loads before stores, registers pinned by empty asm | `kda_chain_verify_hip/kernel_1/kernel.hip`, `hl_kda_verify_kernel` | [cases/kda_chain_verify_hip](../cases/kda_chain_verify_hip.md) §2 |
| DPP butterfly sums over 4, 8 or 16 lanes | `kda_chain_verify_hip/kernel_1/kernel.hip`, `dpp_add`, `group_sum` | the same page, §5 |
| A sum over a whole wave by DPP, read from the last lane | `mhc_fused_post_pre/kernel_3/kernel.hip`, `mhc_wave_sum_all` | [cases/mhc_fused_post_pre](../cases/mhc_fused_post_pre.md) § Mechanism (Hidden 7168, HIP) |
| A maximum over a few lanes by `__shfl_xor`, `v_maximum3_f32` in inline asm, a refined hardware reciprocal | `group_quant_fp8_hip_and_gemm_epilogue_triton/kernel_1/kernel.hip`, `quantize_groups` | [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) §1 |
| A swap of neighbouring lanes by `mov_dpp`; an amax on bf16 bit patterns | `group_quant_fp8_hip_and_gemm_epilogue_triton/kernel_2/kernel.hip`, `quantize` | the same page, §3 |
| A ballot and `readlane` walk of live entries; a page kept in registers for the rows that name it | `fp8_paged_mqa_logits_32_heads/kernel_2/kernel.hip`, `logits_kernel` | [cases/fp8_paged_mqa_logits_32_heads](../cases/fp8_paged_mqa_logits_32_heads.md) §4 |
| The scaled fp8 MFMA, and a head sum by permlane swaps | `fp8_paged_mqa_logits_32_heads/kernel_2/kernel.hip`, `mfma`, `page_mfmas`, `page_logits` | the same page, § Mechanism |
| The fp32 MFMA on values not yet rounded; two launches joined by a per-call scratch | `mhc_fused_post_pre/kernel_3/kernel.hip`, `mhc_fused_post_pre_small_kernel`, `run` | [cases/mhc_fused_post_pre](../cases/mhc_fused_post_pre.md) § Mechanism (Hidden 7168, HIP) |
| An output slot per selected lane with one atomic a wave | `topk_page_slots_radix_select/kernel_2/kernel.hip`, `wave_slot` | [cases/topk_page_slots_radix_select](../cases/topk_page_slots_radix_select.md) §3 |
| An LDS histogram by atomics and its threshold by a shuffle scan | `topk_page_slots_radix_select/kernel_2/kernel.hip`, `hist0_kernel`, `above_of`, `threshold` | the same page, §4 |
| A memset and several launches on one stream over a per-call record; a 2-D grid from the row count | `topk_page_slots_radix_select/kernel_2/kernel.hip`, `run` | the same page, §5 |

## Evidence

- E1 [2026-12, gfx950 (MI355X), HIP 7.15 or later and FlyDSL 0.4.0 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 5 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/bf16_hip_weight_stream_wide_n.md`, its E1 and § Result; baseline aiter's tuned bf16 GEMM; HIP N 25256 × K 8192: 0.995–1.362 over 87 sizes, 1.044, 1.045, 0.995, 1.013, 1.02 at m 140, 144, 147, 152, 154 and 1.033, 1.042 at m 216, 217, none at m 1–5 and 97–132; HIP N 19360 × K 6144: 1.422, 1.456, 1.206, 1.172, 1.218, 1.194 at m 72, 96, 108, 120, 180, 192, kernel 43.8, 47.2, 47.4, 48.7, 58.2 µs at m 72, 96, 108, 120, 180; FlyDSL N 19360 × K 6144: 1.11–1.463 over 34 sizes, kernel 43.9, 46.6, 49.1, 50.8, 61.9 µs at the same five m; HIP N 62080 × K 4096: 1.006 and 1.004 at m 88 and 96, 1.182–1.22 at m 104–128; HIP N 124160 × K 4096: 1.08 and 1.069 at m 88 and 96, 1.351–1.367 at m 104–128; 169 stored sizes, 9 below 1.05, 1 below 1
- E2 [2026-12, gfx950 (MI355X), HIP 7.15 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md`, its E1 and E2; per 128 values over aiter's `per_group_quant_hip`, tokens: speedup (µs): hidden 7168: 448: 1.051 (4.87); hidden 16384: 448: 1.082 (5.44); 1608: 1.09 (14.8); 2048: 1.099 (17.6); per 32 values over aiter's `per_1x32_mx_quant_hip`, hidden 7168: 1792: 1.058 (8.15); 2752: 1.105 (10.9); 16384: 1.095 (51.2); no stored size of the two kernels under 1.05
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.4.0 or later and HIP 7.15 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/fp8_paged_mqa_logits_32_heads.md`, its E1; 32 heads, page 64, baseline aiter's `deepgemm_fp8_paged_mqa_logits`; HIP, batch: speedup (µs): 2: 0.949 (19.0); 4: 0.948 (32.4); 5: 1.214 (38.0); 6: 1.165 (46.8); 7: 1.233 (50.3); 8: 0.962 (55.7); 12: 1.295 (77.1); 16: 1.183 (100.0); 18: 1.079 (116.0); 30: 1.108 (181.0); FlyDSL: 1.501–4.637 at batch 24–192, 24: 1.501 (96.9)
- E4 [2026-12, gfx950 (MI355X), HIP 7.0 or later and FlyDSL 0.3.4 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the three kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/kda_chain_verify_hip.md`, its E1, E2 and E3; HIP, 5 tokens a request, over a copy of SGLang 0.5.24.dev809's HIP kernel for the op in ring mode, one launch: 1.128 at 6 requests, 1.222–1.393 at 7–20, 15 sizes, none below 1.05; HIP, 8 tokens a request, over SGLang 0.5.23's two launches: 1.642–3.526 over 23 sizes; FlyDSL, vLLM's window with every token's state written, over the Triton launch of vLLM's `fused_recurrent_kda`: 1.074–1.639 over 59 sizes
- E5 [2026-12, gfx950 (MI355X), HIP 7.15 or later and FlyDSL 0.3.2 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/topk_page_slots_radix_select.md`, its E1 and E2; HIP, top-2048 of 310080 scores a row, over `fast_topk_transform_fused` of SGLang's `sgl_kernel`, sequences: speedup (µs): 1: 1.048 (31.4); 6: 1.044 (34.9); 7: 1.022 (37.2); 12: 1.039 (40.8); 16: 1.004 (44.5); 15 sizes, five under 1.05, none under 1; FlyDSL, top-512 of 262208 scores a row, 256 rows, over SGLang's `topk_transform_paged_v2`: 1.847
- E6 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later and HIP 7.15 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] copied from `../cases/mhc_fused_post_pre.md`, its E4; hidden 7168 with a norm weight, baseline aiter's `mhc_fused_post_pre`; T: speedup (µs), HIP: 1: 1.258 (8.87); 2: 1.256 (8.86); 4: 1.246 (8.94); 7: 1.256 (9.0); 8: 1.25 (9.05); 16: 1.243 (9.27); FlyDSL: 1: 1.521 (7.3); 2: 1.473 (7.54); 4: 1.371 (8.11); 8: 1.264 (8.95); 16: 1.294 (8.88)
