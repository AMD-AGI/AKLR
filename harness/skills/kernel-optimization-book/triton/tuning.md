---
title: "Tuning a Triton or Gluon kernel size by size on gfx950"
kind: method
ops: [gemm, moe, attention, gdn]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/bf16_triton_small_m.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/dsa_sparse_mla_many_tokens_gluon.md
  - cases/dsa_sparse_mla_speculative_steps.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/gated_attention_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/mhc_boundary_partials_triton_hidden5120.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_one_query_gluon_12_heads.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Tuning a Triton or Gluon kernel size by size

How to make a correct Triton or Gluon kernel faster at each size it is written for on gfx950 (MI355X): what the
ruler's number means and how far it moves alone, how to A/B one change, which knobs moved the ratio on existing
kernels, and how they set their configuration per size. A "size" is one value of each variable dimension of the op;
"the library" is the 154 Triton and Gluon kernels measured ([kernels/kernel_library.md](kernels/kernel_library.md)
§1); MoE labels (DS256, DS512, MM256-FP8, MM64-FP8, MM256-FP4, MM64-FP4) are those of [moe.md](moe.md) §1. Reading
the compiled kernel: `debugging.md`; loads, LDS and pipelines: `gluon/memory.md`.

## Route here when

- A kernel is correct at its sizes and you want it faster there.
- You must decide whether a change helped, or whether a gap between two stored speedups means anything.
- You are choosing a split count, a prefetch depth, a grid, `num_warps`, `waves_per_eu`, a launch option or a cache
  hint, or copying one from an existing kernel.
- Elsewhere: writing the kernel (`authoring.md`), the closest existing kernel (`kernels/kernel_library.md`), what
  the op allows numerically (`numerics.md`).

## 1. The ruler: what a stored speedup is and how far it moves

"The ruler" is the one measurement behind every speedup of these Triton and Gluon pages, defined here only. It gives
one speedup per size: a rounded one-sided lower bound on the geometric mean of paired-round time ratios against the
op's baseline (a size with no timed baseline gets 1.0). Every call is replayed in a CUDA graph behind a 1 GiB read
flush *(field, E34)*, so weights and activations come from HBM in every call. A call's time is the sum of its
kernels' device durations, flush excluded (rocprofiler-sdk or, here, Kineto); that per-call time alone, outside the
paired rounds, is "the ruler's timer" (4–10% above the same kernels replayed without the flush *(field, E35)*).
One warm-up round, then rounds each timing one kernel call and one baseline call and recording log(baseline /
kernel); after 16 rounds it stops if the bounds lie on one side of every threshold, else runs 32. The speedup is the
one-sided Student-t lower bound of the mean log ratio, exponentiated, at α = 0.05 split over the two looks, stored to
3 decimals. A run also checks the outputs against the op's accuracy requirement at every size
([authoring.md](authoring.md) §11). A "stored" speedup is the one a reference run recorded (the ruler on a second
MI355X over all the library's kernels). "The bar": these runs counted a size as won from 1.03 (after 2026-11-12 from
1.05).

- **A bound, not a mean:** at 16 rounds and exp(mean) = 1.45, a log-ratio SD of 0.01 gives 1.442, of 0.05 1.412.
- **Compare speedup at the same size.** One compiled kernel stored 1.116, 1.129 and 1.292 at m = 2, 4 and 8
  *(field, E1)* (m a runtime argument, S6): the stored values do not say which side moved. Compare at one size and
  report both times.
- **Equal sizes are not equal workloads:** one GDN source stored 1.444 and 1.370 on two 16384-token inputs split
  differently *(field, E37)*. Compare on one input distribution.
- **The trivial-launch slope under the ruler was about 4 µs** (Kineto) *(field, E35)*; the kernel tracer since it
  signals only the timed kernels reads a one-workgroup empty kernel at about 2.2 µs, more for a larger grid
  ([../pitfalls/profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md) E9, E10). A call's empirical budget (an
  estimate, not a proven bound) is its launch count times the floor of the timer that judges it, the baseline's
  likewise, so where both sit on it launch counts set the ratio (one size tested): a GDN decode against a five-launch
  baseline stored 2.47 against 5/2 on the ruler *(field, E36)*. Read both sides' times, not only their ratio.

How far the number moves with no change to the kernel:

| Repeated | Spread |
|---|---|
| One kernel timed 3 times in a row on one idle MI355X | 0.9–2.8% *(field, E2)* |
| The 4 runs of one arm, kernel unchanged | 0.07% to 2.6% over 11 sessions, up to 8.3% in two repeats *(field, E3)* |
| The same sources at the same size in two reference runs | median 2.2%, p90 6.3% *(field, E4)* |
| One re-measurement of each of the 154 kernels against its stored value | 84 of the 106 that replace a whole SGLang function within ±3% *(field, E5)* |

- Compare a candidate only with A runs interleaved with it (§2); a few percent between stored speedups of different
  runs or kernels means nothing.
- **Leave a margin over the bar:** sizes near it stored values on both sides across nine runs; the fp8 GEMM's m ≤ 64
  sizes moved 4.0 to 11.8% between runs *(field, E4)*.
- **The baseline's build is part of the ruler.** An aiter-backed baseline moved 13.3% at one size between two aiter
  builds *(field, E46)*: install the aiter a ratio was measured against before comparing with it. With identical
  baseline times it cancels: B/A of the ratios matched A/B of the call times within 0.2% *(field, E3)*.
- **The yardstick:** a kernel per size against the faster of the kernel it would replace and the baseline; §2 step 3
  times both in the same rounds.
- **Another timer is not a substitute for the ruler.** Hot eager, flushed eager and graph replay without the flush
  missed the ruler's B/A by >1% on most of 7 pairs; the ruler's timer outside paired rounds came within 0.9% on 6,
  not on the m = 16 `PREFETCH` 5 → 3 pair *(field, E47)* ([debugging.md](debugging.md) §11). Settle 1–2% with the ruler itself (`gemm/small_m_gemm.md` §8)
  *(field, E40, E47)*.

## 2. How to A/B one change

1. **One size, one knob,** in the branch the size takes (kernels keep tables for other sizes, §14), with the
   constants the branch derives from it (scratch shapes, grid, flags).
2. **Make B a copy of A with the one change**, replacing text that occurs once, both copies runnable
   ([authoring.md](authoring.md) §3).
3. **If A is the kernel B would replace, time B against it in the same rounds:** A, B and the baseline each timed in
   every round in a seeded random order; the geometric mean of the paired A/B time ratios is B/A. Beating the baseline
   is not the A/B: `PREFETCH` 5 → 3 read B/A 0.881 while B passed against the baseline *(field, E6)*.
4. **Otherwise alternate A and B on one idle GPU**, A B A B …, 4 runs of the ruler each. Never two timings on one GPU
   at once (they read 0.80 and 1.04 against 1.42–1.47 alone *(field, E6)*). Give each arm its own `TRITON_CACHE_DIR`.
   Before reading a B/A near 1.00 confirm the change reached the binary: if it affects generated code, the arms'
   `.amdgcn` must differ, else record a same-binary control ([debugging.md](debugging.md) §3), and each cached `<kernel>.json` lists its options (`num_warps`, `waves_per_eu`,
   `llvm_fn_attrs`).
5. **Compare means:** per size, the geometric mean of the per-round ratios (not the lower bound, which drops under
   load *(field, E6)*) and the median call time ([debugging.md](debugging.md) §10). Report B/A of the ratios and A/B of
   the call times.
6. **Read it against the noise.** With 4 runs per arm an identical copy read up to 1.3% off *(field, E3)*; a 1.2%
   change separated all 4 B from all 4 A. Smaller effects need the paired ruler of step 3 (`group_m` 4 → 1: B/A
   0.981 ± 0.08%) *(field, E6)*; in-process paired rulers: [gemm.md](gemm.md) §11, `../gemm/measurement.md` §1–2.
7. **Read B's accuracy at every size**: a faster variant can be wrong (`numerics.md`; [authoring.md](authoring.md)
   §11).
8. **Clean up, then measure what you keep:** delete the copies; keep B replacing A (re-measure A's other sizes) or as a
   second kernel narrowed to its winning sizes; run the full ruler.

## 3. What moved the ratio: the grid's parallelism and the prefetch depth

Every change that lost roughly 9–37% of speedup removed loads in flight: fewer programs or fewer stages per program. The
kernel's own value in bold; call time is the sum of the call's kernels:

| Knob (size, kernel) | Values: programs × waves per program | B/A | Call µs, A → B |
|---|---|---|---|
| KV splits, gated attention decode (32 rows) | **16: 512 × 4** → 8: 256 × 4 | 0.63 | 44.18 → 69.77 *(field, E7)* |
| | **16** → 32: 1024 × 4 | 0.95 | 44.10 → 46.56 *(field, E7)* |
| Split-K of the router projection (256 tokens) | **4: 256 × 4** → 2: 128 × 4 | 0.75 | 9.91 → 13.29 *(field, E8)* |
| | **4** → 8: 512 × 4 | 0.97 | 9.97 → 10.25 *(field, E8)* |
| Router look-ahead (stages issued ahead), same size | **2** → 1, 256 × 4 | 0.89 | 10.01 → 11.28 *(field, E8)* |
| `PREFETCH`, async K groups in flight per wave, fp8 GEMM (N=3072, m=16) | **5** → 3, 192 × 1 | 0.87 | 4.23 → 4.85 *(field, E10)* |
| | **5** → 7 | 1.00 | 4.29 → 4.29 *(field, E10)* |
| Gate-up K split with its scratch, grid and activation launch, DS256 (2 tokens) | **4: 2306 × 1** → 2: 1154 × 1 | 1.00 (0.996; 0.983 in a repeat) | 19.20 → 19.28 *(field, E11)* |

In the gated-attention kernel the head tile follows the split count, so its rows measure two changes
([attention.md](attention.md) §7). The router reads split, tile and look-ahead from one `@gluon.constexpr_function`
([cases/moe_router_experts_gluon_dim4096](../cases/moe_router_experts_gluon_dim4096.md) §3) in kernel and launch
alike ([authoring.md](authoring.md) §5): `config: gl.constexpr = _shape_config(M)` in the kernel, `_shape_config(rows)`
on the host to size the grid.

- **Prefetch depth and split are size-specific.** At the table's sizes the kernel's own split was the fastest of
  three *(field, E7, E8, E9, E10, E12)*, but at m = 64 of the same GEMM depth 4 → 6 was not reliably faster
  *(field, E51, E53)*, and in a separate gated-attention comparison doubling the split ranged from +3.257% to −21.82%
  call time by row count *(field, E52)*. At each size try half and double of each split and the depth ±2.
- **Count the grid against the 256 CUs, but measure neighbours.** In the table the fastest tested grids were 256 to
  512 four-wave programs, not a general optimum *(field, E52)*: one workgroup per CU where two were best lost 37% (with
  the narrower head tile), one per two CUs
  where one was best lost 25% *(field, E7, E8)*. Thousands of one-wave programs moved less: halving 2306 cost
  0.4–2.7% *(field, E11, E54)*.
- **Merge a split in a fixed order.** Split output dimensions first: they need no partials. A K or key split writes
  partials and adds them in a fixed order, not with float atomics: 65 of the 154 kernels must give the same bytes
  every run ([numerics.md](numerics.md) §8).
- **Reduce in a launch the call already has** (routing, attention finish, activation launch): a separate reduce adds
  a launch (§1; [authoring.md](authoring.md) §7) *(field, E35)*. Where a separate reduce is used, race the split
  counts: split 6 beat 1, 2, 3, 8 and 12 at one shape in one cold-cache run *(field, E49)* ([gemm/small_m_gemm.md](gemm/small_m_gemm.md)
  §6).
- **Starting point at small token or row counts** (not an optimum): 256 or 512 four-wave programs, then neighbours
  and depth; router look-ahead 2 → 4 saved 3% at 256 tokens (one run) *(field, E48)*, fp8 GEMM m = 16 `PREFETCH` 3
  lost 9.5–13% of speedup *(field, E9, E10)*.
- **At a size of several dispatch rounds** (M ≥ 1024) these knobs moved little: tile order 1.2–2.1% (fp8 GEMM
  m = 4096), removing `waves_per_eu` 0.0–0.15% (MM256-FP4 gate-up, 8192 tokens) *(field, E3, E25)*. Tile by M: [gemm.md](gemm.md) §3, §7, [moe.md](moe.md) §2,
  [gluon/mfma.md](gluon/mfma.md) §4; occupancy: §8.

## 4. Why (inferred): bytes in flight set a small memory-bound kernel's bandwidth

On a 1 GiB Gluon stream (`buffer_load`, `.cg`, 16 B per lane) the bandwidth followed the bytes in flight (programs ×
waves × independent loads per lane × 1 KiB per wave-load), not the program count *(field, E12)*
([gluon/memory.md](gluon/memory.md) §7), except one-wave programs with 8 loads, 12–23% slower at 2 and 4 MiB *(field, E55)*. Up to
2 MiB in flight the rate grows nearly in proportion (1.16–1.17 TB/s at 0.5, 3.87–3.88 at 2), a loaded latency of about
0.45–0.55 µs (estimated); 7.1–7.2 TB/s at the top. More loads per wave cost registers: `U` = 1, 2, 4, 8 loads per lane
compile to that many `buffer_load_dwordx4 … sc0 nt` and 22, 38, 70, 140 VGPRs:

```python
@gluon.jit
def stream_sum(x_ptr, out_ptr, n_per_prog, U: gl.constexpr, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [1, 4], [1, 0])
    rows = gl.arange(0, U, layout=gl.SliceLayout(1, layout))
    cols = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, layout))
    offs = rows[:, None] * BLOCK + cols[None, :]
    base = gl.program_id(0) * n_per_prog
    acc = gl.zeros([U, BLOCK], gl.float32, layout)
    for i in range(0, n_per_prog, U * BLOCK):
        acc += gl.amd.cdna4.buffer_load(x_ptr, base + i + offs, cache=".cg").to(gl.float32)
    gl.store(out_ptr + gl.program_id(0), gl.sum(gl.sum(acc, axis=1), axis=0))
```

Launch with `num_warps=4` and `BLOCK=2048` (8 elements × 64 lanes × 4 warps); `n_per_prog` a multiple of `U * BLOCK`
and of 16, which the JIT specializes (without it, 8 `buffer_load_ushort` per row).

Inferred, not isolated: §3's losing variants removed bytes in flight (counted for the router only), but doubling the router's split raised them and
lost 2–4% *(field, E12)*. The m = 16 GEMM holds about 0.8–1.6, 2.4–3.1 or 3.9–4.7 MB in flight at `PREFETCH` 3, 5 or 7
(estimated; [gemm.md](gemm.md) §5): 3 sits on the rising part of the curve. Budget bytes in flight this way only for
grids of a multi-wave program per CU or more: smaller grids were over-predicted 1.3–2.1× *(field, E41)*.

## 5. What did not move the ratio, on the sizes measured

One change on one size, 4 runs per arm: not equivalence proofs. The m = 16 GEMM, the 2-token GDN decode and the
8-token router sat near the ruler's launch floor of about 4 µs (§1; the kernel tracer since it signals only the timed
kernels no longer holds such sizes there): "no loss", not "no effect"; re-test above the floor before dropping a knob.

| Change | Size (kernel) | B/A | Call µs, A → B |
|---|---|---|---|
| `waves_per_eu` 3 → unset on the one-wave GEMM kernel | fp8 GEMM N=3072 m=16 | 1.00 | 4.25 → 4.26 *(field, E13)* |
| `waves_per_eu` 2 → unset on the 8-wave attention split kernel | DSA, 24 tokens | 1.01 | 18.89 → 18.71 *(field, E13)* |
| `waves_per_eu` 3 → unset on the gate-up | MM256-FP4, 8192 tokens | 1.00 | 510.9 → 511.8 *(field, E13)* |
| `amdgpu-sched-strategy` removed from both launches | Qwen2 router, 256 tokens | 1.00 (0.997 in a second run) | 9.91 → 9.94 *(field, E14)* |
| `.cs` removed from the recurrent state's `buffer_load` / `buffer_store` | Qwen3.5 GDN decode, 2 tokens | 1.00 | 8.75 → 8.79 *(field, E15)* |
| that state's `buffer_load` / `buffer_store` → `gl.load` / `gl.store`, `.cs` kept | same | 1.00 | 8.83 → 8.81 *(field, E15)* |
| hidden states and weight loaded with `gl.load` and converted through LDS, instead of async copies to LDS | Qwen2 router, 8 tokens | 0.99 (1.00 in a second run) | 8.45 → 8.45 *(field, E16)* |
| `BANK_XOR` off → on (XOR-swizzled LDS addresses) | fp8 GEMM N=3072 m=16 | 1.00 (0.995) | 4.25 → 4.26 *(field, E17)* |
| program-id → N-tile permutation removed (one program per tile) | fp8 GEMM N=7168 m=64 | 1.00 | 6.26 → 6.26 *(field, E17)* |

Plus the numerics switches (§9). An LDS-bound loop did read a row-major tile at 0.57–0.59 of the XOR-swizzled rate
*(field, E39)* (`gluon/layouts.md` §5); async copies streamed at 0.96–1.01× register loads with 16–32 waves per CU *(field, E22)*
(`gluon/memory.md` §8).

**Coupled constants.** Splits 8 → 4 alone in the DSA 24-token kernel failed to build (its 64-head tile path exists
only for 8 splits; [attention.md](attention.md) §4); the MM256-FP4 1-token gate launch's fold factor 4 → 1 alone
crashed the compiler (SIGSEGV in `make_amdgcn`; [moe.md](moe.md) §7, [debugging.md](debugging.md) §6) *(field, E19)*.
Change a knob with the constants coupled to it.

## 6. Grid size and occupancy

gfx950 has 256 CUs (8 XCDs of 32) *(field, E24)*; a dispatch round is the workgroups the CUs hold at once, set by
registers and LDS (`../gemm/grid_pricing.md` §1, §4; symptoms: `../patterns/low_cu_utilization.md`). Grids per size:

| Kernel | Sizes | How the grid is formed | Programs × waves |
|---|---|---|---|
| Qwen2 router projection | 8 to 256 tokens | split-K × expert tiles × token tiles held at 256: split 8 at 8 to 64 tokens, 4 at 128 to 256 | 256 × 1 at 8 and 16 tokens, 256 × 4 at 64 to 256 |
| Qwen3.5 gated attention partials | 1 to 256 rows | (row, head, split) at 1 to 2 rows; (row, split) from 4 rows; rows × splits = 512 from 16 rows | 256 and 512 at 1 and 2 rows; 128 at 4; 256 at 8; 512 × 4 from 16 rows |
| DSA split, 64 heads | 8 to 32 tokens | tokens × head groups × splits; 144 to 160 KiB of LDS, one workgroup per CU (`../hardware/gfx950/memory_and_sync.md`) | 256 × 4 at 8 tokens; 192 to 256 × 8 at 12 to 32 *(field, E20)* |
| Qwen3.5 GDN decode recurrence | 1 to 256 rows | value-row tiles per head at 1 to 4 rows, one program per (token, head) from 8 rows | 256 at 1, 2, 4, 16 rows; 128 at 8; 512 at 32; 1024 to 4096 × 16 at 64 to 256 |
| Qwen3.5 GDN prefill with 16 value heads (5 kernels), sequential phase | one to 8 sequences | value block chosen so sequences × 16 heads × 128 / BV reaches 256 at the larger of the kernel's sequence counts | 256 at the several-sequence sizes except 160 at five sequences and 192 at three; 128 at one sequence |
| fp8 block-scaled GEMM | m = 1 to 64 | one narrow N tile per program | 768 × 1 (m ≤ 4), 192 × 2 (8), 192 / 384 / 768 × 1 (16 / 32 / 64); N=7168: 448 × 1 to 224 × 4 (`gemm.md`) |

- **Across the GDN prefill kernels stored speedups are not monotonic in program count** (128 to 512 programs)
  *(field, E33)*; a cost of under-filling is not measured here.
- A Qwen2 experts kernel schedules a device-counted list in 16-program route tiles and 256-program cohorts; a CPU run of
  its scheduling covered 16,384 nonzero configurations without missing or duplicate work (coverage, not speed) *(field, E50)*.

## 7. `num_warps`

- **It is part of the layouts.** Gluon sets the module's warp count from the launch option before verifying the
  layouts and rejects a layout whose `warps_per_cta` multiplies to another count (S20, S21): changing `num_warps` is a
  code change unless the layouts read `gl.num_warps()` (S22), as the gated-attention kernels do:
  `gl.BlockedLayout([1, 16], [4, 16], [gl.num_warps(), 1], [1, 0])`.
- A power of two, default 4; it sets the work-group size LLVM schedules for (S23).
- **Choosing it.** One wave when a program's work fits a wave: LLVM then drops `s_barrier` *(field, E20)*. More when
  they split an MFMA tile (`gluon/layouts.md`); a 144 KiB-LDS loop at one workgroup per CU ran 3–4% faster at 8 warps
  than 4 *(field, E41)*. The library launches 4 warps in 514 of 897 compiled kernels, 1 in 276 *(field, E20)*.
- **More than 4 warps caps registers:** a wave keeps at most 512 / ceil(num_warps / 4) registers whatever
  `waves_per_eu` says (a 256 × 256 × 64 bf16 tile: 482 VGPRs at 4 warps, 256 with 100 spilled at 8). Keep a reduced
  axis inside each wave: across warps it compiles to an LDS round trip and an `s_barrier`.
- **What the library launches** per family: [kernels/kernel_library.md](kernels/kernel_library.md) §5–§14
  *(field, E20)*. No size had two kernels differing only in `num_warps`: vary the layouts with it and A/B it.

## 8. `waves_per_eu`: a register cap

**What it does.** A nonzero value adds `"amdgpu-waves-per-eu"="N,N"`; 0, the default, adds nothing (S24). A wave may
hold 512 registers (`../hardware/gfx950/lookup.md`); N waves per SIMD cap each at 512 / N and spill the rest
*(field, E21)*. LLVM does not see the LDS, which Triton allocates at launch (S25; *(field, E20)*), so the cap applies
whatever the LDS allows: a kernel whose LDS allowed 2 waves per SIMD, capped at 4, spilled and ran 1.43× slower
*(field, E21)*. Take a kernel's LDS from `metadata.shared` (S50).

**At or below the workgroup's own count it need not tighten the budget; above it, it can spill a kernel that fits.**
A workgroup of `num_warps` waves already puts ceil(num_warps / 4) on each SIMD. Compare both builds' spill counts, not
only their VGPRs.

**On existing kernels** (VGPRs = arch + AGPR; the census holds the same counts *(field, E20)*):

| Kernel (size) | Warps | Setting | VGPRs with it | VGPRs unset | Measured |
|---|---|---|---|---|---|
| fp8 GEMM, its one-wave kernel (N=3072, m=16) | 1 | 3 (cap 168) | 88 | 84 | B/A 1.00 (§5) |
| DSA attention split (24 tokens) | 8 | 2 (cap 256, which 8 warps impose anyway) | 228 | 222 | B/A 1.01 (§5) |
| Qwen3.5 GDN prefill, the kernel that builds the paired chunk tables (4097 tokens) | 1 | 2 (cap 256) | 256, 64 spilled, 260 B scratch | 322, no spill | unset 1.04× faster: 281.2 → 270.3 µs *(field, E13)* |
| same kernel (8192 tokens) | 1 | 2 | 190 | 183 with PyPI Triton 3.8.0, 184 with the image's build *(field, E20)* | B/A 1.00 (0.9985) *(field, E13)* |

At 4097 tokens the grid (1032 one-wave programs) cannot place 2 waves on most SIMDs anyway: there the cap spilled and
removing it ran 3.9% faster; at 8192 tokens removing it changed nothing *(field, E13)*.

When to try it:
- the grid has several rounds of programs: on a one-wave streaming kernel the cap made 8192 programs 1.50× faster and
  256 programs 13% slower *(field, E13)*;
- the natural count sits just above a tier (512 / N rounded down to 8: 256, 168, 128, 96, 80, 72, 64). Even a small cut
  can cost: a GDN decode template ([gdn.md](gdn.md) §1–2) forced from 138 and 131 to 128 VGPRs spilled 9 and 20 and ran
  1.60× slower *(field, E13)*. FlyDSL attention: `../attention/registers_occupancy.md` §2. No A/B here shows a cap
  helping: measure every cap.

Read the compiled count (`debugging.md`) at every size the setting applies to; the library's settings per family are
each size's search result ([kernels/kernel_library.md](kernels/kernel_library.md) §5–§14).

## 9. Launch options and attributes

| Option | What it changes in the binary (Triton 3.8.0, gfx950) | Measured on an existing kernel |
|---|---|---|
| `llvm_fn_attrs=[["amdgpu-sched-strategy", s]]` (`max-ilp`, `iterative-ilp`, `iterative-minreg`, switched per size); Triton 3.7.0 has no `llvm_fn_attrs` and rejects the keyword: state Triton ≥ 3.8 ([authoring.md](authoring.md) §3) *(field, E50)* | LLVM's scheduler strategy; the VGPR count moves by kernel (`iterative-minreg` 88 against 134 unset on one loop). "Experimental" (S29) and applied after `waves_per_eu` and the denormal mode, overwriting them: `[["amdgpu-waves-per-eu", "1,1"]]` on `waves_per_eu=4` leaves only `"1,1"` | removed from the router at 256 tokens: B/A 1.00 *(field, E14)* |
| `llvm_fn_attrs=[["amdgpu-ieee", "false"]]` (Qwen2 routing launches) | `.amdhsa_ieee_mode` 1 → 0, MODE.IEEE off (S54): a raw `v_max_f32` of a signalling NaN and 1.0 returns 1.0 instead of a quiet NaN *(field, E42)*, and a max no longer canonicalizes its operands (12 → 4 `v_max_f32` on one reduction) | removed at 256 tokens: B/A 1.01 (1.00 in a second run), accuracy still ok *(field, E14)* |
| `allow_flush_denorm=True` (four of the five DSA 64-head kernels) | `denormal-fp-math-f32` becomes `preserve-sign` in the IR (S29), but the gfx950 code does not change ([numerics.md](numerics.md) §6) | removing it: B/A 0.9970–1.0033 *(field, E18)* |
| `enable_fp_fusion` (default on; `False` on at least one launch in 42 of the 154 kernels) | on: a multiply and an add may contract into one FMA, one rounding (S31); 23.5% of random `a * b + c` differed fused against unfused *(field, E42)* | off → on at DS512, 8 tokens: same code, B/A 1.00 *(field, E18)* |
| `num_stages` | nothing in Gluon: no `num_stages`-driven pipeliner (S32) *(field, E21)*. In plain Triton it drives the software pipeliner (S33) | — |
| `schedule_hint` | nothing: "Experimental; right now no effect" (S29). Triton 3.7.0 turned `schedule_hint="memory-bound-attention"` into `iterative-ilp` ([gemm.md](gemm.md) §9); on 3.8.0 set that through `llvm_fn_attrs` | — |
| `matrix_instr_nonkdim` | plain Triton only: picks the MFMA (S58); Gluon picks it in the layout (`gluon/mfma.md`) | — |
| `waves_per_eu`, `num_warps` | §8, §7 | §5 |
| any option, even one that compiles to nothing | enters the JIT's in-memory cache key before backend normalization (S57) | — |

`enable_fp_fusion` changes rounding and `amdgpu-ieee` the NaN result of a raw `v_max_f32` *(field, E42)*: decide both
with the accuracy check and `numerics.md`.

## 10. Pipelining by hand: depth, placement, unrolling

Gluon has no `num_stages` pipeliner (S32): the depth is in the code, as in the router's ring of `AHEAD + 2` slots
([gluon/memory.md](gluon/memory.md) §11–12).

- **Depth per size:** a constexpr chosen per size, as the kernels do (router look-ahead 1 at 64 rows, 2 at 128 and 256:
  [cases/moe_router_experts_gluon_dim4096](../cases/moe_router_experts_gluon_dim4096.md) §3; the N=3072 fp8 GEMM 5 K
  groups ahead at m = 16 and 32, 4 at 64); a stage less or more: §3. Keep `metadata.shared` (S50) at most 160 KiB per
  workgroup: 192 KiB compiles and the first launch raises `OutOfResources` (S60). Recount workgroups per CU (§6).
- **Placement per size:** where a load is issued relative to the math is a knob too: a GDN decode template issues the
  state load early at 1 and 32 rows, late at 128 and 256; at 32 rows late ran 10.28 µs against 8.39 at equal VGPRs
  *(field, E43)*.
- **Latency-bound programs: issue order and live ranges** ([gdn.md](gdn.md) §4 has the timed ones; for the others
  compare VGPRs, spills and `s_waitcnt` order, [debugging.md](debugging.md) §2–3, then A/B):
  - Issue the large load first (a GDN decode kernel's state load before its gate loads).
  - Shorten live ranges: Q held in LDS until the state writeback, beta computed near its use, SiLU deferred, and
    `loop_range(..., disable_licm=True)` to keep loop-invariant work in the loop (40 VGPRs against 74 hoisted).
  - Evaluate scalar transcendentals in neighbouring lanes (one `gl.exp` over a 4-lane group).
  - Keep the MFMA off the critical path: fold scales late through a tuple queue, alternate two accumulators by K step
    (1.02–1.03× on a bare MFMA chain *(field, E41)*), issue the MFMA before the refill, load scales before the copies
    ([gemm.md](gemm.md) §5), pin an accumulator with an empty tied asm ([gluon/wave_ops.md](gluon/wave_ops.md) §8);
    fully unroll a one-wave loop and ask for `max-ilp`.
  - Put state and index pointers first among the arguments, which Triton marks for SGPR preloading.
- **Unrolling.** `gl.static_range` emits the body once per iteration at trace time (S38), so the loop variable can
  index a Python tuple; code grows with the trip count. For a loop that stays a loop, `from triton.language.core import
  range as loop_range` with `loop_unroll_factor=N` (S39); a factor of 1 does not stop LLVM unrolling a small body:
  check the ISA (`debugging.md` §3).

## 11. Cache hints

On a 1 GiB stream, loads with `.cg` or `.cs` (the `nt` bit) ran 13–14% faster than unhinted ones, and no hinted store
beat the unhinted one by more than 0.74% (`.cs` lost 5.5–7.2%) *(field, E22)*; the gain after a read flush does not
grow steadily with size *(field, E34)*. Bits, keywords (`cache=` on buffer ops, `cache_modifier=` on
`gl.load` / `gl.store`) and rates: [gluon/memory.md](gluon/memory.md) §6. In real kernels the hint moved the call 0.5 to
3.5% at 256 tokens and 0.1 to 1% at 2 tokens *(field, E23, E36)*:

| Change | Size (kernel) | B/A | Call µs, A → B |
|---|---|---|---|
| `.cg` removed from the weight loads | MM64-FP4, 256 tokens | 0.97, all 4 B runs below all 4 A runs; its 128-token size, unchanged, 1.00 | 104.8 → 107.9 |
| `.cg` added where the author left it off | DS512, 256 tokens | 0.99, all 4 B runs below all 4 A runs | 226.4 → 228.0 |
| `.cg` removed from the gate-up weights | DS256, 2 tokens | 0.99, all 4 B runs below all 4 A runs | 19.09 → 19.26 |

Both 256-token kernels choose the hint per size, and their own choice was the faster *(field, E23)*: A/B weight loads
with and without `.cg` at each size; stores unhinted unless an A/B says otherwise.

## 12. Program-id remapping for XCD and L2 reuse

Workgroups are dealt to the 8 XCDs round-robin, each with its own L2 (`../gemm/schedule_and_locality.md` §2): 8
programs reading the same chunk finished 1.8 to 2.1× sooner with ids congruent mod 8 *(field, E24)*
([gluon/memory.md](gluon/memory.md) §14). In kernels the effect was small: dropping the m=4096 fp8 GEMM's grouped tile
order cost 1.2–2.1% *(field, E3, E25)*; removing a permutation where each tile has one reader did nothing (§5). On the
N 6144 × K 2048 bf16 GEMM at M ≤ 16 the remap won cold and lost warm (`gemm/small_m_gemm.md` §3). Remap when several
programs read the same data, time it cold and warm, and keep it a permutation of the grid at every grid size.

## 13. Budget a size before designing: matrix-core and memory rates

Four budgets suggest the bottleneck, not strict bounds: MFMA time (FLOP ÷ the rate below, scaled by 1024 ÷ min(grid
waves, 1024) for a small grid, an estimate *(field, E26)*), stream time (unique bytes ÷ about 4.5 TB/s at 64 MB, 6.0 at 1 GiB,
6.6–6.8 with `nt` loads *(field, E22, E34)*; below 64 MB a plain read under the ruler's timer was slower, 1.04–1.11 TB/s
at 4.5 MiB *(field, E44)*, while whole GEMM calls read 15.7–25 MB in about 6 µs *(field, E36)*), the bytes-in-flight
latency floor (§4), and the timer's floor per launch (§1: about 4 µs on the ruler's timer *(field, E35)*, about 2.2 µs
and more by the grid on the kernel tracer since it signals only the timed kernels). The matrix cores ran bf16 `mfma`
at 2447–2468 TFLOP/s, e4m3 `mfma_scaled` at 4899–4934 and e2m1 at 9382–9591 in the 16 × 16 shape; 32 × 32 within 1% for bf16 and fp8
*(field, E26)* ([gluon/mfma.md](gluon/mfma.md) §1).

The m = 16 fp8 GEMM's MFMA (0.16 µs) and stream (1.05 µs) budgets (estimated) are far under its 4.21–4.33 µs on the
ruler's earlier timer: that timer's launch floor (about 4 µs) is 94–96% of it; the stream floor is 76–78% of the MM64-FP4 layer at 256 tokens; at the m = 4096 fp8 GEMM no floor
dominates *(field, E36, E45)*. Tune a floor-bound size in its launch count (§1), a stream-bound one in its bytes and
hints (§11), a latency-bound one per §3, §4, §10, a compute-bound one from its tile and MFMA shape ([gemm.md](gemm.md)
§3, [gluon/mfma.md](gluon/mfma.md) §4; untested here).

## 14. Per-size configuration: how the kernels write it, and what changes as M grows

**How it is written.** Shapes as constexprs compile one binary per size; a runtime int shares one across a
specialization class (§1). Of the 154 kernels, 131 branch on the token count to choose a kernel and its constexprs, 71
use dataclass or NamedTuple configuration records, 51 a `@gluon.constexpr_function`, 11 a `functools` cache. How each
keys Triton's binaries: [authoring.md](authoring.md) §5. Constexpr against runtime token counts read 0.1–2.4% apart
either way (Qwen3-Next prefill twins, one run) *(field, E38)* ([gdn.md](gdn.md) §8).

**Only the branch your size takes is evidence.** Generated kernels keep tables for sizes they do not run at, and the
tables disagree (in the 8-token DSA kernel one table gives `waves_per_eu` 1 at 8 tokens but is never read there; the
launch passes 2). Resolve the branch before you copy a constant.

**What changes as M grows**, by family (details in `gemm.md`, `moe.md`, `attention.md`, `gdn.md`):

| Family | As the size grows | Stored speedup |
|---|---|---|
| fp8 block-scaled GEMM, N=3072 (15 kernels, one per size) | m ≤ 64: one- or two-wave programs over narrow N tiles, 4 of the 12 K groups to all of them in flight; 128 to 256: four-wave tiles with a 4-slot LDS ring; ≥ 1024: four-wave tiles, single-buffered | 1.307–1.435 at m ≤ 64; 1.199, 1.477 at 256, 128; 1.191–1.486 from 1024 *(field, E27)* |
| fp8 block-scaled GEMM, N=7168 (9 kernels) | 448 one-wave programs at M ≤ 8; 224 programs of 2 to 4 waves at 16 to 64; four-wave at 128 and 256 | 1.664–1.840 at M ≤ 32; 1.488 at 64; 1.114–1.138 at 128 and 256 *(field, E27)* |
| bf16 GEMMs at M ≤ 64, plain Triton (2 kernels, 10 sizes) | one N tile per workgroup over all of K; split-K plus a fixed-order reduce only at N 2624 × K 6144, m = 64 (`gemm/small_m_gemm.md`) | 1.048–1.292 *(field, E28)* |
| MoE layers: DeepSeek-V2, MiniMax-M2 FP8 and MXFP4, Qwen2-MoE experts | 3 or 4 launches at 1 to 4 tokens; 3, 5 or 6 at 8 to 16; 5 to 7 at 32 to 256; 6 to 8 at ≥ 1024 (`moe.md`) | 1.097–4.115 at ≤ 16 tokens; 1.030–1.275 at 32 to 256; 1.152–1.785 at ≥ 1024 *(field, E29)* |
| DSA sparse MLA decode | 64 heads: head tile and split count chosen together to keep 192 to 256 programs; 8 heads: split at 32 and 128 tokens, one program per token without a merge at 256 | 64 heads 1.030–2.188; 8 heads 1.050–1.196 *(field, E30)* |
| Qwen3.5 gated attention decode | FMA dot products per (row, head, split) at 1 and 2 rows; all 8 heads in one MFMA tile from 4 rows; splits shrink as rows grow | 2.182 at 1 row; 1.671–1.803 at 2 to 32; 1.401, 1.204, 1.066 at 64, 128, 256 *(field, E31)* |
| Qwen3.5 GDN decode | each head's state split over programs at 1 to 4 rows; one program owns a (token, head) state from 8 rows, 16 waves from 64 | 2.336–2.507 at ≤ 16 rows; 1.282–1.651 at 32 to 256 *(field, E32)* |
| Qwen3.5 GDN prefill | value block of the sequential phase sized for the larger of the kernel's sequence counts (§6) | 0.997–2.638 *(field, E33)* |
| Qwen3-Next GDN decode and prefill | per-size kernels plus a nine-row template (decode); constexpr and runtime-count twins (prefill) | [gdn.md](gdn.md) §2, §8 |

Families added after the 154 kernels: [kernels/kernel_library.md](kernels/kernel_library.md).

The MoE layers' 32 to 256-token range is the lowest *(field, E29)*; why is not measured, and the decomposition changes
there ([moe.md](moe.md) §2). A weight-bytes/time estimate there is a hypothesis to test, not proof of a stream limit
*(field, E45)*.

## Evidence

"The ruler" and "the ruler's timer" are §1's; in these lines the kernels' durations were read from Kineto. "Reference runs" are the ruler's
runs on a second MI355X over all of the library's kernels (§1).

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler (Kineto), stored speedup against the op's baseline] the plain-Triton N 6144 × K 2048 bf16 GEMM stored 1.116, 1.129 and 1.292 at m = 2, 4 and 8, one compiled kernel running all three
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, three consecutive runs per kernel] A-vs-A, max ÷ min of the exponential of the mean log ratio over the three runs: fp8 GEMM (N=3072, m = 16) 2.39%, and 2.77% over three runs timed in the rounds of the kernel it would replace (1.4784, 1.4386, 1.4749); Qwen2 router (256 tokens) 0.91%; Qwen3.5 GDN decode (2 tokens) 1.73% (2.4222, 2.4105, 2.4522); DS256 (2 tokens) 0.94%
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the A-vs-A check: N=3), the ruler (Kineto) on one GPU, 4 alternated runs per arm] an identical copy against the original at 7 sizes, max ÷ min of an arm's 4 runs: 0.07% (fp8 GEMM N=3072, m = 4096), 0.12% (fp8 GEMM, m = 64), 2.39% (fp8 GEMM N=3072, m = 16; 2.55% in an A-only session), 0.95% (Qwen2 router, 256 tokens), 2.03% (GDN decode, 2 tokens), 1.16% (DeepSeek-V2 MoE, 2 tokens), 2.14% (Qwen2 router, 8 tokens); the router at 8 tokens, A arms 1.2029–1.2228 and 1.1998–1.2263; m = 16 session means 1.4507, 1.4642, 1.4722, 1.4536 (four sessions, one job); the copy's mean ratio off by at most 1.31% (m = 16; 0.01–0.41% elsewhere); B/A of the mean ratios and A/B of the mean call times within 0.20% over 8 pairs; `group_m` 4 → 1 at m = 4096: 25.65 → 25.96 µs (+1.2%), every B call time above every A, while identical copies separated in 0 of 7 sessions; at m = 16 and 4096: the ruler's timer alone 4.229 and 25.74 µs, the ruler 4.296 and 25.65, a hot eager loop 20.76 and 27.59, a flushed eager loop 6.16 and 29.2; two repeats of the A-vs-A check: the copy's mean ratio off by at most 0.75% at m = 16 and 0.87% at the other 6 sizes, single-session spreads up to 8.33% (router, 8 tokens), `group_m` 4 → 1 +0.95% and +2.34% with every B call time above every A, identical copies separated in 0 of 7 and 1 of 7 sessions
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 to 8 reference runs per size, reference runs of the ruler (Kineto), stored speedup against the op's baseline] the absolute log ratio between any two stored values of the same sources at the same size: median 2.2%, p90 6.3%, p95 8.1%, 17.5% of pairs above 5% (1314 pairs over the 122 Triton/Gluon sizes with two or more runs); per-family median 0.9% plain-Triton GEMM and RMSNorm, 2.0% Qwen3.5 GDN prefill, 2.3% DeepSeek-V2, 2.4% MiniMax-M2 FP8, 2.6% MiniMax-M2 MXFP4, 2.7% Qwen3.5 GDN decode, 3.1% fp8 GEMM, 3.7% Qwen2-MoE; 9 sizes stored values on both sides of 1.03, and 3 stored exactly 1.030 in the last run (add + RMSNorm at 4 tokens, DSA with 64 heads at 8, DS256 at 128); the 12 fp8 GEMM sizes at m ≤ 64 with two or more runs moved 4.0–11.8% (max ÷ min over 3–7 runs) (nine reference runs)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, each kernel at its lowest size, the aiter build not recorded] against its stored value: the kernels that replace a whole SGLang function 84 of 106 within ±3%, 94 within ±5%, family medians 0.9911 to 1.06 (Qwen2-MoE fp8 router + experts); fp8 GEMM 0.9848 to 1.11 (median 1.005); bf16 GEMM and RMSNorm (4 kernels) 0.9971 to 1.03 (the library's 154 kernels)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) on one GPU] runs of one size took 14.9–22.3 s (16.7 warm, 17.7 cold, 22.3 with the kernel it would replace timed in the same rounds) and 15.3–17.7 s in the other run (178 earlier ablation runs: 15 to 25 s); two runs of the fp8 GEMM at m = 16 started together on device 0 read 0.80 and 1.04, then 0.83 and 0.95, against 1.42–1.47 alone; lower bound against the exponential of the mean log ratio: 1.4720 → 1.47, 0.8572 → 0.80, 1.1586 → 1.04; the fp8 GEMM at m = 16 with `PREFETCH` 5 → 3, timed in the rounds of the original (one run): 16 rounds as against the baseline, B/A 0.8814, equal to the recomputed time ratio, while B passed against the baseline; same-round B/A of the fp8 GEMM with `group_m` 4 → 1 at m = 4096: 0.9812, 95% half-width 0.080%, 16 rounds (fp8 GEMM N=3072 at m = 16 and 4096)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] KV splits 16 → 8: mean ratio 1.790 → 1.129 (0.631), call 44.18 → 69.77 µs, pairs 0.627–0.634; 16 → 32: 1.791 → 1.693 (0.945), 44.10 → 46.56 µs, all 4 B runs below all 4 A runs; the head tile went from 16 to 8 rows in both; an earlier batch of runs read 0.633 and 0.949 (Qwen3.5 gated attention decode, 32 rows)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] split-K 4 → 2: 1.927 → 1.441 (0.7476), 9.906 → 13.29 µs, pairs 0.743–0.755; 4 → 8: 1.915 → 1.864 (0.9732), 9.971 → 10.25 µs, pairs 0.961–0.986, every B below every A, upper 95% bound 0.989; look-ahead 2 → 1: 1.917 → 1.699 (0.8865), 10.01 → 11.28 µs, pairs 0.880–0.892, every pair slower, grid 256 × 4 in both; speedup lost by the smaller value: router split 2 25.2%, gated-attention splits 8 36.7% (512 → 256 programs), look-ahead 1 11.4%, fp8 GEMM m = 16 `PREFETCH` 3 9.5%; by the larger: split 8 2.7%, gated-attention splits 32 5.7%, `PREFETCH` 7 none (1.013) (Qwen2 router, 256 tokens, 256 programs × 4 warps)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto) on one GPU, 3 alternated runs per arm with GPU_FORCE_QUEUE_PROFILING=1 and 2 without] call time over `PREFETCH` 5: `PREFETCH` 3 1.115, 1.140, 1.125 (without the variable 1.129, 1.148, 1.122), `PREFETCH` 7 0.985, 1.001, 0.969 (without 1.026, 0.999, 0.968); B/A of the mean speedups: `PREFETCH` 3 0.898, 0.877, 0.888, `PREFETCH` 7 1.016, 0.999, 1.032; `PREFETCH` 5 arms 4.26–4.33 µs, `PREFETCH` 3 arms 4.82–4.90 µs (fp8 GEMM N=3072, m = 16)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (5 → 4: N=2), the ruler (Kineto) on one GPU, 4 alternated runs per arm] `PREFETCH` 5 → 3: 1.475 → 1.285 (0.871), 4.232 → 4.851 µs, every pair slower; 5 → 7: 1.448 → 1.449 (1.001), 4.294 → 4.293 µs, pairs 0.990–1.004; 5 → 4: 1.456 → 1.459 (1.002), 4.272 → 4.263 µs, and in a second run 1.445 → 1.449 (1.003), 4.312 → 4.301 µs, the second run's 5 → 3 0.881 and 5 → 7 1.003; an earlier batch of runs read 0.873 and 1.007 (fp8 GEMM N=3072, m = 16)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) on one GPU, 4 alternated runs per arm] gate-up K split 4 → 2 with its scratch, grid (2306 → 1154 one-wave programs) and activation launch: 2.183 → 2.175 (0.996), 19.20 → 19.28 µs; single runs A 2.167–2.195, B 2.157–2.191, B below A in each pair, paired 95% interval 0.991–1.001, the arms' runs overlapping; the repeat: 2.214 → 2.176 (0.9826), 19.01 → 19.33 µs, A 2.204–2.223, B 2.164–2.200, paired 95% interval 0.9687–0.9966 (DS256, 2 tokens)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, a standalone Gluon stream (1 GiB bf16 read, `buffer_load` `.cg`, 16 bytes per lane, eager launches); the B/A re-measurements with the ruler] GB/s by MB in flight over 3 runs: 0.375 MB 876–886, 0.5 MB 1164–1172, 1 MB 2159–2294, 2 MB 3725–3929, 4 MB 5697–6333, 8 MB and more 6354–7167; 256 × 4 warps × U = 8 7129–7167 against 2048 × 4 × U = 1 6674–6684 (1.067–1.070); equal bytes at different program counts (256 to 8192 programs) within 1.104, the four pairs at 4 to 8 times the programs 1.028–1.072; at 3 MB 384 × 4 × U = 2 4920–4962, 768 × 2 × U = 2 4898–4947, 96 × 4 × U = 8 3945–3995, 192 × 1 × U = 16 2454–2467; bytes ÷ rate 0.444–0.542 µs from 0.375 to 2 MB; 1, 2, 4, 8 `buffer_load_dwordx4 … sc0 nt` per iteration and 22, 38, 70, 140 VGPRs at U = 1, 2, 4, 8; the router at 256 tokens 12288 B per program per stage, 6.29 MB at 256 programs 2 ahead, 3.15 MB at 128 programs or 1 ahead; §3's changes re-measured beside it, B/A: attention splits 8 0.630–0.635, router split 2 0.748–0.753, look-ahead 1 0.881–0.890, `PREFETCH` 3 0.877–0.898, router split 8 0.961–0.978 (the stream: `stream_sum` of §4)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm; a standalone Gluon stream with eager launches] `waves_per_eu` removed: fp8 GEMM N=3072 (m = 16), 3 → unset: B/A 0.9973, 4.251 → 4.258 µs; DSA with 64 heads (24 tokens), 2 → unset: 1.008, 18.89 → 18.71 µs, unset faster in all 4 pairs; MM256-FP4 gate-up (8192 tokens), 3 → unset: 1.441 → 1.440 (0.9992), 510.9 → 511.8 µs; none of the three below 0.997; a Qwen3-Next decode template, `waves_per_eu=4` forced on its fused-heads kernel at 16 and 64 rows: 128 VGPRs, 9 and 20 spilled, call-time ratio 1.598 and 1.595, speedup ratio 0.6237 and 0.6258; a Qwen3.5 GDN prefill kernel, `waves_per_eu=2` removed from the kernel that builds the paired chunk tables, which A compiled to 256 VGPRs with 64 spilled at 4097 tokens and 190 unspilled at 8192: at 4097 tokens speedup 1.017 → 1.057 (B/A 1.04), call 281.2 → 270.3 µs, A runs 1.0136–1.0186, B 1.0537–1.0638; at 8192 tokens B/A 0.9985, the runs overlapping; the stream: one-wave programs streaming 256 KiB each with a 64 × 256 fp32 ballast, 264 VGPRs unspilled unset, 168 with 96 spilled at 3: 8192 programs 1376 → 917 µs (0.666), 256 programs 70.3 → 79.8 µs (1.135), unset repeats within 0.4%
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) on one GPU, 4 alternated runs per arm] `amdgpu-sched-strategy` removed from both launches: 1.930 → 1.925 (0.9975), 9.91 → 9.938 µs, the code of both kernels changed; `amdgpu-ieee` false removed from the routing launch: 1.910 → 1.921 (1.006), 9.99 → 9.946 µs, accuracy ok in every B run; a second run: sched 0.9969, 9.968 → 9.998 µs, ieee 1.004, 9.98 → 9.944 µs (Qwen2 router, 256 tokens)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] `.cs` removed from the state's `buffer_load` and `buffer_store`: 2.452 → 2.442, 8.748 → 8.789 µs; the state through `gl.load` and `gl.store`, `.cs` kept: 2.429 → 2.432, 8.827 → 8.813 µs (Qwen3.5 GDN decode, 2 tokens)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) on one GPU, 4 alternated runs per arm] B loads hidden states and weight with `gl.load` (24 `global_load_dwordx4`, no async copy) and converts them through LDS (24 `ds_write_b128`, 32 `ds_read_b128`) instead of async copies to LDS: 1.186 → 1.178 (0.9927), 8.447 → 8.45 µs; a second run 1.169 → 1.172 (1.003), 8.41 → 8.403 µs; A-vs-A at this size: single runs 2.14% apart, the copy's mean 0.26% off (Qwen2 router, 8 tokens)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] N=3072 (m = 16), `BANK_XOR` on: 1.460 → 1.453 (0.995), 4.245 → 4.263 µs; N=7168 (m = 64), tile permutation removed: 1.479 → 1.481 (1.001), 6.262 → 6.262 µs (fp8 GEMMs)
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] DS512 (8 tokens), `enable_fp_fusion` False → True on its 3 launches: 1.147 → 1.146 (0.9994), 56.27 → 56.34 µs, accuracy ok in all 8 runs, A's and B's compiled launches (front split, expert, down reduce) identical in instructions and `.amdhsa_` fields (633, 1554 and 440 instructions, compiled offline with PyPI Triton 3.8.0); `allow_flush_denorm` removed from the split and merge launches of the DSA 64-head kernels at 12, 16, 24 and 32 tokens: B/A 1.0007, 1.0033, 0.9986, 0.9970, accuracy ok, the 8 compiled kernels identical with and without it
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler (Kineto) on one GPU] DSA with 64 heads (24 tokens) with splits 8 → 4 alone: failed to build, CompilationError, NameError `cache_shared` is not defined; MM256-FP4 (1 token) with the gate launch's fold factor 4 → 1 alone: crashed, runner exit −11; 4 of 4 runs each
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0 (the image's build), N=1, the compiled kernels of each of the library's 154 kernels at its sizes, read from their `.amdgcn`] 897 kernels: `num_warps` 4: 514, 1: 276, 2: 76, 8: 27 (DSA 4, Qwen3-Next GDN decode 9, MiniMax-M2 MoE 8, Qwen3.5 GDN prefill's chunk-boundary and chunk-propagation kernels 4, Qwen2-MoE experts 1, bf16 GEMM 1), 16: 4 (the Qwen3.5 GDN decode recurrence at 64, 128 and 256 rows, the Qwen2 router projection at 2232 tokens); the fp8 GEMM one wave at its 10 sizes of N=3072 m ≤ 64 except 8 and N=7168 M ≤ 8; 20 sizes with two or more kernels, none differing only in `num_warps`; nonzero `.group_segment_fixed_size` in 0 of 897; DSA 64-head split producers 147696 to 163840 B of LDS; the kernels' own settings, with the same counts compiled offline: the fp8 GEMM's one-wave kernel at m = 16 88 VGPRs (unset 84), the DSA attention split at 24 tokens 228 (unset 222), the GDN prefill kernel that builds the paired chunk tables 256 with 64 spilled and 260 B scratch at 4097 tokens (unset 322, none spilled), 190 at 8192 (unset 184 with the image's Triton, 183 with PyPI Triton 3.8.0 offline); `s_barrier` 0 in the fp8 GEMM's one-wave kernel (1 warp), 16 in the router's split-K projection (4 warps)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, standalone Gluon kernels compiled for gfx950 and timed on MI355X] a 4-warp bf16 MFMA kernel (128 × 256 fp32 accumulator) at `waves_per_eu` 0, 1, 2, 4, 8: 438, 438, 256, 128, 64 VGPRs, 0, 0, 181, 353, 558 spilled, 438 = 256 arch + 182 AGPRs; a 256 × 256 × 64 tile at 4 warps 482 unspilled; a 4-warp kernel with 65536 B of LDS: 170 VGPRs unset, 128 with 58 spilled at 4, 282.7–282.8 against 404.5–404.9 µs over 8192 programs (1.43×), static LDS 0 against `metadata.shared` 65536; a Gluon loop at `num_stages` 1 and 3: identical code (compiled without a GPU)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, standalone Gluon streams: 1 GiB bf16, 2048 programs × 4 warps, 16 bytes per lane; a 64 × 64 bf16 tile stream through registers or LDS, 1024 and 2048 four-wave programs] reads, hinted over none, buffer and global: `.cg` 1.132–1.135, `.cs` 1.130–1.137 (`.cg` 6785–6823 GB/s against 5993–6013 unhinted); writes: best hinted store over none 0.998–1.007 (buffer) and 1.002–1.006 (global), the unhinted, `.wb` and `.cg` stores (one instruction) up to 1.5% apart, `.cs` 0.928–0.945; tile stream, async copies over register-only loads: best async mode 0.987–1.008 at 1024 programs (16 waves per CU), 0.973–0.987 at 2048 (32), every async mode 0.957–1.008; a fourth run of the tile stream: best async mode 1.008 at 1024 and 0.986 at 2048 programs (async copies 5875 and 5559 GB/s, register-only 5829 and 5639)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto) on one GPU, 4 alternated runs per arm] MM64-FP4: `.cg` removed at 256 tokens 1.181 → 1.145 (0.969), 104.8 → 107.9 µs, every B run below every A, upper 95% bound 0.976; its 128-token size 1.001; DS512, 256 tokens: `.cg` added 1.039 → 1.033 (0.994), 226.4 → 228.0 µs, every B below every A; DS256, 2 tokens: `.cg` removed from the gate-up weights 2.205 → 2.180 (0.9885), 19.09 → 19.26 µs, every B below every A, pairs 1.0007–1.0158 slower; two repeats: MiniMax 104.1 → 107.7 and 104.6 → 108.1 µs, every B run below every A; DS512 231.2 → 232.4 µs (every pair slower, the runs overlapping) and 226.6 → 227.8 µs (every B below every A); DS256 18.97 → 19.15 µs (every pair slower, the runs overlapping) and 19.30 → 19.32 µs (no difference)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, a standalone Gluon probe: 2048 programs × 4 warps, 8 readers per chunk, a 1 GiB read before each launch, 3 rounds; hardware ids read by spinning probes] 64 KB chunks 21.3–21.6 µs with consecutive ids against 11.7–12.1 µs with ids congruent mod 8 (medians 1.78–1.80×, single rounds from 1.76); 512 KB chunks 154.4–160.5 against 74.1–76.8 µs (medians 2.09–2.12×, single rounds up to 2.17); one reader per chunk 0.98–1.01×; every program on XCC pid mod 8 in 15 launches of 4096 programs; 256 CUs, XCC ids 0–7 with 32 CUs each
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) on one GPU, 4 alternated runs per arm] `group_m` 4 → 1: 1.351 → 1.325 (0.981), 25.38 → 25.87 µs (+1.9%), single runs A 25.36–25.40, B 25.85–25.88 µs; an earlier batch of runs read 25.84 → 26.31 µs; two other runs: call-time ratio 1.013 and 1.021, speedup ratio 0.988 and 0.978; MM256-FP4 gate-up, 8192 tokens, `waves_per_eu` removed: call-time ratio 0.9985 and 1.000, speedup ratio 1.004 and 0.9996 (fp8 GEMM N=3072, m = 4096)
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a standalone Gluon MFMA probe: one-wave programs, 2 waves per SIMD on all 1024 SIMDs, chained MFMAs] TFLOP/s at 16 × 16 and 32 × 32: bf16 2447–2468 and 2435–2452, e4m3 `mfma_scaled` 4899–4934 and 4907–4949, e2m1 9382–9591 and 9026–9341; 32 × 32 over 16 × 16: bf16 0.991–0.999, fp8 0.996–1.000, e4m3 1.000–1.003, fp32 0.997–1.002, e2m1 0.956–0.976; bf16 rate at P one-wave programs over 2048 programs 0.0627–0.0634, 0.1250–0.1256, 0.2496–0.2509, 0.4985–0.5003, 0.9896–0.9918 at P = 64, 128, 256, 512, 1024
- E27 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] fp8 GEMM N=3072: 1.307 (m = 4) to 1.435 (m = 8) at m ≤ 64, 1.477 at 128, 1.199 at 256, 1.191 (m = 1024) to 1.486 (m = 8193) from 1024; N=7168: 1.664 (M = 1) to 1.840 (M = 8) at M ≤ 32, 1.488 at 64, 1.114 and 1.138 at 128 and 256 (each value from the last of three reference runs that measured its kernel)
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] bf16 GEMMs 1.048 (N 2624 × K 6144, m = 2) to 1.292 (N 6144 × K 2048, m = 8); RMSNorm 1.006 (4 tokens) to 1.212 (2048 tokens), add + RMSNorm 1.024 to 1.093 (two reference runs)
- E29 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] MoE sizes (DeepSeek-V2, MiniMax-M2 FP8 and MXFP4, Qwen2-MoE experts and router + experts): ≤ 16 tokens 1.097 (DS512, 16 tokens) to 4.115 (MM256-FP8, 1 token), 34 sizes; 32 to 256 tokens 1.030 (DS256, 128) to 1.275 (MM64-FP4, 64), 23 sizes; ≥ 1024 tokens 1.152 (DS512, 1024) to 1.785 (MM64-FP8, 16384), 32 sizes (the 89 sizes of the DeepSeek-V2 and MiniMax-M2 kernels and of the Qwen2-MoE experts and router + experts kernels, each value from the last reference run that measured its kernel); by family DeepSeek-V2 1.030 to 2.186, MiniMax FP8 1.102 to 4.115, MiniMax MXFP4 1.178 to 3.633, Qwen2-MoE (router, router + experts, experts) 1.063 to 1.967
- E30 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] DSA 64 heads 1.030 (8 tokens) to 2.188 (24 tokens); 8 heads 1.050 (256 tokens) to 1.196 (128 tokens) (two reference runs)
- E31 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler (Kineto), stored speedup against the op's baseline] Qwen3.5 gated attention decode 2.182 (1 row), 1.699, 1.671, 1.803, 1.708, 1.789 (2, 4, 8, 16, 32 rows), 1.401, 1.204, 1.066 (64, 128, 256 rows)
- E32 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] Qwen3.5 GDN decode 2.336 (16 rows) to 2.507 (2 rows) at ≤ 16 rows; 1.282 (256) to 1.651 (32) at 32 to 256 rows (three reference runs)
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, reference runs of the ruler (Kineto), stored speedup against the op's baseline] the 15 Qwen3.5 GDN prefill kernels, one kernel per item, as tokens / sequences, programs of the sequential phase from the grids, stored value: 512/1 128 2.638 and 1024/2 512 1.889; 1024/1 256 2.423; 16384/2 256 1.339; 16384/2 256 1.444; 10000/1 128 1.188; 1025/1 128 2.256; 16384/1 128 1.741; 5000/1 128 1.199 and 15000/3 384 1.198; 8192/1 128 1.193; 15361/8 and 16384/8 256 1.454 and 1.475; 2048/1 128 2.092; 512/2 256 2.629; 2049/2 and 4096/2 256 1.374 and 1.452; 4097/3 192 1.029 and 8192/4 256 1.424; 8193/5 160 0.997 and 15360/8 256 1.473; each value from the last of five reference runs that measured its kernel
- E34 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a standalone Gluon stream reading S = 64 MB to 1 GiB after the previous launch, a 1 GiB read or a 1 GiB write, eager launches timed by events] after a 1 GiB read, `.cg` over none 1.039–1.074, 1.090–1.104, 1.059–1.088, 1.108–1.115, 1.099–1.117 at 64, 128, 192, 512, 1024 MB (192 MB below 128 MB in every run; the 1 GiB gain above the 64 MB one by 3.2–6.0 points, 3.2 in the run where 64 MB gained 7.4%); no hint 4.43–4.50 TB/s at 64 MB and 5.97–6.02 at 1 GiB, `.cg` 6.61–6.67 at 1 GiB; the ruler's flush kernel compiled to 4 vector loads of its buffer and 1 store per program, to its sums tensor
- E35 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=5, the ruler's timer (Kineto), chains of 1 to 32 trivial one-warp Gluon kernels] per added kernel 4.04–4.07 µs with GPU_FORCE_QUEUE_PROFILING=1 and 4.05–4.08 without, in 5 runs; in the last run one kernel 4.21 µs (4.31 unforced) beside a 169.5 µs flush; that timer against an independent Kineto sum of the same kernels replayed without the flush 4.21 / 3.82 to 130.16 / 124.81 µs (4–10% above; 4.06 against 3.90 µs per kernel); torch kernels 4.17–4.19 µs; the N 2624 × K 6144 split-K GEMM at m = 64 12.57 µs with its reduce and 8.37 without; a bare CUDA graph 1.815 and 1.844 µs per extra kernel
- E36 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto) on one GPU, per-run median call times; 4 runs of the ruler per kernel in each run, 2 for add + RMSNorm and for each size of the N 6144 × K 2048 bf16 GEMM] add + RMSNorm at its 7 sizes, 4 to 256 tokens: candidate 4.07–4.24, baseline 4.19–4.72 µs; fp8 GEMM N=3072 m = 16 (1 launch) 4.21–4.33 µs; Qwen3.5 GDN decode 2 tokens (2 launches, baseline 5) 8.55–8.87 against 21.20–21.78 µs, ratio 2.44–2.51, mean speedup 2.470–2.474 against 5/2; Qwen2 router 8 tokens (2 launches) 8.33–8.51 µs; the floor slope measured beside them 4.029–4.066 µs; per-launch excess of the run means 0.181–0.237 (GEMM), 0.273–0.345 (GDN), 0.140–0.171 (router) µs, single runs up to 0.41; DS256, 2 tokens (4 launches) 19.00–19.17 µs (runs 18.85–19.34), 2.79–3.09 µs above 4 floors; the N 6144 × K 2048 bf16 GEMM (25.17 MB of weight) 5.94–5.98, 5.95–6.00, 6.04–6.09, 6.34–6.37 µs at m = 2, 4, 8, 16, and the N=7168 fp8 GEMM at m = 64 6.24–6.36 µs for 15.74 MB moved, 2.48–2.52 TB/s
- E37 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler (Kineto), stored speedup against the op's baseline] byte-identical GDN prefill sources at 16384 tokens in 2 sequences, 4 slots, 3 starts: 1.444 where the longest allowed sequence is 10000, 1.370 where it is 8192 (the first sequence takes the longest allowed length, the others the rest), one run
- E38 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler (Kineto), stored speedup against the op's baseline] Qwen3-Next GDN prefill, a kernel with constexpr token and sequence counts against its twin with runtime counts at the same size: 0.1% (tokens/sequences 4096/1; 13312/13 and 15360/15) to 2.4% (3072/3) apart over 11 sizes, the constexpr kernel ahead at 6 and the runtime one at 5; one run
- E39 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a standalone Gluon LDS probe: 2048 one-wave programs read a 64 × 64 bf16 LDS tile 2048 times as an MFMA operand] XOR-swizzled over plain row-major time for operands 0 and 1: 0.584 and 0.567, 0.588 and 0.570 (532.9 and 511.7 against 906.8 and 898.5 µs), 0.583 and 0.571, 0.578 and 0.572
- E40 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, in-process timing of the plain-Triton N 6144 × K 2048 bf16 GEMM at m = 64, weight hot or after a 1 GiB read flush] the source's tier (BLOCK_K 128, 8 warps, KROT 0) over the re-tuned one: 1.054–1.082 flushed, 1.080–1.128 hot; re-tuned tier 8.53–8.78 µs flushed, 6.99–7.05 µs hot
- E41 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, standalone Gluon probes, 3 to 5 runs each] `v_mfma` per wave on a 32 × 256 tile 8 at 4 warps, 4 at 8; on a 32 × 32 tile 4 and 4; an LDS loop with 147,456 B per workgroup (one per CU), 256 programs: 276.2–277.2 µs at 4 warps, 267.0–267.4 µs at 8 (1.033–1.037×); two accumulators alternated on a chain of dependent bf16 [16, 16, 32] MFMAs, 1024 one-wave programs: 1.020–1.029× (499.5–504.7 against 509.3–519.4 µs, 5 runs), the accumulators alternating in 17 of 17 MFMAs; the 1 GiB stream of E12 at 3 MB in flight, measured ÷ predicted from its curve: 384 × 4 × U = 2 0.944–0.952, 768 × 2 × U = 2 0.938–0.949, 96 × 4 × U = 8 0.757–0.766, 192 × 1 × U = 16 0.471–0.472; 192 × 1 × U = 32 (6 MB) 1505–1521 GB/s
- E42 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, standalone Gluon kernels run on MI355X] raw `v_max_f32` of the signalling NaN 0x7FA00000 and 1.0, either order: 0x7FE00000 with IEEE mode on, 1.0 off; `gl.max` over a [256, 4] tile, four rows per thread: 12 `v_max_f32` on, 4 off; 1,000,064 random normal a·b + c: 23.53% differ fused against unfused, fused equal to the fp64 result rounded once; `gl.maximum` bit-identical with IEEE on and off
- E43 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), 4 rounds; compiled VGPRs] at 32 rows the template's own state load first 8.39 µs, moved after the first wait 10.28 µs (B/A 0.81), 160 VGPRs each, no spill, its other sizes 0.997–1.006; early minus late state-load VGPRs at 1, 32, 128, 256 rows: 7, 0, 77, 12 (a Qwen3-Next GDN decode template)
- E44 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler's timer (Kineto)] a plain Gluon `.cg` read stream, first run: 4.5 MiB 4.24 µs (1.11 TB/s), 14 MiB 4.55 µs (3.23), 16 MiB 4.57 µs (3.67), 25.17 MB 5.59 µs (4.50), 32.2 MB 6.97 µs (4.63), 32 MiB 7.06 µs (4.76); over the 4 runs 25–34 MB at 4.48–4.83 TB/s, 14–16 MiB at 3.16–3.72, 4.5 MiB at 1.04–1.11 (4.24–4.64 µs for the smaller streams); 64 MB not tested
- E45 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto) on one GPU; routing simulated from the ruler's input distributions, 5 seeds] MM256-FP4 top 8, 64 tokens: experts touched 77.2% on average, 74.6% least, 495.3 MB of their weights; the kernel 99.09–101.7 µs (4.87–5.00 TB/s), baseline 127.0–127.8 µs (3.88–3.90 TB/s), speedup 1.249–1.285; floors (launches × the slope 4.03–4.07 µs, FLOP ÷ 4923 TFLOP/s, bytes ÷ 4.5 TB/s, 6.0 above 64 MB) against the call: the m = 16 GEMM's launch floor 94–96% of 4.25–4.27 µs, the MM64-FP4 layer at 256 tokens stream 80.22 of 103.20–104.92 µs (76–78%), the m = 4096 GEMM stream 8.04 and MFMA 7.85 of 25.36–25.38 µs (32%)
- E46 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, the image's Python alternated with a venv holding the reference runs' pinned aiter, 3 rounds] the baseline (aiter `gemm_a16w16`), image / pinned: 7.02 / 7.23, 6.97 / 7.20, 7.02 / 7.95 (13.3%), 7.50 / 7.16 (4.5%), 7.58 / 7.65, 9.28 / 9.64 µs at m = 2, 4, 8, 16, 32, 64; the candidate within 0.1–1.7% (the plain-Triton N 6144 × K 2048 bf16 GEMM)
- E47 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 7 A/B pairs, 5 alternated rounds per arm and timer] against the ruler's B/A, eager hot, eager flushed and graph replay without the flush missed by more than 1% on 6, 4 and 5 pairs; the ruler's timer alone (Kineto kernel sum) came within 0.9% on 6, with m = 16 `PREFETCH` 5 → 3 at 0.9299 (A/B times 4.487/4.825 µs); another fixed input set moved the routed kernels' B/A by 0.04% (DS256, 0.9984 → 0.9980) and 1.5% (MM64-FP4, 0.9784 → 0.9635); the fastest of 8 configurations of the N 6144 × K 2048 bf16 GEMM hot and flushed identical at m = 16 and 64, at m = 32 different by 0.8% with the ruler favouring the hot pick; at m = 64 the source's tier (BLOCK_K 128, 8 warps, KROT 0) over the re-tuned one 1.079 flushed and 1.125 hot
- E48 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] at 64, 128 and 256 tokens the fastest measured of half, own and double split had 512, 256 and 256 four-wave programs; at 64 tokens double 8.356 against 8.414 µs, pairs 0.979–1.001, not resolved; at 256 tokens look-ahead 4 against 2: 9.583 against 9.883 µs (Qwen2 router)
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, cold-cache device-graph timing, 32 random balanced confirmation pairs per comparison, family-corrected 99% intervals with A/A and order controls] (M, N, K) = (64, 2624, 6144), bf16: split 1/2/3/4/6/8/12 × BN 16/32/64 with BM 64, BK 128, NXCD 8, KROT 0, 8 warps, 3 stages, `waves_per_eu` 2, MFMA 16; 3 input seeds pass the full-output accuracy check and 100 bitwise repeats per configuration and seed, timing on seed 12011 only; the pilot picked BN 32 for splits 1/2/3 and BN 64 for 4/6/8/12; time over split 6: split 1/2/3/8/12 1.744/1.242/1.085/1.215/1.178, split 6 faster; split 4 1.095 (interval 1.068–1.123), short of the decision margin the A/A pilot set (about 6.9%), not resolved; whole minus partial 1.868 µs (interval 1.466–2.269) (the N 2624 × K 6144 bf16 GEMM, split + reduce)
- E50 [2026-11, CPU only, Triton 3.8.0 and 3.7.0, N=1, source executed without a GPU] the scheduling AST of a Qwen2-MoE experts kernel: 16,384 nonzero configurations, 4,202,496 pass/cohort sets, no missing or duplicate work, worst pass-size spread 4080; zero-job and balance configurations not run on a GPU; on Triton 3.7.0 `HIPOptions` has no `llvm_fn_attrs` field and rejects the keyword (`TypeError`); a 3.7.0 launch not run
- E51 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (m = 64 depth 4 → 6: N=2), four adjacent AB/BA-balanced pairs per candidate, paired-log 95% intervals widened by the order effect] fp8 GEMM N=3072 (m = 64, the kernel's own `waves_per_eu=6`), depth 4 → 6: time ratio 0.9567, interval 0.92676–0.98761; with `waves_per_eu=0` (no spill) 0.94460–1.04020, unresolved; an earlier run of the same comparison: depth 4 → 6 1.0226, all four pairs slower (1.013–1.034); shallower: m = 32 ratio 1.1923 (spill-free 1.1471), m = 64 1.7790 (spill-free 1.7716); an MM64-FP8 kernel (4 tokens), its up projection's register look-ahead of 2 operand tuples one tuple shallower / deeper 1.0368 / 1.0155, the conservative intervals showing no two-to-one asymmetry
- E52 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 6 counterbalanced rounds per arm (3 forward, 3 reverse), paired-log 99% intervals] Qwen3.5 gated attention decode at 16, 64 and 128 rows: half split call time +44.07%, +56.44%, +78.22%, double +3.257%, −2.690%, −21.82%; at 16 rows half with the head tile pinned +42.77%; every arm accurate; fastest tested grids 512, 1024 and 1024 four-wave programs; the double split's intervals 1.018381–1.046948, 0.970714–0.975498, 0.780215–0.783308; a conservative union bound sharing the A arm gives at least 98% joint coverage per group; look-ahead, prefetch and CU residency not measured
- E53 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=80 rounds, the ruler's timer in one process, arms in a random order each round, geometric mean of per-round time ratios] fp8 GEMM (N 3072, K 1536, m = 64), `waves_per_eu=6`: depth 4 → 6 0.9987; the unchanged kernel against itself with another output buffer 0.9986
- E54 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=240 rounds, the ruler's timer in one process, arms in a balanced order each round, geometric mean of per-round time ratios] DS256 (2 tokens), gate-up K split 4 → 2 with its scratch, grid (2306 → 1154 one-wave programs) and activation launch: 1.0271, slower in 240 of 240 rounds
- E55 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=15 rounds, §4's `stream_sum` (1 GiB bf16 read, 16 bytes per lane, `buffer_load` `.cg`), eager launches timed by events, arms in a rotated order each round] at equal bytes in flight the one-wave U = 8 composition was the slowest: 256 × 1 × 8 at 2 MiB 2974 GB/s against 3866 for 256 × 8 × 1, the fastest of five, and 512 × 1 × 8 at 4 MiB 5487 against 6224 for 512 × 4 × 2, the fastest of seven (test kernels)
- S6 triton-lang/triton@c01b677:python/src/specialize.cc:274-283 a runtime int is keyed by its width (i32 or i64), the value 1 (a constexpr) and divisibility by 16 (`D`)
- S20 triton-lang/triton@c01b677:python/triton/experimental/gluon/_runtime.py:27-32 ttg.num-warps set from the launch option before layouts are verified
- S21 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:3869-3881 a layout's warp count must equal the module's
- S22 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:650-654 gl.num_warps() returns the launch option as a constexpr
- S23 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:116-117 num_warps a power of two (default 4 at :78); :460 amdgpu-flat-work-group-size 1, 64 × num_warps
- S24 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:462-468 waves_per_eu becomes "amdgpu-waves-per-eu"="N,N"; 0 adds nothing
- S25 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/TritonGPUToLLVM.cpp:263-274 LDS is a zero-size external array, sized at launch
- S29 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:103-105 schedule_hint: "Experimental; right now no effect"; :107-110 llvm_fn_attrs "Experimental"; :479-481 applied last, after waves_per_eu (:467-468) and the denormal mode (:473-474: allow_flush_denorm selects preserve-sign, else ieee)
- S31 triton-lang/triton@c01b677:python/src/llvm.cc:139-140 enable_fp_fusion sets AllowFPOpFusion to Fast (passed at third_party/amd/backend/compiler.py:505)
- S32 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:326-348 gluon_to_ttgir runs no `num_stages`-driven pipeliner; its add_warp_pipeline (:339) only lowers `gl.amd.warp_pipeline_stage` blocks
- S33 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:285-301 plain Triton: schedule_loops and pipeline with num_stages, async copies on gfx950, block ping-pong when num_stages > 1
- S38 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:1208-1216 static_range: the body is generated once per iteration
- S39 triton-lang/triton@c01b677:python/triton/language/core.py:3701-3703 the factor drives "the Triton IR level loop unroller", "Less than 2 … implies no unrolling"; triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:337 gluon_to_ttgir runs the loop unroller
- S50 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:522 metadata["shared"], the LDS bytes a launch asks for
- S54 hardware/gfx950/cdna4/ch03_kernel_state.md:102 MODE.IEEE: signalling NaN inputs quieted and propagated per IEEE 754-2008, min and max included
- S57 triton-lang/triton@c01b677:python/triton/runtime/jit.py:592-593 the binary cache key holds the specialization and str(options)
- S58 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:273 make_ttgir's accelerate_matmul pass takes matrix_instr_nonkdim
- S60 triton-lang/triton@c01b677:python/triton/compiler/compiler.py:466-468 a launch whose metadata.shared exceeds the device's limit raises OutOfResources for "shared memory"
