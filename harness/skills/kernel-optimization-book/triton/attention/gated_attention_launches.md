---
title: "Qwen3.5 gated attention in Gluon on gfx950: K and V into LDS, the fused merge launch, the prologue"
kind: topic
ops: [attention]
dtypes: [bf16, fp8]
regimes: ["one query token per sequence", gqa, split-kv]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/gated_attention_gluon.md
---

# Qwen3.5 gated attention in Gluon: K and V into LDS, the merge launch, the prologue (gfx950)

Three parts of the Qwen3.5 gated-attention kernels of [../attention.md](../attention.md) §6: 9 Gluon kernels for
MI355X, one per row count from 1 to 256 (one query token per sequence, 8 query heads on one fp8 KV head), each a
prologue, a split-KV partials launch and a finish. A kernel named by its row count here is one of those nine, measured
in 2026-11; the case page's kernels are on `../../cases/gated_attention_gluon.md` (§ Mechanism), which
keeps the nine's speedups and whose §5, §6 and §7 point here. The nine belong to the library
([../kernels/kernel_library.md](../kernels/kernel_library.md) §1, §12); A/B call times come from the ruler
([../tuning.md](../tuning.md) §1).

## Route here when

- You stage gathered K and V rows in LDS for the MFMA: commit groups and what the pre-QK wait leaves in flight,
  pre-swizzled source offsets, relaxed reads, V through padded LDS, cache bits per size (§1).
- You put work that follows attention (an output gate, a group quantization) into the merge launch (§2).
- You write the launch before attention: Q/K RMSNorm, RoPE or mRoPE and the fp8 KV-cache write as a grid of one-wave
  programs (§3).

Elsewhere: the split-KV producer, merge, grids, split count and precisions, [../attention.md](../attention.md) §2, §6,
§7, §10; DSA sparse MLA, its §3–§5; async copies, waits and LDS in general, `../gluon/memory.md` §8–§11; mechanisms
measured on FlyDSL kernels, `../../attention/INDEX.md`.

## 1. K and V into LDS

The nine kernels' staging (the case page's kernels: its §4, §5, §12):

| Rows | K | V |
|---|---|---|
| 1–4 | gathered into registers | gathered into registers |
| 8 | async copy into a swizzled LDS tile | async copy into a second LDS tile; with the next tile's slot prefetch after V's commit the pre-QK wait leaves no V copy outstanding *(field, E16, E22)* |
| 16–64 | gathered into registers, converted to the QK operand | gathered into registers, stored to padded LDS, read as the P·V operand |
| 128–256 | async copy at pre-swizzled offsets (Q joins K's first group) | async copy at pre-swizzled offsets; the pre-QK wait leaves eight LDS-direct copies outstanding, overlap not measured *(field, E16)* |

- **Two K/V commit groups do not guarantee V–QK overlap.** In the 8-row kernel the next tile's prefetch is issued
  after V's commit, so the pre-QK `vmcnt(4)` leaves only the prefetch loads outstanding; with the prefetch earlier the
  same wait leaves the 4 V copies outstanding *(field, E16, E22)*. One group there took about 1.019× the call time of
  two, no resolved difference; at 128 and 256 rows one group took 1.102–1.169× (the overlap and its
  share of the gain not measured) *(field, E16)*. Read the compiled wait
  to see what it leaves in flight. The case page's kernels for 96–256 rows copy K and V as one group, a tile ahead (case
  page §5).
- **A ragged tile**: the nine pass the mask `valid[:, None]` and no `other`, so masked lanes read 0 with no branch.
  `other` adds a branch per copy and should store `other` (S33), but the MI355X image's Triton 3.8.0 made none, so
  masked rows kept stale LDS (`../gluon/memory.md` §4). The copy needs 128 or 32 bits per lane and coalesced writes;
  `wait_group(n)` returns at n committed groups outstanding (S34), and Membar adds an `s_barrier` after it unless one
  comes first (S35; `../gluon/memory.md` §8, §11).
- **Pre-swizzle the global side, copy into a linear alias.** A direct-to-LDS copy writes LDS lane by lane in order
  (`../../hardware/gfx950/memory_and_sync.md` §3); into a `SwizzledSharedLayout` with `max_phase` above 1 Triton
  swizzles the source instead, one `ds_bpermute_b32` per copy (S33). The 128- and 256-row kernels and the DSA 8-head
  kernels ([../attention.md](../attention.md) §3) XOR the global column with the consumer's swizzle, copy into a linear
  alias and restate the 16-byte runs with `gl.max_contiguous(gl.multiple_of(offsets, [1, 16]), [1, 16])`. Code and
  cost: case page §12, `../gluon/memory.md` §5, §9; the swizzle: `../gluon/layouts.md` §4. Untimed.
- **Read async-copied tiles with a plain `.load()`.** `load_shared_relaxed` makes Membar drop the barrier between that
  read and any async copy into the same buffer (S34, S36); on a straight-line test kernel a plain `.load()` compiled to the same waits and
  barrier. With
  the relaxed read, a K prefetch placed above `wait_group(0)` compiles ahead of the K reads with no `s_barrier` and can
  overwrite K while other waves read it (inferred; `../gluon/memory.md` §11). The case page's 96–256-row kernels read K
  and V with `.load()` after `wait_group(0)`, between two barriers (case page §5).
- **V through padded LDS.** The 16–64-row kernels store gathered V `[TILE, 256]` in the layout
  `gl.amd.cdna4.compute_efficient_padded_shared_layout(b_layout, [TILE, 256], gl.float8e4nv, is_k_contig=False)`
  returns and read it back as the P·V operand (`../attention.md` E13). Every producer staging V in LDS, padded or swizzled,
  reads it with gfx950's transposing `ds_read_b64_tr_b8` *(field, E8)* (`../../attention/lds.md` §1).
- **Cache bits are chosen per size** (V `.cg` at 32 and 64 rows, K `.cg` at 64; `.cs` / `.cg` / `.cv` / `.wt` on DSA
  partials and panels); without V's `.cg` at 32 rows or K's at 64 the call ran 0.6–2.0% faster *(field, E7)*: test them
  at your size (`../gluon/memory.md` §6, `../tuning.md` §11).

## 2. The gate and fp8 group quantization in the merge launch

The nine's finish merges the splits of a (row, head) ([../attention.md](../attention.md) §2), then applies the gate and
quantizes each 128-channel group while the merged values are in registers (an epilogue: case page §6; the case
page's Qwen3.5 kernels quantize in a fourth launch).

- **Give one wave whole groups,** so the amax reduces in registers; over two waves it takes an LDS round trip and an
  `s_barrier`.
- **Keep the reference's rounding points**: the attention output and the gated product round to bf16; the kernels
  also round the sigmoid and pass (`../attention.md` E3); without the two roundings the 32-row kernel passed but moved 2060 of
  65,536 fp8 codes (`../attention.md` E13). Quantization forms, clamp and bounds: `../numerics.md` §2.
- **Drop the bf16 `Gated` store when you copy the epilogue**: the nine write it and the host discards it (case page
  §6 and § Counter-signals).
- **The compiler kept the gate load first** in the 256-row finish wherever it was written: 0.98–1.00× (`../attention.md` E2).

## 3. The prologue

The first launch RMS-normalizes Q and K, applies mRoPE, writes K and V into the e4m3 pools and copies the gate, in
one-wave programs that each own one job of a row (the case page's: §7 and § Mechanism).

- **A head per wave or sub-wave**, so the RMS sum stays in the wave: `BlockedLayout([1], [64], [1], [0])` for one head,
  threads per warp `[heads_per_wave, 64 // heads_per_wave]` for 2 or 4.
- **Long jobs on low program ids.** In a 16384-program 1-D toy grid, 256 jobs 40× longer than the rest finished
  26.4–26.9% sooner on low ids (`../attention.md` E14); resident-at-once grids and the prologue itself were not tested.
- **NeoX partner by XOR:** channel c < 64 pairs with c ^ 32; a 64-value one-wave gather compiles to one
  `ds_bpermute_b32` (`../gluon/wave_ops.md` §5), and the case page's prologues keep the partner in the channel's own
  thread. `gl.gather` needs an index of the source's rank and returns the index's layout (S43): for a 2-D source,
  `gl.broadcast((columns ^ 32)[None, :], source)[0]`. With 4 heads per wave, pair the halves with `gl.amd.slice`,
  `split` and `join`; `gl.amd.slice` takes whole CTA tiles only (S45).
- **mRoPE axis from constants.** Frequency f reads `positions[1]` when `f % 3 == 1 and f < 33`, `positions[2]` when
  `f % 3 == 2 and f < 30`, else `positions[0]`; encode it as two `uint32` masks from `mrope_section` (as Python ints,
  0x92492492 written signed) or a `uint64` table of two-bit axis ids (case page §8).
- **The reference's rounding points.** The RMSNorm result rounds to bf16 before RoPE, unrotated channels included;
  the cache value is `gl.div_rn(x, scale)` rounded to bf16, then the fp8 store. Without one rounding or the other,
  948 or 1028 of 130,816 key bytes differ (`../attention.md` E13).
- **Prove every int32 index intermediate, not just the buffer size**: int8 `row * stride = 2^31 + 4096` wrapped and
  read a wrong value, while `buffer_load` returned zero out of byte range *(field, E17)*; stores and negative indices
  were not tested.
- **Drop the dead outputs when you copy one:** the bf16 K, and in some kernels a V copy, are never read.


## Evidence

Triton paths are `triton-lang/triton@c01b677` (tag v3.8.0). The E and S lines keep the ids they have on [../attention.md](../attention.md); a line both pages cite appears on both. "The ruler" is the one [../tuning.md](../tuning.md) §1 defines; Kineto read its kernel durations here, and the call times quoted are medians over replays; an "unmodified" kernel or arm is the kernel as [../attention.md](../attention.md) §6 describes it.

- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler, 3 alternated rounds per arm in each run, one GPU] Qwen3.5, `.cg` removed: V at 32 rows 44.3 → 43.4 and 44.1 → 43.5 µs, K at 64 rows 84.3 → 83.7 and 84.1 → 83.6 µs; noise floor not measured
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel run once on its own Triton cache, the cached `.amdgcn` and `.json` parsed; LDS liveness variants compiled without a GPU] producers of the 8 DSA and 9 Qwen3.5 kernels, each a single compiled variant with no spills: LDS bytes, VGPRs and AGPRs as in `../attention.md` §3 and §6 (DSA 64 heads at 8, 12, 16, 24 and 32 tokens 147,696 B / 150 with 22 AGPRs, 156,160 / 88, 156,160 / 94, 163,840 / 228, 157,696 / 214; DSA 8 heads at 32, 128 and 256 tokens 49,216 / 154, 79,872 / 199, 83,968 / 202; Qwen3.5 at 1–256 rows 4 warps each, 1,024 / 130, 1,024 / 130, 32,768 / 182, 34,816 / 125, 16,624 / 136, 33,264 / 188, 33,264 / 192, 69,632 / 147 with 63 AGPRs, 71,680 / 172); `ds_read_b64_tr_b8` 64, 32, 32, 32, 64 in the 8- to 32-token 64-head producers, 32, 16, 16 in the 8-head ones, 16, 32, 64, 64, 80, 64 in the Qwen3.5 ones at 8–256 rows, none at 1–4 rows; MFMA opcodes: `scale_f32_32x32x64_f8f6f4` with `f32_32x32x16_bf16` at 16–32 tokens and `f32_32x32x16_f16` at 12, `scale_f32_16x16x128_f8f6f4` with `f32_32x32x16_bf16` at 8, `f32_16x16x32_bf16` alone in the 8-head producers and the Qwen3.5 ones from 8 rows, with `f32_16x16x32_f16` in the 4-row one, none in the 1- and 2-row ones; the 24-token producer with `waves_per_eu` 2: 228 VGPRs, unset 222, 163,840 B either way; the 12- to 32-token 64-head producers 8 warps each, and the 24-token one at 165,888 B with P allocated before the second key reduction
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 runs for the 4-row kernel's branches at 2 and 8 rows, N=2 for the unmodified 2-row kernel against its replacement and for the 8- and 128-row group comparisons, N=6 at 256 rows; 4 pairs per run in a fixed A/B order, the ruler; ISA of the compiled launches] no same-size A/A, so no mean-difference uncertainty. GQA: at 8 rows the same kernel's branches, per-head over MFMA 1.975–2.019 (MFMA 27.74–28.11 against per-head 55.08–55.89 µs); at 2 rows MFMA over per-head 1.025–1.067; a replacement MFMA attention source over the unmodified 2-row kernel 0.988–1.005 (the merge changes too); every timed arm accurate. Commit groups, one over two: 8 rows 22.33–22.35 against 21.93–21.94 µs (about 1.019); 128 rows 138.9–139.2 against 118.7–119.2 µs (run means 1.167–1.169); 256 rows 1.102–1.108 over 6 runs and 24 pairs (the 4 runs of E5 on `../attention.md` among them). Compiled pre-QK waits: the 8-row kernel (its early-V switch on) `vmcnt(4)` with two groups and `vmcnt(0)` with one, no LDS-direct copy outstanding in either; 128 and 256 rows `vmcnt(8)` and `vmcnt(0)`, 8 and 0 copies outstanding
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, 64-element loads per dtype and index variant] bf16 and fp32 buffers of 2147500032 and 2147516416 bytes, index products 1073745920 and 536875008 elements: `gl.load` and `tl.load` with int32 and int64 indices match the reference; an int8 product of 2147487744 wraps to −2147479552 and returns 62 rather than the reference's −86; `buffer_load` with int32 and uint32 offsets returns zero at all three out-of-byte-range locations, in-range controls read data (toy Triton and Gluon kernels)
- E22 [2026-11, gfx950, Triton 3.8.0, N=1, the Qwen3.5 8-row kernel compiled for gfx950 without a launch, one constexpr changed at a time, the pre-QK wait read from the ISA] the Qwen3.5 8-row kernel: unmodified and with its early-V switch off the same ISA, `vmcnt(4)` with the 4 slot-prefetch loads and no V copy outstanding; with `PREFETCH_STAGE=1` or `0`, `vmcnt(4)` with the 4 V copies outstanding
- S33 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp:789 a swizzled direct-to-LDS destination makes the lowering swizzle the source, with `shuffleIdx` across lanes (:419); a masked copy has no branch only without `other` and with warp-uniform predicates (:848); with `other`, a branch (:859) and a store of `other` into LDS (:870)
- S34 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:71 `buffer_load_to_shared(dest, ptr, offsets, mask=None, other=None, cache_modifier="")`: 128 or 32 bits per lane, coalesced writes, a swizzle within a warp (:91-94); `commit_group` (:127); `wait_group(num_outstanding)`, until at most that many committed groups are outstanding (:137-140); `load_shared_relaxed` (:151) tags its load `ttg.amdg.syncedViaAsyncWait` (:164)
- S35 triton-lang/triton@c01b677:lib/Analysis/Membar.cpp:292 a barrier after an async wait unless a sync point follows before the next memory access
- S36 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MembarUtility.cpp:11 Membar drops the dependency between an async copy and a local load synced via an async wait on the same buffer, in either order
- S43 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:559 `gather`: equal ranks (:566), result in the index's layout (:579)
- S45 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py:12 `gl.amd.slice`: register-only, extent and offsets aligned to the layout's CTA tiling (:17-18)
