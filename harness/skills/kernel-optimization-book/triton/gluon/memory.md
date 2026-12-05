---
title: "Gluon on gfx950: moving data between HBM, L2, LDS and registers (Triton 3.8.0)"
kind: language-note
gens: [gfx950]
triton: 3.8.0
basis: source-semantics
sources:
  - triton-lang/triton@c01b677:third_party/amd/backend/compiler.py
  - triton-lang/triton@c01b677:python/triton/backends/compiler.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py
  - triton-lang/triton@c01b677:python/triton/language/core.py
  - triton-lang/triton@c01b677:python/triton/language/semantic.py
  - triton-lang/triton@c01b677:python/src/gluon_ir.cc
  - triton-lang/triton@c01b677:python/src/ir.cc
  - triton-lang/triton@c01b677:include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td
  - triton-lang/triton@c01b677:lib/Analysis/AxisInfo.cpp
  - triton-lang/triton@c01b677:lib/Analysis/Allocation.cpp
  - triton-lang/triton@c01b677:lib/Analysis/Membar.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp
  - triton-lang/triton@c01b677:third_party/amd/include/TritonAMDGPUToLLVM/MembarUtility.h
  - triton-lang/triton@c01b677:third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/AsyncUtility.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/BufferOpsEmitter.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MaskedOpsToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MemoryOpToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MembarUtility.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/TritonGPUToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp
  - cases/a8w8_gluon_n3072_n7168.md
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
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Moving data in a Gluon kernel on gfx950

How a Gluon kernel moves bytes between HBM, registers and LDS on gfx950 with Triton 3.8.0. "Compiled" results are
compile-only; timings are MI355X on the ruler ([../tuning.md](../tuning.md) §1; flush §6). Kernel labels (MM64-FP8,
MM256-FP8, MM64-FP4, MM256-FP4, DS256, DS512) are [../moe.md](../moe.md) §1's; the kernels are from
[../kernels/kernel_library.md](../kernels/kernel_library.md) §1. Layouts: [layouts.md](layouts.md); MFMA:
[mfma.md](mfma.md); asm: [wave_ops.md](wave_ops.md).

## 1. What to use when

| You need | Use | § |
|---|---|---|
| A tensor tile from global memory | `gl.amd.cdna4.buffer_load(base, offsets, mask)`: scalar base, int32/uint32 element offsets; Gluon does not turn `gl.load` into it | 2, 3 |
| A scalar, an index, per-program metadata | `gl.load(ptr + i)`, an `s_load` when uniform, but a rolled loop that also copies or stores turns it into `global_load_dword`; a constant-address-space pointer keeps it scalar *(field, E41)* | 13 |
| A tensor that can exceed 2 GiB from one base | 64-bit rebase of the scalar base, or a host gate to a pointer path | 3 |
| Bounds | buffer loads: a mask without `other` (masked lanes read 0); `gl.load` needs an explicit fill; fold masks on full tiles, row masks when the contiguous extent is in bounds | 4, 5 |
| 16-byte accesses | 16 bytes per lane in the layout, a base divisible by 16, offsets provably contiguous | 5 |
| A mostly read-once stream | `.cg` (same instruction as `.cs`): A/B per size, not a token-count rule *(field, E35)* | 6 |
| Bandwidth from a small grid | A/B bytes in flight; P×W×U is not a rate law *(field, E14, E42)* | 7 |
| A tile in LDS | `async_copy.buffer_load_to_shared`, or registers → `allocate_shared_memory` + `.store`; the LDS modes differed by 0.7–2.5% on a tile stream (descriptive, not an equivalence test) *(field, E16)* | 8 |
| A layout change | `gl.convert_layout`: lane moves with fewer than two register–lane transpositions go by DPP, `v_permlane` or `ds_bpermute`; others and any wave move through LDS ([layouts.md](layouts.md) §7) | — |
| A tile only its own wave reads (preshuffled weights) | load into the operand layout, no LDS (correct, not timed against LDS) | 8, 13 |
| Swizzled or padded LDS for a DMA'd tile | pre-swizzled global offsets into a linear `_reinterpret` view, or a padded layout | 9 |
| Load/MFMA overlap | a hand-written ring of commit groups (rolled for long K) | 12 |
| LDS reuse | separate allocations with `.load` get compiler barriers; `.index` arenas read with `load_shared_relaxed` need your own slot-lifetime barriers; neither alone guarantees race freedom | 10, 11, 12 |
| Programs that read the same data in one call | in the tested grids, ids congruent mod 8 shared an XCD; verify and A/B the remap | 14 |
| Independent counters and tickets | `sem="relaxed"` only when the atomic publishes or acquires no data. Atomics: [../moe.md](../moe.md) §6, [../numerics.md](../numerics.md) §8 | — |

## 2. What the compiler does and does not do for you

`gluon_to_ttgir` runs inliner, layout resolution, SCCP, CSE, canonicaliser, loop unroller, select/if combining,
warp-pipeline and warp-group passes, nothing else. Coalescing, the software pipeliner and buffer-op conversion of
"S" pointers belong to `make_ttgir`, the plain-Triton path (S1; [../gemm/small_m_gemm.md](../gemm/small_m_gemm.md)).
So in Gluon:

- **`gl.load`/`gl.store` stay pointer accesses** (`global_*`, or `s_load` when uniform, §13). The same masked copy compiled
  to `global_load_dwordx4` through `gl.load`, `buffer_load_dwordx4` through `tl.load` *(field, E32)*. Masked pointer
  accesses compiled with exec branches, masked buffer accesses without *(field, E36)*. Timed: a GDN state through
  `gl.load`/`gl.store` instead of buffer ops 8.79 → 8.81 µs *(field, E45)*, 1.2–2.8% slower at some cold inputs
  *(field, E43)*: close, not equal.
- **The offset tensor's register layout is the access pattern**; nothing re-coalesces it (§5).
- **No automatic `num_stages` pipeline**: Gluon loops compiled identically at `num_stages=1` and `3` *(field, E32)*. Write
  the prefetch (§12).
- **Membar still runs** with an AMD filter and places LDS barriers (S2; §11).

## 3. Buffer loads and stores: signature, addressing, the 2 GiB rule

| Call (Triton 3.8.0) | Notes |
|---|---|
| `gl.amd.cdna4.buffer_load(ptr, offsets, mask=None, other=None, cache=None)` | `ptr` a scalar pointer; `offsets` an int32/uint32 tensor in elements; `other` needs `mask`; the result has `offsets`' layout and `ptr`'s element type |
| `gl.amd.cdna4.buffer_store(stored_value, ptr, offsets, mask=None, cache=None)` | no `other`; `stored_value` must already have `ptr`'s element type |
| `gl.amd.cdna4.async_copy.buffer_load_to_shared(dest, ptr, offsets, mask=None, other=None, cache_modifier="")` | §8 |
| `gl.amd.cdna4.async_copy.global_load_to_shared(dest, ptr, mask=None, other=None, cache_modifier="")` | `ptr` a tensor of 64-bit pointers: no 2 GiB bound *(field, E4)*; 16 bytes per lane compiled, 8 bytes or a row-strided lane layout failed to legalize *(field, E28)* (S25; §5) |

The keyword is `cache=` on `buffer_load`/`buffer_store` (S4), `cache_modifier=` on `gl.load`/`gl.store` (S17, S18);
`gl.amd.cdna3` re-exports the same two (S3).

**What the hardware checks.** Each base becomes one descriptor with `num_records = 2^31 − 2` bytes; each lane sends
`offset × element bytes` in 32 bits; a masked lane sends `0x80000000` (S5). An access is out of range unless wholly below
`num_records`, each dword on its own; the base is not checked ([ISA §2](../../hardware/gfx950/memory_and_sync.md))
*(field, E4, E50)*. Hence:

1. **No tensor bound**: an unmasked `buffer_load` past a view returned the data behind it *(field, E4)*. Mask every access.
2. **Silent zeros, then aliasing**: out of range, loads read 0 and stores drop, no fault; an offset reaching 2^32 wraps
   onto the wrong element *(field, E4)*. Keep every lane's last byte below 2^31 − 2.
3. **The base is free.** Put wave-uniform origins (tile, expert, slot, split) into the scalar pointer, as the Qwen2-MoE
   router does, `Hidden += tile_m * BM * K + split * (K // SPLIT)` (mechanism:
   [../../gemm/datapath.md](../../gemm/datapath.md) §8) *(field, E29)*:
   - **Cast to 64 bits before the product can pass 2^31**: `x_ptr + e * (7168 * 2048)` with int32 `e` compiles to a
     wrapping `mul i32`; write `W + expert.to(gl.int64) * (N * (K // 2))` (MM256-FP4) and keep 32-bit offsets.
   - **Provably wave-uniform**: a program id, kernel argument, scalar `gl.load` or one-warp `gl.max` stays scalar; a
     4-warp `gl.max` made the `buffer_load` a waterfall loop. Pin such a value with an inline `v_readfirstlane_b32`
     first (DS256 at 256 tokens; [wave_ops.md](wave_ops.md) §6.4).
   - **A provable multiple of 16 bytes**: constexpr shapes or runtime ints the launch marks divisible by 16 (S16). With
     `X + slot * stride`, `stride` unmarked, a 16-byte bf16 load became 8 `buffer_load_ushort` and the async copy failed;
     marking it, or `gl.multiple_of(slot * stride, 16)`, gave `buffer_load_dwordx4`.

The K step can ride the base too (DS256's `REBASE` flag). Gate a pool that can outgrow the range on its **byte**
extent against `2**31 - 2` on the host, with another path above it (64-bit rebase per slot, `gl.load`,
`global_load_to_shared`) *(field, E4)*; host gate example: [cases/gated_attention_gluon](../../cases/gated_attention_gluon.md) §11.

- **Constant offsets**: a constant rode the 12-bit `offset:` immediate at 256 bytes, cost a register at 4096, and `+2047`
  bf16 elements split 16-byte loads into 2-byte ones *(field, E29)*. Keep constant steps multiples of 16 bytes,
  under 4096.
- **Index math in uint32**: power-of-two `//` and `%` need sign fix-ups in int32 (28 VALU against 22 after
  `.to(gl.uint32)`; `gl.assume(tile >= 0)` did nothing) *(field, E29)*. Convert only values non-negative by construction.
- **`buffer_store` does not convert** (`gl.store` does, S8): write `acc.to(gl.bfloat16)`; fp32 through a bf16 pointer fails
  "'amdg.buffer_store' op failed to verify that value element type matches the pointed type of ptr" *(field, E6)*.

## 4. Masks, `other`, sentinels

| Access | A mask costs | `other` adds |
|---|---|---|
| `buffer_load` | one offset select per vector, no branch (S5) | a select per 32-bit word, `other=0` included: 1 → 5 `v_cndmask` for one 16-byte vector *(field, E6)* |
| `buffer_load_to_shared` | the same for a non-replicated tile; redundant-thread predication can add a branch | a branch around each copy and a `ds_write_b128` of `other` (S10): 59 → 103 instructions on a u8 `[64, 256]` copy *(field, E6)* |
| `gl.load`, `gl.store` | a conditional branch for a non-constant mask (S9); none for constant-true *(field, E6)* | — |

Masked lanes of a buffer load already read 0: write `buffer_load(ptr, offs, mask)`, and pass `other` only for a non-zero
fill such as unit e8m0 scales (`other=127`, or `2139062143` for a word of four). A passed `other` is selected in (S10)
unless the mask folds to constant `true` *(field, E30)*. How kernels avoid paying for bounds:

- **Masks that fold on full tiles**, with the token count a `gl.constexpr`: `((row[:, None] < M) | (M % ROWS == 0))`, or
  `None if FULL else mask`. With a runtime `M` the mask and the `gl.load` branch stayed *(field, E30)*.
- **Clamp reads, mask only the store** (for `M > 0`, other dimensions in bounds):
  `read_rows = rows if M % BM == 0 else gl.minimum(rows, M - 1)`.
- **Offset sentinels, 1-byte data only**: DSA gives invalid KV slots the offset `-2147483648`
  (`gl.where(selected >= 0, selected * KV_ROW, -2147483648).to(gl.int32)`), out of range unsigned, so fp8 gathers need no
  mask. For 2- or 4-byte elements the 32-bit multiply makes it 0 (S5) and lanes read element 0: use a mask.

## 5. Vector width and contiguity

A buffer access moves `min(16 bytes, contiguity × element bytes)` per lane; contiguity is the minimum of the offsets'
provable contiguity/alignment, the layout's per-thread run and the base's divisibility (S14), capped by the mask's
constancy along the contiguous dimension (S10, S15). `offs < n` is constant over `gcd(contiguity, divisibility of offs,
divisibility of n)` (S15), and a launch marks an int divisible by 16 only when it is (S16):

```python
@gluon.jit
def copy_masked(x_ptr, y_ptr, n, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])  # 8 bf16 = 16 bytes per lane
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    x = gl.amd.cdna4.buffer_load(x_ptr, offs, mask)
    gl.amd.cdna4.buffer_store(x, y_ptr, offs, mask)
```

For bf16 it compiles to one `buffer_load_dwordx4` and `buffer_store_dwordx4` per lane when `n % 16 == 0` at launch, and
to 8 `buffer_load_ushort` and 8 `buffer_store_short` otherwise; `gl.load` narrows the same way *(field, E32)*. A row mask
kept `buffer_load_dwordx4` *(field, E6)*: mask rows, keep the contiguous extent a constexpr multiple of the vector, give
full tiles an unmasked path.

Axis analysis (S15) loses contiguity through XOR and `//` (unless by 1), takes an unmarked runtime int's divisibility as
1, keeps it through `%` by a constant and through a row-constant `gl.where` *(field, E32)*. Restate only what is lost with
`gl.max_contiguous(gl.multiple_of(offsets, [1, V]), [1, V])` (S17), V the true aligned run (16 for fp8 chunks, 8 for
bf16; [layouts.md](layouts.md) §6.1). **Both are unchecked promises** (S18): an overstated V loaded wider and read wrong
values *(field, E32)*.

An async copy depends on these proofs: Triton 3.8.0 lowers CDNA4 direct-to-LDS only at 128 and 32 bits per lane, not
the ISA's 8-, 16- and 96-bit forms (S20; [ISA §3](../../hardware/gfx950/memory_and_sync.md)), and a copy whose provable vector is narrower than its layout's run,
or whose lanes do not write `dest` in order (S14, S25), fails with `LLVM Translation failed for operation:
builtin.unrealized_conversion_cast` (a runtime stride of unknown divisibility; lanes walking rows 64 bytes apart)
*(field, E28)*.

## 6. Cache modifiers: the bits, and what they bought

Valid strings: loads `.ca .cg .cs .cv`, stores `.wb .cg .cs .wt`; anything else raises `ValueError` (S8). Bits on gfx950
(S14, checked in ISA *(field, E8)*) and a 1 GiB bf16 stream, 2048 programs × 4 warps, GB/s over 3 runs *(field, E9)*:

| Op | String | `buffer_*` bits | `global_*` bits | Stream, `buffer_*` | Stream, `gl.*` |
|---|---|---|---|---|---|
| load | none, `.ca` | none | none | 6009–6019 | 5986–6005 |
| load | `.cg`, `.cs` | `sc0 nt` | `nt` | 6796–6837 | 6771–6804 |
| load | `.cv` | `sc0 sc1` | `sc0 sc1`, then `s_waitcnt vmcnt(0)` after each load | 6013–6018 | 6008–6016 |
| store | none, `.wb`, `.cg` | none | none | 5793–5889 | 5768–5855 |
| store | `.cs` | `sc0 nt` | `nt` | 5456–5510 | 5404–5473 |
| store | `.wt` | `sc0 sc1` | `sc0 sc1`, then `s_waitcnt vmcnt(0)` after each store | 5822–5879 | 5721–5775 |

On the pointer path `.cv` and `.wt` serialise every access; buffer ops set the bits without waits. With each program on
its own contiguous 512 KiB, `.cs` cut store bandwidth 5.5–7.2% and `.wt` `gl.store`'s 0.4–1.7% *(field, E9)*; the
launch shape moves these: with programs sweeping the tensor together `.wt` made `gl.store` 1.4× faster and cost
`buffer_store` 1.1–2.3% *(field, E51)*.

**What ran before the kernel.** The ruler's flush reads 1 GiB inside the graph before each call and writes only sums
([../debugging.md](../debugging.md) §11) *(field, E37)*. After such a flush `nt` gained about 4–12% on 64 MB–1 GiB streams
(eager launches); on a hot cache the sign varied by probe order; none of these probes is the ruler's flush under graph
replay *(field, E11)*.

**In kernels** `.cg` effects ranged from none to 17%, both signs: read-once MM64-FP4 at 256 tokens lost 2.6–3.5% without
it, re-read MM256-FP4 at 16384 tokens lost 17% with it *(field, E12, E35)*; all rows: [../tuning.md](../tuning.md) §11.
Kernel sources key the hint on reuse (DS512's 2048-token kernel keeps `.cg` on gate-up weights only up to 1536 tokens; MM256-FP8 drops it per
job for experts with more than `BM` routes via bit 24 of a job descriptor,
`packed |= gl.where(count[:, None] > BM, 1 << 24, 0)`;
[cases/fp8_moe_gluon_dim3072](../../cases/fp8_moe_gluon_dim3072.md) §4).

**A/B the hint a kernel already has too.** Flipping it won at 4 of 12 sizes; removing `.cs` from a GEMM output cost
1.7–1.9% at one m and gained 0.1–0.7% at another *(field, E12, E35)*; C-tile policy:
[../../gemm/epilogue.md §5](../../gemm/epilogue.md). Report a same-window A-vs-A control: three-run spreads were 0.4–3.2%
(5.9% over 8 runs on one GEMM) *(field, E13)*, up to 3.5% with rocprofiler-sdk *(field, E47)*.

## 7. Bytes in flight: measured scope, not a universal predictor

A 1 GiB `.cg` read stream (GB/s, 3 runs), each lane keeping U 16-byte loads in flight (`[U, 2048]` bf16 tile per step in
`BlockedLayout([1, 8], [1, 64], [1, 4], [1, 0])`; code: [../tuning.md](../tuning.md) §4):

| Programs | 1 warp, U=1 | 4 warps, U=1 | 8 warps, U=1 | 4 warps, U=2 | 4 warps, U=4 | 4 warps, U=8 |
|---|---|---|---|---|---|---|
| 256 | 654–658 | 2243–2294 | 3889–3929 | 3871–3917 | 5697–5756 | 7129–7167 |
| 512 | 1205–1208 | 3871–3879 | 6206–6229 | 6287–6333 | 7079–7126 | 7073–7107 |
| 1024 | 2159–2202 | 6101–6115 | 6770–6803 | 6765–6851 | 6900–6962 | 6354–6387 |
| 2048 | 3725–3750 | 6674–6684 | 6728–6794 | 6497–6521 | 6591–6628 | 6981–7039 |

*(field, E14)* In the table's U ≤ 8 configurations equal nominal bytes in flight were within 10.4%: about 1/2/4/≥8 MiB gave 2.2–2.3/3.7–3.9/5.7–6.3/6.4–7.2
TB/s here; a U=16 small-grid arm ran at about half rate. **Nominal P×W×U KiB is not sufficient**: in another
implementation one-warp small grids reached only 0.760–0.888× their level medians at 3–6 MiB, and 192×1×16 0.678× of
384×4×2 at 3 MiB *(field, E42)*. Do not carry either to a small-call kernel without measuring.

**Split × depth does not determine call time at 1–256 tokens.** On the Qwen2-MoE router at 256 tokens equal products
4×2, 8×1, 2×4 took 1.000×, 1.033×, 1.260×; moving splits either way lost on several kernels, with counterexamples
*(field, E38, E48)*. Choosing them: [../tuning.md](../tuning.md) §3, §4.

## 8. Getting a tile into LDS

On a 64×64 bf16 tile stream async copy, registers → `.store` → `.load`, and registers only ran within 1.4–4.8% of each
other and 0.99–1.04× a plain `gl.load` stream *(field, E16)*, what async copies buy in a kernel not isolated; with fewer programs or smaller tiles async fell behind
([../attention.md](../attention.md) §7). `allocate_shared_memory(..., value)` allocates and stores in one op (S17, S26).

**Direct to LDS.** `buffer_load_to_shared` lowers to one `buffer_load_dwordx4 … offen lds` per 16 bytes per lane (S5,
S25); `commit_group()` closes a group, `wait_group(n)` waits until at most `n` committed groups of this wave are
outstanding (S10):

```python
@gluon.jit
def copy_tile(x_ptr, y_ptr, stride, BM: gl.constexpr, BK: gl.constexpr):
    copy: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])  # 16 B per lane, 8 lanes per 128 B row
    rows = gl.arange(0, BM, gl.SliceLayout(1, copy))
    cols = gl.arange(0, BK, gl.SliceLayout(0, copy))
    offs = rows[:, None] * stride + cols[None, :]  # stride marked divisible by 16 at launch ("D")
    tile = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(tile, x_ptr, offs)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(0)  # the only thing that waits for the copy
    gl.amd.cdna4.buffer_store(tile.load(copy), y_ptr, offs)
```

At BM = BK = 64, 4 warps: 2 `buffer_load_dwordx4 … lds`, `s_waitcnt vmcnt(0)`, `s_barrier`, 2 `ds_read_b128` *(field, E28)*.
Rules:

- **Lanes write LDS in order**: lane i of an x4 instruction writes byte 16·i of its 1 KiB
  ([ISA §3](../../hardware/gfx950/memory_and_sync.md)); the copy layout must hand each lane those 16 bytes (swizzled or
  padded destinations: §9), 128 or 32 bits per lane (S20).
- **Wait before every read of a copied slot**: neither `s_barrier` nor `.load` waits for a copy; without `wait_group`
  the kernel read stale LDS *(field, E28)*.
- **Commit every copy before waiting on it**: an uncommitted copy was not waited for even by `wait_group(0)`, despite the
  docstring (S25) *(field, E28)*.
- **Copies complete in order with other vector-memory accesses** (S25): a scale load issued after a copy waits for the
  copy too *(field, E28)*. Loading scales before the DMA is an A/B candidate; the timed test gained nothing.
- No `other` on copies (§4). DMA costs and prefetch: [../../gemm/datapath.md](../../gemm/datapath.md) §5, §7.

The 8-token Qwen2-MoE router's async copy against `gl.load` + LDS conversion *(field, E18)*: 8.45 → 8.45 µs *(field, E2)*;
the bundle made no difference, the staging alone untested.

## 9. LDS destinations: swizzled, padded, transposed

**Swizzled: pre-swizzle the global side.** A DMA cannot scatter lanes in LDS, so a copy into a `SwizzledSharedLayout` with
`max_phase > 1` makes the compiler swizzle the source, one `ds_bpermute_b32` per copy instruction (S10) *(field, E19)*.
Library kernels XOR the global offsets and copy into an unswizzled view instead. The layout stores (row, c) at column
`c ^ ((row // per_phase) % max_phase * vec % width)` (S47), so the lane filling LDS column `c` takes global column
`c ^ ((row // per_phase) % max_phase * vec)` when `max_phase × vec` fits the row *(field, E19)*. **A wrong multiplier
compiles and loads the wrong chunks** (delivered example: [cases/gated_attention_gluon](../../cases/gated_attention_gluon.md)
§12). Why swizzle: LDS-bound, a row-major 64×64 bf16 MFMA operand ran at 0.46–0.59 of the XOR rate; padding kept B
within 3% and A at 0.86–0.96; with 32×32×16 operands padded A ran 1.34 of XOR, so measure per instruction shape
*(field, E20, E52)*. `gl.bank_conflicts` aborted on AMD *(field, E20)*. Choosing: [layouts.md](layouts.md) §4, §5;
[../../patterns/lds_bank_conflicts.md](../../patterns/lds_bank_conflicts.md). In one GEMM at m = 16 XOR changed nothing
*(field, E15)*; whether its reads conflicted without it was not measured.

**Padded.** `gl.amd.cdna4.compute_efficient_padded_shared_layout(dot_operand_layout, shape, dtype, is_k_contig=True)`
returns a `PaddedSharedLayout` or `None`; it returned `None` for 130 of 900 combinations, e.g. A with rows ≤ MFMA M
*(field, E39)*; packed fp4 passes `gl.uint8` (S3). DMA width is capped at `min_interval / 64` elements per lane (S14).
Split `offset_bases`: first log2(16 / element bytes) for one lane's 16 bytes, next 6 for lanes, next log2(num_warps) for
waves, rest for registers. Helper layouts with tile bytes ≥ 1024 × num_warps compiled to pure DMA and read back bitwise;
smaller tiles failed to compile *(field, E39)*. Code: [cases/moe_router_experts_gluon_dim4096](../../cases/moe_router_experts_gluon_dim4096.md)
§4; `None`: [layouts.md](layouts.md) §4, §6.4.

**Transposed reads.** bf16 `[64, 64]`, `instr_shape [16, 16, 32]`: A `[M, K]` → `ds_read_b128`; B `[K, N]` as
`DotOperandLayout(1, …)` → `ds_read_b64_tr_b16`; B `[N, K]` via `.permute((1, 0))` → `ds_read_b128`; fp8 B `[K, N]` →
`ds_read_b64_tr_b8` *(field, E22)* (S29). K-contiguous B takes half the instructions; LDS-bound the transposing read cost
no extra time *(field, E20)*. Lane maps: [../../gemm/datapath.md](../../gemm/datapath.md) §9,
[../../attention/lds.md](../../attention/lds.md) §1.

## 10. LDS allocation, views, reuse, budget

Views on a `shared_memory_descriptor` (S17, S26): `.index(i)` (int32, runtime allowed), `.slice(start, length, dim=0)`
(Python ints, tracked by Membar), `.permute`, `.reshape`, `._reinterpret(dtype, shape, layout)`, `.load`, `.store`,
`.gather`, `.scatter`, `._keep_alive()`.

**Rings.** A static ring is a tuple of allocations, `bufs = ()` then `bufs += (...,)` (a list with `.append` failed
*(field, E23)*), indexed in `gl.static_range` ([../tuning.md](../tuning.md) §10); a runtime slot needs one `[SLOTS, ...]`
allocation and `.index(i)`, in the rank-2 layout of one slot ([layouts.md](layouts.md) §4). **Membar tells `.slice`
subviews apart, not `.index` slots** (S30): copies into two `.index` slots got a barrier, two `.slice` halves none
*(field, E23)*.

**Reuse.** `_reinterpret` retypes a dead buffer; allocate late, since the allocator overlaps buffers whose live ranges do
not meet. Liveness is use-based (S32). A `convert_layout` scratch laid over a dead buffer costs a barrier: keeping the
buffer alive removed one `s_barrier` for twice the LDS *(field, E23)*.

**Budget.** 160 KiB per CU (S20), and per workgroup: a 167936-byte kernel compiled, then failed at launch; read `shared`
in the metadata first ([../debugging.md](../debugging.md) §2, §4). LDS is allocated in 1280-byte blocks
([../../hardware/gfx950/memory_and_sync.md](../../hardware/gfx950/memory_and_sync.md) §4): workgroups per CU ≤
⌊163840 / (⌈LDS / 1280⌉ · 1280)⌋ (estimated), not ⌊163840 / LDS⌋; 49152 bytes gives 3 whatever `waves_per_eu` says
*(field, E24)*.

## 11. Synchronisation

**What Membar inserts** (local only, S30): a barrier between conflicting LDS accesses of `.store`, `.load`,
`allocate_shared_memory(value)` and async copies, and one after a `wait_group` unless a sync point follows (S30, S34).
**That barrier orders instructions but does not wait for a copy's data**: a `.load` with no `wait_group` compiled to
`s_barrier` + `ds_read_b128` with no `vmcnt` wait *(field, E28)*. Nothing for global memory, nothing between an async copy
and a `load_shared_relaxed` of the same buffer.

**`load_shared_relaxed`: the write-after-read is yours.** The AMD filter drops the dependency between it and any async
copy of the same buffer, and LLVM may move a refill ahead of it (S25, S35): compiled, a relaxed read then a refill of
the same slot issued the refill first; a `gl.barrier()` restored the order *(field, E23)*. It only saves the barrier
Membar puts between `.index()` slots of one allocation (3 against 2 `s_barrier`; with separate allocations both compile
the same) *(field, E30)*. Read with `.load` by default; relaxed only for `.index()` slots, then order each refill after
the slot's last read: `gl.barrier()`, ring slack (§12), or in a one-wave kernel (where `gl.barrier()` only orders the
compiler) an inline `s_waitcnt lgkmcnt(0)` with a `~{memory}` clobber (MM64-FP8's router:
[cases/fp8_moe_gluon_dim3072](../../cases/fp8_moe_gluon_dim3072.md) §6; [wave_ops.md](wave_ops.md) §8). On MI355X a DMA's
LDS write did overtake an earlier `ds_read` of the same wave, in one-wave rings with slow, bank-conflicted reads and no
`lgkmcnt` wait between ([../gemm.md](../gemm.md) §5).

**`gl.barrier()`** is a `ttg.barrier` over every address space (S17, S37), lowered to fence, `s_barrier`, fence (S29):
with 4 waves `s_waitcnt lgkmcnt(0)` + `s_barrier`, **no `vmcnt` wait**, so async copies and global loads stay in flight;
with 1 wave no `s_barrier` (S1) *(field, E23)*. A cross-wave exchange in rounds avoids write-after-read barriers with a
constant `.slice` per round (4 against 7 `s_barrier` *(field, E23)*); MM64-FP4's top-k:
`values_shared.slice(slot * 4, 4).store(local_value)`, `gl.barrier()`, then
`async_copy.load_shared_relaxed(values_shared.slice(slot * 4, 4), layout)`.

**Global memory inside a CTA.** Membar ignores it: waves overwriting what others read need their own `gl.barrier()`.
*(field, E40)* In a delayed-reader probe, without it 1911–2000 of 2000 launches were wrong, with it 0. A `gl.store` of a wave-replicated layout is
issued by one thread per element (S10). **Raw `vmcnt` waits** (DSA's inline `s_waitcnt vmcnt(N)` per panel) go stale
silently when the instructions after a copy change; `wait_group` recounts *(field, E23)*: prefer one commit group per
panel ([wave_ops.md](wave_ops.md)).

## 12. Software pipelining by hand

**One slot per K group.** With `PREFETCH` groups committed ahead of group g, `wait_group(PREFETCH - 1)` lands g (count by
replaying the issue order, §8). On the n = 3072 fp8 GEMM at m = 16, depth 5 → 3 took 4.23 → 4.85 µs; 7 gained nothing
*(field, E15)*; at m = 64, 4 → 6 0.994–0.996× *(field, E49)*; shallower lost (4 → 2 1.77–1.78×) *(field, E44)*. Depth per
size: [../gemm.md](../gemm.md) §5.

**A ring of reused slots: a refill must not overtake its slot's reads.** With `.load`, Membar enforces it and ring size
sets the cost: `SLOTS = PREFETCH` put a barrier between each read and refill (10 against 6), `SLOTS = PREFETCH + 1`
reuses the `wait_group` barrier *(field, E30)*. With relaxed reads, count the barriers yourself: a refill after the step's
reads needs one spare slot (without it the refill was issued before the reads *(field, E30)*); one at the top of the
step needs two, `DEPTH = AHEAD + 2` (the 256-token router, `AHEAD` 2; `AHEAD` 1: 10.01 → 11.28 µs *(field, E15)*), or a
`gl.barrier()` before the refill. Ring: [cases/moe_router_experts_gluon_dim4096](../../cases/moe_router_experts_gluon_dim4096.md) §5.

**A rolled ring for long K** keeps code small ([../gemm.md](../gemm.md) §3). **`wait_group(n)` takes a Python int** (S4): a
runtime `n` fails with "create_async_wait_group(): incompatible function arguments" *(field, E34)*. Shape (the 2232-token
router): one `[STAGES, …]` allocation per operand; a static prologue of `STAGES - 1` committed groups; a `range` over
blocks of `gl.static_range(UNROLL)` steps, each refilling slot `(tile + STAGES - 1) % STAGES`, committing, waiting
`STAGES - 2`, `gl.barrier()`, reading slot `(tile + 1) % STAGES` relaxed and multiplying the previous step's operands;
unrolled leftovers; a static drain waiting `STAGES - 3 - tail`. An fp8 GEMM so written compiled to 325 instructions
against 1417 unrolled; a scale `gl.load`ed at its group added `vmcnt(0)` before the fold *(field, E34)*.

**Register look-ahead.** Operands loaded straight into the operand layout (§13) need no LDS; MM64-FP8 rotates up to three
K steps' operand tuples as loop-carried values ([cases/fp8_moe_gluon_dim3072](../../cases/fp8_moe_gluon_dim3072.md) §5).
Depth is per token count: at 4 tokens one tuple fewer took 1.0368× and one more 1.0155× ([../tuning.md](../tuning.md)
E51); the second tuple cost 16–24 VGPRs *(field, E34)*.

## 13. Weight and scale streaming

**Preshuffled weights straight into the operand layout.** Compute the 16×16-preshuffled offset ([mfma.md](mfma.md) §7)
with index vectors in slices of the B operand layout: the loaded tensor is the MFMA operand, 16 bytes per lane, no LDS
([layouts.md](layouts.md) §6.3). MM64-FP4 at 4096 tokens sends shared A through LDS and keeps B wave-private.

**Scales.** Load packed bytes as words through a `uint32` pointer and shift (a masked word reads `0x7F7F7F7F`), before the
copies they would wait behind (§8). An `s_load` counts in `lgkmcnt` ([ISA §1](../../hardware/gfx950/memory_and_sync.md)).
**Do not infer a rolled loop's addressing from textual order**: a rolled body with a copy or store compiled uniform
loads to `global_load_dword` even when written first; a load-only loop or a constant-address-space pointer kept `s_load`
*(field, E29, E34, E41)*. That pointer: `gl.inline_asm_elementwise("", constraints="=s,0", args=[WS.to(gl.uint64)],
dtype=gl.uint64, is_pure=True, pack=1)`, then `.to(gl.pointer_type(gl.float32, 4))` (the cast alone fails)
*(field, E34)*. Stage a per-group table in LDS, one `gl.barrier()` (else Membar puts one in the loop), and `.gather` group
`step` (S17): `scale_smem.gather(step * BM + gl.arange(0, BM, gl.SliceLayout(1, mma)), 0)`. Not `.index(step)`: a 2-D
table stored from registers has a rank-2 layout ([layouts.md](layouts.md) §4) *(field, E34)*.

## 14. XCD and L2 locality

gfx950 deals workgroups round-robin over 8 XCDs with separate L2s: program `i` on XCD `i % 8` on the default stream; on a
created stream (as graph replays use) `(i + c) % 8` with c set per process, so programs congruent mod 8 still share an XCD
*(field, E25, E46)* ([../../gemm/schedule_and_locality.md §2](../../gemm/schedule_and_locality.md)). After a 1 GiB read
flush, 8 programs reading one chunk finished 1.8–2.1× sooner congruent mod 8 than consecutive *(field, E25)*. **The flush
removed cross-call reuse** of 16–128 MB buffers (0.997–1.009× against an unread buffer *(field, E37)*): exploit reuse within one call. A
remap must be a bijection for every launched grid, like [../gemm/small_m_gemm.md](../gemm/small_m_gemm.md) §3's, which
compiles in Gluon *(field, E25, E33)*. DS256's router above 4096 tokens walks `GROUP = 8` row tiles per column
([cases/mxfp4_moe_gluon_dim6144](../../cases/mxfp4_moe_gluon_dim6144.md) §8); the n = 7168 GEMM's m = 64 permutation
changes no reuse (inferred) nor, measured, the time *(field, E25)*.

## 15. Epilogue stores

Round first, exchange through LDS to 16 contiguous bytes per lane, store with the buffer op (the n = 3072 fp8 GEMM for
m = 128: [cases/a8w8_gluon_n3072_n7168](../../cases/a8w8_gluon_n3072_n7168.md) §12; `out_layout`
`BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])`). From `AMDMFMALayout(4, [16, 16, 32], transposed=True)` fp32 stores 16
bytes per lane directly and bf16 8; `transposed=False` 4 and 2. A `gl.convert_layout` to `out_layout` does the exchange in
a compiler-chosen buffer with 2-byte LDS accesses from `transposed=False` *(field, E33)*; write it yourself to choose the
layout. Not timed against the direct store ([layouts.md](layouts.md) §6.6), nor `.wt` (§6) *(field, E9, E51)*.

## Evidence

Triton paths are `triton-lang/triton@c01b677`. "The ruler" is [../tuning.md](../tuning.md) §1's.

- S1 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:327 `gluon_to_ttgir` 327-348 (unroll 337, warp pipeline 339); `make_ttgir` 260-325 (coalesce 269, `num_stages` 288-289, buffer-op conversion 303-312); Gluon takes `gluon_to_ttgir` 584-589; "S" → `tt.pointer_range` 211-240; async copy on for gfx950 32-33; `make_llir` warp-pipeline conversion 357; flat work-group size 460
- S2 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/TritonGPUToLLVM.cpp:111 Membar with `membarFilter` in the lowering (111-116)
- S3 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py:12 re-exports the buffer ops; `compute_efficient_padded_shared_layout` 121-163 (`None` 139-143)
- S4 triton-lang/triton@c01b677:python/src/gluon_ir.cc:1097 `create_buffer_load(type, ptr, offsets, mask, other, cache)`, `create_buffer_store` 1104; commit and wait builders 727-736, the wait taking an `int num` (733)
- S5 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/BufferOpsEmitter.cpp:104 `num_records` = INT_MAX − 1; select unless `other` is a zero constant 121-122; DMA via async LDS intrinsic 126-149; 32-bit byte offset, masked lanes INT_MAX + 1 280-283
- S8 triton-lang/triton@c01b677:python/triton/language/semantic.py:922 cache strings (922-950); `store` casts to the pointee type 1243
- S9 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MaskedOpsToLLVM.cpp:81 constant-true mask → straight load, else a branch (81-109); stores the same (151-171)
- S10 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp:263 mask alignment caps `vec`; `other` packed per vector 697-705; swizzled `dest` → source swizzling 788-803; DMA `other` → branch + LDS store 840-874; redundant-thread store predicate 1646-1657; `async_wait` → `wait.asyncmark n` 2412-2431; commit → `asyncmark` 2503-2505
- S14 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp:716 contiguity = min(per-thread run, offset alignment, base divisibility), vector size 758-763; `canLoadDirectToLDS` 817-891: padded DMA cap 820-831, a provable vector below the per-lane run into LDS 868, unsupported width 879, lanes not writing in order 885; pointer-op flags 290-337; buffer `aux` bits 456-506
- S15 triton-lang/triton@c01b677:lib/Analysis/AxisInfo.cpp:841 contiguous `<` splat: constancy gcd(contiguity, divisibility, divisibility) (841-856); mask alignment = constancy 1446-1455; `//` contiguity 1 unless by 1 418-425; `%` by a constant gcd(contiguity, divisibility, divisor) 488-510; a tensor-condition select gcd of both branches and the condition's constancy 964-967; XOR no contiguity rule 994-1016; a function argument's divisibility 1 unless `tt.divisibility` 1309-1336
- S16 triton-lang/triton@c01b677:python/triton/backends/compiler.py:78 "D" = divisibility 16, for ints with `arg % 16 == 0` (78-86)
- S17 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py:128 `tl` re-exports (`load` 128, `max_contiguous` 131, `multiple_of` 135, `store` 144); descriptor `gather` 358, `slice` 446, `index` 464, `permute` 478, `reshape` 492, `_reinterpret` 507, `_keep_alive` 527; `allocate_shared_memory` 613; `barrier` 703
- S18 triton-lang/triton@c01b677:python/triton/language/core.py:3308 `multiple_of`, `max_contiguous` 3335: hints; `load` 2479, `store` 2560
- S20 triton-lang/triton@c01b677:third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp:202 CDNA4 DMA widths 128 and 32 bits, 8, 16 and 96 disabled (202-204); LDS 160 KiB 144-145; transpose-read parameters 161-185
- S25 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:71 `buffer_load_to_shared` (in-order completion 77-80; 128/32 bits, coalesced, warp-local swizzle 91-94); `global_load_to_shared` 16-29, its conditions 31-39; `wait_group` docstring 137-141; relaxed-load attribute 164-168
- S26 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:252 `allocate_shared` with a value is one `local_alloc` (252-262); `slice` needs ints 411-414; `index` takes an int32 425-428
- S29 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MemoryOpToLLVM.cpp:476 CDNA4 `ds_read_tr16_b64`/`ds_read_tr8_b64` (476-486); barrier: release fence, `s_barrier`, acquire fence 720-736
- S30 triton-lang/triton@c01b677:lib/Analysis/Membar.cpp:23 only `memdesc_subslice` offsets tracked, else overlap (23-49); barriers are `AddrSpace::Local` 241-245; after a wait unless a sync point follows 269-298; on conflicts 381-385
- S32 triton-lang/triton@c01b677:lib/Analysis/Allocation.cpp:419 live ranges from MLIR `Liveness` over all uses (419-436)
- S34 triton-lang/triton@c01b677:include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td:47 `async_wait` "without synchronising CTA execution" (47-55)
- S35 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MembarUtility.cpp:11 async copy ↔ synced local load filter (11-53); single-buffer warning in MembarUtility.h:9-28; synced local loads put in a no-alias scope against the async copies in AsyncUtility.cpp:117-137, copies tagged in LoadStoreOpToLLVM.cpp:854-855, 864-865
- S37 triton-lang/triton@c01b677:python/src/ir.cc:1853 `create_barrier` → `BarrierOp(AddrSpace::All)` (1853-1856)
- S47 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:83 swizzled shared layout: row basis `(vec * ((row / perPhase) % maxPhase)) % numCols` (76-84)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), 4 alternated A/B rounds] Qwen2-MoE router at 8 tokens with its async-copy condition `ROWS <= 8` changed to `ROWS <= 0` (hidden states by `gl.load` and a conversion through LDS instead of an async copy): 8.447 → 8.450 µs (time ratio 1.000), speedup 1.186 → 1.178 (B/A 0.993); B accurate, max abs error 0.030 of 11.7 (Qwen2-MoE router at 8 tokens)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the 2 GiB-range runs N=2), GPU runs with values read back] an unmasked `buffer_load` of offsets 64–79 of a 64-element view returned 64.0–79.0, ISA `s_mov_b32 s2, 0x7ffffffe`; fp32 loads at byte 2^31 to 2^32 − 4 returned 0 and stores there were dropped, no fault; an offset reaching 2^32 wrapped onto the wrong element; 1-byte loads read data at 2^31 − 3 and below, 0 from 2^31 − 2; 1 KiB at byte 2^31 + 4096 of a 3 GiB tensor read 0 by `buffer_load` from the base, its data through a 64-bit rebased base or `gl.load`; `global_load_to_shared` copied the 4 KiB at 2^31 + 8192 where `buffer_load_to_shared` read 0 (test kernels on buffers up to 3 GiB)
- E6 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] fp32 `buffer_store` through `*bf16` fails the verifier, `.to(gl.bfloat16)` or `gl.store` compiles; one 16-byte fp32 vector: 1 `v_cndmask` with the mask, 5 with `other=0` or `other=1`, no branch; u8 `[64, 256]` copy, wait, read, store: 47 instructions unmasked, 59 with the row mask, 103 with mask and `other` (4 `s_cbranch_execz`, 4 `ds_write_b128`); masked `[64, 64]` bf16 copy through `gl.load`/`gl.store`: 6 `s_and_saveexec_b64`, none unmasked or through buffer ops; a row-masked `[64, 16]` fp32 tile: 1 `buffer_load_dwordx4` (test kernels)
- E8 [2026-11, gfx950, Triton 3.8.0, N=2, compile-only] the cache bits of each string on `buffer_*` and `global_*` loads and stores, 20 hints, all as in the §6 table; `.cv`/`.wt` `gl.load`/`gl.store` each followed by `s_waitcnt vmcnt(0)`, the buffer ops not (test kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, median of 9 rounds × 10 launches, variants interleaved] read GB/s `buffer_load`/`gl.load`: none 6009–6013/5993–6000, `.ca` 6010–6019/5986–6005, `.cg` 6802–6823/6785–6803, `.cs` 6796–6837/6771–6804, `.cv` 6013–6018/6008–6016 (`.cg`/`.cs` over none 1.130–1.137); write GB/s `buffer_store`/`gl.store`: none 5793–5889/5792–5823, `.wb` 5823–5865/5809–5855, `.cg` 5813–5834/5768–5822, `.cs` 5456–5510/5404–5473 (0.928–0.945 of none), `.wt` 5822–5879/5721–5775 (0.998–1.005/0.983–0.996) (1 GiB bf16 stream, 2048 programs × 4 warps, 16 B per lane)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, median of 15 eager launches after nothing, a 1 GiB read or a 1 GiB write] the ruler's flush loads 1 GiB and stores only a sums tensor; `.cg` over none after a 1 GiB read over 4 runs 1.039–1.074 (64 MB), 1.090–1.104 (128), 1.059–1.088 (192), 1.108–1.115 (512), 1.099–1.117 (1024); after a 1 GiB write 1.395–2.215; hot 64 MB with none timed first 1.054–1.157 in 12 rounds; single hot medians after write-flush launches 1.122, 1.044, 0.960; an earlier hot probe 0.96 and 0.93 (read stream of 64 MB–1 GiB, 2048 programs × 4 warps)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), 4 alternated A/B rounds per size] MM64-FP4 down weights at 256 tokens, `.cg` off: 104.8 → 107.9 µs (1.029); DS512 at 256 tokens, `.cg` on the gate-up tiles: 226.4 → 228.0 µs (1.007); DS256 at 2 tokens, `.cg` off: 19.09 → 19.26 µs (1.009); the n = 3072 fp8 GEMM with its `.cs` output stores off: m = 6144 40.13 → 40.91 µs, m = 8193 47.53 → 47.18 µs (every pair)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 runs in each of 3 sessions, the ruler (Kineto), A-vs-A] spread of 3 runs of an unchanged kernel: 2.4% (n = 3072 fp8 GEMM, m = 16), 0.9% (Qwen2-MoE router, 256 tokens), 1.7% (Qwen3.5 GDN decode, 2 tokens), 0.9% (DS256, 2 tokens); the GEMM moved 2.8% over another 3 runs of an identical copy and 2.8% over 8 alternated A and A' runs; the mean difference of two A arms 0.1–1.3%; in two later sessions of the same check, spread of 3 runs the GEMM 2.5% and 2.3%, the router 1.0% and 2.5%, the GDN 0.4% and 1.5%, DS256 2.4% and 3.2%, and the GEMM 5.9% over 8 runs in the last (the four kernels named)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, median of 7 rounds × 5 launches] the §7 table (256 × 1 warp from its ratio to 2048 × 4 warps; 512 × 1 warp from a separate run); equal bytes in flight within 1.104 of each other; at 3 MB 384 × 4 × 2 4920–4962 GB/s, 96 × 4 × 8 3945–3995 (0.80–0.81), 192 × 1 × 16 2454–2467 (0.495–0.499); VGPRs 22/38/70/140 at U = 1/2/4/8 (1 GiB `.cg` read stream, code of ../tuning.md §4)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), 4 A/B pairs] n = 3072 fp8 GEMM at m = 16: prefetch depth 5 → 3 4.23 → 4.85 µs (speedup 1.475 → 1.285), 5 → 7 4.294 → 4.293 µs; XOR LDS addressing off → on 4.245 → 4.263 µs, bitwise equal; Qwen2-MoE router at 256 tokens: split-K 4 → 2 9.97 → 13.28 µs, 4 → 8 9.93 → 10.31 µs, look-ahead 2 → 1 10.01 → 11.28 µs; Qwen3.5 gated attention at 32 rows: KV splits 16 → 8 44.19 → 70.02 µs, 16 → 32 44.17 → 46.90 µs, every pair slower
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, median of 7 rounds × 5 launches] GB/s at 1024/2048 programs: async copy with `wait_group(0)` per tile 5844–5928/5497–5724; 2 slots with `wait_group(1)` 5719–5920/5538–5818; registers → `.store` → `.load` 5815–5976/5486–5709; registers only 5795–6006/5612–5981; a plain `gl.load` stream of the tiles 5776–5820/5476–5761; the four modes within 1.014–1.025 of each other at 1024 programs and 1.021–1.048 at 2048, the three LDS modes within 1.009–1.025 and 1.007–1.019, every mode 0.986–1.041 of plain; every fold equal to torch's; ISA: 40, 42, 40 and 64 VGPRs, registers only up to 12 loads in flight (1 GiB bf16 as 64×64 tiles, 4 warps)
- E18 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] the router's split-K projection kernel at 8 rows: as written 8 `buffer_load_dwordx4 … lds` + 16 `buffer_load_dwordx4` + 16 `ds_read_b128`, 8 KiB LDS; with `ROWS <= 0` 24 `global_load_dwordx4` + 24 `ds_write_b128` + 32 `ds_read_b128`, 4 KiB (Qwen2-MoE router at 8 tokens)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile-only, the copies also run] copies into `SwizzledSharedLayout(8, 1, 8)` (bf16 `[64, 64]`) and `(16, 1, 8)` (fp8 `[64, 256]`): 2 and 4 `ds_bpermute_b32`; the fp8 copy, wait, read, store: 76 instructions, pre-swizzled into a linear view 56 with no `ds_bpermute`; pre-swizzled copies read through four swizzled layouts equal to the source; the library XORs offsets in all 6 DSA copies, 8 of 11 gated-attention copies, 92 of 231 fp8 GEMM copies (test kernels and the library's sources)
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, median of 7 rounds × 3 launches] µs operand 0/operand 1: plain 906.8–915.6/894.0–908.6, XOR `SwizzledSharedLayout(8, 1, 8, [1, 0])` 529.0–533.9/510.5–514.8, padded `[[64, 8]]` 630.7–642.0/515.5–519.7; XOR over plain 0.578–0.588/0.567–0.572, padded over XOR 1.189–1.214/1.004–1.016, XOR operand 1 over operand 0 0.960–0.971; `gl.bank_conflicts` aborted the process (SIGABRT) for the SharedLinear, Swizzled and Padded layouts (one wave per program, 2048 programs, a 64×64 bf16 slot read 2048 times as an MFMA operand)
- E22 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] bf16 `[64, 64]`, `instr_shape [16, 16, 32]`, k_width 8: A 4 `ds_read_b128`; B `[K, N]` 8 `ds_read_b64_tr_b16`; B `[N, K]` + `.permute((1, 0))` 4 `ds_read_b128`; fp8 B `[K, N]` 8 `ds_read_b64_tr_b8` (test kernels)
- E23 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] 4 warps: copies into `.index(0)` and `.index(1)` of one allocation 1 `s_barrier`, into two `.slice` halves or two allocations 0; `gl.barrier()` → `s_waitcnt lgkmcnt(0)`, `s_barrier`, no `vmcnt`; 1 warp: no `s_barrier`; a `global_load` then `global_store`: 0 `s_barrier`, 1 with `gl.barrier()`; 4 exchange rounds: a `.slice` per round 4 `s_barrier`, one reused region 7; a transposing `convert_layout` after a dead buffer: 3 `s_barrier`, 16384 B, with `_keep_alive()` after it 2, 32768 B; a relaxed read then a refill of the same slot: refill first at 4 and 1 warps, ordered after a `gl.barrier()`; a ring list with `.append` fails, a tuple with `+=` compiles; `wait_group(1)` with 2 copies per group → `vmcnt(2)`, `s_barrier`; inline `vmcnt` counts stale after instructions changed; the n = 3072 fp8 GEMM with and without `_keep_alive()`: identical LLVM IR (test kernels, that GEMM, the 128-token DSA kernel)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, launches and compiled metadata; the grid sweep 4 runs] 163840 B launched; 167936 B compiled and raised `OutOfResources` ("Hardware limit: 163840") at launch; 49152-byte workgroups: time flat up to 3 per CU, 1.996–1.997× at 4 to 6, at `waves_per_eu` 2 and 8; `shared` 49152 B for the n = 3072 fp8 GEMM at m = 16; the 64-head DSA kernel 163840 B at 24 tokens, 156160 at 12 and 16, 157696 at 32
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, 1 GiB read flush before each launch, 3 alternated rounds of 9 launches] XCC id = id mod 8 on the default stream in 4096-program launches and 10 grids, 0 mismatches; 4 MiB L2 per XCD; 8 readers per chunk, round medians per run: consecutive ids 21.3–21.5 µs (64 KB) and 156.3–159.0 µs (512 KB), congruent mod 8 11.8–12.0 and 74.4–74.6 µs; one reader per chunk 0.98–1.01; the XCD remap of a bf16 GEMM at N 2624 × K 6144 a bijection for grids of 1 to 699; n = 7168 GEMM at m = 64 without its permutation 6.262 → 6.262 µs (N=1)
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile-only, some copies also run] the §8 snippet at BM = BK = 64, 4 warps: 2 `buffer_load_dwordx4 … lds`, `s_waitcnt vmcnt(0)`, `s_barrier`, 2 `ds_read_b128`; without `wait_group(0)` no `vmcnt` wait and the read wrong in 1000 of 1000 runs, 0 with it; 16 and 4 B per lane compiled, 8, 2 and 1 B failed ("LLVM Translation failed for operation: builtin.unrealized_conversion_cast"); lanes `[64, 1]` over `[64, 32]` failed; an unmarked runtime row stride failed, "D" or hinted compiled; `global_load_to_shared` 16 B per lane → `global_load_lds_dwordx4`, 8 B and lanes down rows "failed to legalize operation"; an uncommitted copy got no `vmcnt` wait even behind `wait_group(0)`; a scale load after a 2-instruction copy `vmcnt(1)`, before it `vmcnt(3)`; timed, scales first 6.078 µs, after 6.030 µs (test kernels)
- E29 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] `x_ptr + e * (7168 * 2048)` with int32 `e`: `mul i32`, with `e.to(gl.int64)` `mul nsw i64`; base offset by a program id, kernel argument, scalar `gl.load` or 1-warp `gl.max` scalar, by a 4-warp `gl.max` a waterfall (`v_readfirstlane_b32`, `s_and_saveexec_b64`, `s_cbranch_execnz`); bf16 offsets + 128 → `offset:256`, + 2048 → a second VGPR, + 2047 → 8 `buffer_load_ushort`; preshuffle offset 28 VALU int32, 22 uint32, 28 with `gl.assume`; `X + slot * stride`, `stride` unmarked → 8 `buffer_load_ushort` and the async copy failed, "D", constexpr or `gl.multiple_of` → `buffer_load_dwordx4`; a uniform `gl.load` ahead of any copy or store → `s_load_dword` (test kernels)
- E30 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only, and a count over the library's sources] mask `(r < M) | (M % 64 == 0)`, `M` constexpr: `buffer_load(..., other=0)` 0 `v_cndmask` at M = 64, 5 at M = 50; an async copy with zero `other` no branch at M = 64, a branch and `ds_write_b128` at 50; the n = 3072 fp8 GEMM's async-copy kernel with and without its zero `other`: identical at dividing M; runtime M kept the `gl.load` branch; rings, read slot 0 then DMA into slot 1: one `[2, 64, 64]` allocation `.load` 3 `s_barrier`, relaxed 2, separate allocations 2 either way; 6 stages, 2 ahead: `.load` with 2 slots 10 `s_barrier`, 3 slots 6; relaxed with 2 slots 4 refills before their slot's last read, with 3 none; 77 of 154 library kernels pass `other=0` (test kernels, that GEMM, the library's sources)
- E32 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile-only, some outputs checked on the GPU] the §5 snippet: `n` "D" → 1 `buffer_load_dwordx4` + 1 `buffer_store_dwordx4`, unmarked → 8 `buffer_load_ushort` + 8 `buffer_store_short`, `gl.load` likewise; offsets `arange + 2`, `+ 4`, `+ 8` `dwordx4`; `[64, 64]` bf16: XOR of 8-element chunks, `(x // 2) * 2`, unmarked `rows * stride`, a column-varying `gl.where` → `ushort`; "D", `% 65536`, a row-constant `gl.where` → `dwordx4`; 4-element-chunk permutation with hint 4 exact, hint 8 `dwordx4` with wrong values; a masked copy, pointers "DS": `gl.load` `global_load_dwordx4`, `tl.load` `buffer_load_dwordx4`; Gluon loops identical at `num_stages` 1 and 3, a `tl.dot` loop not (test kernels)
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile-only, the remap also run] `buffer_store` of `[32, 64]` from `AMDMFMALayout(4, [16, 16, 32])`: transposed bf16 `dwordx2`, fp32 `dwordx4`; not transposed bf16 `short`, fp32 `dword`; via `convert_layout` to `BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])` bf16 `dwordx4` with `ds_write_b64`/`ds_read_b64` (transposed) or 2-byte LDS accesses (not); rounded first 4096 B of exchange, after 8192 B; small_m_gemm.md §3's XCD remap compiles in Gluon and is a permutation for 8 grid sizes (test kernels)
- E34 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] `wait_group(n)` with a runtime `n`: `CompilationError`, "create_async_wait_group(): incompatible function arguments"; a tuple grown in a `range` loop fails, a fixed-length queue compiles; the §12 rolled ring for an fp8 block-scaled GEMM (M = 32, N = 4096, K = 7168, 2 waves, 6 slots): 325 instructions (1417 unrolled), 56 VGPRs, 45056 B LDS, loop `vmcnt(12)`; a scale `gl.load`ed at its group: `vmcnt(0)` added; a tuple of scales with their copies `vmcnt(3)`; a `[64, 32]` table with a rank-2 layout: `.index(g)` fails; `.gather` or a rank-1 view: one 32-bit word per trip, 1 `s_barrier` per trip without a `gl.barrier()` after staging, 0 with it; a uniform `gl.load` after a copy or `gl.store` → `global_load_dword`; the pointer cast alone fails, through the inline asm `s_load_dword`; MM64-FP8's fp8 projection: 68, 84, 84 VGPRs at look-ahead 1, 2, 3 (test kernels and MM64-FP8)
- E35 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (MM64-FP4 and DS512 at 256 tokens N=4; DS256 at 2 tokens and the store A/Bs N=3), the ruler (Kineto), 4 A/B rounds per size, time and speedup] weight-load `.cg` on/off at 12 sizes of 7 MoE kernels (10 read about once); only cache bits changed; controls within 0.37%; time without/with: three 1-token sizes 0.995–1.004 both ways, MM256-FP8 at 2 tokens 1.037, MM64-FP8 at 4/8/16 tokens 1.023/1.062/1.096, MM64-FP4 at 128 1.018, at 256 1.028, DS256 at 2048 1.016, DS512 at 256 0.998, MM256-FP4 at 16384 0.854; `.cg` faster in every pair at six read-once sizes, slower at none; flipping the kernel's own hint won at 4 of 12 sizes; repeats: MM64-FP4 at 256 2.6–3.5%, DS512 at 256 0.2–0.7%, DS256 at 2 tokens 0.0–1.2%; n = 3072 fp8 GEMM `.cs` removed: 1.7–1.9% slower at m = 6144, 0.1–0.7% faster at m = 8193
- E36 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, accuracy runs and compiled ISA, not timed] Qwen3.5's GDN decode at 2 tokens, 4 state slots, state through buffer ops or `gl.load`/`gl.store`: 36/36 accuracy checks and 18/18 bitwise repeats; 8 compiled 64×64 bf16 copies: masked buffer accesses 0 exec branches, masked pointer accesses 6, unmasked 0
- E37 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto)] 85 timed graph calls, each preceded by its own flush inside the graph; the flush buffer unchanged and its per-block sums equal to torch's; a two-call probe: the second call re-reading the first call's 16/64/128 MB buffer behind the ruler's flush took 0.997–1.009× the time of reading a previously unread buffer, and 1.161–1.202× the time of the same re-read back to back without the flush at 64/128 MB (a read kernel over 16–128 MB)
- E38 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (router at 256 tokens 4 → 2/8 N=8, gated attention N=7 and 4), the ruler (Kineto), 4 A/B rounds] Qwen2-MoE router at 256 tokens, splits × K tiles ahead: 4×2, 8×1, 2×4 1.000×, 1.033×, 1.260×; 4×4, 8×2 0.970×, 1.032×; split 4 → 2 1.331–1.341×, 4 → 8 1.02–1.04×; at 128 tokens 1.221×, 1.033×; at 64 tokens 8 → 16 0.993× (pairs both ways); gated attention at 32 rows 16 → 8 1.579–1.584×, 16 → 32 1.050–1.062×; DS256 at 2 tokens 4 → 1 1.079×, 4 → 8 1.050×; at 1 token 1.020×, 1.028×
- E39 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, helper calls, compilations and GPU readbacks] 900 helper combinations (bf16, fp8 e4m3, uint8; A and both B; 16- and 32-wide MFMA; 1–16 waves; 16–256 rows × 64/128 columns): 130 `None`, independent of waves, 51 of them with tiles ≥ 1024 × num_warps bytes; bf16 A `[32, 64]` of 16×16×32 → `[[512, 16]]`; the 603 layouts with tile bytes ≥ 1024 × num_warps compiled to tile_bytes / (1024 × num_warps) `buffer_load_dwordx4 … lds` per wave, read back bitwise; 167 smaller failed; 45 padded configurations reached the widest 4- or 16-byte DMA of at most min_interval / 64 elements per lane, requests above failed
- E40 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, 2000 launches × 1024 programs per arm] a delayed reader against an overwriting wave: without `gl.barrier()` 1947 and 1911 of 2000 launches wrong at 4 waves, 2000 of 2000 at 8 in both runs; with it 0 at either wave count; the ISA 0 `s_barrier` without `gl.barrier()`, 1 with it (test kernel)
- E41 [2026-11, gfx950, Triton 3.8.0, N=3, compile-only, not timed] 18 builds at 1 and 4 waves of runtime `range` loops kept rolled (backedges present): 16–18 data `s_load` (kernarg loads excluded) when the body has no copy or store; with a copy or store in the body 0 data `s_load` and 18 `global_load_dword`, also with the load placed first; a constant-address-space (4) pointer kept 16–18 `s_load`; loads before the loop stayed scalar; counts are static instructions, not dynamic loads (test kernels, with the constant-address-space pointer of the n = 3072 fp8 GEMM at m = 32)
- E42 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 12 randomized blocks, paired geometric means, 95% t intervals] 78/78 checks correct; A-vs-A within ±1%; 8 MiB configurations within 10% of their level median; 384×1×8, 256×1×16, 384×1×16 at 0.888/0.760/0.861 of their level medians; at 3 MiB 96×4×8 and 192×1×16 0.800×/0.678× of 384×4×2 (95% CIs 0.7986–0.8021/0.6775–0.6793) (1 GiB bf16 in-lane-sum stream)
- E43 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, Kineto device time of the two GDN kernels, state restored and a 1 GiB flush before each call, 32 balanced A/B pairs, 99% family intervals] state through `gl.load`/`gl.store` `.cs` over buffer ops `.cs`, 9 inputs: within ±1% at 4, above 1.01 at the 3 with slots (−1, 2) (1.028, 1.013, 1.012), crossing 1.01 at 2 (Qwen3.5's GDN decode, 2 tokens)
- E44 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (Kineto), 4 AB/BA pairs per candidate, paired 95% t interval] n = 3072 fp8 GEMM at m = 64 (own depth 4): 6 → 0.9567, 2 → 1.7790 (2 VGPRs spilled); at `waves_per_eu=0`: 6 → 0.9913, 2 → 1.7716; at m = 32 (own depth 5): 3 → 1.1923 (spills), 7 → 0.9989; at `waves_per_eu=0`: 3 → 1.1471, 7 → 1.0011
- E45 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler (Kineto), 4 alternated runs per arm, mean of per-run medians] recurrent state through `gl.load`/`gl.store` `.cs` instead of `buffer_load`/`buffer_store` `.cs`: 8.79 → 8.81 µs; all eight runs passed the accuracy check (Qwen3.5's GDN decode, 2 tokens, 4 state slots)
- E46 [2026-11, gfx950 (MI355X), HIP 7.15, N=2, one process, `HW_REG_XCC_ID` read back by every workgroup] default stream: XCC id = id % 8 for 1-D grids of 255–8192 workgroups and a 37 × 11 grid; on streams created in the process: (id + 7) % 8 with one created stream, 6 and 7 with two, 5, 6 and 7 with three, 5 on all four with four; a graph replayed on a stream took that stream's offset (one capture stream tested) (test kernel)
- E47 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=9 runs, rounds of the ruler (rocprofiler-sdk), A-vs-A] the four kernels of E13 unchanged, spread of each non-overlapping three runs 0.41–3.53%; the router's first run 1.883 against 1.935–1.957 in the other eight (E13's kernels)
- E48 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 sessions × 40 rounds, the ruler's timer (rocprofiler-sdk), arms rotated] DS256 at 2 tokens, gate-up K split changed only in the host code: 4 → 2 1.0103× the time (95% interval 1.0096–1.0109), 119 of 120 rounds slower; every arm passed the accuracy check (that kernel)
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 sessions × 10 rounds, the ruler's timer (rocprofiler-sdk), arms in random order] n = 3072 fp8 GEMM at m = 64, call time with prefetch depth 4 → 6: 0.9956× at its own `waves_per_eu=6`, 0.9941× at `waves_per_eu=0` (that GEMM)
- E50 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 repeats, `buffer_load` probes of a 4.25 GiB uint8 tensor from three scalar bases, `num_records` 0x7ffffffe] byte and short loads returned data up to byte 2^31 − 3 from the base and 0 from 2^31 − 2; dword and `dwordx4` loads data up to 2^31 − 5 and 0 from 2^31 − 4, a `dwordx4` across that edge its first 12 bytes; the edge moved with the scalar base (a probe, not one of the library's kernels)
- E51 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 sessions of 11 rounds, CUDA-event medians, g = t(none) / t(arm), session medians in parentheses] 1 GiB bf16 streams, 16 bytes per lane, every result correct: 2048 programs × 4 warps sweeping the tensor together, reads `nt` 1.085–1.093 (1.082–1.095), writes `.cs` 0.989 / 0.993 (0.979–0.999), `.wt` 0.982 (0.977–0.989) on `buffer_store` and 1.411 on `gl.store`; 512 programs × 4 warps, each its own 2 MiB, reads `nt` 1.046–1.052 (test kernels)
- E52 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 sessions of 9 rounds, CUDA-event medians, q = t(XOR) / t(arm)] 2048 programs reading a 64×64 bf16 slot 2048 times as an MFMA operand (`k_width` 8), the same loop body for plain, XOR and padded `[[64, 8]]`; operand 0 / 1: 16×16×32, one wave: plain 0.549 / 0.561, padded 0.959 / 1.010; four waves: plain 0.459 / 0.534, padded 0.862 / 1.017; 32×32×16, one wave: plain 0.283 / 1.012, padded 1.342 / 1.001; E20's kernel compiled offline: plain and XOR operand-0 loops unrolled twice, the padded one not (test kernels)
