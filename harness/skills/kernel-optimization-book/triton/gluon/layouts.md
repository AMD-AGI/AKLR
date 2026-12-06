---
title: "Gluon layouts on gfx950 (Triton 3.8.0)"
kind: language-note
gens: [gfx950]
triton: 3.8.0
basis: source-semantics
sources:
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_layouts.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_layouts.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py
  - triton-lang/triton@c01b677:python/src/gluon_ir.cc
  - triton-lang/triton@c01b677:third_party/amd/backend/compiler.py
  - triton-lang/triton@c01b677:lib/Dialect/Gluon/Transforms/Canonicalize.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Types.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Ops.cpp
  - triton-lang/triton@c01b677:lib/Dialect/Triton/IR/Ops.cpp
  - triton-lang/triton@c01b677:include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td
  - triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp
  - triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp
  - triton-lang/triton@c01b677:lib/Analysis/Utility.cpp
  - triton-lang/triton@c01b677:lib/Tools/LinearLayout.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertLayoutOpToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/TritonGPUToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/Utility.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/LowerLoops.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/Analysis/AMDGPUAllocation.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/gated_attention_many_tokens_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Gluon layouts on gfx950 (Triton 3.8.0)

Which lane and register of which wave holds each element: the layout classes that matter on gfx950, one per role,
and what `gl.convert_layout` costs. Moving data: `memory.md`; MFMA: `mfma.md`; the compiled kernel: `../debugging.md`.
"Compiled" marks what a Triton 3.8.0 compile for gfx950 (no GPU run) showed in the ISA.

## 1. Ground rules
- **The layout you write is the layout you get.** `gluon_to_ttgir` runs `resolve_auto_encodings` and none of the
  coalesce, remove-layout-conversions and accelerate-matmul passes plain `tl.*` kernels get (S1, S2): a copy written
  in `BlockedLayout([1, 1], [1, 64], ...)` loads with `global_load_ushort`. The canonicalizer leaves `convert_layout`
  alone (S3): A → B → A stays two conversions. View ops, `expand_dims` and reductions infer their result layouts (S4).
- **Pass a layout to every `arange`, `zeros` and `full`.** Without one they get `AutoLayout` (S4), resolved from the
  values they meet; where nothing resolves it, the compile fails.
- **What Gluon checks, and what it leaves to you:**
  - Rejected: mismatched BlockedLayouts in one op, `expand_dims` off a `SliceLayout` (S4); lanes ≠ 64 or waves ≠
    `num_warps` (S5); `mfma` operands not in `DotOperandLayout`, unequal `k_width` in `mfma` (S5), `mfma_scaled`
    operands whose parent differs from the accumulator's (S6); an `instr_shape` with no intrinsic (`mfma.md` §1);
    `gl.split` with its size-2 axis off registers (S5); non-power-of-two extents (S28); a rank-3 shared layout under
    `.index()` (§4); a non-trivial `assert_trivial` conversion, an off-tile `gl.amd.slice` (§7); `gl.associative_scan`
    on anything but a `BlockedLayout` (S8); `gl.CoalescedLayout()` (S1). A transposed 4×64 or non-transposed 64×4
    layout passes `verify` and then fails or aborts (§3).
  - Accepted silently: a layout larger than the tensor (copies, §2); loads under 16 bytes a lane (§6.1); unequal
    `k_width` in `mfma_scaled` (S7); bank conflicts (§5); conversions through LDS (§8); reductions across waves (§6.7).
  - An MLIR-level rejection is a bare `RuntimeError` naming the stage below an `error:` line with the cause
    (`../debugging.md` §4).
- **A wave is 64 lanes** (S2): `threads_per_warp` multiplies to 64, a `DistributedLinearLayout` has 6 lane bases,
  waves match `num_warps`. Use `gl.num_warps()` in a layout to serve several launch widths.
- **Look at a layout before you use it**: `L.format_hardware_view(shape)` in plain Python (S10), or
  `gl.static_print(gl.to_linear_layout(L, shape))` in a kernel (S4).
- **Declare** layouts as `gl.constexpr` locals in the jit body, or derive them in `@gluon.constexpr_function` helpers
  (§6.4). A module-level layout works used directly or as `L: gl.constexpr = MOD_L`; `L = MOD_L` fails ("cannot
  convert BlockedLayout").
## 2. Distributed layouts: BlockedLayout, SliceLayout, DistributedLinearLayout
| Class (3.8.0 signature) | What the parameters say | Use it for |
|---|---|---|
| `BlockedLayout(size_per_thread, threads_per_warp, warps_per_cta, order, cga_layout=[])` (S10) | per dimension: contiguous elements per lane, lanes, waves; `order` fastest dimension first; `cga_layout` stays `[]` | global loads and stores, element-wise math, reductions |
| `SliceLayout(dim, parent)` (S10) | `parent` without dimension `dim`; lanes that differed only along `dim` hold the same element | index vectors; per-row or per-column values that broadcast back into `parent` |
| `DistributedLinearLayout(reg_bases, lane_bases, warp_bases, block_bases, shape)` (S10) | one basis per bit of the register, lane and wave index; coordinates are the XOR of the set bits' bases; a zero basis is a copy | ownerships no BlockedLayout expresses: copy layouts (§6.4), scale tiles (`../../cases/a8w8_gluon_n3072_n7168.md` §10), MX scales (§3) |
- A BlockedLayout covers `size_per_thread × threads_per_warp × warps_per_cta` per dimension: `BlockedLayout([1, 8], [8,
  8], [4, 1], [1, 0])` covers 32×64; on 64×64 it gains a register basis, on 16×64 waves 2 and 3 copy waves 0 and 1.
  Lane and wave copies are masked out of stores and atomics (S33) and their waves idle (MM256-FP4's
  combine at 4096 tokens idles 2 of 4); register copies are not for atomics, which counted every copy (`buffer_store` wrote twice in 8 of 153
  cases, `gl.store` once) *(field, E1)*. Copies placed on purpose keep reductions wave-local (§6.7).
- **Build index vectors in a slice of the layout the data must land in**: `gl.arange(0, BN, gl.SliceLayout(0, L))` for
  columns, `SliceLayout(1, L)` for rows, broadcast back with `[None, :]` / `[:, None]`: the load lands in `L` with no
  conversion, whatever `L` is (blocked, MFMA, dot operand, scale). Deeper tensors nest slices.
- **A non-power-of-two extent** is split into power-of-two pieces (hidden 6144 as three 2048-wide chunks) or padded:
  padded, one RMSNorm took 1.022–1.037× the split time at 1024–4096 tokens *(field, E2)*, another 0.94× *(field, E28)*: time both. A `[SLOTS, M, K]` buffer under a rank-2 layout takes any slot count (S28).
## 3. AMDMFMALayout and DotOperandLayout
`gl.amd.AMDMFMALayout(version, instr_shape, transposed, warps_per_cta, element_bitwidth=None, tiles_per_warp=None,
cga_layout=[])` (S13) is the accumulator's layout, `gl.DotOperandLayout(operand_index, parent, k_width)` (S10) an
operand's, with the MFMA layout as `parent`. `version=4` is gfx950; `instr_shape` is the logical (M, N, K) tile:
16×16 and 32×32 map to one intrinsic, 4×64 and 64×4 to a broadcast sequence of 4×4 instructions. `verify` does not
check that K has an intrinsic or that the orientation is supported (`mfma.md` §1). `gl.dot_fma` takes operands of a
`BlockedLayout` parent with `k_width` 0 (`mfma.md` §2.6). Who holds what, for one wave:
| Layout | Registers of a lane | Lanes 0–15 | Lane bits 4, 5 |
|---|---|---|---|
| accumulator 16×16, `transposed=True` | 4 consecutive columns | rows 0–15 | columns +4, +8 |
| accumulator 16×16, `transposed=False` | 4 consecutive rows | columns 0–15 | rows +4, +8 |
| accumulator 32×32, `transposed=True` | columns +1, +2, +8, +16 (16 registers) | rows (lanes 0–31) | bit 5: column +4 |
| accumulator 16×16, `element_bitwidth=64` (fp64), `transposed=True` | columns +4, +8 | rows 0–15 | columns +1, +2 |
| A of 16×16×32 bf16, `k_width=8` | K 0–7 (16 bytes) | rows 0–15 | K +8, +16 |
| B of 16×16×32 bf16, `k_width=8` | K 0–7 | columns 0–15 | K +8, +16 |
| A of 16×16×128 fp8 (`mfma_scaled`), `k_width=16` | K 0–15, then K +64 | rows 0–15 | K +16, +32 |
| A of 16×16×128 fp8 (`mfma_scaled`), `k_width=32` | K 0–31 | rows 0–15 | K +32, +64 |
- **`transposed`** chooses which accumulator dimension a lane's 4 registers run along (S14), realised by swapping A
  and B (S15). `True` gives one per-row scale value per lane and 8-byte row stores. Choose `False` when a row must sit in
  one lane's registers (K-group-folded fp8 GEMMs at M ≤ 4: `../../cases/a8w8_gluon_n3072_n7168.md` §11, `../gemm.md`
  §4). A 4×64 layout must be `False`, a 64×4 one `True` (S14, S15).
- **`warps_per_cta`** places waves along N first, then M (S14). An operand covers its whole K, so wave bits on its K
  are copies: with `[1, W]` every wave holds all of A and B is split, with `[W, 1]` all of B. Replicate the small
  operand where it is one instruction tile: compiled at M = 16, N = K = 128, `[4, 1]` issues 32 MFMAs a wave, `[1, 4]`
  8. A rank-3 `[4, 1, 1]` (a batch slice per wave) takes plain `mfma`; `mfma_scaled` aborts on it (`mfma.md` §10).
- **`tiles_per_warp`** gives a wave adjacent MFMA tiles before the next wave starts (S14). Mind it before `gl.split`:
  an epilogue splitting gate and up columns BN/2 apart needs column BN/2 in registers; at BN = 128, `[1, 2]` puts it
  on a wave and the split fails ("… requires at least 2 elements per thread").
- **Fewer rows than the instruction** (8 on a 16-row accumulator) save no matrix work: the MFMA still computes 16
  (`mfma.md` §8 uses the spare rows).
- **`k_width` is the number of consecutive K elements a lane holds**, not "elements per 32 bits" as the docstring
  says (S10, S14): 8 for bf16 `[16, 16, 32]`, 16 where 16 fp8 bytes become bf16 or fp16, 4 on fp16 `[4, 64, 64]`, 16
  or 32 for e4m3 and 16 for e2m1 in `mfma_scaled`, 1 or 4 for fp32 `[16, 16, 4]`. Give A and B the same value;
  `mfma_scaled` does not check it (S7, `mfma.md` §5).
- **An fp32 accumulator is already the next operand when no wave splits its columns**: the transposed 16×16×4
  accumulator and `DotOperandLayout(0, mma, 4)` own the same elements, so `convert_layout(acc, a_dot,
  assert_trivial=True)` moves nothing; with waves along N the conversion goes through LDS. Avoiding LDS did not make
  a chain faster: on 64×64 `[4, 1]` (trivial) took 1.18–1.37× the `[1, 4]` time (through LDS) at 4 programs per CU, but 0.94× on
  128×64
  *(field, E4, E25)*: time both wave arrangements. Staging C yourself: §6.5 (`../gdn.md` §12).
- **MX scales** take `gl.amd.cdna4.get_mfma_scale_layout(dot_layout, shape)`, `shape` `[M, K // 32]` for A and
  `[N, K // 32]` for B (N first, K in elements) (S6, S7). Under a `[1, W]` MFMA the A scales are replicated like A:
  load them in the scale layout's slices, not converted every K step (that conversion's cost not timed; `mfma.md` §3).
## 4. Shared layouts
| Class (3.8.0 signature) | Layout of the bytes | Used for |
|---|---|---|
| `SwizzledSharedLayout(vec, per_phase, max_phase, order, cga_layout=[])` (S23) | rows along `order[1]`; in row r the `vec`-element chunks are XORed with `(r // per_phase) % max_phase`, wrapped to the row's chunk count (S24); `max_phase=1` is plain row-major | XOR-swizzled operand tiles; `(1, 1, 1, order)` flat views, scratch and scale tables; most common `(16, 1, 8, [1, 0])`, `(4, 1, 8, [1, 0])`, `(8, 1, 8, [1, 0])` |
| `PaddedSharedLayout(interval_padding_pairs, offset_bases, cga_layout, shape)` (S23) | `offset_bases` map offset bits to (row, col); `padding` elements after every `interval`; powers of two; `cga_layout` required (`[]`); `.with_identity_for([[interval, padding]], shape, order)` builds the plain case | async-copy destinations and MFMA operand tiles |
| `SharedLinearLayout(offset_bases, block_bases=[], alignment=16)` (S23) | offset bit i holds `offset_bases[i]`; coordinates XOR; `alignment` the buffer's byte alignment | preshuffled weights read as an operand (§6.3), hand-built bank swizzles, scale tables in the reader's register order (§6.5) |
- **`gl.amd.cdna4.compute_efficient_padded_shared_layout(dot_operand_layout, shape, dtype, is_k_contig=True)`**
  returns a padded layout for an async-copied MFMA operand, or `None` (S6); it equals the plain-Triton pipeliner's
  pick where both pad *(field, E5)*, one interval per wave instruction's 1 KiB. Read through it, a K-contiguous operand compiles to
  `ds_read_b128`, a `[K, N]` B to `ds_read_b64_tr_b16` (S25) *(field, E6)*. It returns `None` for 4-byte elements,
  `k_width` outside 4, 8, 16, the 4×64 shapes and too few rows: for a 16-row tile stage 32 rows and take 16 with
  `gl.amd.slice` (§7); for `k_width=32` ask for 16. It needs Triton 3.8 or later.
- **A multi-slot buffer takes the layout of one slot**: `gl.allocate_shared_memory(dtype, [SLOTS, M, K], layout_2d)`,
  then `.index(i)`. A shared layout's rank equals the shape's or is one less, and `.index` keeps the parent's layout
  (S28), so a rank-3 layout fails at `.index`.
- **One buffer, several views**: `_reinterpret`, `.permute`, `.reshape`, `.slice`, `.index` change the view only.
- **Swizzle parameters**: a `max_phase` beyond the row's 16-byte chunks adds no phase. Triton's own swizzle for `tl.dot` operands was
  `per_phase = max(1, 256 // row_bytes)`, `max_phase = max(1, min(16 // per_phase, row_bytes // 16))`, `vec` equal to
  `kWidth` (72 operands compiled at 1 stage, 4 waves) *(field, E7)*. §5 times the helper's padding against the swizzle only for bf16 64×64.
- **`gl.bank_conflicts(...)` aborts the compiler process on gfx950** (S29); counters:
  `../../patterns/lds_bank_conflicts.md`.
## 5. Shared layouts and bank conflicts, timed
One wave per program stored a 64×64 bf16 tile (128-byte rows) into LDS and read it 2048 times as an MFMA operand
(`[16, 16, 32]`, `k_width=8`): operand 0 with `ds_read_b128`, operand 1 (row-major [K, N] B) with
`ds_read_b64_tr_b16`. With a cheap XOR between reads the layout changed the time 1.70–1.77× *(field, E8)*; with fp32
converts and adds, ALU work mostly set it and the layout changed it 1.10–1.17× *(field, E9)*. Medians over four runs:
| Shared layout | LDS-bound, operand 0 / 1 | ALU-bound, operand 0 / 1 |
|---|---|---|
| `SwizzledSharedLayout(1, 1, 1, [1, 0])`, plain row-major | 907–916 / 894–909 µs | 948–958 / 947–965 µs |
| `SwizzledSharedLayout(8, 1, 8, [1, 0])`, XOR | 529–534 / 510–515 µs | 821–832 / 861–871 µs |
| `PaddedSharedLayout.with_identity_for([[64, 8]], [64, 64], [1, 0])`, 16 bytes per row | 631–642 / 515–520 µs | 845–857 / 860–878 µs |
| the padded helper's layout (§4), `[[512, 16]]` | 525–530 / 396–398 µs | not reported |
- A plain tile with 128-byte rows reads at 0.57–0.59 of the swizzled rate when LDS reads dominate *(field, E8)*: the
  lanes of one read share banks. The helper's padding read operand 0 at the swizzle's time and operand 1 in 0.77–0.78×
  of it; hand row padding left operand 0 at 0.82–0.84 of the swizzle's rate, in a build whose loop was not unrolled
  alike ([memory.md](memory.md) §9) *(field, E8)*. Other sizes need A/B.
## 6. Choosing a layout for each role
### 6.1 Global loads and stores: 16 bytes per lane, and the contiguity hints
- Give each lane 16 contiguous bytes along the contiguous dimension to cut instructions and VGPRs: `size_per_thread`
  `[1, 16]` fp8, `[1, 8]` bf16, `[1, 4]` fp32 compile to `dwordx4` loads (a bf16 `[16, 512]` tile: 4 loads and 35
  VGPRs against 32 `ushort` loads and 58). Once a wave's lanes read contiguous bytes it did not raise bandwidth: a
  1 GiB bf16 read ran 0.97× with `[1, 8]` as with `[1, 1]`; only 1-byte loads lost, u8 `[1, 1]` at 0.84× *(field, E26)*.
  Small scale tables load 4 bytes per lane instead.
- The width a load gets is the layout's run, cut to what axis analysis proves about the offsets. `c ^ 8` or division
  and modulo by 3 broke the runs into narrow loads, while power-of-two division and modulo at least the run did not;
  `gl.max_contiguous(gl.multiple_of(offs, [1, 8]), [1, 8])` restored `global_load_dwordx4` in all 11 forms
  *(field, E12)*. A hint promises contiguity and alignment for every size the kernel runs at; masks: `memory.md` §5,
  direct-to-LDS copies: §6.4.
### 6.2 The accumulator
Take `AMDMFMALayout(version=4, instr_shape=..., transposed=True, warps_per_cta=...)` with waves along the large
dimension and the small operand replicated (§3); keep the accumulator in that layout through scaling, bias and
activation (factors in its slices), and leave it only for the store (§6.6) or the next MFMA (§3, §7).
### 6.3 Operands straight from global memory into the operand layout
Four ways to load an operand with no conversion before the MFMA:

| Way | Example | What it rests on |
|---|---|---|
| 1. Index in the slices of the operand layout | MM64-FP4's weight indices in the slices of `bd` | a weight preshuffled in 16×16 blocks (`n // 16 * KB * 16 + k // 16 * 256 + n % 16 * 16 + k % 16`, bytes) makes one wave's B load one contiguous KiB; a row-major weight took 1.049–1.860× the time in §9's kernel (whole-kernel times) *(field, E13, E29)* |
| 2. Load in the operand's linear form, then assert | MM256-FP4: `gl.to_linear_layout(ad, (BM, BK // 2))`, then `convert_layout(a, ad, assert_trivial=True)` | no conversion instruction |
| 3. A BlockedLayout twin closed by `assert_trivial` | a DS512 router's B in `BlockedLayout([8, 1], [4, 16], [1, 1], [1, 0])` for a one-wave `[16, 16, 32]` B | holds only for the shape and MFMA options checked; prefer 1 or 2 |
| 4. Preshuffled bytes from LDS through a `SharedLinearLayout` view | a DS512 fp4 weight in a flat uint32 buffer, read in `bd` | the view's offset bits follow way 1's shuffle |
### 6.4 Async copies into LDS: a copy layout derived from the destination
A direct-to-LDS load writes a wave's lanes one after another (`../../hardware/gfx950/memory_and_sync.md` §3), 16 or 4
bytes per lane in Triton 3.8.0 (S31), so the copy layout must hand each lane the bytes landing at its slot. Two ways
need no extra instruction (copy, waits, pipelining: `memory.md` §8, §9, §11, §12):

- **Padded destination, copy layout from its bases.** Read the copy layout off the helper's `offset_bases`: the first
  bases are one lane's 16 bytes, the next 6 the lanes, the next log2(num_warps) the waves, the rest registers
  (`bases[:3]` for bf16; fp8 at 4 waves `bases[:4]`, `bases[4:10]`, `bases[10:12]`). Each wave instruction fills one
  1 KiB interval; `_copy_layout` and its use: `../../cases/moe_router_experts_gluon_dim4096.md` §4. The tile must give every wave a whole 1 KiB
  interval (rows × columns × element bytes ≥ 1024 × `num_warps`), or the compile fails *(field, E14)*.
- **Flat alias, XOR on the global side.** Copy into a `max_phase=1` view of the swizzled buffer and permute the
  source's 16-byte chunks; the consumer reads through the swizzled layout (`memory.md` §9). The XOR must be the
  consumer's: `SwizzledSharedLayout(vec, per_phase, max_phase, [1, 0])` keeps column `c` of row `r` at
  `c ^ (r // per_phase % max_phase * vec)` (S24), so the copy filling physical column `p` reads global column
  `p ^ (r // per_phase % max_phase * vec)` (bf16 under `(8, 1, 8)`: `columns ^ rows % 8 * 8`). Nothing checks it: a
  wrong modulus compiles silently and misplaces half the tile (mapped from the compiled layouts, not run).
- **Not this**: an async copy straight into a swizzled layout adds a `ds_bpermute_b32` per copy instruction (S33).
- **What does not compile**: a copy layout off a padded destination's lane order, or flat-alias offsets without
  hints (`LLVM Translation failed …`, `memory.md` §5).
### 6.5 Register-staged operands
- **Stage through registers** with `gl.allocate_shared_memory(..., value)` or `.store`. The helper returns `None` for
  fp32; the hand padding `PaddedSharedLayout.with_identity_for([[BK, 4]], [BM, BK], [1, 0])` read an fp32 64×64 A in 0.36× the plain
  layout's time, a `[K, N]` B in 0.95–0.96× *(field, E8)*; other shapes need A/B.
- **A small table read many times: list the reader's register bases first.** A `SharedLinearLayout` of
  `layout.reg_bases + layout.lane_bases + layout.warp_bases` without the zero bases keeps each lane's values side by
  side: a `[32, 16]` e8m0 A-scale table reads with 1 `ds_read_b64` instead of 8 `ds_read_u8` (not timed).
- Or stage an accumulator yourself in a shared layout of your choice and load it in the operand layout, as a chunked
  GDN kernel does through a bank-swizzled `SharedLinearLayout` (`../gdn.md` §12).
### 6.6 The store
Convert the accumulator, rounded first, to a row-blocked layout of 16 bytes per lane, or stage it through LDS in a
layout you choose (fp8 GEMMs at N 3072): one `buffer_store_dwordx4` per lane after one LDS round trip. Or store
straight from the transposed MFMA layout, 8 bytes per lane and no LDS (a non-transposed one gives 2-byte stores).
The store itself: `memory.md` §15.
### 6.7 Reductions, gathers and vectors every wave needs
- **Whether a wave-local reduction is faster depends on the shape.** Over 40 tile, wave-count, op and axis
  combinations, wave-local over cross-wave time ran from 0.813 to 1.298, and wave-local was more than 2% slower in 11,
  all on the axis a lane's registers do not run along *(field, E15, E27)*. `gl.sum`, `gl.max` and `gl.reduce` return
  `SliceLayout(axis, L)`: registers, then lanes, then LDS plus `s_barrier` if the axis spans waves (S49).
- **MFMA row reductions:** a one-wave 16×64 `transposed=True` row max compiles to in-lane work and one permlane32 and
  one permlane16 swap; `False` to 20 DPP instructions. Converting scores first to a blocked layout cut barriers but
  took 0.849–1.200× the in-place time by shape *(field, E17)*: do not infer speed from barrier counts.
- **Replicate a small vector in every wave on purpose** so its reductions never leave the wave (MM256-FP8's
  expert scores in `SliceLayout(0, BlockedLayout([1, 1], [1, 64], [WARPS, 1], [1, 0]))`). A copy's load is not ordered
  with another copy's store to the same data, and LLVM may drop replicated loads (`../gdn.md` §3).
- **`gl.gather(src, index, axis)` returns the index's shape and layout** (S4): build the index in the result's layout.
  It stays in the wave when index and source share a layout with the axis off the waves; else it goes through LDS (S39).
## 7. `convert_layout`: what it lowers to, and how to avoid it
Triton 3.8.0 lowers the minimal conversion between the two linear layouts by what it moves (S38, S39, S40):

| The conversion moves | Lowered to on gfx950 | Visible in the ISA as |
|---|---|---|
| nothing (equivalent layouts) | no code | nothing |
| registers within a lane | a renaming for 32-bit data; for 8-bit data, a renaming or byte permutes when packed bytes must move | nothing, or `v_perm_b32` |
| one register bit with lane bit 4 or 5 | a permlane swap | `v_permlane16_swap_b32` / `v_permlane32_swap_b32` |
| lanes exchanged by an xor of lane bits, with fewer than two register–lane transpositions (a register bit and a lane bit that trade places between the two layouts) | xor shuffles: DPP for lane bits 0–3, a permlane swap for bits 4 and 5 | `v_mov_b32_dpp`, `v_permlane16_swap_b32` / `v_permlane32_swap_b32` |
| lanes in any other order, with fewer than two transpositions | index shuffles | `ds_bpermute_b32`, no LDS allocated |
| lanes with two or more transpositions, or any wave | an LDS round trip, with an `s_barrier` between stores and loads when waves move (none in a 1-wave kernel) | `ds_write_*` + `ds_read_*`, `s_barrier`, `shared` > 0 |

The rows classify movement, not cost: §8's index-shuffle flip took longer than an LDS round trip *(field, E19)*.
- **Make it trivial and assert it.** `convert_layout(x, L, assert_trivial=True)` raises a `TypeError` printing both
  linear layouts unless the conversion stays within a lane (S29). MFMA layouts that differ only in `instr_shape[2]`
  own the same elements (`mfma.md` §6).
- **Relabel K instead of moving data**: permute A's columns and B's rows alike so the accumulator becomes the next
  operand, asserted trivial (`../gdn.md` §11).
- **Two permlane steps can avoid LDS; whether they are faster depends on the case.** A middle
  `DistributedLinearLayout` turns the 16×16 fp32 accumulator → `DotOperandLayout(0, mma, 1)` into 2
  `v_permlane32_swap` + 2 `v_permlane16_swap` (`../gdn.md` §11; `wave_ops.md` §8), which took 0.892× to 1.259× the
  direct time by shape and occupancy *(field, E20)*: no general replacement.
- **At a required bf16 rounding boundary, round first, then redistribute**: the exchange moves half the data.
- **Keep the split bit in registers** (§3 `tiles_per_warp`): `gl.split` with its size-2 axis on lanes is rejected; on
  a register bit it moves nothing. To learn the layout a `reshape`/`permute`/`split` chain produces, apply it to a zero
  tensor of the same layout (`../../cases/a8w8_gluon_n3072_n7168.md` §11). `gl.join(a, b)` adds a register bit (S5).
- **`gl.amd.slice(x, shape, offsets)`** takes a sub-tile without moving anything when the slice keeps all of the
  layout's lane and wave bases: each dimension at least one round of lanes and waves, `offsets` multiples of it
  (S46); otherwise the compile stops ("Lane and warp dim basis must match …"). An fp8 GEMM takes 16 rows of a 32-row
  padded tile this way (§4).
- **Do not chain conversions** (§1): convert once, to the consumer's layout.
## 8. What a conversion costs, and how to read its path from the ISA
1024 programs (4 per CU) converted a 64×64 32-bit tile (16 KB) A → B → A 1024 times *(field, E19)*; the ISA column is
one loop iteration:

| A → B | Waves | ISA per A → B → A iteration | LDS | ns per conversion, 3 runs |
|---|---|---|---|---|
| `([1,4],[8,8],[4,1],[1,0])` → itself | 4 | none | 0 | 73–74 (the loop alone) |
| same → `order=[0, 1]` | 4 | 32 `ds_bpermute_b32` (16 per conversion) | 0 | 661–663 |
| same → `([4,1],[8,8],[1,4],[0,1])` | 4 | 8 `ds_write_b128` + 8 `ds_read_b128` + 4 `s_barrier` | 16 KB | 574–581 |
| `([1,4],[4,16],[1,1],[1,0])` → `([4,1],[16,4],[1,1],[0,1])` | 1 | 128 `ds_write_b32` + 128 `ds_read_b32` | 16 KB | 1518–1522 |
| `([1,4],[8,8],[4,1],[1,0])` → `([1,4],[8,8],[1,4],[1,0])` (B is 128 columns wide: waves 2–3 hold copies, 32 values per lane) | 4 | 12 `ds_write_b128` + 12 `ds_read_b128` + 8 `s_barrier` | 8 KB | 1058–1060 |

- One wave moving the whole tile was the slowest *(field, E19)*.
- **Read the path**: compile (`../debugging.md` §1) and count `ds_bpermute_b32`, `v_mov_b32_dpp`, permlane swaps,
  `ds_write_*`/`ds_read_*` with `s_barrier`, and `v_perm_b32`; the TTGIR keeps one `ttg.convert_layout` per
  conversion, `metadata.shared` the LDS bytes. Your own LDS buffers, reductions and inline asm emit the same
  instructions: attribute them by compiling once with the conversion replaced by a load in the target layout.
## 9. Worked example: a 16×N bf16 tile
`y[16, N] = x[16, K] @ w[N, K]ᵀ`, 4 waves side by side along N, BK = 64; this unmasked example requires K to be a multiple of BK, N to be a power of two, and complete contiguous input/output storage. The flags choose between loading in a
coalesced layout and converting, or loading in the operand layout's slices (compiles with Triton 3.8.0 for gfx950):

```python
@gluon.jit
def tile16(x_ptr, w_ptr, y_ptr, K: gl.constexpr, N: gl.constexpr, BK: gl.constexpr,
           CONVERT_A: gl.constexpr, CONVERT_B: gl.constexpr, CONVERT_C: gl.constexpr):
    W: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[1, W])
    a_dot: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=8)
    b_dot: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=8)
    a_load: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [W, 1], [1, 0])    # 16 B per lane along K
    b_load: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, W], [0, 1])    # 16 B per lane along K
    c_store: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [W, 1], [1, 0])  # 16 B per lane along N
    acc = gl.zeros([16, N], gl.float32, mma)
    for k0 in range(0, K, BK):
        if CONVERT_A:   # coalesced load, then a layout conversion
            m = gl.arange(0, 16, gl.SliceLayout(1, a_load))
            ka = k0 + gl.arange(0, BK, gl.SliceLayout(0, a_load))
            a = gl.convert_layout(gl.load(x_ptr + m[:, None] * K + ka[None, :]), a_dot)
        else:           # indices in the slices of the operand layout: the load lands in a_dot
            m = gl.arange(0, 16, gl.SliceLayout(1, a_dot))
            ka = k0 + gl.arange(0, BK, gl.SliceLayout(0, a_dot))
            a = gl.load(x_ptr + m[:, None] * K + ka[None, :])
        if CONVERT_B:
            kb = k0 + gl.arange(0, BK, gl.SliceLayout(1, b_load))
            n = gl.arange(0, N, gl.SliceLayout(0, b_load))
            b = gl.convert_layout(gl.load(w_ptr + n[None, :] * K + kb[:, None]), b_dot)
        else:
            kb = k0 + gl.arange(0, BK, gl.SliceLayout(1, b_dot))
            n = gl.arange(0, N, gl.SliceLayout(0, b_dot))
            b = gl.load(w_ptr + n[None, :] * K + kb[:, None])
        acc = gl.amd.cdna4.mfma(a, b, acc)
    out = acc.to(gl.bfloat16)
    if CONVERT_C:       # 16-byte stores after an exchange
        out = gl.convert_layout(out, c_store)
        m = gl.arange(0, 16, gl.SliceLayout(1, c_store))
        n = gl.arange(0, N, gl.SliceLayout(0, c_store))
    else:               # store from the accumulator: 4 consecutive columns (8 B) per lane
        m = gl.arange(0, 16, gl.SliceLayout(1, mma))
        n = gl.arange(0, N, gl.SliceLayout(0, mma))
    gl.store(y_ptr + m[:, None] * N + n[None, :], out)
```

Compiled with K = 2048, N = 256, `num_warps=4`, pointers 16-byte aligned; instructions per wave and K step (8 MFMAs):

| Variant | Global loads per K step | LDS per K step | LDS scratch | VGPRs |
|---|---|---|---|---|
| all flags 0 | 10 `global_load_dwordx4` | none | 0 | 74 |
| `CONVERT_A=1` | 9 | 1 `ds_write_b128`, 2 `ds_read_b128`, 2 `s_barrier` | 2 KB | 76 |
| `CONVERT_B=1` | 10 | 8 `ds_write_b128`, 8 `ds_read_b128`, 8 `s_barrier` | 8 KB | 86 |
| `CONVERT_C=1` (once, at the end) | — | 2 `ds_write_b128`, 2 `ds_read_b128`, 1 `s_barrier`; 2 `global_store_dwordx4` instead of 4 `global_store_dwordx2` | 8 KB | 74 |

Loading in the operand layout removes every LDS round trip and barrier from the loop but gives up coalescing of the
weight (64-byte runs instead of 128), which a preshuffled weight restores (§6.3). Timed, `CONVERT_B=1` took
0.67–0.96× the all-zeros time at BN = 64 on two shapes (0.67 at 1024 rows, not this 16-row tile), but 1.44× at
BN = 64 on a flushed N 16384 × K 8192 weight and 1.15–1.18× at BN = 256 *(field, E23, E29)*: instruction counts do not
isolate a conversion's cost; time the variants at your BN and shape.
## Evidence

Triton paths are `triton-lang/triton@c01b677`. "The library" is [../kernels/kernel_library.md](../kernels/kernel_library.md) §1's, "the ruler" and its speedups [../tuning.md](../tuning.md) §1's; MM256-FP4, MM64-FP4, MM256-FP8 and DS512 are MoE layer labels ([../moe.md](../moe.md) §1).

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, write addresses enumerated in the optimized LLVM IR, atomic results read back] 21 layouts (2 without copies, 15 with copies on lanes or waves only, 4 with register copies), 504 cells of `gl.store`, `buffer_store`, atomics and buffer atomics with no mask, an all-true and an even-element mask: lane and wave copies wrote once (atomic adds of 4096 programs summed to 4096); the four register-copy layouts were off in 48 cells (atomic adds 8192 for 4096 programs), and in a separate count of 153 store cells `buffer_store` wrote each address twice in 8, all of them register-copy layouts, `gl.store` once; 135 plain-Triton cells once; the combine of MM256-FP4 at 4096 tokens (hidden 3072, top-k 8), compiled offline and through its run-time launch path to the same instructions: waves 2 and 3 reach no data-memory operation, waves 0 and 1 reach 9 loads and 1 store, plus 2 kernel-argument loads (test kernels and that combine kernel)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto), one GPU, 4 alternated rounds per arm] plain-Triton RMSNorm at hidden 6144 with the row padded to one 8192 chunk instead of three 2048 chunks: accurate at all 14 token counts in every run; padded over split kernel time in the three runs 1.024–1.037, 1.022–1.033, 1.028–1.036 at 1024–4096 tokens; 0.988–0.992, 1.010–1.016, 1.007–1.011 at 3–128; 0.998–1.005, 1.021–1.023, 1.016–1.019 at 256–512 (the library's RMSNorm kernel for hidden 6144)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 9 blocks × 5 launches per arm with an A-vs-A twin arm] a 64×64 fp32 accumulator chained into a `k_width=4` A for 256 steps, 64 MFMAs per wave per step: `[4, 1]` waves (trivial conversion) 1374.9 µs, `[1, 4]` (through LDS) 1004.0 µs, ratio 1.369 at 4 programs per CU; 4948.4 and 4078.4 µs, 1.213 at 16; max relative error 2.6e-6 (test kernels)
- E5 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] 40 plain-Triton `tl.dot` builds, 2 stages, bf16 and fp8e4nv, 16- and 32-wide MFMA, 4 and 8 waves, 32×32×64, 64×64×64, 128×128×64, 128×64×128 and 256×128×64: all 74 padded async-copied operands equal to `compute_efficient_padded_shared_layout` in intervals, padding, offset bases and shape; 6 A `[32, 64]` operands swizzled, the helper `None` for them (32-wide bf16, fp8 at both widths) (test kernels)
- E6 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] 48 operand reads through the helper's padded layout (bf16 and fp8; 16- and 32-wide MFMA; A, K-contiguous B and `[K, N]` B; 4 and 8 waves; 64×64 and 128×128): K-contiguous operands only `ds_read_b128`, `[K, N]` B only `ds_read_b64_tr_b16` (bf16) or `ds_read_b64_tr_b8` (fp8), e.g. 4 `ds_read_b128` for a bf16 64×64 A at 4 waves (test kernels)
- E7 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] Triton's swizzle for the 72 operands of 36 `tl.dot` builds (1 stage, 4 waves, bf16 and fp8, 16- and 32-wide MFMA, rows of 32–512 bytes): `per_phase` and `max_phase` as the formula in all 72; `vec` equal to `kWidth`, 16 bytes in 64 and 8 bytes in 8 (bf16 `kWidth=4`: `(4, 8, 2)`, `(4, 2, 8)`; fp8 `kWidth=8`: `(8, 8, 2)`, `(8, 4, 4)`) (test kernels)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, torch events, median of 7 rounds × 3 launches] 2048 one-wave programs, a 64×64 bf16 LDS tile read 2048 times as MFMA operand 0 / 1 with an int16 XOR between reads, range over the four runs: plain 906.8–915.6 / 894.0–908.6 µs, `SwizzledSharedLayout(8, 1, 8)` 529.0–533.9 / 510.5–514.8, row padding `[[64, 8]]` 630.7–642.0 / 515.5–519.7, the helper's padded layout 524.6–529.5 / 395.6–397.8; plain over XOR 1.701–1.731 / 1.748–1.765, XOR over plain 0.578–0.588 / 0.567–0.572, XOR over padding 0.824–0.841 / 0.985–0.996, helper over XOR 0.984–1.001 / 0.769–0.777; XOR within 0.4% of the fastest of plain, XOR and padding in both loops; `gl.bank_conflicts` aborted (exit −6) for the XOR and padded layouts in every run; the XOR and helper stagings, by value and by `.store`, 8 `ds_write_b128` each (compiled); fp32 64×64 with hand padding `[[64, 4]]` over plain 0.363–0.365 / 0.950–0.957, the helper `None` for fp32 (test kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, torch events, median of 7 rounds × 3 launches] the same reads summed in fp32, range over the four runs (operand 0 / 1): plain 947.9–957.7 / 947.3–965.3 µs, XOR 821.0–831.8 / 861.3–871.2, padding 845.5–857.4 / 860.4–877.6; plain over XOR 1.142–1.167 / 1.097–1.109; fp32 over int16 with XOR 1.538–1.565 / 1.683–1.707; padding over XOR 1.018–1.036 / 0.996–1.008, padding slower on operand 0 in every run; XOR and padding 14.7–29.7 / 0.9–6.9 µs apart against a min–max spread of the rounds of 95.7–111.0 / 102.1–110.5 µs (11.5–13.4% / 11.9–12.7% of the XOR median) (test kernels)
- E12 [2026-11, gfx950, Triton 3.8.0, N=3, compile-only] 11 offset forms of a 64×64 bf16 tile in `BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])`, each contiguous and aligned in runs of 8: unhinted, `c ^ 8` and `c ^ (r % 8 * 8)` 16 `global_load_ushort`, `(c // 3) * 3 + c % 3` and `c % 3 + (c // 3) * 3` one `dword`, one `dwordx2`, one `dwordx4` and 2 `ushort`; plain `c`, `(c // 8) * 8 + c % 8`, `(c // 16) * 16 + c % 16`, `(c + 8) % 64`, `where(c < 32, c + 32, c - 32)`, `(c // 8 * 3 % 8) * 8 + c % 8` and a loaded permutation of 8-blocks 2 `global_load_dwordx4` (the last plus its index load); with `gl.max_contiguous(gl.multiple_of(offs, [1, 8]), [1, 8])` 2 `global_load_dwordx4` in all 11 (test kernels)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 10 blocks × 5 launches per arm with an A-vs-A twin arm] §9's `tile16` (16 rows, BK 64, 4 waves) with B loaded in the operand layout from a row-major weight (F0) or a 16×16-preshuffled one (PS): 66.3 and 63.2 µs, F0/PS 1.049 at BN 64, 79.2 and 62.5 µs, 1.267 at BN 256 with a 256 MiB weight flushed (16 rows, N 32768, K 4096); F0/PS 1.469 and 1.585 with a 2 MiB weight reused (1024 rows, N 1024, K 1024); one wave's B load 16 runs of 64 bytes row-major, 1 run of 1024 bytes preshuffled (test kernels)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compiled, copied tiles read back against the source] 900 combinations of bf16 `k_width=8`, fp8 e4m3 and uint8 `k_width=16`; A, K-contiguous B and `[K, N]` B; 16- and 32-wide MFMA; 1, 2, 4, 8 and 16 waves; 16–256 rows × 64 or 128 columns: 770 helper padded layouts; the 603 with rows × columns × bytes ≥ 1024 × waves copied through `_copy_layout` with exactly the predicted `buffer_load_dwordx4 … lds` count (bf16 64×64: 2 per wave; fp8 128×128: 4), no `ds_bpermute`, `ds_write` or other LDS load, read back bitwise; the 167 below failed to compile ("Layout has k warps per CTA, but the context requires n warps per CTA"); the helper `None` for 130, 51 of them at or above the bound; the bf16 `_copy_layout` of §6.4 equal to the general recipe on all 229 bf16 layouts (test kernels)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 9–16 blocks × 5 launches per arm with an A-vs-A twin arm, lane split chosen on clusters 1–4 and compared on 5–8] 400 dependent fp32 reductions per program, 2048 programs, tiles 16×64, 64×64, 32×256, 64×256 and 128×128, 4 and 8 waves, sum and max, both axes (40 combinations): wave-local over cross-wave 0.813 for the 16×64 row sum at 4 waves, 1.298 for the 32×256 axis-0 sum at 8 waves; over the whole run, best against best 0.580–1.300, at most 0.90 in 23 combinations, above 1.02 in 11, all of those axis 0; the A-vs-A twin differed from 1 in 5 of the 40, so ratios near 1 are unresolved; worst relative error 3.5e-7 (test kernels)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 9 blocks × 5 launches per arm with an A-vs-A twin arm] 256-step online softmax, 1024 programs, scores converted once to `BlockedLayout([1, 4], [2, 32], [4, 1], [1, 0])` against reduced in the MFMA layout: 183.5 and 209.6 µs, 0.875 at 8×64; 261.6 and 308.0, 0.849 at 8×128; 371.9 and 309.9, 1.200 at 16×128; 613.5 and 516.3, 1.188 at 16×256; LDS instructions and barriers in the ISA 7 + 4 against 7 + 6, 10 + 4 against 9 + 6, 11 + 4 against 9 + 6, 20 + 6 against 14 + 6; equal outputs, max and denominator within 2.86e-6 of fp64 (test kernels)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, torch events, median of 7 rounds × 3 launches] 1024 programs of 1 or 4 waves, a 64×64 32-bit tile A → B → A 1024 times, ns per conversion over the three runs: loop alone 73.1–74.1, order flip by index shuffles 661.4–662.8, 4-wave LDS b128 573.9–580.8, 1-wave LDS b32 1518–1522, waves `[4, 1]` → `[1, 4]` (B 128 columns wide, waves 2–3 copies) 1058–1060, i.e. 500.8–1449 ns beyond the loop; flip over 4-wave LDS 1.141–1.153; 1-wave LDS b32 the slowest in every run, 1.43–1.44× the next; per-iteration instruction counts and the 3 `s_barrier` outside a loop from compiled listings (test kernels)
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 10 blocks × 5 launches per arm with an A-vs-A twin arm] 256 dependent steps of an fp32 accumulator → `DotOperandLayout(0, mma, 1)` conversion and an MFMA, two permlane steps against direct (LDS): one wave on 16×16 25.8 and 28.9 µs, 0.892 at 4 programs per CU; 80.9 and 64.3 µs, 1.259 at 16; four waves on 64×16 80.9 and 71.1 µs, 1.137 at 4; 311.3 and 256.8 µs, 1.212 at 16; relative error against fp64 at most 1.6e-6 (test kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of 8 balanced-order clusters of 10 blocks × 5 launches per arm with an A-vs-A twin arm] §9's `tile16` (16 rows, BK 64, 4 waves) as complete variants: no conversion (F0), B converted from a coalesced load (CB), A converted (CA), a preshuffled B loaded in the operand layout (PS); µs with a 256 MiB weight flushed (16 rows, N 32768, K 4096): F0 66.25, CB 63.33, CA 67.81, PS 63.18 at BN 64, F0 79.25, CB 93.55, CA 100.23, PS 62.54 at BN 256; with a 2 MiB weight reused (1024 rows, N 1024, K 1024): F0 31.14, CB 21.13, CA 19.42, PS 21.20 at BN 64, F0 21.01, CB 17.16, CA 19.70, PS 13.25 at BN 256; CB/PS 1.002 and 1.496 flushed, 0.997 and 1.295 reused; CB/F0 0.957 at BN 64 flushed (95% interval over the clusters 0.9545–0.9593), 0.679 reused; LDS and barrier instructions per K step F0 0, CB 6 (24 at BN 256), CA 5, PS 0; max relative error 3.2e-3 (test kernels)
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=10, torch events, each reading the median of 5 calls, arm order rotated every round] the §3 chain re-written, 256 steps of an fp32 `[16, 16, 4]` accumulator converted to `DotOperandLayout(0, mma, 4)` and multiplied, `[W, 1]` waves (trivial conversion) over `[1, W]` (through LDS): 64×64 at 4 waves 1.179 at 4 programs per CU, 1.062 at 16; 128×64 at 4 waves 0.941 at 4, 0.906 at 16; 32×32 at 2 waves 0.849 at 4; no spill (test kernels)
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=9, torch events, each reading the median of 10 launches, arm order alternated every round] a 1 GiB read, one row-major tile per program in `BlockedLayout([1, V], [1, 64], [4, 1], [1, 0])`, 4 waves, summed; GB/s ratio bf16 `V` 8 over 1 0.970, fp32 4 over 1 1.014, u8 16 over 1 1.192; bf16 `[16, 512]` at `V = 8` 4 `global_load_dwordx4` and 35 VGPRs, at `V = 1` 32 `global_load_ushort` and 58 (test kernels)
- E27 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=12, torch events, each reading the median of 5 calls, arm order rotated every round, lane split chosen on rounds 1–6 and compared on 7–12] 400 dependent row or column sums of an fp32 tile per program, 2048 programs, wave-local over cross-wave in `size_per_thread=[4, 1]`, `order=[0, 1]` (64×64 and 32×256, 4 and 8 waves): axis 0 0.41–0.77 in all four, axis 1 slower at 64×64 and 8 waves (1.089), 0.60 at 32×256 and 8 waves (test kernels)
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one process, CUDA events after a 1 GiB read flush, median of 36 readings per arm over 3 passes of 12 rotated rounds] a minimal one-row-per-program RMSNorm (bf16, 4 warps) at hidden 6144 and 4096 tokens, the row as one power-of-two chunk with a mask against three chunks: pad over split 0.9384, pad slower in 2 of 36 rounds; outputs within 1 bf16 ulp of an fp64 reference (a test kernel)
- E29 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per comparison, CUDA events, median of 36 readings per arm over 3 passes of 12 rotated rounds] §9's `tile16` (BK 64, 4 waves) as complete variants; row-major B loaded in the operand layout (F0) over a 16×16-preshuffled B (PS): 16 rows, N 32768, K 4096 (256 MiB, flushed) 1.148 at BN 64, 1.212 at BN 256; 1024 rows, N = K = 1024 (2 MiB, reused) 1.480 at BN 64, 1.860 at BN 256; the six other cells (BN 128 on both; BN 64 and 256 at 16 rows, N 16384, K 8192, flushed, and at 512 rows, N 2048, K 512, reused) 1.090–1.690; B converted from a coalesced load (CB, `CONVERT_B=1`) over F0: first shape 0.923 at BN 64, 1.153 at BN 256; second shape 0.667 at BN 64; N 16384, K 8192 1.443 at BN 64; CB 6 LDS and barrier instructions per K step at BN 64, F0 none (test kernels)
- S1 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:327 `gluon_to_ttgir` runs inliner, `resolve_auto_encodings` (:333; it assigns `AutoLayout` values only, lib/Dialect/Gluon/Transforms/ResolveAutoEncodings.cpp:21-37), SCCP, loop-aware CSE, the Gluon canonicalizer, loop unroll, select/if combine, warp pipeline and warp groups (:332-340); `add_infer_coalesced_encodings` is bound (python/src/passes.cc:153) and called by no AMD pipeline
- S2 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:269 `make_ttgir`, the plain-Triton path, runs coalesce (:269), remove-layout-conversions (:271, :274) and accelerate-matmul (:273); 64 threads per warp for gfx950 (:114), num_warps a power of two (:116-117)
- S3 triton-lang/triton@c01b677:lib/Dialect/Gluon/Transforms/Canonicalize.cpp:53 the Gluon canonicalizer excludes the patterns "that modify layouts, especially `ConvertLayoutOp` patterns"
- S4 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:220 Gluon rejects `can_reorder`; view ops infer their result layout; `arange` without a layout gets AutoLayout (:215; `full` :234); a binary op between two layouts raises "Layout mismatch in broadcast" (:206); `expand_dims` needs a SliceLayout sliced on the expanded axis (:145); `to_linear_layout` returns a DistributedLinearLayout (SharedLinearLayout for a shared layout) constexpr (:383); `gather` (:559): same rank (:566), other extents equal (:571-577), result in the index's shape and layout (:579)
- S5 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:3863 a layout's lanes must equal the module's threads per warp, its warps (:3877) the context's num_warps; a dot whose operands are not dot-operand encodings fails ("Dot's a/b's encoding should be of DotOperandEncodingAttr", :3182; "mismatching encoding between A and B operands", :3196), as do unequal kWidths ("mismatching kWidth between A and B operands", :3199); `tryJoinOnAxis` (:697): a join adds a size-2 register basis (:701-704), a split needs one, "requires at least 2 elements per thread" (:726-729); the MFMA operand swizzle `composeSharedLayoutForOperand` (:2652): 64 banks on version 4 (:2681), `perPhase` (:2689), `maxPhase` (:2690-2691)
- S6 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py:50 `mfma_scaled` asserts an AMDMFMALayout accumulator and DotOperandLayout operands whose parent is that layout (:51-54); `get_mfma_scale_layout(dot_operand_layout, shape, scale_factor=32)` returns a DistributedLinearLayout (:94; lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:1673); `compute_efficient_padded_shared_layout(dot_operand_layout, shape, dtype, is_k_contig=True)` (:122), whose binding python/src/gluon_ir.cc:1326 calls `composePaddedLayoutForAsyncCopyCDNA4(..., useAsyncCopy=true, warpSize=64)` (:1366), the function the plain-Triton pipeliner calls (third_party/amd/lib/TritonAMDGPUTransforms/LowerLoops.cpp:286, Utility.cpp:519)
- S7 triton-lang/triton@c01b677:lib/Dialect/Triton/IR/Ops.cpp:326 `DotScaledOp::verify` checks scale shapes only, deducing the scale factor from them ("scale factor must be 16 or 32. Got …", :391)
- S8 triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp:474 "TODO: unsupported scan layout" unless `ScanLoweringHelper::isSupported`, which accepts a BlockedLayout only (lib/Analysis/Utility.cpp:526-531)
- S10 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_layouts.py:60 BlockedLayout(size_per_thread, threads_per_warp, warps_per_cta, order, cga_layout=[]) (fields :71-75); SliceLayout(dim, parent) (:122), rank = parent rank - 1 (:151); DistributedLinearLayout(reg_bases, lane_bases, warp_bases, block_bases, shape) (:165); DotOperandLayout(operand_index, parent, k_width) (:223), docstring "Number of elements per 32-bits" (:230); `format_tensor_view` and `format_hardware_view` print a layout (:24)
- S13 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_layouts.py:16 AMDMFMALayout(version, instr_shape, transposed, warps_per_cta, element_bitwidth=None, tiles_per_warp=None, cga_layout=[]); version 4 is gfx950 (:34); defaults 32 and all-ones (:53-56); `verify` (:81-89) checks only version, the M x N pair, bitwidth and rank
- S14 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:486 accumulator tile: 4 registers along M (not transposed) or N (transposed), lanes over the other dimension (:473 height 4 for 32-bit, 1 for 64-bit), 64x4 must be transposed (:481); tiles_per_warp[N] registers, then N warps, then remaining N tiles, then tiles_per_warp[M], then M warps (:539-557); operand layout (:749): k_width K-consecutive registers, lanes over the non-K dimension then K (:753), K repeats in registers (:768), tiles_per_warp (:774), then the MFMA's warps (:785)
- S15 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:375 a transposed layout swaps A and B in the instruction; the 4x64 broadcast asserts a non-transposed layout (:360)
- S23 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_layouts.py:456 SwizzledSharedLayout(vec, per_phase, max_phase, order, cga_layout=[]); PaddedSharedLayout(interval_padding_pairs, offset_bases, cga_layout, shape) (:505), powers of two (:590-602), `with_identity_for(pairs, shape, order)` with identity bases in `order` (:608-623), padding after every interval (include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td:223); SharedLinearLayout(offset_bases, block_bases=[], alignment=16) (:631), shape from the largest basis (:660), `alignment` the allocation's byte alignment (lib/Dialect/TritonGPU/IR/Ops.cpp:765)
- S24 triton-lang/triton@c01b677:include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td:85 with vec=2 "the element at (r,c) has value ((c / 2) ^ r) * 2 + (c % 2)" (:88); the linear form reduces the XOR modulo the row (LinearLayoutConversions.cpp:83)
- S25 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/Utility.cpp:152 the padded layout: 1- or 2-byte elements (:177), the instruction's non-K size (:185) 16 or 32 (:194), k_width 4, 8 or 16 (:198), `ds_read_b128` or `ds_read_b64_tr` (:223-224), padding 2·k_width or k_width (:234-236), no conflict tolerated for b128 (:259), one interval per wave instruction (:288)
- S28 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Types.cpp:160 a shared layout's rank equals the shape's or is one less, and `.index` keeps the parent's layout (python/triton/experimental/gluon/language/_semantic.py:428-430); every LDS dimension but the first is a power of two (:98-105); so is every tensor dimension (python/triton/_utils.py:63, :68-69)
- S29 triton-lang/triton@c01b677:python/src/gluon_ir.cc:803 the AMD branch of `get_shared_bank_conflicts` asks the shared layout for a `vector` input dimension (assertion at lib/Tools/LinearLayout.cpp:292); a padded layout aborts earlier, in `toLinearLayout` (:792; lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:1379 "unknown layout"); trivial means identical encodings or a minimal conversion over registers only (:196), and the TypeError prints both linear layouts (python/triton/experimental/gluon/language/_semantic.py:246)
- S31 triton-lang/triton@c01b677:third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp:204 direct-to-LDS lanes are 128 or 32 bits
- S33 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp:788 a swizzled async-copy destination (max_phase not 1) needs source swizzling: a per-lane `shuffleIdx` (:419), a `ds_bpermute` (Utility.cpp:121); stores predicate off redundant threads (`getFreeVariableMasks`, `emitRedundantThreadPredicate`, :1646-1648), as do buffer stores (:1971-1973) and atomics (:2278-2280); loads do not
- S38 triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp:62 warps or CTAs move: through LDS; lanes (:68): shuffles or LDS (:72); registers (:77): reorder; equivalent layouts (:82): no code; the LDS path stores and loads the tile in rounds with a barrier between (:230; a wave sync when no warp moves, :218-222); scratch size third_party/amd/lib/Analysis/AMDGPUAllocation.cpp:15
- S39 triton-lang/triton@c01b677:lib/Analysis/Utility.cpp:1311 in-warp shuffles only with fewer than two mixed register-lane transpositions; they are `shuffleXor` when the lane permutation is trivial, else `shuffleIdx` (lib/Conversion/TritonGPUToLLVM/ConvertLayoutOpToLLVM.cpp:526-531), on CDNA4 DPP for xor mask bits 0-3 and permlane swaps for 16 and 32, or a `ds_bpermute` (third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp:161, :221); a gather is warp-local only with the gather axis off the warps in both layouts (:1128) and the same warp (:1143) and lane (:1155) mapping of the other dimensions (`isWarpLocal`, :1096), else through shared memory (lib/Conversion/TritonGPUToLLVM/GatherOpToLLVM.cpp:43-46; warp-local, one `shuffleIdx` per index register and per source register of its column, then a select, :297-333); a shuffle of data up to 32 bits is one `ds_bpermute`, of 64-bit data two (third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp:84-113)
- S40 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertLayoutOpToLLVM.cpp:44 one transposition of a register bit with lane bit 4 or 5 (:69) becomes `permlane16.swap`/`permlane32.swap` (:92), ahead of the generic path (TritonGPUToLLVM.cpp:157); a register-only conversion of 8-bit elements becomes `llvm.amdgcn.perm` byte permutes (:739, :301)
- S46 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py:12 `gl.amd.slice(source, shape, offsets)` keeps the layout; extent and offsets align to its CTA tile; `ExtractSliceOp::verify` (third_party/amd/lib/Dialect/TritonAMDGPU/IR/Dialect.cpp:143): every destination element held by a source register (:209-214), equal lane and warp bases (:218-222)
- S49 triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp:54 a reduction works within each thread, then within the warp (:58), then, while warps remain on the axis, through a layout conversion and another warp step (:78-92); result `SliceLayout(axis, ·)` (lib/Dialect/TritonGPU/IR/Dialect.cpp:2971); LDS scratch third_party/amd/lib/Analysis/AMDGPUAllocation.cpp:55; on CDNA4 lane bit 5, or bits 4-5, by permlane swaps (third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp:342-379)
