---
title: "The matrix core from Gluon on gfx950: mfma, mfma_scaled and dot_fma"
kind: language-note
gens: [gfx950]
triton: 3.8.0
basis: source-semantics
sources:
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_ops.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_layouts.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_layouts.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py
  - triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py
  - triton-lang/triton@c01b677:python/triton/language/semantic.py
  - triton-lang/triton@c01b677:python/triton/knobs.py
  - triton-lang/triton@c01b677:third_party/amd/backend/compiler.py
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/MfmaGroup.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/AccelerateAMDMatmul.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/FMA.cpp
  - triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp
  - triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp
  - ROCm/aiter@dbd8bf5:aiter/ops/shuffle.py
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/dsa_sparse_mla_many_tokens_gluon.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# The matrix core from Gluon on gfx950

Which Gluon matrix call, `instr_shape` and `k_width` per operand format, what they become on gfx950, and how the
library's kernels ([../kernels/kernel_library.md](../kernels/kernel_library.md) §1; MoE labels:
[../moe.md](../moe.md) §1) feed operands and scales. Layouts: [layouts.md](layouts.md); data movement: [memory.md](memory.md); rounding recipes:
[../numerics.md](../numerics.md).

## Route here when

- You choose between `gl.amd.cdna4.mfma`, `gl.amd.cdna4.mfma_scaled` and `gl.dot_fma`, or an `instr_shape` and
  `k_width`, for an operand format.
- An fp8 block-scaled or MXFP4 kernel must get operands, e8m0 scales or preshuffled weights into the matrix core, or
  write activations in the format an MXFP4 consumer reads.
- A GEMM with M ≤ 8 leaves most rows of the 16-row instruction idle.
- A matrix call fails to compile, or you want the instruction it became and its rate.

## 1. The instruction menu on gfx950 (`version=4`)

The accumulator's `gl.amd.AMDMFMALayout(version=4, instr_shape=[M, N, K], ...)` names the instruction; the lowering
looks shape and operand types up in a fixed table (S1). MAC/cycle from Table 28 of the ISA
([ch07 §7.1.2](../../hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md);
[matrix_core.md](../../hardware/gfx950/matrix_core.md) §4); TFLOP/s from a register-resident chained-MFMA
microbenchmark *(field, E1)*.

| Gluon call, operands | `instr_shape`, `k_width` | gfx950 instruction | MAC / cycle | TFLOP/s |
|---|---|---|---|---|
| `mfma`, bf16 or fp16 | [16,16,32], 8 | `v_mfma_f32_16x16x32_bf16` / `_f16` | 512 | 2447–2468 (bf16) |
| `mfma`, bf16 or fp16 | [32,32,16], 8 | `v_mfma_f32_32x32x16_bf16` / `_f16` | 512 | 2435–2452 (bf16) |
| `mfma`, fp8 e4m3 | [16,16,32], 8 or 16 | `v_mfma_f32_16x16x32_fp8_fp8` | 512 | 1.0× bf16 |
| `mfma_scaled`, e4m3 | [16,16,128] / [32,32,64], 16 (32 with `None` scales) | `v_mfma_scale_f32_16x16x128_f8f6f4` / `_32x32x64_` | 1024 | 2.0× bf16 |
| `mfma_scaled`, e2m1 | [16,16,128] / [32,32,64], 16 (bytes) | the same two | 2048 | 3.80–3.92× / 3.69–3.82× bf16 |
| `mfma`, fp32 | [16,16,4] / [32,32,2], 1 or 4 | `v_mfma_f32_16x16x4_f32` / `_32x32x2_f32` | 32 | 1/15.7–1/15.8 bf16 |
| `mfma`, fp64, `element_bitwidth=64` | [16,16,4], 1 | `v_mfma_f64_16x16x4_f64` | 16 | 1/31.7–1/31.5 bf16 |
| `mfma`, fp16 | [4,64,64], 4 | 16 × `v_mfma_f32_4x4x4_16b_f16` *(field, E6)* | 128 | 0.25× bf16 |
| `gl.dot_fma`, bf16 into fp32 | `BlockedLayout` accumulator, `k_width` 0 | `v_dot2c_f32_bf16` (VALU) | | not measured |

- **`instr_shape[2]` must equal a table entry's K** (S1, S2; else §10). The older bf16/fp16 [16,16,16] and [32,32,8]
  run at half the rate *(field, E1, E16)*.
- **Plain `mfma` on fp8 stops at 16x16x32 and 32x32x16** (S1). The K = 128 / 64 F8F6F4 instructions are reached only
  through `mfma_scaled`; plain Triton's `tl.dot` gets them through `AccelerateAMDMatmul` (S3), which Gluon does not run
  (S4).
- **`mfma_scaled` with `None` scales keeps the scaled opcode** at 2.0× bf16, with 0x7F (E8M0 1.0) scales (S5)
  *(field, E1)*.
- **Scale tensors cost up to about 3% in one dependent chain** *(field, E17, E24)*.
- **Tune the shape in the kernel, not by microbenchmark rate** (scaled e2m1 32x32 was 2.4–4.4% slower *(field, E4)*;
  VALU shadow: [../../attention/mfma_layout.md](../../attention/mfma_layout.md) §1; power cap:
  [../../gemm/mainloop.md](../../gemm/mainloop.md) §5).

## 2. Picking the instruction per operand format

| Operands | Call and shape | Section |
|---|---|---|
| fp8 e4m3 × e4m3 with fp32 block scales | `mfma_scaled(a, None, "e4m3", b, None, "e4m3", zeros)` per 128-K group, scales folded in VALU | 2.1 |
| MXFP4 (e2m1, e8m0 per 32) | `mfma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)`, scales in `get_mfma_scale_layout` | 2.2, §3 |
| MXFP8 against MXFP4 or MXFP8 | `mfma_scaled(a, sa, "e4m3", b, sb, "e2m1" or "e4m3", acc)`, `k_width` 16 on both; 1024 MAC/cycle | 2.2, §5 |
| bf16 against MXFP4 | no `mfma_scaled` ("Unsupported lhs_format: bf16"): quantize bf16 where the bound allows ([../numerics.md](../numerics.md) §1, §3), or `scaled_upcast` weights to bf16 then `mfma` [16,16,32] at 0.255–0.262× e2m1's rate *(field, E1)* | 2.2 |
| e4m3 fp8 against bf16 or fp16 | promote fp8 exactly to the partner's type; do not round an fp16 partner to bf16 *(field, E14)* | 2.3 |
| bf16 × bf16 | `mfma` [16,16,32] or [32,32,16], `k_width` 8 | 2.4 |
| Products that must retain fp32 accuracy | fp32 `mfma` [16,16,4]; fp32 × bf16: split the fp32 operand into three bf16 terms | 2.5 |
| No operand reuse, or one or two rows | FMA + `gl.sum`: 0.94–0.96× the fp32 MFMA's time on 128×128 states *(field, E9)*; rows: 2.6 | 2.6 |

### 2.1 fp8 e4m3 with fp32 block scales: one partial per 128-K group

Give each 128-K group its own partial from a zero accumulator,
`gl.amd.cdna4.mfma_scaled(aa, None, "e4m3", bb, None, "e4m3", zero)` on
`aa = gl.amd.slice(a, (M, 128), (0, GROUP * 128))` and `bb = gl.amd.slice(b, (128, BN), (GROUP * 128, 0))`, then fold
it with the two scales in fp32 ([../numerics.md](../numerics.md) §4, §6, [../gemm.md](../gemm.md) §2). With [32,32,64]
a group is two instructions: chain two calls on one zero-started partial, then fold once.

- `gl.amd.slice(t, shape, offsets)` keeps the layout without moving data (S8), and compiles only where the slice's
  shape and K offset are multiples of the operand's lane sweep `(64 / nonK) · k_width` *(field, E16)*; for packed
  uint8, K counts bytes.
- The fp32 scales cannot ride the E8M0 scale operand ([matrix_core.md](../../hardware/gfx950/matrix_core.md) §2); one
  [16,16,128] instruction holds exactly one 128-K group (§5).
- F8F6F4 runs at twice plain fp8 16x16x32 (1.995–2.008×) in a register-operand microbenchmark with unit scales,
  not compared in a kernel *(field, E1)*.
- Exception: on a rank-3 (batched) layout `mfma_scaled` with `None` scales fails (§4, §10); MM256-FP8's 8-route down at
  1–16 tokens runs plain fp8 `mfma` [16,16,32] with the same fold.

### 2.2 MXFP4: e2m1 operands with e8m0 scales

The instruction decodes fp4 and applies the scales in hardware, at 3.82–3.92× bf16, timed with unit scales only *(field, E1)*. The activation
quantization: [../numerics.md](../numerics.md) §1, §3. A compiled tile: §3.

- **Operands** are `uint8`, two e2m1 per byte along K: A `[M, K/2]`, B `[K/2, N]` (S12). Host code passes fp4 weights
  and e8m0 scales as `.view(torch.uint8)` (S62).
- **Scales** are `uint8` E8M0: A's `[M, K/32]`, B's `[N, K/32]` (N first, unlike B). Only the shape is checked (S12):
  **trap**, a transposed scale with M = K/32 compiles and is wrong (relative error 0.84 *(field, E5)*).
- **Scale layout**: `gl.amd.cdna4.get_mfma_scale_layout(operand_layout, scale_shape)`, factor 32 only (S6); it matches
  the ISA's scale lane map ([matrix_core.md](../../hardware/gfx950/matrix_core.md) §2). Up to four scale bytes share a
  VGPR, K steps first (S14), selected per instruction by `op_sel`. A hand-built linear layout can compile and be wrong
  (relative error 1.08 *(field, E5)*); a `BlockedLayout` fails (S14).
- **A missing scale is 1.0** (0x7F, S5): `mfma_scaled(a, None, "e2m1", b, sb, "e2m1", acc)` scales B only.
- **`0xFF` is NaN**: a 0xFF row of scales gave a NaN row *(field, E5)*. Load masked scale bytes as 127, masked words as
  `0x7F7F7F7F`.
- **Mixed formats** (S6) run at the F8 rate; give an fp8 operand `k_width` 16 (§5) *(field, E5)*.
- **Upcast instead**: `gl.amd.cdna4.scaled_upcast(w, s, gl.bfloat16, axis=1)` takes raw E8M0 bytes already expanded
  over each 32-group (S6; otherwise wrong *(field, E5)*). Upcast + bf16 GEMM beat quantize + scaled GEMM only at
  M ≤ 16 on one-wave tiles (0.823–0.863×, the saved quantize launch) and lost from M = 128 *(field, E15)* and on most
  other tiles *(field, E19)*, one run each; the two compute different targets, X·dequant(W) against
  quant(X)·dequant(W).

### 2.3 fp8 against a 16-bit operand: promote to the partner's type

Against bf16, `.to(gl.bfloat16)` (two `v_cvt_scalef32_pk_bf16_fp8` per four values, S16) and bf16 [16,16,32]; against
fp16, convert to fp16. Finite E4M3FN is exact in both; rounding an fp16 partner to bf16 put 2034/2048 outputs outside
the fp32 bound *(field, E14)*. Fold block scales as in 2.1.

- Load the fp8 data in a layout whose per-lane run equals the bf16 operand's, so the convert stays in registers: DSA
  8-head reads K into `BlockedLayout([16, 1], [4, 16], [1, 4], [1, 0])`, converts, and hands it to
  `DotOperandLayout(1, mma, 16)` ([cases/dsa_sparse_mla_gluon](../../cases/dsa_sparse_mla_gluon.md) §8);
  `assert_trivial=True` (§7) holds on it.

### 2.4 bf16 × bf16

`[16,16,32]` or `[32,32,16]` with `DotOperandLayout(i, mma, 8)`: eight consecutive K per lane is the instruction's
kBase (§5; S1). Routers, Gram products and P·V use it.

### 2.5 fp32-accurate products

- **State and solves**: fp32 on `[16,16,4]` or `[32,32,2]`, `k_width` 1 (4 makes a transposed accumulator the next A
  operand, §6), at 1/16 of bf16 *(field, E1)*; keep it for algebra that must stay fp32 (all GDN prefill kernels
  *(field, E2)*).
- **fp32 weight × bf16 activation**: split only the fp32 operand into three bf16 terms, three bf16 MFMAs; bf16 × bf16
  products are exact in fp32 *(field, E5)* ([cases/fp8_moe_gluon_dim3072](../../cases/fp8_moe_gluon_dim3072.md) §2;
  [../numerics.md](../numerics.md) §5).
- **Not `input_precision`.** Gluon's `mfma` reads `TRITON_F32_DEFAULT` (S23): `tf32` makes it fail to trace
  ([../debugging.md](../debugging.md) §1); `bf16x3` / `bf16x6` change nothing, their pass runs only for plain Triton
  (S4, S2).

### 2.6 When to skip the matrix core

- **No operand reuse.** GDN decode uses `gl.sum(state * k[None, :], 1)`, no MFMA *(field, E2)*.
- **One or two attention rows.** In one HBM-streaming probe FMA + `gl.sum` was no faster at R = 1 and the padded bf16 MFMA was 5% or more faster
  only from R = 8 (head dim 128) *(field, E15)*; at head dim 256 with 256-key tiles already from R = 2 *(field, E22)*.
- **`gl.dot_fma`**: `BlockedLayout` accumulator, `DotOperandLayout`s of it with `k_width` 0 (S27); bf16 into fp32 is
  `v_dot2c_f32_bf16` (S28).
- **MXFP4 at one token** still uses `mfma_scaled` *(field, E2)*. Against a VALU dot after `scaled_upcast` it ranged
  0.742–1.08× by tile, grid and M (one run) *(field, E15, E23)*: the tile and grid decide.

## 3. One MXFP4 tile, compiled

A 16×16 output tile with K = 128 (one instruction), operands and scales loaded straight into their layouts. Compiles
with Triton 3.8.0 for gfx950 (`num_warps=1`, pointers 16-byte aligned):

```python
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def mxfp4_tile(x_ptr, xs_ptr, w_ptr, ws_ptr, out_ptr):
    # x: [16, 64] bytes (16 rows x 128 fp4), xs: [16, 4] e8m0; w: [16, 64] bytes (row = output feature), ws: [16, 4]
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True,
                                             warps_per_cta=[1, 1])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 16)     # 16 bytes = 32 fp4 per lane
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    as_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_l, [16, 4])   # [M, K // 32]
    bs_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_l, [16, 4])   # [N, K // 32]
    m = gl.arange(0, 16, gl.SliceLayout(1, a_l))
    ka = gl.arange(0, 64, gl.SliceLayout(0, a_l))
    a = gl.load(x_ptr + m[:, None] * 64 + ka[None, :])             # [M, K // 2] uint8
    kb = gl.arange(0, 64, gl.SliceLayout(1, b_l))
    n = gl.arange(0, 16, gl.SliceLayout(0, b_l))
    b = gl.load(w_ptr + n[None, :] * 64 + kb[:, None])             # [K // 2, N] uint8
    sm = gl.arange(0, 16, gl.SliceLayout(1, as_l))
    sk = gl.arange(0, 4, gl.SliceLayout(0, as_l))
    sa = gl.load(xs_ptr + sm[:, None] * 4 + sk[None, :])            # [M, K // 32] uint8
    sn = gl.arange(0, 16, gl.SliceLayout(1, bs_l))
    sj = gl.arange(0, 4, gl.SliceLayout(0, bs_l))
    sb = gl.load(ws_ptr + sn[:, None] * 4 + sj[None, :])            # [N, K // 32] uint8
    acc = gl.amd.cdna4.mfma_scaled(a, sa, "e2m1", b, sb, "e2m1", gl.zeros([16, 16], gl.float32, mma))
    om = gl.arange(0, 16, gl.SliceLayout(1, mma))
    on = gl.arange(0, 16, gl.SliceLayout(0, mma))
    gl.store(out_ptr + om[:, None] * 16 + on[None, :], acc)

# mxfp4_tile[(1,)](x, xs, w, ws, out, num_warps=1)
```

The memory and matrix instructions it became (18 VGPRs, no LDS):

```
global_load_dwordx4 v[10:13], v[2:3], off
global_load_dwordx4 v[14:17], v[2:3], off
global_load_ubyte v8, v[8:9], off
global_load_ubyte v0, v[0:1], off
v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[14:17], v[10:13], 0, v0, v8 op_sel_hi:[0,0,0] cbsz:4 blgp:4
s_nop 7
```

`transposed=True` swaps A and B at the instruction, with their scales (S29). With K = 512 per call, row-major
`[16, 16]` scales take four `global_load_ubyte` per operand; stored as `row * 16 + g % 4 * 4 + g // 4`, one
`global_load_dword`.

## 4. Instruction shape, warps and tiles

- **16x16 or 32x32.** A 32x32 tile holds 16 accumulator VGPRs per lane against 4, and its F8 result is readable 20 wait
  states after the instruction against 12 ([matrix_core.md](../../hardware/gfx950/matrix_core.md) §3). A BM × BN tile
  costs a lane BM·BN / (64 · num_warps) fp32 registers (estimated); [../tuning.md](../tuning.md) §8,
  [../debugging.md](../debugging.md) §2.
- **Who uses which.** The library takes [32,32,64] in a8w8 at M = 128–256, DSA 64-head at 12–32 tokens, DS256 and
  DS512 at 256–4192 tokens, MM256-FP8 from 1024 tokens and MM256-FP4 at 1024 *(field, E2)*.
- **`warps_per_cta`** spreads warps over instruction tiles, N first; `tiles_per_warp=[1, 2]` makes two N tiles adjacent
  (S37).
- **K per call**: at `extent = k_width · 64 / nonK`, 2× and 4× it the instructions chain; at `extent/2` or `/4` the
  accumulator is rescaled (§10 item 4) *(field, E13)* (S34, S50); below kBase even K = extent can fail to compile.
- **M or N below the instruction compiles** (`get_min_dot_size` is (1, 1, 1), S4, S12): rows repeat across lanes and the
  instruction runs in full, saving nothing *(field, E6)*. §8 puts the spare rows to use.
- **Rank-3 layouts** (`warps_per_cta=[B, 1, 1]`): a K split inside the CTA reduced with `gl.sum(acc, 0)`, or one
  route per warp. `mfma_scaled` fails on them (§10): fp8 runs plain [16,16,32] at half the MACs, a cost not isolated in a kernel.
- **4x64 and 64x4**: `[4, 64, K]` must be `transposed=False`, `[64, 4, K]` `transposed=True`; the narrow operand is
  broadcast to 16 blocks (S29).

## 5. `k_width`

Each lane holds `k_width` consecutive K elements of one row (A) or column (B); lanes cover the non-K indices, then K;
past `(64 / nonK) · k_width` registers repeat along K (S32). The docstring's "elements per 32-bits" (S33) is wrong for AMD.

- **Plain `mfma`**: at `k_width` 16 a K of twice the instruction's compiles to two chained instructions *(field, E16)*
  (S34). `k_width` 8 against 16 changes the bf16 sum's last bits (64 of 64 trials), 16x16x32 against 32x32x16 does not
  *(field, E5)*.
- **`mfma_scaled`** hands each instruction kBase elements per lane whatever `k_width` (S34); a K = 256 call matched two
  chained K = 128 calls bitwise *(field, E5)*.
- **A and B must agree.** Plain `mfma` rejects a mismatch; `mfma_scaled` compiles one and is wrong. Use fp8 `k_width`
  16 and packed e2m1 16 bytes: all nine format pairs with real scales then matched *(field, E5)*.

`gl.amd.cdna4.compute_efficient_padded_shared_layout` returns `None` unless `k_width` is 4, 8 or 16 (S6): ask it with a
16-wide layout when reading with 32. LDS layouts: [memory.md](memory.md) §9.

## 6. Accumulators

- **`transposed=True`** (most library kernels): a lane holds four consecutive columns of one row, contiguous for stores
  and row reductions; `False`: four consecutive rows of one column (S37). Take `False` where a lane must own several
  rows (§8's row selections, `[4, 64]` atoms).
- **Chain** by passing the running accumulator, which is an addend (online softmax's rescaled accumulator, a loaded
  bias). fp8 block scales need a fresh zero per 128-K group (2.1); keeping their fold off the critical path:
  [../gemm.md](../gemm.md) §5, [../tuning.md](../tuning.md) §10.
- **An accumulator as the next A operand.** On one wave or waves on M only, a transposed fp32 [16,16,4] accumulator
  already is `DotOperandLayout(0, mma, 4)`; with `k_width` 1 it goes through LDS. Avoiding LDS is not faster by itself
  (0.66–1.33× by shape and occupancy *(field, E12)*): choose by shape and grid ([../gdn.md](../gdn.md) §11,
  [layouts.md](layouts.md) §7).
- **fp32 order** inside an instruction: [matrix_core.md](../../hardware/gfx950/matrix_core.md) §2; bitwise questions:
  [../numerics.md](../numerics.md) §6, §8.

## 7. Operand formats in memory

All ways the library loads an operand with no conversion: [layouts.md](layouts.md) §6.3; streaming weights and scales:
[memory.md](memory.md) §13. KB is the bytes of a stored weight row (K for fp8, K/2 for fp4), KG the stored 32-groups
per row, padded to a multiple of 8 (rows to 256).

**Preshuffled weights.** In aiter's `shuffle_weight(w, layout=(16, 16))` (S64), byte `(n, k)` of expert `e` is at
`e·N·KB + n//16·KB·16 + k//16·256 + n%16·16 + k%16`: a lane's 16-byte `k_width`-16 run is one aligned vector.

**Shuffled e8m0 scales** (aiter's `shuffle_scale`): byte `(n, g)` is at
`(n//32·KG/8 + g//8)·256 + g%4·64 + n%16·4 + g//4%2·2 + n//16%2`, plus `e·N·KG`, so one 32-bit word holds rows n, n+16
× groups g, g+4 — the order the `[32, 8]` scale layout puts in a lane's VGPR (S13, S14).

**Index the stored bytes in the target layout** (`gl.arange` in the layout's `SliceLayout`s): one `global_load_dwordx4`
per 16-byte run, one `global_load_dword` per scale word. Other ways:
- load in the operand layout and prove it with `assert_trivial=True` (S42);
- load each scale's enclosing word and shift out its byte, `(scale_words >> scale_shift).to(gl.uint8)`;
- load whole scale words, split with two `gl.join` levels and permute back
  ([cases/mxfp4_moe_gluon_dim6144](../../cases/mxfp4_moe_gluon_dim6144.md) §9); only reshaped is wrong (0.94
  *(field, E5)*);
- staged in LDS: give the `SharedLinearLayout`'s lowest offset bits to the scale layout's register bits, so
  `.load(scale_layout)` is one `ds_read_b32` instead of four `ds_read_u8`.

**Producers write the format their consumer loads.** For aiter's MXFP4 GEMM: codes row-major, scales as
`dynamic_mxfp4_quant(shuffle=True)` writes them (rows padded to 256, groups to 8, shuffled), pad bytes `0x00`.
**Trap:** aiter's asm `gemm_a4w4` reads the padded groups when K is not a multiple of 256; at 1.0 (`0x7F`) its output
fell to 6–11 dB SNR *(field, E18)*. Write every pad byte. Within one kernel either layout works if both launches agree.

**Whole scale words need aligned 32-row × 8-group blocks**: a `[32, 8]` scale-layout tile with pad rows filled by
`gl.where(row < R, s, 127)` stores one `global_store_dword` per lane; a row mask or 16-row tiles store bytes.

**From LDS**: N-contiguous bf16/fp16 B reads became `ds_read_b64_tr_b16`, fp8 B `ds_read_b64_tr_b8`, for the
`SwizzledSharedLayout` [64,64] / [64,128] tiles compiled only *(field, E16)*
([memory_and_sync.md](../../hardware/gfx950/memory_and_sync.md) §4; [memory.md](memory.md) §8, §9).

## 8. Small M on a 16-row instruction

The instruction runs in full whatever M (§4); the library's kernels choose what the spare rows carry. Speedups are the
whole kernel's against what it replaces (the ruler, [../tuning.md](../tuning.md) §1) and do not isolate the trick:

| Design | Rows and columns of the instruction | Family and sizes |
|---|---|---|
| Fold K groups into the rows | rows (token, K group), columns (feature, K group); keep the diagonal blocks | a8w8 n3072 m = 1: 1.429, n7168 m = 8: 1.840 *(field, E3)* (per size: [../gemm.md](../gemm.md) §3); MM256-FP4, n = 1: 3.444 *(field, E3)* |
| K packed into the rows, split-K over warps | rank-3 [16,16,32], `warps_per_cta=[4, 1, 1]`; keep the matching blocks, `gl.sum` over warps | MM256-FP8, n = 1, 2: 4.115, 3.755 *(field, E7)* |
| Route block diagonal | rows: one token's 8 routes; columns: 8 experts' features; keep block r of row r | MM256-FP4, n = 4, 8, 16: 2.549, 1.977, 1.595 *(field, E3)* |
| Replicate | 16 copies of one route's row, or one row broadcast in registers, keep one accumulator register | DS256, n = 2: 2.186 *(field, E3)*; MM256-FP8, n = 8, 16: 1.841, 1.732 *(field, E7)* |
| Swap A and B | weights as A (features on the 16 rows), the token broadcast over the columns | Qwen2-MoE fp8 experts, n = 8: 1.208 *(field, E7)*; MM64-FP8 down, n = 1, 2, 4: 3.137, 2.912, 1.672 *(field, E3)* |
| P's bf16 residual in the spare rows (attention) | 8 heads interleaved (head = row // 2), `transposed=False`; bf16(P) in row 2h, bf16(P − bf16(P)) in row 2h+1, summed after | Qwen3.5 gated attention, 8 rows: 1.803; DSA 64 heads, 8 tokens: 1.030 *(field, E3)* |

Why the residual pays: [../numerics.md](../numerics.md) §5. The n3072 fold: [../gemm.md](../gemm.md) §4.

- **Keep the selection in registers**: put the K group on low row or column bits and pick with `gl.amd.slice`,
  `gl.split` and `assert_trivial` converts, no LDS or `ds_bpermute` *(field, E2)*
  ([cases/a8w8_gluon_n3072_n7168](../../cases/a8w8_gluon_n3072_n7168.md) §4, §11).
- **MXFP4 variant**: scales stay inside the instruction, so no per-group fold; MM256-FP4 at n = 1 chains over all K and
  gathers the diagonal once at the end.
- **Trap: the constants are coupled.** In that kernel 4 partitions → 1 alone, at 4 warps and a 128-wide K tile, segfaults the compiler (exit −11)
  *(field, E8)*. Change the constants together ([../moe.md](../moe.md) §7, [../debugging.md](../debugging.md) §6).
- For a bf16 plain-Triton small-M GEMM, a 16-row tile carrying one row lost to FlyDSL M = 1 dot / vector kernels
  ([../gemm/small_m_gemm.md](../gemm/small_m_gemm.md) §7). Small-M design: [../gemm.md](../gemm.md) §3, §4,
  [../moe.md](../moe.md) §7, §9.

## 9. Epilogues

- **fp32 to bf16, then the store.** `.to(gl.bfloat16)` is RNE; `fp_downcast_rounding="rtz"` truncates (S16)
  *(field, E6)*. Cast before `gl.convert_layout`: half the LDS bytes. Store mechanics:
  [memory.md](memory.md) §15; conversion costs: [layouts.md](layouts.md) §7, §8.
- **Gate/up split in registers.** Put gate and up in the two halves of the tile's N, round where the reference rounds,
  then `pairs = gl.permute(gl.reshape(rounded, (BM, 2, BN // 2)), (0, 2, 1))`, `gate, up = gl.split(pairs)`. Column
  BN/2 must sit on a register bit: 16 ≤ BN/2 < 16 · `tiles_per_warp[1]`, or BN/2 a multiple of 16 · `tiles_per_warp[1]`
  · `warps_per_cta[1]` ([layouts.md](layouts.md) §3); else "Fp4ToFpOp/SplitOp requires …" (§10). Alternative: two
  accumulators sharing A and its scales.
- **Group quantization after the MFMA** needs the complete group: in the epilogue where one program owns it, else in
  the consumer or a merge pass ([../moe.md](../moe.md) §8; [../numerics.md](../numerics.md) §2, §3;
  [wave_ops.md](wave_ops.md) §7).

## 10. Pitfalls

Compile errors of matrix calls (Triton 3.8.0, gfx950); an `error: …` on stderr precedes `PassManager::run failed`
([../debugging.md](../debugging.md) §4):

| Message | Cause | Fix |
|---|---|---|
| `no matching matrix core intrinsic for mfma version 4 with instruction shape …` | `instr_shape[2]` is no table entry's K | §1 |
| the same for `mfma version 3` | `version=3` on bf16 [16,16,32] (with [16,16,16] it compiles, at half rate) | `version=4` |
| `Dot's a/b's encoding should be of DotOperandEncodingAttr`; `Expected lhs layout to be a DotOperandLayout …` | an operand not in `DotOperandLayout(i, acc_layout, k_width)` | convert or load in it (§7) |
| `ttg.dot_op kWidth parameter is mandatory for MFMA parent`; `… not supported when the parent is a blocked layout` | `k_width` 0 under MFMA; nonzero under `gl.dot_fma` | §5; 0 |
| `mismatching kWidth between A and B operands` | plain `mfma` with unequal `k_width` | §5 |
| `Both operands must be same dtype. Got bf16 and fp16` | plain `mfma` on two 16-bit types | convert one |
| `Unsupported lhs_format: bf16` | `mfma_scaled` takes only e2m1, e4m3, e5m2 | §2 |
| `out_dtype=bfloat16 is unsupported …` | a bf16 accumulator | fp32, cast in the epilogue (§9) |
| `input_precision must be one of ('ieee', 'bf16x3', 'bf16x6'). Got tf32` | `TRITON_F32_DEFAULT=tf32` in the environment | unset it (2.5) |
| `error: Wrong opIdx`; `Incompatible parent encoding` (S63) | A as `DotOperandLayout(1, …)` or B as 0; accumulator in another `AMDMFMALayout` | one `mma` layout for zeros, operands and result |
| an assertion naming `isa<LinearEncodingAttr>` | an `mfma_scaled` scale in a `BlockedLayout` (S14) | `get_mfma_scale_layout` (2.2) |
| `scale factor must be 16 or 32. Got …`; `Operands must have the same scale factor` | a scale's shape | 2.2 |
| `Fp4ToFpOp/SplitOp requires at least 2 elements per thread …` | a split whose halves sit on a lane or warp bit | §9 |
| `Lane and warp dim basis must match …`; `No source register holds the element …` | `gl.amd.slice` off the lane sweep along K | 2.1 |
| `LLVM ERROR: Dimensions must match, ignoring order, but they don't` | `mfma_scaled` on a rank-3 layout (S13) | rank 2, or plain `mfma` (§4) |
| `unhashable type: 'list'` at launch | a list constexpr such as `INSTR=[16, 16, 32]` *(field, E10)* | a tuple ([../debugging.md](../debugging.md) §4) |

A compiler crash kills the process without a traceback (exit −11 or −6, §8); compile the launch alone
([../debugging.md](../debugging.md) §6). The silent ones:

1. **Scale layouts are not checked, nor a transposed scale when M (or N) = K/32** (2.2): use `get_mfma_scale_layout`
   and unshuffle preshuffled bytes (§7).
2. **Masked scales must not load as `0xFF`** (NaN; a masked K group made the whole tile NaN): load 127; with the
   operand masked to 0 as well, the other finite fills tested left the kept outputs unchanged *(field, E5, E20)*. Write every pad byte (§7).
3. **`mfma_scaled` checks no `k_width`.** Unequal values, or fp8 at 32 with real scales or against e2m1, compile and are
   wrong (§5). Use 16 for fp8 and packed fp4.
4. **Small-K rescaling.** At half or a quarter of `k_width · 64 / nonK` plain `mfma` returns `acc / 2 + a·b` or
   `acc / 4 + a·b` (S49, S50) *(field, E6)*, and below kBase even that extent can fail to compile; scaled e2m1 at `k_width` 32 was wrong at small K *(field, E13)*. Pad K (DSA zero-pads its 64
   RoPE columns) or pick a shape whose K fits.
5. **fp64 accumulators need `element_bitwidth=64`.** With the default the call compiles to the fp64 instruction and is
   wrong (1.01× the largest output) *(field, E6)* (S37) *(inferred)*.
6. **fp32 block scales cannot ride the E8M0 scale operands**: rounded to a power of two they change the result (2.1).
7. **`mfma_scaled` with `None` scales summed wrong on constant register operands across a loop** at trip counts 1, 2,
   3, 7; scale tensors or loaded operands were right *(field, E17, E21)*. Check `None`-scale chains against a
   reference.

## Evidence

Triton paths are `triton-lang/triton@c01b677`. "The library" is the set of kernels the examples come from ([../kernels/kernel_library.md](../kernels/kernel_library.md) §1), 154 Triton and Gluon kernels when it was compiled and counted; "the ruler" is [../tuning.md](../tuning.md) §1's, its kernel durations read from Kineto.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, register-operand Gluon microbenchmark: 2048 one-wave programs, a 64×64 fp32 accumulator, 4096 chained MFMA steps, median of 7 rounds of 3 launches, range over 4 runs] TFLOP/s: `mfma` bf16 `k_width` 8 [16,16,32] 2447–2468, [32,32,16] 2435–2452; plain fp8 [16,16,32] 2444–2468; `mfma_scaled` with `None` scales, e4m3 `k_width` 32 [16,16,128] 4899–4934, [32,32,64] 4907–4949, e2m1 `k_width` 16 [16,16,128] 9382–9591, [32,32,64] 9026–9341, e4m3 × e2m1 [16,16,128] 4897–4936; e2m1 [16,16,128] with unit scale tensors (127, the same instruction stream as `None`) 9348–9597; fp32 [16,16,4] 155.2–156.1, [32,32,2] 154.8–156.0. Over bf16 [16,16,32]: plain fp8 0.996–1.004, e4m3 1.999–2.004, e4m3 × e2m1 1.998–2.005 (0.999–1.001 of e4m3 × e4m3), e2m1 3.80–3.92 ([32,32,64] 3.69–3.82), e2m1 with unit scale tensors 3.82–3.92, fp32 [16,16,4] 0.0631–0.0636 ([32,32,2] over bf16 [32,32,16] 0.0635–0.0638), fp64 [16,16,4] without `element_bitwidth=64` 0.0316–0.0317, bf16 [64,4,64] (`v_mfma_f32_4x4x4_16b_bf16`) 0.249–0.250; bf16 [16,16,32] over e2m1 with unit scale tensors 0.255–0.262; e4m3 [16,16,128] over plain fp8 [16,16,32] 1.995–2.008; the older bf16 [16,16,16] 0.499–0.503 and [32,32,8] 0.504–0.505 of their K = 32 / 16 forms (register-resident operands, no memory traffic)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compiled census: each of the library's 154 kernels compiled and benchmarked at the sizes it is built for, every opcode of the kernels' .amdgcn counted] kernels whose compiled code contains `v_mfma_f32_16x16x32_bf16` 73, `_f16` 3; `v_mfma_f32_32x32x16_bf16` 7, `_f16` 1; `v_mfma_f32_16x16x32_fp8_fp8` 3; `v_mfma_scale_f32_16x16x128_f8f6f4` 75, `v_mfma_scale_f32_32x32x64_f8f6f4` 12 (a8w8 n3072 M = 256, n7168 M = 128, n7168 M = 256; DSA 64-head at 12 tokens, 16, 24, 32; DS256 at 256, DS512 at 4096 and 4192; MM256-FP8 at 1024–16384, MM256-FP4 at 1024); `v_mfma_f32_16x16x4_f32` 38, `v_mfma_f32_32x32x2_f32` 8; `v_mfma_f64_16x16x4_f64` 1; `v_mfma_f32_4x4x4_16b_f16` 1; `v_dot2c_f32_bf16` 1; no `v_mfma` or `v_dot2` in 22 (GDN decode 18 with 0 `v_mfma`, gated attention at n = 1 and 2, RMSNorm 2); both plain-Triton bf16 GEMM kernels with `v_mfma_f32_16x16x32_bf16`; a bf16 or fp16 `v_mfma` in gated attention 7 (one kernel each at n = 4, 8, 16, 32, 64, 128, 256), DSA 8-head 3, DSA 64-head 5 (32x32x16), Qwen2-MoE fp8 experts 3; each of the 26 GDN prefill kernels (Qwen3.5 15, Qwen3-Next 11) with `v_mfma_f32_16x16x4_f32` or `32x32x2_f32`; the four MXFP4 MoE kernels built for 1 token (DS256 and DS512; MM256-FP4 and MM64-FP4) each with `v_mfma_scale_f32_16x16x128_f8f6f4`; `ds_read_b64_tr_b8` in 17 (DSA 8: 64-head at 8, 12, 16, 24 and 32 tokens, 8-head at 32, 128 and 256; gated attention 6; DS256 2, at 1024–3072 and 4096–4192 tokens; MM64-FP4 1, at 128–256 tokens); the a8w8 n3072 kernel at m = 1: 3 `v_mfma_scale_f32_16x16x128_f8f6f4`, 40 VGPRs with 8 AGPRs, 10 `v_cndmask_b32`, 2 `v_add_f32_dpp`, 0 `ds_bpermute`, 0 `v_permlane` (the library's 154 kernels)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per value, the ruler (Kineto), speedup against the implementation the kernel replaces] a8w8 kernels that fold K groups into the instruction rows: n3072 m = 1 1.429, m = 2 1.397, m = 4 1.307; n7168 m = 1 1.664, m = 8 1.840; MM256-FP4 (intermediate dimension 512), route block-diagonal down: 4 tokens 2.549, 8 1.977, 16 1.595; DS256, one route per program on 16 replicated rows: 2 tokens 2.186; MM64-FP8 (intermediate dimension 1536): 1 token 3.137, 2 2.912, 4 1.672; Qwen3.5 gated attention decode at 8 rows: 1.803; DSA sparse MLA decode, 64 heads, at 8 tokens: 1.030; MM256-FP4, gate-up with 4 row partitions at 1 token: 3.444 (another run of the ruler)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, register-operand Gluon microbenchmark as in E1] 32x32 over 16x16 rate: bf16 [32,32,16] / [16,16,32] 0.991–0.999, e4m3 `mfma_scaled` with `None` scales [32,32,64] / [16,16,128] 1.000–1.003, e2m1 0.956–0.976; accumulator VGPRs of one bf16 tile in the compiled ISA 4 at 16x16 and 16 at 32x32, in every run
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, Gluon test kernels run twice, against float64 (`mfma_scaled` error as a fraction of Σ|a·b| or of the largest output), values of the newer run] `mfma_scaled` on 16x16x128 tiles: real-scale e4m3 × e4m3 and e4m3 × e2m1 at `k_width` 16 within 1.387e-05 and 2.589e-08 of Σ|a·b|, all nine format pairs with real scales within 1.622e-05; A `k_width` 16 against B 32: 1.198 of the largest output; fp8 `k_width` 32 with real scales 0.795, against e2m1 with unit scales 1.12; one K = 256 call bitwise equal to two chained K = 128 calls in 64 of 64 trials at `k_width` 16 and 32. One MXFP4 16x16 tile, K = 512, random scales in 126..128: scales passed transposed ([16,16]) compile, relative error 0.8424; a linear scale layout with lane bits on the groups first 1.078; A's row-3 scales all 0xFF: output row 3 all NaN, the other rows exact; masked scale bytes 127 and words 0x7F7F7F7F exact; `scaled_upcast` to bf16 bitwise for all 16 codes with s in {120, 127, 130} constant along a row, 0.5625 of the elements right with s changing every two; whole scale words only reshaped 0.9401 (newer run); aiter `dynamic_mxfp4_quant(shuffle=True)` against a reference packing of the e8m0 scales padded to (256, 8) and shuffled, at (M, K) = (33, 256), (255, 288), (1, 64): valid bytes equal, of 5631 pad bytes 4735 zero and 11 0x7F; aiter `gemm_a4w4`, N = K = 256 at M = 1, 33, 255: 0xFF in the row-padding scale bytes changed no output. Random 64x64x1024 bf16 trials, each variant run 3 times: 16x16x32 against 32x32x16 at `k_width` 8 bitwise equal in 64 of 64; `k_width` 8 against 16 different in 64 of 64, at most 1.625 ulp of Σ|w||x|, each variant repeatable; bf16 × bf16 products in fp32's normal range equal to float64 bitwise, 16384 through a bf16 MFMA and 748591 on the VALU
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, Gluon test kernels run once each, against float64 or torch] bf16 [16,16,32] K = 16 `k_width` 8 within 0.32 ulp of acc/2 + a·b, K = 32 `k_width` 16 within 4.8e-08, `mfma_scaled` [16,16,128] K = 64 `k_width` 32 within 3.5e-08, each at least 2.0 from acc + a·b; the rtz bf16 downcast equal to the fp32 bits >> 16 on 1049088 values (4 `v_perm_b32`, no `v_cvt_pk_bf16_f32`); a 64x64 `convert_layout` through LDS 16384 bytes as fp32, 8192 as bf16; a [4,16] tile on bf16 [16,16,32] relative error 3.4e-08 with 1 MFMA, 9 global loads and 1 store, as at [16,16]; [4,64,64] fp16: 16 `v_mfma_f32_4x4x4_16b_f16`, relative error 1.0e-07; an fp64 16x16x16 product on [16,16,4] relative error 2.0e-16 with `element_bitwidth` 64, 1.009 with 32; one-wave fp32 (A·B)·B2 with the accumulator relabelled 1.05e-07 or moved by two permlane steps 1.38e-07, neither through LDS
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per value, the ruler (Kineto), speedup against the implementation the kernel replaces] Qwen2-MoE fp8 experts, weights as the A operand: 8 tokens 1.208; MM256-FP8 (intermediate dimension 384): 1 token 4.115, 2 3.755, 4 2.452, 8 1.841, 16 1.732 (one run of the ruler)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, the kernel as written and a modified copy alternated, 4 rounds each] MM256-FP4 at 1 token, gate-up row partitions 4 → 1 alone (4 warps, BK 128): the modified copy crashed its process in 4 of 4 rounds (exit −11; its standalone compile also −11, in LLVM code generation); the kernel as written measured 3.570, 3.561, 3.545, 3.535 (MM256-FP4 at 1 token)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=5, 8192 programs of 4 waves, each reading one 128x128 fp32 state (537 MB per launch) and computing Sᵀq; median of 9 rounds of 5 launches] FMA + `gl.sum` 89.75–91.74 µs against the fp32 [16,16,4] MFMA with q padded to 16 rows 93.86–97.19 µs, ratio 0.944–0.957, outputs within 4.2e-07–5.4e-07 relative of each other; both read 5.5–6.0 TB/s (estimated from bytes and time) (GDN-decode-shaped microbenchmark)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a Gluon kernel compiled, then launched] a list constexpr `INSTR=[16, 16, 32]` compiled and its launch raised `TypeError` "unhashable type: 'list'"; `INSTR=(16, 16, 32)` launched, max error 2.4e-07
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run: 8 consecutive balanced repeat clusters per setting, each 9 or 10 blocks of 5 launches, no flush] 256-step fp32 chains (A·B)·B2, contiguous inputs, at 4 / 16 programs per CU, time over the direct `k_width` 1 chain (through LDS): `k_width` 4 0.664 / 1.018 (1-wave 16×16), 0.893 / 1.313 (4-wave 64×16), 0.905 / 0.980 (1-wave 64×64); relabelled K 0.661 / 0.987 (16×16), 0.901 / 1.332 (64×16); two permlane steps 0.892 / 1.259 (16×16), 1.137 / 1.212 (64×16); error against fp64 ≤ 1.6e-6 (relabel, two steps) and ≤ 2.587e-6 (`k_width` 4) (Gluon microbenchmark)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, two GPU runs, against float64] per run: 138 plain `mfma` variants (bf16, fp16, e4m3, e5m2; new 16×16 / 32×32 and old 16-bit shapes; `k_width` 4, 8, 16 ≥ kBase; K ≥ 4; 54 below the operand's K extent) matched the ISA and the nonzero-accumulator formula (acc / 2 or acc / 4 + a·b below the extent), normalized error 3.2e-8–7e-8; `mfma_scaled` with `None` scales compiled in 25 of 32 variants, 22 matched (3.1e-8–6.5e-8), and e2m1 at `k_width` 32 was wrong at packed K = 32 / 64 on [16,16,128] and 32 on [32,32,64], normalized errors 1.00 / 0.95 / 0.93
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, two GPU runs, eight seeds each, both operand orders, K = 32] e4m3 promoted to fp16 against an fp16 operand on an fp16 MFMA: worst error over bound ≤ 0.012290 with bound 32·2^-23·Σ|a·b|; with the fp16 partner rounded to bf16 instead, 2034 / 2048 and 2032 / 2048 outputs outside the bound; e5m2 and extreme inputs not tested
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run, flushed calls, arms alternated over passes] scores: 1024 programs each streaming bf16 keys [2048, 128], 256-key tile, 4 warps, the same key loads in every arm, five passes; at R = 1 / 2 / 4 / 8 / 16 query rows FMA + `gl.sum` over the padded bf16 MFMA 1.002 / 0.964 / 0.974 / 1.882 / 2.884 (95.0 / 106.4 against 94.8 / 110.4 µs at R = 1 / 2), `gl.dot_fma` over it 0.977 / 0.955 / 0.995 / 1.104 / 1.662, relative error ≤ 2e-7. bf16 × MXFP4, W [4096, 4096], three passes, M = 1 / 2 / 16 on 16×16×512 one-wave tiles and M = 128 / 1024 / 4096 on 128×128×256 four-wave tiles: `scaled_upcast` + bf16 GEMM over quantize + scaled GEMM 0.823 / 0.830 / 0.863 / 1.492 / 1.469 / 1.496, over the scaled GEMM alone 1.039 / 1.032 / 1.072 / 1.588 / 1.569 / 1.585; quantizing changed values by up to 0.247 of the group max; at M = 1 / 2 (256 one-wave programs, 16-row tile, BK 512) the scaled MFMA 14.27 / 14.48 µs against a VALU dot after `scaled_upcast` 14.04 / 19.52 µs (1.016 / 0.742) (Gluon microbenchmarks)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, two runs: compile-only checks and register-loop timings of two passes each] bf16 and fp16 operands loaded at `k_width` 16 compile without accumulator rescale at K = 64 / 128 / 256 (16×16) and 32 / 64 / 128 (32×32), with it at half or a quarter of those; at `k_width` 16 a K of twice the instruction's compiles to two instructions on one accumulator; srcA widths: new bf16 / fp16 shapes 4 VGPRs, fp8 16x16x32 2, fp32 16x16x4 1, old fp16 shapes 2; `gl.amd.slice` of a K = 128 operand (2464 slices): of 1032 power-of-two slices 140 compiled and 892 failed, exactly the shape and offset multiples of `(64 / nonK) · k_width`, all 1432 others failed; LDS reads of bf16 / fp16 [64,64] with waves [2,2]: B 8 `ds_read_b64_tr_b16`, A 4 `ds_read_b128`; fp8 [64,128] B 8 `ds_read_b64_tr_b8`; fp16 over bf16 register-loop rate at the same shape, constant 1.0 operands, 0.995–1.001 (16×16) and 0.982–1.014 (32×32), new over old fp16 shape 1.979–1.988 (16×16) and 1.950–1.988 (32×32)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per format, register-resident loop of one dependent chain of [16,16,128] `mfma_scaled`, 12 position-balanced blocks of paired times, 90% intervals; A/A 1.000 and 1.001] time over `None` scales: scale tensors loaded before the loop 1.002 (e4m3, 1.0001–1.0034; e2m1, 1.0009–1.0035), loaded inside the loop 1.001 (e4m3, 1.0006–1.0020) and 1.003 (e2m1, 0.9991–1.0077); an inline-asm loop of the unscaled `v_mfma_f32_16x16x128_f8f6f4` 1.023 (e4m3) and 1.056 (e2m1), not matched in scheduling or unrolling; with four independent chains the `None` arm summed wrong in both formats (998 for e4m3 and 966 for e2m1 against 1030 at the first wrong element, in the run that printed them) while the scaled and unscaled arms were right, so it was not timed; with 32 cycles of padding before the consumer the e4m3 `None` arm was right, the e2m1 one still wrong
- E18 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, aiter dbd8bf5, N=3 calls per arm, SNR against an fp64 product of the dequantized operands] aiter `gemm_a4w4` on its asm path (B and both scales shuffled), M×N 1024×1024 and 256×3072: with the padded scale groups at `0x7F` 5.93 / 7.79 / 10.74 dB at K = 2880 / 2944 / 3008 and 7.41 dB at K = 4160 on 1024×1024 (256×3072 within 0.2 dB), every call returning and bit-identical; with them at `0x00`, as `dynamic_mxfp4_quant(shuffle=True)` writes them, 55.6 dB, as at K = 3072; its CK path raised "This GEMM is not supported!" at those K
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=12, CUDA events, 1 GiB read before each call, arms rotated every round] bf16 activations × MXFP4 weight, upcast + bf16 GEMM over quantize + scaled GEMM: on 4096 × 4096 one-wave 16×16×512 tiles the upcast GEMM over the scaled GEMM alone 1.035 / 1.041 / 1.059 at M = 1 / 2 / 16, the quantize launch 3.6–4.0 µs; on 16×32×256 two-wave and 64×128×128 four-wave tiles 1.106–1.876 at every M on 4096 × 4096 and 4096 × 7168; on 7168 × 2048 two-wave 0.923 / 0.934 / 0.988 at M = 1 / 2 / 16 and 0.908 at M = 64, four-wave 1.447–1.658 (Gluon microbenchmarks)
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 seeds, outputs against a float64 reference, masked memory poisoned] e2m1 `mfma_scaled` [16,16,128], K = 256, masked scale bytes loaded with a fill F: with the operand masked as well, F = 0, 1, 128, 200, 254 and no `other` bitwise equal to F = 127 on the kept outputs, F = 255 every output NaN when K groups were masked; with only one row's scale masked, F = 127 exact, 0 or no `other` that row wrong, 128 and 200 taken as the scale, 254 inf, 255 NaN (test kernels)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 repeats per trip count, outputs against an exact reference] 91 configurations of independent `mfma_scaled` chains in a register-resident loop: `None` scales on constant operands wrong at trip counts 1, 2, 3 and 7: the four-chain kernel in e4m3 and e2m1, a second kernel in e2m1 at 1, 2, 4 and 8 chains and in e4m3 at 8 only, on [16,16,128] and [32,32,64]; 32 cycles of padding fixed e4m3 but not e2m1 in the four-chain kernel, and neither in the second; right with all 37 scale-tensor configurations, with operands loaded from memory, and at trip counts 8, 9, 16 and 64 (test kernels)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run: CUDA events after a 1 GiB read, 15 rounds per arm on 8 output buffers, arms rotated; A/A 0.997–1.002] 1024 four-warp programs streaming bf16 keys, FMA + `gl.sum` time over the padded bf16 MFMA's: at R = 1 query row 0.936 (head dim 64), 0.966 (128), 0.969 and 0.978 (256 on 256- and 64-key tiles); first ≥ 1.05 at R = 8 for head dim 64 and 128 (1.522, 1.868), at R = 4 for 256 on 64-key tiles (1.074), at R = 2 for 256 on 256-key tiles (1.255, the FMA kernel at 356 VGPRs) (Gluon microbenchmark)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run: CUDA events after a 512 MiB read, 15 rounds per arm on two output buffers, arms rotated; A/A 0.997–1.006] 4096 × 4096 MXFP4 weight, `mfma_scaled` [16,16,128] on MXFP4 activations over a VALU dot after `scaled_upcast` of the weight, the same grid, tile and weight bytes per arm: 16-column one-wave tiles (256 programs) with `BK` 256 0.767 at M = 1; 64-column four-wave tiles (64 programs) 1.075 / 0.985 at M = 1 / 2 (Gluon microbenchmark)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run: CUDA events, 15 rounds per arm on two output buffers, arm order balanced; A/A 0.9995–1.0013; about 9 µs of launch in each reading pulls ratios toward 1] one dependent chain of 16384 `mfma_scaled` steps per one-wave program, random operands and scales loaded before the loop, time over `None` scales: 1.0209–1.0320 in six of seven settings (e4m3 and e2m1, [16,16,128] and [32,32,64], 1 to 32 programs per CU), 0.9581 in the seventh (e2m1 [16,16,128], 1 per CU); a `volatile` scale load inside the loop compiled to the load before it in all 9 settings tried (Gluon microbenchmark)
- S1 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/MfmaGroup.cpp:142 version-4 table: bf16 16x16x32 kBase 8 and the older 16x16x16 (:186-187), OCP fp8 only 32x32x16 and 16x16x32 (:205-243), fp32 16x16x4 and 32x32x2 (:149-151), the scaled 16x16x128 and 32x32x64 (:262-268), keyed as fp4 × fp4 for any F8F6F4 pair (:32-36); `MfmaIntrinsic::get` fails unless an entry's K equals the requested K (:303-321)
- S2 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:273 "no matching matrix core intrinsic" error; the plain lowering reads only TF32, and only for version 3 (:257)
- S3 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/AccelerateAMDMatmul.cpp:595 plain `tl.dot` on F8F6F4 types tries the scaled instruction and rewrites to `dot_scaled` (:759-786) with operand k_width 32 / 2 = 16 (:772-776); scaled dots: "kWidth is 16 for fp4" (:1007-1011), and both operands get kWidth / 2 = 16 whatever the format (:1022-1023)
- S4 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:327 `gluon_to_ttgir` runs neither F32DotTC (:270) nor AccelerateAMDMatmul (:273), which only `make_ttgir` runs; Gluon kernels take it (:589); `get_min_dot_size` returns (1, 1, 1) (:16-19); default precision "ieee", allowed ("ieee", 'bf16x3', 'bf16x6') (:92-93)
- S5 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_ops.py:65 both scales `None` give uint8 0x7F (:68-69); an `int` scale a uint8 constant, a `float` an fp8e4nv constant (:89-99); `deduce_scale_factor` first (:101); `dot_scaled(..., fast_math=False, ...)` at :105-106
- S6 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py:12 the cdna4 module re-exports the previous generation's names, `mfma` among them; `mfma_scaled` formats `e2m1`, `e4m3`, `e5m2` for each operand (:43-46, :60-61); `scaled_upcast` takes raw E8M0 bytes already in the result's shape, to fp16 or bf16 (:67-83); "Only scale factor 32 is supported for CDNA4 Scaled MFMA" (:104); `compute_efficient_padded_shared_layout` returns `None` unless k_width is 4, 8 or 16 (:139-143)
- S8 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py:13 "Extract a register only slice", the source layout kept, no cross-thread movement
- S12 triton-lang/triton@c01b677:python/triton/language/semantic.py:1544 e2m1 "must be packed as uint8"; K counted twice for packed operands (:1598-1609); `deduce_scale_factor` (:1553) and `verify_scaled_shape`, which asserts `[..., M, K/32]` and `[..., N, K/32]` (:1564-1574); `input_precision` must be in the backend's allowed set (:1417); the dot asserts M, N, K against the backend's minimum dot size (:1479-1482)
- S13 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:1711 scale layout: registers for further K steps (:1711-1713), then tiles per warp (:1715-1716); lanes rows, then groups (:1718-1733); built as a two-dim tile (:1736) and transposed to all of the tensor's dims (:1750); for mxfp8 a lane's 32 elements are "2 16-consecutive elements blocks" (:1703-1705)
- S14 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:695 "Scales have the same replica distributions as their corresponding operands": scale registers read in operand order (:699-711); both scales must have a linear layout (:898-901); up to 4 scale bytes per VGPR, K first, then non-K (:667-686); `op_sel` per instruction (:768-792)
- S16 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp:1237 e4m3fn to bf16 on CDNA4 through `scalePk4UpcastFromFp8`, two packed converts per 4 values with scale 1.0 (:337-376); fp32 to bf16: packed RTNE convert on CDNA4 (:106-115), RTZ a shift (:73-77)
- S23 triton-lang/triton@c01b677:python/triton/knobs.py:496 `fp32_default` from `TRITON_F32_DEFAULT`
- S27 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py:748 `dot_fma` asserts a BlockedLayout accumulator and DotOperandLayout operands with that parent (:753-760)
- S28 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/FMA.cpp:33 f16/bf16 into f32 uses `llvm.amdgcn.fdot2` / `fdot2.f32.bf16`, two elements per call
- S29 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:778 transposed layouts swap A, B and their scales at the instruction (:778-784); 4x64 and 64x4 broadcast the narrow operand 16 times (:313), with transposed asserts at :360 and :368; the layout's own assert in S37
- S32 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:748 dot operand layout: k_width along K in registers, lanes non-K then K, repeated along K (:748-770)
- S33 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_layouts.py:230 `k_width (int): Number of elements per 32-bits`
- S34 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:333 plain path: `numVecInKBase = numRepK * kWidth / kBase`, a lane's run split into kBase chunks, one per instruction, chained on one accumulator (:353-381; scaled path :766-808); scaled path: `aKWidth = aKBase`, the layout's k_width not used for chunking (:636-648)
- S37 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:486 accumulator layout from M, N, `transposed` and the element width only: 4 rows per lane (:486-499) or, transposed, 4 columns (:500-510); height 1 for 64-bit elements (:473); "64x4 mfma must be transposed" (:481); tiles per warp along N, warps along N, remaining N in registers, then M (:539-557)
- S42 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:245 `assert_trivial` raises when the conversion is not trivial
- S49 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:191 `adjustAccForSmallKDim` multiplies the result by 1/duplication (:199-214), called after the chain at :383; plain path: operand K extent from `k_width` (:292); scaled path: from kBase (:645), called at :811
- S50 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:2594 `getInstrShapeForOperand`: operand K extent = kWidth · (64 / min(mDim, nDim)) (:2601-2604), the size the lowering compares the operand K with
- S62 triton-lang/triton@c01b677:python/triton/_utils.py:77 `type_canonicalisation_dict`: no fp4 or e8m0 entry
- S63 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:3168 "Wrong opIdx"; "Incompatible parent encoding" at :3178
- S64 ROCm/aiter@dbd8bf5:aiter/ops/shuffle.py:137 `shuffle_weight(x, layout=(16, 16))`: tiles of 16 rows by 32 columns, in vectors of 16 bytes (:181-184); the view `(-1, N // 16, 16, KB // 32, 2, 16)` of 1-byte elements (KB bytes per row) permuted `(0, 1, 3, 4, 2, 5)` (:189-190), which puts byte (n, k) of a tensor's last two dimensions at `n//16·KB·16 + k//16·256 + n%16·16 + k%16` (worked out from the view and the permute); the result carries `is_shuffled = True` (:194)
