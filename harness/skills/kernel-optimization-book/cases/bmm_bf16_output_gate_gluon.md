---
title: "bf16 batched GEMM with a sigmoid gate in its epilogue, in Gluon (Kimi-K3's MLA value absorption: 12 heads, K 512, N 128, 1–256 rows) — one launch of 192 or 384 programs at every size: K folded 2 or 4 ways into the MFMA's spare rows and columns up to 16 rows, the whole K through LDS from 32; all nine stored times are 4.17–4.4 µs"
kind: case
ops: [bmm]
dtypes: [bf16]
regimes: ["M 1-16", "M 32-256"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
triton: 3.8.0
basis: "measured N=1 for the speedups stored with the kernel, one run; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over SGLang's bf16 `torch.bmm` followed by its fused output gate, as stored with the kernel, one run", value: "2.462, 2.522, 2.52, 2.559, 2.651, 2.671, 2.869, 3.223, 3.829 at 1, 2, 4, 8, 16, 32, 64, 128, 256 rows; the kernel's stored time is 4.17–4.4 µs at every size", gpu: MI355X, workload: "12 heads, K 512, N 128, gate and output (rows × 1536); 1–256 rows", date: "2026-12"}
  - {metric: "speedup over SGLang's bf16 `torch.bmm` alone, as stored with the FlyDSL kernel that has no gate, one run", value: "1.543, 1.575, 1.587, 1.56 at 8, 16, 24, 32 rows; the kernel's stored time is 4.38–4.5 µs", gpu: MI355X, workload: "12 heads, K 512, N 128, output (rows × 12 × 128); 8–32 rows", date: "2026-12"}
---

# bf16 batched GEMM with a sigmoid gate in the epilogue (12 heads, K 512 → N 128, 1–256 rows, one launch)

One Gluon kernel for the step that turns an MLA layer's absorbed attention output into the input of its output
projection: one launch, no scratch, no atomic, a schedule per row count from 1 to 256. The same multiply without the
gate in FlyDSL: [cases/bmm_bf16_one_launch](bmm_bf16_one_launch.md); the layer's gated causal attention:
[cases/mla_causal_output_gate_gluon](mla_causal_output_gate_gluon.md). Nothing was timed for this page.

| File under `sources/bmm_bf16_output_gate_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Gluon, 12-batch bf16 GEMM, K 512 × N 128, weight stored (batch, N, K), a sigmoid gate in the epilogue: one launch, nine schedules, K folded into spare MFMA rows up to 16 rows, LDS copies from 32; 1–256 rows (9 sizes) | 2,066 |
| `kernel_2.py` | FlyDSL, the same multiply with no gate, output (rows × 12 × 128): one launch, a 4-wave workgroup per (head, 16 columns), each wave staging a quarter of K in LDS, one bf16 MFMA chain over K a 16 × 16 tile; 8–32 rows | 171 |

## Applies when

- **Op.** For row t and head h: v = bf16(`latent`[t, h, :] · `vc_weight`[h, n, :]) for the 128 values n;
  `output`[t, h · 128 + n] = bf16(v × bf16(sigmoid(`gate`[t, h · 128 + n]))).
- **Operands.** `latent` bf16 (rows × 12 × 512), contiguous; `vc_weight` bf16 (12 × 128 × 512), K contiguous; `gate`
  and `output` bf16 (rows × 1536). No bias, nothing preshuffled.
- **Baseline.** In SGLang's `KimiK3MLAAttention.forward_absorb_rocm_core` (0.5.22, 0.5.23): `rocm_absorb_v_bmm`, a bf16
  `torch.bmm` into a (rows, heads, 128) buffer, then SGLang's fused output gate (or `x * sigmoid(gate)` where that
  does not take the shapes).
- **Sizes.** 1, 2, 4, 8, 16, 32, 64, 128, 256 rows; `run` raises a `KeyError` for any other count.
- **Accuracy** `bounded`: SQNR ≥ 40 dB against fp32, passed at all nine sizes; each output accumulated in fp32 by one
  program and rounded where the reference rounds. Triton 3.8 or later.

## Counter-signals

- **The nine stored times are one number, so the stored speedups do not rank the schedules.** 4.36, 4.31, 4.32, 4.29,
  4.2, 4.17, 4.2, 4.35, 4.4 µs at 1 to 256 rows *(field, E1)* while the multiply grows 256-fold; an empty kernel reads
  about 4 µs on a ruler that profiles the GPU queue ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)),
  and the FlyDSL kernel without the gate reads one time at every row count on its page's ruler and less than half of
  it back to back ([cases/bmm_bf16_one_launch](bmm_bf16_one_launch.md) § Counter-signals). The ruler is not recorded;
  if it is such a one, the speedups (2.462 at 1 row to 3.829 at 256) follow the baseline's two launches and its
  growth. The stored values predate the ruler's timer signalling only the timed kernels: its earlier tracer was such a
  ruler; the timer now reads an empty kernel at about 2.2 µs, more with the grid
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md) E9–E10). To try first: time the schedules back to
  back, against each other and the baseline (none was).
- **What survives the ruler: the gate needs no launch of its own**; at this size a second launch costs about as much as
  the kernel ([patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md)). Which tile shape is fastest at a
  row count has no evidence.
- **About 29% of the file is unreachable, more is not taken; only the branch a size selects was compiled and checked**
  ([triton/tuning](../triton/tuning.md) §14). Lines 139–733, nine functions, are a 1024–8192-row schedule nothing
  reachable from `run` calls. Reached only when a host stride/offset test fails, or never at the stored sizes: the
  general functions behind the 1-, 4- and 256-row hosts, the unpacked 16-row function, the 64-row function's 32-row
  branch, the 8-row function's 16-row branch. One is wrong as written: the 1-row host admits 2, 4, 8 and 16 rows to a
  device function that loads and stores row 0 only (`run` does not call it with those counts).
- **256 rows: the path depends on the tensors** (§ Code 4). The staged kernel runs when the weight's K stride is 1,
  its other strides and both storage offsets are multiples of 8 elements and every extent is under 2³⁰; otherwise 768
  programs of 16 × 32 with plain loads, no message. The stored run does not record which.
- **64 rows is the shape as literals**: 12 heads, 512, 128, 1536 and 6144 are numerals of `_m64_vc_gate_async`, behind
  host asserts; 32 rows fixes K at 512 the same way; the others take dims and weight strides as constexprs.
- **Not covered:** a weight stored (heads, K, N), a bias, more than 256 rows, a row count between the nine.

## Mechanism

What each host function launches (from its grid; the weight contiguous). The stored speedups and times are in E1.

| Rows | Programs × waves | Tile, rows × columns | K |
|---|---|---|---|
| 1 | 192 × 1 | 1 × 8 | folded in 2, one `mfma` over 256 |
| 2, 4, 8 | 384 × 1 | 1, 2, 4 × 8 | folded in 4, one `mfma` over 128 |
| 16 | 192 × 1 | 8 × 16 | folded in 2, 8 steps of 32 |
| 32 | 192 × 1 | 16 × 16 | two halves of 256 through LDS |
| 64 | 192 × 2 | 16 × 32 | four panels of 128 through LDS |
| 128 | 192 × 4 | 32 × 32 | four panels through a three-slot LDS ring |
| 256 | 192 × 8 | 32 × 64 | four panels of 128 through LDS |

**The grid stays at 192 or 384 programs**; the tile and wave count grow instead ([triton/tuning](../triton/tuning.md) §6).

**Up to 16 rows: K folded into the MFMA's spare rows and columns.** A [16, 16, 32] `mfma` runs 16 rows whatever the
row count; virtual row (r, p) holds row r's K part p, virtual column (c, p) column c's weight for part p, the parts
interleaved in 8-value packets (a lane's K width). The equal-part entries are the partial dots: the program keeps that
diagonal and adds the parts; with a fold of 4, 4 of the 16 part pairs computed are kept
([triton/gluon/mfma](../triton/gluon/mfma.md) §8). Operands go from global memory to the operand layouts with no LDS
(`gl.load` on index tensors in the `DotOperandLayout` slices at 1–4 rows, a blocked layout and `gl.convert_layout` at
8 and 16); the pick is `gl.where` on row and column parities, `gl.split`, `gl.sum` (§ Code 1, 2).

**From 32 rows: the whole K through LDS, copies issued ahead.** `buffer_load_to_shared` in two halves of 256 or four
panels of 128, read with `load_shared_relaxed`: at 64 rows all eight copies before the first wait (§ Code 3), at 32
three of four, at 256 a panel once the one two before is consumed, at 128 three slots up front and the first refilled
behind a `gl.barrier()`. Padded or linear shared layouts per tile; the 128-row global offsets carry the consumer's
swizzle XOR ([triton/gluon/memory](../triton/gluon/memory.md) §8, §9, §11).

**The gate.** All schedules but the 8-row one load the gate and compute the sigmoid before the first MFMA; from 32 rows
with `gl.exp2` and −1.4426950408889634 ([triton/numerics](../triton/numerics.md) §6). The epilogue rounds to bf16,
multiplies, rounds, stores (`.wt` at 16, 32, 64 rows, `.cs` at 128).

**Porting** (read from the source; not made, not timed). `run` passes the weight as a (heads, 512, 128) view whose
strides most schedules take as constexprs, with rows, heads, K and N: a binary per row count. Hosts test extents
before choosing `buffer_load` or a specialised function ([triton/gluon/memory](../triton/gluon/memory.md) §3).

| Change | Re-derive |
|---|---|
| Another K | The fold and the K per `mfma` call (512 = 2 × 256 = 4 × 128), the packet interleave, the panel count and LDS slots; K 512 is fixed in the 1-, 4-, 32-, 64-, 128- and 256-row functions, the whole shape at 64 |
| Another N or head count | The grids are products of heads, row tiles and column tiles that come to 192 or 384 at 12 heads and N 128 |
| A weight stored (heads, K, N) | The 32-, 64- and staged 256-row functions require a K stride of 1; the 128-row function declares its copies contiguous along K |
| Another row count | A schedule per count, no fallback in `run`; the 16-row packed host also admits 32, 64, 128 rows (8 × 16 tiles, one wave), which no stored size runs |
| No gate, or another epilogue | The gate load, sigmoid and two roundings are a few lines of each device function |

**`kernel_2.py`, the same multiply with no gate, FlyDSL, 8–32 rows** (read from the source). Output (rows × 12 × 128);
baseline the bf16 `torch.bmm` alone into a (rows, heads, 128) buffer's transposed view, as SGLang 0.5.24.dev809 calls
it; bitwise across runs, SQNR ≥ 45 dB; FlyDSL 0.3.2 or later. One launch of 96 workgroups, one per (head, 16 columns),
4 waves each staging a quarter of K (128 values) of both operands in LDS behind one barrier; the latent through a
buffer descriptor (rows past the count read zero). A 16 × 16 tile is one chain of 16 `mfma_f32_16x16x32_bf16`, the
weight first, so a lane stores 4 consecutive columns ([cases/bmm_bf16_one_launch](bmm_bf16_one_launch.md)); a wave
with no tile reruns tile 0 and stores nothing (three of four at 8 and 16 rows). Row count and strides are launch
arguments, a build per 16-row tile count, a `@flyc.jit` launcher ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)).
Stored 1.543, 1.575, 1.587, 1.56 at 8, 16, 24, 32 rows on 4.38–4.5 µs *(field, E2)*: one time again, against one
torch launch where `kernel_1.py`'s baseline is two.

## Code

Port from `kernel_1.py`; the entries are the pieces a port has to touch.

### 1. One row: K folded in two, the token on all 16 rows

`_m1_single_row_gate` (line 24), one program per (head, 8 columns): `axk` and `bwk` send even rows and columns to the
even 8-value K packets, odd to odd; `diagonal` keeps the products of equal parity ([triton/gluon/mfma](../triton/gluon/mfma.md) §8).

```python
    axk = (ka[None, :] // 8 * 2 + vr[:, None] % 2) * 8 + ka[None, :] % 8
    bwk = (kb[:, None] // 8 * 2 + vc[None, :] % 2) * 8 + kb[:, None] % 8
    acc = gl.amd.cdna4.mfma(a, b, gl.zeros((16, 16), gl.float32, mma))
    diagonal = gl.where(ir[:, None] % 2 == ic[None, :] % 2, acc, 0.0)
    partial = gl.sum(diagonal.reshape((16, 8, 2)), 2)
    value = gl.sum(partial.reshape((8, 2, 8)), 1)
```

### 2. Eight rows: K folded in four, and the diagonal pick

`_m8_fold4_diagonal` (line 1923) reduces the 16 × 32 accumulator to 4 rows × 8 columns with two `gl.split`s and
parity `gl.where`s; `_m8_decode_vc_gate` (line 1968; indexing at line 2016) runs one K step at 512.

```python
    a_k = (ar[:, None] % FOLD) * 8 + (ak[None, :] // 8) * (FOLD * 8) + ak[None, :] % 8
    b_k = (bc[None, :] % FOLD) * 8 + (bk[:, None] // 8) * (FOLD * 8) + bk[:, None] % 8
```

### 3. Sixty-four rows: every panel copied to LDS before the first wait, the sigmoid under the waits

`_m64_vc_gate_async` (line 1769): eight `buffer_load_to_shared` in two commit groups (A and B panels 0–1, then 2–3),
then the sigmoid's denominator before `wait_group(1)` (line 1855) ([triton/gluon/memory](../triton/gluon/memory.md) §8, §11).

```python
    denominator = 1.0 + gl.exp2(gate * -1.4426950408889634)
    gl.amd.cdna4.async_copy.wait_group(1)
```

### 4. The 256-row host function chooses by strides and storage offsets

`mla_vc_output_gate_m256` (line 1489): the staged kernel at m 128 or 256, K 512, N 128 when the three tests below hold,
else `_m256_fused_general` without a message (§ Counter-signals).

```python
    aligned_weights = wk == 1 and wn % 8 == 0 and wh % 8 == 0
    aligned_storage = latent.storage_offset() % 8 == 0 and weight.storage_offset() % 8 == 0
    weight_span = (h - 1) * wh + (k - 1) * wk + (n - 1) * wn + 1
    buffer_safe = max(m * h * k, m * h * n, weight_span) < 2**30
```

## Result

Nothing was timed for this page. Stored with the kernel *(field, E1)*: 2.462, 2.522, 2.52, 2.559, 2.651, 2.671, 2.869,
3.223 and 3.829 at 1, 2, 4, 8, 16, 32, 64, 128 and 256 rows, on 4.17–4.4 µs at every size (§ Counter-signals). Not
timed: back to back, schedules against each other, the fold against a whole-K tile at 1–16 rows, the gate against a
gate launch, any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] rows: speedup (µs): 1: 2.462 (4.36); 2: 2.522 (4.31); 4: 2.52 (4.32); 8: 2.559 (4.29); 16: 2.651 (4.2); 32: 2.671 (4.17); 64: 2.869 (4.2); 128: 3.223 (4.35); 256: 3.829 (4.4); the accuracy check stored with every size reads passed (bf16 batched GEMM with a sigmoid gate, 12 heads, K 512, N 128)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] rows: speedup (µs): 8: 1.543 (4.38); 16: 1.575 (4.42); 24: 1.587 (4.45); 32: 1.56 (4.5); the accuracy check stored with every size reads passed (bf16 batched GEMM without the gate, 12 heads, K 512, N 128, FlyDSL, baseline SGLang's `torch.bmm`)
