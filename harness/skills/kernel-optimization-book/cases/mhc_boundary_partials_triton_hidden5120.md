---
title: "mHC sublayer boundary in plain Triton, 4 residual copies × hidden 5120, with or without a pending post — one launch: the post combine, the collapse by the caller's weights and per-slice partials of the 24-row mixing projection (fp32 MFMA) and of the squares; 32- or 64-column slices, chosen for the pair with the launch that reduces the partials"
kind: case
ops: [mhc]
dtypes: [bf16, fp32]
regimes: ["rows 1-24 (32-column slices)", "rows 30-1024 (64-column slices)", "rows 8192-16384 (64-column slices)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's Triton kernel for the step, which slices 64 columns, as stored with each kernel, one run per kernel", value: "without a pending post: 1.099–1.141 at 1–24 rows (32-column slices), 1.052–1.166 at 96–16384 rows (64-column slices); with one: 1.335–1.497 at 1–24 rows, 1.124–1.301 at 30–16384", gpu: MI355X, workload: "4 residual copies × hidden 5120, 24 mixing rows; 12 row counts from 1 to 24 in both forms, 24 from 96 to 16384 without the post and 45 from 30 to 16384 with it", date: "2026-12"}
---

# mHC sublayer boundary in plain Triton (4 copies × hidden 5120): post, collapse and sliced partials in one launch

Four kernels on one plain-Triton source for the step SGLang runs between two sublayers of a model with mHC
(hyper-connection) residual streams; the source's docstring calls it "DeepSeek-V4's mHC sublayer boundary at decode
rows". One launch applies the pending post to the residual copies, collapses them by weights the caller passes, and
leaves per-slice partials of the mixing projection and of the squares for the caller's next launch. The same pass
over the residual, in FlyDSL at hidden 4096 and as the first of two launches of one kernel, is
[cases/mhc_fused_post_pre](mhc_fused_post_pre.md); § Mechanism says what differs. This page has the family by row
count, the two whole sources, what the kernel takes from the call, and why its slice width is not the one that makes
this launch fastest.

The kernels this page describes are written whole under `sources/mhc_boundary_partials_triton_hidden5120/` from the
delivered files (CONTRIBUTING.md § Code), unchanged.

| File under `sources/mhc_boundary_partials_triton_hidden5120/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | plain Triton, no pending post, 4 copies × hidden 5120, 24 mixing rows: one program per 16 rows and slice does the collapse and the slice's partials on the fp32 MFMA; delivered with 64-column slices at 96–16384 rows (24 sizes) and, the same text, with 32-column slices at 1–24 rows (12 sizes) | 97 |
| `kernel_2.py` | plain Triton, with the pending post, 4 copies × hidden 5120, 24 mixing rows: one program per 16 rows and slice forms and stores the four copies, then does the collapse and the slice's partials on the fp32 MFMA; the text of `kernel_1.py` but for `run`, which passes `x`, `post`, `comb` and `residual_out`; delivered with 64-column slices at 30–16384 rows (45 sizes) and with 32-column slices at 1–24 rows (12 sizes) | 97 |

## Applies when

- **Op.** With a pending post: `residual_out[:, k] = post[k] · x + Σ_j comb[j, k] · residual[:, j]` in fp32, the
  multiplies and adds in that order and none contracted, rounded to bf16; without one the copies are read as they
  are. On those copies: `y = Σ_k pre_prev[k] · copy_k`, summed in fp32 in copy order and rounded to bf16; and per
  slice s of the hidden columns `part_mix[s] = Σ_k copy_k[:, slice] · hc_fn[:, k · 5120 + slice]ᵀ`, 24 values a
  row, and `part_sq[s] = Σ_k Σ copy_k[:, slice]²`, both fp32. The caller's next launch reduces the partials over the
  slices; it is not part of the op.
- **Operands.** `residual` (rows × 4 × 5120), `x` and `y` (rows × 5120) bf16; `post` and `pre_prev` (rows × 4) and
  `comb` (rows × 4 × 4) fp32; the mixing projection `hc_fn` (24 × 20480) fp32, a weight; `part_mix`
  (slices × rows × 24) and `part_sq` (slices × rows) fp32. The caller allocates the partials, and their first
  dimension sets the slice width.
- **Path replaced, and the baseline.** SGLang 0.5.23's `_hc_boundary_partials`
  (`kernels/ops/layernorm/mhc_boundary_hip.py`), called with `prefill=False`: by the baseline's description a Triton
  kernel with one 64-column slice per program, "the wide 32-row tile where it applies". SGLang's kernel was not
  read for this page.
- **Sizes.** 32-column slices (160 a row) at 1, 2, 3, 4, 6, 8, 10, 12, 16, 18, 20 and 24 rows, in both forms.
  64-column slices (80 a row): without the post 22 row counts from 96 to 1024, then 8192 and 16384; with it 43 from
  30 to 1024, then 8192 and 16384.
- **Accuracy.** `bitwise`: two runs on the same inputs give the same bytes. Against the reference `residual_out` is
  held to equality, `y` to 1e-2 absolute and relative, the partials to 1e-3 absolute plus 1e-4 relative; the
  reference forms each slice's sums in float64 and rounds once. The check stored with each of the 93 sizes reads
  passed.
- **Toolchain.** The kernels require Triton 3.8 or later; the version the stored runs used is not recorded.

## Counter-signals

- **The slice width that makes this launch fastest loses on the step.** The partials are reduced by the launch that
  follows, which takes every slice of every row: narrower slices mean more programs here and more partials there.
  The source still carries a 16-column row in its table and a comment that times it, and the code that picks the
  width records that 16 columns, the best width for this launch alone, lost on the pair; the delivered widths are
  32 columns up to 24 rows and 64 above. The numbers are comments with no run record (§ Unverified records). Time
  a partial-producing launch together with the launch that reduces its partials
  ([gemm/grid_pricing](../gemm/grid_pricing.md) §2: partial bytes and reduce traffic grow with the split).
- **Bitwise between runs, not between row counts.** The width changes between 24 and 25 rows, and with it the
  grouping of the sums the next launch reduces: the same row in a call of another row count can differ in the last
  bits. A caller that needs one result whatever the batch keeps one width.
- **The two largest sizes are timed against the baseline's few-row kernel.** The baseline passes `prefill=False`
  at every size, 8192 and 16384 rows included; which kernel SGLang picks by itself at such row counts
  (`_hc_boundary_use_prefill` decides) was not read, and that kernel was not timed. At 16384 rows the grid is 81,920
  two-warp programs, each loading its slice of the projection again (§ Mechanism).
- **The lowest stored ratios** are 1.052 at 672 rows, 1.055 at 768 and 1.063 at 1024, without the post; with it the
  lowest is 1.124 at 192 rows. No size is under 1.05 *(field, E1)*. At 64-column slices the kernel slices as the
  baseline does, and what the baseline's kernel does otherwise was not read: the page cannot say where the margin
  there comes from.
- **Row counts with no stored size.** Without the post nothing is stored between 25 and 95 rows; in both forms
  nothing between 1025 and 8191. A row count there runs the kernel of its width at a speed that is not known.
- **A slice width that its chunk does not divide loses columns silently.** The kernel walks `SLICE // CHUNK`
  chunks. A width outside the table takes a 64-column chunk, so 48 columns would run no chunk and 80 would leave
  the last 16 columns of every slice out of `residual_out`, `y` and the partials, with no error (read from the
  source; not run). The delivered widths equal their chunk.
- **Table rows the delivered sizes do not take.** `_CONFIGS` has rows for 16 and 128 columns, a module-level `CFG`
  overrides the table, and the kernel has a path with no collapse (`pre_prev` absent); none of them is behind a
  stored size ([triton/tuning](../triton/tuning.md) §14).
- **Four copies and at most 32 mixing rows are written in** (§ Mechanism).

## Mechanism

The family, with the speedup and time stored with each kernel *(field, E1)*. A program owns 16 rows and one slice of
every copy, so the grid is slices × ⌈rows / 16⌉ programs of two warps:

| Rows | Slice | Programs | No post: speedup | µs | With post: speedup | µs |
|---|---|---|---|---|---|---|
| 1–16 (9 sizes) | 32 columns | 160 | 1.116–1.141 | 6.1–6.54 | 1.457–1.497 | 5.94–6.22 |
| 18, 20, 24 | 32 columns | 320 | 1.099–1.112 | 6.39–6.5 | 1.335–1.359 | 6.62–6.82 |
| 30–96 (10 sizes with the post, 96 alone without) | 64 columns | 160–480 | 1.166 | 7.93 | 1.182–1.287 | 7.09–8.96 |
| 108–192 (10 sizes; 128, 160, 192 without) | 64 columns | 560–960 | 1.094–1.143 | 9.06–9.79 | 1.124–1.176 | 10.6–12.0 |
| 193–336 (9 sizes; 7 without) | 64 columns | 1040–1680 | 1.087–1.15 | 10.7–13.5 | 1.148–1.244 | 12.7–17.6 |
| 360–768 (13 sizes; 10 from 432 without) | 64 columns | 1840–3840 | 1.052–1.164 | 16.6–24.5 | 1.135–1.247 | 19.5–30.1 |
| 1024 | 64 columns | 5120 | 1.063 | 30.5 | 1.173 | 37.8 |
| 8192 | 64 columns | 40,960 | 1.09 | 196.0 | 1.301 | 238.0 |
| 16384 | 64 columns | 81,920 | 1.098 | 384.0 | 1.27 | 480.0 |

The two sources differ only in `run`, which passes or leaves out `x`, `post`, `comb` and `residual_out`; the kernel
function and the launch are the same text, and the two widths are the same file launched on another grid.

**One launch, one pass** (§ Code 2, 3). A program walks its slice `CHUNK` columns at a time; at both delivered
widths the chunk is the slice, so it is one step:

- **Post.** The rows' `post` (16 × 4) and `comb` (16 × 16) are loaded once as tiles, and the coefficient of copy k
  is taken out of the tile by a masked sum over its columns. `x` and the four copies of the chunk are loaded once
  and widened to fp32; for each k the kernel forms `x · post[k]`, adds `residual[j] · comb[j, k]` for j = 0 to 3 in
  that order, rounds to bf16 and stores `residual_out[k]`. The launch sets `enable_fp_fusion=False`, which keeps
  each multiply and add apart, as the equality bound on `residual_out` needs
  ([triton/numerics](../triton/numerics.md) §6). Everything after uses the rounded value widened again, not the
  fp32 one. Without a post the copy is loaded where the rounded value would be.
- **Collapse.** `y += pre_prev[k] · copy_k`, in copy order, stored in bf16 at the end of the chunk. The weights
  come with the call, so `y` needs no second pass over the residual.
- **Partials.** For each copy the chunk of `hc_fn` is loaded as [columns, 32], the 24 mixing rows padded to 32
  with zeros, and `tl.dot` with `input_precision="ieee"` adds [16 rows × columns] · [columns × 32] into an fp32
  accumulator: the fp32 MFMA, by the docstring ([triton/numerics](../triton/numerics.md) §5 has its rate against
  the bf16 form). The squares are a `tl.sum` beside it. After the four copies the program stores 24 values a row
  to `part_mix` and one to `part_sq`.
- **Order.** A program's sums run over the copies in order and over its own columns; no value crosses programs, the
  kernel has no atomic and allocates nothing.
- **Rows.** The row count is a runtime argument (`do_not_specialize=["M"]`): one binary per hidden size, slice
  width and form serves every row count, and a row tile past the count is masked.

**Against the fused FlyDSL case** ([cases/mhc_fused_post_pre](mhc_fused_post_pre.md); read from the two pages'
sources, not timed against each other):

| | This kernel | The fused post + pre kernel |
|---|---|---|
| What is replaced | the first launch of the step; the partials are an output in the caller's layout | both launches; the partials are the kernel's own scratch |
| Projection | fp32 operands on the fp32 MFMA, the weight read as it is | the fp32 weight rounded to bf16 on every call, bf16 MFMAs |
| Statistics per (row, slice) | 24 logits and one sum of squares | 24 logits and the 10 entries of a 4 × 4 Gram, so the norm of a mix chosen later needs no second reduction |
| Collapse | in this launch, by weights known at the call | in the finish launch, by the pre gates that launch computes |
| Slices | 160 or 80 by row count, fixed by the partials' shape | 16 to 128 by token count, chosen with the finish kernel's grid |
| Programs | slices × ⌈rows / 16⌉, growing with the rows | at most 256 workgroups in the multi-wave kernel |

**What is taken from the call, what is written in** (read from the source; no port was made or timed).

| Quantity | From |
|---|---|
| Rows | a runtime argument |
| Hidden size | `residual.shape[2]`, a constexpr |
| Slice width | hidden size / `part_mix.shape[0]`, a constexpr; it picks the table row (row tile, chunk, warps), and a width with no row takes 16 rows, a 64-column chunk and 2 warps |
| Mixing rows | `part_mix.shape[2]`, padded to 32: `MIX_PAD=32` is a literal of the launch |
| Copies | 4, a literal: the `arange(0, 4)` and `arange(0, 16)` of the coefficient tiles, the strides `* 4`, `* 16` and `4 * H`, the four named copies `r0` to `r3` and coefficients `c0` to `c3` |
| Post, collapse | whether `x` and `pre_prev` are passed; constexpr flags |

- **Another hidden size** needs no change while the slice width stays 32 or 64: every offset is built from `H`.
- **Another slice width** takes a table row; its chunk has to divide it (§ Counter-signals), and the width is to be
  timed with the launch that reduces the partials.
- **Another copy count** is a rewrite of the post: the copies are unrolled by name.
- **More than 32 mixing rows** needs `MIX_PAD` raised; `mask_n` keeps the padding out of the stores.

## Code

The whole sources are `sources/mhc_boundary_partials_triton_hidden5120/kernel_1.py` (no post) and `kernel_2.py`
(with the post); the excerpts are from `kernel_1.py` and the same in `kernel_2.py`.

### 1. The launch: the table by slice width, the grid, no contraction

`m` and `h` are the rows and the hidden size, `slices` the first dimension of the partials. An operand a form does
not use is passed as `part_sq` (`x` as `residual`), which the kernel then does not read through that pointer.

```python
_CONFIGS = {16: (16, 16, 1, 1), 32: (16, 32, 2, 1), 64: (16, 64, 2, 1), 128: (16, 64, 2, 1)}
CFG = None


def _run(residual, pre_prev, hc_fn, y, part_mix, part_sq, x, post, comb, residual_out):
    has_post, has_combine = x is not None, pre_prev is not None
    m, _, h = residual.shape
    slices, _, mix = part_mix.shape
    bm, chunk, warps, stages = CFG or _CONFIGS.get(h // slices, (16, 64, 2, 1))
    _boundary_kernel[(triton.cdiv(m, bm), slices)](
        x if has_post else residual, residual, post if has_post else part_sq, comb if has_post else part_sq,
        pre_prev if has_combine else part_sq, hc_fn, residual_out if has_post else part_sq,
        y if has_combine else part_sq, part_mix, part_sq, m,
        H=h, MIX=mix, MIX_PAD=32, BLOCK_M=bm, SLICE=h // slices, CHUNK=chunk, HAS_POST=has_post,
        HAS_COMBINE=has_combine, num_warps=warps, num_stages=stages,
        enable_fp_fusion=False,
    )
```

Not this: the 16-column row because it times best alone (§ Unverified records), or a width its chunk does not
divide (§ Counter-signals).

### 2. The post of one copy: a coefficient out of a tile by a masked sum, five multiplies and four adds each rounded, bf16

Inside the loop over the four copies `k`. `post_t` is the rows' 16 × 4 tile and `comb_t` their 16 × 16 tile, `cj`
and `cc` the column indices 0–3 and 0–15; `xa` and `r0` to `r3` are the chunk of `x` and of the copies in fp32,
`r_off` the chunk's offsets in copy 0.

```python
            if HAS_POST:
                pk = tl.sum(tl.where((cj == k)[None, :], post_t, 0.0), axis=1)
                c0 = tl.sum(tl.where((cc == k)[None, :], comb_t, 0.0), axis=1)
                c1 = tl.sum(tl.where((cc == 4 + k)[None, :], comb_t, 0.0), axis=1)
                c2 = tl.sum(tl.where((cc == 8 + k)[None, :], comb_t, 0.0), axis=1)
                c3 = tl.sum(tl.where((cc == 12 + k)[None, :], comb_t, 0.0), axis=1)
                v = xa * pk[:, None]
                v += r0 * c0[:, None]
                v += r1 * c1[:, None]
                v += r2 * c2[:, None]
                v += r3 * c3[:, None]
                vb = v.to(tl.bfloat16)
                tl.store(res_out_ptr + r_off + k * H, vb, mask=m2)
                xt = vb.to(tl.float32)
```

Not this: the launch with fp fusion on. The reference rounds after each multiply and each add, and `residual_out`
is held to equality with it.

### 3. Collapse and partials of one copy, then the slice's stores

`xt` is the rounded copy in fp32, `pre_t` the rows' collapse weights, `offs_n` the 32 padded mixing rows with
`mask_n` the 24 real ones, `offs_h` the chunk's columns; `acc` is [16, 32] fp32 and `sq` [16].

```python
            if HAS_COMBINE:
                pp = tl.sum(tl.where((cj == k)[None, :], pre_t, 0.0), axis=1)
                y += pp[:, None] * xt
            w = tl.load(w_ptr + offs_n[None, :] * (4 * H) + k * H + offs_h[:, None], mask=mask_n[None, :], other=0.0)
            acc += tl.dot(xt, w, input_precision="ieee")
            sq += tl.sum(xt * xt, axis=1)
```

```python
    tl.store(part_mix_ptr + (pid_s * M + offs_m[:, None]) * MIX + offs_n[None, :], acc, mask=m2 & mask_n[None, :])
    tl.store(part_sq_ptr + pid_s * M + offs_m, sq, mask=mask_m)
```

The projection is read transposed, a column of the chunk by a mixing row, so that it is the dot's second operand
as loaded.

## Result

Stored with each kernel, one run per kernel against the baseline of § Applies when *(field, E1)*: the table of
§ Mechanism. Per size, the 32-column kernels read 1.136, 1.141, 1.13, 1.132, 1.125, 1.117, 1.118, 1.116, 1.141,
1.099, 1.105 and 1.112 without the post and 1.457, 1.492, 1.468, 1.49, 1.479, 1.471, 1.468, 1.467, 1.497, 1.359,
1.351 and 1.335 with it, at 1, 2, 3, 4, 6, 8, 10, 12, 16, 18, 20 and 24 rows. The step from 16 to 18 rows, where the
grid goes from 160 to 320 programs, is 6.09 to 6.62 µs with the post and 6.41 to 6.39 µs without. At 64 columns
the time steps with the row tiles: 192 to 193 rows, 960 to 1040 programs, is 9.79 to 10.7 µs without the post and
11.9 to 12.7 µs with it.

Not timed: the kernel against the baseline on one clock in paired rounds, the pair with the reducing launch on
this page's sizes, any width but the delivered one at a size, the row counts between the stored ones, and SGLang's
own choice of kernel at 8192 and 16384 rows.

## Unverified records

Recorded in comments, of the kernel's source and of the code that picks the slice width for a call, with no run
record and no test case; do not act on them without measuring.

- **This launch alone, 16-column slices** (320 programs at up to 16 rows, one warp, against the baseline's 80
  programs of 64 columns with two): 5.28 → 3.65 µs at 6 rows without a pending post and 6.46 → 4.12 µs with one;
  1.30× and 1.25× at 48 rows (S1).
- **The pair, this launch and the launch that reduces its partials, against SGLang's pair**, with a pending post
  (S2):

  | Rows | 6 | 12 | 48 | 192 | 384 |
  |---|---|---|---|---|---|
  | 32-column slices | 1.14 | 1.14 | 1.04 | 0.96 | 1.02 |
  | 64-column slices | 1.08 | 1.09 | 1.09 | 1.12 | 1.04 |
  | 128-column slices | 0.89 | 0.89 | 0.90 | 1.01 | 1.15 |

  Without a post "the same widths win, at 1.07x / 1.07x / 1.00x". Tuned alone, the boundary "picks 16 columns
  everywhere and loses the step: it is 1.3-1.6x on its own and up to 0.89x on the pair". The 128-column width is
  not used although the table shows it ahead at 384 rows: a batch of the caller runs from 6 to 384 rows, and "on
  its own the boundary is 0.92-1.00x at 448-512 rows".

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the four kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] rows: speedup (µs). No post, 32-column slices: 1: 1.136 (6.1); 2: 1.141 (6.17); 3: 1.13 (6.29); 4: 1.132 (6.29); 6: 1.125 (6.36); 8: 1.117 (6.45); 10: 1.118 (6.46); 12: 1.116 (6.54); 16: 1.141 (6.41); 18: 1.099 (6.39); 20: 1.105 (6.46); 24: 1.112 (6.5). No post, 64-column slices: 96: 1.166 (7.93); 128: 1.143 (9.06); 160: 1.098 (9.6); 192: 1.094 (9.79); 193: 1.15 (10.7); 224: 1.141 (10.7); 240: 1.146 (10.9); 256: 1.141 (10.9); 312: 1.087 (13.5); 320: 1.097 (13.2); 336: 1.103 (13.3); 432: 1.164 (16.6); 448: 1.157 (16.7); 480: 1.077 (18.1); 528: 1.087 (19.3); 576: 1.072 (19.9); 624: 1.103 (20.9); 640: 1.093 (21.1); 672: 1.052 (22.2); 720: 1.074 (23.7); 768: 1.055 (24.5); 1024: 1.063 (30.5); 8192: 1.09 (196.0); 16384: 1.098 (384.0). With the post, 32-column slices: 1: 1.457 (6.01); 2: 1.492 (5.94); 3: 1.468 (6.06); 4: 1.49 (5.98); 6: 1.479 (6.09); 8: 1.471 (6.14); 10: 1.468 (6.18); 12: 1.467 (6.22); 16: 1.497 (6.09); 18: 1.359 (6.62); 20: 1.351 (6.74); 24: 1.335 (6.82). With the post, 64-column slices: 30: 1.281 (7.32); 32: 1.287 (7.09); 36: 1.261 (7.41); 42: 1.251 (7.49); 48: 1.279 (7.22); 60: 1.23 (8.6); 64: 1.239 (8.35); 72: 1.222 (8.76); 84: 1.212 (8.96); 96: 1.182 (8.79); 108: 1.176 (10.6); 120: 1.171 (10.8); 128: 1.168 (10.8); 132: 1.168 (10.9); 144: 1.164 (10.9); 156: 1.161 (11.6); 160: 1.133 (11.5); 168: 1.16 (11.7); 180: 1.158 (12.0); 192: 1.124 (11.9); 193: 1.209 (12.7); 224: 1.193 (12.9); 240: 1.201 (13.1); 256: 1.155 (13.8); 264: 1.154 (14.1); 288: 1.148 (14.2); 312: 1.235 (17.5); 320: 1.243 (17.3); 336: 1.244 (17.6); 360: 1.158 (19.5); 384: 1.144 (19.7); 432: 1.224 (20.5); 448: 1.211 (20.8); 480: 1.174 (21.8); 512: 1.135 (22.9); 528: 1.209 (23.4); 576: 1.185 (24.3); 624: 1.241 (26.1); 640: 1.224 (26.5); 672: 1.182 (27.8); 720: 1.247 (29.1); 768: 1.217 (30.1); 1024: 1.173 (37.8); 8192: 1.301 (238.0); 16384: 1.27 (480.0); the accuracy check stored with every size reads passed (mHC boundary, 4 copies × hidden 5120, 24 mixing rows)
- S1 a comment above `_CONFIGS` in `kernel_1.py` (the same in `kernel_2.py`), dated 2026-11-27, on an MI355X, naming no ruler and no repeat count: with 16-column slices, 320 programs of one warp for hidden 5120 against SGLang's 80 programs of 64 columns with two warps, 5.28 → 3.65 µs at 6 rows without a pending post and 6.46 → 4.12 µs with one; 1.30× and 1.25× at 48 rows
- S2 a comment of the code that picks the slice width for a call, which is not among the copied sources; on an MI355X, with no date, ruler or repeat count; the ratios are of the pair, this launch and the launch that reduces its partials, "against sglang's own pair": with a pending post at 6 / 12 / 48 / 192 / 384 rows, 32-column slices 1.14 / 1.14 / 1.04 / 0.96 / 1.02, 64-column 1.08 / 1.09 / 1.09 / 1.12 / 1.04, 128-column 0.89 / 0.89 / 0.90 / 1.01 / 1.15; without a post "the same widths win, at 1.07x / 1.07x / 1.00x" (the comment does not say at which rows); tuned alone the boundary "picks 16 columns everywhere", 1.3–1.6 on its own and down to 0.89 on the pair; "on its own the boundary is 0.92-1.00x at 448-512 rows", said of the 128-column width
