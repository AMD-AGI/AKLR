---
title: "GEMM in Triton and Gluon on gfx950: fp8 block-scaled GEMMs (M 1-8193) and bf16 GEMMs at M ≤ 64"
kind: topic
ops: [gemm]
dtypes: [fp8, bf16]
regimes: ["M 1-64", "M 128-8193", tiny-M K-group folding, ragged-M, split-k]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/bf16_triton_small_m.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
---

# GEMM in Triton and Gluon (gfx950)
The Triton side of [`../gemm/`](../gemm/INDEX.md): how the library's 24 Gluon fp8 block-scaled (a8w8 blockwise) GEMMs and two plain-Triton bf16 GEMMs for M ≤ 64 ([kernels/kernel_library.md](kernels/kernel_library.md) §1) are cut by M, how their K loops feed the matrix core, and what was measured on them. The fp8 shapes are named n3072 and n7168 after their N, the bf16 ones by N × K; m or M is the row count of `a`.
A speedup here is the ruler's stored value for one size against aiter's GEMM for the same operands ([tuning.md](tuning.md) §1), one run per size; repeat runs on unchanged kernels moved most of them *(field, E1)*.
## Route here when
- You write or tune a Triton or Gluon kernel for an fp8 block-scaled GEMM (fp8 e4m3 operands, fp32 block
  scales, bf16 out) or a bf16 GEMM and want the example kernel closest to your size (§3) or a K loop (§5).
- You need a tile and grid for an M or a new (N, K), tiny-M K-group folding, an async direct-to-LDS K loop, an LDS
  layout for fp8 operands, a tile order, ragged M, the epilogue, or split-K when two runs must give the same bytes.
- You want the knobs a measurement backs (§11).
Elsewhere: the bf16 GEMM at M ≤ 64, `gemm/small_m_gemm.md`; Gluon API facts, `gluon/memory.md`, `gluon/layouts.md`,
`gluon/mfma.md`; A/B method and launch options, `tuning.md`; reading the compiled kernel, `debugging.md` §1–§3;
rounding, `numerics.md`; writing and checking a kernel, `authoring.md`; loop designs and throughput arithmetic,
`../gemm/mainloop.md` §1, §9; MoE expert GEMMs, `moe.md`; every kernel family, `kernels/kernel_library.md`.
## 1. The kernels and their sizes
| Kernels | Operands (accuracy) | Sizes | Language | Speedup over aiter |
|---|---|---|---|---|
| n3072: N 3072 × K 1536 | fp8 block-scaled (bounded error) | m = 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 6144, 8192, 8193; one kernel each | Gluon | 1.191–1.486 *(field, E1)* |
| n7168: N 7168 × K 2048 | same | m = 1, 2, 4, 8, 16, 32, 64, 128, 256; one kernel each | Gluon | 1.114–1.840 *(field, E1)* |
| N 2624 × K 6144 | bf16 (bitwise) | m = 2, 4, 8, 64; one kernel | plain `tl.*` | 1.048–1.174 *(field, E1)* |
| N 6144 × K 2048 | bf16 (bitwise) | m = 2, 4, 8, 16, 32, 64; one kernel | plain `tl.*` | 1.064–1.292 *(field, E1)* |
- **The fp8 block-scaled operands (a8w8).** `a (m, k)` and `b (n, k)` in `float8_e4m3fn`, an fp32 scale per 1 × 128 block of `a` and per 128 × 128 block of `b`, bf16 `out = a @ b.T`, no bias. The 24 Triton kernels take `b` as stored with a row-major `a_scale (m, K/128)`, against aiter's `gemm_a8w8_blockscale`; 16 × 16-preshuffled `b` (column-major `a_scale`, `S_a[i, kb] = a_scale_flat[kb·m + i]`, or row-major) is the FlyDSL kernels', against `gemm_a8w8_blockscale_bpreshuffle`. The MiniMax-M2 kernels load preshuffled `b` into registers and convert it to the B operand layout (`gluon/memory.md` §13).
- **The accuracy requirement decides how K may be summed.** A bounded-error check (a8w8) allows reordering or splitting K while each output meets its bound; a bitwise requirement (the bf16 GEMMs) wants every run byte-identical to the first: use a fixed-order split-K fold (§9).
- **Read a constant with its M.** Each fp8 kernel's host picks the kernel function and constexprs in `if m == …` branches, so a constant holds for the M it is quoted with (§10).
- **These kernels need Triton ≥ 3.8.** From m = 16 up no n3072 kernel compiles with Triton 3.7.0 (S3).
- **What has no Triton precedent.** A dense fp8 block-scaled GEMM with K > 2048 or a shuffled `b`. Nearest in Triton: the MoE expert GEMMs, folding the same scales per 128-K group on 16 × 16-preshuffled fp8 weights in registers (MM64-FP8's gate-up at K = 3072; the Qwen2-MoE FP8 experts at K = 4096; [moe.md](moe.md) §1, §7). In FlyDSL: the preshuffled-`b` kernels, N = 4096 at K 256–8192 (`../cases/a8w8_n4096_k_sweep.md`), K 7168 at N 768–6144. bf16 long K: `gemm/small_m_gemm.md` §5–§6. aiter's `gemm_a8w8`, `gemm_a4w4` and the batched bf16 GEMM have no Triton kernel here. Start from §3's last three bullets.
## 2. One launch, one output tile per program, one partial per 128-K group
All 24 a8w8 GEMMs launch one kernel per call, one program per output tile, all of K in each program, no split-K, no atomics; dequantization is fused into the K loop, and the epilogue sums what a kernel kept apart, rounds to bf16 and stores (§12). The fp8 weight is 4.5 MiB (n3072) or 14 MiB (n7168); timed only to M = 64: n3072 4.13–4.50 µs at M = 2–64, n7168 6.27–6.34 µs at M = 64 *(field, E21)*; classify a call site with `../gemm/small_m.md` §2, `../gemm/grid_pricing.md` §1.
Each 128-K scale group's contribution is scaled in fp32 before it joins the running sum (code at n3072 M = 16: `../cases/a8w8_gluon_n3072_n7168.md` §2). `LC` is `AMDMFMALayout(4, [16, 16, 128], transposed=True, warps_per_cta=[1, 1])`; `a` and `b` carry `DotOperandLayout(0 or 1, LC, k_width)`, one instruction per 128-K group (`gluon/mfma.md` §5).
- **Use `mfma_scaled` with `None` scales for plain fp8.** Gluon fills both scales with the E8M0 unit `0x7F` and emits
  the K = 128 (16 × 16) or K = 64 (32 × 32) F8F6F4 instruction (S6), at plain fp8 `mfma`'s error (bit-identical on
  one tile) and 2.0× its rate *(field, E20, E7)*.
- **Keep the block scales out of the instruction.** They are arbitrary fp32 values, not powers of two: rounded to the
  E8M0 scale operands they gave a 17 % error on a test tile, an fp32 fold per 128-K group 7.2e-6 *(field, E7)*.
  Every fold spelling in the kernels stays within the bound in a test kernel (`numerics.md`).
- **32 × 32 tiles: chain two instructions per group** over the two 64-K halves on one accumulator, then fold once
  (n7168 M = 128; `gluon/mfma.md` §2): 148 fold VALU ops against 277 folding each half *(field, E7)*.
- **16 × 16 against 32 × 32** ran at the same chained `mfma_scaled` e4m3 rate (4899–4949 TFLOP/s) *(field, E20)*; no
  GEMM shape A/B.
## 3. Tile and grid by M
Start from the kernel of the nearest size: its design is the regime's, its shape constants are not (last three bullets).
| M | n3072: programs × waves, output tile | Speedup over aiter *(field, E1)* | n7168: programs × waves, output tile | Speedup over aiter *(field, E1)* | Design |
|---|---|---|---|---|---|
| 1 | 768 × 1, 1 × 4 | 1.429 | 448 × 1, 1 × 16 | 1.664 | n3072: K groups folded into A rows and B columns, every K panel issued before the first wait; n7168: all of A issued, B primed with 8 of 16 K groups and refilled in the loop (§4) |
| 2 | 768 × 1, 2 × 4 | 1.397 | 448 × 1, 2 × 16 | 1.811 | n3072: same; n7168: A-only group folding, all A issued, 8 B groups primed and refilled (§4) |
| 4 | 768 × 1, 4 × 4 | 1.307 | 448 × 1, 4 × 16 | 1.679 | n3072: same; n7168: A-only group folding, all A issued, 8 B groups primed and refilled (§4) |
| 8 | 192 × 2, 8 × 16 | 1.435 | 448 × 1, 8 × 16 | 1.840 | two K groups per MFMA (§4) |
| 16 | 192 × 1, 16 × 16 | 1.406 | 224 × 2, 16 × 32 | 1.725 | async K groups in flight: private LDS slots (n3072), a 4–6-slot ring (n7168) (§5) |
| 32 | 384 × 1, 16 × 16 | 1.418 | 224 × 4, 32 × 32 | 1.759 | same |
| 64 | 768 × 1, 16 × 16 | 1.412 | 224 × 4, 64 × 32 | 1.488 | async K groups in a 9-slot (n3072) or 3-slot (n7168) ring |
| 128 | 192 × 4, 32 × 64 | 1.477 | 224 × 4, 64 × 64 | 1.114 | 4-wave tiles, LDS ring, 1–2 groups ahead (§5) |
| 256 | 192 × 4, 64 × 64 | 1.199 | 448 × 4, 64 × 64 | 1.138 | same, 32 × 32 × 64 MFMA |
| 1024–8192 | five kernels, 512–1152 × 4, 64 × 96 to 128 × 192 (§10) | 1.191–1.356 | — | — | single-buffered LDS, column panels, M bands (§7) |
| 8193 | 1560 × 4, 128 × 128 and a 16-row tail | 1.486 | — | — | bulk compiled at M = 8192 (§7) |
- **At M ≤ 64: one wave per program (two or four in some kernels) and 192–768 programs,** each owning a 4- to
  32-column slice of the weight over all of K. **At M = 128–256: four waves** on 32 × 64 or 64 × 64 tiles with an LDS
  ring (§5); from m = 1024, 64–128 × 96–192 tiles, single-buffered (§7).
- **The margin is smallest in the middle**: n3072 at m = 256 and 1024 (1.191–1.199), n7168 at M = 128–256
  (1.114–1.138) against 1.66–1.84 at M ≤ 32 *(field, E1)*. n3072 m = 128 and 256 differ in several design choices at
  once; their gap is not assigned to any.
- **Do not rank sizes by small gaps.** Speedups at M ≤ 64 moved 4–12 % between repeat measurements of the unchanged
  kernels *(field, E9)*: compare candidates in one session, alternating runs (§11).
- **A new N or K: turn every shape constant into a constexpr first.** The kernels carry the shape as literals well past their host assert: N in stripe counts and store offsets (`192 // STRIPES`, `3072`), K / 128 = 12 in loop bounds, slot indices and wait counts (`gl.static_range(12)`, `12 - PREFETCH`), 3 K panels in a wait (`wait_group(2 - panel)`), n7168 M = 64's 224-tile permutation `tile * 8 - ((tile * 293) >> 13) * 223`. With only the host asserts relaxed, doubled K broke most kernels, doubled N all but m = 1–4.
- **Budget LDS against K.** A private 4 KiB slot per K group (§5's skeleton, m = 16 and 32) costs K / 128 × 4 KiB: past K = 5120 that is over the 160 KiB a CDNA4 workgroup may allocate (S25), and Triton 3.8.0 compiles it without an error; only the launch raises `OutOfResources`, so a compile-only check passes it. A fixed 8-slot ring keeps 32 KiB and was in bound at K = 1024–7168 *(field, E11, E25)*. At M = 16, K = 4096, 32 private slots were correct but took 1.22–1.62× the ring's time *(field, E25, E30)*; at K ≤ 2048 within 0.2 % *(field, E30)*. A rolled `[SLOTS, …]` allocation indexed `.index(t % SLOTS)` is a source precedent in the Qwen2-MoE router kernel for 2232 tokens (`gluon/memory.md` §10, §12).
- **Long K at small M: compare split placement and the actual K loops.** The n7168 ring's 32-column tiles make N / 32 programs, 128 at N = 4096: one per two CUs, a grid that read 0.75 against one per CU on another projection (`tuning.md` §3) *(field, E23)*. In Gluon, split K over waves with a rank-3 `AMDMFMALayout(4, [16, 16, 32], True, warps_per_cta=[SK, 1, 1])` and plain fp8 `mfma` (`mfma_scaled` aborts on rank 3, `gluon/mfma.md` §10), an fp32 fold per group, then `gl.sum(acc, 0)` (MM256-FP8's gate-up at 64 tokens; `gluon/layouts.md` §6.7): in register-operand micro-kernels at M = 32, N = 4096, K = 7168 it ran 2.2× faster than unsplit programs *(field, E8)*, but at M = 16 it took 1.191–1.277× a deep-prefetch skeleton at some shapes *(field, E25)*: time it at your shape (FlyDSL's choice: `../cases/a8w8_n4096_k_sweep.md`).
## 4. Tiny M: fold K groups into the MFMA rows
With M < 16, a 16 × 16 × 128 instruction carrying M token rows wastes the other rows. n3072 M ≤ 8 and n7168 M = 8 fill them with (token, K group) pairs: row `i` of A holds token `i // PG`, K group `i % PG` of the current K panel; row `j` of B holds output column `j // PG`, group `j % PG`. The instruction computes every (A group, B group) product; the kernel keeps the diagonal where the groups match, scales it, and sums the `PG` groups at the end. `PG` is bounded by M × PG ≤ 16 A rows, 16 / PG output columns per B instruction, and PG dividing K / 128. Code (n3072 m = 1, `PG = 4`): `../cases/a8w8_gluon_n3072_n7168.md` §3.
- **Variants.** n3072 m = 2 and 4 run the same kernel with `VM = M · PG` rows; m = 8 folds two groups on both
  operands. n7168 M = 8 picks the diagonal with `gl.amd.slice`, `reshape`, `permute` and `convert_layout(...,
  assert_trivial=True)`, which fails to compile if the selection would move data between lanes (S19; code:
  `../cases/a8w8_gluon_n3072_n7168.md` §4). n7168 M = 2 and 4 fold only A; M = 1 packs 4 groups on A and 2 on B.
- **Confirm the selection stays in registers**: m = 1 compiles to 3 MFMAs, 10 `v_cndmask_b32`, 2 DPP adds, no
  `ds_bpermute`, no `s_barrier`. A selection moving data between lanes takes LDS or shuffles (`gluon/layouts.md` §8).
- **Cost.** The instruction computes `PG` times the useful products, but the MFMA count is tiny (3 per program at
  m = 1) and the call streams its weight.
- **Measured only on micro-kernels.** The full kernels' speedups do not separate folding. In register-operand
  micro-kernels min(A-only, A-and-B fold) took 0.309–0.512× the one-group time at M ≤ 4 *(field, E25)*; an
  independent rewrite reproduced the A-and-B fold but not the A-only arm *(field, E31)*: the A-only fold's time
  follows the compiled kernel, not the scheme. `gemm/small_m_gemm.md` §7 compares unfolded bf16 tiles with GEMV
  kernels at M = 1.
## 5. The K loop: async direct-to-LDS K groups with PREFETCH in flight
Gluon has no software pipeliner: only `add_warp_pipeline` runs, which leaves loops without `gl.amd.warp_pipeline_stage` blocks unpipelined, and `num_stages` changes only plain Triton's `tl.dot` loop (S9; compiled). The a8w8 K loops are written by hand, their main loops up to m = 256 with `gl.static_range` so a tuple can hold the LDS buffers (`gluon/memory.md` §12). The skeleton is the m = 16 design reduced to its parts: one wave per 16 × 16 tile, each 128-K group one commit group of four 1 KiB copies, `PREFETCH` groups ahead in a ring of `SLOTS` buffers, one fold per group. It was in bound at M = 16 on the shapes tested, 8 ring slots and private slots *(field, E11, E25)*; a starting point, not proven for other shapes:
```python
"""fp8 block-scaled GEMM at M = 16: one wave per 16 x 16 output tile, K groups copied to LDS PREFETCH ahead."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _issue(a_slot, b_slot, X, W, XS, WS, a_offs, b_offs, rows, ws_row, G: gl.constexpr, GROUPS: gl.constexpr):
    sx = gl.amd.cdna4.buffer_load(XS, rows * GROUPS + G)  # early scales: candidate order, not a proved speedup
    sw = gl.load(WS + ws_row * GROUPS + G)
    for h in gl.static_range(2):  # two 16 x 64-byte halves, each one lane-linear 1 KiB copy
        gl.amd.cdna4.async_copy.buffer_load_to_shared(a_slot.index(h), X, a_offs + G * 128 + h * 64)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(b_slot.index(h), W, b_offs + G * 128 + h * 64)
    gl.amd.cdna4.async_copy.commit_group()
    return sx, sw


@gluon.jit
def _a8w8_m16(X, XS, W, WS, Y, N: gl.constexpr, K: gl.constexpr, PREFETCH: gl.constexpr, SLOTS: gl.constexpr):
    GROUPS: gl.constexpr = K // 128
    gl.static_assert((N % 128 == 0) & (K % 128 == 0) & (PREFETCH < SLOTS) & (SLOTS <= GROUPS))
    COPY: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, 1], [1, 0])
    SHARED: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    READ: gl.constexpr = gl.SharedLinearLayout(  # the two halves read as one 16 x 128 operand
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0], [0, 64]])
    LC: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 128], transposed=True, warps_per_cta=[1, 1])
    pid_n = gl.program_id(0)
    r = gl.arange(0, 16, gl.SliceLayout(1, COPY))
    c = gl.arange(0, 64, gl.SliceLayout(0, COPY))
    a_offs = r[:, None] * K + c[None, :]
    b_offs = (pid_n * 16 + r)[:, None] * K + c[None, :]
    rows = gl.arange(0, 16, gl.SliceLayout(1, LC))
    ws_row = pid_n // 8  # the 128 x 128 b_scale block row of these 16 columns
    a_slots, b_slots = (), ()
    for s in gl.static_range(SLOTS):
        a_slots += (gl.allocate_shared_memory(X.dtype.element_ty, (2, 16, 64), SHARED),)
        b_slots += (gl.allocate_shared_memory(W.dtype.element_ty, (2, 16, 64), SHARED),)
    scales = ()
    for g in gl.static_range(PREFETCH):
        scales += (_issue(a_slots[g], b_slots[g], X, W, XS, WS, a_offs, b_offs, rows, ws_row, g, GROUPS),)
    acc = gl.zeros((16, 16), gl.float32, LC)
    for g in gl.static_range(GROUPS):
        gl.amd.cdna4.async_copy.wait_group(min(PREFETCH - 1, GROUPS - 1 - g))
        view = a_slots[g % SLOTS]._reinterpret(shape=(16, 128), layout=READ)
        a = gl.amd.cdna4.async_copy.load_shared_relaxed(view, gl.DotOperandLayout(0, LC, 16))
        view = b_slots[g % SLOTS]._reinterpret(shape=(16, 128), layout=READ).permute((1, 0))
        b = gl.amd.cdna4.async_copy.load_shared_relaxed(view, gl.DotOperandLayout(1, LC, 16))
        partial = gl.amd.cdna4.mfma_scaled(a, None, "e4m3", b, None, "e4m3", gl.zeros((16, 16), gl.float32, LC))
        if g + PREFETCH < GROUPS:
            if g + PREFETCH >= SLOTS:
                gl.barrier()  # the slot was read before: keep its refill after that read (one wave: no s_barrier)
            scales += (_issue(a_slots[(g + PREFETCH) % SLOTS], b_slots[(g + PREFETCH) % SLOTS], X, W, XS, WS,
                              a_offs, b_offs, rows, ws_row, g + PREFETCH, GROUPS),)
        sx, sw = scales[0]
        acc = gl.fma(partial * sx[:, None], sw, acc)
        scales = scales[1:]
    cols = pid_n * 16 + gl.arange(0, 16, gl.SliceLayout(0, LC))
    gl.amd.cdna4.buffer_store(acc.to(gl.bfloat16), Y, rows[:, None] * N + cols[None, :])


# host entry: the caller passes the op's arguments by keyword; this kernel reads the operands, their scales and `out`,
# and is written for row-major scales, `out = a @ b.T`, e4m3 operands, no bias and bf16 `out` (the other arguments)
def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    (m, k), n = a.shape, b.shape[0]
    assert m == 16  # one size
    _a8w8_m16[(n // 16,)](a, a_scale, b, b_scale, out, N=n, K=k, PREFETCH=5, SLOTS=min(k // 128, 8),
                          num_warps=1, waves_per_eu=3)
```
Compiled at N = 3072, K = 1536 (`PREFETCH` 5, one warp, `waves_per_eu` 3): 12 MFMAs, 48 direct-to-LDS copies, 100 VGPRs, no spill, no `s_barrier`, 32 KiB of LDS at SLOTS 8; not run. The n3072 m = 16 kernel adds `READ_AHEAD` 2, `REFILL_BEFORE` and `EARLY_MFMA`, so its wait is `min(PREFETCH - READ_AHEAD - (0 if REFILL_BEFORE else 1), …)`.
- **Depth is measured per loop and size, not a universal PREFETCH or byte threshold.** In the n3072 M16 kernel `PREFETCH` 3 against 5 took 1.115–1.146× the time and 4 or 7 were close *(field, E10, E18)*; in the skeleton at N = 4096 P4 took 1.434–1.651× and P7 1.186–1.218× P5, and P8 0.847–0.881× *(field, E25)*. Across N 1024–14336 and PREFETCH 1–11 the knee (smallest depth within 3% of the minimum) ran from 3 to 8, and configurations with below 0.8 MB estimated in flight took 1.68–4.49× their shape's minimum *(field, E25)*: sweep depth at your shape; depth also changes scheduling and registers, so no byte count is shown to be the cause.
- **The read after the wait is synchronized for you; the refill after the read is not.** Membar puts a barrier after
  each `wait_group`, but its AMD filter drops the one between an async copy and a `load_shared_relaxed` read of one
  buffer, so a refill's write-after-read is yours (S9; `gluon/memory.md` §11, §12). By buffer scheme:
  - private slots (m = 16, 32): nothing is refilled, nothing to guard;
  - one-wave ring (m = 64, 9 slots, `PREFETCH` 4): barrier before a reused slot's refill. In a one-wave toy refilling
    the just-read slot, omitting it let 2.8–5.1% of programs read refilled data *(field, E26)*. In one wave
    `gl.barrier()` orders the refill but emits no wait for the read to return: in 2-slot rings of bank-conflicted
    tiles 10–16% of programs still read refilled data, while an `s_waitcnt lgkmcnt(0)` before the refill gave zero
    wrong at no measurable cost *(field, E32)*;
  - four-wave ring with relaxed reads (m = 128, 256): refill, wait, `gl.barrier()`, read, with `SLOTS >= AHEAD + 2`
    so the prior step's barrier sits between read and refill. AHEAD + 1 slots gave wrong sums in every launch of a
    toy (48–89% of outputs in a pinned variant); four slots, or three plus a barrier before the refill, zero
    *(field, E26)*; the toys show AHEAD + 1 slots is not enough, not that the m = 128 / 256 kernels fail (code:
    `../cases/a8w8_gluon_n3072_n7168.md` §5);
  - n7168 M = 64 reads with plain `.load` (3 slots, `PREFETCH` 2), so Membar guards its refill; its M = 32 path (4
    slots, relaxed reads) has an explicit `gl.barrier()` after the wait. n7168 M = 128 and 256 add an inline
    `s_waitcnt lgkmcnt(0)` before `wait_group` + `gl.barrier()`, which the ISA shows redundant (compiled, not run);
  - single buffer (m ≥ 1024): barrier between last read and refill (§7; `../gemm/correctness.md` §4); without it a
    four-wave toy gave wrong sums in all launches *(field, E26)*, while the m = 8192 kernel without it passed its
    accuracy check in six runs: the failure is the toy's.
- **Count waits in committed groups** (`gluon/memory.md` §8): consecutive committed groups of 3, 2 and 1 copies gave
  `vmcnt(0/1/3)` at `wait_group(0/1/2)` *(field, E27)*. An uncommitted copy is not waited for, even by
  `wait_group(0)`; machine waits can be strengthened or subsumed, so raw `vmcnt` counts need not map one to one.
- **Scale-before-copy is an A/B candidate, not a proven speedup**: in a toy, scales first took 1.008× the time
  *(field, E27)*; no full kernel was A/B tested. The kernels place scale loads differently per size (m = 16 all 12
  groups first; m = 64 into LDS as one commit group; m ≥ 1024 gathered from LDS).
- **Fold delay showed no general benefit.** The kernels defer each group's fold by 1–3 groups, alternate two
  accumulators, or pin it with an empty tied asm (`gluon/wave_ops.md`); removing m = 256's delay gave B/A 0.996–1.036
  and n7168 M = 2's 0.974–1.049, neither a gain nor equivalence *(field, E23)*.
- **`waves_per_eu` at M ≤ 64** acts through register allocation, not occupancy (estimated from launch counts): those
  grids launch at most 896 waves for 1024 SIMDs; unsetting it at m = 16 read 0.990–0.997 at the earlier timer's floor
  *(field, E13, E17)* (`tuning.md` §8).
## 6. LDS layout: swizzle and padding
- **m = 16–64 (n3072): plain buffers read through a linear view.** Each K group's 16 rows × 128 bytes land as two
  (16, 64) halves in `SwizzledSharedLayout(1, 1, 1, [1, 0])` buffers, read as one 16 × 128 operand through a
  `SharedLinearLayout` `_reinterpret` view (B also `permute`d); a byte probe found zero mismatches *(field, E25)*.
  The copy must stay lane-linear, the only LDS DMA Triton 3.8.0 lowers on gfx950 (S14;
  `../hardware/gfx950/memory_and_sync.md` §3): a 16 × 64-byte copy layout into one (16, 128) buffer fails with `LLVM
  Translation failed … unrealized_conversion_cast`.
- **Bank XOR written on the global side.** The m = 16 kernel's switched-off variant
  `copy_rows = r[:, None] ^ ((k[None, :] & 32) >> 3)` sends bytes 32–63 of row `r` to global row `r ^ 4`, the read
  view's basis `[4, 32]` undoes it, and both offsets pass through
  `gl.max_contiguous(gl.multiple_of(offsets, [1, 16]), [1, 16])`: without the hints the copy fails with the same
  error (n7168's XOR `((kk // 16) ^ (rows % 16)) * 16 + kk % 16` needed none; `gluon/memory.md` §5). At m = 16 it was
  timed only at the earlier ruler's floor *(field, E12)*: no result. Swizzle against padding on an LDS-bound
  microbenchmark: `gluon/layouts.md` §5. Conflict counters failed on these workloads (`debugging.md` §7; pricing:
  `../gemm/datapath.md` §3).
- **m ≥ 128 (n3072): padded layouts, one padding interval per wave instruction.** `PaddedSharedLayout`s by hand
  (m = 128) or from `gl.amd.cdna4.compute_efficient_padded_shared_layout` (m ≥ 256); the copy layout is
  `gl.DistributedLinearLayout(reg_bases=bases[:4] + bases[12:], lane_bases=bases[4:10], warp_bases=bases[10:12],
  block_bases=[], shape=shared_layout.shape)` of the shared layout's `offset_bases`: 16 contiguous bytes per lane,
  one 1 KiB padding interval per wave instruction. Tiles over 4 KiB need the bases from 12 on (without them: `LLVM
  ERROR: Layout is expected to be surjective`). The helper returns `None` for `k_width` 32 (S5), so m = 256 passes a
  `k_width = 16` operand layout and reads with 32; the padding choice: `gluon/memory.md` §9.
- **n7168 M = 16–64: global-side XOR into a swizzled layout**, read through `SwizzledSharedLayout(16, 1, 16, [1, 0])`;
  not measured alone.
## 7. Large and ragged M
From m = 1024 (n3072) a program is four waves on a 64–128 × 96–192 tile, the K loop a rolled `range`, LDS single-buffered with `wait_group(0)` per K group; loops barrier between their last read and the refill (code, m = 8192: `../cases/a8w8_gluon_n3072_n7168.md` §6).
- **Cut a 192-column tile into three 64-column panels**, each with its own accumulator; the middle panel spans two
  128-column weight-scale blocks and picks one, `w1 = gl.where(pn % 2 == 0, w0, w2)`.
- **No ring at large M**: 512–1560 four-wave programs, one buffer set; that other resident programs hide the K latency
  is inferred. Whether a ring would lift m = 1024 (1.191) and m = 6144 (1.246) is not measured
  (`../gemm/mainloop.md` §1). A strip kernel was within 3 % of the generic one at m = 6144 *(field, E23)*.
- **Band the M tiles.** m = 4096 and 8192 walk bands of 4 M tiles per N tile, then interleave N (code:
  `../cases/a8w8_gluon_n3072_n7168.md` §7); a band of 1 made m = 4096 1.86 % slower *(field, E28)* (§8).
- **Ragged M: compile the bulk at a divisible M.** m = 8193 runs the bulk compiled with M = 8192, so every row mask folds away, and a 16-row tail kernel for the last M tile (code: `../cases/a8w8_gluon_n3072_n7168.md` §8); compiled at 8193 the bulk was 9–10 % slower (§11). Its 1.486 is partly the baseline's: one row more took the baseline 10.9–12.7 % longer *(field, E21)*. The tail copies 32 A rows (no padded layout exists below 32 rows), masked by `(am[:, None] < M) | (M % AM == 0)`, and keeps 16 with `gl.amd.slice`. A buffer descriptor is not a tensor-bounds check: an unmasked address past the tensor but inside the descriptor's range may read the backing storage (`gluon/memory.md` §3).
## 8. Tile order across XCDs
On the default stream workgroup `i` ran on XCD `i % 8`, each XCD with its own 4 MiB L2 *(field, E22)* (`../gemm/schedule_and_locality.md` §2); on another stream, such as the ruler's graph replays', the index rotates by a constant c ([gluon/memory.md](gluon/memory.md) §14). On multi-axis grids axis 0 is dispatched fastest *(field, E22)*. The a8w8 kernels remap the program id by regime (placements derived from the formulas):
| Size | Remap | Placement |
|---|---|---|
| n3072 m = 1–4 | `pid_n = (pid % 8) * (N // (BN * 8)) + pid // 8` | XCD (x + c) % 8 streams columns [384x, 384x + 384), c a per-stream constant |
| n3072 m = 16, 32 | `pid_n = (pid % STRIPES) * (192 // STRIPES) + pid // (STRIPES * (M // 16))`, 32 or 16 stripes | runs of 6 (m = 16) or 12 (m = 32) adjacent tiles per XCD; at m = 32 both M tiles of an N tile on one XCD |
| n3072 m = 64 | stripes inside 256-program super-blocks: with `local_pid = pid % 256`, `pid_n = (pid // 256) * 64 + (local_pid % STRIPES) * (64 // STRIPES) + local_pid // (STRIPES * 4)`, 32 stripes | the 4 M tiles of an N tile on one XCD |
| n7168 M = 2, 4 | `(tile % 8) * (N // 16 // 8) + tile // 8` | 56 adjacent tiles per XCD |
| n3072 m = 128 | none: N tile `program_id(0)` of a (48, 4) grid, M tile `program_id(1)` | the 4 M tiles of an N tile on one XCD |
| n3072 m = 256 | `pn = pn ^ (pm * 2)` on the same grid | CPU model: an N tile's 4 consumers on 4 XCDs; the real L2 fills were not measured |
| n7168 M = 128 | `tile_n = program_id(0) * 2 + parity` with a parity XOR, (56, 4) grid | both M tiles of an N tile on one XCD |
| n7168 M = 256 | 16-tile N clusters, N interleaved, (16, 4, 7) grid | all 4 M tiles of an N tile on one XCD |
| n3072 m ≥ 2048 | bands of 2 or 4 M tiles per N tile (§7), N interleaved at m = 4096 and 8192 | consecutive programs share a B panel; each XCD's programs touch a block of A tiles and B panels |
- **Measure the actual tile order.** These edits of the tile order alone were slower: n3072 m = 4096 with
  M bands of 1, 1.019× (paired interval 1.0181–1.0191); m = 64 without its stripes 1.120×; m = 128 with m = 256's XOR
  1.059×; n7168 M = 128 with the N tile rotated by the M tile 1.040× *(field, E14, E28)*. The m = 4096 edit raised the
  modeled fill while concentrating weight readers: it trades A and B locality.
- **One weight reader does not imply zero remap effect.** At n7168 M = 64 removing the permutation was equivalent
  within ±1.5 % (0.9856–1.0005), at M = 2 2.35 % slower despite mixed pair signs; n3072 M = 1 and 16 stayed unresolved
  at 12 pairs *(field, E15, E28)*. Neither sample ranges nor pair signs alone decide a mean effect.
- **m = 256 was tested directly**: replacing `pn ^ (pm * 2)` with `pn` was faster (B/A 0.97012, 0.9689–0.9713),
  consistent with three earlier runs *(field, E23, E28)*; for the measured size only.
- **The locality mechanism is unknown.** An eight-reader probe favored congruent ids by 1.76–2.17× *(field, E22)*,
  but kernel timings and CPU maps do not isolate L2. Prove each launched grid's permutation
  (`gemm/small_m_gemm.md` §3).
## 9. The bf16 GEMMs at M ≤ 64 and split-K under a bitwise requirement
The two plain-Triton kernels give a workgroup one N tile across all rows of `a`: over all of K at N 6144 × K 2048 (192 workgroups) and N 2624 × K 6144 for m ≤ 8 (164), over a sixth of K at N 2624 × K 6144, m = 64 (246, then a reduce launch). They read the weight once with `.cg`, remap workgroups per XCD and at some sizes rotate each one's K start; choices and numbers: `gemm/small_m_gemm.md` §1–§8. What Triton 3.8.0 adds on gfx950:
- **`num_stages=3` pipelines a plain `tl.dot` loop with direct-to-LDS copies** (48 `buffer_load_dwordx4 … lds` at
  N 2624 × K 6144, m = 16; none at `num_stages=1`); Gluon gets none (§5).
- **Warps beyond the tile replicate it**: a 16 × 16 tile on 4 warps compiles to `warpsPerCTA = [4, 1]`, every wave
  issuing all MFMAs: extra warps add copy bandwidth, not MFMA parallelism.
- **`schedule_hint` has no effect in Triton 3.8.0** (S22); 3.7.0 made it the `iterative-ilp` scheduler: ask for that
  with `llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]`.
- **One M tile covers all rows, unchecked.** `offs_m = tl.arange(0, BLOCK_M)` with `BLOCK_M` ≤ 64 and no host upper
  bound: at m = 96 and 128 both kernels ran but left rows above 63 uncomputed (the reduce read unwritten scratch).
  Add M tiling before a size above 64.
- **m = 2, 4 and 8 run one binary**: M is a runtime argument.
- **Split K only with a fixed-order fold.** At m = 64 each of six splits stores its fp32 partial to `[split][m][n]`
  scratch (`torch.empty`, every element written before it is read), and a reduce kernel adds planes 0 … 5 in order
  and rounds once (`../cases/bf16_triton_small_m.md` §4).
- **XCD runs cross split boundaries**: the remap hands each XCD 30–31 consecutive split-major tiles, so five XCDs
  straddle two 41-tile splits. One split per XCD (`../gemm/schedule_and_locality.md` §2) needs aligned runs.
- **Price the reduce launch under the ruler that judges it.** A per-kernel profiler timer adds its own floor per kernel (`../pitfalls/profiled_timer_floor.md`): read from Kineto, the ruler then, the M = 64 call read 4.2 µs more than its split GEMM alone, while a bare graph replay added about 1.8 µs for an extra trivial kernel *(field, E19)* (`authoring.md` §7); the ruler's timer, since it signals only the timed kernels, reads a one-workgroup empty kernel at about 2.2 µs, more with the grid (`../pitfalls/profiled_timer_floor.md` E9, E10). A one-launch fold, the last split adding all partials in order (`../gemm/wait_free_fold.md`), drops the reduce kernel but not the node that zeroes per-call counters: without it replays after the first went wrong (MI355X). Forms: `../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4; split against no split: `gemm/small_m_gemm.md` §6.
- **The a8w8 GEMMs do not split K.** In register-operand micro-kernels, wave split against cross-workgroup split +
  reduce flipped with shape: 0.863 at M = 32, N = 4096, K = 7168, but 1.149 / 1.380 at N = 2048, M = 32 / 64
  *(field, E8, E25)*. An extra reduction launch does not imply a slower call; placement is shape-specific.
## 10. Per-size configuration
Each size's configuration is Python: host `if m == …` branches choose the kernel and its constexprs, or a
`@gluon.constexpr_function` feeds kernel and launch (m = 32); `tuning.md`, `authoring.md`.
| m | Kernel, tile | Programs × waves | K pipeline | `waves_per_eu` | VGPRs (AGPRs within) | LDS KiB | Speedup over aiter (range over repeat measurements) |
|---|---|---|---|---|---|---|---|
| 1 | K groups folded on A and B, 1 × 4 | 768 × 1 | 3 panels of 4 groups, all issued first | 8 | 40 (8) | 9.0 | 1.429 (1.316–1.429) |
| 2 | same, `iterative-ilp` scheduler, 2 × 4 | 768 × 1 | same | 4 | 72 (8) | 9.0 | 1.397 (1.329–1.451) |
| 4 | same, 4 × 4 | 768 × 1 | same, LDS read-ahead 1, scales preloaded | 4 | 44 (0) | 12.0 | 1.307 (1.286–1.404) |
| 8 | two K groups folded on A and B, 8 × 16 | 192 × 2 | 6 two-group products first, 3 commit groups | 2 | 74 (0) | 36.0 | 1.435 (1.372–1.531) |
| 16 | private-slot K loop, 16 × 16 | 192 × 1 | 12 private slots, `PREFETCH` 5, read-ahead 2 | 3 | 88 (8) | 48.0 | 1.406 (1.359–1.413) |
| 32 | private-slot K loop, 16 × 16 | 384 × 1 | 12 private slots, `PREFETCH` 5, two accumulators | 8 | 64 (32) | 49.0 | 1.418 (1.326–1.483) |
| 64 | one-wave ring, 16 × 16 | 768 × 1 | 9-slot ring, `PREFETCH` 4 | 6 | 64 (24) | 37.3 | 1.412 (1.347–1.443) |
| 128 | four-wave ring, 32 × 64 | 192 × 4 | 4 + 4 slots, A and B 2 groups ahead | — | 130 (0) | 49.3 | 1.477 (1.426–1.491) |
| 256 | four-wave ring, 64 × 64, 32 × 32 × 64 | 192 × 4 | 3 + 4 slots, A 1 and B 2 groups ahead | — | 84 (0) | 56.8 | 1.199 (1.135–1.204) |
| 1024 | strip kernel, 64 × 96 | 512 × 4 | single buffer, 3 panels | — | 92 (0) | 24.7 | 1.191 (one run) |
| 2048 | three-panel kernel, 64 × 192 | 512 × 4 | single buffer, 3 panels | — | 144 (0) | 37.0 | 1.339 (one run) |
| 4096 | wide three-panel kernel, 128 × 192 | 512 × 4 | single buffer, 3 panels, M bands of 4 | — | 242 (0) | 49.3 | 1.356 (one run) |
| 6144 | generic single-buffer kernel, 128 × 128 | 1152 × 4 | single buffer | — | 158 (0) | 41.0 | 1.246 (1.245–1.284) |
| 8192 | wide three-panel kernel, 128 × 192 | 1024 × 4 | single buffer, 3 panels, M bands of 4 | — | 242 (0) | 49.3 | 1.298 (1.298–1.334) |
| 8193 | rowwise bulk, 128 × 128 and tail | 1560 × 4 | single buffer | — | 128 (0) | 39.0 | 1.486 (1.454–1.536) |
| n7168: 1 | K groups packed on A and B, 1 × 16 | 448 × 1 | A whole; B 4 slots of 2 groups, 8 of 16 primed | 1 | 80 (0) | 18.0 | 1.664 (1.664–1.845) |
| 2 | K groups folded on A only, 2 × 16 | 448 × 1 | A whole; B 10 one-group slots, 8 primed | — | 76 (0) | 24.0 | 1.811 (1.708–1.862) |
| 4 | K groups folded on A only, 4 × 16 | 448 × 1 | A whole; B 3 slots of 4 groups, 8 primed | 3 | 96 (16) | 32.0 | 1.679 (1.679–1.808) |
| 8 | two K groups folded on A and B, 8 × 16 | 448 × 1 | 4 slots of 2 groups, 3 ahead | 2 | 108 (0) | 24.5 | 1.840 (1.791–1.885) |
| 16 | staged ring, 16 × 32 | 224 × 2 | 8 stages of 256 K; 4 A + 6 B slots, 3 ahead | 3 | 96 (16) | 64.0 | 1.725 (1.725–1.877) |
| 32 | same, 32 × 32 | 224 × 4 | 8 stages of 256 K; 4 slots, 3 ahead | 1 | 98 (0) | 66.1 | 1.759 (one run) |
| 64 | same, 64 × 32 | 224 × 4 | 8 stages of 256 K; 3 slots, 2 ahead | 2 | 152 (24) | 72.0 | 1.488 (one run) |
| 128 | four-wave ring, swizzled layouts, 64 × 64, 32 × 32 × 64 | 224 × 4 | 3 slots, 2 groups ahead | — | 236 (0) | 52.0 | 1.114 (one run) |
| 256 | four-wave ring, padded layouts, 64 × 64, 32 × 32 × 64 | 448 × 4 | 3 slots, 2 groups ahead | — | 62 (0) | 52.7 | 1.138 (one run) |
VGPRs, AGPRs and LDS from the compiled census *(field, E17)*; speedups and their repeat ranges *(field, E1, E9)*. n7168 M = 16–64 walk K in 8 stages of `BK = 256` split into two 128-K groups with `gl.amd.slice`.
- **Which constants are measured:** those in §11, the fold delays (§5), m = 256's tile order (§8) and m = 6144's
  kernel (§7); the others are kept, not separated.
## 11. What the measurements say
Runs of the ruler ([tuning.md](tuning.md) §1; Kineto) on one idle MI355X, the unchanged kernel (A) against a copy with one change (B), runs alternated ([tuning.md](tuning.md) §2):
| Change (B against A) | B/A | Use | Evidence |
|---|---|---|---|
| n3072 m = 16: `PREFETCH` 5 → 3; 5 → 4; 5 → 7 | speedup 0.87–0.88; 1.00; 1.00 | this size only (§5) | *(field, E10)* |
| n3072 m = 16: bank XOR on; `waves_per_eu` 3 → unset | speedup 0.995/1.014; 0.990–0.997 | at the timer floor: no result (§6; §5) | *(field, E12, E13)* |
| n3072 m = 4096: M bands of 4 → 1 | mean time 1.01862 | measured size only (§8) | *(field, E28)* |
| n3072 m = 8193: bulk compiled at M = 8193, not 8192 | speedup 0.91 | compile the bulk at 8192 (§7) | *(field, E5)* |
| n7168 m = 64: tile permutation removed | mean time 0.99305 | equivalent within ±1.5%, not zero (§8) | *(field, E28)* |
- **The m = 16 call read at the floor of the ruler's earlier timer (Kineto).** Its kernel read 4.2–4.3 µs *(field, E10, E13, E16)*,
  where a trivial kernel read about 4.17 µs *(field, E19)* ([../pitfalls/profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md));
  the ruler's timer since it signals only the timed kernels no longer holds such sizes at that floor (E9 there).
  Test a speed-up at a size above the floor (n7168 M = 64, m = 4096), where an identical copy alternated with A read
  the same kernel time to 0.08 % and 0.03 % *(field, E16)*, and compare the paired uncertainty (`tuning.md` §2).
- **Budget the sizes above the floor** (`tuning.md` §13, `../gemm/mainloop.md` §9): m = 4096 ran at 30.51–31.20 % of MFMA
  peak and 1.406–1.438 TB/s; n7168 M = 64 at 2.480–2.508 TB/s *(field, E21)*. Multiplying the partial by one `xs * sw`
  product per group instead of by `xs` then `sw` took m = 4096 6.4–7.6 % less time *(field, E21)*. At n7168 M = 64 a
  correctly waited 4-slot, `PREFETCH` 3 variant was faster (B/A 0.9798, A/A 1.0007) *(field, E25)*, and with four
  slots `PREFETCH` 2–3 took 0.700–0.735× the time of 1 *(field, E29)*. Variants that waited too little were inaccurate
  and are not timing evidence.
- **Not measured on these kernels:** the K-group folding, the LDS read-ahead, where the scale loads go, the store hint at other sizes (§12), the weight copy's cache policy (`.cg` compiles to `… lds sc0 nt` *(field, E17)*; on other streams it moved time either way *(field, E18, E24)*, `gluon/memory.md` §6, `moe.md` §7), remaps at sizes other than §8's, 16 × 16 against 32 × 32 in one kernel, async copies against register loads (within a few percent on a Gluon tile stream *(field, E18)*, `gluon/memory.md` §8), and `gl.amd.warp_pipeline_stage` (`gluon/memory.md` §12). FlyDSL results for such knobs: `../gemm/epilogue.md` §5, `../gemm/small_m.md` §6.
## 12. Epilogue: round, then store
- **Round to bf16 before a layout change**: a [32, 64] exchange then takes 4096 bytes of LDS, not 8192. m = 128 goes
  through an XOR-swizzled exchange into `BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])`, stores with `cache=".wt"`
  and calls `_keep_alive()` (`gluon/memory.md` §15). A lane stores 2 or 4 bytes at M ≤ 8, 8 at M = 16–64 (n7168:
  16–32), 16 above *(field, E17)*; `../gemm/epilogue.md`.
- **The store hint is chosen per size; measured only at m = 6144 and 8193.** The kernels mix none, `.wt` and `.cs`
  *(field, E17)*. On a Gluon write stream no hinted store beat the unhinted one by more than the 0.3–1.5 % noise and
  `.cs` was slowest, 5.5–7.2 % below *(field, E18)*; `.cs` → none cost 1.7–1.9 % at m = 6144 and gained 0.1–0.7 % at
  m = 8193 *(field, E24)*. `.wt` through `gl.store` inserted a wait after each store; `buffer_store` did not
  (`gluon/memory.md` §6).

## Evidence

Triton paths are `triton-lang/triton@c01b677` unless a line names a wheel. n3072 and n7168 are the fp8 shapes of §1's table; "the ruler", its timer and its speedups are [tuning.md](tuning.md) §1's; MM64-FP4, DS256 and DS512 are MoE layer labels ([moe.md](moe.md) §1).

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per value, the ruler (Kineto), speedups as tuning.md §1 defines them, against aiter's `gemm_a8w8_blockscale` for the fp8 block-scaled GEMMs and `gemm_a16w16` for bf16] one measurement per size, from five measurement runs: n3072 m = 1, 2, 4, 8, 16, 32, 128: 1.429, 1.397, 1.307, 1.435, 1.406, 1.418, 1.477 and n7168 m = 1, 2, 8, 16: 1.664, 1.811, 1.840, 1.725 (one run); n3072 m = 64, 256, 8193: 1.412, 1.199, 1.486, N 2624 × K 6144 m = 2, 4, 8, 64: 1.048, 1.070, 1.062, 1.174 and N 6144 × K 2048 m = 2, 4, 8, 16, 32, 64: 1.116, 1.129, 1.292, 1.138, 1.064, 1.116 (a second); n3072 m = 6144, 8192: 1.246, 1.298 (a third); n3072 m = 1024, 2048, 4096: 1.191, 1.339, 1.356 and n7168 m = 32, 64, 128, 256: 1.759, 1.488, 1.114, 1.138 (a fourth); n7168 m = 4: 1.679 (a fifth); a later run read n7168 m = 1 at 1.728
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, 4 runs per arm alternated] n3072 m = 8193, the bulk compiled at M = 8193 instead of M − M % BM = 8192: kernel 47.62 → 52.07 µs, speedup 1.468 → 1.343 (0.91); the other run 46.66 → 51.38 µs, speedup 1.492 → 1.354 (0.91)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, Gluon test kernels against a float64 reference, error relative to Σ|a·b|] `mfma_scaled` with `None` scales at 16 × 16 × 128, 4 seeds: worst error 1.031e-05, plain fp8 `mfma` 1.031e-05 (32 × 32 × 64: 1.013e-05); block scales drawn 2^U[−3, 0] rounded to the E8M0 scale operands: error 0.1688 on one 16 × 16 × 128 tile, one instruction per 128-K group and an fp32 fold: 7.223e-06; the three fold spellings in a 64 × 256, K = 1024 kernel with fp32 output differ bitwise in 11.0–52.7 % of elements, each within an fp32 dot-product rounding bound at K = 1024; 32 × 32 × 64 halves chained 8 of 8, error 5.081e-06, 148 fold VALU instructions against 277 folding each half
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, register-operand Gluon micro-kernels, median of 3 alternated measurements, each the median of 3 rounds of 10 CUDA-graph replays behind a 1 GiB read flush] M = 32, N = 4096, K = 7168: 256 16-column workgroups splitting K over 4 waves 20.80–21.01 µs, 128 two-wave 32-column programs 45.38–45.50 µs, 256 one-wave 16-column programs 45.48–45.54 µs (the split 0.457–0.463 of the faster, 2.16–2.19×), K split over 4 one-wave workgroups per tile plus a reduce kernel 22.26–22.59 µs (1.059–1.077× the wave split), error 0.00244 in all four; compiled (4 warps, `gl.load` operands, `fma(part, sx * sw, acc)` fold), the wave split has 74 VGPRs, no spill, 4096 bytes of LDS and 16 MFMAs in all 3 runs; M = 2, N = 7168, K = 2048, 448 one-wave programs, 16 MFMAs each: 8 K groups × 2 tokens in A's 16 rows 16.12–16.26 µs, one group per A tile 17.26–17.58 µs (0.925–0.934), error 1.8e-05 both
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1–7 per size, the ruler] the speedup of unchanged kernels across the repeat measurement runs of each: n3072 m = 1: 1.316–1.429, 2: 1.329–1.451, 4: 1.286–1.404, 8: 1.372–1.531, 16: 1.359–1.413, 32: 1.326–1.483, 64: 1.347–1.443, 128: 1.426–1.491, 256: 1.135–1.204, 6144: 1.245–1.284, 8192: 1.298–1.334, 8193: 1.454–1.536, 1024 / 2048 / 4096 one run each; n7168 m = 1: 1.664–1.845, 2: 1.708–1.862, 4: 1.679–1.808, 8: 1.791–1.885, 16: 1.725–1.877, 32 / 64 / 128 / 256 one run each
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, 4 runs per arm alternated] n3072 m = 16, `PREFETCH` 5 → 3: speedup 1.475 → 1.285 (0.87) and 1.468 → 1.294 (0.88), kernel 4.232 → 4.851 and 4.270 → 4.845 µs, B/A time 1.124–1.150 in all 8 pairs; 5 → 4: 1.456 → 1.459 and 1.445 → 1.449 (1.00), 4.272 → 4.263 and 4.312 → 4.301 µs, pairs 0.979–1.032; 5 → 7: 1.448 → 1.449 and 1.448 → 1.452 (1.00), 4.294 → 4.293 and 4.309 → 4.295 µs, pairs 0.990–1.004 and 0.969–1.019; compiled steady waits `vmcnt(12)` at 5, `vmcnt(4)` at 3, `vmcnt(20)` at 7
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, §5's skeleton launched at M = 16, N = 256, `PREFETCH` 5, against a float32 per-group reference, bound 1 % of the reference's largest value] 8 slots (32768 bytes of LDS) at K = 1024, 2048, 4096, 5120, 7168: max error 0.075–0.213 against bounds 0.333–0.979; 40 slots (163840 bytes) at K = 5120: 0.2175 against 0.6816; 56 slots at K = 7168: the launch raises `OutOfResources` (229376 bytes required, 163840 the limit)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, 4 runs per arm alternated] n3072 m = 16, the bank XOR of §6 off → on: speedup 1.460 → 1.453 (0.995), kernel 4.245 → 4.263 µs; the other run 1.453 → 1.474 (1.014), 4.301 → 4.241 µs; B's output bitwise equal to A's
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, 4 runs per arm alternated] n3072 m = 16, `waves_per_eu` 3 → 0 (unset): speedup B/A 0.997 and 0.990, kernel 4.251 → 4.258 and 4.264 → 4.307 µs
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), one GPU, 4 runs per arm alternated, arms in a fixed order] n3072 m = 4096, M bands of 4 → 1: speedup 1.351 → 1.325 (0.98), kernel 25.38 → 25.87 µs (A 25.36–25.40, B 25.85–25.88), B/A 1.019–1.020 in all 4 pairs
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto), one GPU, 4 runs per arm alternated, arms in a fixed order] n7168 m = 64, the program → N-tile permutation removed: speedup 1.479 → 1.481 (1.00), kernel 6.262 → 6.262 µs, round spreads 1.3 % and 1.8 %
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, the unchanged kernel against itself] n3072 m = 16, the A arm in four sessions of 4 runs, back to back in one job: means 1.4507, 1.4642, 1.4722, 1.4536 (range 1.48 %) and 1.4488, 1.4578, 1.4720, 1.4552 (1.60 %), run spreads 2.38, 2.55, 2.03, 2.47 % and 2.51, 2.83, 3.10, 2.08 % per session; kernel time 4.296–4.297 µs in the full measurement run, 4.217–4.229 µs calling its graph-replay timer directly; n7168 m = 64 6.376–6.402 µs and n3072 m = 4096 25.39–25.65 µs, both ≥ 1.4 × 4.1 µs, A and an identical copy alternated with it in one job 0.063–0.083 % and 0.017–0.025 % apart in mean kernel time
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, census of the kernels compiled by one measurement run per kernel, one GPU; m = 16 also in 2 compile-only runs] the 24 a8w8 sizes, one kernel each: MFMAs only `v_mfma_scale_f32_16x16x128_f8f6f4` and `v_mfma_scale_f32_32x32x64_f8f6f4`, the latter at (3072, 256), (7168, 128), (7168, 256); `.vgpr_count` (`.agpr_count`) and `shared` / 1024 equal §10's table at all 24; VGPR and SGPR spills and `.private_segment_fixed_size` 0 at all 24; `num_warps` 1 (10 kernels), 2 (2), 4 (12), `waves_per_eu` in 13; stores `store_short` at n3072 m = 1–4 and n7168 M = 1–8, `store_dword` at m = 8, `dwordx2` at m = 16–64 and n7168 M = 16, 32, `dwordx4` from m = 128 and at n7168 M = 64–256; store bits none, `sc0 sc1` or `nt` (all `global_store`) at the sizes of §12; `.ca` in the m = 8193 source only, its `… lds` loads without cache bits and the same with `.ca` removed, `.cg` giving `nt sc0`; m = 16's kernel with `waves_per_eu` 3: 88 VGPRs, 8 AGPRs, unset: 84, 0, no spill
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, Gluon streaming microbenchmarks of a 1 GiB bf16 tensor, 16 bytes per lane; A/Bs on the ruler (Kineto), arms alternated] reads with `.cg` buffer loads: 256 programs × 4 waves 2.24–2.29 TB/s with 1 load in flight per lane (about 1 MB in flight; 1024 one-wave programs 2.16–2.20), 5.70–5.76 with 4 (about 4 MB); the other 4 MB configurations 6.10–6.12 (1024 programs × 4 waves, 1 load), 6.21–6.23 (512 × 8 waves) and 6.29–6.33 TB/s (512 × 4 waves, 2 loads); n3072 m = 16 on the ruler with queue profiling forced, 3 rounds per arm: `PREFETCH` 3 against 5 call time 1.115–1.140×, speedup 0.877–0.898, 7 against 5 0.969–1.001×; 2048 programs × 4 warps, median of 9 rounds of 10 launches, variants interleaved: reads, `.cg` over none 1.132–1.135 on `buffer_load` and on `gl.load`; writes over unhinted, `buffer_store` / `gl.store`: `.wb` 0.989–1.007 / 1.002–1.005, `.cg` 0.987–1.005 / 0.990–1.005, `.wt` 0.998–1.005 / 0.983–0.996, `.cs` 0.933–0.942 / 0.928–0.945; none, `.wb` and `.cg` (the same store without cache bits) 0.3–1.5 % apart per run and path; 64 × 64 bf16 tiles, 1024 and 2048 4-warp programs, median of 7 × 5 launches, 4 runs: async copies (1 or 2 tiles in flight) over register-only loads 0.96–1.01 (1.3–4.3 % slower at 2048 programs); the 8-token Qwen2-MoE router projection with register instead of async loads, call time −0.1 % to +1.5 %
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=5, the ruler's timer (Kineto, queue profiling forced) and a bare CUDA-graph replay timed with CUDA events] one trivial kernel 4.17 µs, two 8.28 µs, an empty `zero_()` 4.17 µs, the N 2624 × K 6144 reduce kernel alone 4.22 µs; the N 2624 × K 6144 m = 64 call 12.57 µs against 8.37 µs for its split GEMM kernel alone (+4.2 µs); one more chained trivial Gluon kernel in a bare graph 1.82 µs of wall time at grid 1, 1.84 µs at grid 256; four earlier runs measured one kernel at 4.16–4.32 µs and the chained kernel at 1.77 µs, grid 1
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, Gluon MFMA-rate microbenchmark, register-resident operands] `mfma_scaled` e4m3 with `None` scales: 4899–4934 TFLOP/s at [16, 16, 128], 4907–4949 at [32, 32, 64] (16 × 16 over 32 × 32 0.997–1.000); plain fp8 `mfma` 2444–2468 at 16×16×32, 2441–2467 at 32×32×16, the scaled rate 1.995–2.008× and 2.006–2.012× of it; on one seeded 16 × 16, K = 128 tile the `None`-scale output bit-identical to plain fp8 `mfma`, both 2.85e-05 of the reference's largest value against float64
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler (Kineto), one GPU, 4 runs per arm alternated; bytes and FLOPs counted from the shapes] n3072 m = 4096, the fold `… * xs_acc * sw` → `… * (xs_acc * sw)` in the K loop: speedup 1.348–1.369 → 1.456–1.468, kernel 25.18–25.77 → 23.47–23.87 µs (A over B 1.069–1.082); n3072 m = 8192 → 8193 (baseline time = speedup × kernel time): baseline 61.77–62.81 → 68.75–70.25 µs, kernel 46.91–49.22 → 46.32–48.59 µs (baseline 1.109–1.127×, kernel 0.984–0.988×); the a8w8 calls at M = 2–64: n3072 4.13–4.50 µs, n7168 4.19–4.67 µs to M = 32 and 6.27–6.34 µs at M = 64; m = 4096: 38.66 GFLOP and 36.18 MB (bf16 out 25.17 MB), 7.85 µs at 4923 TFLOP/s and 6.03 µs at 6 TB/s estimated, measured 25.16–25.74 µs, 30.51–31.20 % of MFMA peak, 1.406–1.438 TB/s; n7168 M = 64 15.73 MB in 6.272–6.343 µs, 2.480–2.508 TB/s; estimates: n7168 M = 256 7.52 GFLOP, 1.53 µs at 4923 TFLOP/s against 2.45 µs to read 14 MiB at 6 TB/s; M = 32, N = 4096, K = 7168 1.879 GFLOP, 0.76 µs at half the F8F6F4 rate against 4.89 µs of reads
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, Gluon microbenchmark, 1 GiB read flush before each launch, median of 9 launches, 3 alternated rounds] 8 readers per chunk, consecutive program ids → ids congruent mod 8: 21.3–21.5 → 11.8–12.0 µs (64 KB chunks) and 156.3–159.0 → 74.4–74.6 µs (512 KB), median ratios 1.78–1.80 and 2.08–2.12, single rounds 1.76–1.82 and 2.07–2.17; the XCC of every program equals its linear id, axis 0 fastest, mod 8, on 10 grids (3-D included), 3 launches each; HIP `L2_cache_size` 4194304 bytes, and re-reading 2 MiB per XCD cost 2.22–2.23× less per byte than 8 MiB per XCD
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto), one GPU, 4 runs per arm alternated] Qwen2-MoE router projection at 256 tokens, split-K 4 → 2, grid 256 → 128 four-wave programs: speedup 1.905–1.922 → 1.435–1.445 (0.750–0.756), call 9.94–10.06 → 13.23–13.35 µs, B/A time 1.320–1.347 in all 12 pairs; fold delay 2 → 0, B/A time per pair: n3072 m = 256 0.996–1.036, run means 1.000–1.008, n7168 M = 2 0.974–1.049, run means 0.990–1.011; compiled, m = 256's kernel with a fold delay of 2 and 0 both have 24 `s_nop` wait cycles and 1 VALU read of an MFMA result within 8 instructions, in a different instruction order; n3072 m = 256 `pn ^ (pm * 2)` → `pn`: B/A time 0.937–0.988 in all 12 pairs, run means 0.960–0.974, B accurate; n3072 m = 6144 run on the strip kernel instead of the generic one: 39.41–40.20 → 38.66–39.90 µs (0.981–0.992), B accurate
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), one GPU, 4 runs per arm alternated] MoE weight loads at 256 tokens: MM64-FP4 (the kernel for 128–256 tokens) `.cg` removed: kernel 104.1–104.8 → 107.7–107.9 µs (1.029–1.035), speedup 1.180–1.181 → 1.144–1.145, B/A time 1.015–1.044 in all 8 pairs, every B run's speedup below every A run's, its unchanged 128-token size 0.994–0.999; DS512 `.cg` added on the 128-row gate-up tiles: 226.4–231.2 → 228.0–232.4 µs (1.005–1.007), speedup 1.032–1.039 → 1.027–1.033, B/A time 1.004–1.008 in all 8 pairs, A and B runs separated in one of the 2 runs; n3072 output store `cache_modifier` `.cs` → none (36 and 48.01 MiB of bf16 output): m = 6144 kernel 40.03–40.13 → 40.72–40.91 µs, speedup 1.251–1.252 → 1.228–1.229, B/A time 1.016–1.020 in all 8 pairs; m = 8193 46.89–47.53 → 46.83–47.18 µs, speedup 1.470–1.482 → 1.480–1.484, B/A time 0.992–0.9997 in all 8 pairs, A and B runs not separated
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 for timings (one run, 12 balanced cycles per configuration; at n7168 M = 64 12 AB/BA pairs on the ruler and 6 A/A pairs), N=2 for correctness and layout (21 seeded tests per run)] §5's skeleton at M = 16: 8 ring slots and private slots correct at (N, K) = (3072, 1536), (7168, 2048), (3072, 4096), (4096, 7168), error / max|reference| 0.00172–0.00302, the `_reinterpret` views equal byte for byte; 8 ring slots against 32 private at K = 4096: 6.239 against 7.601 µs (N = 4096), 8.127 against 13.165 µs (N = 7168); `PREFETCH` 1–11 over N = 1024–14336 at K = 4096 and 7168, 110 arms accurate: knee at [8, 8, 8, 5, 3] and [8, 8, 8, 5, 5], 1.84–14.68 MB estimated in flight, below 0.8 MB 1.68–4.49× the minimum; at SLOTS 12, N = 4096, K = 4096 / 7168: P4 / P5 1.434 / 1.651, P7 / P5 1.186 / 1.218 (1.184–1.189 / 1.216–1.221), P8 / P5 0.881 / 0.847. K split over the waves, M = 16 / 32 / 64 × seven (N, K), 112 arms accurate: at M = 32, N = 4096, K = 7168 15.36 µs against 40.63 / 40.44 µs unsplit (wave over cross-workgroup split 0.863); at M = 16 1.277× a deep-prefetch skeleton at N = 2048, K = 7168 and 1.191 / 1.256× at N = 4096, K = 4096 / 7168; at M = 64, N = 4096 unsplit over split 1.554 (K = 7168) and 1.627 (K = 2048); wave over cross-workgroup 1.149 / 1.380 at K = 7168, N = 2048, M = 32 / 64 (1.148–1.151 / 1.377–1.383), 0.99840–1.00178 at M = 32, N = 7168, K = 7168. K-group folds at M = 1 / 2 / 4 / 8 × (N, K) = (3072, 1536), (7168, 2048), (7168, 7168), 36 arms accurate (1.4e-5–1.8e-5): min(FA, FAB) / U 0.309–0.512 at M ≤ 4, gains 1.594 / 1.516 / 2.832 at M = 8 and 2.368 / 1.953 / 3.013 at M = 1, FA alone at M = 1, N = 7168, K = 2048 0.98585 (0.98459–0.98711). n7168 M = 64 with 4 slots and `PREFETCH` 3, accurate on 24 seeds: 6.315 → 6.187 µs, geometric B/A 0.979803 (0.979154–0.980452), pairs 0.9788–0.9822, A/A 1.000674 (0.999134–1.002217) (the n7168 M = 64 kernel and Gluon micro-kernels)
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, two GPU runs of synthetic one- and four-wave rings with relaxed reads and a single buffer; 2048 programs, 200 launches per delay setting, 4 settings per run (one wave: 0, 20, 39, 39 dependent loads; four waves: spin delays 0, 1, 4, 16 µs)] one-wave ring refilling the just-read slot without a barrier: 2.8–5.1 % of programs read refilled data in every launch, zero wrong in 1600 launches with it; four waves, 2 groups ahead in 3 slots: wrong sums in every launch, a pinned variant 48–89 % of outputs wrong, zero wrong with 4 slots or 3 plus a barrier; single buffer without the barrier: wrong in all 200 launches at each delay (38–72 % of outputs), zero wrong in 1600 with it; the n3072 m = 8192 kernel without that barrier passed its accuracy check in six runs
- E27 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compiled toys and one timed toy] consecutive committed groups of 3, 2 and 1 copies: `vmcnt(0/1/3)` at `wait_group(0/1/2)`; scale loads after or before two copies wait `vmcnt(1)` / `vmcnt(3)`, after or before four copies `vmcnt(0)` / `vmcnt(4)`; a 192-program, one-wave, eight-group toy with scales first 6.078 µs against 6.030 µs after (1.008×)
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of balanced AB/BA pairs on the ruler (Kineto), 4 pairs per size unless stated, mean B/A time with a paired 95 % t interval; tile placement modeled as `pid % 8`, L2 fill estimated on the CPU] B is the kernel with only its tile order edited: n3072 m = 64 without its stripes 1.11993 (1.0965–1.1436), m = 128, which has no remap, with m = 256's `pn ^ (pm * 2)` applied 1.05936 (1.0566–1.0621), M bands → 1 at m = 2048 (from 2) 1.00651 (1.0054–1.0076), m = 4096 (from 4) 1.01862 (1.0181–1.0191; 25.981 → 26.465 µs) and m = 8192 (from 4) 1.00935 (1.0085–1.0102); n7168 M = 128 with the N tile index rotated by the M tile, its parity XOR kept, 1.04045 (1.0391–1.0418), M = 64 without its permutation 0.99305 (0.9856–1.0005), M = 2 without its remap (12 pairs) 1.02350 (1.0101–1.0372); n3072 M = 1 and M = 16 without their remaps (12 pairs each) intervals 0.9895–1.0196 and 0.9953–1.0211; DS256 at 2048 tokens (the kernel for 1024–3072 tokens), a whole MoE call, in row-major tile order 1.02654 (1.0104–1.0428); modeled XCDs per N tile 1 → 4 at n3072 m = 128 and 1 → 2 at n7168 M = 128; n3072 m = 256 `pn ^ (pm * 2)` → `pn` 6.0875 → 5.906 µs, 0.97012 (0.9689–0.9713), CPU fill 21 → 7.5 MiB; m = 4096 M bands of 4 → 1 CPU fill 30 → 52.5 MiB; all outputs accurate
- E29 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run per padding setting, 12 balanced pairs per arm, 24 accuracy seeds per arm] n7168 M = 64 with four slots fixed, LDS 98304 bytes (no padding) or 131072 (32768 bytes padded), one CTA per CU either way: `PREFETCH` 2 over 1 time 0.7071 (95 % interval 0.7063–0.7078) and 0.7002 (0.6995–0.7009), `PREFETCH` 3 over 1 0.7350 (0.7340–0.7360) and 0.7270 (0.7262–0.7279); all arms accurate
- E30 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (rocprofiler-sdk), 12 alternating rounds, geometric mean of per-round ratios] §5's skeleton at M = 16, `PREFETCH` 5, `waves_per_eu` 3, one private slot per K group over a ring of 8 slots, outputs bitwise equal: K = 4096, N = 4096 / 7168 1.2369 / 1.4687, the private arm 131072 bytes of LDS and 8 VGPRs spilled; K = 3072, no spill: 1.0183 / 1.3289; N = 7168, K = 2048 0.9987; N = 3072, K = 1536 1.0019 (§5's skeleton)
- E31 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one CUDA graph per arm, each call reading its own weight copy, 16 rounds with the arm order rotated, geometric mean of per-round ratios, A/A within 0.3 %] an independently written copy of E25's U, FA and FAB kernels, every configuration in bound: min(FA, FAB) / U 0.344–0.514 at M = 1 / 2 / 4, FAB in all nine; the M = 8 gain below the M = 1 gain at all three (N, K); FA / U at M = 1, (7168, 2048) 0.885; FA at (7168, 7168) 27.70 / 27.01 µs at M = 4 / 8 against 11.23 / 12.93 µs in E25's run (Gluon micro-kernels)
- E32 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one process, 400 rounds with the variants in random order, outputs compared with their source tiles on the GPU; ISA of the launched binaries] 11 one-wave Gluon rings, each step `wait_group`, `load_shared_relaxed` of a slot, then its refill: with `gl.barrier()` every binary read before its DMA with no `lgkmcnt` wait between, and the static and rolled 2-slot 16 KiB bank-conflicted rings read refilled data in 400 of 400 launches (9.8–16.2 % of programs), the other nine in none; with an inline `s_waitcnt lgkmcnt(0)` added, zero wrong in all 11, 0.988–1.013× the time with `gl.barrier()` alone (synthetic rings, 4096 programs × 16 steps)
- S3 triton/experimental/gluon/language/_core.py:382 in the Triton 3.7.0 wheel (3.7.0+gitb4e20bbe.rocm7.14.0a20260608): `_reinterpret(self, dtype, shape, layout)`; its amd/cdna4/async_copy.py:105 accepts only `BlockedLayout` or `SliceLayout` offsets; its amd/cdna4/__init__.py has no `compute_efficient_padded_shared_layout`
- S5 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py:139-143 `compute_efficient_padded_shared_layout` returns `None` when `k_width` is not 4, 8 or 16
- S6 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_ops.py:68 both scales `None`: `uint8` `0x7F` (:69), a splat in the scale layout (:99), `dot_scaled` (:105); the version-4 unscaled fp8 entries `mfma_f32_16x16x32_fp8_fp8` and 32×32×16 at third_party/amd/lib/TritonAMDGPUTransforms/MfmaGroup.cpp:225, :205, 16×16×128 and 32×32×64 only as `mfma_scale_*_f8f6f4` (:264-268)
- S9 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:327 `gluon_to_ttgir` runs no loop scheduling or automatic pipelining pass; its `add_warp_pipeline` (:339) acts only on ops marked `triton.warp_pipeline.border` and skips other loops (third_party/amd/lib/TritonAMDGPUTransforms/WarpPipeliner.cpp:39-40, :413); `make_ttgir` runs `add_schedule_loops(num_stages)` and `add_pipeline` at :288-289; triton-lang/triton@c01b677:include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td:47 `async_wait` "does not provide any syncronisation in the CTA" (:54); lib/Analysis/Membar.cpp:289-298 a barrier after a memory wait with no later barrier or wait before the next access; third_party/amd/include/TritonAMDGPUToLLVM/MembarUtility.h:9-28 the AMD filter drops the barrier between an async copy and a local load synced by `AsyncWait` (what `load_shared_relaxed` marks) of the same buffer, and notes it is wrong for a single buffer refilled after its read; code at third_party/amd/lib/TritonAMDGPUToLLVM/MembarUtility.cpp:11
- S14 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:71 `buffer_load_to_shared`, which "does still complete in order with ttgl.loads/stores or buffer_loads/stores on CDNA4" (:78-80) and fails to lower unless 128 or 32 bits per lane, writes to `dest` coalesced and a swizzle only within a warp (:89-94); `wait_group` at :137; `load_shared_relaxed` at :151
- S19 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:245 `convert_layout(..., assert_trivial=True)` raises a `TypeError` at compile time when the conversion is not trivial
- S22 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:103 `schedule_hint`: "Experimental; right now no effect" (:103-105); Triton 3.7.0 mapped `memory-bound-attention` to `amdgpu-sched-strategy` `iterative-ilp` at triton/backends/amd/compiler.py:393-394 of the Triton 3.7.0 wheel (3.7.0+gitb4e20bbe.rocm7.14.0a20260608)
- S25 triton-lang/triton@c01b677:third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp:144 CDNA4 shared memory `160 * 1024` (:144-145); python/triton/compiler/compiler.py:466 raises `OutOfResources` at the first launch when `metadata.shared` exceeds the device's (:466-468)
