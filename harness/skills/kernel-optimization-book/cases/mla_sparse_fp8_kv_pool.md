---
title: "Sparse MLA with one query token per sequence on DeepSeek-V4's padded fp8 KV pool, 64 heads, 128 window slots plus 0, 512 or 8256 compressed-cache slots — one dequantised 32-key LDS tile feeds both GEMMs for all 64 heads; a second launch merges the partials"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["one query token per sequence", "sparse top-k", "batch 1-16", "batch 32-64", "batch 128-256"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over sglang's TileLang dpsk_v4_fp8_attention_fwd, one-sided lower bound of the time ratio over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call, per size", value: "1.165–2.405; 61 of 61 sizes ≥ 1.03", gpu: MI355X, workload: "window only (128 indices into a pool of 256-slot pages), 64 heads, one query token per row, batch 1–256 × 4–9 pool sizes", date: "2026-10-28"}
  - {metric: "speedup over sglang's TileLang dpsk_v4_fp8_attention_fwd, one-sided lower bound of the time ratio over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call, per size", value: "2.396–5.845; 61 of 61 sizes ≥ 1.03", gpu: MI355X, workload: "window plus an extra pool of page size 2 with 8256 indices, batch 1–256 × 4–9 pool sizes", date: "2026-10-28"}
  - {metric: "speedup over sglang's TileLang dpsk_v4_fp8_attention_fwd, one-sided lower bound of the time ratio over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call, per size", value: "2.362–5.078; 61 of 61 sizes ≥ 1.03", gpu: MI355X, workload: "window plus an extra pool of page size 64 with 512 indices, batch 1–256 × 4–9 pool sizes", date: "2026-10-28"}
---

# Sparse MLA with one query token per sequence on the DeepSeek-V4 fp8 pool: one dequantised tile for all 64 heads

Sparse MLA for DeepSeek-V4-Flash, one query token per row ("batch" = rows), in three configurations named by their
extra pool: "no extra" (window only), "extra 8256" (extra page size 2, 8256 indices), "extra 512" (extra page size 64,
512 indices). sglang's DSA backend (8 heads, 576-byte rows, top-2048) is another op:
[dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md).

| File under `sources/mla_sparse_fp8_kv_pool/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (3 files, entry `kernel.py`) | FlyDSL, extra page 2 with 8256 indices, 64 heads batch 1–128 (8 sizes) and 128 heads batch 1–32; `few.py` and `many.py` | 1,705 |
| `kernel_2.py` | FlyDSL, the op with and without the extra cache, 64 heads; batch 1–256 (9 sizes): the design this page measured | 548 |
| `kernel_3/` (3 files, entry `kernel.py`) | FlyDSL, extra page 64 with 1024 indices; 64 heads batch 1–128 and 128 heads batch 1–32 | 1,659 |

## Applies when

- Paged KV in DeepSeek-V4's fp8 pool: one query per row, 64 heads, q bf16 (512 per head), `sparse_lens`, attention
  sinks, lse returned. Pages of 256 slots; a slot is 576 bytes (448 fp8 e4m3 values, then 64 bf16 rope values) plus an
  8-byte scale slot (7 UE8M0 exponents, one per 64 values) after the page's payloads, each page padded to a multiple
  of 576 bytes. 128 indices per row; the extra configurations add a second pool of the same format.
- Sizes: batch 1, 2, 4, …, 256, each with 4–9 of nine pool sizes (10543–12317 pages; extra pools 105428–123163): 61
  sizes per configuration. Pools are large (estimated 1.8 GB main at 12317 pages, 4.6 GB extra for extra 512).
- Accuracy `bounded`: `output` atol 1e-2, rtol 1e-2 + 2⁻⁷; `lse` atol = rtol = 1e-3. `kernel_2.py` and
  `kernel_3/few.py` dequantise by the reference's own bit assembly, exact at scale bytes 8–246. The other three files
  dequantise to f16, exact only at scale bytes 120–134 (`kernel_1/few.py`), 117–131 (`kernel_3/many.py`), 114–134
  (`kernel_1/many.py`, by its header); outside, small codes go subnormal/zero or large ones overflow. The measurement
  draws scale bytes from 124–127.
- Yardstick: sglang's TileLang `dpsk_v4_fp8_attention_fwd`, not aiter.

## Counter-signals

- **Window-only at batch ≥ 128 is the thinnest:** 1.165–1.188 at 128, 1.193–1.354 at 256, against 1.582–2.405 at
  ≤ 64 *(field, E1)*; cause not established.
- **Nine pool sizes only;** the TP8 decode pool (12153 main, 121529 extra pages) at batch 1, 2, 4 only.
- **Uniform lengths and indices:** serving inputs follow top-k selection, whose index structure moved gather cost on
  another sparse kernel (`../attention/split_kv.md` §7); not measured. At batch 1 the drawn lengths set the work: extra
  8256 reads 2.809–5.845 *(field, E2)*, each size reproducing within 4.1% in the other run *(field, E4)*.
- **`sm_scale` and `kv_scale` are compile-time in `kernel_2.py` and `kernel_3/many.py`:** a new value compiles at the
  call that brings it, possibly inside graph capture (`../gemm/autotune.md` §5). `kernel_1/many.py`, `kernel_3/few.py`
  take them as launch arguments; `kernel_1/few.py`'s plan calls `flyc.compile` per new pair (recompile not checked).
  Measured: `sm_scale` 0.0442, `kv_scale` 1.0.
- **Workspace cached per batch size for the process:** estimated 0.26, 1.3, 8.75 MB per row (no extra, extra 512, extra
  8256), about 4.5 GB for extra 8256 over its nine batches; two streams calling one size at once would share it.
- **The pool is addressed from its storage start** (`torch.as_strided(raw, …, 0)`, not `data_ptr()`): a view inside a
  larger allocation reads the wrong base. sglang's pools were not checked.
- **Combine shape: use one wave per workgroup where outputs merge few partials.** The 4-wave LDS-merge combine suits 20
  (extra 512) and 133 (extra 8256) partials per (row, head); at 4 (window only, batch 64) one wave was 7% faster, at 133
  and 20 (batch 8) 1.33× and 8% slower *(field, E5)* (`../attention/split_kv.md` §1, `../gemm/grid_pricing.md` §2).
  Unpriced: a producer owning one 32-key tile (§5 of the split-KV card: race split counts per batch), bf16 partials.
- **Host cost:** each call re-binds through a `@flyc.jit` launcher (`../flydsl/attention.md` § measurement §6); graph
  replay hides it, an eager caller pays it.
- **64 heads are compile-time in `kernel_2.py`;** `kernel_1/`, `kernel_3/` take heads in groups of 64 (no 128-head
  window-only kernel). They stop at a group count: `kernel_1/many.py` above 256 groups or index widths summing past
  9792; `kernel_3/many.py` from 512 groups; `kernel_3/few.py` asserts widths 128 and 1024. Nothing above 128 groups
  was timed.

## Mechanism

`kernel_2.py`: two launches per call, a partial kernel on (batch, slots) and a combine on (64 heads, batch), 256
threads (4 waves) each.

**Slots:** one per 32 indices of each segment, 4 for the window plus 16 (extra 512) or 258 (extra 8256), fixed by the
configuration; k = 32 keys a slot, 64 once a segment's live length passes 1024. A slot past the live length exits at
once; live partials stay packed (4, 20 or 133 slots per row).

**Gather and dequantise into one LDS tile:** eight threads per key, 32 keys. Seven threads each read 64 fp8 bytes
(four 16-byte loads) plus the block's UE8M0 exponent and build bf16 by integer bit assembly (exponent and mantissa
shifted, exponent + scale − 7 in one add per pair, sign to bit 15); the eighth copies the 64 bf16 rope values. One
bf16 tile of 32 keys × 512 dims (32 KiB) as 16 blocks of 32 × 32. A negative or out-of-length key reads slot 0 with a
−1e30 bias (`../attention/split_kv.md` §4). A payload touches 5 lines of 128 bytes plus its scale. In `kernel_2.py`'s
partial kernel, the core of the assembly:

```python
        # 8323199 = 0x7F007F: exponent and mantissa, up 4 bits; 8388736 = 0x800080: the sign, to bit 15
        o0 = (((x01 & fx.Int32(8323199)) << 4) + c2) | (
            (x01 & fx.Int32(8388736)) << 8
        )
```

**Logits, heads on the lane:** each wave owns 16 heads with q in registers; per 16-key half, 16
`mfma_f32_16x16x32_bf16` with A = keys from LDS, B = q, so each lane holds one head and the row max/sum is an in-lane
fold over 8 keys plus two `shuffle_xor` (16, 32) (`../attention/mfma_layout.md` §3–4, `../attention/softmax.md` §3, §5).

**P·V from the same tile:** the values are the latent's first 512 dims, read again transposed with
`ds_read_b64_tr_b16` (`LDSReadTrans16_64b`): 64 `mfma_f32_16x16x16bf16_1k` per 32 keys and wave, A = P (4 bf16 a lane,
straight from the logits layout), B = Vᵀ, 32 f32x4 accumulators a lane (`../attention/lds.md` §1–3,
`../flydsl/attention.md` § lds §2). One gather and dequantisation feed both GEMMs and all 64 heads:

```python
tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), BFloat16)
tr_layout = fx.make_layout(4, 1)
```

**Online softmax:** running max starts at −1e20 (masked blocks give P = 0, `../attention/softmax.md` §6.1); `alpha`
moves to the accumulator layout through 16 floats of the wave's own LDS (an `lgkmcnt(0)` wait, no barrier, §6.2 there).
Two barriers per 32-key step. The row sum adds fp32 P, P·V takes bf16 P. Partials stored bf16 after 1/l; lse = (m +
log2 l) · ln 2, −1e30 for an empty slot.

**Combine:** one workgroup per (head, row); wave w walks slots w, w + 4, … four per trip, first the max of the partial
lse, then Σ exp(lse − max) · partial; wave 0 merges the four waves from LDS in wave order; then the sink
(1/(1 + exp(sink − lse))) and `kv_scale`; an empty row gets output 0, lse +inf. Every reduction is fixed-order, no
atomics. A call without an extra pool passes width 0, which compiles that segment away.

**128 heads, `kernel_1/` and `kernel_3/`** (read; stored values, not timed here): the entry counts (request, 64-head)
groups and runs `few.py` up to 8 groups ("latency") and `many.py` above ("throughput"): at 128 heads `few.py` serves
batch 1–4, `many.py` 8–32. Both hold K = V as f16 LDS tiles, Q and P f16, f32 accumulators, f16 partials of O / l.
- **`few.py`:** 256 workgroups of 256 threads; tiles dealt by live lengths; the four waves gather two tiles ahead,
  dequantise into one of two tiles, logits 16 heads a wave (`mfma_f32_16x16x32_f16`), P·V 128 dims of all 64 heads.
- **`many.py`:** 256 workgroups of 512 threads; all groups' key lists cut into 32-key tiles dealt evenly; waves 0–3
  logits and softmax of tile t, waves 4–7 P·V one tile behind (`mfma_f32_32x32x16_f16`); three tile buffers; wave 7
  turns indices into addresses four tiles ahead.
- Lazy running max (moves only past 8 in log2 units); the sink enters once in the merge.

Stored at 128 heads, batch 1–32, pools of 663–4567 pages *(field, E6)*:

| Configuration | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| extra page 2, 8256 indices (`kernel_1/`) | 5.081–7.774 | 7.458–8.335 | 6.936–8.049 | 7.393–8.464 | 8.955–9.852 | 10.708–11.045 |
| extra page 64, 1024 indices (`kernel_3/`) | 4.147–4.728 | 4.359–4.76 | 4.202–4.473 | 2.593–2.639 | 3.648–3.733 | 8.764–9.461 |

**The lowest, 2.593–2.639 at batch 8 with 1024 extra indices, is the first batch on `many.py`** (16 groups): 20.1–20.7
µs against 11.1–12.8 at batch 4 on `few.py`; the 64-head kernel stores its lowest, 2.492–2.934, at the same 16 groups
(batch 16). The 8-group threshold was not raced at 16 groups.

## Result

One-sided lower bound (α = 0.05) of baseline / kernel time over 32 rounds of CUDA-graph replays, 1 GiB flush before
each call, FlyDSL 0.3.2 (pinned over an image shipping 0.3.4.1, `../pitfalls/measured_a_different_build.md`); range
over each batch's pool sizes:

| Configuration | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| no extra *(field, E1)* | 1.901–2.405 | 2.257–2.399 | 2.030–2.400 | 2.244–2.367 | 2.274–2.394 | 1.906–2.033 | 1.582–1.646 | 1.165–1.188 | 1.193–1.354 |
| extra 8256 *(field, E2)* | 2.809–5.845 | 4.069–5.486 | 3.772–5.269 | 3.342–3.967 | 2.811–3.162 | 2.467–2.734 | 2.396–2.625 | 2.428–2.553 | 2.482–2.560 |
| extra 512 *(field, E3)* | 2.620–3.493 | 2.674–3.571 | 3.300–3.585 | 3.114–3.414 | 2.688–2.790 | 2.362–3.614 | 2.738–3.385 | 3.429–3.910 | 4.645–5.078 |

All 183 sizes at or above 1.03 and accurate; an earlier separate run also read all 183 at or above 1.03 *(field, E4)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05) of baseline / kernel time over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call] no extra: speedup over sglang's TileLang dpsk_v4_fp8_attention_fwd 1.165–2.405 per size, 61 of 61 ≥ 1.03; batch 1 1.901–2.405, 2 2.257–2.399, 4 2.030–2.400, 8 2.244–2.367, 16 2.274–2.394, 32 1.906–2.033, 64 1.582–1.646, 128 1.165–1.188, 256 1.193–1.354 (61 sizes)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] extra 8256: speedup 2.396–5.845 per size, 61 of 61 ≥ 1.03; batch 1 2.809–5.845, 2 4.069–5.486, 4 3.772–5.269, 8 3.342–3.967, 16 2.811–3.162, 32 2.467–2.734, 64 2.396–2.625, 128 2.428–2.553, 256 2.482–2.560 (61 sizes)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] extra 512: speedup 2.362–5.078 per size, 61 of 61 ≥ 1.03; batch 1 2.620–3.493, 2 2.674–3.571, 4 3.300–3.585, 8 3.114–3.414, 16 2.688–2.790, 32 2.362–3.614, 64 2.738–3.385, 128 3.429–3.910, 256 4.645–5.078 (61 sizes)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=2, two separate runs on the same image, the second the run of E1–E3; the first run's ruler not stated in the record] the two runs, in order: no extra 1.167–2.439 then 1.165–2.405, extra 8256 2.374–5.616 then 2.396–5.845, extra 512 2.363–5.019 then 2.362–5.078, all 183 sizes ≥ 1.03 both times; per-size ratio between the runs 0.924–1.070; extra 8256 at batch 1 by pool size 2.753, 5.616, 5.542, 5.027, 5.246, 5.523, 3.468, 4.491, 2.791 then 2.809, 5.845, 5.595, 5.071, 5.357, 5.526, 3.444, 4.494, 2.861
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=7 rounds, CUDA-graph replay with a 1 GiB flush per call, arms interleaved] whole-call time, one-wave over four-wave combine, 64 heads, every slot live: 133 partials 1.331 and 20 partials 1.080 at batch 8; 4 partials 0.934 at batch 64; every arm within the accuracy tolerances (the same kernel with only the combine's waves and LDS struct changed)
- E6 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over sglang's TileLang dpsk_v4_fp8_attention_fwd and the kernel time stored with the two 128-head kernels, one run per kernel; the ruler's settings are not stored] 128 heads, 128 window indices, batch 1, 2, 4, 8, 16, 32 at pools of 663, 1283, 3919 and 4567 pages (22 sizes a configuration): extra page 2 with 8256 indices 5.081–11.045 (14.6–70.0 µs); extra page 64 with 1024 indices 4.147–4.76 at batch 1–4 (9.84–12.8 µs), 2.593–2.639 at batch 8 (20.1–20.7 µs), 3.648–3.733 at batch 16, 8.764–9.461 at batch 32; the 64-head kernel with 1024 extra indices stores 2.492–2.934 at batch 16; none below 1.05; accuracy passed at every size
