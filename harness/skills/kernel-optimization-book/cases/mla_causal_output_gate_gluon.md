---
title: "Causal MLA self-attention over packed sequences with the output gate in its epilogue, in Gluon (Kimi-K3: 12 heads, QK 192, V 128, bf16, 1024–8192 tokens in 1–8 sequences) — one launch; query tiles of 32, 64 or 128 rows walk their keys unmasked, then through a masked diagonal stage"
kind: case
ops: [mla, attention]
dtypes: [bf16, fp32]
regimes: ["many query rows per head, causal, keys = queries", "1024-8192 tokens in 1-8 packed sequences"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups stored with the kernels, one run per kernel; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over SGLang's attention for the same call followed by its fused output gate, as stored with each kernel, one run per kernel", value: "1.063–2.581 over the 16 sizes (§ Result)", gpu: MI355X, workload: "12 heads, QK head dim 192, V head dim 128, sm_scale 192^-0.5; 16 sizes of 1024–8192 tokens in 1–8 sequences", date: "2026-12"}
---

# Causal MLA self-attention with the output gate in the epilogue (12 heads, QK 192 / V 128, bf16, one launch)

One Gluon source, delivered once per announced longest sequence (1024, 2048, 3072, 4096, 5120, 6144 or 8192
tokens), for an MLA layer's attention over a call's new tokens when no sequence has a cached prefix. The output
gate is applied while the attention row is still in registers: one launch, no scratch, no atomic. The same head
shape on fp8 operands: [cases/mla_varlen_many_query_rows](mla_varlen_many_query_rows.md); the layer's gated
12-batch GEMM: [cases/bmm_bf16_output_gate_gluon](bmm_bf16_output_gate_gluon.md). Cards:
[attention/INDEX](../attention/INDEX.md), [triton/attention](../triton/attention.md).

| File under `sources/mla_causal_output_gate_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Gluon, causal self-attention of packed sequences with a sigmoid output gate in the epilogue, 12 heads, QK 192, V 128, bf16: one launch, query tiles of 32, 64 or 128 rows; 16 sizes, 1024–8192 tokens in 1–8 sequences | 589 |

## Applies when

- **Op.** Sequence s is rows `qo_indptr[s]` to `qo_indptr[s + 1]` of q, k and v. Per head, query i reads keys 0 to
  i: score = q · k × `sm_scale` over 192 values, softmax weighs v. `output` = bf16(attention) ×
  bf16(sigmoid(`gate`)), rounded to bf16, heads flattened.
- **Operands.** q, k bf16 (tokens × 12 × 192: 128 unrotated values, then 64 rotated); v bf16 (tokens × 12 × 128);
  `gate` and `output` bf16 (tokens × 1536); `qo_indptr` int32; `sm_scale` fp32 192^−0.5; the longest sequence, a
  host integer.
- **Baseline.** SGLang's `KimiK3MLAAttention.forward_normal_core` on its Triton backend (0.5.22, 0.5.23):
  `extend_attention_fwd` with no prefix, which rounds q, k, v to fp8 here (`SGLANG_TRITON_FP8_PREFILL_ATTN`, on by
  default), then SGLang's fused output gate, or `x * sigmoid(gate)` where that does not take the shapes.
- **Sizes.** 16: sequences of 1024 tokens, one to eight a call; one sequence of 2048, 3072, 4096, 5120, 6144 or
  8192; two sequences in 8192 tokens, the longest 4096 or 5120. A longest sequence of 7168 has no kernel.
- **Accuracy.** `bounded`: SQNR floor of 20 dB against fp32, sized for the baseline's fp8 rounding; this kernel
  keeps q, k, v in bf16 and rounds only P to bf16 ([triton/attention](../triton/attention.md) §10). Every stored
  size reads passed. Triton 3.8 or later.

## Counter-signals

- **One sequence of 5120, 6144, 8192 tokens (1.063, 1.159, 1.237) and of 2048 (1.171)** are the lowest
  *(field, E1)*; none is under 1.05. The first three are the mixed grid (§ Mechanism): start there.
- **2048 tokens: time the 64-row tile against the 32-row one.** A call of at most 2048 tokens takes 32-row tiles.
  Two sequences of 1024 store 54.2 µs (1.551), three store 45.3 µs (2.35) on 64-row tiles; one of 2048 stores
  94.7 µs (1.171), one of 3072 stores 107.0 µs (1.569) *(field, E1)*. The threshold was not raced.
- **Unequal sequences: the packed grid is untested.** It is used when under 4/7 of the rectangular grid
  (§ Code 4); no stored size meets the test, so only the rectangular branch was compiled and checked
  ([triton/tuning](../triton/tuning.md) §14). Without it, tiles past a short sequence's end launch and exit after
  two loads: 1920 programs for 1536 tiles at 8192 tokens in two sequences, longest 5120
  ([attention/grid_dispatch](../attention/grid_dispatch.md) §5).
- **The longest sequence is taken on trust.** The grid is sized from the announced value, not the offsets: a longer
  sequence would lose its last rows silently (read from the source).
- **QK head dim is written in as 128 + 64**: a larger one would be cut at 192 without an error.
- **Not covered:** a cached prefix, a log-sum-exp output, fp8 operands, a mask other than causal. **Not timed:**
  the tile and key-group picks against each other, the gate in the epilogue against a gate launch.

## Mechanism

Paths the host code picks (§ Code 1), four-wave programs over (sequences × 12 heads × tiles):

| Call | Query tile, keys per LDS group | `waves_per_eu` |
|---|---|---|
| at most 2048 tokens | 32 rows, 32 | 1 |
| more tokens, one sequence of at most 4096 | 64 rows, 32 | 2 |
| more tokens, several sequences | 64 rows, 16 | 3 |
| one sequence longer than 4096 (mixed grid) | rows 0–511 in 8 tiles of 64 (16), the rest in tiles of 128 (32) | 2 |

**One program** is one (sequence, head, query tile):

- **Q stays in registers** as two MFMA operands, the 128 unrotated and the 64 rotated values.
- **K and V stream through LDS in groups of 16 or 32 keys**, loaded with `gl.amd.cdna4.buffer_load` one group
  ahead and stored to LDS at the top of the next iteration ([triton/gluon/memory](../triton/gluon/memory.md) §12).
- **Scores a 16-key block** with two chained bf16 `mfma` calls ([16, 16, 32]; [32, 32, 16] over 32 keys in
  128-row tiles), then an online softmax in fp32; P rounded to bf16 goes through a P·V `mfma` onto the running sum
  rescaled by alpha ([attention/softmax](../attention/softmax.md) §6.2, §6.5). Waves are laid along the rows
  (4 × 1), so a row's maximum and sum stay in one wave ([triton/attention](../triton/attention.md) §12).
- **Two stages over the keys** (§ Code 2): blocks wholly before the tile's first row with no mask, then the
  diagonal blocks masked to −inf; a row a block has not reached keeps its state, which also keeps an all-masked
  row's −inf − −inf out ([attention/softmax](../attention/softmax.md) §6.1).
- **Gates in the epilogue** (§ Code 3): accumulator / denominator to bf16, sigmoid of the gate to bf16, product to
  bf16, stored.
- **The tile axis is reversed**, so tiles with the most keys get the lowest program ids
  ([attention/grid_dispatch](../attention/grid_dispatch.md) §4); in the mixed grid the 128-row tiles go first
  ([triton/tuning](../triton/tuning.md) §8).

From the call: head count and head dims (constexprs), offsets (device), scale (run time), and on the host the token
count, sequence count and announced longest sequence, from which tile, key group, vector widths and
`waves_per_eu` are compiled in. Written in: the 128 + 64 split, 16-key score blocks, the 512-row split, the
thresholds 2048 and 4096.

**Porting** (read from the source; not made, not timed):

| Change | Re-derive |
|---|---|
| Another QK head dim | The two Q operands and K slices (128 and 64 wide), the two QK `mfma` calls, the LDS shapes of K |
| Another V head dim | `BV` is the next power of two of the V dim: V loads, P·V accumulator and output are sized from it and masked |
| Keys before the queries | Stage 0 walks from the sequence's own first row: a prefix needs its own key base and length, and the tile's block bounds |
| A log-sum-exp output | The row maximum and the denominator are in registers at the epilogue |
| Sequences of unequal length | The packed grid of § Code 4, which no stored size ran; compiled per sequence count |
| Other sizes | The picks of § Code 1 are thresholds on the token count with one stored size or a few on each side |

## Code

Port from `sources/mla_causal_output_gate_gluon/kernel_1.py`; the entries are the pieces a port has to touch.

### 1. The picks by token count, sequence count and longest sequence

`kimi_causal_attention_gate` (line 537); the mixed grid is `_mixed_causal_gate`, every other path
`_compact_causal_gate`.

```python
    if sequence_count == 1 and max_query_len > 4096:
        split = 512
        long_tiles = triton.cdiv(max_query_len - split, 128)
```

```python
    else:
        block_m = 32 if m <= 2048 else 64
        group = 32 if m <= 2048 or sequence_count == 1 else 16
        direct_tiles = sequence_count * triton.cdiv(max_query_len, block_m)

        compact_tiles = triton.cdiv(m, block_m) + sequence_count - 1
        compact_grid = 4 * direct_tiles > 7 * compact_tiles
```

### 2. The key walk: an unmasked stage, a masked diagonal stage, an online softmax

`_prefix_tile` (line 17; the walk from line 93), the 64-row tile of the mixed grid; the other tiles follow the
same two stages. Explained in [attention/softmax](../attention/softmax.md) §6.

```python
    prefix_end = gl.minimum(row_start, length) // 16
    causal_end = gl.cdiv(gl.minimum(row_start + BM, length), 16)
    for stage in gl.static_range(2):
        begin = 0 if stage == 0 else prefix_end
        end = prefix_end if stage == 0 else causal_end
```

### 3. The output gate in the attention's epilogue

The end of `_prefix_tile` (line 144). Work after the attention where the row is in registers:
[triton/attention](../triton/attention.md) §1.

```python
    attention = (accumulator * reciprocal[:, None]).to(gl.bfloat16)
```

```python
    gate = gl.load(G + offsets, valid, 0).to(gl.float32)
    sigmoid = (1.0 / (1.0 + gl.exp(-gate))).to(gl.bfloat16).to(gl.float32)
    gl.store(Out + offsets, (attention * sigmoid).to(gl.bfloat16), valid)
```

### 4. A packed grid finds its tile's sequence by walking the offsets

The head of `_compact_causal_gate` (line 308; `if COMPACT:` at line 318), not a tested path (§ Counter-signals).

```python
        for sequence in gl.static_range(SEQUENCES):
            sequence_start = gl.load(Indptr + sequence).to(gl.int32)
            sequence_end = gl.load(Indptr + sequence + 1).to(gl.int32)
            sequence_length = sequence_end - sequence_start
            next_base = tile_base + gl.cdiv(sequence_length, BM)
            owns_tile = (tile >= tile_base) & (tile < next_base)
```

## Result

Stored with the kernels against the baseline of § Applies when *(field, E1)*: 1.551–2.581 with sequences of 1024
tokens, 1.171–1.571 for one sequence of 2048 to 4096, 1.063–1.237 for one sequence of 5120 to 8192 on the mixed
grid, 1.272 and 1.293 for two sequences in 8192 tokens. Not timed: any pick against another at one size, the
kernel against the baseline with the gate left out of both, any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the seven kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] longest sequence / tokens (sequences): speedup (µs): 1024 / 1024 (1): 2.581 (29.9); 1024 / 2048 (2): 1.551 (54.2); 1024 / 3072 (3): 2.35 (45.3); 1024 / 4096 (4): 2.352 (51.0); 1024 / 5120 (5): 2.163 (59.6); 1024 / 6144 (6): 2.289 (67.0); 1024 / 7168 (7): 2.198 (74.7); 1024 / 8192 (8): 2.149 (80.7); 2048 / 2048 (1): 1.171 (94.7); 3072 / 3072 (1): 1.528 (108.0); 4096 / 4096 (1): 1.571 (144.0); 4096 / 8192 (2): 1.293 (257.0); 5120 / 5120 (1): 1.063 (269.0); 5120 / 8192 (2): 1.272 (372.0); 6144 / 6144 (1): 1.159 (325.0); 8192 / 8192 (1): 1.212 (454.0); the accuracy check stored with every size reads passed (causal MLA self-attention with the output gate, 12 heads, QK head dim 192, V head dim 128)
