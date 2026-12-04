---
title: "Causal width-4 convolution with SiLU over packed q|k|v rows (Kimi Delta Attention's short convolution as vLLM calls it): 3 × 1536 bf16 channels, fp32 taps, a paged 3-row state, 512–8192 tokens in 1–4 sequences — one FlyDSL launch of one-wave workgroups, 8 tokens × 512 channels each, the window in registers, a workgroup per sequence owning its slot"
kind: case
ops: [kda, causal_conv]
dtypes: [bf16, fp32]
regimes: ["tokens 512-8192 in 1-4 sequences"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.4
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over aiter's Triton tile kernel for the op as vLLM calls it, as stored with each kernel, one run per kernel", value: "2.07–2.245 at 512 tokens, 2.829–2.981 at 1024, 3.5–3.764 at 1536–2048, 3.161–4.667 at 2560–4096, 3.618–5.431 at 4608–8192; kernel time 7.48–33.1 µs", gpu: MI355X, workload: "3 × 1536 channels, 4 taps, 20 token counts from 512 to 8192 in 1–4 sequences: 72 sizes", date: "2026-12"}
---

# Causal width-4 convolution with SiLU over packed q|k|v rows (3 × 1536 bf16 channels, fp32 taps)

Kimi Delta Attention's short convolution: each token's packed q|k|v row through a causal 4-tap convolution per
channel and a SiLU, over many tokens as vLLM calls it. One FlyDSL source (delivered as two kernels, 57 and 15 sizes),
one launch a call, no atomic, fixed-order sums. Related: the recurrence that reads the outputs
[cases/kda_chunked_flydsl](kda_chunked_flydsl.md); this convolution fused with the recurrence over 2–8-token chains
[cases/kda_chain_verify_hip](kda_chain_verify_hip.md); a width-4 convolution fused into a Gluon layer kernel
[cases/gdn_chunked_gluon](gdn_chunked_gluon.md), [triton/gdn](../triton/gdn.md) §7, §12.

| File under `sources/kda_conv_bf16_proj1536_width4/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, causal 4-tap convolution with SiLU, 3 × 1536 bf16 channels, fp32 taps, a paged 3-row state: one launch of one-wave workgroups (8 tokens × 512 channels), a head workgroup a sequence; 512–8192 tokens, 1–4 sequences | 463 |

## Applies when

- **Op.** Sequence s owns rows `cu_seqlens[s]`..`cu_seqlens[s + 1]` of `x` and slot `state_indices[s]`. Per channel
  the window is the slot's 3 stored inputs, oldest first (zeros when `has_initial_state[s]` is false), then the
  sequence's inputs; output t = silu(Σⱼ `weight[c, j]` · window[t + j]) in fp32, rounded to bf16; the window's last 3
  entries go back to the slot. `q`, `k`, `v` are the three thirds; unnamed slots are untouched.
- **Operands.** `x` bf16 (tokens × 3 × 1536), rows any even distance apart (vLLM: columns of a wider projection);
  `weight` fp32 (4608 × 4), oldest tap first; `conv_state` bf16 (slots × 3 × 4608), each history row dense over the
  channels; `state_indices`, `cu_seqlens` int32, `has_initial_state` bool; `q`, `k`, `v` bf16 (tokens × 1536).
- **Baseline.** aiter's `causal_conv1d_split_qkv` Triton tile kernel as vLLM calls it (`block_m=8`), with vLLM's
  per-step chunk schedule built outside the timed call.
- **Accuracy.** Bitwise run to run; outputs within 2⁻⁹ abs + 2⁻⁶ rel of an fp32 reference, `conv_state` equal.
- **Toolchain.** FlyDSL 0.3.4+ and aiter 0.1.21+ (its `buffer_ops`). Without aiter, the FlyDSL wheel's own buffer
  access is `fx.rocdl.raw_ptr_buffer_load` / `raw_ptr_buffer_store` or `fx.rocdl.make_buffer_tensor`: the wheel ships
  no `buffer_ops` ([version notes](../flydsl/language/version_notes.md) § Spelling that differs by version).

## Counter-signals

- **512 tokens are the weakest: 2.07–2.245 at 7.48–7.66 µs** *(field, E1)*: 585–612 one-wave workgroups against
  9,225–9,252 at 8192 tokens (computed from the grid). None is under 1.05.
- **At 2–4 sequences a speedup is one draw of lengths.** At 7680 tokens the kernel stored 30.2–30.6 µs and 5.356,
  5.415, 4.811, 4.581 for 1–4 sequences; at 3584, 17.7–18.3 µs and 4.477, 4.228, 3.967, 3.464 *(field, E1)*: the
  spread is in the baseline's time.
- **The channel count is written in behind an assert that does not catch it:** `run` asserts `proj % 512 == 0`, but
  the kernel takes `part = py // 3`, right only at 1536 channels a part; at 1024 the third strip lies past the part
  (§ Code 1; read, not run). Port: replace `py // 3` by the strips of a part; a count not a multiple of 512 needs a
  masked last strip.
- **Strides are halved with no check** (offsets in 4-byte units): an odd stride is truncated silently.
- **Only ≤ 16 sequences has a stored time.** Above 16, `run` builds a variant with sequence-aligned chunks found by a
  24-step binary search (§ Code 6); 24 dependent loads precede a block's first row load except on the speculative
  path. `_search_small` is called by neither variant.
- **A body workgroup reads 11 rows for 8 outputs** (`x` read 1.375 times, estimated): a taller tile re-reads less and
  holds more registers. Not timed.
- **Host time:** the `@flyc.jit` launcher runs every call; a graph-replay ruler leaves it out
  ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)).
- **Not covered:** a bias, another activation, width ≠ 4, more than 3 state rows (vLLM's caller hands over the first
  3), fp32/fp16 inputs, bf16 taps. Not timed: < 512 or > 8192 tokens, > 4 sequences, cache-policy bits, a second GPU.

## Mechanism

**One launch, one wave a workgroup, no LDS, no barrier.** Grid (⌈tokens / 8⌉ + sequences) × 9, 64 threads (§ Code 1):
y picks one of 9 strips of 512 packed channels, a lane owns 8 contiguous bf16 channels, so every load and store is
16 bytes; x is a sequence's head block or a block of 8 tokens. Taps, 11 input rows and outputs live in registers.
Workgroups against CUs: `../gemm/grid_pricing.md` §1.

**Taps first, pre-scaled** (§ Code 2): eight 16-byte loads issued before anything depending on `cu_seqlens`, each tap
× −log₂e once, so the tap sum is already the exponent.

**Register window, SiLU by one `exp2` and one `rcp`** (§ Code 3): a multiply and three FMAs per token, oldest tap first,
then the oldest row dropped. With y = −a · log₂e, silu(a) = y · rcp(2^y · (−log₂e) − log₂e); for a ≪ 0 the result is
−0, no NaN ([attention/softmax](../attention/softmax.md) §1, §2).

**Up to 16 sequences** (§ Code 4, 5):
- **Body block b** (tokens 8b..8b + 7): 17 `cu_seqlens` loads and rows 8b − 3..8b + 7 issued back to back (indices
  clamped), so row loads do not wait for a lookup. A block with no sequence start within it or 2 tokens before, inside
  the call, takes a branch with 8 unconditional stores ([triton/gdn](../triton/gdn.md) §12); otherwise each token is
  stored under its own test against the 16 starts, skipping a sequence's first 3.
- **Head block s** computes the first min(3, length) tokens from the slot's rows (or zeros) and writes the slot back
  (window positions length..length + 2): one writer, which read the old rows first ([triton/gdn](../triton/gdn.md)
  §7). A zero-length sequence stores nothing.

**More than 16 sequences** (§ Code 6; not timed): block g belongs to the last s with s + `cu_seqlens[s]` // 8 ≤ g;
chunk 0 owns the slot; rows are loaded speculatively as if one sequence started at 0 and used if the search agrees.

**Porting** (read from the source; no port made). Token and sequence counts are kernel arguments (one binary per
variant); channels a part `proj // 2` and grid y 3 × `proj // 512`; strides arguments in 4-byte units. Written in:
taps 4 and state rows 3 (`W`, `SL`, the four-term chain, one 16-byte tap load a channel), 8 tokens a block and 8
channels a lane (`BT`, `LOG2_BT`, `VEC`, `STRIP`), 16 sequences a body block tests (`MAXS`), SiLU, dtypes. Another
width changes the tap load, head rows, extra rows, the first-3-token tests (`cus[i] >= tt - 2`) and the writeback
selects. A state with channels outermost (slots × channels × 3, as [cases/gdn_step_gluon](gdn_step_gluon.md) holds it)
is not what the 16-byte state loads read. More tokens a block: loads unroll over `BT + 3`, stores and masks over `BT`.

## Code

Port from `sources/kda_conv_bf16_proj1536_width4/kernel_1.py`. Offsets are in 4-byte units; `buffer_ops` is aiter's.

### 1. The grid, and which strip of channels a workgroup owns

`run` sizes `gy` from `proj`; the kernel's `py // 3` does not follow it.

```python
    assert proj % STRIP == 0
    gx = (n_tokens + BT - 1) // BT + n_seqs
    gy = 3 * (proj // STRIP)
```

```python
        part = py // 3
        sub = py - part * 3
```

### 2. The taps: eight 16-byte loads before anything else, scaled once

```python
        w_raw = []
        for i in fx.range_constexpr(8):
            w_raw.append(buffer_ops.buffer_load(w_r, c_glob_h * 8 + i * 4, vec_width=4, dtype=i32))
```

### 3. A token: four taps on the register window, SiLU by `exp2` and `rcp`

```python
            def _silu(y):
                ex = fx.Float32(rocdl.exp2(_f32t, fx.math.as_ir_value(y)))
                dn = fx.math.fma(ex, _cl, _cl)
                return y * fx.Float32(rocdl.rcp(_f32t, fx.math.as_ir_value(dn)))
```

```python
                        a = win[0][e] * wf[e * 4 + 0]
                        a = fx.math.fma(win[1][e], wf[e * 4 + 1], a)
                        a = fx.math.fma(win[2][e], wf[e * 4 + 2], a)
                        a = fx.math.fma(win[3][e], wf[e * 4 + 3], a)
```

### 4. A body block: rows loaded at entry, one branch without masks

```python
                clean = (nh == 0) & (t0 >= cu0) & ((t0 + BT) <= cun)
                obase = t0 * os0 + c_in_part_h
                if clean:
                    _tokens(wf, rows[0:SL], rows[SL:], BT, obase, None)
```

### 5. A head block: the slot's rows or zeros, then the writeback by its one owner

`wpos` is a position in the window [3 head rows | inputs]; the history is written only by its one reader.

```python
                    for i in fx.range_constexpr(SL):
                        wpos = seqlen + i
                        from_x = wpos >= SL
                        offx = from_x.select(xbase + (wpos - SL) * sx0, xbase)
                        xv = buffer_ops.buffer_load(x_r, offx, vec_width=4, dtype=i32)
                        hv = heads[0]
                        hv = _sel(wpos == 1, heads[1], hv)
                        hv = _sel(wpos == 2, heads[2], hv)
                        nv = _sel(from_x, xv, hv)
                        buffer_ops.buffer_store(nv, cs_r, cs_base + i * scs1)
```

### 6. More than 16 sequences: a block's sequence by binary search (built, not timed)

`_search_big`: `f(s) = s + cu[s] // 8` is the first block of sequence s.

```python
    for _ in fx.range_constexpr(BSEARCH_STEPS):
        mid = (lo + hi) >> 1
        cm = fx.Int32(buffer_ops.buffer_load(cu_r, mid, vec_width=1, dtype=i32))
        live = (hi - lo) > 1
        take = live & (((cm >> LOG2_BT) + mid) <= g)
```

## Result

Stored speedup (kernel µs), one run per kernel, ruler settings not stored *(field, E1)*; every size in E1.

| Tokens | 1 sequence | 2–4 sequences, range |
|---|---|---|
| 512 | 2.245 (7.48) | 2.07–2.093 |
| 1024 | 2.981 (9.36) | 2.829–2.878 |
| 2048 | 3.764 (13.0) | 3.637–3.678 |
| 2560 | 4.118 (14.4) | 3.161–3.977 |
| 4096 | 4.667 (19.5) | 4.243–4.629 |
| 4608 | 4.868 (20.6) | 3.618–4.749 |
| 8192 | 5.41 (32.1) | 5.385–5.431 |

With 1 sequence the speedup rises with the token count, 2.245 at 512 tokens to 5.43 at 7688; the kernel's time
goes from 7.48 to 32.1 µs over a 16-fold token count *(field, E1)*. The second kernel's 15 sizes run the same source.

Not timed: the > 16-sequence variant; any port; the unconditional branch against the masked one as arms; a kernel
fusing the convolution into the recurrence's first launch.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.4 or later and aiter 0.1.21 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] 3 × 1536 bf16 channels, 4 fp32 taps, 64 state slots, baseline aiter's Triton tile kernel for the op as vLLM calls it (`block_m=8`); tokens: speedup (kernel µs) at 1 / 2 / 3 / 4 sequences, – where not stored: 512: 2.245 (7.48) / 2.093 (7.52) / 2.07 (7.6) / 2.087 (7.66); 1024: 2.981 (9.36) / 2.87 (9.49) / 2.878 (9.51) / 2.829 (9.59); 1536: 3.638 (10.7) / 3.559 (10.6) / 3.5 (10.9) / 3.531 (10.9); 2048: 3.764 (13.0) / 3.678 (13.3) / 3.651 (13.4) / 3.637 (13.5); 2560: 4.118 (14.4) / 3.977 (14.9) / 3.161 (15.0) / 3.766 (15.3); 3072: 4.209 (16.5) / 4.183 (16.5) / 3.399 (16.8) / 3.703 (17.0); 3584: 4.477 (17.7) / 4.228 (18.1) / 3.967 (18.1) / 3.464 (18.3); 4096: 4.667 (19.5) / 4.629 (19.8) / 4.243 (19.6) / 4.608 (20.3); 4608: 4.868 (20.6) / 4.749 (21.0) / 4.344 (21.4) / 3.618 (21.8); 4632: 4.943 (21.0) / – / 4.853 (21.6) / 4.789 (22.0); 4712: 4.947 (21.4) / – / 4.775 (22.3) / 4.828 (22.0); 5120: 5.045 (22.0) / 4.837 (22.3) / 3.999 (23.1) / 3.906 (23.4); 5632: 5.098 (23.8) / 4.768 (23.9) / 4.895 (24.7) / 5.088 (24.6); 6144: 5.162 (25.5) / 5.163 (25.7) / 5.154 (26.5) / 5.104 (26.3); 6240: 5.332 (25.9) / – / – / –; 6656: 5.211 (27.3) / 5.199 (27.6) / 5.222 (27.8) / 5.22 (27.9); 7168: 5.293 (28.8) / 5.36 (28.8) / 5.334 (29.0) / 5.374 (29.0); 7680: 5.356 (30.2) / 5.415 (30.2) / 4.811 (30.4) / 4.581 (30.6); 7688: 5.43 (30.4) / – / – / –; 8192: 5.41 (32.1) / 5.429 (32.5) / 5.385 (32.9) / 5.431 (33.1); 72 stored sizes, none below 1.05; the accuracy check stored with every size reads passed (causal width-4 convolution with SiLU over packed q|k|v rows)
