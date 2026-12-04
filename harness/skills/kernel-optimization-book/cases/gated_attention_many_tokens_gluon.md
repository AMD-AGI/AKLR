---
title: "Qwen3.5 gated attention in Gluon with many query tokens per sequence: causal attention inside fresh sequences of 1024 to 5120 tokens, 8 query heads on 1 fp8 KV head of dim 256, output in bf16 or fp8 groups of 128 — three launches, no split and no merge: a one-wave prologue, K and V packed in the MFMA operands' register order, an attention program per 8 or 4 tokens that also gates and quantizes"
kind: case
ops: [attention, norm]
dtypes: [bf16, fp8, fp16, fp32]
regimes: ["many query tokens per sequence, causal, no cached prefix", "1-16 sequences of 1024 tokens", "one or two sequences of 2048-5120 tokens"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over the baseline's chain of calls, as stored with each kernel, one run per kernel", value: "1.112 (one sequence of 5120 tokens) to 1.927 (five of 1024)", gpu: MI355X, workload: "Qwen3.5, fp8 group-quantized output: 8 query heads on 1 fp8 KV head of dim 256, 1024–16384 tokens in sequences of equal length with no cached prefix", date: "2026-12"}
  - {metric: "speedup over the baseline's chain of calls, as stored with each kernel, one run per kernel", value: "1.088 to 1.817 at the same two sizes", gpu: MI355X, workload: "Qwen3.5, bf16 output: the same shape and sizes", date: "2026-12"}
---

# Qwen3.5 gated attention in Gluon with many query tokens per sequence (8 query heads on 1 fp8 KV head)

Qwen3.5's attention between `qkv_proj` and `o_proj` when every row of a sequence is a query: three launches (a
prologue, a packing launch, one attention launch that also gates and quantizes), no key range split, nothing
merged. One query token per sequence: [cases/gated_attention_gluon](gated_attention_gluon.md). A causal
many-token attention with a gate in its epilogue for another model:
[cases/mla_causal_output_gate_gluon](mla_causal_output_gate_gluon.md).

| File under `sources/gated_attention_many_tokens_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (3 files, entry `kernel.py`) | Gluon, fp8 output: prologue, K and V packed in MFMA operand order, one causal attention launch that gates and quantizes, two profiles by the longest sequence; for 1–4 sequences of 1024 tokens | 490 |
| `kernel_2/` (3 files, entry `kernel.py`) | the same `attention.py` and `prologue.py` with the bf16 output (`run` sends the fp8 values and scales to scratch); for one sequence of 5120 tokens, the one-wave profile | 491 |

## Applies when

- **Op.** As in [cases/gated_attention_gluon](gated_attention_gluon.md) § Applies when (Q and K RMS-normalized to
  bf16, interleaved mRoPE (11, 11, 10) on the first 64 channels, K and V written to e4m3 pool slots, the gate, for
  the fp8 output the quantization per 128 channels); here `cu_seqlens` cuts the rows into sequences with no cached
  prefix, and a row attends its own sequence's rows up to itself.
- **Operands.** `projected_qkv` bf16 (tokens × 4608), norm weights bf16 (256), positions int64 (3, tokens), cos/sin
  fp32, slots int64 (distinct), K and V pools e4m3 (slots × 1 × 256), `cu_seqlens` int32; out e4m3 (tokens × 8 ×
  256) with fp32 scales (tokens × 16), or bf16 (tokens × 2048).
- **Baseline.** SGLang's full-attention layer on aiter: fused QK norm with the gate split, Triton mRoPE, fused fp8
  KV write at unit scales, aiter's `flash_attn_varlen_fp8_pertensor_func` (causal, Q/K/V cast to e4m3),
  `fused_sigmoid_mul`, and for the fp8 output aiter's per-1 × 128 quantization.
- **Sizes.** By the longest sequence, stated by the caller: 1024 tokens with 1 to 16 sequences, 2048 with 1 or 2,
  3072, 4096 or 5120 with one; all sequences of a size at that length.
- **Accuracy.** `bitwise` (no atomic). Against fp32: fp8 values SQNR 15 dB, scales 12 dB, bf16 output 14 dB; the
  check stored with each of the 42 sizes reads passed. Triton 3.8 or later.

## Counter-signals

- **One sequence of 5120 / 4096 / 3072 / 2048 tokens: 1.112 / 1.144 / 1.206 / 1.278 (fp8 out), 1.088 / 1.119 /
  1.162 / 1.235 (bf16 out)** *(field, E1, E2)*, the lowest stored; none under 1.05. Above 1024 tokens a sequence
  the host takes the one-wave profile (entry 1), and a program of the last tokens walks the whole sequence's K and
  V. Neither profile was timed at the other's lengths; the switch at 1024 is a literal no size brackets.
- **4096 tokens as 4 × 1024 / 2 × 2048 / 1 × 4096: 72.7 / 112.0 / 175.0 µs (1.88 / 1.398 / 1.144)**, fp8 out
  *(field, E1)*: the keys a row attends grow with its sequence; the two profiles are different binaries, so the
  three do not isolate the profile.
- **The bf16-output kernel still quantizes** (and the fp8-output one still stores bf16 rows, both into scratch):
  the two stored 55.9–226.0 and 56.0–228.0 µs at the 21 sizes, within 4% of each other at each *(field, E1, E2)*.
  A kernel that skips the output its caller does not take was not timed.
- **8 query heads are written into the attention** (`q0 * 8`, `qr[:, None] // 8`, 16 groups a row); the prologue
  accepts 2560 (4 heads) but at 4 heads the attention would index wrongly; not run.
- **Only fresh sequences at unit KV scales.** The packing launch rounds the call's own bf16 K and V to e4m3 instead
  of gathering the pool; that equals the pool only when every attended key was written by this call at scale 1.
  `run` takes neither the source's pool-gather path nor its `prefix` term.
- **The score scale is a constexpr** (`SM_SCALE=softmax_scale`; stored sizes use 0.0625). **Not covered:** a
  longest sequence of 6144 or more, or under 1024; unequal lengths; more than two sequences above 1024 tokens; a
  cached prefix; Qwen3-Next.

## Mechanism

Per output, four kernels cover sequences of 1024 tokens (1–4, 5–8, 9–12, 13–16 sequences) and one each the longest
sequence of 2048, 3072, 4096 and 5120; all hold the same `attention.py` and `prologue.py`.

**Launch 1, prologue** (`_fused`, tokens × 12 one-wave programs): four key quarters of 64 channels, each storing
its quarter and the value's to the bf16 outputs and the pools (entry 6), and eight query heads, each copying its
gate. The RoPE partner comes from `gl.gather` on `columns ^ 32`.

**Launch 2, packing** (`_gather`, sequences × ⌈longest / 64⌉ × 4 programs). Rounds the prologue's K and V to e4m3
as the pool holds them, widens K to bf16 and V to fp16, and stores them in the MFMA B operands' register order, a
sequence starting on a 64-row boundary (entry 2).

**Launch 3, attention** (`_attention`, one program per sequence and query tile). Up to 1024 tokens a sequence a
tile is 8 tokens × 8 heads = 64 rows on MFMA [32, 32, 16], four waves, `waves_per_eu=2`, the `iterative-ilp`
scheduler; above, 4 tokens = 32 rows on [16, 16, 32], one wave (entry 1). Tiles are issued last first, so the
programs with the most keys take the lowest ids. Q is parked once in a swizzled LDS tile; K and V tiles of 64 keys
come straight from the packed buffers by `buffer_load` in the operand's layout, no LDS, no conversion (entry 4).
Whole key tiles run without a mask, the diagonal ones with the causal mask (entry 3). After the last key tile the
program divides, rounds to bf16, gates, stores the bf16 row, quantizes per 128 and stores values and scales
(entry 5).

**Porting** (read; no port made). Another head count: the literals 8 and 16 of the attention launch and its query
tile (tokens × heads) against the MFMA rows. A cached prefix: the pool path of the packing launch and the `prefix`
term. Taken from the call: sequence count and longest sequence (grids, profile), the score scale (constexpr), the
query heads from the QKV width. Written in: head dim 256, 64-key tiles, the per-profile tile and MFMA shape, the
switch at 1024, 448 and the group of 128, rotary dim 64, sections (11, 11, 10), unit KV scales.

## Code

Excerpts from `kernel_1/` (both folders' `attention.py` and `prologue.py` are the same text); `# ...` = lines left out.

### 1. The two profiles, picked on the host by the longest sequence (`kernel_1/attention.py`)

The host function's end, from line 216; the `else:` arm launches the same two kernels with `I=16`, `BM=32`,
`WM=WN=1`, `PTR_MODE=1`, `num_warps=1`, `waves_per_eu=0` and no scheduler attribute.

```python
    if max_query_length <= 1024:
        # ... _gather with BLOCK=16, I=32
        _attention[(sequences, triton.cdiv(max_query_length * 8, 64))](
            query, dense_k, dense_v, gate, gated, quantized, scales, kv_indptr, qo_indptr,
            k_scale, v_scale, SM_SCALE=softmax_scale, BM=64, BN=64, I=32,
            WM=2, WN=2, PTR_MODE=0, num_warps=4, num_stages=1, waves_per_eu=2,
            llvm_fn_attrs=[['amdgpu-sched-strategy', 'iterative-ilp']])
```

### 2. K and V rounded as the pool holds them and stored in the operand's register order (`kernel_1/attention.py`)

`_gather` (line 20), the branch `run` takes: a cast through `gl.float8e4nv` (line 34) is the pool's rounding; `ko`
places each lane's 8 values contiguous for the attention launch's operand layout (from line 47).

```python
        base = (start // 64 + seq) * 64 * 256
        IK: gl.constexpr = 512 // I
        kl: gl.constexpr = gl.BlockedLayout([1, 8], [I, 64 // I], [1, 4], [1, 0])
        ko = (base + kr[:, None] // I * (I * 256) + kd[None, :] // IK * 512
              + kd[None, :] % IK // 8 * (I * 8) + kr[:, None] % I * 8 + kd[None, :] % 8)
```

### 3. The keys of a query tile: whole tiles with no mask, then the diagonal with one (`kernel_1/attention.py`)

`_attention` (line 90; the loop from line 149): a static two-phase loop runs the tiles below `full_end` with no
mask and the rest with the causal mask, so the mask is compiled into the second copy only. Unequal work per query
tile under a causal mask: `../attention/grid_dispatch.md` §4, §5.

```python
        full_end = gl.minimum(klen, prefix + tile * BM // 8 + 1) // BN * BN
        for phase in gl.static_range(2):
            lo = 0 if phase == 0 else full_end
            hi = full_end if phase == 0 else end
            for start in range(lo, hi, BN):
                # ...
                if phase != 0:
                    score = gl.where(valid, score, -float('inf'))
```

### 4. An operand loaded straight from the packed buffer (`kernel_1/attention.py`)

Inside the loop of entry 3 (from line 154): `assert_trivial=True` fails the compile if the conversion would move
data. Layouts built from bases: [triton/gluon/layouts](../triton/gluon/layouts.md) §2.

```python
                else:
                    key = gl.amd.cdna4.buffer_load(K, gl.max_contiguous(
                        gl.multiple_of(base + start * 256 + ko, (8, 1)), (8, 1)))
                key = gl.convert_layout(key, dot_b, assert_trivial=True)
                q_frag = q_shared.load(dot_a)
                score = gl.amd.cdna4.mfma(q_frag, key, gl.full((BM, BN), 0.0, gl.float32, mma))
```

### 5. The gate and the quantization at the end of the attention program (`kernel_1/attention.py`)

`_store_gate_quant` (line 64): the tile is reshaped to `[2 · BM, 128]` so each group's amax reduces inside a wave;
sigmoid in fp32, product rounded to bf16; the scale is amax floored at 1e-10 times `1.0 / 448.0` where the reference
divides by 448. Rounding points: [triton/numerics](../triton/numerics.md) §2.

```python
    gated = (attention * (1.0 / (1.0 + gl.exp2((-gate) * 1.4426950408889634)))).to(gl.bfloat16)
    # ... the bf16 store
    values = gated.to(gl.float32)
    scale = gl.maximum(gl.max(gl.abs(values), 1), 1.0e-10) * (1.0 / 448.0)
    quantized = gl.clamp(gl.div_rn(values, scale[:, None]), -448.0, 448.0)
```

### 6. A key quarter: the whole row for the RMS, 64 channels to write, the value's quarter alongside (`kernel_1/prologue.py`)

`_head` (line 41; from line 66): each quarter repeats the RMS sum over the whole row, then keeps its 64 inputs.

```python
    source = gl.load(Packed + packed_base + all_columns).to(gl.float32)
    # ...
    variance = gl.sum(source * source, axis=0) / 256.0
    if IS_KEY:
        source = gl.gather(source, columns, axis=0)
    normalized = (source * gl.rsqrt(variance + eps) * (1.0 + weight)).to(gl.bfloat16)
```

## Result

Stored speedups (baseline time over the kernel's; per size in E1, E2) *(field, E1, E2)*: fp8 output 1.112 (one
sequence of 5120 tokens) to 1.927 (five of 1024), bf16 output 1.088 to 1.817 at the same two sizes. Four-wave
profile, fp8 output: 56.0 µs at one sequence of 1024 to 228.0 µs at 16; the speedup rises to five sequences and is
1.495–1.54 from 13. Not timed: either profile at the other's lengths; the pool path; any port; a second run.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 8 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] Qwen3.5 gated attention with every row of a fresh sequence a query, fp8 group-quantized output, QKV dim 4608, pools of tokens + 64 slots, score scale 0.0625; sequences of 1024 tokens, sequences: speedup (µs): 1: 1.613 (56.0); 2: 1.711 (61.1); 3: 1.805 (66.9); 4: 1.88 (72.7); 5: 1.927 (78.2); 6: 1.798 (92.1); 7: 1.744 (105.0); 8: 1.74 (115.0); 9: 1.631 (132.0); 10: 1.593 (147.0); 11: 1.571 (160.0); 12: 1.636 (165.0); 13: 1.514 (189.0); 14: 1.495 (201.0); 15: 1.498 (218.0); 16: 1.54 (228.0); sequences of 2048 tokens: 1: 1.278 (97.1); 2: 1.398 (112.0); one sequence of 3072 tokens 1.206 (135.0), of 4096 tokens 1.144 (175.0), of 5120 tokens 1.112 (214.0); the accuracy check stored with each of the 21 sizes reads passed
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 8 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] the same op with the bf16 output; sequences of 1024 tokens, sequences: speedup (µs): 1: 1.532 (55.9); 2: 1.62 (61.2); 3: 1.726 (67.0); 4: 1.784 (74.0); 5: 1.817 (80.8); 6: 1.717 (94.7); 7: 1.623 (109.0); 8: 1.648 (116.0); 9: 1.548 (132.0); 10: 1.525 (144.0); 11: 1.494 (160.0); 12: 1.53 (168.0); 13: 1.461 (186.0); 14: 1.412 (202.0); 15: 1.416 (217.0); 16: 1.481 (226.0); sequences of 2048 tokens: 1: 1.235 (97.8); 2: 1.358 (112.0); one sequence of 3072 tokens 1.162 (136.0), of 4096 tokens 1.119 (175.0), of 5120 tokens 1.088 (215.0); the accuracy check stored with each of the 21 sizes reads passed
