---
title: "Kimi Delta Attention chain verify in HIP, 2–8 draft tokens a request, 12 heads, fp32 state, conv fused — one launch, no serial recurrence"
kind: case
ops: [kda]
dtypes: [bf16, fp32]
regimes: ["5 tokens a request, 6-20 requests", "8 tokens a request, 1-48 requests"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.4
hip: "7.0"
basis: "measured N=1 for the speedups, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's own HIP kernel for the op (`kda_verify_gfx950` of SGLang 0.5.24.dev809 in ring mode, one launch), one run", value: "1.128–1.393; kernel time 7.7–10.9 µs", gpu: MI355X, workload: "5 tokens a request, 12 heads, 6–20 requests (30–100 tokens), rings of 16 rows", date: "2026-12"}
  - {metric: "speedup over SGLang's convolution update and Triton verify kernel (two launches), one run", value: "3.289–3.526 at 1–5 requests over SGLang 0.5.23's, its path for the op; 1.651–2.956 at 6–48 over 1.0.0's, which on gfx950 tries its HIP kernel first; kernel time 8.08–35.1 µs", gpu: MI355X, workload: "8 tokens a request, 12 heads, 1–48 requests (8–384 tokens), rings of 16 rows", date: "2026-12"}
  - {metric: "speedup over the Triton launch of vLLM's `fused_recurrent_kda` for a speculative window whose states are written, the FlyDSL kernel, one run", value: "1.042–1.638 over 59 sizes; kernel time 5.52–90.5 µs", gpu: MI355X, workload: "12 heads, head dim 128, windows of 5 and 8 tokens, 1–120 sequences", date: "2026-12"}
---

# Kimi Delta Attention's chain verify in HIP (2–8 tokens a request, 12 heads, head dim 128)

Under speculative decoding SGLang verifies a short draft chain per request against the Kimi Delta Attention (KDA)
state of its slot: the chain runs through the convolution and the gated delta rule, the state stays as it is, and
the chain's raw values, keys, gates and betas go to a ring a later commit folds. Here: one HIP device kernel behind
two host entries (chains of 5 and of 8 tokens). Related: the recurrence over many tokens
[cases/kda_chunked_flydsl](kda_chunked_flydsl.md); the convolution alone
[cases/kda_conv_bf16_proj1536_width4](kda_conv_bf16_proj1536_width4.md); a one-token step on the VALU in Gluon
[cases/gdn_step_gluon](gdn_step_gluon.md); HIP build and timing: `../hip/SKILL.md`.

## Applies when

- **Op.** Request r verifies tokens rT … rT + T − 1 from slot s = `cache_indices[r]` (−1 is padding: nothing
  written, output zero). Convolution input: the slot's 3 stored rows then the request's tokens; channel c is SiLU of
  the 4-tap sum with `conv_weight[c]`, rounded to bf16; `conv_window[window_indices[r], t]` takes the last 3 inputs
  after token t. Per head q is L2-normalized (+1e-6) × `scale`, k L2-normalized; g = `lower_bound` ·
  sigmoid(exp(`a_log`) · (a + `dt_bias`)), or −exp(`a_log`) · softplus(a + `dt_bias`) without a bound; β =
  sigmoid(b). From S = `ssm_state[s, h]`, per token: S ← S · exp(g) along the key, S ← S + ((v − S k) β) kᵀ,
  output = S q. Ring rows 0 … T − 1 take each token's convolved value, convolved key before its norm, g and β. The
  state and `conv_state` are not written.
- **Operands.** `mixed_qkv` bf16 (tokens × 4608: q heads, k, v); `conv_weight` fp32 (4608 × 4); `conv_state` bf16
  (slots × 3 × 4608); `conv_window` bf16 (lines × T × 3 × 4608); `a` bf16 (tokens × 12 × 128); `b` bf16 (tokens ×
  12); `a_log` fp32 (12); `dt_bias` fp32 (12 × 128); `ssm_state` fp32 (slots × 12 × 128 × 128); rings `ring_v`,
  `ring_k` bf16, `ring_g` fp32 (slots × 12 × L × 128), `ring_beta` fp32; `output` bf16. In the 8-token entry `mixed_qkv`
  is (tokens × 36 × 128) and `b` (tokens × 12 × 1), rows any distance apart.
- **Baseline.** 5 tokens: SGLang 0.5.24.dev809's `kda_verify_gfx950` with `cache_ring`, one HIP launch that steps
  the T tokens serially on a state tile (S1). 8 tokens: `causal_conv1d_update`
  then the Triton verify kernel with the ring write, two launches: SGLang 0.5.23's path for the op in E2, SGLang 1.0.0's
  own two in E4, which it runs on gfx950 only where its `kda_verify_gfx950` declines (S2).
- **Accuracy.** `bitwise`. Against fp32: `output` 2⁻¹² absolute plus 2⁻¹⁰ + 2⁻⁷ relative, windows equal, `ring_v`
  and `ring_k` 2⁻¹⁶ absolute plus 2⁻⁶ relative, `ring_g` and `ring_beta` 2⁻¹⁶ absolute plus 2⁻¹⁶ relative. Measured sizes: lower-bounded gate (−5), `scale`
  128^−0.5, rings of 16 rows.
- **Toolchain.** HIP 7.0 or later; a torch extension (`TORCH_LIBRARY` op `run`, current stream). The `flydsl` field
  is the book's pin.

## Counter-signals

- **8 tokens, 22 and 44 requests: the time steps where the grid passes a round of 256 CUs** — 14.3 → 23.4 µs from
  20 to 22 requests, 26.0 → 34.9 from 40 to 44 *(field, E4)*: 240 → 264 and 480 → 528 workgroups (computed from
  § Code 1; `../gemm/grid_pricing.md` §1). Between steps the time rises 1.2 µs from 22 to 32 requests. To try (not
  built or timed): a workgroup that takes several (request, head) pairs.
- **The columns-a-lane switch is two literal request counts (5 and 10)**: 1 column a lane to 5 requests, 2 to 10, 4
  above — at 12 heads the largest batches whose grids (48 and 24 workgroups a request) stay inside 256. At another
  head count re-derive them. The time steps at both: 8.92 → 10.1 µs (5 → 6 requests) and 10.9 → 12.9 (10 → 12)
  with 8 tokens *(field, E2, E4)*, 8.35 → 9.55 µs (10 → 11) with 5 *(field, E1)*.
- **5 tokens against SGLang's own HIP kernel: 1.128–1.393, lowest at 6 requests** *(field, E1)*.
  The 8-token values are against two launches, one Triton: 3.289–3.526 at 1–5 requests over SGLang 0.5.23's *(field, E2)*,
  1.651–2.956 at 6–48 over 1.0.0's *(field, E4)*. Neither compares with the 5-token ones or with the other, and neither
  kernel was timed on the other's baseline.
- **The FlyDSL window kernel, 9–16 sequences of 5: 1.042–1.191** (13.4–19.1 µs; 5.52–9.75 at 1–8), lowest 1.042
  at 16 *(field, E3)*. The band threshold (8 → 32 rows at 22 sequences) was not raced at
  9–21 sequences: try it there first.
- **The 8-token entry may add a launch:** it copies the convolution input dense when rows are not 8 channels apart or not
  16-byte aligned (SGLang's projections are neither, says the comment); whether measured sizes took the copy is not
  recorded.
- **Loads before stores is part of the design:** every global load, the state's included, is issued before the
  first global store, and the state registers are pinned, because one counter also counts stores
  (`../gemm/schedule_and_locality.md` §4). A port that stores a ring row early puts the state load behind that
  store's acknowledgement (read, not timed).
- **Paths no measured size is known to take:** the softplus gate; the norm's second pass when squares overflow fp32;
  the log-domain gate when exp(`a_log`) is infinite; chains of 2–4, 6, 7 tokens (instantiated). **Not covered:** > 8
  tokens (static assert), a state update, a tree of drafts, head dim ≠ 128.

## Mechanism

**The chain without a recurrence.** With D_t the running product of exp(g) to token t, per value column c of the
incoming state h0: a_t = (D_t k_t) · h0[:, c], b_t = (D_t q_t) · h0[:, c]; once per (request, head) A_ts = Σ_k k_t
k_s Π_{s<r≤t} d_r (s < t), B_ts = Σ_k q_t k_s Π_{s<r≤t} d_r (s ≤ t). Then vn_t = (v_t − a_t − Σ_{s<t} A_ts vn_s) β_t,
a T × T triangular solve, and o_t = b_t + Σ_{s≤t} B_ts vn_s: the chunked form of
[cases/kda_chunked_flydsl](kda_chunked_flydsl.md) § Mechanism with the chain as the one chunk and no state written
back. The baseline "runs the T serial steps on a [K, BV] state tile" (S1); here the state is loaded once and
multiplied by 2T vectors.

**One launch; a workgroup is four waves on one (request, head) and 32, 64 or 128 value columns** (§ Code 1): grid
(4 / C) × requests × heads, C the columns a lane; T, C and the gate kind are template parameters.

- **Phase 1, all that does not need the state** (§ Code 2): 16 DPP rows of 16 lanes; row r convolves token r mod 8
  of q (r < 8) or k, 8 channels a lane, sums squares by DPP, stores the normalized head to LDS; the gate takes 32
  lanes a token; v is convolved for the block's own columns. Windows and ring rows are stored from the same
  registers.
- **Phase 1b** (§ Code 3): threads 0–127 form D_t k_t and D_t q_t; then each thread forms A and B entries of one key
  row, summed over 16 lanes by DPP, one partial per 16 rows added in a fixed order after the barrier.
- **Phase 2** (§ Code 4): lane (column group, j) holds key rows 32m + 4j + e of its C columns, 16 fp32 a column;
  per token and column 16 packed FMAs against 16-byte LDS reads of D_t k_t, D_t q_t, 8-lane DPP sums; every lane
  solves for its columns, lane j stores token j.
- **Barriers wait on LDS only** (`s_waitcnt lgkmcnt(0)` + `s_barrier`), where `__syncthreads()` would also wait for
  the ring and window stores. **Sums in a fixed order**: DPP butterflies, then a serial sum of 8 partials; no atomic.

**From the call, written in** (read from the sources; no port made or timed):

| | Both HIP entries |
|---|---|
| Requests | the grid; columns a lane (1, 2 or 4) by the literals 5 and 10 |
| Tokens a request | `conv_window`'s second dim, 2–8, a template argument by `switch` |
| Heads | `ssm_state`'s second dim, a kernel argument |
| Head dim | 128 (`kKdaK`, `kKdaV`), checked on every operand |
| Ring rows | kernel argument, at least T |
| Strides | token rows, state rows, windows, slots: kernel arguments; channel octets 16-byte aligned (checked) |
| Gate | template argument from whether `lower_bound` is given |
| Taps, history | 4 and 3, written in |

- **Another head count:** nothing in the kernel; re-derive the two request thresholds to stay inside a round.
- **Another chain length ≤ 8:** instantiated; the solve holds T² entries and T × C partials a lane; LDS 16,280 B at
  5 tokens and 26,912 B at 8 with 4 columns (estimated). **Longer chains:** start from the chunked kernel. **A state
  that must be written:** the FlyDSL window kernel, below.
- **Another head dim:** the gate mapping asserts 128 / 32 key rows a lane, even; the convolution's DPP row is 16
  lanes × 8 channels; phase 2's lane holds 16 of 128 rows.

**The FlyDSL window kernel, vLLM's form: the state is written, so the walk is serial.** A window is
the token after the accepted one, then the drafts; it starts from the accepted token's slot and writes every token's
state to its own slot (fp32, slots × 1536 × 128). q, k, v come convolved in a packed bf16 row; gate and beta raw; a
start slot ≤ 0 is padding. Baseline: the one Triton launch of vLLM's `fused_recurrent_kda`. Bitwise; `out` 1e-3 absolute
plus 1e-2 + 2⁻⁷ relative, cache 2e-4 absolute and relative. FlyDSL 0.3.4 or later; read from the source.
- A workgroup holds one band of a (sequence, head)'s 128 state rows in registers through the window, 8 lanes a row,
  16 keys a lane; read once, stepped token by token, stored to each token's slot.
- First, per token in parallel (one 8-lane group each): q, k norms, exp(g), β, k · q into LDS; one barrier; then the
  walk forms out = S_d q + u (k · q) and S_d + u k, u = β (v − S_d k).
- Band: 8 rows on one wave while that is at most 4,096 workgroups (21 sequences at 12 heads); from 22, 32 rows on two
  waves. From the call: the window (≤ 16 tokens), sequence count, row pitches; head count a build constant.

## Code

Entries 1–5 are from the 5-token entry and the same in the 8-token one.

### 1. The workgroup's share, and the columns a lane by request count

`hl_kda_verify_kernel` (constants, `static_assert`s on kC and kT ≤ 8); `launch`, grid `(4 / kC) * heads_total`;
the end of `run`:

```cpp
  const int64_t heads_total = batch * heads;
  const bool gate = lower_bound.has_value();
  if (batch <= 5) {
    launch_steps<1>(steps, gate, params, heads_total, stream);
  } else if (batch <= 10) {
    launch_steps<2>(steps, gate, params, heads_total, stream);
  } else {
    launch_steps<4>(steps, gate, params, heads_total, stream);
  }
```

Not this: the literals 5 and 10 at another head count (§ Counter-signals).

### 2. Loads before any store, the state pinned, barriers on LDS only

The state's load, the pin, the LDS-only barrier.

```cpp
  // pin the state registers: their loads complete before any store is issued (vmcnt counts stores)
#pragma unroll
  for (int cc = 0; cc < kC; ++cc)
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+v"(h[cc][i]));
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
```

Not this: `__syncthreads()` after global stores, or a load issued behind one
(`../gemm/schedule_and_locality.md` §4; `../hardware/gfx950/memory_and_sync.md` §1).

### 3. Decayed vectors, and the A and B entries by 16-lane partial sums

Phase 1b; the A and B entries (`ab`: kT (kT − 1) / 2 entries of A, then B).

```cpp
      for (int t = sx; t < kT; ++t) {
        if (t > sx) {
          prod *= d[t];
          ab[t * (t - 1) / 2 + sx] = kk[t] * kk[sx] * prod;
        }
        ab[kNA + t * (t + 1) / 2 + sx] = qq[t] * kk[sx] * prod;
      }
```

### 4. Products with the incoming state on packed fp32, and the solve

The packed FMAs, then the solve.

```cpp
        a2[t][cc] = __builtin_elementwise_fma(h0, kd0, a2[t][cc]);
        a2[t][cc] = __builtin_elementwise_fma(h1, kd1, a2[t][cc]);
      for (int sx = 0; sx < t; ++sx) u += ab[t * (t - 1) / 2 + sx] * vn[sx][cc];
      vn[t][cc] = (vv[cc] - u) * bt;
      for (int sx = 0; sx <= t; ++sx) o += ab[kNA + t * (t + 1) / 2 + sx] * vn[sx][cc];
```

Not this for a long chain: the solve is T² terms a column and lane; the chunked kernel keeps the triangular system
on the matrix cores ([cases/kda_chunked_flydsl](kda_chunked_flydsl.md) §3).

### 5. Sums inside a DPP row

`dpp_add` and `group_sum`: the total of every aligned group of 4, 8 or 16 lanes in each lane.

```cpp
  x = dpp_add<0xb1>(x);                               // quad_perm [1, 0, 3, 2]
  x = dpp_add<0x4e>(x);                               // quad_perm [2, 3, 0, 1]
  if constexpr (kLanes >= 8) x = dpp_add<0x141>(x);   // row_half_mirror
  if constexpr (kLanes >= 16) x = dpp_add<0x140>(x);  // row_mirror
```

DPP reductions in Gluon: [triton/gluon/wave_ops](../triton/gluon/wave_ops.md).

### 6. The 8-token entry: rows of wider projections, copied only when they are not 16-byte aligned

The head of the 8-token entry's `run`; the rest is the 5-token entry's.

```cpp
  const bool aligned = mixed_qkv_rows.stride(0) % 8 == 0 &&
                       reinterpret_cast<uintptr_t>(mixed_qkv_rows.data_ptr()) % 16 == 0;
  const at::Tensor qkv_rows = aligned ? mixed_qkv_rows : mixed_qkv_rows.contiguous();
```

## Result

One run per kernel (§ Evidence has every size). Workgroups computed at 12 heads.

| Kernel | Requests (columns a lane, workgroups) | Speedup | Kernel, µs |
|---|---|---|---|
| HIP, 5 tokens *(field, E1)* | 6–10 (2, 144–240) | 1.128–1.233 | 7.7–8.35 |
| | 11–16 (4, 132–192) | 1.249–1.267 | 9.55–10.3 |
| | 17–20 (4, 204–240) | 1.366–1.393 | 10.4–10.9 |
| HIP, 8 tokens, over SGLang 0.5.23's two launches *(field, E2)* | 1–5 (1, 48–240) | 3.289–3.526 | 8.08–8.92 |
| HIP, 8 tokens, over SGLang 1.0.0's two *(field, E4)* | 6–10 (2, 144–240) | 2.595–2.857 | 10.1–10.9 |
| | 12–16 (4, 144–192) | 2.43–2.466 | 12.9–13.6 |
| | 18, 20 (4, 216, 240) | 2.956, 2.9 | 14.0, 14.3 |
| | 22–40 (4, 264–480) | 1.798–2.164 | 23.4–26.0 |
| | 44, 48 (4, 528, 576) | 1.651, 1.665 | 34.9, 35.1 |
| FlyDSL window *(field, E3)* | windows of 5 / 8, 1–120 sequences | 1.042–1.638 | 5.52–90.5 |

The 8-token speedup moves where the kernel's time does not (2.43 at 16 and 2.956 at 18 requests, 13.6 and 14.0 µs;
1.823 at 32 and 2.164 at 40): that is the baseline's *(field, E4)*. E4 was read after the baseline's framework moved
to SGLang 1.0.0, on a tracer that signals only the timed kernels: 2.595–2.622 at 6–8 requests against E2's
2.893–2.967 at the same times, the baseline's and the timer's move. The values at 1–5 requests are E2's and hold over
SGLang 0.5.23 alone: E4's run read lower ones there at about the same kernel times, but they were not checked again and
are not given. Not timed: the 8-token kernel against SGLang 1.0.0's HIP kernel; either kernel on the other's baseline
or chain length; the serial recurrence against the solve in one kernel; any port; a second GPU, E4's 6–8 requests aside.

## Evidence

- E1 [2026-12, gfx950 (MI355X), HIP 7.0 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] 5 tokens a request, 12 heads, head dim 128, the lower-bounded gate (−5), `scale` 128^−0.5, 64 slots, 21 window lines, rings of 16 rows, baseline a copy of SGLang 0.5.24.dev809's HIP kernel for the op in ring mode (4 value columns a wave up to two requests, else 8), one launch; requests: speedup (kernel µs): 6: 1.128 (7.7); 7: 1.222 (7.84); 8: 1.23 (8.02); 9: 1.233 (8.2); 10: 1.232 (8.35); 11: 1.259 (9.55); 12: 1.266 (9.64); 13: 1.267 (9.77); 14: 1.266 (9.88); 15: 1.264 (10.0); 16: 1.249 (10.3); 17: 1.393 (10.4); 18: 1.393 (10.5); 19: 1.381 (10.6); 20: 1.366 (10.9); 15 sizes, each at least 5% faster; accuracy passed at every size (Kimi Delta Attention's chain verify with ring writes)
- E2 [2026-12, gfx950 (MI355X), HIP 7.0 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] 8 tokens a request, 12 heads, head dim 128, the lower-bounded gate (−5), `scale` 128^−0.5, 64 slots, 64 window lines, rings of 16 rows, the convolution input and beta as rows of wider projections, baseline SGLang 0.5.23's dense-chain path: `causal_conv1d_update` with its windows, then its Triton verify kernel with the ring write, two launches; requests: speedup (kernel µs): 1: 3.526 (8.08); 2: 3.471 (8.25); 3: 3.395 (8.48); 4: 3.349 (8.72); 5: 3.289 (8.92); 6: 2.967 (10.1); 7: 2.919 (10.3); 8: 2.893 (10.5); 10: 2.843 (10.8); 12: 2.449 (12.9); 14: 2.431 (13.2); 16: 2.396 (13.6); 18: 2.941 (14.0); 20: 2.884 (14.4); 22: 1.794 (23.5); 24: 1.788 (23.9); 26: 1.799 (23.9); 28: 1.824 (24.0); 30: 1.831 (24.3); 32: 1.831 (24.4); 40: 2.165 (26.0); 44: 1.642 (35.0); 48: 1.658 (35.1); 23 sizes, each at least 5% faster; accuracy passed at every size (Kimi Delta Attention's chain verify with ring writes, 8 tokens a request)
- S1 sgl-project/sglang@de0f491836:python/sglang/kernels/jit/csrc/attention/kda_verify_gfx950.cuh (read in the copy the 5-token baseline builds, whose device code is stated to be that file's) its header: "Phase 2 runs the T serial steps on a [K, BV] state tile", one wave per (V tile, request, head)
- S2 sgl-project/sglang@168f85b3a:python/sglang/srt/layers/attention/linear/kda_backend.py:1397 (v1.0.0) a dense chain verify tries `_hip_chain_verify_fn` first, on gfx950 with the Triton verify backend `kda_chain_verify_gfx950` (:546), and the other kernels only when it returns None
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.4 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] vLLM's speculative window with every token's state written, 12 heads, head dim 128, `scale` 128^−0.5, lower bound −5, baseline the Triton launch of vLLM's `fused_recurrent_kda`; 59 sizes, 1.042–1.638, 5.52–90.5 µs; windows of 5 tokens at 1–48, 64, 96 and 120 sequences: 1.399–1.451 (5.52–9.75 µs) at 1–8, 1.042–1.191 (13.4–19.1 µs) at 9–16, 1.164–1.22 (19.7–23.1 µs) at 17–21, 1.287–1.385 (20.4–25.9 µs) at 22–32, 1.218–1.273 (28.5–39.4 µs) at 33–48, 1.167 (51.0), 1.137 (72.8), 1.12 (90.5) at 64, 96, 120; windows of 8 tokens: 1.542 (6.84), 1.541 (8.07), 1.638 (8.97), 1.612 (9.38), 1.612 (11.1), 1.496 (12.3), 1.116 (20.7), 1.149 (21.7) at 1, 2, 3, 4, 6, 8, 12, 14 sequences; the lowest 1.042 (19.1) at 16 sequences of 5; accuracy passed at every size (KDA speculative window with state writes, FlyDSL)
- E4 [2026-12, gfx950 (MI355X), HIP version not recorded, N=1, the speedup over the baseline and the kernel time, one run per kernel, after the baseline's framework moved to SGLang 1.0.0; a kernel tracer that signals only the timed kernels, its other settings not recorded] E2's kernel and shapes; requests: speedup (kernel µs): 6: 2.603 (10.1); 7: 2.622 (10.3); 8: 2.595 (10.5); 10: 2.857 (10.9); 12: 2.466 (12.9); 14: 2.442 (13.2); 16: 2.43 (13.6); 18: 2.956 (14.0); 20: 2.9 (14.3); 22: 1.806 (23.4); 24: 1.798 (23.7); 26: 1.811 (23.9); 28: 1.827 (24.0); 30: 1.832 (24.3); 32: 1.823 (24.6); 40: 2.164 (26.0); 44: 1.651 (34.9); 48: 1.665 (35.1); confirmed on two GPUs (2026-12, MI355X, HIP of ROCm 7.15, the baseline on Triton 3.8.0) at 6–8 requests, within 4%; baseline E2's two launches from SGLang 1.0.0; the readings at 1–5 requests, not checked again, are left out
