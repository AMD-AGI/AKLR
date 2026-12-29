---
title: "Attention — correctness gates: spike inputs, paths the gate must reach, shared LSE, seeds and mask conventions"
kind: method
lever: attn_correctness
ops: [attention]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, dQ dK dV, causal, sliding-window, rectangular]
flydsl: 0.3.2
---

# Correctness for an attention kernel

> The general GEMM rules (gates that reach the changed path, calling twice, races found by bitwise repetition,
> barriers, inline-asm hazards) are in `../gemm/correctness.md`. Debugging a kernel already known to be wrong starts
> in `../flydsl/debug-flydsl-kernel.md` (its §1 covers `-inf − -inf` and divide-by-zero NaNs).

## Route here when
- You change the softmax shift, the LSE, a scale, an accumulator seed, a mask, a barrier or an anchor.
- A gate passes and you have not shown it runs the path you changed, at the dynamic range that breaks it.
- One output is wrong and the others are right, or a metric reads exactly 1.000.

## 1. What a gate measures
For each output (O, LSE, dQ, dK, dV) against an fp32 reference:
- **SNR**, for structural errors. Take the threshold from a known-correct kernel on the same inputs, not a fixed
  50 dB: correct bf16 kernels read ~50–54 dB on Gaussian inputs but a correct dQ read 42–46 dB with the spiked keys
  of §2; a mask missing one edge key reads ~15 dB at W=32 but ~41 dB at W=2048 *(field, E19)*.
- **Norm ratio `|got| / |ref|`**, for "finite but biased", which SNR and finiteness miss: dV fell to 0.94 at D=64
  (0.95 at D=128) at spike 96 with no non-finite value *(field, E3)*.
- **Non-finite count** on every output, LSE included.
- **Bitwise determinism**: two runs, `torch.equal`. When a synchronisation change breaks a kernel outright, SNR and
  determinism fail together *(field, E8, E20)*; the bitwise check earns its place on rare races that leave SNR
  clean (`../gemm/correctness.md` §3).
- Score each query row on its own as well: a race can put one query row of each request far below the others while the
  whole-output dB bound still passes.
- Hold each output's dB to the bound separately and fail a NaN: `min(k_db, nan)` returns `k_db`, so a NaN in `v` alone
  passes.
- Fail a value that is non-finite where the reference's is finite, or the reverse, before any sensitivity or noise
  allowance: a non-finite sensitivity allows nothing.
- Cap a sensitivity allowance at an error about 2 dB below the reference's norm, so that an all-zero output (0 dB) still
  fails however chaotic the draw.
- Compare the state slots no token writes word for word and keep the tolerance for the written ones; the reference
  returns which slots the step writes.
- Mark a slot as written only when the step completes it (the last token of a compressed group), or an untouched cache
  row may change within tolerance.
- Score by the **worst** cell, not the mean; check dQ, dK and dV separately.

## 2. Inputs that reach the numerics
- **Independent Gaussian inputs barely exercise the softmax range.** Build spike inputs: a few keys with large
  logits, away from the first KV tile, at several spike levels.
- **Push the spike to failure, not to "enough":** a gate that stopped at spike 24 reported clean on a kernel that
  overflowed beyond it *(field, E4)*.
- **Prove the gate on known-bad code** and the probe on known-good code (a reading the unmodified
  baseline reproduces belongs to the probe).

## 3. The gate must reach the path under test
- **Defaults choose paths per head_dim, causality and window**: a D=128 pass says nothing of the D=64 path. List,
  per gated cell, which path ran (`measurement.md` §8).
- **Every configuration sweep carries the SNR gate:** several `block_kv` values computed dQ silently wrong
  (8–14 dB), one reading 854 TF/s, on target, because it skipped work *(field, E7)*.
- **Synchronisation, anchor and fence changes need a grid of configurations, with determinism:** two
  faster-but-wrong variants failed only at `q_split=4, BLOCK_KV=128` and at `BLOCK_KV=64` *(field, E8)*. Cover the
  split and tile values the dispatcher can pick.
- **Each path that applies a window needs its own test.**
- Call at least twice and compare from the second call (`../gemm/correctness.md` §2).
- Compare every tensor the op writes (query, index query, cache pages), not `topk_idx` alone: unwritten pages
  otherwise pass validation.

## 4. Poison workspaces
A `torch.empty` workspace read before it is written passes unit tests and fails full runs. Fill workspaces with NaN
in the gate: at W=32 against `BLOCK_Q=64` a reduction read half-written bands, reproduced exactly by poisoning
*(field, E10)*.

## 5. The O kernel and the gradient kernels share state
- **Gate end to end.** An edit to the LSE's layout or meaning keeps the forward's SNR perfect and breaks the
  backward silently. Drive the backward with the optimised forward's own outputs:
  ```python
  o, lse = forward(q, k, v)                   # the side being optimised
  dq, dk, dv = backward(do, q, k, v, o, lse)  # its own o and lse
  ```
  Forward 51.7 dB, end-to-end gradients 48.8–49.3 dB: a 45 dB gate leaves normal variation alone *(field, E11)*.
- **Recompute P in the backward from the same rounded operand as the forward.** Rounding `q·(sm·log2e)` forward
  and `k·(sm·log2e)` backward biases P systematically (`E[2^δ] > 1`), growing with concentration: dV about +6% at
  spike 96, read with the P clamp removed *(field, E12)*. An fp32 backward scale still left D=64 4% off; mirroring the forward's rounding gave dV
  1.000 *(field, E13)*.
- **Keep one owner for each convention:** publish the scale from the builder and have every consumer read it. A
  gradient off by a constant factor names the wrong constant: log2e (1.443), ln 2 (0.693), 1/√D, or 1/(sm·log2e)
  (7.84 at D=128).
- The LSE pre-scaling format must match the exp mode on both sides (`softmax.md`).

## 6. Accumulator seeds
When the softmax scale c is applied to the score accumulator rather than folded into Q, everything seeded into it
must already be divided by c.
- Enumerate every source of the accumulator's initial value and audit the set closed: a missed second source broke
  only D=64 at high spike (dq ratio 0.036) *(field, E14)*. Find such a bug by intersecting trigger conditions.
- **Dividing a masked-row floor by c overflows fp32** (−3.0e38 / 0.1275 = −2.35e39) where a whole tile is masked
  for a row; the LSE breaks *(field, E15)*. Seed zero and fold the reference into the scaling FMA
  (`fma(acc, c, −ref)`); gate LSE, not only O.

## 7. Locating layout errors
- **Use position-encoded inputs:** row sums of P equal to 1 or matching value multisets survive a wrong
  element-to-row map.
- **Ramp-in-GEMM:** make one operand encode position (`K[kv, 0] = kv`, `Q[:, 0] = 1`, so S = kv) and read the map
  back; a q-ramp checks the other axis. Values constant along the contraction axis and varying along M separate a
  wrong value, a wrong M map and an unwritten byte.

## 8. Reading a difference
- **Compute `max|d|` with `torch.where(valid, d, 0)`, never `d * mask`:** unwritten causal tails hold `-inf`,
  `-inf * 0` is NaN, and `max(0.0, nan)` returns 0.0, so the table looks bit-identical.
- **A metric at exactly 1.000 can be two errors cancelling:** a clamp turned a +6% dV bias into −6% *(field, E12)*.
  Confirm against an independent reference, or switch each known error source off.
- **A "no-op" whose removal changes the result is doing something.**

## 9. Mask conventions
- **`window_size = (W, 0)` keeps W+1 keys**, `kv ∈ [q + off − W, q + off]`, diagonal included (S1). Check the
  reference's convention before blaming the kernel.
- **SDPA's `is_causal` is top-left aligned:** give rectangular and windowed references an explicit bottom-right
  mask.
- In PyTorch 2.11 on ROCm, a masked SDPA reference with `enable_gqa=True` falls back to the math backend and keeps
  an fp32 `[B, Hq, Sq, Skv]` for its backward (17.4 GB peak at Hq=64, S=4096) *(field, E21)*: put the reference
  forward and backward inside the same out-of-memory guard.

## 10. Finite inputs that come out NaN, inf or zero
- A zero GEMM result times an overflowed `exp(a_log)` is inf · 0: scale a zero `a + dt_bias` to 0 before the sigmoid,
  and put a large `a_log` with zero inputs in the gate.
- Take q·k from q and k as normalized: the shortcut `qk * (rq * rk)` is inf · 0 once the norms overflow and `rq = rk =
  0`, where the normalized vectors give 0.
- Check such a stage alone in fp32: once a squared norm overflows, the raw dot is inf and the product NaN, on inputs
  that validation's finite draws do not reach.
- A state MFMA over unnormalized keys, `S0 (D_t k_t)`, can overflow where the normalized recurrence stays finite: scale
  every q and k row by an exact power of two that brings its norm below 1, and eps with it.
- With q and k normalized, β in (0, 1) and decay at most 1, each row of the state grows by at most max|v| a token, so a
  state entry near fp32's limit needs a v that has already diverged; unnormalized keys void that bound.
- Divide each rank's weight by the sum before it scales its partial: the merge is then a convex combination of the
  partials, where accumulating `x * weight` first overflows on large partials with equal LSEs.
- Sum the squares of the mixed row directly: a squared norm taken from the sources' Gram loses the residual of a mix
  that nearly cancels sources of large norm, and can read 0.
- A precomputed `softmax_scale · q_descale · k_descale` can overflow although the reference's logits are finite, and Q =
  K = 0 then gives NaN: bound the scalars in the contract, or test the largest it accepts with zero operands.
- Converting `sm_scale` to log2 units multiplies it by log2(e), so a scale near fp32's maximum becomes infinite: bound
  `sm_scale` so that its product with log2(e) stays finite.
- A −1e20 floor for the running maximum is safe while |logit| stays far below it: bound the logit from the largest key
  code, the value scale and `sm_scale`, and gate a row whose only live logit is very negative.
- `exp(g)` of a log decay cannot overflow where the layer writes `g = −exp(A_log) · softplus(a + dt_bias)`, which is at
  most 0; an op that accepts a positive `g` needs its own bound.
- Normalized partials stored in fp16 flush an output below about 3e-8 to zero; bf16, the same two bytes, keeps its
  magnitude at the price of mantissa.
- Rounding softmax weights to fp16 before the value reduction erases cancellation residuals: harmless under a
  whole-output dB bound unless every output is such a residual, which no kernel that rounds its weights can pass.
- Folding the value scale into P in fp16 adds no rounding only while every scale is a power of two fp16 holds exactly:
  read the formula the cache writer stores scales by.
- Such a fold also needs P × scale ≤ 2^15, inside fp16's range.
- State these premises in the contract, with the row count at which 32-bit offsets of q and out still fit, so the
  dispatcher sends other calls back; a clamp of the scale in the kernel returns a wrong finite value.
- Keep softmax maxima unscaled and apply the scale to centered differences, `exp2((s − m) · scale)`, in the split
  merge too: scaling the raw maximum overflows on finite inputs. Gate: Q = K = V = 1 at `sm_scale` 2^120 must return
  1.
- Taking the maximum of raw scores and scaling it afterwards needs a positive scale: masked scores are −inf, and −inf
  · c is +inf for c < 0 and NaN for c = 0.
- A reference that subtracts the raw maximum in float32 can overflow before a small scale makes the score difference
  finite: take the distance and the scaling in float64, then cast back.
- An unnormalized P·V accumulator can overflow before the division although the mean is finite: fold a power of two
  that covers the top-k count into P and the denominator alike. Gate: Q = K = 0, V = 2^126.
- A raw fp8 partial can overflow before the KV scale makes the result representable (q 2^120, latent 128, scale
  2^-14): scale the keys first, so a logit overflows only where the reference's does.
- Splitting a bf16 query into two fp8 terms drops small components beside a large one (q = [128, 2^-17]): keep q in
  bf16. At any positive KV scale no q component may be lost and no logit may overflow where the reference's does not.
- Storing P as fp16 before the KV scale loses valid contributions when the scales differ widely (logits 0 and −16.75,
  scales 2^-14 and 2^7). A value scale of 2^-30 converted to fp16 is zero: keep P in float32, multiply it there by
  each key's value scale, and feed the bf16 MFMA two bf16 terms.
- The unscaled fp32 RMS reduction of finite bf16 inputs overflows from |x| = 2^64, and its reciprocal root then writes
  zeros. Where a row's sum of squares overflows float32, recompute that RMS from the row scaled down by a power of
  two, eps by its square. Test the mix's own sum of squares for overflow too, not only the bank rows'. Rows that do
  not overflow keep the unchanged path.
  - Gate with prefix and all valid bank rows equal to 2^64, zero addend and score weights and unit norm weight: the
    output is ones, or zeros on overflow. Add rows at 2^57 to 2^100 and at bf16's maximum, huge rows beside normal
    ones, and tiny rows. A kernel that overflows returns 0 instead of the reference's 1 at prefix = bank = 2^70 too:
    use power-of-two-scaled row and mix reductions before squaring.
- `gl.rsqrt` flushes a denormal eps to zero, so zero hidden states under eps 2^-149 give NaN. Taking it of max(mean
  square + eps, the least normal fp32) makes a zero row zeros and changes no row whose mean square + eps is normal. It
  is wrong for a nonzero row below that: unit weights, a row of 2^-70 and eps 2^-149 give 2^-7, not 0.999. Scale such a
  row up by a power of two, eps by its square, before the mean, or state a normal eps as the premise.
- Rounding a finite projection to bf16 before its norm can overflow: keep that rounding where the framework's own path
  has it, and take it out of the kernel where only the kernel does.

## 11. Padding rows, empty batches and pitches
- Check a row's padding index before any load its other fields index: with a state index of −1 the replay cursor is −1
  too, and `write_pos[replay]` reads before the buffer.
- SGLang's graph padding rows all carry KV slot 0, so several of them write its bytes at once: write nothing for slot 0,
  and gate with two padding rows on it.
- With `n_seqs = 0` the one-element `query_start_loc` still reaches a load of the second boundary, `qsl[s0 + 1]`: guard
  the load, not only the use of its value.
- A ring indexed by request-slot id needs rows for every addressable slot, not for the batch: one request in the last
  slot otherwise reads past it.
- An odd bf16 row pitch truncated by `// 2` reads the neighbouring half-word with no error: state an even pitch as a
  premise and assert it in `run`.
- Vector loads need every row to start on a 16-byte boundary, stride and base alike: copy other rows dense first, and
  gate with rows one element off the multiple.
- Reading slot positions past a row's count is harmless when each is replaced by a valid slot before any address is
  formed and its logit masked to a large negative value; a bound on the allocation alone does neither.
- State as a premise that a request's row of the block table holds a block for every local token below its `seq_lens`:
  a gather over those positions reads past a narrower table.
- A bool tensor read as an i32 at `b // 4` reads past its last byte unless the row count is a multiple of 4: load the
  row's own byte.
- Patching the last tile with keys written in the same launch leaves the earlier tiles stale: it is right only where
  the row's own block is pinned (`local_blocks` at least 1) and never scored.
- A merge that loads chunk records before checking the row's length reads records no phase wrote for shorter rows:
  zero them in the pre-pass of the same call.
- A winner loop of `TOPK // threads` trips is empty once the threads outnumber the top-k: divide rounding up, and
  guard the reads past the winner count.

## Related
`../gemm/correctness.md` · `../flydsl/debug-flydsl-kernel.md` · `softmax.md` ·
`gradients.md` · `measurement.md` · `schedule_sync.md`

## Evidence

`FlyDSL ?`: the run did not print its FlyDSL version.

- E3 [2026-09, gfx950, FlyDSL ?, N=?, gradient norm ratios against an fp32 reference at key spikes 1/24/48/96] dv 0.9412 at D=64 and 0.9515 at D=128 at spike 96 (0.9860 / 0.9889 at spike 24), with no non-finite value in any output (FlyDSL online-softmax forward with its backward, D=64 and D=128)
- E4 [2026-09, gfx950, FlyDSL ?, N=?, the tuning run's own gradient gate stopped at spike 24] a forward whose gate was green at spike 24 detected an outrun reference from the row sum, which reports only after P has overflowed; unrolling that detection 4 → 1 moved the failure point by zero (FlyDSL attention forward, D=128 and D=64)
- E7 [2026-07, gfx950, FlyDSL ?, N=?, conv TF/s sweep over the dq kernel's block_kv, then an SNR probe] block_kv 80/112/128/160 compute dQ silently wrong (8–14 dB); during the sweep block_kv 80 read 854 conv TF/s, on target (hd64 attention dq kernel, B=1 square causal)
- E8 [2026-07, gfx950, FlyDSL ?, N=2, kernel-scoped interleaved A/B, median of 9, two rounds; SNR and bitwise-determinism grid over Sq, seed and block_kv] coarser hazard anchors: dK/dV kernel 7.3061 → 7.1463 ms (−2.53%) with dk/dv 16.89/17.85 dB and det=False at Sq 4096 and 8192 (q_split=4, BLOCK_KV=128); a min3 group 7.2472 → 7.2245 ms (−0.31%) with dk/dv 19.7 dB and det=False at BLOCK_KV=64 (hd64 attention backward, B=1 square causal, Sq to 16384)
- E10 [2026-08, gfx950, FlyDSL ?, N=?, the attention test suite, then a NaN-poisoned dQ workspace] at window_left=32, narrower than BLOCK_Q=64, a fused backward returned NaN dQ in a suite run and passed standalone; poisoning the workspace reproduced it: NaN in exactly the rows with row % 64 >= 32, at window 32 and at no other width (a fused attention backward, dQ path)
- E11 [2026-08, gfx950, FlyDSL ?, N=?, the tuning run bench's two 45 dB gates against fp32 references, run every round] the deployed forward read snr_fwd 51.7 dB; its own O and LSE driven through the backward gave dq/dK/dV 49.3 / 48.8 / 49.0 dB (gpt-oss D=64 attention forward, 4/64/8/8192/64)
- E12 [2026-09, gfx950, FlyDSL ?, N=?, dv norm ratio against an fp32 reference at key spike 96] a backward that pre-scales K while the forward pre-scales Q: 0.937 (D=128) / 0.924 (D=64) with the P clamp; the clamp turned the +6% bias into −6%, and removing it moved dV by 13% (FlyDSL attention backward)
- E13 [2026-09, gfx950, FlyDSL ?, N=?, gradient norm ratios against an fp32 autograd reference at key spikes 1/24/96/192] the backward mirroring the forward's Q pre-scaling: dV 1.000 at every spike at D=128 and D=64; the commit adds that scaling the fp32 accumulator exactly instead "still leaves D=64 4% off" (FlyDSL attention backward; Primus-Turbo 86be8d0a)
- E14 [2026-09, gfx950, FlyDSL ?, N=?, gradient norm ratios against an fp32 autograd reference at key spikes 1/8/32/96, D=64 and D=128] with the softmax scale on the score accumulator and a rebase seed not pre-divided: dq 0.03612 at D=64 spike 96, normal at D=128 and at low spikes (FlyDSL attention forward and backward)
- E15 [2026-09, gfx950, FlyDSL ?, N=?, ?] with the reference pre-divided by c, a fully-masked prologue tile under a left window reached the −3.0e38 floor through the division, overflowed fp32 and left the LSE non-finite (FlyDSL attention forward)
- E19 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, aiter dbd8bf5, FlyDSL 0.3.2, N=2 seeds per cell, SNR against an fp32 reference] correct bf16 kernels, independent Gaussian inputs: O, dQ, dK, dV 50.5–54.0 dB; 64 keys scaled by 8 or 24: dQ 42.5–46.0 dB; one missing edge key (W keys against the W+1-key reference): W=32 14.5–15.0, W=2048 40.9–42.0 dB (SDPA, aiter fmha, FlyDSL forward; D=64 and 128, S=1024 and 4096)
- E20 [2026-11, gfx950 (MI355X), HIP 7.15, N=100 runs per cell as 50 pairs, SNR fails below 45 dB] an LDS-tiled bf16 MFMA GEMM with LDS barriers replaced by a scheduling barrier, six variants on three shapes: 15 of 18 cells broke the result, each failing determinism and SNR together, none determinism alone
- E21 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0 with AOTriton, N=1 per configuration, backend from the profiler's aten ops] SDPA with an explicit bool mask, Hq=64, Hkv=8, `enable_gqa=True`: math backend, an fp32 [1, 64, Sq, Skv] saved for the backward, at Sq=Skv=4096 4.50 GB retained after the forward and a 17.4 GB backward peak; Hq=Hkv=8: efficient backend (B=1, D=64)
- S1 Primus-Turbo@8eaab045:primus_turbo/flydsl/attention/flash_attn_bwd.py:930 the backward keeps `kv >= q+off-W` (W+1 keys), matching the forward; the commit moved four backward mask sites from W to W+1 keys
