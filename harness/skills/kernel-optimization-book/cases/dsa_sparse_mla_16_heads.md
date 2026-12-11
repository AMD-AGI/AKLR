---
title: "Sparse MLA of sglang's DSA backend with one query token per sequence, 16 heads (GLM-5.2 at TP4), fp8 q and 576-byte KV rows, top-2048, at the token counts sglang pads TP4 batches to — the 8-head kernel at 16 heads; 16, 8, 2 or 1 splits per token, each split merging its own slice of the output after a bounded wait"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["tokens 1-8", "tokens 12-32", "tokens 40-128", "tokens 136-256"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over sglang's triton_sparse_mla_decode_splitk, one-sided lower bound of the per-round time ratio, per size", value: "1.291–1.768 at all 36 sizes", gpu: "MI355X", workload: "16 heads, fp8 q (tokens, 16, 576) and KV pool (slots, 576), top-2048, bf16 output (tokens, 16, 512); tokens 1, 2, 4, 8, 12, 16, 24, 32 and 40–256 in steps of 8, pools of max(65536, 2048 × tokens) rows", date: "2026-11-10"}
  - {metric: "speedup over the Triton (Gluon) kernel of the same op, at the sizes where that kernel is at least 3% faster than sglang's; same run, one-sided lower bound per size", value: "1.025–1.454 at the 27 sizes that have one", gpu: "MI355X", workload: "the same operands, the 27 token counts other than 12, 24, 56 and 136–176", date: "2026-11-10"}
  - {metric: "speedup over sglang's tilelang_sparse_fwd, one run", value: "1.879–1.958 at 1–32 tokens except 2.06 at 24; 1.416 and 1.475 at 40 and 48; 1.818–2.037 at 56–96; 2.325–2.755 at 104–128; 2.088–2.224 at 136–192; 2.611–3.09 at 200–256", gpu: "MI355X", workload: "the same operands and token counts, every size over a 262144-slot pool", date: "2026-12"}
---

# Sparse MLA decode for sglang's DSA backend, 16 heads: the 8-head kernel, with a per-slice merge

One FlyDSL kernel for the sparse MLA decode of sglang's DSA backend at 16 heads, the decode attention of GLM-5.2 at 16
heads per rank, built for 36 of the 36 token counts that sglang pads TP4 batches to. It is
[dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md)'s kernel ported to 16 heads; everything that page says of the
ring, the key sort and the fp8 MFMAs holds here unless this page says otherwise.

## Applies when

- The operands of the 8-head page, with 16 heads: q (tokens, 16, 576) and the pool (n_slots, 576) float8_e4m3fn,
  unscaled; top-k (tokens, 2048) int32; output (tokens, 16, 512) bf16. Two runs must give the same bytes, and the output
  must reach SQNR ≥ 20 dB against the reference, violation fraction 0.
- Sizes: (n_tokens, n_slots) with n_slots = max(65536, 2048 · n_tokens), `sm_scale` 0.0625: all 36, n_tokens 1, 2, 4, 8,
  12, 16, 24, 32 and 40–256 in steps of 8. The kernel is compiled per token count and takes the pool's size as a launch
  argument.
- Yardstick at each size: the faster of the baseline, sglang 0.5.22's `triton_sparse_mla_decode_splitk`, and a Triton
  (Gluon) kernel of the same op, which counts at the sizes where it measured at least 3% faster than the baseline: in
  the run of § Result at 27 of the 36, all but 12, 24, 56 and 136–176 tokens.
- Measured later, one run each *(field, E7)*: the Gluon kernel's seven single-size kernels (1, 2, 4, 8, 16, 32 and
  64 tokens) 1.251–1.589; its kernel for the other 29 sizes less than 3% faster at 9 of them (12, 24, 56, 136–168
  and 184: 0.679, 0.834, 1.016, 1.014–1.029, 1.029).
- Not covered: the draft steps of speculative decoding and a q that is not one contiguous (tokens, 16, 576) view (both
  stay on sglang's kernel), another top-k or head count.

## Counter-signals

- **A split count that the sizes timed during tuning do not reach is untested.** Tuning timed 1, 32 and 256 tokens,
  which run no 2-split path. Time, or at least stress, every split count a kernel runs; `../attention/split_kv.md` §2
  has the rule for the waiter's loads.
- **A 4-split step at 40–64 tokens is untried on this op.** The kernel time goes from 12.7 µs at 32 tokens (8
  splits) to 19.9, 20.3, 20.6 and 20.8 µs at 40, 48, 56 and 64 (2 splits, 80–128 workgroups) *(field, E8)*.
  The 16-head FlyDSL kernel of [dsa_sparse_mla_speculative_steps.md](dsa_sparse_mla_speculative_steps.md) is this
  kernel with a 4-split step up to 64 tokens (two more lines in `_config`, its docstring, one more argument of `run`),
  built for another op: the same operands, another baseline. It measured 14.2–17.6 µs at 36–60 tokens on 4 splits
  (its E2), 15.4 µs at 48 tokens over the same 98304-slot pool where this kernel measured 20.3; at 24 and 72 tokens,
  where both run the same split count, 11.5 against 11.4 and 21.5 against 21.5 µs. Each value is one run; the two
  kernels were measured in separate runs. To try at 40–56 tokens, and at 64, which that step covers and none of its
  measured sizes reaches: those two lines. Not timed against this op's baseline, and that page records no stress run
  of the 4-split path: stress it first (the bullet above).
- **The wait costs time when a partner is not running.** On a stream limited to part of the CUs a waiting split spins up
  to 2000 `s_memrealtime` ticks (20 µs at 100 MHz) before it hands its slice off. The stress test (§ Result) checked the
  output there, not the time.
- **P is scaled by 2^6, not 2^8, before its fp8 conversion**, because the running max may trail by up to 2.75 (lazy
  rescale, below) and 2^(6 + 2.75) is under e4m3's 448. P × 2^6 keeps a normal e4m3 value down to 2^−12 of the
  running max, two bits less range than the 8-head kernel.
- **Uniform indices, one FlyDSL build.** As on the 8-head page: the timed inputs draw the top-k slots uniformly, the
  pools have max(65536, 2048 × tokens) rows, and the run had FlyDSL 0.3.2 pinned over the image's version; an install
  that takes aiter with its dependencies runs the FlyDSL that aiter pins, and that combination was not measured
  (`../pitfalls/measured_a_different_build.md`).
- **Workspace reuse is tested for the op alone**, not inside a model's decode graph (8-head page).

## Mechanism

What changed from the 8-head kernel:

- **No padding heads.** 16 heads fill the 16 columns of every MFMA; q is loaded with head h on lane h of every
  16-lane group.
- **Splits per token**: 16 at 1–8 tokens (one 32-key chunk per wave), 8 at 12–32, 2 at 40–128, 1 above, 4 waves per
  workgroup; 16 to 256 workgroups, one round: `_config` keeps at most one workgroup per CU (its docstring; an
  MI355X has 256), and 8 splits at 40 tokens would make 320. It has no 4-split step (160–256 workgroups at 40–64
  tokens, computed). Forced at 128 tokens, 4 splits make 512 workgroups, two per CU, and took 55.8 µs against
  29.0 µs at 2 splits on a FlyDSL sparse-MLA producer with a 2-slot DMA ring, 16 heads, top-2048, FlyDSL 0.5.0
  (`../attention/schedule_sync.md` §10, its E41): no result for 4 splits at 40–64 tokens (Counter-signals).
- **Switches by split count.** Key validity comes from a ballot and the index registers hold row byte offsets at
  every split count (the 8-head kernel: at 2 and 1); the first chunk is peeled whenever a wave has more than two
  (there: at 2 splits only); split-fastest workgroup order and the last chunk scored in halves at 8 and 16 splits.
- **Wave merge in two ring regions.** Each wave writes its fp32 Oᵀ for heads 0–7 into its region of ring slot 0 and
  heads 8–15 into its region of slot 1 (8 heads × 516 floats fit one region); the 8-head kernel packed two tiles per
  store with a DPP move into one region.

  ```python
  HH = 8  # heads of a wave's O^T per ring region in the LDS wave merge
  HP = DV + 4  # f32 pitch of a head's row in the LDS wave merge: heads in distinct banks

  # f32 offset in the ring of head hh's row of wave w_: slot hh // 8, the wave's region, row hh % 8
  def hrow(hh, w_):
      return (hh // HH) * (SLOT // 4) + w_ * (WSLOT // 4) + (hh % HH) * HP

  obase = hrow(lr, wave) + 4 * lg  # lane lr of a 16-lane group holds head lr; lg is the lane group
  for n in range_constexpr(DV // 16):
      fx.ptr_store(acc[n], fx.add_offset(ring, obase + 16 * n))
  ```
- **Lazy rescale.** The running max moves only when a chunk's max exceeds it by more than 2.75 (in log2 units),
  and P is scaled by 2^6 (Counter-signals).

  ```python
  P_LOG2_SCALE = 6.0  # P is scaled by 2^P_LOG2_SCALE before its fp8 conversion
  # the running max moves only when a chunk beats it by more than RS_SLACK (log2 units): a skipped chunk's
  # scaled P stays at most 2^(P_LOG2_SCALE + RS_SLACK), under 448, the e4m3 maximum
  RS_SLACK = 2.75
  assert 2 ** (P_LOG2_SCALE + RS_SLACK) < 448

  # per chunk after the first: mb is the lane's chunk max, m the running max
  big = mb > m + fx.Float32(RS_SLACK)
  need = arith.cmpi(
      arith.CmpIPredicate.ne, rocdl.ballot(T.i64, big.ir_value()), arith.constant(T.i64, 0)
  )
  # rescale() moves m and multiplies O^T and l by 2^(m - new m); taken only when some lane needs it
  res = _if_yield(need, rescale, [a.ir_value() for a in acc] + [m.ir_value(), l.ir_value()])
  ...
  msafe = (m == fx.Float32(NEG_INF)).select(fx.Float32(0.0), m)
  pv = [_exp2(sv[j] - (msafe - fx.Float32(P_LOG2_SCALE))) for j in range(8)]  # at most 2^(6 + 2.75)
  ```
- **Split merge, per slice, with a bounded wait** (`../attention/split_kv.md` §2, Bounded wait). Each (token, wave) has
  a 64-bit arrival word on its own 128 B line: S bits of arrivals, S bits of abandoned slices, the launch tag above. A
  split publishes its normalized bf16 partial and its (max, sum) per head with `SC1` stores, waits `vmcnt(0)`, then ORs
  (tag | its bit) into the word (a word with another launch's tag is claimed with a compare-swap first). The split whose
  OR completes the mask merges its own slice of the 512 columns (512 / S), every abandoned slice, and stores zero to the
  word, so the next launch ORs into a zero word. Every other split polls the word with an atomic OR of 0, no sleep,
  until the mask is complete or its own bit is gone (the word was zeroed), then merges its own slice; after 2000 ticks
  it sets its abandon bit with a compare-swap instead, unless the word changed, and leaves. A word counts as this
  launch's only if it carries the tag, at least one arrival, and abandons only of splits that arrived. Each slice is
  weighed over the splits in index order, so the bits do not depend on who merged it.

  ```python
  def ours(lo_, hi_):
      """The word carries this launch's tag, at least one arrival, and abandons only of splits that
      arrived (at 16 splits the tag has only 32 bits; the masks lower a stale word's odds)."""
      arr_ = lo_ & fx.Int32(AMASK)
      ab_ = (lo_ >> S) & fx.Int32(AMASK)
      tag_ = ((lo_ & fx.Int32(LOMASK)) == tag_lo) & (hi_ == tag_hi)
      return tag_ & (arr_ != fx.Int32(0)) & ((ab_ & arr_) == ab_)

  def merge_own():
      ms_, ls_ = weights()  # every split's max and sum, loaded once all have published
      cb, parts = slice_loads(split)
      rocdl.sched_barrier(0)  # every load of the slice in one batch, before the first wait
      wsc = weigh(ms_, ls_)
      slice_out(cb, parts, wsc)
      return wsc
  ```

  ```python
  # the word this split's OR of (tag | its bit) returned: arrived is its arrival mask plus this split's
  # own bit, aband its mask of abandoned slices
  if arrived == full:  # this split completed the mask
      wsc = merge_own()
      for s_ in range_constexpr(S):  # and the slices of the splits that gave up waiting
          if ((aband >> s_) & fx.Int32(1)) != fx.Int32(0):
              cb, parts = slice_loads(fx.Int32(s_))
              slice_out(cb, parts, wsc)
      # every split has published: the word goes back to zero, which the next launch's splits OR
      # into without a claim (lane 0 alone stores); the waiters take a zero word as complete
      _bstore(Vec.from_elements([fx.Int32(0), fx.Int32(0)], Int32), fl_at, aoff, SC1)
  else:
      # wait for the mask to fill, bounded: on timeout hand this slice to the split that completes it
      t0 = llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
      ...  # body of an scf.while that runs until done, or until abandon() wins its compare-swap:
          c_lo, c_hi = split64(atom_or(arith.constant(T.i64, 0)))  # the poll: an atomic OR of 0
          # this split's bit stays in the word until the split completing the mask stores zero
          done = ((c_lo & mybit) == fx.Int32(0)) | ((c_lo & fx.Int32(AMASK)) == full)
          now = llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
          late = arith.cmpi(
              arith.CmpIPredicate.sgt, arith.subi(now, t0), arith.constant(T.i64, WAIT_TICKS)
          )
          ...  # not done and late: abandon() compare-swaps c | (mybit << S) into the word
      if fx.Int32(wop.results[0]) == fx.Int32(1):  # the loop ended on done
          merge_own()
  ```

  Not this: `weights()` issued before the wait. A waiting split then weighs its slice with
  the max and sum its partner's row held before the partner published.
- **Key sort** at 1 and 2 splits, as in the 8-head kernel, at every pool size: a form that skips it on pools of 16384
  slots or fewer (part of the second step below) applies to no size here and is not in the kernel.

What each step bought, each timed in pairs against the step before (1, 32 and 256 tokens at 16384, 65536 and 262144
slots; speedups) *(field, E1)*:
- the port to 16 heads: 1.44–1.83 over the starting baseline kernel;
- the lazy rescale, a peeled first chunk and no key sort on a pool of 16384 slots: 1.007–1.113, most at 256 tokens
  on that pool;
- the zeroed arrival word, with ballot validity and precomputed row offsets at 8 splits and precomputed offsets at
  1 and 2: 1.029–1.034 at 1 token. Alone, in a second port of the same kernel, the zeroed word was 1.017–1.021 at 1
  token and level at 32 and 256 *(field, E5)*; a later run on FlyDSL 0.5.0 measured 1.035 at 1 token and no
  difference at 8–256 (`../attention/split_kv.md` §3, its E67);
- the per-slice merge with the bounded wait: 1.086–1.089 at 1 token and 1.081–1.085 at 32 (both then 8 splits),
  level at 256;
- 16 splits at 1 token: 1.098–1.110.

## Result

One run on an MI355X with FlyDSL 0.3.2, the kernel, the baseline and the Gluon kernel timed in the same rounds:
CUDA-graph replays with a 1 GiB read flush before each call, 16 rounds per size; a speedup is the one-sided lower bound
of the per-round time ratio, as on the 8-head page. "Gluon kernel" is the Triton (Gluon) kernel of the same op, at the
sizes where it measured at least 3% faster than the baseline (§ Applies when); elsewhere the baseline is the yardstick
*(field, E2)*.

| tokens | splits | bound over baseline | bound over the Gluon kernel | sizes where the baseline is the yardstick |
|---|---|---|---|---|
| 1–8 | 16 | 1.376–1.690 | 1.025–1.076 | – |
| 12–32 | 8 | 1.558–1.768 | 1.100–1.304 | 12, 24 |
| 40–128 | 2 | 1.322–1.523 | 1.058–1.454 | 56 |
| 136–256 | 1 | 1.291–1.508 | 1.206–1.420 | 136–176 |

Every size passed the accuracy check, violation fraction 0. The margin over the Gluon kernel is smallest at 1–4 tokens
(1.025–1.043), where it comes closest; the largest are at 72–96 and 184–200 tokens (1.36–1.45). Measured later, one
run per kernel *(field, E7, E8)*: this kernel is faster at all 29 sizes of the 29-size Gluon kernel, 10.3–48.3 µs
against 23.3–59.0, which takes 1.21–2.26 times as long (estimated: the ratio of the two times). Each size
also passed, byte for byte against the call alone: a stress test (streams limited to 16 and 64 CUs, a second call on
the same inputs), one graph replayed 24 times with three input sets rotated into its buffers, and two calls at once
on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each *(field, E3)*.

**The same kernel against sglang's tilelang kernel**, with `run` also taking the name of the kernel the call replaces
(not read), against `tilelang_sparse_fwd` as `DeepseekSparseAttnBackend._forward_tilelang` calls it (not read for
this page), at the same 36 token counts, every one over a 262144-slot pool, one run *(field, E4)*:
1.879–1.958 at 1–32 tokens except 2.06 at 24; 1.416 and 1.475 at 40 and 48, the lowest; 1.818–2.037 at 56–96;
2.755, 2.679, 2.606 and 2.325 at 104–128; 2.088–2.224 at 136–192; 3.09 down to 2.611 at 200–256.
The kernel times there, 8.77–45.3 µs, are within 7% of the ones against the Triton baseline
(8.71–48.3 µs) *(field, E4)*. The lowest ratios are where the kernel's time steps with the split count, 13.3 µs
at 32 tokens (8 splits) to 20.8 µs at 40 (2 splits); the ratio's steps up at 56, 104 and 200 tokens are not in
the kernel's time (21.1 to 21.6, 23.9 to 25.2 and 36.3 to 37.2 µs), so they are the baseline's.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=3 pairs, paired timing of CUDA-graph replays, each step against the step before; cases 1, 32, 256 tokens × 16384, 65536, 262144 slots] port: 1.468–1.480 / 1.760–1.827 / 1.439–1.732 at 1 / 32 / 256 tokens; lazy rescale, peeled first chunk, no key sort at 16384 slots: 1.008–1.009 / 1.007–1.008 / 1.017–1.113; zeroed arrival word with ballot validity and precomputed row offsets at 8 splits and precomputed offsets at 1 and 2 splits: 1.029–1.034 / 1.001–1.020 / 0.997–1.023; per-slice merge with bounded wait: 1.086–1.089 / 1.081–1.085 / 0.999–1.000; 16 splits at 1 token: 1.098–1.110 / 1.001 / 1.000–1.001
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, one-sided lower bound of the per-round time ratio over 16 rounds of CUDA-graph replays with a 1 GiB read flush before each call, the kernel, the baseline and the Gluon kernel timed in the same rounds, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] the 16-head kernel, bound over the baseline (sglang 0.5.22's `triton_sparse_mla_decode_splitk`) / over the Gluon kernel of the same op at n_tokens 1, 2, 4, 8, 16, 32: 1.376/1.043, 1.486/1.025, 1.580/1.032, 1.690/1.076, 1.585/1.100, 1.644/1.304; 12, 24: 1.558, 1.768 (baseline only); 40, 48, 64: 1.357/1.266, 1.358/1.294, 1.373/1.058; 56: 1.362; 72–128: 1.523/1.454, 1.519/1.443, 1.494/1.411, 1.453/1.369, 1.389/1.317, 1.368/1.303, 1.343/1.288, 1.322/1.227; 136–176: 1.508, 1.503, 1.500, 1.490, 1.478, 1.486; 184–256: 1.466/1.420, 1.442/1.394, 1.411/1.361, 1.387/1.339, 1.359/1.311, 1.337/1.296, 1.315/1.272, 1.310/1.268, 1.310/1.262, 1.291/1.206; accuracy passed at all 36, worst violation fraction 0
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3–24 (3 tries per stress condition, 24 graph replays, 20 tries per concurrent condition); each byte-compared with the call alone on the timing input sets] the 16-head kernel at all 36 sizes: the stress conditions (a stream limited to 16 CUs, one limited to 64 CUs, a second call on the same inputs) passed; one captured graph replayed 24 times with three input sets (outputs differ between sets) rotated into its buffers, 0 differ; two calls at once on two streams with different inputs, unrestricted and both on the same first 64 CUs, 20 tries each, 0 differ
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over sglang's `tilelang_sparse_fwd` and the kernel time, one run; the ruler's settings not recorded] 16 heads, a 262144-slot pool at every size, `sm_scale` 0.0625; tokens: speedup (µs): 1: 1.881 (8.77); 2: 1.879 (8.98); 4: 1.883 (9.1); 8: 1.889 (9.52); 12: 1.918 (10.4); 16: 1.934 (10.9); 24: 2.06 (11.8); 32: 1.958 (13.3); 40: 1.416 (20.8); 48: 1.475 (21.1); 56: 2.037 (21.6); 64: 1.818 (21.8); 72: 1.952 (22.4); 80: 1.879 (23.0); 88: 1.964 (23.0); 96: 1.933 (23.9); 104: 2.755 (25.2); 112: 2.679 (26.3); 120: 2.606 (27.6); 128: 2.325 (29.0); 136: 2.224 (32.7); 144: 2.208 (33.2); 152: 2.199 (33.4); 160: 2.208 (33.5); 168: 2.165 (34.3); 176: 2.144 (34.8); 184: 2.114 (35.5); 192: 2.088 (36.3); 200: 3.09 (37.2); 208: 3.015 (38.5); 216: 2.963 (39.5); 224: 2.903 (40.7); 232: 2.856 (41.8); 240: 2.833 (42.8); 248: 2.762 (44.7); 256: 2.611 (45.3); accuracy passed at every size; the kernel times against the Triton baseline over pools of max(65536, 2048 × tokens) slots, are 8.71–48.3 µs at the same token counts (sparse MLA of the DSA backend, 16 heads, the kernel of this page with one more argument)
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=3 pairs, paired timing of CUDA-graph replays against the kernel kept so far] the arrival word stored back to zero by the split that completed it, as the only change, in a port of the 8-head kernel to 16 heads: 1 token 1.017–1.021, 32 tokens 1.001–1.004, 256 tokens 1.000; in this kernel's tuning the same change was kept together with ballot validity and precomputed row offsets (E1), and timed alone once at 1 token: 10.76 / 10.73 / 10.80 → 10.62 / 10.54 / 10.60 µs
- E7 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over sglang's `triton_sparse_mla_decode_splitk` and the kernel time of each of the eight Gluon kernels of the 16-head shape, one run per kernel; the ruler's settings not recorded] 16 heads, top-k 2048, `sm_scale` 0.0625, pools of max(65536, 2048 × tokens) slots; tokens: speedup (µs); seven kernels of one size each: 1: 1.311 (9.1); 2: 1.435 (8.91); 4: 1.53 (9.02); 8: 1.589 (9.75); 16: 1.44 (11.6); 32: 1.251 (16.7); 64: 1.288 (22.4); one kernel for the other 29 sizes: 12: 0.679 (23.3); 24: 0.834 (23.9); 40: 1.071 (25.1); 48: 1.05 (26.1); 56: 1.016 (27.5); 72: 1.045 (31.3); 80: 1.054 (31.7); 88: 1.058 (32.1); 96: 1.058 (32.4); 104: 1.057 (33.1); 112: 1.047 (34.2); 120: 1.04 (35.4); 128: 1.076 (35.4); 136: 1.014 (49.3); 144: 1.016 (50.0); 152: 1.025 (49.5); 160: 1.027 (50.5); 168: 1.029 (51.0); 176: 1.031 (51.2); 184: 1.029 (51.9); 192: 1.033 (52.3); 200: 1.032 (52.9); 208: 1.036 (53.3); 216: 1.035 (54.3); 224: 1.031 (55.3); 232: 1.03 (56.6); 240: 1.034 (57.8); 248: 1.036 (59.0); 256: 1.064 (58.5); accuracy passed at every size
- E8 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over sglang's `triton_sparse_mla_decode_splitk` and the kernel time of this kernel, one run; the ruler's settings not recorded] 16 heads, top-k 2048, `sm_scale` 0.0625, pools of max(65536, 2048 × tokens) slots; tokens: speedup (µs): 1: 1.376 (8.71); 2: 1.45 (8.9); 4: 1.563 (9.01); 8: 1.686 (9.3); 12: 1.561 (10.3); 16: 1.582 (10.6); 24: 1.771 (11.4); 32: 1.657 (12.7); 40: 1.361 (19.9); 48: 1.361 (20.3); 56: 1.366 (20.6); 64: 1.38 (20.8); 72: 1.529 (21.5); 80: 1.521 (22.1); 88: 1.501 (22.8); 96: 1.455 (23.7); 104: 1.415 (24.8); 112: 1.368 (26.2); 120: 1.333 (27.8); 128: 1.317 (29.1); 136: 1.506 (33.4); 144: 1.505 (33.9); 152: 1.499 (34.4); 160: 1.493 (34.8); 168: 1.486 (34.8); 176: 1.462 (35.9); 184: 1.445 (36.4); 192: 1.416 (37.6); 200: 1.392 (38.7); 208: 1.367 (40.1); 216: 1.345 (41.3); 224: 1.336 (42.2); 232: 1.317 (44.1); 240: 1.312 (45.3); 248: 1.293 (46.9); 256: 1.295 (48.3); accuracy passed at every size; the kernel with a 4-split step up to 64 tokens, measured for the steps of speculative decoding against sglang's `triton_sparse_mla_fwd` with the same operand shapes and pool sizes, one run (`dsa_sparse_mla_speculative_steps.md` E2): 14.2, 14.6, 15.4, 16.3, 17.6 µs at 36, 42, 48, 54, 60 tokens on 4 splits, 11.5 µs at 24 tokens on 8 splits and 21.5 µs at 72 tokens on 2 splits
