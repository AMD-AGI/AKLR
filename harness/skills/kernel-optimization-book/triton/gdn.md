---
title: "GatedDeltaNet in Gluon on gfx950: one token per sequence step on the VALU, chunks of many tokens on the matrix cores (Qwen3.5, Qwen3-Next)"
kind: topic
ops: [gdn]
dtypes: [bf16, fp8, fp32]
regimes: ["one token per sequence, 1-256 rows", "chunked, 512-16384 tokens in 1-16 sequences", ragged-sequences]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/kda_chunked_flydsl.md
  - cases/kda_conv_bf16_proj1536_width4.md
---

# GatedDeltaNet kernels in Gluon on gfx950

Drawn from 44 Gluon kernels of the library ([kernels/kernel_library.md](kernels/kernel_library.md) §1) for the
GatedDeltaNet layers of Qwen3.5 and Qwen3-Next: 18 one-token-per-sequence kernels ("decode") update a 128 × 128 fp32
state per value head on the VALU; 26 chunked kernels ("prefill") run the recurrence on the matrix cores. "The 2-row
kernel" is Qwen3.5's decode kernel for 2 rows; prefill designs carry the labels of §8. A speedup is the ruler's stored
value ([tuning.md](tuning.md) §1) against sglang's own path (§1); call times are on the ruler's timer, which read every
kernel at about 4 µs or more; the kernel tracer since it signals only the timed kernels no longer holds kernels there
(about 2.2 µs for a one-workgroup empty kernel, [profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md) E9).

## Route here when

- You write or tune a GDN kernel, one token per step (§2–§6) or chunks of many tokens (§7–§12), or another recurrence
  with a matrix state per sequence slot (scratch and validation: [authoring.md](authoring.md)).
- You fuse an fp8 group quant into a kernel that also makes BF16 or fp32 MFMA results (FP16_OVFL; [numerics.md](numerics.md) §2).
- You pick a chunk size and schedule for a (tokens, sequences) size, need an fp32 MFMA accumulator as the next
  MFMA's operand without a trip through LDS, or must handle ragged sequences without host reads.

## 1. What the op computes, and the kernels measured here

Per row of the one-token step (one token with its own state slot; slot −1 is padding: no state change, zero core output):

1. Causal width-4 convolution of the Q/K/V channels with the slot's 3-token history (plus `conv_bias` where the model
   has it), SiLU, BF16; the history becomes `[h1, h2, x]`, which must equal the reference's (a 0/0 tolerance:
   [numerics.md](numerics.md) §1).
2. q and k L2-normalized, `x · rsqrt(Σx² + 1e-6)`; q times `scale`.
3. β = sigmoid(b) rounded to BF16; decay g = exp(−exp(A_log) · softplus(a + dt_bias)).
4. On the fp32 state S of the (slot, value head), 128 × 128 in `[value, key]` order (64 KiB):
   `S ← g·S;  u = β(v − S k);  S ← S + u kᵀ;  core = S q`, rounded to BF16.
5. Gated RMSNorm with silu(z), BF16; then per value head (the fp8 group: its 128 values) E4M3FN codes, one fp32 scale.

Rounding points differ per model and regime: read the reference the kernel is compared with ([numerics.md](numerics.md)).
Prefill runs the recurrence over each sequence of a ragged batch (`cu_seqlens`) in the chunked WY form
([cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §1).

| model, op | kernels | sizes | launches per call | writes |
|---|---|---|---|---|
| Qwen3.5 decode with the fp8 group quant | 8 | 1, 2, 4, 8, 16, 32, 128, 256 rows, one kernel each | 2 | `values`, `scales` |
| Qwen3.5 decode, BF16 output | 1 | 64 rows | 2 | `normalized` |
| Qwen3.5 prefill with the fp8 group quant | 15 | 21: 512–16384 tokens in 1–8 sequences | 6–7 | `normalized`, `values`, `scales` |
| Qwen3-Next decode with the fp8 group quant | 9 | 1–256 rows (9 sizes; one template kernel covers all nine) | 2 up to 8 rows, 1 from 16 | `normalized`, `values`, `scales` |
| Qwen3-Next prefill with the fp8 group quant | 11 | 13: 1024–16384 tokens in 1–16 sequences | 5–8 | `normalized`, `values`, `scales` |

- All five also update `conv_state` and `delta_state` in place. Fill the outputs with NaN before a check, so a skipped
  row fails ([authoring.md](authoring.md) §8; a copy of the 8-row kernel skipping half its `scales`: 64 mismatches
  *(field, E16)*). A timer that replays the state in place flatters a kernel that stores only the state segments that
  changed ([state_kept_across_calls.md](../pitfalls/state_kept_across_calls.md), form 3).
- Qwen3.5 has 16 value heads and 4 key heads, Qwen3-Next 8 and 4; key and value width is 128; value head h reads key
  head h // (value heads / key heads). Qwen3.5's projections are contiguous (every Q, every K, every V, then every Z);
  Qwen3-Next's are grouped by key head, while `conv_state`, `conv_weight` and `conv_bias` keep every Q, every K, every
  V in both models, so a Qwen3-Next kernel reads conv channel c from another projection column. The decode state is
  1 MiB read and 1 MiB written per row (Qwen3.5), 512 KiB each way (Qwen3-Next).
- The Qwen3.5 decode baseline makes five calls (projection split, conv update, recurrent decode, gated norm, quant).
- Decode uses no MFMA (0.875 flop per byte, estimated); all 26 prefill kernels use the BF16 and the fp32 MFMA
  *(field, E2)*. No kernel uses atomics; repeat calls were byte-identical at each kernel's first and last size
  *(field, E6)*. The Qwen3-Next numbers are from one run that passed accuracy at all 44 sizes *(field, E29)*.

## 2. One token per step: split each head's state at small row counts, own whole heads above

With few rows, cut each head's 128 value rows into tiles, one CTA per tile: the 2-row kernel took 17.7–18.6% less
time than whole-head tiles at 2 rows and 11.6–11.9% more at 16 *(field, E5)*; whole heads overtook between 8 and 16
rows *(field, E25)*. Both families switch to whole heads, with the epilogue fused, where rows × value heads reaches
128: Qwen3.5 at 8 rows, Qwen3-Next at 16. Qwen3.5's tile is 8 × rows value rows at 1, 2 and 4 rows: 256 recurrence
CTAs, one per CU, a derived target ([tuning.md](tuning.md) §6; at 2 rows 128–512 CTAs all took 8.60–8.71 µs, near the
floor of the ruler's earlier timer, about 4 µs a launch *(field, E5)*):

| rows | output | recurrence CTA | CTAs | VGPRs | speedup |
|---|---|---|---|---|---|
| 1 | fp8 | 2 waves, 8 value rows, `waves_per_eu=1` | 256 | 35 | 2.464 |
| 2 | fp8 | 2 waves, 16 value rows, `waves_per_eu=1` | 256 | 61 | 2.507 |
| 4 | fp8 | 4 waves, 32 value rows | 256 | 61 | 2.422 |
| 8 | fp8 | 4 waves, whole head | 128 | 142 | 2.351 |
| 16 | fp8 | 4 waves, whole head | 256 | 146 | 2.336 |
| 32 | fp8 | 4 waves, whole head | 512 | 126 | 1.651 |
| 64 | BF16 | 16 waves, whole head, `waves_per_eu=6` | 1024 | 47 | 1.461 |
| 128 | fp8 | 16 waves, whole head, `waves_per_eu=8` | 2048 | 55 | 1.426 |
| 256 | fp8 | as at 128 rows | 4096 | 54 | 1.282 |

VGPRs of the recurrence kernel, none spilling *(field, E2)*; speedup: one run of the ruler per size *(field, E1)*.

- Latency-bound at 1–4 rows (inferred): state bytes grow 4× while time stays 8.62–9.14 µs *(field, E5)*.
- From 64 rows the recurrence is a 16-wave CTA under `waves_per_eu` 6 or 8, which Triton passes as min = max = N, a
  hard budget the compiler spills to meet (S11); at 8 it compiles to 55 and 54 VGPRs, no spill *(field, E2)*. Forced on
  Qwen3-Next's template, `waves_per_eu=4` at 16 and 64 rows spilled 9 and 20 and made the call 1.60× (16 rows) and
  1.60–1.63× (64 rows) as long *(field, E18)*.
- Qwen3-Next uses the same two regimes: "split" at 1–8 rows, "fused" from 16 rows (one workgroup per (row, key head)
  owns both value heads' states and the group's history). Best per-size kernel and the template, one run *(field, E4)*:

| rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| schedule | split | split | split | split | fused | fused | fused | fused | fused |
| per-size kernel | 2.443 | 2.538 | 2.370 | 2.506 | 3.222 | 3.350 | 2.462 | 1.782 | 1.425 |
| template | 2.390 | 2.450 | 2.370 | 2.479 | 3.101 | 3.091 | 2.401 | 1.755 | 1.457 |

At a row count between built sizes, race the kernels built for both neighbours
([kernels/kernel_library.md](kernels/kernel_library.md)), not the nearest: at 24 rows the 32-row kernel took
16.02–16.23 µs against the 16-row kernel's 15.48–15.59 µs, at 48 rows 23.25–23.50 µs against the 128-row kernel's
21.53–21.60 µs *(field, E7)*. Before copying a kernel to another row count, check what it assumes:

- The 64-, 128- and 256-row kernels map programs as `token = (pid // (VH * 8)) * 8 + pid % 8` and do not
  check that the row count is a multiple of 8: at 12 rows, 32 of the 192 (row, head) pairs would not be computed and
  32 programs would read rows past the input (derived). The 32-row kernel falls back to groups of 1.
- The 16-row kernel passes the pool size as a `gl.constexpr`, so each new pool size compiles again, inside a capture
  too *(field, E16)*: keep it runtime ([authoring.md](authoring.md) §5).

## 3. One token per step: put the launch boundary where ownership ends

The gated RMSNorm and the fp8 group each span one whole value head, so a tile CTA cannot finish the epilogue without
whole-head statistics (a same-launch coordination or recomputation variant was not tested); and the conv history may
be overwritten only after every reader of the old history has read it, while with recomputed inputs (§4) many CTAs
read the same channels.

| ownership | where the history shift and the epilogue go | kernels |
|---|---|---|
| a head split over CTAs, its history read by many | launch 1: conv + gates + recurrence on a tile, BF16 core to scratch; launch 2: norm + quant per head and the history shift (moved into launch 1, it broke `conv_state` on 10–11 of 20 inputs *(field, E5)*) | Qwen3.5 1–4 rows, Qwen3-Next 1–8 rows |
| one owner per channel in launch 1 | launch 1 shifts each channel's history right after reading it; launch 2 owns whole heads and fuses norm + quant | Qwen3.5 8–256 rows |
| one workgroup owns a (row, key head) | one launch: the shift inside the conv where each channel has one owner, after a `gl.barrier()`, or after the CTA-wide core exchange where a channel has two owners (32 rows) | Qwen3-Next 16–256 rows |

- In a one-launch design, prove single ownership in the layout, `gl.static_assert(VEC * 64 * NW <= conv_width)` for a
  `BlockedLayout([VEC], [64], [NW], [0])` conv layout, or put `gl.barrier()` between the history loads and stores. On
  gfx950 `gl.barrier()` also orders the CTA's global accesses; the barriers Triton's Membar pass inserts cover LDS
  only (S16). Forced inline history retirement at 32 rows in the Qwen3-Next template (two owners per channel) left
  `delta_state` wrong on 10 of 10 inputs and was at most 1.5% faster *(field, E5)*.
- A boundary costs a graph replay 1.77–1.84 µs but added 4.04–4.08 µs to the ruler's timer *(field, E10)*; the
  kernel tracer since it signals only the timed kernels reads a one-workgroup empty kernel at about 2.2 µs, more for
  a larger grid ([profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md) E9, E10; [authoring.md](authoring.md) §7).

## 4. One token per step: recompute shared inputs, keep reductions inside a wave

- Recompute instead of staging: split-schedule tile CTAs convolve/normalize their key head's whole Q/K (256 channels),
  costing reads and saving a launch. In a one-row Triton toy recompute took 0.693–0.775× the staged replay time in three
  runs but 1.014× in a fourth, 0.589–0.612× on the ruler's timer: the trade depends on the timer *(field, E24)*.
- Exchange q and k between the CTA's waves through 1–2 KiB of LDS; read them back as a `[1, BK]` slice summed over
  its unit axis, which yields `SliceLayout(0, state_layout)` with no data movement
  ([cases/gdn_step_gluon](../cases/gdn_step_gluon.md) §1). `qk_shared.index(1).load(gl.SliceLayout(0, state_layout))`
  is rejected at the descriptor `index` step ("rank must be equal to or one less than the shape size. Got 2 and 1").
- Lay the state out with 4 contiguous keys per thread (16-byte accesses) and the key axis on lanes and registers only,
  so `S k` and `S q` reduce inside a wave; take q and k from `SliceLayout(0, …)` and v, u and the core from
  `SliceLayout(1, …)` so the broadcasts cost nothing (e.g. `BlockedLayout([1, 4], [8, 8], [2, 1], [1, 0])` at 2 rows).
- Order for latency: issue the state load first, fetch epilogue inputs early but defer their math, normalize q late:
  reversed, the 8-row kernel lost 2.1–2.9% (the q load and normalization moved together; fetching epilogue inputs
  early was not varied) *(field, E5)*. Where the state load goes moves VGPRs: early, +77 at 128 rows, ≤ 7 at 1 and 32
  *(field, E17)*. At 16 and 64 rows the Qwen3-Next template's fused-heads path ignores the config's cache-policy and
  gate-position fields and hard-codes `.cg`/`.cs`: A/B those in the code.
- Check that a register-saving form compiled as intended: the template's accumulate form
  `gl.fma(residual, k, state * decay)`, meant to save a wave per SIMD, compiles to 138 VGPRs against 134 for the
  recompute form at 16 rows, 3 waves/SIMD both *(field, E17)*; it also rounds `state * decay`, a numerics choice.
- Take scalar math off the recurrence's path: computing decay and β per update program instead of in one extra program
  of the conv launch made the 8-row call 6.4–7.2% longer *(field, E5)*.
- Program order: whole-head kernels (16–256 rows) number programs in token groups, `token = (pid // (VH * G)) * G +
  pid % G`, G a multiple of 8, so all heads of a row share `pid % 8` and an XCD's L2 (1.75–1.80× on a probe); in the
  128-row kernel it beat `token = pid // VH` by only 0.6–1.1% *(field, E5)* ([tuning.md](tuning.md) §12).
- Check each variant's VGPR count ([debugging.md](debugging.md)) and A/B it ([tuning.md](tuning.md) §2, §10): at equal
  VGPRs (160) the template's late state load at 32 rows took 1.23× as long *(field, E17)*.

## 5. One token per step: the state's loads and stores

The Qwen3.5 kernels use five combinations; state stores, and loads up to 32 rows, are 16 bytes per lane:

| rows | state load | state store |
|---|---|---|
| 1, 32 | `gl.load`, no hint | `gl.store`, no hint |
| 2 | `buffer_load`, `.cs` | `buffer_store`, `.cs` |
| 4, 8 | `buffer_load`, `.cg` | `buffer_store`, `.cs` |
| 16 | `gl.load`, `.cg` | `gl.store`, `.cs` |
| 64–256 | `gl.load`, no hint | `buffer_store`, `.wt` |

- At 2 rows the hint and the access form do not decide the time (on the 2-row kernel both stayed within the A-vs-A
  spread *(field, E9)*; the call reaches 6.8–7.2% of a read stream's rate *(field, E5)*): pick them for the
  addressing.
- At 128–256 rows the state stream is most of the work and the store hint moves the time: without `.wt`, or as
  `gl.store` with `.cs`, the state store cost 2.6–3.6% (one run; load hints not tried) *(field, E9)*. A/B hints
  rather than copy a kernel's choice ([gluon/memory.md](gluon/memory.md)): on a 1 GiB stream probe `.cg`/`.cs` loads
  ran 13.0–13.7% faster, `.cs` stores 5.5–7.2% slower *(field, E5)*, but at 256 MiB the load gain was −3.5 to +1.2%
  *(field, E28)*. `.cs` puts `sc0 nt` on a buffer op and only `nt` on `gl.load`/`gl.store` (S18)
  ([../hardware/gfx950/memory_and_sync.md](../hardware/gfx950/memory_and_sync.md) §2).
- Buffer addressing: the descriptor covers 2^31 − 2 bytes and element offsets are scaled to bytes in 32 bits (S19), so
  kernels that fold the slot into the offset test the pool size in bytes on the host and rebase a 64-bit scalar head
  pointer for larger pools.
- Padding rows: put one uniform `if slot >= 0:` around every access to either pool, the history shift included, and
  write a zero core otherwise; the norm and quant still write the row's outputs *(field, E17)*.

## 6. One token per step: the fused fp8 group quant and the FP16_OVFL mode bit

One helper ends every head in all eight Qwen3.5 fp8 decode kernels: it rounds the head to BF16, takes the amax of its
non-NaN values floored at 1e-10, scales by one reciprocal of `amax · (1/448)`, clamps to ±448 with `v_med3_f32`
(`gl.clamp` lowers to the same, S20) and converts ([numerics.md](numerics.md) §2;
[cases/gdn_step_gluon](../cases/gdn_step_gluon.md) §2).

- Keep the head's 128 values in one wave (`BlockedLayout([4], [64], [2], [0])`), so amax and the RMS are wave
  reductions with no LDS exchange.
- Quantize the BF16-rounded output and compute the scale from it, as the references do; rounding before a cross-wave
  `convert_layout` also halves the LDS transfer.

**FP16_OVFL.** In 38 fp8 cast variants compiled for gfx950, Triton wrote MODE.FP16_OVFL = 1 once, before the first
VALU of the function containing the cast (S21) *(field, E20)*. BF16 finite overflows then saturate to ±0x7F7F instead
of going to Inf *(field, E17)*. The Qwen3.5 kernels leave it set (their checked inputs are finite); the Qwen3-Next
1-row kernels map overflow to ±Inf before the BF16 convert, and the template at 2, 4, 8 and 32 rows converts to fp8 in inline asm
and sets the bit only after the last BF16 rounding *(field, E17)*. Rule: [numerics.md](numerics.md) §2; asm and ordering risk:
[gluon/wave_ops.md](gluon/wave_ops.md) §3.2, §7. Keep the clamp and the mode as separate knobs.

## 7. Chunks of many tokens: the pipeline and its launch boundaries

Every prefill kernel runs, in launch order (with no atomics, stream order is the only synchronization):

1. Zero the state slot of each sequence without an initial state from the device flag
   (`if not gl.load(INITIAL + seq):`, no host read); all 26 kernels capture and replay with new inputs matching the
   reference, which does not independently test the flag zeroing *(field, E16)*. Nine Qwen3.5 kernels then copy the
   projection into Qwen3-Next's grouped order (§1), an avoidable pass of unmeasured cost: MAP and RSUM read the
   contiguous layout directly.
2. Prepare, parallel over token tiles × channel groups: conv + SiLU + q/k L2 norm to BF16, gates.
3. Chunk factors, parallel over chunk × head: Gram products, decay products, the unit-triangular solve, WY factors.
4. Long sequences only (summary designs, §8): each run of chunks summarized as an affine map `S ↦ S·A + B`, in parallel.
5. Serial pass over chunks or summaries, parallel over sequence × head × value strip; per-sequence designs add outputs.
6. Parallel epilogue: outputs rebuilt from incoming states where step 5 made none, then gated RMSNorm and fp8 quant.

- Write the conv history only after every reader of the old one has read it, with a barrier where readers and writer
  sit in different waves: in a toy kernel a history entry stored before the reads was read in place of the old one,
  and at four waves unordered readers read 192 wrong values, at one wave none *(field, E8)*.
- A fresh sequence starts from a zero history as well as a zero state, but the kernel of step 1 zeroes only
  `delta_state`: mask every read of the old history with the flag. A sequence of one or two tokens keeps old entries:
  its new history is the last three of [old history, or zeros when fresh; its tokens].
- Ragged batches without host reads: grids come from shapes only *(field, E17)*; a chunk program binary-searches
  `cu_seqlens` for its sequence, the slot `begin // BT + sequence` reserves space for every ragged tail, and programs
  past the device-written chunk count do nothing.
- Scratch is `torch.empty` per call, so it holds undefined bytes, and large (173–294 MB of fp32 at 8–16K tokens in the
  summary designs *(field, E17)*). Write every element a later launch reads in the same call, padding rows and ragged
  tails included: a NaN left in old memory survives a zero β or a decay of 1 ([authoring.md](authoring.md) §6).
- While a stream is capturing, the sglang integration of the prefill kernels declines the call and sglang's own path
  runs (called with mocked sglang layers; a capture in a running server was not tested) *(field, E16)*. Eager launches pay about 1.0 µs of host time per tensor argument, which a graph-replay timer
  omits *(field, E10)* ([authoring.md](authoring.md) §7).

## 8. Chunks of many tokens: chunk size and schedule per size

Race designs at your (tokens, sequences, `max_seq_len`). Labels: D, the ≤ 1024-token source; CKPT, the checkpoint scan; SEQ32L, SEQ32G and SEQ16, one program per (sequence,
head, value strip) over 32-token sequence-local, 32-token global and 16-token global chunks; MAP and RSUM, summaries of
runs of chunks (SEQ16 and RSUM each have two sources, a and b). The last column times another design's kernel at the
row's size *(field, E19)*.

- **Short scans**: D and CKPT store chunk incoming states and reconstruct outputs in parallel; at 512–1025 tokens in
  1–2 sequences both beat RSUM and MAP under eager single-call timing, and CKPT beat D at all five sizes tried
  *(field, E21)*.
- **More tokens with `max_seq_len` 2048 (2–8 sequences)**: one program per (sequence, head, value strip) walks all
  chunks; choose BV so sequences × 16 heads × 128/BV = 256, one program per CU: SEQ32L at 2 sequences (BV 16), SEQ32G at
  3–4 (BV 32), SEQ16 at 5–8 (BV 64). Sizes that fill 256 programs measure 1.374–1.475; at 160 and 192 programs 0.997
  and 1.029, no win; about half the work took 0.97× and 0.85–0.86× the full size's time *(field, E19)*.
- **Long sequences, `max_seq_len` 4096 (Qwen3-Next) or 5000 (Qwen3.5) and above, 1–4 sequences**: a per-sequence walk
  is a long serial chain with too few programs. Build each run of chunks' affine map in parallel, from an identity
  seed (MAP) or composed right to left (RSUM); chain the maps in a short serial pass; then replay all chunks in
  parallel from their incoming states. At one sequence this beats SEQ16 (table); 2–4 sequences and Qwen3-Next were
  not timed.
- **Keep the serial chain overlapped**: in CKPT at 2048/1, unroll 1 for `loop_unroll_factor=8` cost 6.3–7.0%, no
  `amdgpu-sched-strategy` `iterative-ilp` 11.8–13.3% ([tuning.md](tuning.md) §10), one 128-deep MFMA chain for two
  64-deep ones 3.1–4.6%; in SEQ16 b, loading the next chunk's operands after the current chunk's math 2.0–2.4%
  *(field, E19)* ([gluon/memory.md](gluon/memory.md) §12).

Qwen3.5, one run of the ruler per size *(field, E11)*:

| tokens / sequences | max_seq_len | source | chunk (tokens) | serial programs | speedup | other kernel here, its time ÷ the row's |
|---|---|---|---|---|---|---|
| 512 / 1 | 512 | D | 64 | 128 | 2.638 | — |
| 512 / 2 | 256 | D | 64 | 256 | 2.629 | — |
| 1024 / 1 | 1024 | D | 64 | 256 | 2.423 | CKPT 1.01× |
| 1024 / 2 | 512 | D | 64 | 512 | 1.889 | — |
| 1025 / 1 | 1025 | CKPT | 64 | 128 | 2.256 | — |
| 2048 / 1 | 2048 | CKPT | 64 | 128 | 2.092 | RSUM 1.99× |
| 2049 / 2 | 2048 | SEQ32L | 32 | 256 | 1.374 | — |
| 4096 / 2 | 2048 | SEQ32L | 32 | 256 | 1.452 | SEQ16 1.93–1.95× |
| 4097 / 3 | 2048 | SEQ32G | 32 | 192 | 1.029 | BV 16 1.32× |
| 8192 / 4 | 2048 | SEQ32G | 32 | 256 | 1.424 | — |
| 8193 / 5 | 2048 | SEQ16 a | 16 | 160 | 0.997 | BV 32 1.15× |
| 15360 / 8 | 2048 | SEQ16 a | 16 | 256 | 1.473 | — |
| 15361 / 8 | 2048 | SEQ16 b | 16 | 256 | 1.454 | — |
| 16384 / 8 | 2048 | SEQ16 b | 16 | 256 | 1.475 | RSUM 1.28–1.29× |
| 5000 / 1 | 5000 | RSUM a | 32-token tiles, 512-token chunks | 128 | 1.199 | — |
| 15000 / 3 | 5000 | RSUM a | 32 / 1024 | 384 | 1.198 | — |
| 8192 / 1 | 8192 | MAP | 16-token blocks, 512-token chunks | 128 | 1.193 | RSUM 0.73–0.74×, SEQ16 2.71× |
| 10000 / 1 | 10000 | MAP | 16 / 640 | 128 | 1.188 | — |
| 16384 / 1 | 16384 | RSUM b | 32 / 1024 | 128 | 1.741 | SEQ16 3.97× |
| 16384 / 2 | 8192 | RSUM b | 32 / 1024 | 256 | 1.339 | — |
| 16384 / 2 | 10000 | RSUM b | 32 / 1024 | 256 | 1.444 | — |

One source's code moves across sizes (D 2.65 at 512 × 1, 1.91 at 1024 × 2 *(field, E19)*): re-measure per size.

Qwen3-Next, one run, constexpr kernel / runtime-count twin *(field, E11)*; every sequence at `max_seq_len` 1024 is
1024 tokens long:

| tokens / sequences | max_seq_len | kernels | schedule | chunk | speedup, per size |
|---|---|---|---|---|---|
| 1024 / 1; 2048 / 2 | 1024 | snapshot-scan kernel | serial scan with per-chunk state snapshots, parallel output | 64 | 1.573; 1.434 |
| 3072 / 3; 4096 / 4 | 1024 | multi-schedule source / twin | snapshot scan, parallel output | 32 | 1.592 / 1.554; 1.504 / 1.501 |
| 8192 / 8; 12288 / 12; 16384 / 16 | 1024 | as above | direct recurrence | 32 | 1.490 / 1.484; 1.288 / 1.282; 1.463 / 1.460 |
| 13312 / 13; 15360 / 15 | 1024 | compact-factor source / twin | compact factors, operands rebuilt in the serial loop | 32 | 1.232 / 1.233; 1.328 / 1.329 |
| 4096 / 1 | 4096 | multi-schedule source / twin | block summaries (identity and zero seeds) | 32 | 1.718 / 1.719 |
| 5120 / 1; 10240 / 2 | 5120 | multi-schedule source / twin | block summaries | 32 | 1.727 / 1.741; 1.308 / 1.311 |
| 16384 / 4 | 5120 | reverse-summary source / twin | segment summaries composed in reverse | 32 | 1.294 / 1.283 |

The twins differ by 0.1–2.4% at a size in one run *(field, E11)*: A/B the two before choosing.

Before you reuse a prefill kernel at another size, read which branch its sizes take. Above 4096 tokens SEQ32L
static-asserts that `normalized` has the conv buffer's 3072-element row stride, which the (tokens, 16, 128) output
lacks, so that path fails its `static_assert`. The Qwen3-Next snapshot-scan kernel finds a token's sequence in seven
unrolled halvings, right for at most 128 sequences: it fails at 129, where eight halvings pass *(field, E17)*.
SEQ32G's path up to 4096 tokens and CKPT's up to 1024 are untested.

## 9. Chunks of many tokens: the intra-chunk math on the matrix cores

- Put the Gram products K Kᵀ and Q Kᵀ on the BF16 MFMA ([gluon/mfma.md](gluon/mfma.md) §5): the references round q and
  k to BF16, and a product of two BF16 values is exact in fp32 within its normal range *(field, E17)*.
- Share the Gram products among the value heads of a key head: only β and the decays differ per value head. In SEQ32L
  at 4096/2 sharing saved 1–2% of the call and 84 VGPRs *(field, E19)*.
- State algebra, solves and tables run on the fp32 MFMA (`v_mfma_f32_16x16x4_f32`, some `32x32x2`) *(field, E2)*,
  16× fewer MACs per cycle than the BF16 16x16x32 (S37; 15.7–15.8× measured *(field, E13)*): keep the serial pass to
  few fp32 products per chunk (CKPT: two per 64 tokens).
- The unit-lower-triangular inverse `(I + A)⁻¹` of a 16–64-token chunk: solve small diagonal blocks by forward
  substitution with `gl.gather` pivots and join them with fp32 MFMAs; or, on a 16 × 16 block, multiply out
  `(I+N)(I+N²)(I+N⁴)(I+N⁸)`, which is `(I − N)⁻¹` for a strictly lower N: pass N = −A, as RSUM b does
  ([cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §2). Keep each small solve in one wave: `gl.gather` lowers
  to lane shuffles only when the gathered axis stays in a warp, else through LDS (S38).
- Skipping zero halves of triangular operands (`gl.amd.slice`, S39) cut SEQ32L's MFMAs 184 to 136, not its time
  *(field, E19)*.
- Store each factor in its consumer's MFMA operand order, so the consumer loads 16-byte vectors; convert with
  `assert_trivial=True`, which fails the compile if data would cross lanes or waves (S42).

## 10. Chunks of many tokens: compensated products, and decay products over intervals

**Compensated products.** Where the product of an fp32 operand and a BF16 operand is rounded to BF16 anyway, split
the fp32 operand into BF16 terms, run the BF16 MFMA once per term, smallest first, and accumulate in fp32. Three
terms (RTZ, RTZ, RNE) matched the fp64 result rounded to BF16 in 100% of sampled outputs, two RNE terms in 99.76%,
one term in 58.2% *(field, E17)*. Five Qwen3.5 kernels use it, three stating that only output reconstruction does;
chunk solves, the recurrence and the state stay fp32. Where both operands are fp32-derived, the D kernels store both
as BF16 high/low pairs and keep all four cross products ([numerics.md](numerics.md) §5; `gl.amd.cdna4` re-exports
`mfma`, `buffer_load` and `buffer_store`, S40).

**Scan each interval, not two prefixes.** Build each relative decay Γ(i, j) over (j, i] directly, not as `prefix_i /
prefix_j`: on log-decays uniform in [−6, 0] the ratio underflows to NaN or 0 at 60% of normal-valued entries, the masked
add-scan stays within 3.8e-6 *(field, E17)*. E.g. `gl.exp(gl.associative_scan(intervals, 0, _add))` over
`gl.where(si[:, None] > sj[None, :], sg[:, None], 0.0)`, which also handles zero decay. `gl.associative_scan` lowers
only a `BlockedLayout` operand (S38): on a `SliceLayout` vector the compile fails with "TODO: unsupported scan layout"
([debugging.md](debugging.md) §4): convert to a blocked layout, scan, convert back, as MAP does. Padding tokens get
decay 1 and β 0, which is neutral only with finite intermediates (β = 0 times a NaN is NaN) *(field, E17)*. Which
exponential keeps subnormal decays (`gl.exp`) and which flushes them (`gl.exp2`): [numerics.md](numerics.md).

## 11. Chunks of many tokens: relabel layouts instead of converting them

Each chunk step feeds an fp32 MFMA accumulator into the next MFMA as the A operand. A conversion stays in-wave only when fewer than two register↔lane transpositions are needed and the warps do not
change (S38; a sweep of 432 builds *(field, E22)*); `k_width = 1` from a `[16, 16, 4]` accumulator takes two, through
LDS. Ways around it (Triton 3.8.0, gfx950):
- **Warps only along M, `k_width = 4`.** On 64 × 64 fp32 `[16, 16, 4]` tiles with 4 waves, only a `transposed=True`
  `[4, 1]` accumulator is a free `k_width = 4` A operand (it passes `assert_trivial=True`) and a `transposed=False`
  `[1, 4]` one a free B operand; every other tested mix goes through LDS (§12) *(field, E17)*.
- **Relabel K (SEQ16).** Permute K inside every 16-block (k = 4y + z → 4z + y) on both operands, the columns of A
  ([cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §3) and the rows of B (`(rows // 16, 4, 4, columns)`
  permuted by `(0, 2, 1, 3)`): the product is unchanged and the conversion passes `assert_trivial=True` (S42). The
  kernel holds the state K-permuted for the whole sequence and un-permutes it for the final store; on its 64 × 128
  `[4, 1]` state this removes 8 `ds_write_b128` + 8 `ds_read_b128` and 16 KB of LDS *(field, E17)*.
- **Two permlane-sized steps (SEQ32G's 16 × 16 inverse blocks).** Go through a middle `DistributedLinearLayout` one
  transposition from each end: each step lowers to `v_permlane*_swap`, no LDS (S43; [gluon/layouts.md](gluon/layouts.md) §7).

Fewer instructions did not mean less time at every occupancy: at 16 programs per CU a 4-wave chain took 1.313× as long
with `k_width = 4` as with the direct conversion *(field, E23)*, at 4 programs per CU 0.54–0.89× *(field, E26)*; no
GDN kernel was timed either way ([gluon/layouts.md](gluon/layouts.md) §8; the D kernels' hand-written
`v_permlane16_swap`: [cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §6, [gluon/wave_ops.md](gluon/wave_ops.md)).

## 12. Chunks of many tokens: LDS staging, conv windows and masks

- The kernels stage V (widened to fp32) and, when the warps split the accumulator's columns, the state through LDS
  (untimed). Liveness is use-based ([gluon/memory.md](gluon/memory.md) §10): call `_keep_alive()` after
  the conversions that should not reuse a buffer.
- Conv windows: keep a tile's token rows in each lane's registers and take the four taps as register slices,
  `gl.amd.slice(raw, [BT, 128], [j, 0])`; with rows on lanes the compile fails ("No source register holds the element
  for destination index [1, 0]", S39). Or stage the window in LDS and `.gather` the shifted rows. Prove a tile interior (all
  taps in one sequence) at run time and take a mask-free branch for it: in CKPT at 2048/1 the masked branch cost
  0.9–2.4% *(field, E19)*. [gluon/memory.md](gluon/memory.md) covers both.
- Avoid runtime masks: one on a pointer `gl.load` puts a branch around every access (S45); at the ragged M = 4097
  SEQ32G's table builder spills 64 under `waves_per_eu=2` *(field, E2)* ([tuning.md](tuning.md) §8). Have the
  producer write zeros into the tail rows of the chunk-padded scratch and load without a mask: in SEQ32G at 4097/3
  the call took 10% less *(field, E19)*.

## 13. What the measurements say

- Each speedup describes a whole design, not one knob. Decode ratios are highest at small row counts, where one or
  two launches replace a five-call baseline: the ruler's timer's launch floors (about 4 µs each) are 96–97% of both
  sides' time at 2 rows, where the ratio is the launch ratio 5/2, and 80% at 16 rows *(field, E27)*; the kernel tracer
  since it signals only the timed kernels no longer holds such sizes there; at 256 rows both sides stream the state near a read
  stream's rate (1.30–1.31) *(field, E5)*.
- Single runs at the 2-row decode size spread 1.9–2.0% *(field, E9)*: A/B with matched controls ([tuning.md](tuning.md) §2).
  Ablations: one token per step §2–§5, chunks §8, §9, §12.

## Evidence

Triton paths are `triton-lang/triton@c01b677` (tag v3.8.0); "the ruler" and its timer are those of
[tuning.md](tuning.md) §1; "(Kineto)" and "(tracer)" name the profiler that read the kernel durations.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush), speedup over sglang's five-call path] Qwen3.5 GDN decode, speedups from three runs: with the fp8 quant 1 row 2.464, 4 rows 2.422, 8 rows 2.351, 16 rows 2.336, 32 rows 1.651 in one; 2 rows 2.507 and, with BF16 output, 64 rows 1.461 in a second; 128 rows 1.426 and 256 rows 1.282 in a third
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel run once on the ruler (Kineto) with its accuracy check, on its own Triton cache, resources and opcodes read from each cached `.amdgcn`] the 18 GDN decode kernels: no `v_mfma` and no `v_dot2`; Qwen3.5 recurrence VGPRs 35, 61, 61, 142, 146, 126, 47, 55, 54 at 1, 2, 4, 8, 16, 32, 64, 128, 256 rows, no spills, the 128-row kernel 16 warps at `waves_per_eu` 8; all 26 prefill kernels contain an fp32 MFMA (`16x16x4`, or `32x32x2` in 4 Qwen3.5 and 2 Qwen3-Next kernels) and a BF16 one; SEQ32G's chunk-table builder 190 VGPRs at M = 8192, 256 VGPRs with 64 spilled at M = 4097 under `waves_per_eu=2`, 322 and no spill without it (the 44 GDN kernels)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush), speedup over the Qwen3-Next baseline of §1] Qwen3-Next GDN decode, per-size kernels: 1 row 2.443, 2 rows 2.538, 4 and 8 rows (one kernel) 2.370 and 2.506, 16 rows 3.222, 32 rows 3.350, 64 rows 2.462, 128 and 256 rows (one kernel) 1.782 and 1.425, the third design at 128 and 256 rows 1.466 and 1.151; the template at 1–256 rows 2.390, 2.450, 2.370, 2.479, 3.101, 3.091, 2.401, 1.755, 1.457; one run
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 (N=4 for the 1–4-row call times), the ruler (Kineto) with its accuracy check, on the decode kernels and modified copies, 4 alternated rounds per arm, kernel time the mean of the rounds' median kernel-side times, variants that fail accuracy run in-process on random inputs against the unmodified kernel's output; Gluon probe kernels: a 1 GiB tensor streamed once per launch (2048 programs × 4 warps, 16 bytes per lane unless stated), median of 9 rounds × 10 launches, variants interleaved; ranges over the runs] the 2-row kernel at 2 rows with 16-row value tiles (256 CTAs) 8.59–8.73 µs against 10.55–10.62 µs with whole-head tiles of the same kernel (128 rows, 32 CTAs, 267 VGPRs), 17.7–18.6% less, at 16 rows 14.76–14.78 against 13.19–13.23 µs; tiles of 8, 16 and 32 rows at 2 rows 8.640–8.655, 8.631–8.665 and 8.601–8.714 µs; its history shift moved into launch 1: `conv_state` wrong on 10–11 of 20 inputs per run, `delta_state` off by up to 0.95–1.46, the unmodified kernel exact on all 20 in every run; the Qwen3-Next template at 32 rows with inline history retirement: `delta_state` wrong on 10 of 10 inputs, max |d| 3.243 in every run, warm-cache graph replay B/A 0.986–0.999 (7.48–7.62 against 7.58–7.63 µs); the 8-row kernel, q loaded and normalized before the state load 1.018–1.039 (9.47–9.49 → 9.67–9.76 µs), decay and β in each update program 1.062–1.074 (9.47–9.53 → 10.13–10.16 µs); 8 readers of one chunk, ids congruent mod 8 12.1–12.4 µs against 21.6–22.0 µs consecutive (1.75–1.80×); the 128-row kernel with `token = pid // VH` B/A per pair 1.005–1.011 (45.62–45.93 → 46.09–46.21 µs); state read plus write 5.85–5.89 TB/s by the 128-row kernel (45.6–45.9 µs) and 6.57–6.59 TB/s by the 256-row kernel (81.5–81.7 µs), 1.06–1.20 of a 5.48–5.51 TB/s `.cg` read stream, the 256-row baseline 106.4–106.7 µs (0.91–0.92 of it; ratio 1.30–1.31), at 2 rows 8.7–8.8 and 21.6–21.7 µs (0.087–0.088 and 0.035; ratio 2.47–2.48); the 1-, 2- and 4-row kernels 8.62–9.04, 8.81–9.14 and 8.81–9.13 µs in three runs and 9.09, 8.65 and 9.10 µs in a fourth (t2/t1 0.951–1.022, t4/t1 1.001–1.022), the 2-row call 0.46–0.485 TB/s against 6.72–6.78 TB/s for a 1 GiB `.cg` Gluon read stream (0.068–0.072 of it); reads: no hint 5993–6013 GB/s, `.cg`/`.cs` 6771–6837 GB/s (1.130–1.137×); writes: no hint 5792–5889 GB/s, `.cs` 5404–5510 (Qwen3.5 GDN decode kernels; the Qwen3-Next template; probe kernels)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, each kernel called 5 times at its first and last size on fresh copies of the inputs, outputs compared byte by byte; sources scanned for atomics] all 44 GDN kernels: no atomic call; 61 kernel-sizes, 305 calls, every repeat byte-identical to the first; the 13 sizes between a kernel's first and last not run (the 18 decode and 26 prefill kernels)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), 2 rounds per arm, arms alternated in a fixed order, one GPU] Qwen3.5 GDN fp8 decode kernels run at row counts between their sizes, the log-nearest kernel against the other neighbour, call time (first run / second): 24 rows the 32-row 16.23 / 16.02 against the 16-row 15.59 / 15.48; 48 rows the 32-row 23.25 / 23.50 against the 128-row 21.53 / 21.60
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 100 repeats per arm against a CPU model, compiled and run on one GPU] a toy Gluon kernel shifting a 3-entry history of 64 channels that every wave reads and wave 0 writes, a spin delaying the readers: the new entry stored before the reads was read in place of the old one in every repeat, 64 wrong values at one wave, 256 at four; no barrier between the reads and the writes: 192 wrong at four waves in every repeat, none at one wave; a full-workgroup barrier before the writes: none wrong at either (toy kernel)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 sessions for the A/A part, N=1 for the state-access A/Bs, the ruler (Kineto), one GPU, 4 runs of A alternated with 4 of B in one session] A/A, a kernel against an identical copy, speedups: the 2-row kernel at 2 rows 2.4222, 2.4105, 2.4522, 2.4595, the copy 2.4254, 2.4118, 2.4434, 2.4374: 1.73% spread over the first 3, 2.03% over the 8, the 4-run means 0.27% apart; over 7 sizes the largest gap between the two 4-run means 1.31% (fp8 GEMM m = 16, its single runs spread 2.4%); second session: 2.4914, 2.4960, 2.5015, 2.5065, the copy 2.4728, 2.4816, 2.4956, 2.5204: 0.41% over the first 3, 1.92% over the 8, means 0.25% apart, largest gap over the 7 sizes 0.42% (fp8 GEMM m = 16, single runs spread 2.5%); state-access A/Bs: `.cs` removed from the 2-row kernel's state `buffer_load`/`buffer_store`: speedup 2.452 → 2.442, 8.748 → 8.789 µs (pairs 0.99–1.015); the state as `gl.load`/`gl.store` with `.cs`: 2.429 → 2.432, 8.827 → 8.813 µs (pairs 0.983–1.02); `.wt` dropped from the state `buffer_store` of the 128-row and 256-row kernels: 45.77 → 46.97 and 81.79 → 83.90 µs, the store as `gl.store` with `.cs`: 45.80 → 47.04 and 81.81 → 84.78 µs
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (slope and two-kernel readings repeated in four more runs), Gluon probe kernels on one GPU: chained trivial 1-warp kernels in a CUDA graph, timed by the ruler's timer (Kineto, `GPU_FORCE_QUEUE_PROFILING=1`) and by the bare replay's wall clock, eager launches by the host clock] the reading of the ruler's timer grows 4.062 µs per added kernel (Kineto sum 3.902), a bare replay 1.815 µs (grid 1) and 1.844 µs (grid 256); two chained kernels read 8.246 µs on the ruler's timer; eager host time 1.004 µs per tensor argument, while the ruler's timer reads 4.162–4.178 µs for kernels with 1, 8 and 32 tensors; the repeats, with and without queue profiling forced: the ruler's timer 4.045–4.082 µs per kernel, bare replay 1.766–1.771 µs, two chained kernels 8.25–8.40 µs (toy kernels)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush), speedup over the baseline of §1] Qwen3.5 GDN prefill, speedups per size as in §8, from five runs: D 1024/1 2.423, D 512/1 2.638 and 1024/2 1.889, RSUM b 16384/2 at `max_seq_len` 8192 1.339 in the first; RSUM b 16384/2 at `max_seq_len` 10000 1.444, MAP 10000/1 1.188, CKPT 1025/1 2.256, RSUM b 16384/1 1.741, RSUM a 5000/1 1.199 and 15000/3 1.198, MAP 8192/1 1.193, SEQ16 b 15361/8 1.454 and 16384/8 1.475, CKPT 2048/1 2.092 in the second; D 512/2 2.629 in the third; SEQ32L 2049/2 1.374 and 4096/2 1.452 in the fourth; SEQ32G 4097/3 1.029 and 8192/4 1.424, SEQ16 a 8193/5 0.997 and 15360/8 1.473 in the fifth; Qwen3-Next GDN prefill, one run, source / twin: snapshot scan 1024/1 1.573, 2048/2 1.434; multi-schedule 3072/3 1.592 / 1.554, 4096/4 1.504 / 1.501, 8192/8 1.490 / 1.484, 12288/12 1.288 / 1.282, 16384/16 1.463 / 1.460; compact factors 13312/13 1.232 / 1.233, 15360/15 1.328 / 1.329; multi-schedule 4096/1 1.718 / 1.719, 5120/1 1.727 / 1.741, 10240/2 1.308 / 1.311; reverse summaries 16384/4 1.294 / 1.283
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a register-operand loop of one MFMA shape per kernel on all CUs] BF16 `16x16x32` 2447–2468 TFLOP/s, fp32 `16x16x4` 155.2–156.1 TFLOP/s, 15.71–15.84× (Gluon probe kernel)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the prefill graph capture N=3), the ruler (Kineto) and its accuracy check with poisoned scratch, on the kernels named and on all 26 GDN prefill kernels; JIT binaries counted around a CUDA-graph capture (relaxed mode); the sglang integration of the prefill kernels called with mocked sglang layers] a copy of the 8-row kernel that skips the `scales` store of odd rows: a numeric mismatch at the first captured call, 64 non-finite mismatches in `scales`; the unmodified kernel: no finding; the 16-row kernel with the pool size as a `gl.constexpr`: 1, 2, 3, 4 binaries after pool sizes 33, 34, 35 and, under capture, 36; with a runtime pool size 1, 1, 1, 1; no capture error; the 26 prefill kernels, each with the fresh-state zeroing kernel of §7: all timed (capture under `capture_error_mode='global'`, replay with new inputs), no capture, accuracy or mutation finding, exit 0; the mocked Qwen3.5 and Qwen3-Next prefill integrations ran eager, declined the call under capture and ran eager again (call counters 1, 1, 2)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, kernels compiled for gfx950, VGPRs, waves per SIMD and instructions read from the `.amdgcn`; probes and the kernels run on the GPU against fp64, torch or the op's reference; one A/B on the ruler (Kineto) of 4 rounds] the Qwen3-Next template, state load early against late: +7 VGPRs at 1 row (65 as built), 0 at 32 (160), +77 at 128, +12 at 256, no spills; accumulate against recompute form in its fused-heads path: 138 against 134 VGPRs at 16 rows, 131 against 132 at 64, 3 waves per SIMD, no spills; at 32 rows the late state load 10.28 µs against 8.39 µs early, 160 VGPRs each (speedup 3.18 → 2.58; the other 8 sizes 0.997–1.006); 64 × 64 tiles, 4 waves: only (transposed, `[4, 1]`, A) and (not transposed, `[1, 4]`, B) at `k_width = 4` pass `assert_trivial`; SEQ16's 64 × 128 `[4, 1]` state: direct 8 `ds_write_b128` + 8 `ds_read_b128`, 16384 B, relabeled no LDS, 32 `v_mfma_f32_16x16x4_f32`; 2^20 random BF16 pairs with exponents within ±63: every fp32 product equals the fp64 one; 16×32 @ 32×16 tiles (4194304 elements), the fp32 operand split into BF16 terms: equal to the correctly rounded BF16 in 58.2% (high term), 99.76% (two RNE terms), 100% (RTZ, RTZ, RNE); 10000 chunks of 64 tokens, log-decays uniform in [−6, 0]: the prefix ratio NaN at 4,242,274 and 0 at 4,179,454 of 14,078,262 entries whose fp64 value is a normal fp32, a masked add-scan and one exponential within 3.76e-6 relative; padded rows of the 2-row and 8-row kernels: codes zero-valued, about half of the bytes 0x80, every scale 0x2a7b5124 = 2.23214296e-13; the Qwen3-Next snapshot-scan kernel within the accuracy bounds at 128 sequences, at 129 normalized excess 161, with eight halvings within them at 129; one recurrence step on a random 128 × 128 fp32 state with decay 1 and β 0: no bit changed, v NaN at rows 3 and 17 made those rows NaN; fp32 `.to(float8e4nv)`, `.to(float8e5)` and an fp32 store into an e4m3 pointer: one MODE bit-23 write (value 1) at instruction 6, before the first VALU; the 2-row kernel's norm and quant kernel: bit 23 set at instruction 6, before its first `v_cvt_pk_bf16_f32` (instruction 173); with the bit set fp32 → BF16 of finite overflowing values 0x7F7F/0xFF7F and of Inf 0x7F80/0xFF80, with it clear 0x7F80/0xFF80; the Qwen3-Next 1-row kernel's IEEE BF16 rounding next to a Triton fp8 store: no bit mismatch against torch on 60416 values; the template's config rows: IEEE fix-up at 1 row, native convert at 2, 4, 8 and 32, neither at 16, 64, 128 and 256; 16 re-splits of `cu_seqlens` at the 8 multi-sequence prefill sizes with unequal lengths changed no grid; 12000 random ragged batches: chunk slots distinct and below `cdiv(m, BT) + batch`; fp32 `torch.empty` scratch per call at the 8–16K-token summary sizes 173.1 (RSUM a, 15000/3) to 294.0 MB (MAP, 10000/1), MAP's factors there 246.2 MB and maps 35.7 MB (Qwen3.5 and Qwen3-Next GDN kernels; probe kernels)
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto), 4 alternated rounds per arm on one GPU, A = the Qwen3-Next template, B = a copy whose 16- and 64-row configs get `waves_per_eu=4`] B takes 1.598 and 1.603× (16 rows) and 1.595 and 1.629× (64 rows) as long as A (speedup ratio 0.62 and 0.62 at 16 rows, 0.63 and 0.61 at 64), both B kernels at 128 VGPRs with 9 and 20 spilled, 2.6% and 5.3% more instructions
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler (Kineto) with its accuracy check, on the Qwen3.5 prefill kernels, modified copies and kernels run at another kernel's size, 4 rounds per arm alternated, time = the median kernel-side call time; compiles for gfx950 read from the `.amdgcn`; values given first run / second] 2048/1: CKPT 107.3 / 106.9 µs, RSUM b run at that size 214.2 / 212.9 µs; SEQ16 b over MAP at 8192/1 2.712 / 2.708×, over RSUM b at 16384/1 3.977 / 3.968×; mean call time, the size's own kernel against another design's kernel run there (the transplanted kernels' accuracy not checked): 1024/1 D 67.4 / 67.2 against CKPT 68.3 / 67.9 µs, 4096/2 SEQ32L 193.7 / 192.9 against SEQ16 b 374.5 / 375.5 µs, 8192/1 MAP 495.3 / 497.2 against RSUM b 363.9 / 366.0 µs, 16384/8 SEQ16 b 507.4 / 507.1 against RSUM 651.1 / 652.3 µs; t(4097/3)/t(8192/4) 0.974 / 0.974 (SEQ32G), t(8193/5)/t(15360/8) 0.855 / 0.856 (SEQ16 a), work ratios 0.50 and 0.53; the other value strip, BV 16 at 4097/3 1.317 / 1.317× and BV 32 at 8193/5 1.153 / 1.153× the kernel's own time; SEQ16 b at 16384/8, B/A per pair: next chunk's loads after the math (218 against 222 VGPRs) 1.0196, 1.0211, 1.0199, 1.0233 / 1.0223, 1.0242, 1.0224, 1.0231; CKPT at 2048/1, B/A call time per pair: one 128-deep chain (576 MFMAs, 108 against 114 VGPRs) 1.0453, 1.0405, 1.0313, 1.0459 / 1.0386, 1.0426, 1.0426, 1.0421; unroll 1 (64 MFMAs against 576) 1.0675–1.0694 / 1.0629–1.0701; `iterative-ilp` (present in A's LLVM IR) removed 1.1183–1.1334 / 1.1224–1.1294; masked branch forced 1.0237, 1.0166, 1.0124, 1.0202 / 1.0087, 1.0158, 1.0144, 1.0113 (9 dwordx4 and 27 ushort loads, 58 VGPRs in both arms); speedups D 2.646 / 2.654 at 512/1 and 1.913 / 1.906 at 1024/2; SEQ32L at 4096/2: K Kᵀ and Q Kᵀ in each value head (the chunk-factor kernel 160 against 136 MFMAs, 254 against 170 VGPRs), accuracy passed, B/A 0.9777, 1.0235, 1.0225, 1.0221 / 1.0173, 1.0236, 1.0233, 1.0210 (means 1.011 / 1.021); the zero blocks multiplied too (184 against 136 MFMAs, 182 against 170 VGPRs) 0.9655, 1.0063, 1.0060, 1.0077 / 1.0005, 1.0059, 1.0062, 1.0017; SEQ32G at 4097/3 with zeros stored into the packed q/k scratch's tail rows and unmasked loads: builder 24 `global_load_dwordx4` and 3 ushort loads, 190 VGPRs, no spill, against 0, 195 and 256 + 64 spilled, `waves_per_eu` 2 in both, accuracy passed in every B run, B/A 0.8957, 0.8965, 0.9024, 0.8965 / 0.8966, 0.8957, 0.8983, 0.8950 (Qwen3.5 GDN prefill kernels)
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compiled without a GPU: 38 fp8 cast variants and 7 controls, MODE writes read from the `.amdgcn`] each of the 38 E4M3FN/E5M2 casts from fp32, fp16 and bf16 (default and rtne `.to`, E5M2 rtz from fp32 and fp16, an implicit cast in `gl.store`, an explicit cast then `buffer_store`, a runtime branch) wrote MODE.FP16_OVFL = 1 once, before the first VALU of the function holding the cast: the kernel when inlined, the callee in the six noinline variants; no later setreg; a direct wider-value `buffer_store` and E4M3FN rtz did not compile; the seven controls (upcast, bitcast, MFMA, asm, BF16) wrote no MODE (toy Gluon kernels)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 study of 5 sizes, 16 adjacent pairs (8 AB, 8 BA) per comparison, eager single calls timed by device events (host enqueue and allocation gaps included), 99.5% bootstrap intervals per comparison with A/A guards] sizes (tokens, sequences, max_seq_len) (512, 1, 512), (1024, 2, 512), (512, 2, 256), (1024, 1, 1024), (1025, 1, 1025); D, CKPT, RSUM b, MAP, SEQ32L, each on its own host branch without tuning: all 25 size-arms passed the accuracy bounds against an fp64 sequential reference on every full mutable tensor (2 seeds or state modes × 2 scratch and output poisons, 500 comparisons), unindexed pool slots untouched, outputs independent of the poison; two-sequence inputs of equal length only; of 35 A/B comparisons, D and CKPT each faster than RSUM and MAP at all five sizes, CKPT faster than D at all five, CKPT against SEQ32L unresolved at the second and third (Qwen3.5 GDN prefill kernels)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compiled without a GPU: 7 four-wave builds; an earlier sweep of 432 builds, compiled twice] the `16x16x4` accumulator as the A operand at `k_width = 1`: two transpositions and 16 KiB of LDS at 128 × 32, transposed or not; the transposed `32x32x2` accumulator at 256 × 64: one, no LDS, 32 permlane32 instructions; untransposed: four, 64 KiB of LDS; in the sweep, conversions stayed in-wave whenever fewer than two transpositions were needed and the warps did not change (toy Gluon kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 8 balanced repeat clusters] a 256-step chain of products on 64 × 16 fp32 tiles, 4 waves, 16 programs per CU: `k_width = 4` operands 337.2 µs against 256.8 µs with the direct `k_width = 1` conversion (1.313×), values correct, largest relative error 2.587e-6 (toy Gluon kernel)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a one-row Triton toy, 16 key heads × 4 tile CTAs (4-tap conv, SiLU, L2 norm), outputs compared; CUDA-graph replay time and the ruler's timer (Kineto)] recompute over staged replay time 0.709, 0.693 and 0.775 in three runs, 1.014 in the fourth (9.967 against 9.832 µs, relative L2 difference of the outputs 0); on the ruler's timer 0.589–0.612 in all four (5.117 against 8.691 µs in the fourth) (toy kernel)
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 5 rounds per arm, median of the per-round ratios; the ruler's timer (tracer) and a cold-state CUDA-graph replay] Qwen3.5 decode, time ratios (timer / replay): the 2-row kernel with whole-head value tiles over its 16-row tiles 1.071 / 1.093 at 8 rows, 0.870 / 0.866 at 16
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, CUDA-graph replay, 7 rounds, median of the per-round ratios] E23's 256-step chain, `k_width = 4` over direct `k_width = 1` time: at 4 programs per CU 0.543–0.890 in all five tile and wave shapes; 1 wave 32 × 16 0.543, 0.708, 0.803 at 4, 8 and 16 programs per CU (toy Gluon kernel)
- E27 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, per-kernel times on the ruler's timer (tracer), 5 rounds per arm, medians] Qwen3.5 decode, the kernel against the five-call baseline, a trivial kernel 4.26 µs: 2 rows, 2 launches against 5, ratio 2.486, launch floors 0.959 and 0.966 of each side's time; 16 rows floors 0.797 and 0.800
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, CUDA graph of 10 launches per arm, 7 rounds rotated, an arm's GB/s over the same round's unhinted arm, median] fp32 Gluon stream probes at 256 MiB, 1 GiB and 4 GiB, one range per program or grid-stride: hinted loads 1.064–1.132 at 1 and 4 GiB, 0.965–1.012 at 256 MiB; `.cs` and `.wt` stores 0.822–1.178; every output checked (probe kernels)
- E29 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush) with its accuracy check, each output against its error bound] the run of E4 and of E11's Qwen3-Next values: accuracy passed at all 44 sizes of the 20 Qwen3-Next GDN kernels, 20 sizes of the 9 decode kernels and 24 of the 11 prefill kernels
- S11 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:467 `waves_per_eu` N becomes `amdgpu-waves-per-eu` = "N,N" (:462-468)
- S16 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MemoryOpToLLVM.cpp:719 a barrier on local and global spaces becomes release fence, `s_barrier`, acquire fence (:719-736); TritonGPUToLLVM.cpp:113 Membar analysis runs before lowering (:113-115)
- S18 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp:492 buffer-op `.cs` sets sc0 and nt; pointer loads and stores get only the nontemporal flag for `.cs` (:305-336)
- S19 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/BufferOpsEmitter.cpp:104 `num_records` INT_MAX − 1 bytes; element offset times element size in 32 bits and masked lanes selected to an out-of-range offset :282-283
- S20 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ElementwiseOpToLLVM.cpp:433 `ClampFOp` lowers to `ROCDL::FMed3Op` (:433-451)
- S21 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp:2470 an fp8 destination type sets the FP8 clamping attribute on the function (:2470-2484); ElementwiseOpToLLVM.cpp:468-498 `adjustModeRegister` then inserts `llvm.amdgcn.s.setreg` of MODE bit 23 = 1 at the function entry, called from TritonGPUToLLVM.cpp:250
- S37 hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md:81 Table 28: F32 16x16x4 32 cycles; BF16 16x16x32 16 cycles at :101
- S38 triton-lang/triton@c01b677:lib/Analysis/Utility.cpp:1096 a gather is warp-local only if no warp or block basis touches the gather axis; :1311-1321 `cvtNeedsWarpShuffle`: fewer than two mixed transpositions; :526-531 `ScanLoweringHelper::isSupported` accepts only a blocked encoding; otherwise lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp:474 emits "TODO: unsupported scan layout"
- S39 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/slice.py:12 `gl.amd.slice`: register-only slice, no cross-thread movement (:12-23)
- S40 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/__init__.py:12 the cdna4 module re-exports `buffer_load`, `buffer_store` and `mfma` (:12-18)
- S42 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:245 `assert_trivial` raises "layout conversion from … is not trivial" with both linear layouts unless the conversion is trivial (:245-248)
- S43 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertLayoutOpToLLVM.cpp:44 permlane swap only for exactly one (register, lane 4 or 5) transposition or a 3-cycle through lanes 4 and 5 (:44-87)
- S45 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/MaskedOpsToLLVM.cpp:81 a mask that is not constant true becomes a conditional branch around the load (:81-104)
