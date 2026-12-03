---
title: "Sparse MLA of sglang's DSA backend with one query token per sequence, 8 heads, fp8 q and 576-byte KV rows, top-2048, at 32, 128 and 256 tokens — a wave-private buffer-to-LDS ring feeds fp8 MFMAs; 8, 2 or 1 splits per token, merged inside the launch by the last split to arrive"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["tokens 32", "tokens 128", "tokens 256"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over sglang's triton_sparse_mla_decode_splitk, one-sided lower bound of the per-round time ratio, per size, measured on an earlier build of this kernel", value: "1.642 / 1.592 / 1.265 at 32 / 128 / 256 tokens", gpu: "MI355X", workload: "8 heads, fp8 q (tokens, 8, 576) and KV pool (slots, 576), top-2048, bf16 output (tokens, 8, 512); (n_tokens, n_slots) = (32, 65536), (128, 262144), (256, 524288)", date: "2026-11-09"}
  - {metric: "speedup over the older Triton (Gluon) kernel of the same op (the yardstick at 256 tokens; at 32 and 128 tokens a newer Gluon kernel is faster than it), same run, one-sided lower bound per size, measured on an earlier build of this kernel", value: "1.536 / 1.319 / 1.198 at 32 / 128 / 256 tokens", gpu: "MI355X", workload: "the same three sizes", date: "2026-11-09"}
  - {metric: "speedup over sglang's triton_sparse_mla_decode_splitk, as stored with the kernel in its delivered form, one run", value: "1.677 / 1.589 / 1.237 at 32 / 128 / 256 tokens", gpu: "MI355X", workload: "the same operands and three sizes, sm_scale 0.0625", date: "2026-12"}
---

# Sparse MLA decode for sglang's DSA backend, 8 heads: one launch, splits merged by the last to arrive

One FlyDSL kernel for the sparse MLA decode of sglang's DSA backend at 8 heads (GLM-5.2, TP8), built for three
sizes. The padded DeepSeek-V4 pool at 64 heads is another op: [mla_sparse_fp8_kv_pool.md](mla_sparse_fp8_kv_pool.md).

| File under `sources/dsa_sparse_mla_8_heads/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, 8 heads, key dim 576, the top 2048 keys; 32, 128 and 256 tokens over pools of 65536–524288 slots | 816 |

## Applies when

- Row-major q (tokens, 8, 576) and pool (n_slots, 576) float8_e4m3fn, unscaled (512 latent + 64 RoPE values); top-k
  (tokens, 2048) int32, distinct, −1 for none; `sm_scale` fp32; output (tokens, 8, 512) bf16, 0 for a token that reads
  no row. Bit-identical runs; SQNR ≥ 20 dB.
- (n_tokens, n_slots) = (32, 65536), (128, 262144), (256, 524288), `sm_scale` 0.0625. Compiled per token count; the
  pool size is a launch argument, but only pools of tokens × 2048 rows were timed. The same kernel serves the steps of
  speculative decoding at 18–48 tokens: [dsa_sparse_mla_speculative_steps.md](dsa_sparse_mla_speculative_steps.md).
- Not covered: sglang's other 33 padded TP8 decode sizes and 16 heads (Gluon kernels;
  [dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md)); another top-k or head count; a q that is not one
  contiguous (tokens, heads, 576) view.
- Yardstick: the faster of sglang 0.5.22's `triton_sparse_mla_decode_splitk` and the fastest Gluon kernel of the op.
  The newer Gluon kernels (fp8 q read directly) measured 1.226 and 1.343 over the baseline at 32 and 128 tokens and
  0.99 at 256, in a separate run of § Result's ruler *(field, E5)*; the older ones beat the baseline at all three in a repeat *(field, E6)*. So the yardstick
  is the newer Gluon kernel at 32 and 128 tokens, the older one at 256.

## Counter-signals

- **32 and 128 tokens: no paired timing against the yardstick.** Only the ratio of medians, 1.34 and 1.19, estimated
  (§ Result); at 32 tokens the newer Gluon kernel splits 8 ways too but merges in a second launch, and the producers
  differ, so the 1.34 is not the merge's alone. Time the newer Gluon kernel beside this one first.
- **32 tokens is far from bandwidth:** 3.1 TB/s against 5.5 and 6.4 at 128 and 256 (rows × 576 B over the median,
  estimated; shared rows may hit in cache) at 2 chunks a wave (`../attention/split_kv.md` §6).
- **256 tokens: the margin owes nothing to the merge.** Both this kernel and the older Gluon kernel run one workgroup
  a token unsplit; the 1.198 comes from the producer and from the bf16 copy of q the Gluon kernel launches first.
- **Pool sizes timed are tied to the token count.** Compiled once per `n_tokens`; `sm_scale · log2 e`, the pool's
  bytes and the key sort's bucket shift are launch arguments (`../gemm/autotune.md` §5). A bucket is the smallest power
  of two of slots covering the pool in 16 or 64 buckets, so other pools leave the last buckets short or empty. Speed at
  serving pool sizes, and on overlapping (non-uniform) top-k sets, is not measured (`../attention/split_kv.md` §7).
- **Half of every MFMA is padding:** 8 heads fill 8 of 16 MFMA columns of both GEMMs.
- **P·V is on the legacy fp8 MFMA** (the bf16 cycle count for the same K, `../attention/mfma_layout.md` §8); only QK's
  latent part uses the wide-K form. P is scaled by 2^8 before fp8, so a weight keeps a normal e4m3 value down to 2^−14
  of the running max and rounds to zero under about 2^−18 (unscaled: 2^−6 and 2^−10). An input where a wave's other
  keys score about 12.5 or more below one key whose latent values are zero misses 20 dB: about 12 dB at a gap of 12, 0
  dB from 13 (estimated, CPU model). sglang's kernel multiplies P by 448 and meets the same limit within 1.75×.
- **Measured on an earlier build.** All this page's times, bounds and stress results are of an earlier build; the
  kernel differs in P's 2^8 scale and in the launch arguments above. At the three pools the bucket width is unchanged
  (16384 slots at 128 tokens, 8192 at 256). The delivered form has one stored run: 1.677, 1.589, 1.237, times 11.9,
  27.7, 48.4 µs, within 3% of the earlier medians *(field, E7)*; the stress runs were not repeated on it. FlyDSL 0.3.2
  only, pinned over the image's 0.3.4.1 (`../pitfalls/measured_a_different_build.md`).
- **The merge under stress:** byte-equal to the call alone on 16- and 64-CU streams, beside a second call, in a
  replayed graph, 20 tries each, no hang *(field, E2)*; two calls on two streams, unrestricted and on the same 64 CUs,
  none differing *(field, E4)*. Nothing beyond two concurrent calls, no other resident kernel. No workgroup waits for
  another (`../attention/split_kv.md` §2); each call gets its own `torch.empty` partials and arrival words. The merge
  crosses XCDs only at 32 tokens (`../attention/grid_dispatch.md` §2); at 128 the two splits are workgroups t and t + 128.
- **Workspace reuse, tested for the op alone.** Arrival words are not cleared, so ownership rests on the tag, and every
  split of the next launch takes the compare-swap path. Storing zero once a word is complete, as the 16-head kernel
  does, was 1.7–2.1% faster at 1 token and level at 32 and 256 there ([dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md),
  its E5); an 8-head decode timed with it on FlyDSL 0.5.0: 1.020, 1.013, 1.002, 1.000 at 1, 8, 32, 128 tokens, no
  difference (`../attention/split_kv.md` §3, its E67). One graph per size replayed 24 times over three input sets
  matched eager calls *(field, E3)*; inside a model's graph (pool memory written by other kernels) not run.
- **Two queues can share a tag:** equal tags when the dispatch-id difference is δ = (b − a) · H2 · H1⁻¹ mod 2^56 for
  queue addresses a, b; a flag buffer moved between such queues would merge early with no error. Not checked: δ for
  ROCm's queues, δ = 0 cases (a queue recreated at one address; a graph replayed on another stream), and whether
  `llvm.amdgcn.queue.ptr` is non-zero and distinct per queue on this build.
- **Cross-XCD visibility rests on `SC1` scope bits, not fences** (clean across XCDs in another decode kernel,
  `../attention/split_kv.md` §2, its E64; the ISA does not say which L2 case gfx950 is,
  `../hardware/gfx950/memory_and_sync.md` §2). The flush and the graph test's copies mean no test here is known to
  have left a stale partial line in an XCD's L2.

## Mechanism

**Grid:** 4 waves a workgroup; splits per token keep the grid at 256 workgroups, one per CU, one round (148–156 KiB
of LDS a workgroup).

| Size | splits per token | keys per wave | 32-key chunks per wave | split merge |
|---|---|---|---|---|
| 32 tokens | 8 | 64 | 2 | in the launch, across XCDs |
| 128 tokens | 2 | 256 | 8 | in the launch |
| 256 tokens | 1 | 512 | 16 | none |

Features switch by split count at compile time (`kernel_1.py` from line 106): split-fastest workgroup order and a
two-half last chunk at 8 splits; the key sort, ballot validity and `SC1` gathers at 2 and 1; `v_readlane` addressing,
a peeled first chunk and side-by-side maxima and sums at 2; all of a chunk's `ds_bpermute`s in flight at 1.

```python
    SORT = S <= 2  # each wave reorders its keys by pool bucket, so every CU sweeps the pool in the same order
```

**DMA ring.** Two slots; each wave owns a 32-row region of each, rows pitched 592 B (576 + 16: a K or Vᵀ read's rows
start in distinct bank groups; `RP`, line 21). A chunk is 18 `buffer_load … lds` of 16 B a lane plus a 19th on 32
lanes, filling the region in byte order (`../attention/split_kv.md` §7); a lane on a row's pad gets an offset past the
pool, so the buffer returns zeros and fetches nothing (line 212; `../hardware/gfx950/memory_and_sync.md` §2–3). Rows
come by `ds_bpermute`, or `v_readlane` from the third chunk at 2 splits; index −1 reads row 0 scored −inf. Chunks 0
and 1 go first (line 496); chunk c computes while c + 1 lands, and once c's slot reads have returned
(`s_waitcnt lgkmcnt(0)`, line 410) the DMA of c + 2 goes out before the last 16 P·V MFMAs. No workgroup barrier in
the loop: each wave waits on its own `vmcnt`.

```python
                offs.append((col < fx.Int32(D)).select(ri * D + col, fx.Int32(pool_bytes)))
```

**Key sort** (128, 256 tokens): each wave counting-sorts its keys by pool bucket (16 or 64), chunk 0's keys first, so
every CU sweeps the pool in the same order; fixed by the indices, so bitwise. Not measured apart.

**fp8 MFMAs and the softmax.** q stays in registers as fp8 (B operand, heads on lanes 0–7 of each 16-lane group). Per
16-key tile: 4 `mfma_scale_f32_16x16x128_f8f6f4` (unit scales) over the latent values and 2
`mfma_f32_16x16x32_fp8_fp8` over RoPE. Row max in-lane plus two `shuffle_xor` (`../attention/mfma_layout.md` §4); the
rescale runs only when a ballot shows a new max (`../attention/softmax.md` §6.3). P = exp2(s − (m − 8)), summed fp32,
packed to fp8 for P·V (32 `mfma_f32_16x16x32_fp8_fp8` a chunk, Vᵀ by `ds_read_tr8_b64` from the same ring rows,
16 reads — 28 at 2 splits — issued before the softmax). Nothing goes to bf16; the older Gluon kernels copy q to bf16
in a launch first. **Workgroup merge:** the 4 waves combine in wave order through LDS; at 256 tokens that is the
output, stored `SC1`.

**Split merge inside the launch** (32, 128 tokens). Wave w holds heads 2w, 2w + 1; each (token, wave) has a 64-bit
arrival word on its own 128-byte line: low byte the mask of splits that published, the other 56 bits the launch's tag,
`dispatch.id` · H1 + queue address · H2 (odd H1, H2), so on one queue two dispatches share a tag only 2^56 apart
(`kernel_1.py` from line 32; tag at line 619).

1. Each wave loads its word (`SC1`), then stores its heads' normalized bf16 partials and (max, sum) write-through.
2. If the word carries this tag and every other split's bit, the wave merges at once and does not publish.
3. Otherwise `vmcnt(0)` (the release; no fence, no barrier), then one 64-bit atomic OR of (tag | its bit); the wave
   whose OR completes the mask merges.
4. A word with another launch's tag is claimed by one 64-bit compare-swap; a failed swap means a partner claimed it,
   and the wave ORs as in 3.
5. The merge issues all its `SC1` loads at once and weighs the splits in index order, so the bits do not depend on
   which split merges.

```python
            tagok = ((w_lo & fx.Int32(~MMASK)) == tag_lo) & (w_hi == tag_hi)
            fast = (have | mybit) == full
                rocdl.s_waitcnt(vmcnt=0)  # the partials have landed before this split's bit says so
```

No loop polls, nothing sleeps; a merge is one round of loads by one wave. `../attention/split_kv.md` §3 measured a
"last workgroup reduces" fold losing where the reduce was a loop of dependent round trips or sat on a 16-head
producer's registers; here the merge was not measured apart.

## Result

One run, MI355X, FlyDSL 0.3.2, the earlier build: CUDA-graph replays with a 1 GiB flush before each call, 16 rounds in
a seeded order; one-sided Student-t lower bound (α 0.025) of the geometric mean of per-round ratios; medians of 16
rounds *(field, E1)*. Accuracy passed at all sizes.

| Size | this kernel | baseline | older Gluon | newer Gluon | bound over baseline / older Gluon | newer Gluon's bounds over baseline / older |
|---|---|---|---|---|---|---|
| 32 tokens | 12.04 µs | 19.79 µs | 18.50 µs | 16.15 µs | 1.642 / 1.536 | 1.224 / 1.143 |
| 128 tokens | 27.63 µs | 44.02 µs | 36.46 µs | 32.89 µs | 1.592 / 1.319 | 1.336 / 1.113 |
| 256 tokens | 47.36 µs | 59.98 µs | 56.80 µs | 61.59 µs | 1.265 / 1.198 | 0.979 / 0.925 |

| Size | older Gluon kernel | newer Gluon kernel | this kernel |
|---|---|---|---|
| 32 tokens | q copied to bf16; 16 splits; merge launch | 8 splits; merge launch | 8 splits; merged in the launch |
| 128 tokens | q copied to bf16; 2 splits; merge launch | 4 splits; merge launch | 2 splits; merged in the launch |
| 256 tokens | q copied to bf16; one workgroup per token | 2 splits; merge launch | one workgroup per token |

No ablation separates the merge, the ring, the fp8 q or the key sort.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=1, one-sided Student-t lower bound of the geometric mean of the per-round time ratios, 16 rounds per size of CUDA-graph replays with a 1 GiB read flush before each call, every participant timed once per round in a seeded order] one session on one GPU: the earlier build of this kernel and the two newer Gluon kernels, each paired with the baseline (sglang 0.5.22's `triton_sparse_mla_decode_splitk`) and with the older Gluon kernel of its size; medians of 16 rounds and lower bounds, this kernel / baseline / older Gluon kernel: 32 tokens 12.037 / 19.786 / 18.500 µs, bounds 1.642 and 1.536; 128 tokens 27.625 / 44.020 / 36.465 µs, 1.592 and 1.319; 256 tokens 47.363 / 59.979 / 56.798 µs, 1.265 and 1.198; the older Gluon kernels: three, one per size; the newer Gluon kernel for 32 tokens 16.151 µs, bounds over the baseline / the older Gluon kernel 1.224 / 1.143; the newer Gluon kernel for 128 and 256 tokens at 128 tokens 32.895 µs, 1.336 / 1.113, at 256 tokens 61.587 µs, 0.979 / 0.925, slower than both; all six accuracy passed, worst violation fraction 0.0
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=20, stress runs of the earlier build of this kernel, each try byte-compared with the call alone, on the timing inputs] at each of the three sizes: on a 16-CU stream, on a 64-CU stream, beside a second call on the same inputs, and in a graph replayed with the same inputs, 20 tries each, 0 differ, no hang
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=24, one captured graph per size, three input sets with differing outputs copied into its buffers in turn, each replay byte-compared with an eager call on the same inputs] the earlier build of this kernel: 24 replays at each of the three sizes, 0 differ
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=20, two calls at once on two streams, each on its own input set and outputs, each byte-compared with an eager call alone] the earlier build of this kernel, at each of the three sizes, with the two streams unrestricted and with both on the same first 64 CUs, 20 tries each, 0 differ
- E5 [2026-11, gfx950, Gluon, N=1, a separate run of the ruler of E1] speedups over the baseline of the newer Gluon kernels: the one for 32 tokens at (32, 65536) 1.226; the one for 128 and 256 tokens at (128, 262144) 1.343 and at (256, 524288) 0.99; accuracy passed
- E6 [2026-11, gfx950, Gluon, N=1, a repeat measurement, ruler not stated in the record] speedups over the baseline of the three older Gluon kernels: at (32, 65536) 1.062, at (128, 262144) 1.196, at (256, 524288) 1.05; accuracy passed
- E7 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over sglang's `triton_sparse_mla_decode_splitk` and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] the kernel as delivered (`kernel_1.py`), `sm_scale` 0.0625; (tokens, slots): speedup (µs): (32, 65536): 1.677 (11.9); (128, 262144): 1.589 (27.7); (256, 524288): 1.237 (48.4); the accuracy check stored with every size reads passed
