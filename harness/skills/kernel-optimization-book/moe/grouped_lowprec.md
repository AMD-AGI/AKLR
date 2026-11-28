---
title: "Grouped GEMM — fp8 tensorwise, MXFP8 and MXFP4"
kind: topic
lever: grouped_lowprec
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp8, mxfp4]
regimes: ["M split per group", transposed-operand, variable-k, skew, fused-epilogue, quantization]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose evidence lines end with a check: kernel or call time in a CUDA graph with the cache flushed, every check run again on a second GPU); the repack bullets of §2, the metadata prologue of §5 and the Unverified records are field records, each with its N under Evidence; the layout rules of §1, §3, §4, §6 and §10 are read from Primus-Turbo's source"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_glu_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_glu_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_glu_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/pytorch/ops/grouped_gemm_fp8.py
---

# Low precision in a grouped GEMM

> What fp8 with per-tensor scales, MXFP8 and MXFP4 add to a grouped GEMM: per-group scale tensors and their
> preshuffle, scale packing, scale delivery, quantization cost, padding, the C store, and GLU/dGLU fusion. The
> scale and MFMA mechanics that are the same as in a dense GEMM are in `../gemm/datapath.md` §11 and
> `../gemm/mainloop.md` §5–§6 and are not repeated. "FP8", "MX8", "MX4", "FP8G", "MX8G", "MX4G" are
> Primus-Turbo's `grouped_gemm_{fp8,mxfp8,mxfp4}{,_glu}_kernel.py` under `primus_turbo/flydsl/grouped_gemm/` and
> "OPS8" its `pytorch/ops/grouped_gemm_fp8.py`, at main `ca1fdd67`.
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use
> them for direction and order of magnitude, not as targets.

## Route here when
- You add fp8 or MX formats to a grouped kernel, or a quantized grouped kernel is slower than its bf16 or
  tensorwise sibling.
- A scale preshuffle, quantizer or padding kernel shows up next to the GEMM in a trace.
- You are choosing the C store or cache policy for grouped outputs, or fusing a gated activation.
- A MoE expert GEMM with fp8 or MX operands: the activations' per-call quantization and scales, the NT scale
  layout, the gate/up activation in stage 1's epilogue (the sort-side kernels: `grouped_sorted_tokens.md` §7).

## 1. What the group dimension adds
- **Tensorwise fp8**: two scalars per GEMM, applied once in the epilogue (`a_scale * b_scale`); nothing per group.
- **MX**: E8M0 scales per 32 contraction elements and per group. The quantizer pads each group to the scale
  granule, so the kernel reads through a padded offset table and writes through a tight one: MX8 takes
  `group_offs` (padded read) and `group_offs_out` (tight write, MX8:1244-1247). Its preshuffle stages each group
  into its own 64-row slabs so a 32-aligned group base needs no 64-alignment from the quantizer (MX8:263-264).
- **MX dgrad runs as NT on a column-quantized weight** (OPS8:806): the preshuffled block scale of B is "only
  walkable by the NT addressing" (MX4G:21-23). Tensorwise dgrad stays NN with transpose reads.
- **MX wgrad takes column-quantized operands `[OUT, M_total]`**; K tails then need a run-time guard
  (`grouped_variable_k.md` §3).
- **Quantization runs every call for activations and gradients.** Weights quantize once per weight update, and
  every call until the next update reuses them (the backward reuses the forward's); a benchmark that passes
  high-precision weights re-quantizes them per call and times the quantizer, not the kernel. The weight bytes set
  that price, not the tokens. *(field, E1)* On FlyDSL MXFP4 fused MoE kernels, quantizing bf16 w1 and w2 to MXFP4
  every call added 695–711 µs at 32 experts × model dim 4096 × inter dim 4096 (3 GiB of bf16 weights) and
  1389–1394 µs at 513 experts × 4096 × 512 (6 GiB), at 8–65536 tokens alike; the call then took 52.8× the time
  of the call on pre-quantized weights at 8 tokens, 5.8× at 512, 5.0× at 4096, 2.6× at 32768 and 2.0× at 65536
  (32 experts), 17.0× at 16 tokens and 6.4× at 160 (513 experts). That per-call arm left out the weight
  preshuffle, so a real per-call path costs more. For a new shape, estimate the per-call cost as the bf16 weight
  bytes / ~4.6 TB/s (about 0.23 µs per MiB) and set it against the kernel time.

## 2. The scale preshuffle is a per-call helper kernel
Scales arrive per call (activations, gradients), so the repack into the MFMA layout runs every call. Launch it
from the GEMM's host launcher, so the pair costs one launcher call and runs in stream order (MX8:1101-1120;
`../gemm/datapath.md` §11). Then find out what bounds it.
- **E8M0 repack (MXFP8) is dispatch- and latency-bound.** *(field, E2)* On the measured build it took 0.8–1.5% of the
  call's wall time at an effective 2.6–2.9 TB/s, a third of HBM bandwidth. *(field, E3)* Only cutting the workgroup count
  paid: one workgroup taking two 64-row slabs halved the A-side workgroups, +1.04% on the scored total, 0.45 points
  of it from a change of machine; a palindrome probe of the pairing alone read within its 1.3% same-arm spread. More
  threads per workgroup (256 → 512, same workgroup count) read 7–28% slower on that build (the 7% cell also
  changed its k-tile; the cause was not isolated); *(field, E32)* an MXFP4 repack with no LDS barrier was not
  slower at 512 threads; dword → dwordx4 reads were net zero. The
  binding budget is LDS per resident workgroup (160 KB / 8 = 20 KB at eight per CU), not the 160 KB total: pair
  slabs only while eight still fit. The staged row pitch moves the best k-tile, so
  re-sweep it after a pitch change.
- **Widen a gather's stores until VALU hides them: count VALU per useful dword.** *(field, E35)* In a HIP gather
  kernel with 8 useful dwords per thread (permuted source rows), two `buffer_store_dwordx4` in place of eight
  scattered `buffer_store_dword` at the same addresses: time of the eight stores / time of the two 1.65–2.00 at
  1.6–25.6 VALU per useful dword, 1.23–1.31 at 65.6, 1.06 (8 MiB of output) and 1.04 (128 MiB) at 129.6; at 257.6
  no difference with 128 MiB and 1.03 with 8 MiB; at 514.9 no difference at either size. The gains of 3–4% can
  differ by GPU and are to be timed at the reader's own shape before they are relied on. Below ~130 VALU per
  useful dword widen the stores first; from ~250 the VALU is what to cut.
- **Price it in the stream, over many rounds.** *(field, E5, E36)* Turning the MXFP8 repack off read 6 µs slower in
  one A/B and about 17 µs faster over 31 interleaved rounds, both inside the noise: do not count on the repack
  warming L2 for the GEMM. *(field, E6)* A trace overstated such kernels 2–3× against their in-stream cost
  (`grouped_host_autotune.md` §7).

In FlyDSL: `../flydsl/moe.md` § grouped_lowprec §2.

## 3. Pack four E8M0 per dword — per group where K varies per group
- `op_sel` picks one of four bytes, so four is the hardware ceiling (`../gemm/datapath.md` §11). aiter's FlyDSL
  MXFP4 MoE GEMMs pack two rows × two k-steps per dword instead; with a 256-wide k-tile both k bytes sit in one
  tile.
- **K varying per group (wgrad).** A group's contraction starts at any 128-element boundary, so a global `k % 4`
  byte select
  is wrong for most groups; Turbo's MXFP8 wgrad stays unpacked for that reason. Pack each group from its own
  start instead: base `ks0 // 4 + g` for a group starting at 128-block `ks0`, row-group stride `K128 // 4 + G` (the
  `+g` / `+G` is the at most one partial dword per group; `floor(a/p) + ceil(n/p) ≤ floor((a+n)/p) + 1` keeps the
  regions disjoint). The alignment work moves into the repack kernel, which runs once per call; the GEMM adds one
  integer add.
- **Where packing buys nothing: scales already loaded one K step ahead.** *(field, E11)* On aiter's FlyDSL MXFP4
  MoE GEMMs (fp8 activations; 64×128×256 tiles, model dim 4096, inter dim 2048, 32 local of 256 experts, top-6),
  which issue each K step's scale loads one step ahead, a probe that reuses the first k-tile's scales showed no
  difference in either GEMM at 16–32768 tokens (0.375–768 routes per local expert). *(field, E43)* Loading the
  down GEMM's scales at use instead made the call 2.4% slower at 16 tokens, a gain this small that can differ by
  GPU and is to be timed at the reader's own shape, and showed no difference at 256–32768 tokens; *(field, E44)*
  that GEMM is 30–34% of the call at 16–8192 tokens and 13.5% at 32768. Load the scales one step ahead first;
  pack only where a k0-scales probe on your kernel shows its scale loads exposed.

## 4. Scale delivery in NT: the floor for its scale-slab layout
- **A scaled MFMA costs about one issue slot back to back, and far more with VALU between scaled MFMAs.**
  *(field, E41)* In a HIP loop of four independent accumulator chains, `v_mfma_scale_f32_*_f8f6f4` against
  `v_mfma_f32_*_f8f6f4` with the same registers and order, back to back at one wave per SIMD: scaled / unscaled
  time 1.029 for fp8 `16x16x128`, 1.043 for fp4 `16x16x128`, 1.027 for fp4 `32x32x64` (gains this small can differ
  by GPU and are to be timed at the reader's own shape), no difference for fp8 `32x32x64`; at four waves per SIMD
  no difference in any of the four. With 4 `v_fma_f32` after each MFMA, `16x16x128` scaled / unscaled was 1.125
  (fp8) and 1.215 (fp4) at one wave per SIMD and 1.054 and 1.187 at four; with 12, 1.065 and 1.085 at one wave and
  1.081 and 1.118 at four. `32x32x64` loses less: fp4 1.036–1.082 at one wave and no difference to 1.050 at four,
  fp8 no difference to 1.030 (small) at either occupancy. What decides is VALU per MFMA and the MFMA shape: keep
  dequantization, address math and epilogue VALU out of a `16x16x128` scaled-MFMA stream, or use `32x32x64`.
- MX tile heights are fixed by the scale layout. In an MXFP4 grouped kernel whose A-scale repack groups
  64 rows and whose wave regions walk 128, the second wave row starts at `BLOCK_M / 2`, which must be a multiple of
  128, so `BLOCK_M` must be a multiple of 256 (the kernel fixes it at 256): a 288-row tile puts a wave at row
  144 and selects the wrong byte (S1). Re-lay the scale slab before trying odd tile heights.

## 5. Quantization: a large share of the time, a small lever
- **Quantizing activations every call can still be the faster path.** *(field, E42)* On aiter's MXFP4-weight
  fused MoE (model dim 3584, 896 experts, top-16, inter dim 384), its FlyDSL kernels with fp8 activations
  quantized every call against its FlyDSL kernels with bf16 activations, same weights and routes: bf16 time / fp8
  time 1.162 at 16 tokens, 1.059 at 128, 1.221 at 1024 and 1.484 at 8192 (0.29–146 routes per expert), the margin
  smallest near 2 routes per expert. At a shape far from this one, time both activation dtypes on the same weights
  before choosing.
- **Fuse the per-call metadata into one prologue kernel.** *(field, E16)* Each quantizer workgroup ran an O(G) group search over
  three offset tables; in a short memory-bound kernel that exposed ~42 µs. One prologue thread per M block does
  the search once and writes the block's row base, offset and end, launched back to back from the same host
  launcher as the quantizer. *(field, E16)* Kernel 155 µs, call 181 µs, faster than the HIP quantizer. Moving the
  search to host-side torch ops gave a 153 µs kernel and a 236 µs call: ~10 tiny launches added 80–120 µs.
- **Quantize all expert weights in one launch.** Batch the quantizer over `[G, N, K]`; where the scales are
  packed, give each expert a scale byte base, dword-aligned so neighbouring experts' packed scales do not share a
  dword. *(field, E31)* With a HIP MXFP8 1×32 quantizer, G launches over the experts' row slices against one launch
  over all G·N rows: loop / one-launch time 1.31 at `[4, 2048, 4096]`, 1.32 at `[8, 4096, 7168]`, 3.24 at
  `[32, 1536, 2048]`, 4.05 at `[64, 384, 7168]`, 5.83 at `[8, 512, 2048]` and 17.4 at `[128, 256, 2048]`; a loop
  of per-expert library calls with a concatenation 3.19–20.1. Each extra launch cost an estimated 3–4 µs even in
  a CUDA graph: price the loop as ~3.5 µs × (G − 1) against the one launch (5.8–106 µs here). The one launch
  already runs near HBM bandwidth, 105.6 µs for 32768 × 7168 bf16 and 43.9 µs for 49152 × 2048 (an estimated
  6.7–6.9 TB/s of bf16 read and fp8 written), so a quantizer of this size has little left to gain but fusion and
  fewer launches.

In FlyDSL: `../flydsl/moe.md` § grouped_lowprec §5.

## 6. Padding goes on the contraction dimension
- A row pitch ≡ 64 mod 128 B makes every other row straddle two lines (`../gemm/datapath.md` §6, §10). The N
  pad matters for dgrad, where N becomes the contraction. Count FLOPs with the real dims.
- **On a library GEMM the pad is not a rule.** *(field, E45, E46)* aiter's bf16 GEMM (hipBLASLt at these shapes),
  K = 2880 (a 5760 B row pitch) against the same operands zero-padded to K = 2944: padded faster by 4.3–4.6% at
  m = 512 (N = 2880 and 5760) and by 2.1–4.1% at m = 1024–2048 on N = 2880; no difference at m = 32–128, at
  m = 1024–4096 on N = 5760 and at m = 4096 on N = 2880. At N = 1024, K = 7232 against 7296, padded was 3.0% faster
  at m = 64, and unpadded 4.7% faster at m = 512 and 2.5% at m = 4096. Every gap was small, can differ by GPU and
  is to be timed at the reader's own shape; none followed m or N. At m = 32 and 4096 the two outputs were bitwise
  equal and the times tied; where padding won, the outputs differed (~90 dB SNR), so the library had picked
  another solution for the other K. Count the pad's extra work (+2.2% at 2880 → 2944) and time both K for your
  kernel and shape before committing a stored layout to the pad.
- Never re-pad a weight per call: `grouped_host_autotune.md` §4. Free-dim padding for wgrad outputs:
  `grouped_variable_k.md` §12.

## 7. The C store for grouped outputs
The store classes and their measured prices are in `../gemm/epilogue.md` §2–§4, cache bits in §5 and
line-aligned column blocks in §1. "Folded" below names a store form, not a split-K fold.
What grouped adds:
- **The store is bytes.** *(field, E47, E48)* On aiter's FlyDSL MXFP4 × MXFP8 fused MoE (model dim 3584, 896
  experts, top-16, inter dim 384), deleting stage 2's global stores while keeping every MFMA and conversion:
  stage-2 launch time with the stores / without 1.14 at 2048 tokens, 1.15 at 4096, 1.26 at 9397, 1.25 at 16384
  and 1.27 at 32768 (0.1–1.9 GB of fp8 route rows and E8M0 scales written), the whole call 1.05–1.09. Delete the
  stores in a copy and time it before tuning the epilogue's VALU: that bounds what any store change can win back.
- **Cache-policy bits on C (grouped MX kernels, beta=0 stores): only `nt`, only on whole-row stores, measured per
  kernel.**
  - *(field, E47, E48)* `sc0` (aux = 1) on stage 2's 16 B-per-lane whole-row stores of the same MoE: no difference
    against no bit at 2048–32768 tokens, in the whole call and in the launch.
  - *(field, E47, E48)* `nt` against no bit on the same MoE: on stage 1's 8 B-per-lane fp8 stores no difference
    at 256–32768 tokens; on stage 2's 16 B-per-lane whole route rows no difference in the whole call at
    2048–32768 tokens, and in the stage-2 launch no difference up to 16384 tokens and 2.2% faster at 32768
    (1.9 GB written), a gain this small that can differ by GPU and is to be timed at the reader's own shape. Race
    `nt` per kernel and per output size, on the whole call.
  - *(field, E47, E48)* `sc1` alone against `nt` on stage 2: no difference at 2048–4096 tokens; slower from 9397
    tokens (0.5 GB written), by 2.6–4.2% of the launch at 9397–32768 tokens and 2.3–2.5% of the call at
    16384–32768. `nt sc1` against `nt`: no difference in the call, 2.1% slower in the launch at 16384 tokens and
    no difference at the other four. These gaps are small and can differ by GPU; none favoured `sc1`.
- **E8M0 scale stores stay temporal, even beside an `nt` data store.** *(field, E47, E48)* On stage 2 of the same
  MoE, `nt` on the 4 B-per-lane scale store (the data store already `nt`): launch time with / without 1.064 at
  2048 tokens, 1.116 at 4096, 1.164 at 9397, 1.150 at 16384 and 1.082 at 32768; the whole call 1.023–1.039 at
  2048–16384 tokens (small) and no difference at 32768. The scale writes are partial lines that L2 merges
  (`../gemm/epilogue.md` §5).

## 8. Comparing MX with tensorwise
- **A fair comparison.** Both on the same GEMM backend; the tensorwise path in its native layouts (an option that
  forces NT in the backward adds transposes of both operands); quantization inside the timed region, fresh each
  step. MX's reference is a scaled MX GEMM, not an unscaled per-tensor one.
- **Instruction trimming in the steady state pays where a gap between two MFMAs overflows; a loop-wide demand
  ratio does not predict it.** *(field, E40)* In a HIP loop of 16 independent `v_mfma_f32_16x16x32_bf16` per
  iteration at one wave per SIMD, fillers spread over the 16 gaps, time against no filler: `s_add_u32` at 1–1.5
  per gap no difference, 2 per gap 1.027 and 3 per gap 1.040 (small: can differ by GPU, to be timed at the
  reader's own shape), 4 per gap 1.267, 4.5 per gap 1.379 and 6 per gap 1.718, each SALU past the knee an
  estimated 0.23 MFMA time (about 3.6 cycles of a 16-cycle MFMA); `v_add_u32` at 1 and 1.5 per gap 1.031 and 1.035
  (small), 2 per gap 1.335, 3 per gap 1.279 and 4 per gap 1.805, each VALU past saturation an estimated 0.53 MFMA
  time (about 8 cycles). The same SALU bunched into one gap took 1.26–1.59× the spread time at 1.5–6 per gap; 8
  VALU in one gap 1.086× no filler. A second wave per SIMD does not hide them: 3 SALU per gap 1.023 (small), 6 per
  gap 1.609, VALU at 2–4 per gap 1.158–1.644, bunched SALU 1.27–1.30× spread. Count the non-MFMA instructions in
  each gap: after a 16-cycle MFMA about 3 SALU or 1 VALU fit; for another MFMA shape or VALU opcode, measure the
  knee per gap.
- At the power cap a cycle saving converts to wall at a shape-dependent rate
  (`../gemm/attribution.md` §4).

## 9. Why MXFP4 grouped does not reach 2× MXFP8
- The fp4 kernel runs 4-wave workgroups at one wave per SIMD (the fp8 kernel 8-wave
  workgroups at two). Compare utilization counters across wave counts only after
  `../gemm/attribution.md` §9.
- Raising occupancy by splitting a fixed MXFP4 tile over twice the waves halves each wave's MFMA stream
  (`grouped_tile_pricing.md` §2) and is slower. *(field, E49)* On a Gluon (Triton) MXFP4 MoE (64 experts, model
  dim 3072, inter dim 1536, top-8; 64×128 expert-GEMM tiles up to 2048 tokens, 64×256 above, BK 256), those tiles
  split over 8 waves (2 × 4) instead of 4: whole-call time 1.22× at 256 tokens, 1.23–1.24× at 1024–2048, 1.33× at
  4096 and 1.43× at 8192 and 16384. Raise the per-wave feed at 4 waves instead; that alternative was not timed.
  With a fused SwiGLU epilogue whose gate and up halves share one BN tile, an 8-wave split along N (1 × 8) does
  not compile there; split along M.

## 10. GLU and dGLU fused into the epilogue
- **Accept on fused total against unfused total**, not on the fused kernel's TF/s against a bare GEMM
  (`../gemm/epilogue.md` §8): the gap to the bare GEMM does not give the sign of the total. *(field, E50)* In a
  bf16 Triton GEMM with switchable epilogues (one expert; m = 4096, K = 2880, I = 2880 and four more places), the
  fused forward glu storing pre-activation and activation showed no difference against the bare GEMM of the same
  main loop at K = 2880–7168 and at m = 256, and was 2.4% slower at K = 512 (small); the bare GEMM followed by a
  separate SwiGLU kernel took 1.04× (K = 7168, small) to 1.23× (K = 512) the fused time. The fused dglu, whose
  epilogue reads the pre-activation after the K loop, took 1.18–3.24× the bare dgrad GEMM and lost to the bare
  dgrad followed by a separate dSwiGLU kernel: fused / unfused 1.39 at m = 4096, 1.35 at m = 16384, 1.88 at
  K = 512, 1.19 at K = 7168, no difference at m = 256; a 128×128 fused tile still 1.10–1.40. hipBLASLt ran
  1.38–1.56× faster than this main loop at m ≥ 4096, and a faster main loop leaves less time to hide a forward
  epilogue in. `waves_per_eu` on the fused glu (128×256 tile): 1 and 2 no difference, 3 took 1.12× and 4 took
  4.84× the time; sweep it.
- *(field, E50)* Storing only the activation, where the pre-activation is not needed later, was 8.5% faster than
  the bare GEMM storing `[M, 2I]` at K = 512 and 2.6% faster at K = 2880, m = 4096 (small), and showed no
  difference at m = 16384, K = 7168 and m = 256.
- **Gated activations with a padded half: compute at the pitch, store at the real width.** With gate and up halves
  of width `I` padded to `Ip`, the weight shape, loop bounds and the up half's column offset use `Ip`; the store
  width, column masks and the compact `[M, 2I]` output use `I`, and pad columns are written as zero. Plain zero
  propagation is right for forward and dgrad but leaves the weight gradient with pad rows between gate and up.
- **Port the plain kernel's store wins into the fused epilogue**: it has two or three output streams to gain on.
  *(field, E50)* In the bf16 Triton fused glu, one bf16 element per store against vector stores took 1.97× the
  time at K = 2880 and 4.02× at K = 512 (m = 4096): the shorter the K loop, the larger the store's share. Read the
  store width the epilogue emits in the ISA before tuning anything else in it.
- **Measure the kernel you changed, not an average of glu and dglu.** *(field, E30)* A +0.55% glu-only gain, clean over
  five readings, was invisible in the averaged score.

## Verify
- Packed-scale kernels are gated with unaligned group starts and random E8M0 exponents, against a reference.
- Each helper kernel (repack, quantizer, padding) was priced in the stream and launches from the GEMM's host launcher.
- The padded dimension of every operand is its contraction dimension, checked per pass.
- `nt` on C is enabled only for whole-row stores and was measured at the deployed group count.
- Fused GLU/dGLU was accepted on total time, with pre-quantized weights.

## Related
`grouped_variable_k.md` · `grouped_group_mapping.md` · `grouped_tile_pricing.md` ·
`grouped_host_autotune.md` · `grouped_correctness.md` · `grouped_measurement.md` ·
`../gemm/datapath.md` · `../gemm/epilogue.md` · `../gemm/mainloop.md` ·
`../gemm/attribution.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §2: **MXFP4 repack can be VALU-bound.** *(field, E4)* A per-thread O(G) group scan to map 64-row slabs back to
  source rows ran 759 VALU per wave for 8 useful dwords per thread; the lane-resident group table of
  `grouped_group_mapping.md` §5 cut it to ~206 and the kernel from 35.3 to 16.3 µs, +1.1% geomean over 18 cells.
- §3: **NT (M split per group: MoE expert GEMMs, forward, dgrad).** The k-step's byte is `k % 4`, known at compile
  time. MX8 packs NT only (`_GG_SCALE_PACK = 4`, MX8:74-76). *(field, E7)* The repack took 32% less time
  (14.3 → 9.7 µs), the GEMM was unchanged and bit-exact, end to end an estimated ≈1%: on that build the repack was
  ~3.5% of the forward/dgrad time (§2 has another build's share).
- §3: *(field, E8)* MXFP8 variable-K wgrad packed per group, six cells: +5–8% (scale loads were exposed there; VMEM
  per workgroup −14.2%, the byte selects went to the separate scalar port).
- §3: *(field, E9)* Packing that assumed 512-aligned group starts read 4.09 and −2.44 dB SNR on unaligned groups
  while the determinism gate and a check that the repacked and raw-scale paths agree both passed. *(field, E10)*
  The per-group form read 55.56–55.64 dB on 16 layouts (128- but not 512-aligned starts, empty first/middle/last
  groups, ragged G=32), and pack 1 and pack 4 gave byte-identical outputs. Gate packing with unaligned group
  starts.
- §4: *(field, E12)* MXFP8 8-wave NT: scale loads to VGPRs and the operand DMA share `vmcnt`, and each K iteration's
  drain retires both, so a scale prefetch can reach at most one iteration ahead; prefetching a whole pack group, or
  spreading the scale loads evenly, measured +0.17% and +0.08%, inside the noise. The main loop's scale loads were
  already dwordx4; the narrow loads in the ISA histogram were the prologue's group-offset scan. Split ISA counts
  by region first.
- §4: *(field, E13)* MXFP4 whole loop: removing the two scale `buffer_load_dwordx4` per phase was worth 4.69%; a
  probe that froze the scale addresses (same instructions) split it into 1.79% memory and 2.90% structure. Deeper
  scale prefetch was flat. One scale dword serves four MFMAs through `op_sel`; eight row blocks × two sub-steps
  need four dwords per operand per phase, and dwordx4 is the widest buffer load: two loads per phase is the floor
  for this slab layout. Going lower means re-laying the slab (untried).
- §4: *(field, E14)* In Primus-Turbo's MXFP8 kernels the scaled MFMA cost nothing measurable: dense scaled 3068 vs
  unscaled 3093 TF/s; grouped wgrad 807 → 807 µs with the scale operand removed: there scale cost is load issue
  and registers.
- §5: *(field, E15)* Grouped MX quantization was 35–42% of the forward's absolute time on four shapes at 4096
  tokens per group. A bit-exact fused dual-cast quantizer still left the backward unchanged and moved the forward
  little: 60% of the forward's gap and 90% of the backward's gap sat in the GEMMs. A share of time is not a share
  of the gap, and the difference between two speed ratios is neither.
- §6: *(field, E18)* The pad to 128 for a fused SwiGLU MLP whose hidden and expert widths are both ≡ 64 mod 128:
  forward 8.2% and backward 2.6% less time.
- §6: **When the operand cannot be padded:** FP8's NN dgrad reads each row's enclosing line-aligned window when
  `K % 128 == 64` (`nn_kshear`, FP8:218, 277-280; its comment reports +25.7% L1→L2 read requests without it).
  For MXFP4, pad only the scales: zero E8M0 on both operands past K makes over-read terms exactly zero, so the
  operand keeps its real K (`k_real`, MX4:364-373; `../gemm/mainloop.md` §6). FP8/BF8 tail bytes can encode NaN or
  Inf, which zero scales do not cancel; Turbo's MX8 path requires K % 128 == 0 instead (MX8:1262).
- §7: *(field, E19)* MXFP4 grouped NT: deleting the C-store epilogue saved 61% of the per-tile fixed cost (4.87 of
  ~7.9 µs per tile, fitted on that build; the F/P fit is in `grouped_tile_pricing.md` §6); deleting 254
  `v_accvgpr_read` and 254 conversions while keeping every store saved 0.5–1.0%, hidden behind the store drain.
- §7: **Same-line order of narrow (2-byte) folded stores was not shown to hurt.** *(field, E20)* MXFP4 grouped at
  one wave per SIMD: grouping folded stores by output row so four in a row fill one 128 B line read 0.76% and
  0.52% below issuing by accumulator, one reading per arm; *(field, E38)* in a store-only HIP kernel the
  same-line order was slower in none of 12 configurations.
- §7: *(field, E22)* Narrow folded 2-byte stores with `nt`: −4.5% on one build, no gain on another, where DRAM
  write requests rose 54%, because a store's 32 B pieces merge into 64 B writes only in L2.
- §7: *(field, E23)* Whole-row folded stores (16 lanes × 8 B fill a 128 B line) with `nt` at G=32 thin groups:
  wgrad +2.1–2.4%, NT +0.88 points; L2 hit 59.2 → 61.2%, DRAM reads −72 to −99 MB, write bytes unchanged. At G=4
  with large M the same bit was flat or slightly negative on wgrad, but *(field, E39)* on the NT kernel it paid
  from G = 2 to 32 and more at small G (gate_up +5.6% at G = 4 against +3.2% at G = 32). MX4 keeps a separate
  thin-group table entry with `nt` on (`_GMXFP4_NT_CFG_THIN`, MX4:1100-1101; selector MX4:1164-1170) and leaves it
  off at G = 2 and 4 for M = 131072.
- §8: **Find what the gap is made of before attacking it.** Compare memory instructions per MFMA, steady-state
  time per K iteration, synchronization instructions per MFMA and K iterations per tile. *(field, E25)* An MXFP8
  8-wave NT kernel against the tensorwise 4-wave wgrad it had to beat led on the first two and lost on the last
  two (`grouped_tile_pricing.md` §2, §6); DRAM bytes, L1→L2 requests and power were level. Its extra
  synchronization is not free to delete: the 8-wave barriers keep the waves in phase (§2 there).
- §8: *(field, E26)* Cutting the MXFP4 grouped loop from 442 to 419 (NT) and 410 to 387 (wgrad) instructions, all
  SALU, changed wall time by 0 at a non-MFMA issue demand of 0.25–0.28 of the MFMA shadow (SALU at 1 cycle).
- §10: *(field, E28)* Turbo's fused fp8 glu (GEMM + SwiGLU) ran ~14–15% and fused dglu ~28–29% slower than a bare
  GEMM, and both were net wins on the total. The gap is structural: glu writes a third stream (the activation)
  that one workgroup per CU cannot hide; dglu must stream the pre-activation in and its gradient out, about twice
  the HBM traffic (an estimated 24% roofline floor at 8 TB/s). *(field, E33)* `waves_per_eu` 2/3/4 changed
  nothing on that glu.
- §10: **Turbo's forms.** fp8: the forward emits the pre-activation and the activation together, and the fc2
  dgrad consumes the activation gradient in registers so it never reaches HBM, both through the NT/NN mainloops
  behind `glu`/`dglu` flags (FP8G:14-21). MXFP8: GEMM, then a separate GLU + dual-quantization kernel, because
  folding the epilogue "pushes the tile past 128 VGPRs and into scratch" (MX8G:59-61). MXFP4: both directions NT
  (MX4G:21-23). Operand pairing for gate/up in one lane: `../gemm/epilogue.md` §8.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. "Turbo" is Primus-Turbo, and `Turbo <rev>` the base or HEAD commit the record names. A line whose only
reference is a note gives the month of that note ("recorded by"); such notes rarely state N.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of the call on bf16 weights quantized to MXFP4 every call (a HIP 1×32 quantizer on w1 and w2, no weight preshuffle, then the kernel) / time of the call on pre-quantized weights: 52.79 at 8 tokens, 5.82 at 512, 4.96 at 4096, 2.62 at 32768, 1.98 at 65536 (32 experts, model dim 4096, inter dim 4096, top-2); 16.96 at 16 tokens, 6.41 at 160 (513 experts, 4096, 512, top-11); added time 694.7–710.5 µs and 1389–1394 µs per call; control 1.0000 (FlyDSL MXFP4 fused MoE kernels) check: checks/moe__grouped_lowprec__01_1_what_the_group_dimension_adds/check_1.py
- E2 [2026-08, gfx950, FlyDSL ?, Turbo 23bdcdc7 base, N=?, rocprofv3 kernel trace, preshuffle share of the main kernel within the same trace] MXFP8 E8M0 preshuffle (`kern_0`) 0.82–1.53% of the call's wall time, effective 2.6–2.9 TB/s against 8 TB/s HBM (33–36%) (gpt-oss MXFP8 grouped GEMM, G=4, M=131072, gate_up/down × fwd/dgrad/wgrad)
- E3 [2026-08, gfx950, FlyDSL ?, Turbo 23bdcdc7 base, N=?, the tuning run's 18-cell bench (gm), kernel trace for `kern_0`, palindrome wall probe for the slab-pairing sweep] one preshuffle workgroup taking two 64-row A-scale slabs (A-side workgroups 2052 → 1026): gain +1.04% on the scored gm, of which 0.45 points the tuning run attributes to a change of machine; a later palindrome probe of AS ∈ {None, 1, 2, 4} read flat (same-arm spread 1.3%); `BLK` 256 → 512 threads: `kern_0` share of the main kernel +24.5 / +28.0 / +23.2% on forward down, wgrad down and wgrad gate_up, and +7.2% on dgrad gate_up, whose k-tile the same arm moved from 48 to 64; dword → dwordx4 reads: `kern_0` net zero (same workload as E2)
- E4 [2026-08, gfx950, FlyDSL ?, N=2, two bench runs of the kept change; kernel-trace median for `kern_0`; gm over 18 configs] MXFP4 grouped preshuffle with the lane-resident group table instead of a per-thread O(G=32) scan: VALU 759 → ~206 per wave, `kern_0` 35.34 → 16.32 µs (−54%), bench gm 1.48844 / 1.48601 against 1.4710 (+1.10%), min +1.98% (gpt-oss MXFP4 grouped GEMM, fwd/dgrad/wgrad)
- E5 [2026-08, gfx950, FlyDSL ?, N=?, the bench's per-op event timing (L2 cold, host enqueue inside the window)] MXFP8 grouped forward (down) 814.9 µs with the preshuffle against 820.9 µs with `preshuffle=False` (gpt-oss MXFP8 grouped GEMM, G=4)
- E6 [2026-09, gfx950, FlyDSL 0.2.4, N=?, in-process additive probe (0/1/2/4 extra launches of the same compiled kernel, slope fitted) against rocprofv3 kernel-trace Start→End] MXFP4 grouped helper kernels: preshuffle `kern_0` 20.32 µs traced vs ≈10.2 µs in stream (≈2×; from one duplicated launch with L2 warm, a lower bound); an idle output-tail kernel 5.10 µs traced vs 1.579 µs in stream (3.2×) (gpt-oss-20b MXFP4 grouped MoE GEMMs)
- E7 [2026-07, gfx950, FlyDSL ?, N=?, ?] MXFP8 grouped NT scale preshuffle with four E8M0 per dword: 14.3 → 9.7 µs (−32%), GEMM unchanged, bit-exact on all shapes; the preshuffle ~3.5% of forward/dgrad time (Turbo MXFP8 grouped GEMM; shapes not named; recorded by 2026-07-05)
- E8 [2026-07, gfx950, FlyDSL ?, N=?, tuning run bench (tw/mx ratio over 14 configs) and per-workgroup PMC] variable-K wgrad with per-group packed E8M0 (`pack=4`): six wgrad configs +5–8% (gm 1.02127 → 1.04757); `SQ_INSTS_VMEM` per workgroup 3947 → 3387 (−14.2%), SALU +19%; also reported as +4.7–9.3% and geomean +2.7%, a range no recorded run shows (the global `pack=4` of an earlier run read +5.4–8.2%) (gpt-oss MXFP8 grouped GEMM, G=32, M=131072)
- E9 [2026-07, gfx950, FlyDSL ?, N=?, SNR against the reference on unaligned group layouts; determinism gate; preshuffle=False byte comparison] global `pack=4` assuming 512-aligned group starts: SNR 4.09 dB / −2.44 dB on non-aligned starts while `det=True` and the bytewise preshuffle=False == full check both passed (same workload as E8)
- E10 [2026-07, gfx950, FlyDSL ?, N=?, SNR against the reference over 16 layouts; byte comparison of pack 1 and pack 4] per-group packing: 55.56–55.64 dB on 16 layouts (128- but not 512-aligned starts, a single odd start, empty first/middle/last groups, G=32 ragged, two OUT_M variants); pack 1 and pack 4 outputs byte-identical (same workload as E8; recorded 2026-07-30)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of the delivered kernels / time with a probe that loads only the first k-tile's scales and reuses them (output wrong by design, timed only): stage 1 0.9986–1.0020, stage 2 0.9884–0.9988, no difference at 16, 256, 2048, 8192 and 32768 tokens; controls 0.9998–1.0005 (aiter's FlyDSL MXFP4 MoE, fp8 activations, E8M0 packed two rows × two k-steps per dword and loaded one K step ahead; 64×128×256 tiles, model dim 4096, inter dim 2048, 32 local of 256 experts, top-6) check: checks/moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe/check_1.py
- E12 [2026-07, gfx950, FlyDSL ?, N=2 base readings, drift-immune 14-config bench (tw/mx in one process)] MXFP8 grouped NT scale delivery: prefetch distance 1 K-iteration → a whole pack group gm 1.08433 (NT eight configs +0.17%); the three scale dwords spread over the pack group 1.08483 (+0.08%); base 1.08492 / 1.08459 (gpt-oss MXFP8 grouped GEMM)
- E13 [2026-08, gfx950, FlyDSL ?, N=1 per probe arm, same session, tuning run bench gm_tf (18 configs)] MXFP4 grouped whole loop: removing the two scale `buffer_load_dwordx4` per phase 4071.3 → 4262.4 (+4.69%); freezing the scale addresses with the instructions kept 4144.1 (+1.79%), so 1.79% memory side + 2.90% structure; scale prefetch two phases deep 4070.8 / 4060.7 / 4057.5 against base 4066.4, flat (gpt-oss MXFP4 grouped GEMM)
- E14 [2026-07, gfx950, FlyDSL ?, N=?, probes NOSCV / NOSCALE_MMA / NOSCMMA] the scaled MFMA instruction itself: dense MXFP8 down projection scaled 3068 vs unscaled 3093 TF/s (0.8%); grouped MXFP8 wgrad 807 → 807 µs with the scaled MFMA removed (recorded by 2026-07-05)
- E15 [2026-07, gfx950, FlyDSL ?, N=?, absolute time split quantize vs GEMM, M=4096] grouped MX quantization 39 / 35 / 38 / 42% of the forward's absolute time on 4096×7168 / 8192×4096 / 4096×4096 / 2880×2880; a bit-exact fused dual-cast quantizer moved the forward 1.2 → 1.07× and the backward almost not; 60% of the forward's and 90% of the backward's gap in the GEMMs (Turbo MXFP8 grouped GEMM; recorded by 2026-07-05)
- E16 [2026-07, gfx950, FlyDSL ?, N=?, kernel trace for the kernel, wrapper time for the call] grouped MXFP8 quantizer: per-workgroup O(G) search exposed ~42 µs; fused meta prologue kernel 155 µs, wrapper 181 µs (faster than the HIP quantizer); the search moved to ~10 host-side torch ops: kernel 153 µs, wrapper 236 µs (+80–120 µs of launches) (Turbo MXFP8 grouped quantizer; recorded by 2026-07-05)
- E18 [2026-08, gfx950, FlyDSL ?, N=?, same-process A/B, pre-quantized weights] pad128 vs pad0 on a fused SwiGLU MoE MLP: forward −8.2%, backward −2.6% (gpt-oss-20b, H=I=2880, G=32)
- E19 [2026-08, gfx950, FlyDSL ?, N=?, direct ablations on the tuning run bench; K-sweep fit of F] MXFP4 grouped NT: deleting the C-store epilogue 4.87 µs per tile (20.3% of wall, 61% of F, F fitted at 7.91 µs); removing 254 `v_accvgpr_read` and 254 `v_cvt_pk_bf16_f32` with every store kept −0.5% to −1.0% (gpt-oss MXFP4 grouped GEMM)
- E20 [2026-08, gfx950, FlyDSL ?, N=1 per arm, same session, tuning run bench gm_tf] folded C stores issued by output row so four fill one 128 B line (`_CRATE=2` / `_CRATE=4`): 4040.5 / 4050.2 against 4071.3 (−0.76% / −0.52%) (gpt-oss MXFP4 grouped GEMM, one wave per SIMD)
- E22 [2026-08, gfx950, FlyDSL ?, N=2, md5-gated samples per arm, interleaved, tuning run bench gm_tf] `nt` on the narrow folded 2-byte C store: 3885.2 / 3924.7 against 4103.0 / 4109.0 (−4.49%) on one build; on the folded store of an earlier build, `nt` cut EA reads 10.030M → 8.384M and raised EA writes 12.059M → 18.589M (+54%), kernel time 583.1 vs 579.2 µs, no gain (one PMC run per arm) (gpt-oss MXFP4 grouped GEMM)
- E23 [2026-08, gfx950, FlyDSL ?, Turbo a8079ca7 base, N=3, bench repeats (median), deploy/large-M ratio; 6+6 interleaved paired samples for NT; PMC on deploy gate_up wgrad] `nt` on the whole-line folded C store (16 lanes × 8 B) at G=32: wgrad +2.1–2.4% (gm 96.1 → 97.0), L2 hit 59.21/59.25/59.94 → 60.74/60.94/61.18%, DRAM reads −72 to −99 MB, write bytes and `TCP_TCC_READ_REQ` unchanged; NT +0.88 gm (101.42 vs 100.54); at G=4, large M, flat or slightly negative (gpt-oss-20b MXFP4 grouped GEMM)
- E25 [2026-08, gfx950, FlyDSL ?, N=?, one rocprofv3 trace plus `FLYDSL_DUMP_IR` ISA of both kernels; power from rocm-smi in the same session] MXFP8 8-wave NT vs the tensorwise 4-wave wgrad ruler: steady state per K-iteration 1.164 vs 1.31–1.35 µs (11–14% faster), memory instructions per MFMA 0.52–0.60×; sync + scheduling instructions per MFMA 0.933 vs 0.126, K-iterations per tile 23 vs 134; `TCP_TCC_READ_REQ` 1.02×, HBM 1.90 vs 1.84 GB, power 1399.5 vs 1374 W (gpt-oss MXFP8 grouped GEMM vs tensorwise fp8 grouped wgrad)
- E26 [2026-09, gfx950, FlyDSL 0.2.4, N=3, bench gm_ratio_pct, the tuning run's floor ±0.44%; ISA census of the steady-state loop] SALU trims on the MXFP4 grouped loop: NT 442 → 419, wgrad 410 → 387 instructions, MFMA/LDS/VMEM unchanged; gm 100.15 → 100.15 / 100.20 / 100.28; non-MFMA issue demand / MFMA shadow 0.28 (NT) and 0.25 (wgrad) (gpt-oss-20b plain MXFP4 grouped MoE GEMMs)
- E28 [2026-08, gfx950, FlyDSL ?, N=40, the tuning run's baseline: frozen plain GEMMs and the fused kernels interleaved under one clock, median of 40 reps] fused glu ~−14% (ratio ~0.86) and fused dglu ~−28% (ratio ~0.72) against the same GEMM with no epilogue work; also reported as −15% / −29% (gpt-oss-20b fused SwiGLU grouped fp8 GEMMs, G=32, 4096 tokens per expert, M_total=131072, H=I=2880 padded to 2944)
- E30 [2026-08, gfx950, FlyDSL ?, N=5, five readings, no overlap with the base] a glu-only change +0.55%, not visible in the score averaged over glu and dglu (gpt-oss-20b fused SwiGLU grouped GEMMs; recorded 2026-08-31)
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of G launches over the experts' row slices / time of one launch over all G·N rows, `[G, N, K]` = `[64, 384, 7168]` 4.05, `[8, 4096, 7168]` 1.32, `[8, 512, 2048]` 5.83, `[128, 256, 2048]` 17.39, `[32, 1536, 2048]` 3.24, `[4, 2048, 4096]` 1.31; a loop of per-expert library calls with a concatenation / one launch 6.88, 3.81, 8.36, 20.13, 5.38, 3.19; one launch 77.0, 105.6, 5.8, 30.6, 43.9, 17.5 µs; control 0.9939; outputs bitwise equal (a HIP MXFP8 1×32 quantizer, bf16 in, unpacked scale bytes) check: checks/moe__grouped_lowprec__05_5_quantization_a_large_share_of_the_time/check_1.py
- E32 [2026-08, gfx950, FlyDSL ?, N=?, kernel-trace min and median of the preshuffle kernel; JIT cache off per arm] MXFP4 grouped NT preshuffle (pure gather/pack, no LDS barrier) with `_PRESHUF_BLK` 256 → 512: `kern_0` min 15.16 → 14.00 µs (−7.7%), median 15.58 → 15.38 µs (about flat); whole chain about −7 µs = 0.13%, below the ruler's resolution, not kept (gpt-oss-20b MXFP4 quantization + grouped GEMM)
- E33 [2026-08, gfx950, FlyDSL ?, N=?, single-process A/B per env setting (one process per arm), batched-event timing interleaved in one session] env overrides of the fused glu build's `waves_per_eu` (2/3/4) and `nt_esplit` (4/0): all ~1957 µs, no change; the accumulator is in AGPRs and `waves_per_eu=2` is already the occupancy ceiling (gpt-oss-20b fused SwiGLU grouped fp8 GEMM, M=131072, H=I=2880, G=32; recorded 2026-08-28)
- E35 [2026-11, gfx950 (MI355X), hipcc (FlyDSL 0.5.0 stack), N=3, graph timer with the cache flushed, run again on a second GPU] time of eight scattered `buffer_store_dword` / time of two `buffer_store_dwordx4` at the same addresses, same VALU: 8 MiB of output 1.732 / 1.729 / 1.645 / 1.234 / 1.061 / 1.034 / 1.020 (no difference) at 1.6 / 12.6 / 25.6 / 65.6 / 129.6 / 257.6 / 514.9 VALU per useful dword; 128 MiB 2.002 / 1.989 / 2.000 / 1.306 / 1.039 / 1.001 / 1.000; control 0.9999 (a HIP gather kernel, 8 useful dwords per thread, permuted source rows) check: checks/moe__grouped_lowprec__02_2_the_scale_preshuffle_is_a_per_call_hel/check_1.py
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=31 rounds × 5 samples per arm, interleaved, L2 and MALL flushed, one call timed by events as in E5] Turbo ca1fdd67 MXFP8 grouped NT down forward (G=4, M=131072, N=2880, K=2944) without the repack launch: paired difference −16.6 µs, inside the A-vs-A bound of 28.7 µs; outputs bit-identical
- E38 [2026-11, gfx950 (MI355X), HIP 7.15, N=21 rounds, arms rotated, noise bound from an identical base copy] four `buffer_store_short` in a row to one 128 B line against issuing by accumulator: slower in none of 12 configurations (occupancies, back-to-back stores, pairs) (a store-only HIP kernel, 16×16 accumulator layout, MFMAs between the stores)
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=12 rounds per cell, arms rotated, A-vs-A within 0.25%] Turbo ca1fdd67 MXFP4 grouped NT, only the C store's `nt` bit changed (M=131072, K=2944): `nt` faster in 12 of 12 rounds in every cell, gate_up (N=5760) at G = 2 to 32 and down at G = 4 and 32; gate_up +5.57% at G = 4, +3.21% at G = 32; outputs bit-identical
- E40 [2026-11, gfx950 (MI355X), hipcc (FlyDSL 0.5.0 stack), N=3, graph timer with the cache flushed, run again on a second GPU] time with fillers / time without, 16 independent `v_mfma_f32_16x16x32_bf16` per iteration, one wave per SIMD, fillers spread over the 16 gaps: `s_add_u32` × 16 / 24 / 32 / 48 / 64 / 72 / 96 1.014 / 1.014 / 1.027 / 1.040 / 1.267 / 1.379 / 1.718; `v_add_u32` × 16 / 24 / 32 / 48 / 64 1.031 / 1.035 / 1.335 / 1.279 / 1.805; SALU in one gap / the same count spread 1.265 / 1.591 / 1.450 / 1.363 at 24 / 48 / 72 / 96; 8 VALU in one gap 1.086; two waves per SIMD: SALU × 48 / 96 1.023 / 1.609, VALU × 32 / 48 / 64 1.158 / 1.268 / 1.644, SALU in one gap / spread 1.268 / 1.301; marginal cost per filler past the knee 0.225 MFMA time (SALU) and 0.527 (VALU); control 1.0002 (a HIP loop, 256 workgroups × 256 threads) check: checks/moe__grouped_lowprec__08_8_comparing_mx_with_tensorwise/check_1.py
- E41 [2026-11, gfx950 (MI355X), hipcc (FlyDSL 0.5.0 stack), N=3, graph timer with the cache flushed, run again on a second GPU] time of `v_mfma_scale_f32_*_f8f6f4` / time of `v_mfma_f32_*_f8f6f4` in otherwise identical loops of four independent chains, 0 / 4 / 12 `v_fma_f32` after each MFMA; one wave per SIMD: fp8 `16x16x128` 1.029 / 1.125 / 1.065, fp8 `32x32x64` 1.007 / 1.013 / 1.030, fp4 `16x16x128` 1.043 / 1.215 / 1.085, fp4 `32x32x64` 1.027 / 1.036 / 1.082; four waves per SIMD: 1.007 / 1.054 / 1.081, 1.006 / 1.023 / 1.020, 1.013 / 1.187 / 1.118, 1.019 / 1.017 / 1.050; outputs bit-identical (scale 2^0); control 1.0001 (a HIP loop) check: checks/moe__grouped_lowprec__04_4_scale_delivery_in_nt_the_floor_for_its/check_1.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time with bf16 activations / time with fp8 activations quantized every call, same MXFP4 weights and routes, the kernels aiter picks for each: 1.162 at 16 tokens, 1.059 at 128, 1.221 at 1024, 1.484 at 8192; control 1.0001; the fp8 arm ≥ 44.7 dB against the reference, the bf16 arm 26.4–26.6 dB from it (the fp8 quantization noise) (aiter's FlyDSL MXFP4 fused MoE, model dim 3584, 896 experts, top-16, inter dim 384) check: checks/moe__grouped_lowprec__00_route_here_when/check_1.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time with the down GEMM's scales loaded at use / time with them loaded one K step ahead: 1.024 at 16 tokens, 1.016 at 256, 1.017 at 2048, 1.005 at 8192, 1.004 at 32768; the at-use form with a k0-scales probe 1.0004–1.0103; controls 0.9997–1.0003; the at-use form matched the delivered kernel's 35.5 dB SNR (same MoE as E11) check: checks/moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe/check_2.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] stage-2 (down GEMM) time and share of the call, by the difference with stage 2 skipped: 10.72 µs and 31.7% at 16 tokens, 30.72 µs and 34.1% at 256, 34.21 µs and 31.6% at 2048, 94.58 µs and 29.8% at 8192, 336.7 µs and 13.5% at 32768; controls 0.9999–1.0004 (same MoE as E11) check: checks/moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe/check_3.py
- E45 [2026-11, gfx950 (MI355X), hipBLASLt (FlyDSL 0.5.0 stack), N=3, graph timer with the cache flushed, run again on a second GPU] time at the unpadded K / time at the zero-padded K: N 5760, K 2880 → 2944: m 32 0.988, m 512 1.044, m 4096 0.984; N 2880: m 32 1.006, m 512 1.046, m 4096 0.997; N 1024, K 7232 → 7296: m 64 1.030, m 4096 0.975; control 1.0000; outputs ≥ 88 dB apart, bitwise equal at m 32 and 4096 on N 2880 and 5760 (aiter's bf16 GEMM, which dispatches to hipBLASLt at these shapes) check: checks/moe__grouped_lowprec__06_6_padding_goes_on_the_contraction_dimens/check_1.py
- E46 [2026-11, gfx950 (MI355X), hipBLASLt (FlyDSL 0.5.0 stack), N=3, graph timer with the cache flushed, run again on a second GPU] time at the unpadded K / time at the zero-padded K: N 5760, K 2880 → 2944: m 128 0.998, m 1024 1.018, m 2048 0.984; N 2880: m 1024 1.041, m 2048 1.021; N 1024, K 7232 → 7296: m 512 0.956; control 1.0000 (same GEMM as E45) check: checks/moe__grouped_lowprec__06_6_padding_goes_on_the_contraction_dimens/check_2.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] whole-call time, one store bit changed per arm (ISA read, outputs byte-identical), at 2048 / 4096 / 9397 / 16384 / 32768 tokens: no bit / `nt` on stage 2's 16 B-per-lane route rows 0.993 / 0.997 / 1.013 / 1.017 / 1.018; `sc0` / no bit 1.000 / 0.999 / 0.999 / 1.000 / 1.000; `sc1` / `nt` 0.995 / 1.002 / 1.017 / 1.023 / 1.025; `nt sc1` / `nt` 1.002 / 1.005 / 1.005 / 1.006 / 1.008; `nt` / no bit on the 4 B-per-lane E8M0 store 1.023 / 1.037 / 1.039 / 1.027 / 1.010; with / without stage 2's global stores 1.060 / 1.052 / 1.089 / 1.082 / 1.087; no bit / `nt` on stage 1's 8 B-per-lane stores 1.000 / 0.998 / 1.001 / 1.002 / 1.001 / 1.001 / 1.002 at 256 / 1024 / 2048 / 4096 / 9397 / 16384 / 32768; controls 0.9998–1.0010 (aiter's FlyDSL MXFP4 × MXFP8 fused MoE, model dim 3584, 896 experts, top-16, inter dim 384) check: checks/moe__grouped_lowprec__07_7_the_c_store_for_grouped_outputs/check_1.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of the storing launch alone, same arms as E47, at 2048 / 4096 / 9397 / 16384 / 32768 tokens, stage 2: no bit / `nt` 0.996 / 1.005 / 1.009 / 1.011 / 1.022; `sc0` / no bit 1.000 / 1.000 / 1.000 / 1.000 / 1.000; `sc1` / `nt` 1.000 / 1.015 / 1.026 / 1.033 / 1.042; `nt sc1` / `nt` 1.003 / 1.011 / 1.018 / 1.021 / 1.019; `nt` / no bit on the E8M0 store 1.064 / 1.116 / 1.164 / 1.150 / 1.082; with / without the global stores 1.144 / 1.149 / 1.264 / 1.245 / 1.268; stage 1, no bit / `nt` 0.999–1.004 at 1024–32768; controls 0.9997–1.0008 (same MoE as E47) check: checks/moe__grouped_lowprec__07_7_the_c_store_for_grouped_outputs/check_2.py
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, graph timer with the cache flushed, run again on a second GPU] whole-call time with the expert-GEMM tiles split over 8 waves (2 × 4) / with the delivered 4 waves: 1.219 at 256 tokens, 1.240 at 1024, 1.233 at 2048 (64×128 tiles), 1.331 at 4096, 1.430 at 8192, 1.432 at 16384 (64×256 tiles), BK 256; control 1.0000; both arms at the delivered kernel's SNR (a Gluon MXFP4 MoE with fused SwiGLU, 64 experts, model dim 3072, inter dim 1536, top-8) check: checks/moe__grouped_lowprec__09_9_why_mxfp4_grouped_does_not_reach_2_mxf/check_1.py
- E50 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] at m 4096 K 2880 / m 16384 K 2880 / m 4096 K 512 / m 4096 K 7168 (I 2048) / m 256 K 2880 (I 2880 elsewhere): time of the bare GEMM of the same main loop / time of the fused glu 0.995 / 0.994 / 0.977 / 0.997 / 0.991; time of the bare GEMM plus a separate SwiGLU kernel / fused glu 1.077 / 1.071 / 1.227 / 1.040 / 1.146; bare GEMM / glu storing the activation only 1.026 / 1.020 / 1.085 / 1.009 / 0.998; bare dgrad GEMM / fused dglu 0.579 / 0.576 / 0.309 / 0.737 / 0.848; bare dgrad plus a separate dSwiGLU kernel / fused dglu 0.718 / 0.740 / 0.533 / 0.841 / 1.011, with a 128×128 fused tile 0.909 / 0.773 / 0.909 / 0.716; Triton bare GEMM / hipBLASLt 1.467 / 1.469 / 1.562 / 1.380 / 0.962; at m 4096 K 2880: one element per store / vector stores in the fused glu 1.973 (4.021 at K 512), `waves_per_eu` 1 / 2 1.000, 3 / 2 1.121, 4 / 2 4.837; control 0.9999; every arm ≥ 35 dB against an fp32 reference (a bf16 Triton GEMM with switchable epilogues, one expert dense, 128×128 tile, 64×64 at m 256) check: checks/moe__grouped_lowprec__10_10_glu_and_dglu_fused_into_the_epilogue/check_1.py
- S1 AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:705 the A-scale slab row base `sa_b = a_pre_g*64 + bm*BLOCK_M + wave_m_off`; `_scsoff` groups rows by 64 (:578-582) and `_wia = sa_b // 128` (:736), so `wave_m_off` must be a multiple of 64 and of 128; `wave_m_off = wave_m * (N_TILES_A * 16)` with `wave_m = wave_id // 2` and `N_TILES_A = BLOCK_M // 32` (:543, :530, :383) is 0 or `BLOCK_M/2`, so `BLOCK_M` must be a multiple of 256, and the kernel sets `BLOCK_M = _BLOCK = 256` (:372, :87); a 288-row tile puts a wave at row 144
