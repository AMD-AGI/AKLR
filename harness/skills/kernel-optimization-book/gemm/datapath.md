---
title: "GEMM — LDS, global feed and prefetch on gfx950"
kind: topic
lever: gemm_datapath
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, fp16, mxfp4, mxfp8]
regimes: [compute-bound, feed-bound]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose Evidence lines end with a check: kernel or probe time in a CUDA graph with the cache flushed, every such check run again on a second GPU); §6, §9 and the Unverified records rest on field records, each with its N under Evidence; §12 is read from aiter source and not timed"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/common/mma/mfma_preshuffle_pipeline.py:30
  - https://rocm.blogs.amd.com/software-tools-optimization/cdna4-gemm-kernels/README.html
  - https://github.com/nod-ai/amd-shark-ai/blob/main/docs/amdgpu_kernel_optimization_guide.md
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/prims.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/bmm_bf16_one_launch.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mhc_fused_post_pre.md
---

# LDS, global feed and prefetch in a GEMM

> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets. "PS" is FlyDSL's
> `kernels/gemm/preshuffle_gemm.py`; "GH", "PR" and "FP4" are Primus-Turbo's
> `utils/gemm_helper.py`, `utils/prims.py` and `gemm/gemm_mxfp4_kernel.py` under `primus_turbo/flydsl/` at
> main `7615a5a2`.

## Route here when
- An LDS, bank-conflict, swizzle or `lgkmcnt` question in a GEMM.
- Deciding how an operand reaches the MFMA: LDS, direct-to-VGPR, sync copy or DMA.
- Global loads or C stores look like the cost, or a prefetch did not help.

FlyDSL's GEMM guide shows the baseline data path on `preshuffle_gemm`: A through LDS by sync copy or
async DMA, B preshuffled straight to VGPRs, the XOR swizzle and its write/read pair
(`../flydsl/guides.md` § gemm-optimization (FlyDSL's §3, §4, §11, §12)). The general LDS and prefetch skills
(`../flydsl/guides.md` § lds-optimization, `../flydsl/guides.md` § prefetch-data-load) cover diagnosis from a trace,
swizzle vs padding, write-to-read distance and the prologue/loop/epilogue prefetch transformation, for any
kernel. gfx950 has 160 KiB of LDS, and one workgroup can allocate all of it (160 KiB compiled and ran, 164 KiB
did not) *(field, E38)*. It has 64 banks of 4 bytes, but only `ds_read_b64` and `ds_read_b128` see 64: `ds_read_b32`
and every `ds_write` width (b32, b64, b128) conflict as on 32 banks (§3).

## 1. Allocating LDS

In FlyDSL: `../flydsl/gemm.md` § datapath §1.

## 2. Swizzle at 16-byte granularity, composed into the layout

- XOR whole 16-byte slots, never elements inside a vector: `swizzle_xor16` is
  `col ^ ((row % k_blocks16) * 16)` with `k_blocks16 = tile_k·elem_bytes / 16`, a power of two
  (`mfma_preshuffle_pipeline.py:30`). A smaller unit is a correctness bug, not a slow kernel: *(field, E41)* on
  aiter's FlyDSL bf16 preshuffle GEMM (A by synchronous copy, 128×128×256 tile, m 512, n 4096, k 4096), a composed
  swizzle whose unit was 2, 4 or 8 B instead of 16 B compiled, ran and gave 6.6, 7.3 and 9.0 dB SNR against a float64
  reference, against 55.6 dB with 16 B slots. Gate any swizzle change on output accuracy first.
- The swizzle is per-lane VALU (or folded into the layout), not "one SALU": the row index lives in a
  VGPR.
- **Dropping the swizzle costs 18–79%; which 16-byte swizzle you pick matters far less.** *(field, E1)* On the
  same GEMM (128×128 tile, m 512–8192, n 4096–8192, k 1024–8192), removing the A-tile swizzle cost 1.18–1.24× at
  `tile_k` 256 (4–32 K steps per tile) and 1.27–1.79× at `tile_k` 128. Against the kernel's fixed `Swizzle(3,3,3)`,
  the swizzle derived from `tile_k` (16 B slots XORed with `row % (tile_k·2/16)`) was 3.5–4.7% faster at `tile_k` 256
  at all four shapes, a gain small enough to differ by GPU: time it at your own shape before relying on it. At
  `tile_k` 128 the two showed no difference. `tile_k` sets a larger gap than the swizzle: at 8192×8192×8192,
  `tile_k` 128 ran 1090 µs against 1667–1742 µs for every swizzle at `tile_k` 256 (arm medians, not a paired
  comparison). Choose `tile_k` first, then race the swizzles at that `tile_k`, gated on output accuracy.
- **One function computes the key for both sides.** Turbo's `lds_row_swizzle(row, chunks) =
  ((row % 16) // 2) & (chunks - 1)` (in 16 B chunks) is called by the G2S writer (`swizzle_128`) and by
  the transpose reader, "so the two cannot drift" (GH:220-231).

In FlyDSL: `../flydsl/gemm.md` § datapath §2.

## 3. Bank conflicts: compute the floor, then measure

**First tell the three LDS failure modes apart; each has a different fix.**

| Mode | How it shows up | Fix |
|---|---|---|
| Capacity | LDS per workgroup caps occupancy | smaller tile or fewer stages |
| Layout | bank conflicts from the stride or the access pattern | swizzle or padding |
| Timing | a `ds_write` too close to the `ds_read` that depends on it | more write-to-read distance (`../flydsl/guides.md` § lds-optimization) |

Not every LDS stall is a layout problem, but a wait spike after a `ds_write` does not prove exposed write-to-read
latency: a bank conflict also inflates that `lgkmcnt` wait, so check the `ds_*` rows and `SQ_LDS_BANK_CONFLICT` before changing the distance or the layout (`../flydsl/kernels/flydsl_authoring_method.md` § Diagnose LDS from the trace, not from intuition).

gfx950 LDS has 64 banks of 4 bytes; wide reads see bank = `(byte_addr / 4) mod 64`. A read is served in phases and
conflicts count within a phase: `b64` two phases of 32
consecutive lanes, `b128` four phases of 16 lanes in a non-consecutive pattern ({T0–3, T12–15, T20–23, T24–27},
{T32–35, T44–47, T52–55, T56–59}, {T4–7, T8–11, T16–19, T28–31}, {T36–39, T40–43, T48–51, T60–63}): with one 256 B row
per lane, putting each of these phases on one 16-byte slot read 1.51× slower than putting each 16 consecutive lanes on
one *(field, E31)*. `ds_read_b32` and every `ds_write` width conflict over 32 banks. Count the ways as the most lanes
of one phase on one bank, but price them as ways/2 − 1: a 2-way conflict costs nothing measurable. *(field, E31)* On a
probe (one wave per CU, 256 workgroups, 8 reads in flight), `ds_read_b32` at a 2-dword lane stride, `b64` at 2 × 8 B
and `b128` at 2 × 16 B read the same as conflict-free; `ds_read_b32` at a lane stride of 4, 8, 16 and 32 dwords cost
1.17×, 1.52×, 2.22× and 3.62× the conflict-free time, and 32, 64, 96 and 128 dwords all cost the same (a wait after
each read: 32 dwords 1.98× one dword). For `b64`/`b128`, count the stride in 8- or 16-byte units: an odd stride is
conflict-free, 2 units cost nothing, 4 units do (`b64` 1.15×, `b128` 1.20×). A conflict costs more the more waves
share the CU's LDS: at a 64-dword lane stride `ds_read_b32` took 4.1× and `ds_read_b128` 2.6× the contiguous read
with one wave per CU, 13.4× and 7.3× with four *(field, E38)*. For more waves or mixed widths, measure the pattern with
a lane-offset probe.

- **Swizzle or pad.** XOR swizzle when the access pattern is regular and LDS headroom is tight; padding when
  a small stride bump removes the conflict and the swizzle arithmetic would clutter the address code.
  gfx950's 160 KiB LDS often leaves room for padding. Derive any swizzle or padding from the bank rule
  above for each access (32 banks for `ds_read_b32` and `ds_write_b32`/`b64`/`b128`, 64 for `b64`/`b128` reads;
  `../hardware/gfx950/memory_and_sync.md` §4.2, for `b128` the trace section cited above); a layout you did not
  derive that way is unverified. *(field, E31)* Lane strides of 32 and 64 dwords cost the same for `ds_write_b32` and
  `ds_write_b128` (32 banks), while `ds_read_b64` at a 128 B lane stride ran 1.58× faster than at 256 B (64 banks).
  A layout the rule calls 2-way needs no fix; fix 4-way and up first.
- Padding must keep the 8- or 16-byte alignment a `ds_read_b64/b128` needs. A misaligned `ds_read_b128` still
  returns the right bytes on gfx950, but slowly: *(field, E39)* 64 lanes at a 130 or 132 B row stride (`+1 element`
  on 64 fp16, or one dword) read 2.43× slower than at 144 B (+16 B), and slower than the unpadded 128 B stride with
  its 8-way conflict (1.61× the 144 B time). A misaligning pad is worse than none; pad by whole 16-byte slots, or
  swizzle.
- **Declare 16-byte alignment on a 16-byte LDS read** where LLVM cannot prove it. *(field, E40)* From LLVM IR (the
  FlyDSL and Triton path), gfx950 codegen splits a 16-byte LDS load at align 4 into two `ds_read2_b32` and at align 8
  into one `ds_read2_b64`; at align 16, and at align 1 in unaligned mode, it emits one `ds_read_b128`. *(field, E39)*
  At the same addresses the split reads 1.22× (`ds_read2_b64`) and 1.86× (two `ds_read2_b32`) slower when
  conflict-free, and 2.54× and 4.73× at an unpadded 128 B row stride. Check the ISA for `ds_read2` where you
  expected `ds_read_b128`.
- Compare `SQ_LDS_BANK_CONFLICT` against the floor you computed by hand, not against zero.

In FlyDSL: `../flydsl/gemm.md` § datapath §3.

## 4. Waits around LDS

- **Same wave, write then read: no wait.** LDS operations of one wave complete in order;
  `llc -mcpu=gfx950` emits `ds_write_b32` directly followed by `ds_read_b32` of a neighbouring lane's
  slot.
- **Another wave reads what you wrote:** the writer waits `lgkmcnt(0)`, then everyone meets at
  `s_barrier`.
- **A ring barrier that lets the next DMA refill a slot the waves have read waits `lgkmcnt(0)` as well as
  `vmcnt`.** `vmcnt` counts the DMA; the waves' own `ds_read`s of that slot count in `lgkmcnt`, so after
  `s_waitcnt vmcnt(N)` and `s_barrier` alone a wave can still have them in flight when the refill is issued, and the
  DMA overwrites what they read. Write `s_waitcnt vmcnt(N) lgkmcnt(0)` before the barrier. *(field, E37)* On FlyDSL
  bf16 column-strip ring GEMMs whose barriers waited `vmcnt` only, run beside a second process issuing bf16 matmuls
  on the same GPU, N 4096 × K 8192 gave wrong output at m = 2 in 40.5 of 600 calls and different bits for the same
  input in 72 (m 1, 4 and 8: none); N 8192 × K 4096 was wrong in 265.5–355.5 of 600 calls at m 1, 2 and 4, in 1.5 at
  m 8 and in none at m 16 (medians over runs). With `lgkmcnt(0)` added to both waits: 0 wrong and 0 differing at
  every m. Run alone, the `vmcnt`-only build was right in 600 of 600 calls at m 1, 2, 4 and 8, so a check that runs
  the kernel by itself passes it: test a ring kernel for bitwise repeatability beside another process issuing GPU
  work. The wait costs nothing measurable (no difference at N 4096 m 1, 2, 8 and N 8192 m 2, 16). One spare ring slot
  between the slot read and the slot refilled is also correct, but takes a stage out of flight: no difference with an
  8-slot ring (m 1, 8), 1.57× slower with a 3-slot ring (m 2). Prefer the wait unless the ring is deep. The loop with
  the wait, from the twin kernel for N 8192 × K 4096 (`issue(st)` sends the DMAs that fill ring slot `st % NS`), is in
  `../cases/bf16_ring_refill_barrier.md` §1.

  Not this: `f"s_waitcnt vmcnt({vm})\n\ts_barrier"`. The `ds_read`s of the stage before can still be in flight when
  `issue` refills their slot.
- **A FLAT (generic-address) access counts in both `vmcnt` and `lgkmcnt`, and its lgkm count retires before the
  data arrives.** *(field, E4)* In a one-wave probe, every lane still held its sentinel after `flat_load_dword` +
  `s_waitcnt lgkmcnt(0)`, and none did after `vmcnt(0)`, on a line read before and on an evicted one. The flat
  load's `lgkmcnt(0)` took 100 `s_memtime` ticks against 60 after a `global_load` (120 against 80 on an evicted
  line); `vmcnt(0)` took the same for both, about 150 ticks on a line read before and 1030 on an evicted one. Wait
  `vmcnt` for a flat load's data; its extra lgkm count also delays an `lgkmcnt(0)` meant for LDS. Keep hot-loop
  pointers in the buffer or global address space.
- `lgkmcnt` also counts scalar memory loads, which return out of order. A long stall on
  `s_waitcnt lgkmcnt(0)` may be an `s_load`, not LDS; keep scalar loads out of that window instead of issuing
  them there to overlap with the LDS wait.
- LDS data operands may be AGPRs on gfx950: `ds_read_b32 a0, v1`, `ds_read_b128 a[0:3], v1`,
  `ds_read_b64_tr_b16 a[0:1], v1` and `ds_write_b128 v1, a[0:3]` assemble, and an AGPR → `ds_write_b128` →
  `ds_read_b32` → AGPR round trip returned the written value in 64 of 64 lanes *(field, E42)*. Only the address
  must be a VGPR: the assembler rejects `ds_read_b32 a0, a1` and `ds_write_b32 a1, v0`.
- `lgkmcnt` is a 4-bit field (max 15) and `vmcnt` a 6-bit field (max 63).
- **A compiler-visible LDS DMA puts compiler waits before your `ds_read`s.** The backend cannot prove which reads
  alias the DMA's destination, so it inserts `s_waitcnt vmcnt(…)` before them. *(field, E43)* On the FlyDSL bf16
  column-strip ring GEMMs (N 4096 × K 8192 at m 1–8, N 8192 × K 4096 at m 2–16), the DMA issued as the
  `raw_ptr_buffer_load_lds` intrinsic got 2–11 such waits in the final ISA: `vmcnt(0)` only at N 4096 m 4, partial
  `vmcnt(N)` elsewhere, which still wait on the stage just refilled. Against the same DMA in inline asm with the
  kernel's own `vmcnt(N) lgkmcnt(0)` barrier wait, the intrinsic build was 15.0% slower at N 4096 m 2, 7.4% at
  m 4 and 16.0% at N 8192 m 8; at the other four places (N 4096 m 1 and 8, N 8192 m 2 and 16) it was 2.1–3.4%
  slower, a gap small enough to differ by GPU, to be timed at your own shape. Read the final ISA for compiler waits
  between your DMA and your `ds_read`s. To remove them, issue the DMA or the `ds_read`s in inline asm
  (Turbo does it for its `ds_read`s: `vmcnt_hint`, `_packed_ds_read_tr_offsets`, GH:1783) and supply the counted
  wait yourself; an asm `ds_read` must also drain its own `lgkmcnt` before the consumer, because the compiler does not track it. Or issue the
  untracked async LDS DMA and wait by group count (`asyncmark` / `wait.asyncmark`): the backend inserts no wait
  for it.

In FlyDSL: `../flydsl/gemm.md` § datapath §4.

## 5. Global → LDS DMA

| | gfx950 |
|---|---|
| `buffer_load_dword … lds` | yes |
| `buffer_load_dwordx4 … lds`, `global_load_lds_dwordx4` | yes (16 B/lane) |
| `ds_read_b64_tr_b16` and the other transpose reads | yes |

- An LDS DMA is a VMEM load that writes LDS: it counts in `vmcnt` like any other load.
- The MUBUF immediate `offset` is 12 bits. `llvm-mc` encodes `offset:4096` and `offset:8192` as `offset:0`
  without an error, so a hand-written offset of 4096 or more silently reads the wrong place *(field, E44)*. On
  gfx950 the LDS-DMA immediate is added to the LDS destination (M0 + imm + lane·16) and to the memory address alike
  (immediates 1024 and 2048 moved both by that many bytes), so a wave-major fill whose steps are 1 KiB apart can
  share one M0 write across four steps (immediates 0–3072). What that buys depends on what bounds the loop.
  *(field, E44)* On a probe of 256 workgroups of 4 waves, one 16 B DMA per lane per step and 0–64 bf16 MFMAs per
  four steps, one M0 write per four steps showed no difference from an `s_add_u32 m0` per DMA when streaming 1 GiB
  from HBM (0–64 MFMAs) or with the data in L2 and 0–32 MFMAs; with the data in L2 and 64 MFMAs it was 3.3% faster,
  a gain small enough to differ by GPU, to be timed at your own shape. Expect nothing from it in an HBM-bound loop;
  it frees SALU issue slots and address registers, which counts only where issue bounds the loop.
- In a hand-written LDS DMA, cache bits go before `lds`: gfx950's assembler rejects `offen lds nt`
  ("invalid operand for instruction") and accepts `offen nt lds`.
- The M0 base of an LDS DMA must never go negative, even when the immediate brings the sum back into range:
  M0 = −1024 with `offset:2048` wrote none of its 1 KiB into the workgroup's LDS, while M0 = 1024 with `offset:0`
  wrote all of it *(field, E45)*; see `correctness.md` §5.

**How Turbo issues the DMA** (`G2SLoader`, GH:305-386):
- One 16 B DMA per lane: each 64-lane wave's `buffer_load_dwordx4 … lds` writes 1 KiB per step *(field, E44)*.
- The per-lane global offsets are computed once, before the loop, from the lane and wave ids
  (`compute_global_swizzle`, GH:234-253) and reused in every K iteration, so the hot loop has no address
  VALU. The wave-uniform K offset rides the SGPR `soffset`, which gfx950's range check also counts (§8).
- **M0.** In the whole-loop asm each fill is `s_add_u32 m0, <pool base>, <step·nwaves·1024>` followed by
  `buffer_load_dwordx4 … offen lds`. The MXFP4 kernel uses a **wave-major** layout instead: each wave's
  chunks are contiguous, so consecutive steps are 1 KiB apart and ride the 12-bit immediate. One M0 write
  then covers a 4 KiB window (`g2s_lds_imm`, GH:294; `_MXFP4_G2S_IMM`, FP4:583-586). The immediate applies
  to the memory address too, so pre-subtract it from the global voffset. A voffset made negative by that is fine
  as long as voffset + immediate is in range: *(field, E45)* with a raw buffer and `soffset` 0, lane·16 − 1024 with
  `offset:1024` and lane·16 − 16 with `offset:16` read all 256 dwords right, also with `num_records` exactly the
  1 KiB read. A negative voffset with a non-zero `soffset` or a strided buffer resource was not tested; probe it
  before relying on it.

In FlyDSL: `../flydsl/gemm.md` § datapath §5.

## 6. What a global access costs

- **For data in L2, an instruction costs by the 128 B lines it touches, or by 64-byte chunks where adjacent
  instructions read the rest of each line; fewer bytes do not make it cheaper.** *(field, E32, E35)* 1 KiB per
  instruction over 32 and 64 lines cost 1.7–1.9× and 3.3–3.9× 8 full lines (loads, LDS DMA and stores alike) where
  adjacent instructions read the rest of each line, and 16 half lines whose rest no instruction read cost 1.89×; a quarter
  of the bytes from the same lines saved nothing.
  From HBM, loads and LDS DMA paid only for total traffic in whole lines; stores still paid 1.6–1.8× at 32 and 64 lines.
  *(field, E10, E11)* On a grouped GEMM, narrowing a `buffer_load … lds` to a quarter of its width with the
  same lines touched bought 0.14%; cutting the lines one instruction touches from 8 to 1 at the same
  instruction count bought 20.2% in a timing-only probe whose output was wrong. Storing an fp6 A operand
  densely (96-byte rows) saved 25% of the bytes but scattered each wave's DMA over 64 lines and lost 26.6%;
  re-tiling it so a wave's 64 lanes read 1 KiB contiguously turned the same byte saving into +2.0%. On these
  LDS DMA reads, merging requests paid only where it also cut the lines touched.
- **Whether halving `tile_k` to buy stages pays depends on the kernel.** bf16 `tile_k` 32 fills 64 B, half a line.
  *(field, E12, E13, E14)* On three Kimi-K3 bf16 GEMMs at K = 7168, `tile_k` 64 → 32 with 3–6 stages lost 4–17% at
  M ≈ 900–16k and 31–43% at M = 80–112; in a Triton bf16 GEMM at K = 4096 the same trade at equal LDS ranged from
  5% slower (M = 4096) to 8% faster (M = 128) *(field, E33)*. Measure it on your kernel.
- **A contraction stride ≡ 64 mod 128 bytes straddles lines.** Padding K so the row pitch is a
  multiple of 128 B removes the straddle.
- **Price the C store before optimizing it.** *(field, E17)* An instruction-class ablation of one fused
  epilogue put 6.3% on the stores at K = 4096; removing the VALU that feeds them read +0.43% and +0.52%,
  both within noise. Store cost is estimated to scale with 1/K (C bytes per FLOP), not with tile shape;
  only K = 4096 was measured.
- **LDS immediates have windows.** The DS offset is a 16-bit immediate, so a constant LDS base at or above
  `0x10000` has to go into the address VGPR (`ds_read_b128 … offset:65536` does not assemble; the limit is on the
  immediate, not on the address), and `ds_read2st64`'s 8-bit offset (256-byte units)
  breaks when tiles widen. *(field, E20)* On a cast kernel, doubling the row stride from 512 to 1024 B
  pushed offsets out of that window and the paired reads split: +38% `ds_read` instructions per unit of
  work (84 → 232 for twice the work).

## 7. Prefetch inside the K loop

- Carry everything the next iteration needs — scale values and addresses, not only the tiles.
- **Prefetch pays only when nothing else hides the load latency; what decides is workgroups against 256 CUs.**
  *(field, E46)* On a Triton bf16 GEMM (256×128×64 tile, 8 waves, one workgroup per tile), one K tile in flight
  against none was 1.35× faster with 16 tiles (m 512, n 1024, k 16384) and 1.33× with 128 tiles (m 4096, n 1024,
  k 1024), where only the tile's own MFMAs can fill the latency. With 512–2048 tiles it was 6–14% slower (m 4096,
  n 4096, k 4096; m 8192, n 8192, k 128 and 512) and 3.5% slower at m 8192, n 8192, k 8192 (a small gap, to be timed
  at your shape): other workgroups on the CU already overlap the loads, and the prefetch's registers and LDS only
  lower occupancy. The crossover lies between 128 and 512 tiles. With fewer tiles than CUs, add the prefetch; with
  several workgroups per CU, time it with and without, and read the VGPR and LDS counts of both builds. Work that
  can fill the latency: next-tile loads, address arithmetic, MFMAs that do not depend on the load in flight,
  epilogue setup that touches no data in flight. The general transformation (prologue, loop-carried buffers,
  epilogue) is `../flydsl/guides.md` § prefetch-data-load.
- **Prefetch depth and tile order are separate levers; time both, and time every depth.** *(field, E21)* On the same
  GEMM under an L2-unfriendly tile order (round-robin over XCDs, `GROUP_M` 1), 3 K tiles in flight against 2 were
  8.7% faster at 8192×8192×8192 and 11.8% at 4096×4096×4096, 3.0% at m 8192, n 8192, k 512 (a small gain, to be
  timed at your shape), and showed no difference at k 128 (2 K steps per tile, nothing left to prefetch). Fixing the
  order (XCD remap and `GROUP_M` 4) at 2 stages bought 4.6% at 8192³ and 3.5% at 4096³ (small gains), showed no
  difference at k 128 and lost 5.2% at k 512; at 8192³ the deeper prefetch under the bad order (1049 µs) beat the fixed order at
  2 stages (1090 µs). Depth is not monotonic: with the good order, 3 stages beat 2 by 5.5–27% at four shapes
  (m 512 to 8192, k 1024 to 16384) but lost 3.5% at k 512, and no prefetch beat 2 stages with 512–2048 tiles (above).
  The bad order cost this kernel at most 4.6%, so no place here was bound by L2 capacity, and what depth buys there
  was not measured; for the tile order see `schedule_and_locality.md` §2.
- A prefetch that pushes the kernel over a register tier lowers occupancy, which may or may not cost more than it
  hides: re-read `.vgpr_count` and the spill count after adding one, and time both
  (`../flydsl/guides.md` § prefetch-data-load).
- **Gate a prefetched load exactly as its consumer is gated**, in the prologue and in the loop body. A
  load behind a mode flag (e.g. a scale load that only one quantization mode needs) that is gated
  differently in the two places feeds the consumer a value from the other branch.

In FlyDSL: `../flydsl/gemm.md` § datapath §7.

## 8. Buffer descriptors: per-tile i64 rebase, pinned to SGPRs

The buffer descriptor's `num_records` and the per-lane `voffset` are 32-bit, so one descriptor addresses
at most 4 GiB.
- **Fold each tile's large base into the descriptor's 64-bit base** and keep only the in-tile offset in
  `voffset`/`soffset` (`make_fp8_buffer_tensor_rebased`, GH:118-147). Bound `num_records` to the rest of the
  tensor from that base: out-of-range M/N/K reads then return zero for free. The ISA's raw range check counts
  only `voffset` and the instruction offset, but on gfx950 an address pushed past `num_records` by `soffset`
  alone is out of range too, so a padded row reached through `soffset` also reads zeros
  (`../hardware/gfx950/memory_and_sync.md` §2.3).
- **Pin base and `num_records` with `readfirstlane`.** A value the divergence analysis cannot prove
  uniform (a loaded id, an inline-asm result, anything derived from a VGPR) lands in VGPRs, and a descriptor built
  from it puts every buffer access behind a readfirstlane waterfall (`_readfirstlane_i32`, PR:338-344).
  *(field, E47)* On aiter's FlyDSL bf16 GEMM (256×256×64 tile, 2 stages, 8 waves), a divergent `num_records` cost
  1.21× with 16 tiles (m 256, n 4096, k 4096: 64 K steps per tile), 1.17× with 8 tiles (m 512, n 1024, k 7168:
  112 K steps), 1.10× with 256 tiles (4096×4096×4096) and 1.07× with 512–1024 tiles (m 4096, n 8192, k 1024;
  8192×8192×8192): it costs most where few workgroups against 256 CUs leave the loads exposed, and it never paid.
  `readfirstlane` on the value gave the uniform time back (no difference at all five shapes). To confirm, compare the
  `v_readfirstlane_b32` and `s_and_saveexec_b64` counts around the K loop's `buffer_load`s with a build whose
  descriptor is uniform.
- When one operand's strided traversal spans 2³² bytes or more, rebase the descriptor per load (the
  `rebase` mode of `G2SLoader`). Clamp the shifted `num_records` at 0 for tiles past the end.
- Check SNR on both sides of any 2³¹-element limit the toolchain has, such as an int32 shape pack. Equal SNR
  does not prove there is no overflow break: one that corrupts only a few elements may barely move SNR, so also
  compare the elements past the limit with a reference.

In FlyDSL: `../flydsl/gemm.md` § datapath §8.

## 9. K-row operands: hardware transpose reads

- `ds_read_b64_tr_b8` (fp8) and `ds_read_b64_tr_b16` (bf16) read a K-row tile (stored `[K, ·]`) from LDS directly into MFMA
  operand order (gfx950 only). Turbo runs NN and TN natively with them, with no transposed copy of either
  operand (`S2RLoaderTr`, GH:1831-1963).
- The lane→element map of a transpose read is fixed by the hardware and stays inside each 16-lane group, but each
  lane's own 8-byte-aligned address picks the row (8 fp8 or 4 bf16 elements) the group transposes, so rows may sit
  anywhere in LDS (`ds_read_b64_tr_b8`: lane l, byte b comes from byte l mod 8 of the row read by group lane
  2b + ⌊(l mod 16)/8⌋) *(field, E34)*.
- *(field, E25)* Do not "halve the instruction count" by replacing four `ds_read_b64_tr_b8` with two
  `ds_read_b128` at the same addresses. On a grouped GEMM the probe took the wgrad speed score (higher is
  faster) from 0.971 to 0.566: transpose-read base addresses are laid out per transpose unit, and `b128` at
  those addresses collides on banks. The instruction and the LDS layout must change together.
- A transpose-read operand costs more LDS instructions per MAC than a K-contiguous one: 8 B per read
  against 16 B. An MXFP8 NT grouped GEMM's steady state ran an estimated 11–14% faster per K iteration
  than an fp8 TN grouped GEMM with the same 256×256 tile, which also differs in wave count and in
  accumulator registers.

## 10. Operand layout: preshuffle or permute in the fill; keep rows on cache lines

There are two ways to get an operand into MFMA order without a runtime shuffle:
- **Preshuffle it on the host.** With B preshuffled to `[N/16, K_bytes/64, 4, 16, 16 B]`, each
  `buffer_load_dwordx4` lands in MFMA register layout and B skips LDS (FlyDSL's `preshuffle_gemm` takes this
  layout and reads B from global memory straight to registers: `../flydsl/guides.md` § gemm-optimization (FlyDSL's §12)).
  The cost is a host-side pass, paid once for weights that do not change between calls.
- **Permute rows in the fill.** Changing only which global row each G2S load fetches reorders a lane's
  n-fragments with no runtime cost, and the LDS image, swizzle and reads stay the same
  (`compute_global_swizzle_pair`, GH:256-267; epilogue use in `epilogue.md` §3). Turbo's fp8 grouped
  GEMM and, for B when its gate allows, its MXFP8 dense GEMM use this and need no offline step, which matters where weights change
  between calls (`grouped_gemm/grouped_gemm_fp8_kernel.py:1240`, `gemm/gemm_mxfp8_kernel.py:97-111, 359, 719`); its fp8
  tensorwise dense GEMM pairs columns through a DPP neighbour exchange in the epilogue instead (GH:1113-1115).

- **Keep every operand row on a 128 B line.** Take the row stride from the tensor, not from K, so a
  caller can pad rows (`row_bytes`, FP4). For MXFP4, `K % 256 == 0` is what puts the row stride `K/2` on
  a 128 B line; it is not a kernel constraint. *(field, E48)* On aiter's Triton MXFP4 GEMM (`gemm_afp4wfp4`,
  256×256×256 tiles at m ≥ 2048, 32×32×512 at m 64), with K fixed, a row stride 32, 64 or 96 B past the line cost
  1.056–1.145× at every shape tried (m 64–32768, n 5120–16384, K 512–7168; 64 B the cheapest phase), no less at
  m 64 than at m 32768. When K is not a multiple of 256, pad K, not only the stride: *(field, E49)* at K 2880, 2944 and
  3008 (m 64, 2048 and 32768, n 5120), zero-padding K to 3072 ran 1.08–1.20× faster than K-tight rows, while padding
  only the row stride to 1536 B bought 1.030–1.079× (under 5% at five of the nine places, gains that can differ by
  GPU): on this kernel the masked K tail costs more than the extra MACs. Pad K when memory allows; if only the
  stride can be padded, time the tail at your shape.

In FlyDSL: `../flydsl/gemm.md` § datapath §10.

## 11. MX scales

- **Pack four E8M0 bytes per dword.** The scaled MFMA picks a byte with `op_sel` (`scale_opsel(k, pack) = k % pack`,
  GH:114). The field is 2 bits, so 4 is a hardware limit. **Before spending work on scale loads, prefetch them one
  K tile ahead.** *(field, E28)* On a FlyDSL MXFP8 × MXFP4 fused-MoE stage 2 (four E8M0 per dword; model dim 3584,
  112 local experts, top-16; inter dim 384 and 3072, 3–24 K tiles, 8–2732 tokens), a probe with no A-scale loads at
  all (K tile 0's scales reused) showed no difference from the kernel with its A scales prefetched one K tile ahead
  at all five shapes. Loading them at the K step instead cost 1.21× at 8 tokens (32×256×256 tile, 12 K tiles),
  1.40× at 2732 tokens (128×256×128, 24 K tiles), 1.08× at inter dim 384 (3 K tiles), 2.4% at 893 tokens (a small
  gap, to be timed at your shape) and no difference at 32 tokens with a 32×128 tile. Once the scales are prefetched,
  packing or other scale-load work has nothing left to recover. At your shape, time the kernel against a probe that
  reuses the k = 0 scales: no difference means the scales are hidden.
- **A wrong `op_sel` silently scales by another K block's exponent.** With scales from quantizing `randn` data the
  exponents sit within a few steps of each other, so the error stays small: *(field, E50)* on the same stage 2, a
  build that used K tile 0's A exponents at every K tile kept 23.6–29.4 dB SNR against the correct kernel, which a
  20 dB gate passes. With uniform random A exponents (117–137) the same bug read −2.3 to +2.2 dB. Use random
  exponents in the correctness probe, or gate at 30 dB or above.
- **Scales can skip LDS.** Turbo's MXFP4 loads them with `buffer_load_dwordx4` straight into pinned VGPRs
  (FP4:1393-1417). The LDS path delayed consumption by the refill-ahead distance, so a direct load
  must offset its K position by that lag.
- **Do the scale preshuffle in the same host call.** One host call launches the preshuffle kernel and then the
  GEMM, so the repack runs in stream order with no extra host dispatch. A caller that reuses weights can instead
  preshuffle their scales once; a kernel that keeps nothing between calls cannot (`workflow.md` § The round discipline).
- Never store E8M0 scales with a non-temporal hint (`epilogue.md` §5).

In FlyDSL: `../flydsl/gemm.md` § datapath §11.

## 12. Block scales: one fp32 per 128 of K, per row of A and per 128 columns of B

- **S_b is the same for a whole wave when the wave's columns lie in one 128-column block: load it with scalar
  loads.** aiter's fp8 block-scaled 8-wave kernel (aiter 0.1.30) does: its waves take 64 columns each, and the two
  S_b of the tile's 128-column halves come by `s_buffer_load_dword` once per K tile, with no LDS stage (S1). Other
  ways FlyDSL kernels take S_b and S_a·S_b are in `../cases/a8w8_n4096_k_sweep.md` § Mechanism (an LDS table built
  in the prologue, invariant loads, `readfirstlane` of a vector load); none was timed against another on one kernel.
- **S_a is per row, so a 16-row tile uses 16 of a per-lane load's 64 lanes.** The other 48 can fetch the next three
  K blocks' scales in the same load and be handed over with `ds_bpermute`: one load per four K blocks. Not timed:
  race it against one load per K block.
- **A tile width that does not divide 128 puts a wave's columns in two S_b blocks.** Load both and select per
  16-column sub-tile where the partial is scaled, load one scale per sub-tile, or cut the tile at the block
  boundary. Which is cheapest was not timed.

In FlyDSL: `../flydsl/gemm.md` § datapath §12.

## Related
`mainloop.md` · `schedule_and_locality.md` · `epilogue.md` · `correctness.md` ·
`attribution.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- (§2) **Transpose reads need a wave term too.** With a 1024 B per-wave chunk stride, every wave's
  transpose reads hit the same banks. Turbo XORs the chunk index with `W << 1` on both sides (`wswz`,
  GH:1809-1830, 1863). *(field, E2)* On a grouped GEMM with that stride, bank conflicts went from 14% to 0%.
- (§3) **Zero conflicts is not a speedup and LDS is not the bound until a probe says so.** *(field, E3)* An
  attention kernel whose `WAIT_INST_LDS` came to 81% of its CU-cycle budget gained nothing measurable
  (−0.25%, −0.09% and −0.09%, all noise) when each of three LDS read classes was halved in turn; the
  stall counter could not say whether LDS bounded it. Use a halve-the-reads probe
  (`attribution.md`).
- (§4) *(field, E36)* In Turbo's 8-wave fp8 TN kernel, moving only A's `ds_read`s from the intrinsic into asm with
  `vmcnt(3)` gave +15.6% at 8192×8192×28672 and +7.4% at K = 4096. `vmcnt(3)` was the deepest setting that stayed
  bitwise repeatable *(field, E5)*. Keeping the compiler-issued DMA and emitting the read as an `llvm.load` from
  `!llvm.ptr<3>` carrying an `alias_scopes` attribute got no compiler wait *(field, E29)*, so the counted wait is
  yours.
- (§5) *(field, E7, E8, E9)* Turning the LDS-DMA immediate off cost one MXFP4 dense GEMM 0.77% of an 18-cell geomean
  (an estimated ~0.9% on each cell that used it); on an MXFP8 grouped GEMM and on an A6W4 GEMM the wave-major fill
  read within noise.
- (§6) **Stores go out in 64-byte requests on gfx950.** Pairing two columns per lane halves the request
  count, 2.36e7 → 1.21e7 write requests on a grouped fp8 GEMM *(field, E16)*; `dwordx2` alone only cuts
  instruction count. Watch `TCP_TCC_WRITE_REQ` and `TA_BUFFER_WRITE_WAVEFRONTS` together.
- (§6) **Separate `nt` from whole-row coalescing before crediting either.** *(field, E18, E19)* On one shape,
  dropping `nt` from the C stores cost 10.8% with whole-row stores and 10.4% with half-row ones (0 of 61
  rounds faster): there the bit was the gain. A whole-row against half-row reading taken on another shape
  cannot split the two. After a tile change silently turned coalescing off, restoring it with `nt`
  unchanged saved 2.2%. Both are per-shape, per-tile choices. Choose `nt` per load by reuse class (scale
  streams that are re-read stay cached).
- (§7) **Bypassing LDS for an operand several waves share costs twice.** Each wave reloads it from global,
  and at one workgroup per CU nothing hides the longer L2 latency. *(field, E22, E23)* In an 8-wave kernel, B
  direct-to-VGPR reached 77.8% of the throughput of B through LDS; A direct-to-VGPR ran 2.5× slower on a
  long K. B can go straight to VGPRs when it is preshuffled and each wave owns its own N slice, as in the
  2-stage baseline of `mainloop.md`.
  Private rows did not rescue a row-major A on a bf16 GEMM with a cold L2: it must then be loaded in the MFMA lane
  layout or permuted in registers. *(field, E30)* At m = 512 with 8×1 waves, each owning its A rows, both lost
  8–32% to A through LDS, while contiguous loads of the same rows (wrong output by design) were as
  fast as it or up to 3% faster.
- (§8) *(field, E24)* On a grouped fp8 GEMM, leaving the rebased descriptor's base and `num_records` in VGPRs cost
  16% (gate_up) and 13% (down).
- (§9) Pack a fragment's reads onto shared base VGPRs with immediate offsets to avoid an address-register spill
  (`_packed_ds_read_tr_offsets`, GH:1783-1805). Turbo's four reads of one fragment use two bases, as the first two
  differ by a runtime XOR no immediate can express (GH:1903-1907).
- (§10) *(field, E26)* On Turbo's MXFP4 dense GEMM with the block count fixed, row phases of 64, 32 and 96 B cost
  +8.4%, +11.6% and +12.0%.
- (§11) *(field, E27)* Where the scale loads were exposed, on a grouped GEMM's variable-K wgrad, going from 1 to 4
  E8M0 bytes per dword cut VMEM instructions by 14% and gained 5–8%.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The Kimi-K3 tuning runs installed `flydsl==0.3.2`. Where a record is not dated, the month is that of the
earliest record that has the number.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] A-tile swizzle arms over the fixed `Swizzle(3,3,3)`, 16 B slots: `tile_k` 256: no swizzle 1.2422 at 8192×8192×8192, 1.2017 at 512×4096×4096, 1.2078 at 2048×4096×4096, 1.1806 at 4096×4096×1024; `tile_k`-derived `Swizzle(5,3,5)` 0.9575, 0.9655, 0.9640, 0.9535; the 8-bit path's rule taken literally (`Swizzle(5,4,5)`, 32 B units) 0.9695, 0.9779, 0.9758, 0.9619; `tile_k` 128: no swizzle 1.7874 (8192³) and 1.2669 (512×4096×4096), derived `Swizzle(4,3,4)` 0.9890 and 0.9890, `Swizzle(4,4,4)` 1.0010 and 1.0018 (no difference); control 1.0000; arm medians at 8192³: `tile_k` 128 1090.1 µs, `tile_k` 256 1667.3–1742.1 µs (aiter's FlyDSL bf16 preshuffle GEMM, A to LDS by synchronous copy, 128×128 tile; m×n×k as listed) check: checks/gemm__datapath__02_2_swizzle_at_16_byte_granularity_compose/check_1.py
- E2 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 LDSBankConflict] XOR-ing `W << 1` into the chunk index on the G2S write and on the transpose read took LDSBankConflict from 14% to 0.00% at a 1024 B chunk stride (grouped fp8 TN wgrad, 4 waves, two LDS pools, MoE expert shapes at m=2048 and 4096)
- E3 [2026-08, gfx950, FlyDSL ?, N=7, same-process interleaved A/B, ISA counts checked] `SQ_WAIT_INST_LDS` came to ~81% of the CU-cycle budget; halving each of three LDS read classes in turn (`ds_read_b128` 384 → 320 and 384 → 256, `ds_read_b64_tr_b16` 1536 → 1280) read −0.25%, −0.09% and −0.09%, all noise (base won 3/7, 3/7, 2/7), recorded as 0.0% (gpt-oss fused attention backward, B=3 S=8192 Hq64 Hkv8 D64)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `s_memtime` ticks from load issue to wait done in a one-wave probe, 40 launches per run, median, run again on a second GPU] 4 B per lane: `flat_load_dword` + `lgkmcnt(0)` 100 ticks on a line read before and 120 on an evicted line, `global_load_dword` + `lgkmcnt(0)` 60 and 80 (flat over global 1.6847 and 1.5053); `vmcnt(0)` 152 (flat) and 148 (global) on a line read before (1.0005, no difference), 1030 and 1030 on an evicted line (1.0041); lanes of 2560 still holding the sentinel right after the wait: 2560 after `lgkmcnt(0)`, flat and global, 0 after `vmcnt(0)`; control 1.0000 (HIP probe) check: checks/gemm__datapath__04_4_waits_around_lds/check_2.py
- E5 [2026-05, gfx950, FlyDSL ?, N=? for timing and 1000 runs for determinism, TF/s through the public entry] issuing A's `ds_read_b64_tr_b8` in inline asm as well as B's, which removes the compiler's `vmcnt(0)` drain before A, with `GROUP_M=1` (+2.5% against `GROUP_M=2`), `vmcnt_hint=3` (+1% against 2), `agpr_alloc=0` and an inline-asm MFMA (`asm_mma=2`): 2580 → 2768 TF/s (+6.8%) against the candidates with compiler-issued A reads; `vmcnt_hint=3` stayed deterministic over 1000 runs, `vmcnt_hint` ≥ 4 raced (dense fp8 tensorwise TN, 8192×8192×28672; Primus-Turbo commit ba6d40f8)
- E7 [2026-08, gfx950, hand-written HIP probe, N=?, LDS placement check, then the tuning run bench] `buffer_load_dwordx4 … lds offset:N` adds N to the LDS address (M0 + N + TID·16) and to the memory address (the data landed at LDS dwords 256/512 while lane 0 still read element 0); a wave-major fill sharing one M0 write then read −0.23% and −0.46% in two samples against a 0.55% noise band and was priced at 0 (MXFP8 grouped GEMM, gpt-oss, six balanced cells)
- E8 [2026-09, gfx950, FlyDSL 0.2.4, N=1 per arm, a GEMM tuning run's scorer: geomean over 18 dense MXFP4 cells (6 gpt-oss, 12 Llama)] turning the LDS-DMA immediate off on all 18 cells read 0.9980 against a 1.0057 baseline (−0.77%); 16 of the 18 cells use it, recorded as −0.87% per affected cell; the hot loop grew from 381 to 404 instructions, all `s_add_u32 m0` (Primus-Turbo MXFP4 dense GEMM)
- E9 [2026-10, gfx950, FlyDSL ?, N=3, six-shape A6W4 forward scorer] a wave-major A fill with the K-tile offset in `soffset` and each step in the 12-bit immediate cut the hot loop from 949 to 879 instructions; the scorer read 3964.08/3954.31/3951.09 against 3950.12/3952.65/3956.84, recorded as 0% (A6W4 forward GEMM, six training shapes)
- E10 [2026-08, gfx950, FlyDSL ?, N=1 per probe, gm_tf in the same session as baseline reads 4076.3/4065.3] `buffer_load_dword` in place of `dwordx4`, same lines touched: 4082.0 (+0.14%); every lane on one address, so one instruction touches 1 line instead of 8 (timing only, wrong output): 4901.6 (+20.2%) (gpt-oss MXFP4 grouped GEMM)
- E11 [2026-10, gfx950, FlyDSL ?, N=1 (dense rows) and N=5 (re-tiled) against 3 baseline reads, six-shape A6W4 forward scorer] fp6 A stored at 96 B per row: 2847.61 (−26.6%); stored densely with a 64-row preshuffle: 3959.89/3960.54/3953.53/3950.35/3960.10 against 3901.73/3881.19/3878.16, median +2.03% (A6W4 forward GEMM, six training shapes)
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=50 graph replays (median), scratch CUDA-graph timer] `tile_k` 32 with 4 stages against the current `tile_k` 64 rows: m=2732 220.40 against 190.35 µs, m=16384 1364.94 against 1204.59 µs (Kimi-K3 bf16 GEMM N=6144 K=7168)
- E13 [2026-10, gfx950, FlyDSL 0.3.2, N=? (m=2732 and m=16384: the run's bench harness, 3 warm-up and 10 timed calls; m=893, read on a later candidate: timer not stated for the item)] `tile_k` 32: m=2732 with 4 stages 220.6 µs against 198.4 for 2 stages of `tile_k` 64; m=16384, 256×256 with 4 or 3 stages, 1.258 / 1.286 ms against 1.110; m=893 with 5 or 6 stages 84.42 / 85.22 µs against 72.74 (Kimi-K3 bf16 GEMM N=6016 K=7168)
- E14 [2026-10, gfx950, FlyDSL 0.3.2, N=? (m=80/112: own script without L2 flush; m=2732: single-case run of the bench harness; m=9397/16384: CUDA-graph script with a 512 MB flush, median of 4 interleaved repeats)] `tile_k` 32: m=112 / 80 with 5 stages 44.69 / 44.06 µs against 34.02 / 30.78; m=2732 with 4 / 3 stages 0.306 / 0.318 ms against 0.294; with 4 stages m=9397 903 → 1010 µs and m=16384 1615 → 1792 µs (Kimi-K3 bf16 GEMM N=8448 K=7168)
- E16 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 TCP_TCC_WRITE_REQ] pairing two output columns per lane so that one store covers 64 B: `TCP_TCC_WRITE_REQ` 2.359e7 → 1.206e7 (−48.9%), `TCP_TCC_READ_REQ` unchanged; widening further to `dwordx2` left it at 1.206e7 (gpt-oss-20b down projection, grouped tensorwise fp8 forward, G=32, M=131072, N=K=2880)
- E17 [2026-09, gfx950, FlyDSL ?, N=1 per arm, baseline read at both ends of a palindromic order (1559.27 / 1569.43 µs), 90 s warm-up] removing only the 64 `buffer_store_dwordx2`: 1471.60 µs (+6.30%); only the 128 `v_cvt_pk_bf16_f32`: +0.43%; only the `v_accvgpr_read_b32` layer: +0.52%, both within noise; all three: +7.75% (Primus-Turbo MXFP4 dense GEMM, Llama FC1_fwd row, K=4096)
- E18 [2026-10, gfx950, FlyDSL ?, N=61 paired rounds, in-process paired probe] on linear1 at a 256×256 tile, removing `nt` from the C store cost +10.4% with half-row stores (store_mode 0) and +10.8% with whole-row stores (store_mode 1), 0 of 61 rounds faster; on linear2, whole-row against half-row stores, both cached, read +0.07% (A6W4 forward GEMM)
- E19 [2026-10, gfx950, FlyDSL ?, N=1 per scorer read, linear1 drifting 522.4–525.5 µs in the session] a later round credited that 10.4% to whole-row coalescing by subtracting linear2's +0.07% arm; after a 256×384 tile had switched coalescing off, restoring it with `nt` unchanged took linear1 from 533.9 to 522.4 µs (−2.2%, spread 0.43%) (A6W4 forward GEMM)
- E20 [2026-09, gfx950, FlyDSL 0.2.4, N=1, static ISA count (FLYDSL_DUMP_IR)] widening the tile from 128×256 to 128×512 (LDS row stride 512 → 1024 B) took `ds_read` from 84 to 232 for twice the work (×2.76, +38% per unit of work) as `ds_read2st64_b32` pairs stopped fusing (gpt-oss MXFP4 fused dual-cast kernel)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] 2 stages over 3 (3 K tiles in flight): XCD remap + `GROUP_M` 4 order: m 8192 n 8192 k 8192 1.0553, k 128 1.0145, k 512 0.9645, m 512 n 1024 k 16384 1.2682, m 4096 n 4096 k 4096 1.0783, m 4096 n 1024 k 1024 1.1110; round-robin `GROUP_M` 1 order: 8192³ 1.0866 (1140.2 against 1049.1 µs), 4096³ 1.1175, k 512 1.0304, k 128 1.0049; round-robin over remap at 2 stages: 8192³ 1.0463 (1140.2 against 1089.9 µs), 4096³ 1.0350, k 512 0.9479, k 128 0.9967; control 0.9998 (Triton bf16 GEMM, 256×128×64 tile, 8 waves) check: checks/gemm__datapath__07_7_prefetch_inside_the_k_loop/check_1.py
- E22 [2026-07, gfx950, FlyDSL ?, N=?, TF/s] B loaded straight to VGPRs, bit-exact, reached 77.8% of the throughput of B through LDS, recorded as ~22% slower (MXFP4 8-wave GEMM, 4096×4096×8192; unverified, first recorded 2026-07-05)
- E23 [2026-07, gfx950, FlyDSL ?, N=?, TF/s] A loaded straight to VGPRs: 1990 TF/s against 5033 with A through LDS, 2.5× slower (MXFP4 8-wave GEMM, 8192×8192×28672; unverified, first recorded 2026-07-05)
- E24 [2026-06, gfx950, FlyDSL ?, N=?, ruler not stated] with the rebased descriptor's base and num_records left in VGPRs, every K-loop `buffer_load` went through a readfirstlane waterfall: gate_up −16%, down −13% (grouped fp8 GEMM, MoE gate_up and down, shapes not stated; recorded 2026-06-17)
- E25 [2026-07, gfx950, FlyDSL ?, N=?, wgrad geomean] the A pools read with plain `ds_read_b128` (half the DS instructions, same bytes) instead of `ds_read_b64_tr_b8`: wgrad score 0.971 → 0.566, recorded as −80%; probe invalid (gpt-oss tensorwise fp8 grouped wgrad, whole-loop)
- E26 [2026-08, gfx950, FlyDSL ?, N=? (interleaved A/B), ms] 12 K blocks held fixed, fp4 row stride phase 0 / 64 / 32 / 96 B: 0.2753 / 0.2985 (+8.4%) / 0.3072 (+11.6%) / 0.3082 ms (+12.0%) (Primus-Turbo MXFP4 dense GEMM, M=32768, N=5120, K=3072/2944/2880/3008; Primus-Turbo#487, commit f6d5ab685, first committed as a5606e87)
- E27 [2026-07, gfx950, FlyDSL ?, N=?, geomean of tw/mx over 14 cells and per-workgroup PMC] wgrad with four E8M0 scales per dword: `SQ_INSTS_VMEM` per workgroup 3947 → 3387 (−14.2%), MFMA and VALU unchanged, six configurations +5.4–8.2% (gpt-oss MXFP8 grouped GEMM, variable-K wgrad)
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, one captured stage-2 launch replayed, run again on a second GPU] probe with no A-scale loads (K tile 0's scales reused, wrong output by design) over A scales prefetched one K tile ahead: 0.9991, 0.9990, 1.0001, 0.9931 at inter dim 3072 with 8, 32, 893 and 2732 tokens, 0.9971 at inter dim 384 with 893 tokens; A scales loaded at the K step over the probe: 1.2115, 1.0107, 1.0238, 1.3988, 1.0834; control 0.9997 (FlyDSL MXFP8 × MXFP4 fused-MoE stage 2, four E8M0 per dword, model dim 3584, 112 local experts, top-16; BM×BN×BK 32×256×256, 32×128×256, 32×256×256, 128×256×128 and 32×256×128; 12, 12, 12, 24 and 3 K tiles) check: checks/gemm__datapath__11_11_mx_scales/check_1.py
- E29 [2026-10, gfx950, FlyDSL 0.3.2, N=1, compile and run, final ISA read] two `BufferCopyLDS128b` DMAs, an inline-asm `s_waitcnt vmcnt(1)` + `s_barrier`, then one `ds_read_b128`: the plain `llvm.load` got `s_waitcnt vmcnt(0)` before it, the same load with an `alias_scopes` attribute none; output correct in both (probe kernel). On a fused-MoE stage 2 the same change removed the `vmcnt(4..12)` the compiler put before its A reads
- E30 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, in-process probe, L2 flushed before each call, randn inputs, every arm against a same-process control; arms equal to the A-through-LDS build except the diagnostics] bf16, m=512, 256×192 tile, 8×1 waves (32 A rows per wave): A through LDS 96.6–97.8 µs; A in the MFMA lane layout 113–118 (2 A stages), 106.0 (3 stages); quad-contiguous loads + `ds_bpermute` 107.7–110.0; permlane/DPP register transpose 124.8 (7 spills) and 127.5 (248 VGPRs, none); contiguous-load diagnostics, wrong output, 92.7–96.1 against controls of 95.3–96.7 (bf16 GEMM n6144 k16384)
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays of a HIP probe launch (256 workgroups) with the cache flushed before each call, one wave per CU, 8 reads in flight per wait or a wait after each read, run again on a second GPU] `ds_read_b32` at a lane stride of s dwords: s 3 over 1 1.0005, s 2 over 1 1.0003, 4 over 2 1.1741, 8 over 4 1.2967, 16 over 8 1.4585, 32 over 16 1.6307 (39.24, 46.09, 59.76, 87.17 and 142.17 µs at s 1, 4, 8, 16 and 32), 64, 96 and 128 over 32 1.0000, 1.0001 and 0.9999; with a wait after each read, s 2 over 1 1.0003, 4 over 1 1.0655, 64 over 32 1.0001, 32 over 1 1.982; `ds_read_b64` at 2, 3 and 4 × 8 B over 1 × 8 B 1.0004, 1.0004 and 1.1484, 32 over 16 × 8 B 1.5846; `ds_read_b128` at 2, 3, 5 and 4 × 16 B over 1 × 16 B 1.0005, 1.0006, 1.0010 and 1.2044; one 256 B row per lane, the same slot per claimed phase over the same slot per 16 consecutive lanes 1.509, phase-aware and rotated slots over `lane % 16` 0.9999 and 1.0010; `ds_write_b32` and `ds_write_b128` at 64 over 32 dwords 1.0000 each; control 1.0002 (HIP probe) check: checks/gemm__datapath__03_3_bank_conflicts_compute_the_floor_then_/check_1.py
- E32 [2026-11, gfx950 (MI355X), hipcc, N=7 rounds, hipEvent per launch, ratios paired by round; A-vs-A ≤ 1.8% in L2, ≤ 3.6% from HBM] 1 KiB per instruction per wave, 16, 32 and 64 lines each filled over consecutive instructions, against 8 full lines (load, LDS DMA, store): in L2 0.96–1.00×, 1.67–1.94× and 3.29–3.94×; from HBM, load and LDS DMA 0.95–1.01×, store 1.57 / 1.84× at 32 / 64 lines; 4 B instead of 16 B per lane on the same 8 lines: L2 load 1.70×, LDS DMA 1.75×, store 1.00× (`buffer_load_dwordx4`, `buffer_load … lds` and `buffer_store` microbenchmark)
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=7, kernel time from torch.profiler, L2 and MALL flushed before each call, arms rotated, ratios paired by round; A-vs-A ≤ 1.5%] bf16, K = 4096, `BLOCK_K` 32 with 4 stages against 64 with 2 at the same LDS: 8192×8192 −1.7%, 4096×4096 +5.4% (slower in 7 of 7 rounds), 2048×6144 +2.6%, 256×8192 +0.4%, 128×16384 −8.0% (faster in 7 of 7) (Triton tutorial-style tiled matmul)
- E34 [2026-11, gfx950 (MI355X), hipcc, N=1 run of 64 address sets, LDS filled with each byte's own address] one wave, every lane reading at its own 8-byte-aligned address: for `ds_read_b64_tr_b8` and `ds_read_b64_tr_b16` a per-lane-address model matched all 32768 bytes, a group-base model 0 of 61 distinguishing sets; no byte crossed a 16-lane group; `tr_b8`: lane l, byte b from byte l mod 8 of the row read by group lane 2b + ⌊(l mod 16)/8⌋ (HIP microbenchmark)
- E35 [2026-11, gfx950 (MI355X), hipcc, N=11 rounds, hipEvent per launch, ratios paired by round; A-vs-A within 3.5% in L2, 2.3% from HBM] `global_load_dwordx4`, 1 KiB per instruction per wave, the rest of each line never read: in L2, 16 / 32 / 64 lines against 8 full lines 1.89 / 3.60 / 7.28×, the same lines over interleaved instead of adjacent lanes 1.78–3.34×; from HBM, each line read by ½, ¼ or ⅛: 1.89 / 3.73 / 7.29× for the same useful bytes (HIP microbenchmark)
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, Primus-Turbo 7615a5a2, N=9 rounds, profiler kernel time, A-vs-A within 0.55%; outputs bitwise equal across arms] Turbo's 8-wave dense fp8 TN kernel with only A's `ds_read_b64_tr_b8` changed: the intrinsic (compiler drain before it) against inline asm with `vmcnt(3)`, 1618.3 against 1398.8 µs (+15.6%) at 8192×8192×28672, +7.4% at 8192×8192×4096 (dense fp8 tensorwise TN GEMM)
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 600 eager calls per run and build, each input run twice and compared bit for bit, the output against fp32 `a @ bᵀ` (wrong: relative max error > 2e-2), beside a second process running bf16 8192 × 8192 matmuls on the same GPU or alone, medians over runs; time from CUDA-graph replays with the cache flushed before each call, run again on a second GPU] wrong / bit-differing calls of 600 with `vmcnt`-only barrier waits under contention: N 4096 × K 8192 m 2 40.5 / 72, m 1, 4 and 8 0 / 0; N 8192 × K 4096 m 1 333 / 470.5, m 2 355.5 / 492, m 4 265.5 / 392, m 8 1.5 / 4.5, m 16 0 / 0; with `lgkmcnt(0)` added to both waits, 0 / 0 at every m; `vmcnt`-only alone, N 4096 m 1, 2, 4 and 8: 0 / 0; one spare slot with `vmcnt` only, m 2 and 8: 0 / 0; time, `vmcnt`-only over the wait: 0.9997, 0.9993 and 0.9985 at N 4096 m 1, 2 and 8, 1.0013 and 0.9967 at N 8192 m 2 and 16; spare slot over the wait 0.9996 (m 1), 1.5713 (m 2, 13.36 against 21.03 µs), 0.9990 (m 8); controls 1.0001 and 1.0000 (FlyDSL bf16 column-strip ring GEMMs N 4096 × K 8192 and N 8192 × K 4096) check: checks/gemm__datapath__04_4_waits_around_lds/check_1.py
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays of a HIP probe launch (256 workgroups) with the cache flushed before each call, lane l at dword l·stride, 8 LDS operations per wait, run again on a second GPU] lane stride 64 over 32 dwords: `ds_read_b32` 1.0000 (1 wave per CU) and 1.0003 (4 waves), `ds_write_b32`, `b64` and `b128` 1.0001 each (no difference: 32 banks); `ds_read_b64` 1.6416, `ds_read_b128` 1.5513 (1 wave) and 1.989 (4 waves) (64 banks); 64-dword stride over contiguous lanes: `ds_read_b32` 4.1088 and 13.4295 (1 and 4 waves per CU), `ds_read_b64` 3.5551, `ds_read_b128` 2.6321 and 7.3309, `ds_write_b32`, `b64` and `b128` 3.9876, 3.1953 and 2.0672; control 1.0000; largest static LDS per workgroup that compiled and ran: 160 KiB (164 KiB did not compile) (HIP probe) check: checks/gemm__datapath__00_route_here_when/check_1.py
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays of a HIP probe launch (256 workgroups) with the cache flushed before each call, one wave per CU, 8 reads in flight per wait, run again on a second GPU] `ds_read_b128`, 64 lanes one row each: 130 B and 132 B rows over 144 B rows 2.4344 and 2.4338, 128 B rows over 144 B 1.6114; 0 of 64 lanes read other bytes than LDS holds at 128, 130, 132 and 144 B; the same 16 B per lane as one `ds_read2_b64` or two `ds_read2_b32` over one `ds_read_b128`: 1.2176 and 1.8576 at 16 B rows, 1.2174 and 1.8573 at 144 B rows, 2.5375 and 4.7253 at 128 B rows (HIP probe) check: checks/gemm__datapath__03_3_bank_conflicts_compute_the_floor_then_/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, instructions in the compiled ISA, run again on a second GPU] one 16-byte `<4 x i32>` LDS load in LLVM IR compiled for gfx950: align 1 one `ds_read_b128`, align 4 two `ds_read2_b32`, align 8 one `ds_read2_b64`, align 16 one `ds_read_b128` (LLVM IR probe) check: checks/gemm__datapath__03_3_bank_conflicts_compute_the_floor_then_/check_2.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output SNR against a float64 reference, run again on a second GPU] composed A-tile swizzle with a 2, 4, 8 and 16 B unit: 6.61, 7.29, 9.05 and 55.59 dB (aiter's FlyDSL bf16 preshuffle GEMM, A by synchronous copy, 128×128×256 tile, m 512 n 4096 k 4096) check: checks/gemm__datapath__02_2_swizzle_at_16_byte_granularity_compose/check_1.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, assembler and a GPU round trip, run again on a second GPU] `llvm-mc -mcpu=gfx950` accepts `ds_read_b32 a0, v1`, `ds_write_b128 v1, a[0:3]`, `ds_read_b128 a[0:3], v1` and `ds_read_b64_tr_b16 a[0:1], v1`, rejects `ds_read_b32 a0, a1` and `ds_write_b32 a1, v0`; AGPR → `ds_write_b128` → `ds_read_b32` → AGPR: 64 of 64 lanes read back the value written (HIP probe) check: checks/gemm__datapath__04_4_waits_around_lds/check_2.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call; compiler waits counted in the final ISA, run again on a second GPU] the LDS DMA as the `raw_ptr_buffer_load_lds` intrinsic over the same DMA in inline asm with the kernel's own `vmcnt(N) lgkmcnt(0)` barrier wait: N 4096 × K 8192 m 1 1.0341, m 2 1.1496 (13.35 against 15.35 µs), m 4 1.0741, m 8 1.0311; N 8192 × K 4096 m 2 1.0274, m 8 1.1601, m 16 1.0210; controls 0.9997 and 1.0001; compiler-inserted `s_waitcnt vmcnt` in the intrinsic builds 4, 11, 2 and 4 (N 4096 m 1, 2, 4, 8) and 6, 8 and 4 (N 8192 m 2, 8, 16), of them `vmcnt(0)` 2 at N 4096 m 4 and none elsewhere; none in the asm builds (FlyDSL bf16 column-strip ring GEMMs) check: checks/gemm__datapath__04_4_waits_around_lds/check_3.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, assembler encoding, LDS contents read back, and CUDA-graph replays of a HIP probe launch (256 workgroups of 4 waves) with the cache flushed before each call, run again on a second GPU] `llvm-mc` encodes `offset:4095` as 4095 and `offset:4096` and `offset:8192` as 0, with no error; `buffer_load_dwordx4 … lds` with M0 0 and voffset 0 at immediates 0, 1024 and 2048: lane 0's data landed at LDS byte 0, 1024 and 2048 and came from global byte 0, 1024 and 2048, 1024 B written per wave each time; an `s_add_u32 m0` per DMA over one M0 write per four steps (immediates 0–3072): 1 GiB from HBM 0.9962, 0.9973, 0.9970 and 0.9991 at 0, 8, 32 and 64 bf16 MFMAs per four steps, 2 MiB in L2 1.0020, 1.0030, 1.0173 and 1.0334 (128.3 against 124.2 µs at 64); control 1.0000 (HIP probe) check: checks/gemm__datapath__05_5_global_lds_dma/check_1.py
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LDS contents read back after one wave's DMA, run again on a second GPU] `buffer_load_dwordx4 … lds`, raw buffer, `soffset` 0: M0 1024 with immediate 0, 256 of 256 dwords at LDS byte 1024; M0 −1024 with immediate 2048, 0 of 256 dwords written; voffset lane·16 − 1024 with immediate 1024 and lane·16 − 16 with immediate 16, 256 of 256 dwords right, also with `num_records` 1024 B (HIP probe) check: checks/gemm__datapath__05_5_global_lds_dma/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] no prefetch (1 stage) over one K tile in flight (2 stages): m 512 n 1024 k 16384 (16 tiles) 1.3516, m 4096 n 1024 k 1024 (128 tiles) 1.3303, m 4096 n 4096 k 4096 (512 tiles) 0.9371, m 8192 n 8192 k 128, 512 and 8192 (2048 tiles) 0.9047, 0.8622 and 0.9649; control 0.9998 (Triton bf16 GEMM, 256×128×64 tile, 8 waves, XCD remap + `GROUP_M` 4) check: checks/gemm__datapath__07_7_prefetch_inside_the_k_loop/check_1.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] divergent `num_records` (descriptor in VGPRs) over uniform: m 256 n 4096 k 4096 (16 tiles) 1.2093, m 512 n 1024 k 7168 (8 tiles) 1.1740, 4096³ (256 tiles) 1.0987, m 4096 n 8192 k 1024 (512 tiles) 1.0726, 8192³ (1024 tiles) 1.0729; uniform over the divergent value pinned with `readfirstlane`: 0.9989, 0.9992, 1.0009, 1.0021, 1.0035; control 1.0002 (aiter's FlyDSL bf16 GEMM, 256×256×64 tile, 2 stages, 8 waves; divergence forced by an inline-asm zero added to `num_records`) check: checks/gemm__datapath__08_8_buffer_descriptors_per_tile_i64_rebase/check_1.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] row stride K/2 + 32, + 64 and + 96 B over K/2, K fixed: m 32768 n 5120 k 3072 1.0931, 1.0674, 1.0904; m 2048 n 5120 k 3072 1.1310, 1.0906, 1.1287; m 32768 n 5120 k 512 1.0566, 1.0564, 1.0690; m 64 n 5120 k 3072 1.1453, 1.0782, 1.1427; m 8192 n 16384 k 7168 1.0947, 1.0713, 1.1032; control 1.0000; outputs bit-identical (aiter's Triton MXFP4 GEMM `gemm_afp4wfp4`) check: checks/gemm__datapath__10_10_operand_layout_preshuffle_or_permute_/check_1.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays with the cache flushed before each call, run again on a second GPU] K-tight rows over K zero-padded to 3072, and over the row stride padded to 1536 B at the same K: K 2944 (phase 64 B), 2880 (32 B), 3008 (96 B) at m 32768 1.1498 / 1.0302, 1.1743 / 1.0465, 1.1754 / 1.0428 (397.7 against 346.4 µs at K 2944); at m 2048 1.1657 / 1.0444, 1.1891 / 1.0576, 1.1971 / 1.0670; at m 64 1.0836 / 1.0384, 1.1193 / 1.0791, 1.1029 / 1.0774; control 1.0000 (aiter's Triton MXFP4 GEMM `gemm_afp4wfp4`, n 5120) check: checks/gemm__datapath__10_10_operand_layout_preshuffle_or_permute_/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output SNR against the correct kernel, run again on a second GPU] a build using K tile 0's A exponents at every K tile: with the scales from the quantizer 24.08, 23.63, 25.35, 25.16 and 29.37 dB, with uniform random A exponents 117–137 −1.86, −2.33, −1.99, −2.01 and 2.17 dB (the five shapes of E28) check: checks/gemm__datapath__11_11_mx_scales/check_1.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py:346 `load_scale_b_inline`: two `s_buffer_load_dword` in one inline-asm op, the S_b of the tile's left and right 128 columns, called once per K tile (:750); "ScaleB is wave-uniform and stays on the scalar global-memory path" (:119); the wave grid is four N groups by two M groups of a 256×256 tile (:246); S_a goes through a ping-pong LDS buffer filled by DMA (:331, :394)
