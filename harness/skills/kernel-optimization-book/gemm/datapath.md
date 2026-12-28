---
title: "GEMM — LDS, global feed and prefetch on gfx950"
kind: topic
lever: gemm_datapath
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, fp16, mxfp4, mxfp8]
regimes: [compute-bound, feed-bound]
flydsl: 0.3.2
basis: "measured N=3 for the statements whose evidence lines say N=3 (flushed CUDA-graph time, two GPUs); §6, §9 and Unverified records rest on field records; §12 is read from aiter source"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/common/mma/mfma_preshuffle_pipeline.py:30
  - https://rocm.blogs.amd.com/software-tools-optimization/cdna4-gemm-kernels/README.html
  - https://github.com/nod-ai/amd-shark-ai/blob/main/docs/amdgpu_kernel_optimization_guide.md
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/prims.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n3648_k7168_tile_classes.md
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
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# LDS, global feed and prefetch in a GEMM

> "PS" is FlyDSL's `kernels/gemm/preshuffle_gemm.py`; "GH", "PR", "FP4" are Primus-Turbo's `utils/gemm_helper.py`,
> `utils/prims.py`, `gemm/gemm_mxfp4_kernel.py` under `primus_turbo/flydsl/` (`7615a5a2`).

## Route here when
- An LDS, bank-conflict, swizzle or `lgkmcnt` question in a GEMM.
- Deciding how an operand reaches the MFMA: LDS, direct-to-VGPR, sync copy or DMA.
- Global loads or C stores look like the cost, or a prefetch did not help.

Baseline data path on `preshuffle_gemm` (A through LDS, B preshuffled to VGPRs, XOR swizzle):
`../flydsl/guides.md` § gemm-optimization (FlyDSL's §3, §4, §11, §12); general LDS and prefetch skills:
`../flydsl/guides.md` § lds-optimization, `../flydsl/guides.md` § prefetch-data-load. gfx950 has 160 KiB of LDS, all
allocatable by one workgroup (164 KiB did not compile) *(field, E38)*; 64 banks of 4 B, but only `ds_read_b64` and
`ds_read_b128` see 64: `ds_read_b32` and every `ds_write` width conflict as on 32 banks (§3).

## 1. Allocating LDS

In FlyDSL: `../flydsl/gemm.md` § datapath §1.

## 2. Swizzle at 16-byte granularity, composed into the layout

- **XOR whole 16-byte slots, never elements inside a vector**: `swizzle_xor16` is `col ^ ((row % k_blocks16) * 16)`,
  `k_blocks16 = tile_k·elem_bytes / 16`, a power of two (`mfma_preshuffle_pipeline.py:30`). A smaller unit is a
  correctness bug: *(field, E41)* 2, 4 or 8 B units gave 6.6–9.0 dB SNR against 55.6 dB. Gate swizzle changes on
  accuracy first.
- The swizzle is per-lane VALU (or folded into the layout): the row index lives in a VGPR.
- **Dropping the swizzle costs 18–79%; which 16-byte swizzle matters far less.** *(field, E1)* No swizzle cost
  1.18–1.24× at `tile_k` 256 and 1.27–1.79× at 128; the `tile_k`-derived swizzle beat `Swizzle(3,3,3)` by 3.5–4.7% at
  256 (small enough to differ by GPU: time it at your shape). `tile_k` itself mattered more (`tile_k` 128 1090 against
  1667–1742 µs for every swizzle at 256, 8192³, arm medians, not paired). Choose `tile_k`, then race swizzles.
- **One function computes the key for both sides** (Turbo's `lds_row_swizzle`, called by the G2S writer and the
  transpose reader, "so the two cannot drift", GH:220-231).

In FlyDSL: `../flydsl/gemm.md` § datapath §2.

## 3. Bank conflicts: compute the floor, then measure

| Mode | How it shows up | Fix |
|---|---|---|
| Capacity | LDS per workgroup caps occupancy | smaller tile or fewer stages |
| Layout | bank conflicts from the stride or the access pattern | swizzle or padding |
| Timing | a `ds_write` too close to the `ds_read` that depends on it | more write-to-read distance (`../flydsl/guides.md` § lds-optimization) |

A wait spike after a `ds_write` does not prove write-to-read latency: a bank conflict inflates the same `lgkmcnt`
wait. Check the `ds_*` rows and `SQ_LDS_BANK_CONFLICT` first (`../flydsl/kernels/flydsl_authoring_method.md`
§ Diagnose LDS from the trace, not from intuition).

Bank = `(byte_addr / 4) mod 64` for wide reads; conflicts count within a phase: `b64` two phases of 32 consecutive
lanes, `b128` four phases of 16 lanes in a non-consecutive pattern ({T0–3, T12–15, T20–23, T24–27}, {T32–35, T44–47,
T52–55, T56–59}, {T4–7, T8–11, T16–19, T28–31}, {T36–39, T40–43, T48–51, T60–63}); with one 256 B row per lane,
putting each of these phases on one 16-byte slot read 1.51× slower than putting each 16 consecutive lanes on one
*(field, E31)*. **One wave per CU: price n-way as ways/2 − 1.** *(field, E31)* With one wave per CU,
`ds_read_b32` at lane strides 4, 8, 16, 32 dwords cost 1.17×, 1.52×, 2.22×, 3.62×; for `b64`/`b128` count in
8/16-byte units: odd is free, 2 free, 4 costs (1.15×, 1.20×). Conflicts cost more with more waves sharing LDS
(`ds_read_b32` at a 64-dword stride 4.1× → 13.4× from 1 to 4 waves) *(field, E38)*; for more waves or mixed widths,
probe.

- **Swizzle or pad**, derived from the bank rule for each access (32 banks for `ds_read_b32` and all writes, 64 for
  `b64`/`b128` reads; `../hardware/gfx950/memory_and_sync.md` §4.2) *(field, E31)*. A layout not derived that way is
  unverified. Fix 4-way and up; 2-way when LDS-bound.
- **Pad by whole 16-byte slots.** A misaligned `ds_read_b128` returns the right bytes but slowly: *(field, E39)* a 130
  or 132 B row stride read 2.43× slower than 144 B, worse than the unpadded 8-way conflict (1.61×).
- **Declare 16-byte alignment on a 16-byte LDS read.** *(field, E40)* From LLVM IR at align 4 or 8 gfx950 splits it into
  `ds_read2_b32` / `ds_read2_b64`, 1.22–1.86× slower conflict-free and 2.54–4.73× at an unpadded 128 B row stride
  *(field, E39)*. Grep the ISA for `ds_read2`.
- Compare `SQ_LDS_BANK_CONFLICT` with the hand-computed floor, not zero.

In FlyDSL: `../flydsl/gemm.md` § datapath §3.

## 4. Waits around LDS

- **Same wave, write then read: no wait** (one wave's LDS ops complete in order).
- **Another wave reads what you wrote:** writer `lgkmcnt(0)`, then `s_barrier`.
- **A ring barrier before a DMA refill waits `lgkmcnt(0)` as well as `vmcnt`**: the waves' `ds_read`s of the slot are in
  `lgkmcnt`, and the DMA overwrites what they still read. Write `s_waitcnt vmcnt(N) lgkmcnt(0)` before the barrier.
  *(field, E37)* On FlyDSL bf16 column-strip ring GEMMs, `vmcnt`-only barriers gave wrong output in up to 355.5 of
  600 calls beside another GPU process and none run alone; the wait costs nothing measurable. **Test ring kernels for
  bitwise repeatability beside another process issuing GPU work.** A spare ring slot is also correct but costs a stage
  (no difference on an 8-slot ring, 1.57× on a 3-slot ring). Loop with the wait:
  `../cases/bf16_ring_refill_barrier.md` §1.

  Not this: `f"s_waitcnt vmcnt({vm})\n\ts_barrier"`; the stage's `ds_read`s can still be in flight.
- **A wait that leaves `N` loads in flight is right only if the last `N` loads all come after the DMA.** *(field, E51)*
  aiter's FlyDSL fused MoE reads A just in time: stage 1 waits `s_waitcnt(jit_vmcnt)`, counted for the B loads behind the
  A DMA. At inter_dim 640 whole output rows came out wrong, also in calls run alone, on aiter's own default kernels for
  16384 tokens too. Waiting for 0 repaired it for 1–2% of the time. Test a counted wait by setting it to 0, and by
  repeating one call: accuracy checks passed all of these.
- **A FLAT access counts in both `vmcnt` and `lgkmcnt`, and its lgkm count retires before the data arrives.**
  *(field, E4)* Lanes still held the sentinel after `lgkmcnt(0)`, none after `vmcnt(0)`. Wait `vmcnt` for flat data;
  keep hot-loop pointers in the buffer or global address space.
- `lgkmcnt` also counts scalar loads, which return out of order: a stall on `lgkmcnt(0)` may be an `s_load`; keep them
  out of that window.
- LDS data operands may be AGPRs on gfx950 (`ds_read_b128 a[0:3], v1`, `ds_write_b128 v1, a[0:3]`); the address must
  be a VGPR *(field, E42)*.
- `lgkmcnt` is 4 bits (max 15), `vmcnt` 6 bits (max 63).
- **A compiler-visible LDS DMA puts compiler `vmcnt` waits before your `ds_read`s** (it cannot prove no alias).
  *(field, E43)* The `raw_ptr_buffer_load_lds` intrinsic build was up to 16.0% slower than the asm DMA with the kernel's
  own wait. Read the final ISA; issue the DMA or the `ds_read`s in inline asm and supply the counted wait (an asm
  `ds_read` must drain its own `lgkmcnt`; Turbo: `vmcnt_hint`, `_packed_ds_read_tr_offsets`, GH:1783), or use the
  untracked async DMA with `asyncmark` / `wait.asyncmark`.

In FlyDSL: `../flydsl/gemm.md` § datapath §4.

## 5. Global → LDS DMA

| | gfx950 |
|---|---|
| `buffer_load_dword … lds` | yes |
| `buffer_load_dwordx4 … lds`, `global_load_lds_dwordx4` | yes (16 B/lane) |
| `ds_read_b64_tr_b16` and the other transpose reads | yes |

- An LDS DMA counts in `vmcnt`.
- **The MUBUF immediate `offset` is 12 bits, and `llvm-mc` silently encodes 4096 and 8192 as 0** *(field, E44)*. The
  immediate is added to the LDS destination and the memory address alike, so a wave-major fill can share one M0 write
  across four 1 KiB steps; on a probe it showed no difference from HBM and was 3.3% faster in L2 with 64 MFMAs (small
  enough to differ by GPU) *(field, E44)*: it frees SALU slots, which counts only where issue bounds the loop.
- Cache bits go before `lds`: `offen nt lds` assembles, `offen lds nt` does not.
- **M0 must never go negative**, even if the immediate brings the sum back: M0 = −1024 with `offset:2048` wrote nothing
  *(field, E45)*; `correctness.md` §5.

**How Turbo issues the DMA** (`G2SLoader`, GH:305-386): one 16 B DMA per lane (1 KiB per wave per step
*(field, E44)*); per-lane global offsets computed once before the loop (`compute_global_swizzle`, GH:234-253); the
uniform K offset in `soffset` (counted by the range check, §8). Each fill is `s_add_u32 m0, …` + `buffer_load_dwordx4
… offen lds`; the MXFP4 kernel's **wave-major** layout rides the immediate instead (`g2s_lds_imm`, GH:294;
`_MXFP4_G2S_IMM`, FP4:583-586), with the immediate pre-subtracted from voffset. A voffset made negative that way is
fine when voffset + immediate is in range, with `soffset` 0 on a raw buffer *(field, E45)*; other cases untested.

In FlyDSL: `../flydsl/gemm.md` § datapath §5.

## 6. What a global access costs

- **In L2 an instruction costs by the 128 B lines it touches (or 64-byte chunks where adjacent instructions read the
  rest); fewer bytes are not cheaper.** *(field, E32, E35)* 1 KiB over 32 and 64 lines cost 1.7–1.9× and 3.3–3.9× 8 full
  lines; a quarter of the bytes from the same lines saved nothing. From HBM, loads and LDS DMA paid only total
  traffic; stores still paid 1.6–1.8× at 32 and 64 lines. *(field, E10, E11)* On LDS DMA reads, merging requests paid only where it cut
  the lines touched: dense 96-byte fp6 rows lost 26.6%, re-tiled to 1 KiB contiguous per wave +2.0%.
- **Halving `tile_k` to buy stages** (bf16 `tile_k` 32 fills half a line) lost 4–17% at M ≈ 900–16k and 31–43% at
  M = 80–112 on three Kimi-K3 bf16 GEMMs at K = 7168 *(field, E12, E13, E14)*; in a Triton bf16 GEMM at K = 4096 at
  equal LDS it ranged from 5% slower (M = 4096) to 8% faster (M = 128) *(field, E33)*. Measure it.
- **A contraction stride ≡ 64 mod 128 bytes straddles lines**: pad the row pitch to 128 B.
- **Price the C store before optimizing it.** *(field, E17)* In an instruction-class ablation of one fused epilogue,
  removing the stores bought 6.3% at K = 4096 (only K measured), the VALU feeding them noise (`epilogue.md` §2).
- **LDS immediates have windows**: the DS offset is 16 bits (a base ≥ `0x10000` goes in the VGPR), `ds_read2st64`'s 8 bits
  (256 B units) break as tiles widen: *(field, E20)* on a cast kernel, +38% `ds_read`s per unit of work going from a
  512 to a 1024 B row stride.

## 7. Prefetch inside the K loop

- Carry everything the next iteration needs, scales and addresses included.
- **Prefetch pays only when nothing else hides latency: workgroups against 256 CUs decide.** *(field, E46)* On a
  Triton bf16 GEMM, one K tile in flight was 1.33–1.35× faster with 16–128 tiles and 6–14% slower with 512–2048 tiles
  (3.5% at 8192³; occupancy lost). Fewer tiles
  than CUs: add it; several workgroups per CU: time both and read VGPR and LDS counts. Transformation:
  `../flydsl/guides.md` § prefetch-data-load.
- **Prefetch depth and tile order are separate levers; time every depth.** *(field, E21)* Under a bad tile order 3
  stages beat 2 by 8.7–11.8% at 8192³ and 4096³ (3.0% at k 512, none at k 128); with a good order 3 beat 2 by 5.5–27% at four shapes but lost 3.5% at k 512. Tile order:
  `schedule_and_locality.md` §2.
- A prefetch pushing the kernel over a register tier lowers occupancy: re-read `.amdhsa_next_free_vgpr` and spills, time both.
- **Gate a prefetched load exactly as its consumer**, in prologue and loop; a mismatched mode gate feeds the other
  branch's value.

In FlyDSL: `../flydsl/gemm.md` § datapath §7.

## 8. Buffer descriptors: per-tile i64 rebase, pinned to SGPRs

`num_records` and `voffset` are 32-bit: one descriptor addresses at most 4 GiB.
- **Fold each tile's base into the 64-bit descriptor base**, keep only the in-tile offset in `voffset`/`soffset`
  (`make_fp8_buffer_tensor_rebased`, GH:118-147), bound `num_records` to the rest of the tensor: out-of-range reads
  return zero. On gfx950 an address pushed past `num_records` by `soffset` alone is also out of range
  (`../hardware/gfx950/memory_and_sync.md` §2.3).
- **Pin base and `num_records` with `readfirstlane`.** A value not provably uniform puts every buffer access behind a
  waterfall (`_readfirstlane_i32`, PR:338-344). *(field, E47)* On aiter's FlyDSL bf16 GEMM a divergent `num_records` cost
  1.07–1.21×, most with few tiles; pinned, no difference. Confirm by counting `v_readfirstlane_b32` and `s_and_saveexec_b64` around the K loop's
  `buffer_load`s.
- A strided traversal spanning 2³² bytes or more: rebase per load (`G2SLoader` `rebase` mode); clamp shifted
  `num_records` at 0 past the end.
- Check both sides of any 2³¹-element toolchain limit by comparing the elements past it with a reference; SNR can hide
  a few corrupted elements.

In FlyDSL: `../flydsl/gemm.md` § datapath §8.

## 9. K-row operands: hardware transpose reads

- `ds_read_b64_tr_b8` (fp8) and `ds_read_b64_tr_b16` (bf16) read a `[K, ·]` tile into MFMA operand order (gfx950 only);
  Turbo runs NN and TN with no transposed copy (`S2RLoaderTr`, GH:1831-1963).
- The lane→element map stays inside each 16-lane group, but each lane's own 8-byte-aligned address picks the row
  (`tr_b8`: lane l, byte b from byte l mod 8 of the row read by group lane 2b + ⌊(l mod 16)/8⌋) *(field, E34)*.
- *(field, E25)* Do not replace four `ds_read_b64_tr_b8` with two `ds_read_b128` at the same addresses
  (grouped GEMM wgrad speed score, higher is faster, 0.971 → 0.566). Instruction and layout change together.
- A transpose-read operand costs more LDS instructions per MAC (8 B against 16 B per read); an MXFP8 NT grouped GEMM ran
  an estimated 11–14% faster per K iteration than an fp8 TN one (other differences too).

## 10. Operand layout: preshuffle or permute in the fill; keep rows on cache lines

- **Preshuffle on the host**: B as `[N/16, K_bytes/64, 4, 16, 16 B]` lands in MFMA layout per `buffer_load_dwordx4` and
  skips LDS (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §12)); one host pass, for weights that do not change.
- **Permute rows in the fill**: changing which global row each G2S load fetches reorders a lane's n-fragments at no
  runtime cost (`compute_global_swizzle_pair`, GH:256-267; epilogue use in `epilogue.md` §3); no offline step, for
  weights that change (`grouped_gemm/grouped_gemm_fp8_kernel.py:1240`, `gemm/gemm_mxfp8_kernel.py:97-111, 359, 719`).
  Turbo's fp8 tensorwise dense GEMM pairs columns by DPP in the epilogue instead (GH:1113-1115).
- **Keep every operand row on a 128 B line**, taking the stride from the tensor (`row_bytes`, FP4); for MXFP4
  `K % 256 == 0` puts `K/2` on a line. *(field, E48)* On aiter's Triton MXFP4 GEMM a stride 32–96 B past the
  line cost 1.056–1.145× at every shape tried. If K is
  not a multiple of 256, **pad K, not only the stride**: *(field, E49)* at K 2880–3008 zero-padding K ran 1.08–1.20×
  faster than K-tight rows, padding only the stride 1.030–1.079× (on this kernel).

In FlyDSL: `../flydsl/gemm.md` § datapath §10.

## 11. MX scales

- **Pack four E8M0 bytes per dword** (`op_sel` is 2 bits: `scale_opsel(k, pack) = k % pack`, GH:114). **Prefetch scales
  one K tile ahead before any other scale-load work.** *(field, E28)* On a FlyDSL MXFP8 × MXFP4 fused-MoE stage 2,
  prefetched, they matched a probe with no scale loads; loaded at the K step they cost up to 1.40×. Test: time against a probe reusing the k = 0 scales.
- **A wrong `op_sel` silently scales by another block's exponent**: with `randn` scales SNR stays 23.6–29.4 dB, passing
  a 20 dB gate; with random exponents (117–137) it reads −2.3 to +2.2 dB *(field, E50)*. Use random exponents or gate
  at ≥ 30 dB.
- **Scales can skip LDS** (Turbo MXFP4: `buffer_load_dwordx4` into pinned VGPRs, FP4:1393-1417); offset the K position by
  the LDS path's refill lag.
- **Preshuffle scales in the same host call** as the GEMM (stream order); a kernel keeping nothing between calls cannot
  cache them (`workflow.md` § The round discipline).
- Never store E8M0 scales with a non-temporal hint (`epilogue.md` §5).

In FlyDSL: `../flydsl/gemm.md` § datapath §11.

## 12. Block scales: one fp32 per 128 of K, per row of A and per 128 columns of B

- **S_b is wave-uniform when the wave's columns lie in one 128-column block: load it with scalar loads.** aiter's fp8
  block-scaled 8-wave kernel loads both halves' S_b by `s_buffer_load_dword` once per K tile, no LDS (S1). Other forms:
  `../cases/a8w8_n4096_k_sweep.md` § Mechanism (none timed against another).
- **S_a per row uses 16 of 64 lanes on a 16-row tile**; the other 48 can fetch the next three K blocks' scales, handed
  over by `ds_bpermute`. Not timed.
- **A tile width not dividing 128 spans two S_b blocks**: load both and select per 16-column sub-tile, load per
  sub-tile, or cut at the block boundary. Not timed.

In FlyDSL: `../flydsl/gemm.md` § datapath §12.

## Related
`mainloop.md` · `schedule_and_locality.md` · `epilogue.md` · `correctness.md` · `attribution.md`

## Unverified records

Recorded once, on kernels this book does not carry; measure before acting.

- (§2) **Transpose reads need a wave term too**: with a 1024 B per-wave chunk stride every wave hits the same banks;
  Turbo XORs the chunk index with `W << 1` on both sides (`wswz`, GH:1809-1830, 1863) *(field, E2)*.
- (§3) **Zero conflicts is not a speedup until a halve-the-reads probe says LDS bounds it** (`attribution.md`).
  *(field, E3)* `WAIT_INST_LDS` at 81% yet halving reads gained nothing.
- (§4) *(field, E36)* Moving Turbo's A `ds_read`s into asm with `vmcnt(3)`: +15.6% at 8192×8192×28672, +7.4% at
  K = 4096; `vmcnt(3)` was the deepest
  bitwise-repeatable setting *(field, E5)*. An `llvm.load` from `!llvm.ptr<3>` with `alias_scopes` got no compiler wait
  *(field, E29)*: the counted wait is yours.
- (§5) *(field, E7, E8, E9)* The LDS-DMA immediate was worth 0.77% of an 18-cell geomean on one MXFP4 GEMM,
  noise on two others.
- (§6) **Stores go out in 64-byte requests**: pairing two columns per lane halves `TCP_TCC_WRITE_REQ`; `dwordx2` alone
  only cuts instructions *(field, E16)*. Watch it with `TA_BUFFER_WRITE_WAVEFRONTS`.
- (§6) **Separate `nt` from whole-row coalescing before crediting either.** *(field, E18, E19)* On one shape, dropping `nt`
  cost 10.4–10.8% whatever the row width; restoring coalescing alone saved 2.2%; both per shape and tile. Choose `nt` per load by reuse class.
- (§7) **Bypassing LDS for an operand several waves share costs twice** (each wave reloads; nothing hides L2 latency at
  one workgroup per CU). *(field, E22, E23)* In an 8-wave kernel, B direct-to-VGPR 77.8% of B through LDS; A direct 2.5×
  slower on a long K. B can skip
  LDS when preshuffled and each wave owns its N slice (`mainloop.md`). *(field, E30)* Private A rows lost 8–32% to A
  through LDS on a cold-L2 bf16 GEMM at m = 512 with 8×1 waves.
- (§8) *(field, E24)* Rebased descriptor left in VGPRs: −16% (gate_up), −13% (down).
- (§9) Pack a fragment's reads onto shared base VGPRs with immediate offsets to avoid an address-register spill
  (`_packed_ds_read_tr_offsets`, GH:1783-1805); Turbo's four use two (GH:1903-1907).
- (§10) *(field, E26)* Turbo MXFP4 dense GEMM, block count fixed, row phases of 64, 32, 96 B: +8.4%, +11.6%, +12.0%.
- (§11) *(field, E27)* Where scale loads were exposed, 4 E8M0 per dword cut VMEM instructions 14% and gained 5–8%.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] A-tile swizzle arms over the fixed `Swizzle(3,3,3)`, 16 B slots: `tile_k` 256: no swizzle 1.2422 at 8192×8192×8192, 1.2017 at 512×4096×4096, 1.2078 at 2048×4096×4096, 1.1806 at 4096×4096×1024; `tile_k`-derived `Swizzle(5,3,5)` 0.9575, 0.9655, 0.9640, 0.9535; the 8-bit path's rule taken literally (`Swizzle(5,4,5)`, 32 B units) 0.9695, 0.9779, 0.9758, 0.9619; `tile_k` 128: no swizzle 1.7874 (8192³) and 1.2669 (512×4096×4096), derived `Swizzle(4,3,4)` 0.9890 and 0.9890, `Swizzle(4,4,4)` 1.0010 and 1.0018 (no difference); control 1.0000; arm medians at 8192³: `tile_k` 128 1090.1 µs, `tile_k` 256 1667.3–1742.1 µs (aiter's FlyDSL bf16 preshuffle GEMM, A to LDS by synchronous copy, 128×128 tile; m×n×k as listed)
- E2 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 LDSBankConflict] `W << 1` XORed into the chunk index on both sides: 14% → 0.00% at a 1024 B chunk stride (grouped fp8 TN wgrad)
- E3 [2026-08, gfx950, FlyDSL ?, N=7, same-process interleaved A/B] `SQ_WAIT_INST_LDS` ~81% of the CU-cycle budget; halving each of three LDS read classes read −0.25%, −0.09%, −0.09%, all noise (gpt-oss fused attention backward)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `s_memtime` ticks from load issue to wait done in a one-wave probe, 40 launches per run, median, two GPUs] 4 B per lane: `flat_load_dword` + `lgkmcnt(0)` 100 ticks on a line read before and 120 on an evicted line, `global_load_dword` + `lgkmcnt(0)` 60 and 80 (flat over global 1.6847 and 1.5053); `vmcnt(0)` 152 (flat) and 148 (global) on a line read before (1.0005, no difference), 1030 and 1030 on an evicted line (1.0041); lanes of 2560 still holding the sentinel right after the wait: 2560 after `lgkmcnt(0)`, flat and global, 0 after `vmcnt(0)`; control 1.0000 (HIP probe)
- E5 [2026-05, gfx950, FlyDSL ?, N=? for timing and 1000 runs for determinism, TF/s] A's `ds_read_b64_tr_b8` in inline asm with `vmcnt_hint=3` among other knobs: 2580 → 2768 TF/s (+6.8%); `vmcnt_hint=3` deterministic over 1000 runs, ≥ 4 raced (dense fp8 TN, 8192×8192×28672; Primus-Turbo ba6d40f8)
- E7 [2026-08, gfx950, hand-written HIP probe, N=?, LDS placement check, then the tuning bench] `offset:N` adds N to the LDS and the memory address; a wave-major fill sharing one M0 write read −0.23% and −0.46% against a 0.55% noise band (MXFP8 grouped GEMM, gpt-oss)
- E8 [2026-09, gfx950, FlyDSL 0.2.4, N=1 per arm, 18-cell dense MXFP4 geomean] LDS-DMA immediate off: −0.77% (−0.87% per affected cell); hot loop 381 → 404 instructions, all `s_add_u32 m0` (Primus-Turbo MXFP4 dense GEMM)
- E9 [2026-10, gfx950, FlyDSL ?, N=3, six-shape A6W4 forward scorer] wave-major A fill: hot loop 949 → 879 instructions, scorer 3964.08/3954.31/3951.09 against 3950.12/3952.65/3956.84, recorded as 0%
- E10 [2026-08, gfx950, FlyDSL ?, N=1 per probe, baseline 4076.3/4065.3 gm_tf] `buffer_load_dword` for `dwordx4`, same lines: 4082.0 (+0.14%); one line per instruction instead of 8 (wrong output): 4901.6 (+20.2%) (gpt-oss MXFP4 grouped GEMM)
- E11 [2026-10, gfx950, FlyDSL ?, N=1 (dense rows) and N=5 (re-tiled) against 3 baseline reads, A6W4 forward scorer] fp6 A at 96 B per row: 2847.61 (−26.6%); with a 64-row preshuffle: median +2.03%
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=50 graph replays (median)] `tile_k` 32 with 4 stages against `tile_k` 64: m=2732 220.40 vs 190.35 µs, m=16384 1364.94 vs 1204.59 µs (Kimi-K3 bf16 GEMM N=6144 K=7168)
- E13 [2026-10, gfx950, FlyDSL 0.3.2, N=?, bench harness] `tile_k` 32: m=2732 220.6 vs 198.4 µs; m=16384 1.258 / 1.286 vs 1.110 ms; m=893 84.42 / 85.22 vs 72.74 µs (Kimi-K3 bf16 GEMM N=6016 K=7168)
- E14 [2026-10, gfx950, FlyDSL 0.3.2, N=?, mixed timers] `tile_k` 32: m=112 / 80 44.69 / 44.06 vs 34.02 / 30.78 µs; m=2732 0.306 / 0.318 vs 0.294 ms; m=9397 903 → 1010 µs, m=16384 1615 → 1792 µs (Kimi-K3 bf16 GEMM N=8448 K=7168)
- E16 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3] two columns per lane, one 64 B store: `TCP_TCC_WRITE_REQ` 2.359e7 → 1.206e7 (−48.9%); `dwordx2` left it at 1.206e7 (gpt-oss-20b grouped fp8 down projection)
- E17 [2026-09, gfx950, FlyDSL ?, N=1 per arm, baseline 1559.27 / 1569.43 µs] removing only the 64 stores: +6.30%; only the `v_cvt_pk_bf16_f32`: +0.43%; only `v_accvgpr_read_b32`: +0.52%; all three: +7.75% (Primus-Turbo MXFP4 dense GEMM, K=4096)
- E18 [2026-10, gfx950, FlyDSL ?, N=61 paired rounds] removing `nt` from the C store: +10.4% half-row, +10.8% whole-row, 0 of 61 rounds faster; on linear2 whole- vs half-row +0.07% (A6W4 forward GEMM)
- E19 [2026-10, gfx950, FlyDSL ?, N=1 per read] restoring whole-row coalescing with `nt` unchanged: 533.9 → 522.4 µs (−2.2%, spread 0.43%) (A6W4 forward GEMM)
- E20 [2026-09, gfx950, FlyDSL 0.2.4, N=1, static ISA count] 128×256 → 128×512 tile (LDS stride 512 → 1024 B): `ds_read` 84 → 232 for twice the work (+38% per unit) as `ds_read2st64_b32` pairs split (gpt-oss MXFP4 dual-cast kernel)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] 2 stages over 3 (3 K tiles in flight): XCD remap + `GROUP_M` 4 order: m 8192 n 8192 k 8192 1.0553, k 128 1.0145, k 512 0.9645, m 512 n 1024 k 16384 1.2682, m 4096 n 4096 k 4096 1.0783, m 4096 n 1024 k 1024 1.1110; round-robin `GROUP_M` 1 order: 8192³ 1.0866 (1140.2 against 1049.1 µs), 4096³ 1.1175, k 512 1.0304, k 128 1.0049; round-robin over remap at 2 stages: 8192³ 1.0463 (1140.2 against 1089.9 µs), 4096³ 1.0350, k 512 0.9479, k 128 0.9967; control 0.9998 (Triton bf16 GEMM, 256×128×64 tile, 8 waves)
- E22 [2026-07, gfx950, FlyDSL ?, N=?, TF/s] B straight to VGPRs reached 77.8% of B through LDS (MXFP4 8-wave GEMM, 4096×4096×8192; unverified)
- E23 [2026-07, gfx950, FlyDSL ?, N=?, TF/s] A straight to VGPRs: 1990 against 5033 TF/s (MXFP4 8-wave GEMM, 8192×8192×28672; unverified)
- E24 [2026-06, gfx950, FlyDSL ?, N=?, ruler not stated] rebased descriptor left in VGPRs, waterfall on every K-loop load: gate_up −16%, down −13% (grouped fp8 GEMM)
- E25 [2026-07, gfx950, FlyDSL ?, N=?, wgrad geomean] `ds_read_b128` in place of `ds_read_b64_tr_b8`: score 0.971 → 0.566; probe invalid (gpt-oss fp8 grouped wgrad)
- E26 [2026-08, gfx950, FlyDSL ?, N=? (interleaved A/B), ms] fp4 row phase 0 / 64 / 32 / 96 B: 0.2753 / 0.2985 / 0.3072 / 0.3082 ms (Primus-Turbo MXFP4 dense GEMM, M=32768, N=5120; Primus-Turbo#487)
- E27 [2026-07, gfx950, FlyDSL ?, N=?, 14-cell geomean and PMC] four E8M0 per dword: `SQ_INSTS_VMEM` −14.2%, +5.4–8.2% over six configurations (gpt-oss MXFP8 grouped wgrad)
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, one captured stage-2 launch replayed, two GPUs] probe with no A-scale loads (K tile 0's scales reused, wrong output by design) over A scales prefetched one K tile ahead: 0.9991, 0.9990, 1.0001, 0.9931 at inter dim 3072 with 8, 32, 893 and 2732 tokens, 0.9971 at inter dim 384 with 893 tokens; A scales loaded at the K step over the probe: 1.2115, 1.0107, 1.0238, 1.3988, 1.0834; control 0.9997 (FlyDSL MXFP8 × MXFP4 fused-MoE stage 2, four E8M0 per dword, model dim 3584, 112 local experts, top-16; BM×BN×BK 32×256×256, 32×128×256, 32×256×256, 128×256×128 and 32×256×128; 12, 12, 12, 24 and 3 K tiles)
- E29 [2026-10, gfx950, FlyDSL 0.3.2, N=1, final ISA] after two `BufferCopyLDS128b` and an asm wait: a plain `llvm.load` got `s_waitcnt vmcnt(0)`, one with `alias_scopes` none; output correct in both
- E30 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, L2 flushed, same-process controls] bf16 m=512, 256×192, 8×1 waves: A through LDS 96.6–97.8 µs; A in MFMA lane layout 106.0–118; `ds_bpermute` 107.7–110.0; register transpose 124.8–127.5; contiguous loads (wrong output) 92.7–96.1 (bf16 GEMM n6144 k16384)
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays of a 256-workgroup HIP probe, one wave per CU, 8 reads in flight per wait or a wait after each read, two GPUs] `ds_read_b32` at a lane stride of s dwords: s 3 over 1 1.0005, s 2 over 1 1.0003, 4 over 2 1.1741, 8 over 4 1.2967, 16 over 8 1.4585, 32 over 16 1.6307 (39.24, 46.09, 59.76, 87.17 and 142.17 µs at s 1, 4, 8, 16 and 32), 64, 96 and 128 over 32 1.0000, 1.0001 and 0.9999; with a wait after each read, s 2 over 1 1.0003, 4 over 1 1.0655, 64 over 32 1.0001, 32 over 1 1.982; `ds_read_b64` at 2, 3 and 4 × 8 B over 1 × 8 B 1.0004, 1.0004 and 1.1484, 32 over 16 × 8 B 1.5846; `ds_read_b128` at 2, 3, 5 and 4 × 16 B over 1 × 16 B 1.0005, 1.0006, 1.0010 and 1.2044; one 256 B row per lane, the same slot per claimed phase over the same slot per 16 consecutive lanes 1.509, phase-aware and rotated slots over `lane % 16` 0.9999 and 1.0010; `ds_write_b32` and `ds_write_b128` at 64 over 32 dwords 1.0000 each; control 1.0002 (HIP probe)
- E32 [2026-11, gfx950 (MI355X), hipcc, N=7 rounds, hipEvent per launch, ratios paired by round; A-vs-A ≤ 1.8% in L2, ≤ 3.6% from HBM] 1 KiB per instruction per wave, 16, 32 and 64 lines each filled over consecutive instructions, against 8 full lines (load, LDS DMA, store): in L2 0.96–1.00×, 1.67–1.94× and 3.29–3.94×; from HBM, load and LDS DMA 0.95–1.01×, store 1.57 / 1.84× at 32 / 64 lines; 4 B instead of 16 B per lane on the same 8 lines: L2 load 1.70×, LDS DMA 1.75×, store 1.00× (`buffer_load_dwordx4`, `buffer_load … lds` and `buffer_store` microbenchmark)
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=7, kernel time from torch.profiler, L2 and MALL flushed before each call, arms rotated, ratios paired by round; A-vs-A ≤ 1.5%] bf16, K = 4096, `BLOCK_K` 32 with 4 stages against 64 with 2 at the same LDS: 8192×8192 −1.7%, 4096×4096 +5.4% (slower in 7 of 7 rounds), 2048×6144 +2.6%, 256×8192 +0.4%, 128×16384 −8.0% (faster in 7 of 7) (Triton tutorial-style tiled matmul)
- E34 [2026-11, gfx950 (MI355X), hipcc, N=1 run of 64 address sets, LDS filled with each byte's own address] one wave, every lane reading at its own 8-byte-aligned address: for `ds_read_b64_tr_b8` and `ds_read_b64_tr_b16` a per-lane-address model matched all 32768 bytes, a group-base model 0 of 61 distinguishing sets; no byte crossed a 16-lane group; `tr_b8`: lane l, byte b from byte l mod 8 of the row read by group lane 2b + ⌊(l mod 16)/8⌋ (HIP microbenchmark)
- E35 [2026-11, gfx950 (MI355X), hipcc, N=11 rounds, hipEvent per launch, ratios paired by round; A-vs-A within 3.5% in L2, 2.3% from HBM] `global_load_dwordx4`, 1 KiB per instruction per wave, the rest of each line never read: in L2, 16 / 32 / 64 lines against 8 full lines 1.89 / 3.60 / 7.28×, the same lines over interleaved instead of adjacent lanes 1.78–3.34×; from HBM, each line read by ½, ¼ or ⅛: 1.89 / 3.73 / 7.29× for the same useful bytes (HIP microbenchmark)
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, Primus-Turbo 7615a5a2, N=9 rounds, profiler kernel time, A-vs-A within 0.55%; outputs bitwise equal across arms] Turbo's 8-wave dense fp8 TN kernel with only A's `ds_read_b64_tr_b8` changed: the intrinsic (compiler drain before it) against inline asm with `vmcnt(3)`, 1618.3 against 1398.8 µs (+15.6%) at 8192×8192×28672, +7.4% at 8192×8192×4096 (dense fp8 tensorwise TN GEMM)
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 600 eager calls per run and build, each input run twice and compared bit for bit, the output against fp32 `a @ bᵀ` (wrong: relative max error > 2e-2), beside a second process running bf16 8192 × 8192 matmuls on the same GPU or alone, medians over runs; time from flushed graph replays, two GPUs] wrong / bit-differing calls of 600 with `vmcnt`-only barrier waits under contention: N 4096 × K 8192 m 2 40.5 / 72, m 1, 4 and 8 0 / 0; N 8192 × K 4096 m 1 333 / 470.5, m 2 355.5 / 492, m 4 265.5 / 392, m 8 1.5 / 4.5, m 16 0 / 0; with `lgkmcnt(0)` added to both waits, 0 / 0 at every m; `vmcnt`-only alone, N 4096 m 1, 2, 4 and 8: 0 / 0; one spare slot with `vmcnt` only, m 2 and 8: 0 / 0; time, `vmcnt`-only over the wait: 0.9997, 0.9993 and 0.9985 at N 4096 m 1, 2 and 8, 1.0013 and 0.9967 at N 8192 m 2 and 16; spare slot over the wait 0.9996 (m 1), 1.5713 (m 2, 13.36 against 21.03 µs), 0.9990 (m 8); controls 1.0001 and 1.0000 (FlyDSL bf16 column-strip ring GEMMs N 4096 × K 8192 and N 8192 × K 4096)
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays of a 256-workgroup HIP probe, lane l at dword l·stride, 8 LDS operations per wait, two GPUs] lane stride 64 over 32 dwords: `ds_read_b32` 1.0000 (1 wave per CU) and 1.0003 (4 waves), `ds_write_b32`, `b64` and `b128` 1.0001 each (no difference: 32 banks); `ds_read_b64` 1.6416, `ds_read_b128` 1.5513 (1 wave) and 1.989 (4 waves) (64 banks); 64-dword stride over contiguous lanes: `ds_read_b32` 4.1088 and 13.4295 (1 and 4 waves per CU), `ds_read_b64` 3.5551, `ds_read_b128` 2.6321 and 7.3309, `ds_write_b32`, `b64` and `b128` 3.9876, 3.1953 and 2.0672; control 1.0000; largest static LDS per workgroup that compiled and ran: 160 KiB (164 KiB did not compile) (HIP probe)
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays of a 256-workgroup HIP probe, one wave per CU, 8 reads in flight per wait, two GPUs] `ds_read_b128`, 64 lanes one row each: 130 B and 132 B rows over 144 B rows 2.4344 and 2.4338, 128 B rows over 144 B 1.6114; 0 of 64 lanes read other bytes than LDS holds at 128, 130, 132 and 144 B; the same 16 B per lane as one `ds_read2_b64` or two `ds_read2_b32` over one `ds_read_b128`: 1.2176 and 1.8576 at 16 B rows, 1.2174 and 1.8573 at 144 B rows, 2.5375 and 4.7253 at 128 B rows (HIP probe)
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, instructions in the compiled ISA, two GPUs] one 16-byte `<4 x i32>` LDS load in LLVM IR compiled for gfx950: align 1 one `ds_read_b128`, align 4 two `ds_read2_b32`, align 8 one `ds_read2_b64`, align 16 one `ds_read_b128` (LLVM IR probe)
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output SNR against a float64 reference, two GPUs] composed A-tile swizzle with a 2, 4, 8 and 16 B unit: 6.61, 7.29, 9.05 and 55.59 dB (aiter's FlyDSL bf16 preshuffle GEMM, A by synchronous copy, 128×128×256 tile, m 512 n 4096 k 4096)
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, assembler and a GPU round trip, two GPUs] `llvm-mc -mcpu=gfx950` accepts `ds_read_b32 a0, v1`, `ds_write_b128 v1, a[0:3]`, `ds_read_b128 a[0:3], v1` and `ds_read_b64_tr_b16 a[0:1], v1`, rejects `ds_read_b32 a0, a1` and `ds_write_b32 a1, v0`; AGPR → `ds_write_b128` → `ds_read_b32` → AGPR: 64 of 64 lanes read back the value written (HIP probe)
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays; compiler waits counted in the final ISA, two GPUs] the LDS DMA as the `raw_ptr_buffer_load_lds` intrinsic over the same DMA in inline asm with the kernel's own `vmcnt(N) lgkmcnt(0)` barrier wait: N 4096 × K 8192 m 1 1.0341, m 2 1.1496 (13.35 against 15.35 µs), m 4 1.0741, m 8 1.0311; N 8192 × K 4096 m 2 1.0274, m 8 1.1601, m 16 1.0210; controls 0.9997 and 1.0001; compiler-inserted `s_waitcnt vmcnt` in the intrinsic builds 4, 11, 2 and 4 (N 4096 m 1, 2, 4, 8) and 6, 8 and 4 (N 8192 m 2, 8, 16), of them `vmcnt(0)` 2 at N 4096 m 4 and none elsewhere; none in the asm builds (FlyDSL bf16 column-strip ring GEMMs)
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, assembler encoding, LDS contents read back, and flushed graph replays of a HIP probe (256 workgroups of 4 waves), two GPUs] `llvm-mc` encodes `offset:4095` as 4095 and `offset:4096` and `offset:8192` as 0, with no error; `buffer_load_dwordx4 … lds` with M0 0 and voffset 0 at immediates 0, 1024 and 2048: lane 0's data landed at LDS byte 0, 1024 and 2048 and came from global byte 0, 1024 and 2048, 1024 B written per wave each time; an `s_add_u32 m0` per DMA over one M0 write per four steps (immediates 0–3072): 1 GiB from HBM 0.9962, 0.9973, 0.9970 and 0.9991 at 0, 8, 32 and 64 bf16 MFMAs per four steps, 2 MiB in L2 1.0020, 1.0030, 1.0173 and 1.0334 (128.3 against 124.2 µs at 64); control 1.0000 (HIP probe)
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LDS contents read back after one wave's DMA, two GPUs] `buffer_load_dwordx4 … lds`, raw buffer, `soffset` 0: M0 1024 with immediate 0, 256 of 256 dwords at LDS byte 1024; M0 −1024 with immediate 2048, 0 of 256 dwords written; voffset lane·16 − 1024 with immediate 1024 and lane·16 − 16 with immediate 16, 256 of 256 dwords right, also with `num_records` 1024 B (HIP probe)
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] no prefetch (1 stage) over one K tile in flight (2 stages): m 512 n 1024 k 16384 (16 tiles) 1.3516, m 4096 n 1024 k 1024 (128 tiles) 1.3303, m 4096 n 4096 k 4096 (512 tiles) 0.9371, m 8192 n 8192 k 128, 512 and 8192 (2048 tiles) 0.9047, 0.8622 and 0.9649; control 0.9998 (Triton bf16 GEMM, 256×128×64 tile, 8 waves, XCD remap + `GROUP_M` 4)
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] divergent `num_records` (descriptor in VGPRs) over uniform: m 256 n 4096 k 4096 (16 tiles) 1.2093, m 512 n 1024 k 7168 (8 tiles) 1.1740, 4096³ (256 tiles) 1.0987, m 4096 n 8192 k 1024 (512 tiles) 1.0726, 8192³ (1024 tiles) 1.0729; uniform over the divergent value pinned with `readfirstlane`: 0.9989, 0.9992, 1.0009, 1.0021, 1.0035; control 1.0002 (aiter's FlyDSL bf16 GEMM, 256×256×64 tile, 2 stages, 8 waves; divergence forced by an inline-asm zero added to `num_records`)
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] row stride K/2 + 32, + 64 and + 96 B over K/2, K fixed: m 32768 n 5120 k 3072 1.0931, 1.0674, 1.0904; m 2048 n 5120 k 3072 1.1310, 1.0906, 1.1287; m 32768 n 5120 k 512 1.0566, 1.0564, 1.0690; m 64 n 5120 k 3072 1.1453, 1.0782, 1.1427; m 8192 n 16384 k 7168 1.0947, 1.0713, 1.1032; control 1.0000; outputs bit-identical (aiter's Triton MXFP4 GEMM `gemm_afp4wfp4`)
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph replays, two GPUs] K-tight rows over K zero-padded to 3072, and over the row stride padded to 1536 B at the same K: K 2944 (phase 64 B), 2880 (32 B), 3008 (96 B) at m 32768 1.1498 / 1.0302, 1.1743 / 1.0465, 1.1754 / 1.0428 (397.7 against 346.4 µs at K 2944); at m 2048 1.1657 / 1.0444, 1.1891 / 1.0576, 1.1971 / 1.0670; at m 64 1.0836 / 1.0384, 1.1193 / 1.0791, 1.1029 / 1.0774; control 1.0000 (aiter's Triton MXFP4 GEMM `gemm_afp4wfp4`, n 5120)
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output SNR against the correct kernel, two GPUs] a build using K tile 0's A exponents at every K tile: with the scales from the quantizer 24.08, 23.63, 25.35, 25.16 and 29.37 dB, with uniform random A exponents 117–137 −1.86, −2.33, −1.99, −2.01 and 2.17 dB (the five shapes of E28)
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py:346 `load_scale_b_inline`: two `s_buffer_load_dword` in one inline-asm op, the S_b of the tile's left and right 128 columns, called once per K tile (:750); "ScaleB is wave-uniform and stays on the scalar global-memory path" (:119); the wave grid is four N groups by two M groups of a 256×256 tile (:246); S_a goes through a ping-pong LDS buffer filled by DMA (:331, :394)
- E51 [2026-12, gfx950 (MI355X), FlyDSL 0.5.3, aiter 1bba3f6fa, N=1, one GPU, rows with more than 64 elements beyond 16 half-ulps of the element plus the output's mean against the median of 9 calls alone; time from 60 eager calls in a row] calls with wrong rows, alone / beside a second call of the kernel on another stream: aiter's untuned default 0 of 20 / 0 of 40 at 8192 tokens and 3 of 20 / 4 of 40 at 16384; the same two GEMMs with 64-row tiles and N tiles of 128 20 of 20 / 40 of 40 at both; a tuned build of them 20 of 30 / 27 of 60 and 9 of 30 / 40 of 60, with stage 1's `jit_vmcnt` replaced by 0, without its just-in-time path, or without its LDS DMA 0 of 30 / 0 of 60 at both; time of the tuned build 0.979 and 1.737 ms, with the wait for 0 0.998 and 1.756 ms, without the just-in-time path 1.073 and 1.846 ms (fused MoE, fp8 activations, MXFP4 weights, model_dim 5120, inter_dim 640, 385 experts, top-7)
