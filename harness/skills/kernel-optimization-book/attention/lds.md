---
title: "Attention — LDS layout and transposed reads on gfx950"
kind: topic
lever: attn_lds
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [many query rows, dQ dK dV, transposed operand, sparse]
flydsl: 0.3.2
sources:
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
---

# LDS layout and transposed reads in an attention kernel

> P·V, dV = Pᵀ·dO and dK = dSᵀ·Q contract over a dimension that is strided in a `[row, d]` LDS tile, so one operand
> is read transposed. Generic LDS facts are in `../gemm/datapath.md` §2–§4, §9 and `../flydsl/guides.md`
> § lds-optimization; this card adds what attention adds.

## Route here when
- You decide how V, dO, Q, K or dS reach the MFMA transposed, or change a row stride, padding or swizzle phase.
- A bank-conflict counter or `SQ_WAIT_INST_LDS` is high on an attention kernel.
- You consider a register transpose, a write-side pre-transpose or a "wider" transposed read.

## 1. The gfx950 transposed reads
- The complete set: `ds_read_b64_tr_b16` (16-bit), `ds_read_b64_tr_b8` (fp8), `ds_read_b64_tr_b4` and
  `ds_read_b96_tr_b6`. `ds_read_b128_tr_b16`/`_b8`, `ds_read_b64_tr_b32` and `ds_load_tr*` are not gfx950
  instructions.
- `offset:` is 16-bit unsigned; EXEC must be all ones and the address aligned to the data size; `tr_b6` needs no
  even VGPR pair.
- An 8-element-per-lane bf16 operand takes two `tr_b16` reads (8 B per lane each, against 16 B for a K-contiguous
  `ds_read_b128`). When waves split the q rows every wave reads the whole K/V tile, so the transposed-read count is
  a structural constant: budget the layout around it.

## 2. Issue transposed reads through the intrinsic, not inline asm
- Use `llvm.amdgcn.ds.read.tr16.b64` (`…tr8.b64`, `…tr4.b64`, `…tr6.b96`); a constant added to the base folds into
  `offset:`, the same ISA as asm with an immediate.
- Inline asm only inside a hand-scheduled asm region with its own waits (`../gemm/datapath.md` §4): the compiler
  does not track an asm read's destination, so every consumer needs a hand-written `lgkmcnt` drain pinned with
  `sched_barrier(0)`, which fragments the P·V cluster. *(field, E1)* Swapping asm for the intrinsic cut the slowdown
  of split K/V reads at 3 waves/SIMD from 3.26% to 1.95%, and with a finer V split dropped spills at a 128-register
  target from 14–105 to 2 and raised occupancy from 2.985 to 3.978 waves/SIMD; at the power cap the wall gained only
  0.50%.

In FlyDSL: `../flydsl/attention.md` § lds §2.

## 3. Lane maps and k order
- **tr_b16** *(field, E2)*: each 16-lane group is independent; lane L supplies `r[L][0..3]` at its address, and
  output lane m, slot j is `r[4j + m//4][m % 4]`. If lane L addresses row `L//4`, columns `4·(L%4)…+3` of a 4×16
  block, lane m receives column m's 4 rows.
- **tr_b8** (S1): lane j supplies 8 bytes; addressing `(j//2)·W + (j%2)·8` (W = row bytes) transposes an 8-row ×
  16-byte block, lane j receiving column j. Four reads give the 32 B/lane operand of a 16x16x128 fp8 MFMA.
- The wiring is fixed (`tr_b8`: byte k of output lane m is byte m % 8 of input lane 2k + m//8), but each lane's
  address is free (any aligned address): the addresses choose the rows and which 4-element or 8-byte piece feeds
  each output group *(field, E20)*.
- **k order is free, but A and B must use the same one.** With block scales (one E8M0 per 32 k) the permutation must
  also keep every k inside its scale block, or move the scales with the data *(field, E21)*. A k-order mismatch
  between a `tr_b16` and a `tr_b8` operand is fixed by re-addressing either read, not by a new write layout.
- Probe a read with an LDS image holding its own index; all-ones inputs cannot see a wrong lane map.

## 4. Transposed reads: separate rows by whole 16-element blocks
- A swizzle phase in element bits 4–5 (`col ^ ((row & 7) << 4)` on a 128-element row) keeps transposed reads
  conflict-free; a non-transposed read down 16 rows of one column on that image is 4-way.
- **Element bit 3 does not separate rows for a transposed read**: it only swaps 16 B halves inside a row's 32 B bank
  window. *(field, E22)* `(row&7)<<3` was a 2-way conflict at 1.9× the time; *(field, E5)* in a kernel,
  `(row&7)<<3` and a split phase that kept the transposed reads' bank coverage both read
  `SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE` 16.4% → 46.5%, probe time +4.9% / +6.7%.
- Where a swizzle mask is combined with another address term by `+`, check the bit fields stay disjoint.
  *(field, E6)* An overlap gave finite, silently wrong dK/dV. Gate layout arms on bitwise-equal outputs
  (`correctness.md`).

## 5. Bank-conflict counters are usually a red herring
- Compare `SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE` with a hand-computed floor (`../gemm/datapath.md` §3), then
  prove LDS bounds the kernel with a probe (`attribution.md`). *(field, E7)* On MFMA-latency-bound backward kernels,
  conflicts 19% → 0% bought no speed (`LDSBankConflict`: `SQ_LDS_BANK_CONFLICT` per `GRBM_GUI_ACTIVE` cycle and CU,
  not the ratio above; E8 uses the same counter).
- bf16 `head_dim = 64` rows leave little room for an XOR phase: *(field, E8)* every XOR and padding variant stayed near
  19%; packing two logical rows into each 128-element row with `(row&7)<<4` reached 0% at the same LDS size.
- Separate a second workgroup's LDS pressure from conflicts with a forced-occupancy-1 probe (a dead LDS buffer).
- A tile read both naturally (QK) and transposed (P·V) cannot be padded for both: pick the critical-path family.

## 6. Row stride: keep 16-byte alignment
- *(field, E10)* Rows only 8-byte aligned split every `ds_read_b128`: 2.2× the time with `SQ_LDS_BANK_CONFLICT` at 0.
  16-byte-aligned pads differed by up to 6.2%: sweep the pad on a new kernel, ISA-gated on the `ds_read_b128` count.
- With 16-byte alignment, an odd stride in 16-byte units puts a one-row-per-lane `ds_read_b128` on distinct banks
  (`../gemm/datapath.md` §3), so a pad alone can remove its conflicts.

## 7. What does not cut transposed-read cost
- **A wider transposed read** does not exist (§1).
- **Write-side pre-transpose through LDS DMA:** a `buffer_load_dwordx4 … lds` chunk is 8 consecutive d of one kv; a
  kv-contiguous image needs a 2-byte scatter.
- **A register transpose** (`ds_bpermute`, about 8 permutes and 12 selects per operand) has paid where one transpose
  is reused across many tiles: *(field, E11)* a sparse-MLA backward whose waves each own a d-tile and transpose Q once,
  shipped with a dS/P register prefetch, gained +11.8% (kernel 1.21×, both changes together) on the one shape it was
  first enabled for; with fewer rank tiles it lost to the tuned kernel until the transpose burst overlapped the HBM
  loads, then won 1.04–1.35× in isolation.
  Per-tile transposes: *(field, E12)* a sparse-MLA forward's P·V −77%.
- **Fewer LDS instructions is not the currency.** *(field, E14)* Collapsing transposed-read pairs into `ds_read_b128`
  ran 1.65–1.87% slower: `lgkmcnt(0)` waits 53 → 118–119. Count graded waits, not reads.
- **One asm block for a run of reads, drained once,** helps where the compiler drains each read separately
  (*(field, E15)* +0.6% on a sparse-MLA backward).

## 8. Addresses
- **A runtime term applied after a constant offset loses the DS immediate offset**: `(base + 256) ^ k` gives a
  `ds_read_b64_tr_b16` with no `offset:`; `(base ^ k) + 256` and `(base + k) + 256` keep `offset:256`.
- Keep swizzles compile-time; put per-slot or per-wave variation in the base pointer, and slot and tile offsets in
  bits the swizzle does not XOR (else each transposed read needs its own address VGPR).

In FlyDSL: `../flydsl/attention.md` § lds §8.

## 9. Keep LDS write bursts out of transposed-read bursts
Moving the next head's `ds_write` burst into a transposed-read burst cost about 2.4% (estimated); schedule write
bursts where the read family is idle.

## Verify
- Transposed operands use only `ds_read_b64_tr_*` / `ds_read_b96_tr_b6`, from the intrinsic, with immediate offsets.
- Both operands of every MFMA share one k order (position-encoded probe).
- Transposed-read rows differ in element bits 4 and up; rows are 16-byte aligned.
- A conflict-reduction claim comes with a hand-computed floor and a wall-time probe.

## Related
`mfma_layout.md` · `schedule_sync.md` · `registers_occupancy.md` · `attribution.md` · `correctness.md` ·
`../gemm/datapath.md` · `../flydsl/guides.md` § lds-optimization

## Evidence

"FlyDSL ?": the run did not print its version. "Meta hd64": the deterministic D=64 attention backward of the
Meta-shape work (B=4, Hq=128, Hkv=16, D=64, causal).

- E1 [2026-07, gfx950, FlyDSL 0.2.2, N=?, tuning run scorer (conv TF/s), same-session interleaved A/B; `.vgpr_count` and spills from the ISA dump; occupancy from rocprofv3 PMC] split K/V LDS reads with the V transposed read as inline asm against `rocdl.ds_read_tr16_b64`: at 3 waves/SIMD −3.26% against −1.95%; the same 96 `ds_read_b64_tr_b16` in the ISA; at `waves_per_eu=4` 128 registers with 14–105 spilled dwords against 128 with 2 (V split 2+2 → 1+1+1+1); occupancy 2.985 → 3.978 waves/SIMD; the kept build read +0.50% wall at sclk 1710 → 1654 MHz (−3.3%) (Primus-Turbo hd64 flash-attention forward, B=1, Sq=Skv=16384, causal; the 96 reads and the 14–105 spills: unverified)
- E2 [2026-07, gfx950, FlyDSL ?, N=?, position-encoded probe: LDS[i] = i, lane L addressing base + 4L, results read back from global] `ds_read_tr16_b64`: each 16-lane group independent; lane L reads the 4 consecutive i16 r[L][0..3]; output lane m, slot j = r[4j + m//4][m%4]; a group reading 64 contiguous elements gives lane m column m (a `ds_bpermute` replica taking slot j of lane m from lane 4j + m//4, element m%4, matched it element-wise; Primus-Turbo 330ad461)
- E5 [2026-09, gfx950, FlyDSL ?, N=1, rocprofv3 --pmc, one profile per arm; arms with dK/dV bitwise equal to the control and the ISA unchanged] LDS row phase `row&7 << 3` and the split phase (bits 4–5 `row&3`, bit 3 the row's bit 2): `SQ_LDS_BANK_CONFLICT/SQ_LDS_IDX_ACTIVE` 16.4% → 46.5% for both, `SQ_LDS_IDX_ACTIVE` +56%, wave cycles +9.6% and +10.4%, `ds_read` count unchanged; in-process probe min-of-16 0.47949 and 0.48741 against 0.45697 ms (+4.9% and +6.7%; also reported as +4.9% for both) (llama-8b D=128 attention backward body, a16 path, occupancy 1, bf16, causal)
- E6 [2026-09, gfx950, FlyDSL ?, N=1, dK/dV norms against the control, same seed, same process] first build of `row&7 << 3`, whose pinned transposed-read base `_tr_base` combined mask and lane column with `+`: all outputs finite, dK norm off 0.06%, dV 0.48%; with `^` bitwise equal (same kernel and round)
- E7 [2026-07, gfx950, FlyDSL ?, N=?, `LDSBankConflict` = 100·`SQ_LDS_BANK_CONFLICT`/`GRBM_GUI_ACTIVE`/CU count from rocprofv3 PMC; kernel ms] PACK-128 layout at 0% conflicts against the baseline's 19%: same speed; also reported: "coop 21.7%→4.4%" at the same speed, kernel not named; PACK-128 plus `s_setprio`: dK/dV −1.2 to −1.9% against the baseline on every Sq (Meta hd64 attention backward, dK/dV kernel; unverified)
- E8 [2026-07, gfx950, FlyDSL ?, N=?, `LDSBankConflict` from rocprofv3 PMC] 64-element rows: XOR swizzles (`row&3<<4`, `row&7<<3`) and paddings all ineffective, an XOR swizzle capped at 4-way (~19%); a 128-element row with `(row&7)<<4` 0.00%; PACK-128 (two logical rows per 128-element block) 0% with LDS at the 64-element size and 1× HBM reads (same Meta hd64 dK/dV kernel)
- E10 [2026-08, gfx950, FlyDSL ?, N=2, tuning run scorer `d64_gptoss_b4` forward ms in palindromic order, two readings per arm against a same-batch control read three times; every arm ISA-gated] K/V LDS line-stride sweep (stride in dwords 256 + pad/2): `KPAD=4` 3.9699 / 3.9671 and `KPAD=12` 3.9718 / 3.9776 ms against control 1.8379 / 1.8295 / 1.8448 (−54%), `SQ_LDS_BANK_CONFLICT` 0 throughout; 16-byte-aligned pads from `VPAD=16` −0.12% and `KPAD=24` −0.2% to `VPAD=8` −6.2%; deployed `KPAD=8`/`VPAD=32` the maximum (gpt-oss D=64 attention forward, B=4, Hq=64, Hkv=8, S=8192, causal)
- E11 [2026-07, gfx950, FlyDSL ?, N=?, end-to-end backward throughput of the scored shape; isolated kernel time for the later commit] register-transpose interm kernel (`ds_bpermute` 16×16 transpose, waves owning d-tiles, dS/P prefetch): interm 1.918 → 1.583 ms (1.212×), pro cr4 backward 402.5 → 450 (+11.8%); enabled only for num_heads > 64 and topk ≥ 512 (pro cr4), flash and small R (fewer rank tiles) keeping the tuned wide-BD kernel; after a later commit overlapped the transpose burst with the HBM loads, the isolated kernel beat that one on every pro shape (cr0 0.519 against 0.538 ms, cr128 0.591 against 0.799, cr4 1.422 against 1.909), end to end unmeasured (DeepSeek-V4 sparse-MLA backward, pro H=128, seq 4096; Primus-Turbo d0ff7050; Primus-Turbo 21effd1a; Primus-Turbo 415f63da)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, ?] register-transpose P·V rewrite of the forward (per-wave gather plus `ds_bpermute` transpose, about 2560 bpermute per token): 97.7 TF/s, −77% (DeepSeek-V4 sparse-MLA forward; unverified)
- E14 [2026-09, gfx950, FlyDSL ?, N=?, tuning run scorer per-cell ms; ISA counts] transposed-read pairs collapsed into plain `ds_read_b128`: tr reads 512 → 0, b128 192 → 448, instructions −124, vgpr 467 → 461; in-loop `lgkmcnt(0)` 53 → 119, b24_bwd +1.65%, b32_bwd +1.87%; through `Vec.load` `lgkmcnt(0)` 53 → 118, +1.6–1.9% (gpt-oss D=64 attention backward, fused dK/dV body, B=24 and B=32, Hq=64, Hkv=8, S=8192, causal)
- E15 [2026-07, gfx950, FlyDSL ?, N=15, win-count over 15 trials alternating in one process] the 16 `ds_read_b64_tr_b16` of each rank tile issued as one inline-asm block drained by one `lgkmcnt(0)`: R1152 +0.6% (15/15), R640 +0.6% (15/15), R192 +0.3% (14/15) (DeepSeek-V4 sparse-MLA backward, interm kernel; Primus-Turbo@dce83e02:primus_turbo/flydsl/attention/kernels/sparse_mla_v2/_bwd_interm_kernel.py:184)
- E20 [2026-11, gfx950 (MI355X), HIP 7.15 (no FlyDSL kernel), N=35 address sets, position-encoded probe] `ds_read_b64_tr_b16` and `ds_read_b64_tr_b8` matched E2's wiring and the `tr_b8` wiring of §3 byte for byte in 35 of 35 address sets, 24 of them random, distinct, 8 B-aligned addresses per lane (microbenchmark)
- E21 [2026-11, gfx950 (MI355X), HIP 7.15 (no FlyDSL kernel), N=224 trials, one `v_mfma_scale_f32_16x16x128_f8f6f4` (fp8 × fp8) per trial against the identity k order, exact sums] with unequal E8M0 scales across the four 32-k blocks, a shared k permutation that crossed blocks changed 98.3–99.8% of the 4096 outputs; one that stayed inside each block, or moved the scales with the data, changed none (microbenchmark)
- E22 [2026-11, gfx950 (MI355X), HIP 7.15 (no FlyDSL kernel), N=7 rounds, isolated loop of 64 `ds_read_b64_tr_b16` on a 128-element-row image, time as a ratio to the control phase `col ^ ((row&7)<<4)`; rocprofv3 `SQ_LDS_*`] element bit 3 also flipped on odd rows or on all rows: 1.0027× and 1.0010× the time, `SQ_LDS_IDX_ACTIVE` 1.000×, 0 bank conflicts; `col ^ ((row&7)<<3)`: `SQ_LDS_IDX_ACTIVE` 2.0×, conflicts 50% of it, 1.91× the time (microbenchmark)
- S1 Primus-Turbo@c527e317:primus_turbo/flydsl/utils/gemm_helper.py:1825 `S2RLoaderTr`, the fp8 GEMM's `ds_read_b64_tr_b8` operand loader, puts lane j of a 16-lane group on row j//2 and adds (j%2)·8 bytes (:1843), and issues 4 such reads per operand tile (:1847)
