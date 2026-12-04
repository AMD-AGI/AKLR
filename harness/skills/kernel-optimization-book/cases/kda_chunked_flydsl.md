---
title: "Kimi Delta Attention's recurrence over many tokens in FlyDSL (vLLM's and SGLang's forms): a delta rule gated per key channel, 12 heads of 128 × 128 fp32 state, bf16 in and out, 1000–16384 tokens in 1–4 sequences — 32-token chunks prepared in parallel, segment maps, a scan, an output walk: four launches; a plan table raced per chunk count"
kind: case
ops: [kda]
dtypes: [bf16, fp32, fp16]
regimes: ["tokens 1000-16384 in 1-3 sequences (vLLM's form)", "tokens 1024-16384 in 1-4 sequences (SGLang's form)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.4.1
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over vLLM 0.34.0's fused kernels for the op, as stored with each kernel, one run per kernel", value: "the two-file kernel 1.074–2.018 over 16 sizes without a snapshot and 1.167–2.061 over 21 with one (39.4–164.0 µs); the one-file kernel 1.152–1.454 over 8 sizes (45.3–98.7 µs)", gpu: MI355X, workload: "vLLM's form, 12 heads, head dim 128, 1000–16384 tokens in 1 sequence, 6656 in 2, 7168 in 3", date: "2026-12"}
  - {metric: "speedup over fla's Triton `chunk_kda` as SGLang 0.5.22 calls it, as stored with each kernel, one run per kernel", value: "without a snapshot 2.741–3.994 at 1024–4096 tokens and 3.755–5.973 at 6144–16384; with one 2.801–4.088 and 3.854–6.045 (34.8–182.0 µs)", gpu: MI355X, workload: "SGLang's form, 12 heads (36 packed q, k and v heads a token), head dim 128, 1024–16384 tokens in 1, 2 and 4 sequences, 17 sizes", date: "2026-12"}
---

# Kimi Delta Attention's recurrence over many tokens in FlyDSL (12 heads, head dim 128)

Per head a 128 × 128 fp32 state that every token decays per key channel, corrects by a rank-1 update and reads with
its query (a gated delta rule), over long sequences, in vLLM's form (q, k, v as three tensors, a fresh-start flag per
sequence) and SGLang's (one packed q|k|v row a token, strided beta, slot −1 for padding). One design: 32-token
chunks prepared in parallel, a sequence cut into segments whose affine maps are built side by side, a short scan,
then an output walk of every segment from its true incoming state. No atomic; fixed-order sums. Related: the
scalar-gate rule in Gluon [cases/gdn_chunked_gluon](gdn_chunked_gluon.md) ([triton/gdn](../triton/gdn.md) §7–§12);
the feeding convolution [cases/kda_conv_bf16_proj1536_width4](kda_conv_bf16_proj1536_width4.md); 2–8-token chains
[cases/kda_chain_verify_hip](kda_chain_verify_hip.md).

| File under `sources/kda_chunked_flydsl/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (2 files, entry `kernel.py`) | vLLM's form with or without a snapshot (pass `checkpoint_chunks` and `checkpoint_state` None for none): prepare, maps, scan, output walk, plan table per chunk count; 1024–16384 tokens in 1 sequence, 6656 in 2, 7168 in 3. Start here | 1,914 |
| `kernel_2.py` | vLLM's form, no snapshot, the one-file design (slower at every shared size); 1000–6144 tokens, 1 sequence | 1,148 |
| `kernel_3/` (2 files, entry `kernel.py`) | SGLang's form, `kernel_1/`'s design with an fp16 range guard; 6144–16384 tokens in 1, 2, 4 sequences | 2,096 |
| `kernel_4/` (2 files, entry `kernel.py`) | SGLang's form, with plan entries for 1024–4096 tokens and for 2 and 4 sequences; 1024–4096 tokens in 1, 2, 4 sequences | 2,120 |

## Applies when

- **Op.** q, k L2-normalized (x · rsqrt(Σx² + 1e-6)), q × `scale`; gate g = `lower_bound` · sigmoid(exp(`a_log`[h]) ·
  (`raw_g` + `g_bias`[h])) per key channel; β = sigmoid(`raw_beta`). Per token on S[v, k]: S ← S · exp(g) along k;
  S ← S + β (v − S k) kᵀ; `out` = S q. Sequence s (`cu_seqlens`) starts from slot `state_indices[s]` or zero and
  writes its last state back; with a snapshot, the state after its first 64·c tokens goes to a row of its own.
- **vLLM's form:** `q`, `k`, `v`, `raw_g` bf16 (tokens × 12 × 128), `raw_beta` bf16, `a_log`, `g_bias` fp32,
  `state_cache` fp32 (slots × 1536 × 128), `has_initial_state`, optional `checkpoint_chunks` / `checkpoint_state`.
  **SGLang's:** `qkv` bf16 (tokens × 36 × 128), `raw_beta` (tokens × 12 × 1) strided, slot −1 reads and writes
  nowhere, `track_chunk_idx` / `track_state`.
- **Baseline:** vLLM 0.34.0's `chunk_kda_prefill` on its fused backend (`fused_kda_prologue`, `fused_kda_chunk`;
  source not read); in SGLang fla's Triton `chunk_kda` as 0.5.22 calls it (0.5.23 runs its own HIP kernel on
  gfx950; nothing here is against that).
- **Sizes:** `scale` 128^−0.5, `lower_bound` −5 at every stored size. **Accuracy:** bitwise run to run; `out` within
  2e-3 abs + 2e-2 + 2⁻⁷ rel of an fp32 token-by-token reference, states 2e-2 abs + 1e-2 rel.
- **Toolchain:** FlyDSL 0.3.2+ (vLLM form), 0.3.4.1+ (SGLang form).

## Counter-signals

- **Token counts with no plan entry (1024, 2048, 3000 in vLLM's form): add a raced entry.** `kernel_1/` stores
  1024: 48.0 µs (1.074, the family's lowest) against 39.4 µs at 1536 (1.776); 3000: 68.8 µs (1.37) against 56.9 at
  3072 (1.674); 2048: 61.2 µs (1.204) *(field, E1)*. Its raced table is keyed by chunk count (48, 96, 128, 192, 240,
  512 chunks = 1536, 3072, 4096, 6144, 7680, 16384 tokens; a segment count at 480); other counts take the default
  segmented plan (§ Code 1). `kernel_4/`'s entries at 32 and 64 chunks store 34.8 and 45.2 µs at 1024 and 2048 in
  SGLang's form *(field, E2)*: the entries to start from. No stored size is under 1.05.
- **A speedup does not carry between the two forms.** At five one-sequence sizes on the same plan the times are close
  (1536: 39.4 and 39.9 µs; 16384: 164.0 and 165.0) while the speedups are 1.56–1.941 against vLLM's kernels and
  3.402–5.973 against Triton `chunk_kda`: the difference is the baseline *(field, E1, E2)*.
- **`kernel_2.py` is slower than `kernel_1/` at all six shared sizes** (53.1 against 39.4 µs at 1536 … 98.7 against
  82.9 at 6144) *(field, E1)*: start from `kernel_1/`.
- **The plan is tied to 12 heads and the CU count:** `_plan` reads the CUs, cuts a long sequence into about 20
  segments (240 walk workgroups) and takes the direct plan only where its walks fit one round; the tables are race
  results. At another head count or device, race again ([gemm/autotune](../gemm/autotune.md) §1, §7).
- **Unsegmented path** (< 32 chunks, i.e. ≤ 992 tokens, or sequences × heads × 8 above twice the CUs): three
  launches; no stored size runs it.
- **u passes through fp16** for the product with the inverse. The SGLang-form sources rescale a wave's u by a power
  of two from 2¹¹ (§ Code 7); `kernel_1/`, `kernel_2.py` do not (which inputs reach that was not measured).
- **The chunk length rests on the gate floor:** `_C = 32` assumes −5 a token; nothing checks `lower_bound`.
- **Prepare's LDS allows four workgroups a CU where the comment says five** in `kernel_1/` and `kernel_3/` (32,384 B;
  `kernel_4/` 31,872 B fits five, by `../gemm/grid_pricing.md` §1; estimated, not measured).
- **Workspace larger than its inputs:** 29,312 B per chunk and head from 24,640 B of inputs, 180.4 MB at 16384
  tokens, one `torch.empty` a call. Undefined scratch: [cases/gdn_chunked_gluon](gdn_chunked_gluon.md) § Counter-signals.
- **Host time:** four `@flyc.jit` calls a call; a graph-replay ruler leaves that out
  ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)); 29 pointer arguments made anew cost about
  12 µs a call against 1 µs refilled (S1).
- **Not covered:** a softplus gate, head dim ≠ 128, a snapshot point off a multiple of 64. Not timed: > 4 sequences,
  < 1000 or > 16384 tokens, single plan knobs as arms, a second GPU.

## Mechanism

**Chunked form.** With G_r the running gate sum within a 32-token chunk, per key channel, prepare writes per chunk
and head: Kd, Qd (rows × exp(G_r)); A[i, j] = β_i Σ_c k_i k_j exp(G_i − G_j) strictly lower, M[i, j] =
Σ_c q_i k_j exp(G_i − G_j) lower; (I + A)⁻¹; Kr (k_j × exp(G_last − G_j)); exp(G_last). The walk, per chunk:
U = (I + A)⁻¹ β (V − Kd h), h ← h · exp(G_last) + Krᵀ U, `out` = Qd h + M U. The WY form of
[cases/gdn_chunked_gluon](gdn_chunked_gluon.md) §1, but the gate is per key channel and sits inside the Gram sums, so
every operand carries its own decay.

| Plan | Launches | Workgroups at 12 heads, one sequence of S segments |
|---|---|---|
| segmented | prepare → maps → scan → output walk | 12 × chunk tiles of 256 threads → 12 S of 512 → 96 of 512 → 12 S of 512 |
| direct | prepare → segment 0 walked with output beside maps of 1..S − 2 → scan → output walk of 1..S − 1 | 12 × chunk tiles → 12 (S − 1) of 512, or 24 (S − 1) of 256 split → 96 → as the second |
| unsegmented | chunk table → prepare → one walk | one a sequence → 12 × chunk tiles → 12 a sequence |

**Prepare** (4 waves, one workgroup per head and chunk; § Code 2, 3): all global loads issued before use; gate in
log₂ units; sums of squares by `shuffle_xor`; bare `v_exp_f32` / `v_rcp_f32` ([attention/softmax](../attention/softmax.md)
§2). **Decays about a pivot row 16:** each operand's decay is a product of two powers either side of the pivot, so
each power covers at most 17 tokens (kp, ki, qp in bf16; Kd, Qd, Kr with 2^G_mid factored out); a per-channel gate
cannot leave the sum, unlike the scalar-gate interval scans ([triton/gdn](../triton/gdn.md) §10). A and M on
`mfma_f32_16x16x32_bf16`; (I + A)⁻¹ as two 16-blocks by forward substitution, wave 0 forming the corner while the
others copy Kr and M out; the inverse stored in fp16 ("bounded by 1"). The workspace keeps each array in its
reader's MFMA operand order ([triton/gdn](../triton/gdn.md) §9).

**The walk** (8 waves, 4 split; § Code 4, 5): a workgroup per (segment, head), a wave per 16 value columns with its
128 × 16 state slab in registers. 28 MFMAs a wave a chunk with output, 36 with two maps (counted in the source); the
state stays fp32 (bf16 only as a B operand, Krᵀ U accumulating onto h · exp(G_last)). Operands through a three-stage
LDS ring, one barrier a chunk, loads two chunks ahead; 66,448–126,352 B declared; rows XOR-swizzled so a wave's reads
hit distinct banks ([patterns/lds_bank_conflicts](../patterns/lds_bank_conflicts.md),
`../hardware/gfx950/memory_and_sync.md` §4). v staged into the ring, or read from prepare's transposed copy (three
plan entries).

**Maps, scan, output** (§ Code 6): a maps walk runs two chains, from h = I without v and from h = 0 (A in bf16, b in
fp32); the scan, 8 waves per (head, 16-column slab), applies h ← A h + b segment by segment through LDS, maps 2 steps
ahead; the output walk runs all segments from their incoming states ([triton/gdn](../triton/gdn.md) §8), segment
count aimed at one round of CUs. **Snapshot:** one compare a chunk, stored from registers, no launch.

**`kernel_2.py`** differs: maps by two workgroups or one, the scan unrolled with 3 maps in flight, v always copied,
output stored element-wise, five `torch.empty` and 23 pointer arguments per call; `kernel_1/` adds the plan table,
split walk, staged output, preload-ordered arguments, one scratch (§ Code 8).

**Porting** (read from the sources; no port made). Built per head count; plan tables do not transfer. Head dim 128
is asserted and baked into lane maps, LDS strides and literals (`2176`, `544`, `136`): a rewrite of walk and scan.
Chunk 32 and pivot 16 (`_C`, `_MID`), snapshot 64 and 8 XCDs are literals. A longer chunk or lower gate floor breaks
the pivot: 17 tokens is 122.6 in log₂ units at −5 a token (estimated), inside fp32's 126. Layout of q, k, v, beta
asserted per form. A scalar gate reduces to this, but the scalar-gate kernels' tricks
([triton/gdn](../triton/gdn.md) §9, §10) are not used here.

## Code

Port from the whole sources. Entries 2–6 and 8 are from `kernel_1/kda_chunk.py`, 1 and 7 from
`kernel_4/kda_chunk.py`.

### 1. The plan: defaults by formula, raced entries by chunk count

`kernel_4/`'s tables (the default is `cps = max(min_cps, ⌈max_chunks / target⌉)`); `kernel_1/` has
`_DIRECT_CPS_AT = {48: 5, 96: 9, 128: 12, 192: 10}` and no multi-sequence table. Each entry is one race at one shape.

```python
_SEG_MIN_CHUNKS = 32  # chunks below which a sequence is walked whole
_SEG_TARGET = 20  # segments a long sequence is cut into
_SEG_TARGET_AT = {480: 21}  # by the longest sequence's chunk count, where a race chose another target
_SEG_MIN_CPS = 12  # fewest chunks a segment, from _SEG_SHORT chunks on (8 below)
_MSEQ_CPS_AT = {(64, 2): 5, (128, 2): 7, (128, 4): 8}
_DIRECT_TARGET_AT = {240: 22, 512: 22}  # segments of one sequence walked with segment 0 beside the maps
_DIRECT_CPS_AT = {32: 3, 48: 5, 64: 6, 96: 9, 105: 10, 128: 12, 192: 10}
```

### 2. Decays about a pivot row

Phase 2's pivot: `gmc` the gate sum at the pivot row, `acc` over the whole chunk.

```python
                    gmc = _f32(_ld(ga, mid * _PAD + tid))
                    _st(gmc, gm, tid)
                    # gm covers at most _MID + 1 tokens: 2^gm stays normal at -5 a token, as _C assumes
                    _st(_exp2f(gmc), egm, tid)
                    _st(_exp2f(acc - gmc), gl, tid)  # 2^(gl - gm), gl - gm <= 0
```

### 3. The 32 × 32 system and the q·k table on the bf16 MFMA

Phase 4: wave `wv` forms one 16 × 16 tile of A and of M, four K steps.

```python
                for s in range_constexpr(_K // 32):
                    bk = Vec(_ld(kip, (16 * tj + lr) * _BPAD + 32 * s + 8 * lg, T.bf16x8))
                    ak = Vec(_ld(kpp, (16 * ti + lr) * _BPAD + 32 * s + 8 * lg, T.bf16x8))
                    aq = Vec(_ld(qpp, (16 * ti + lr) * _BPAD + 32 * s + 8 * lg, T.bf16x8))
                    acc_a = _mfma32_bf16(ak, bk, acc_a)
                    acc_m = _mfma32_bf16(aq, bk, acc_m)
```

### 4. A chunk step of the walk

U through the fp16 inverse, then the state update with h · exp(G_last) as accumulator (precision of each product:
[triton/numerics](../triton/numerics.md) §5).

```python
                    invs = [lds_rd(stg, "inv", (16 * rt + r) * _WROW_C + 16 * gn, Float16) for rt in range(2)]
                    Us = [[_mfma32_f16(invs[rt], u8, zero4) for rt in range(2)] for u8 in Us]
                    Ub8s = [_cat(Vec(U[0]).to(BFloat16), Vec(U[1]).to(BFloat16)) for U in Us]
                    nhs = [[] for _ in range(NM)]
                    for mt in range_constexpr(NH):
                        gt = lds_rd(stg, "gt", 128 * g + 16 * mt, Float32)
                        kr = lds_rd(stg, "krt", (16 * mt + r) * _WROW_C + 16 * gn, BFloat16)
                        for m in range_constexpr(NM):
                            nhs[m].append(_mfma32_bf16(kr, Ub8s[m], Vec(hcs[m][mt] * gt)))
```

### 5. The three-stage ring: stores behind the barrier, loads two chunks ahead

`_ring_key` (the XOR on a row's 16-byte piece index) is the one key for writer and readers; the loop top:

```python
                    fx.gpu.barrier()  # stage jj ready; stage jj + 1's last readers (chunk jj - 2) done
                    st_pieces(pend, (jj + 1) % NSTG)
                    pnew = ld_pieces(jc_at(jj + 2))
```

### 6. Segment maps from an identity seed, and the scan step

The scan puts a head's slabs on one XCD (`../gemm/schedule_and_locality.md` §2):

```python
            # workgroups go round-robin to the XCDs: a head's slabs (all reading its A) share one XCD's L2
            bid = _i32(fx.block_idx.x)
            # one sequence in the direct and ONE launches: their grid is known
            gsz = _i32(H * _SLABS) if const_expr(DIRECT or ONE) else _i32(fx.grid_dim.x)
            bid = (bid % _XCDS) * (gsz // _XCDS) + bid // _XCDS
```

### 7. SGLang's form: u kept inside fp16's range

`kernel_4/` (same in `kernel_3/`): a wave-wide ballot, then a per-column power-of-two scale (`_column_scales`),
undone after the inverse product.

```python
                        big = _wave_any(amax >= _f32(2.0**_U_FP16))
                        scl = _f32(1.0)
                        rs = _f32(1.0)
                        if big:
                            sr = _column_scales(amax)
                            scl = sr[0]
                            rs = sr[1]
```

### 8. The host side: arguments ordered for preload, pointers refilled, one scratch

Scalars and first-read pointers lead, inside the SGPRs the hardware preloads
([patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md)); `ptrs` made once and refilled.

```python
_SCAN_ORDER = ("stride_slot", "cps", "max_segs", "cu", "b_seg", "a_seg", "h_in", "sidx", "hinit", "cache")
# the kernel launch preloads the leading kernel arguments into SGPRs only under this LLVM option: FlyDSL v0.3.2 has
# no per-kernel attribute for it
_LLVM_OPTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}
```

## Result

Stored speedup (kernel µs), one run per kernel, ruler's settings not stored; every value in E1, E2. Plan "direct
c × S" / "segmented c × S": S segments of c chunks (computed from `_plan` for 12 heads and 256 CUs;
the runs' own CU count is not stored).

| Kernel, form | Sizes | No snapshot | Snapshot | Notes |
|---|---|---|---|---|
| `kernel_1/`, vLLM *(field, E1)* | 1024–16384 tokens, 1 sequence; 6656/2, 7168/3 | 1.074–2.018 (39.4–164.0) | 1.167–2.061 | direct at 1536, 3072, 4096, 6144, 7680, 16384; segmented elsewhere |
| `kernel_2.py`, vLLM *(field, E1)* | 1000–6144, 1 sequence | 1.152–1.454 (45.3–98.7) | — | segmented, 4–10 chunks a segment |
| `kernel_4/`, SGLang *(field, E2)* | 1024–4096 in 1, 2, 4 | 2.741–3.994 (34.8–75.8) | 2.801–4.088 | direct with 1 sequence, segmented with 2, 4 |
| `kernel_3/`, SGLang *(field, E2)* | 6144–16384 in 1, 2, 4 | 3.755–5.973 | 3.854–6.045 | 85.2–182.0 µs; direct with 1 sequence but at 8192 |

Lowest by size, vLLM's form, `kernel_1/`: 1024/1 1.074 (48.0, segmented 8 × 4), 2048/1 1.204 (61.2, segmented
12 × 6), 3000/1 1.37 (68.8, segmented 12 × 8); highest 15360/1 2.018 (158.0) *(field, E1)*. SGLang's form lowest:
2048/2 2.741 (51.6), 4096/4 2.795 (75.8), 16384/4 3.755 (181.0) *(field, E2)*. The snapshot entry stored within 1 µs
of the plain one at every size but 16384 tokens in 2 sequences (5 µs more); its speedups are against the
baseline's snapshot call *(field, E1, E2)*.

Not timed: any plan entry against the default on this ruler; the split walk, the v copy, non-temporal stores, ring
keys as separate arms; the unsegmented path; any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the three kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] vLLM's form, 12 heads, head dim 128, `scale` 128^−0.5, `lower_bound` −5, 4 state slots, baseline vLLM 0.34.0's fused kernels for the op (with a snapshot: its call with snapshot rows); tokens / sequences: speedup (kernel µs); the two-file kernel without a snapshot: 1024/1: 1.074 (48.0); 1536/1: 1.776 (39.4); 2048/1: 1.204 (61.2); 3000/1: 1.37 (68.8); 3072/1: 1.674 (56.9); 4096/1: 1.56 (66.6); 4632/1: 1.532 (78.8); 4712/1: 1.536 (79.1); 5000/1: 1.51 (80.7); 6144/1: 1.733 (82.9); 6240/1: 1.641 (87.3); 7680/1: 1.773 (94.3); 7688/1: 1.75 (96.6); 12000/1: 1.887 (133.0); 15360/1: 2.018 (158.0); 16384/1: 1.941 (164.0); with a snapshot: 1024/1: 1.167 (47.7); 1536/1: 1.859 (39.6); 2048/1: 1.259 (62.3); 3000/1: 1.418 (70.2); 3072/1: 1.733 (57.9); 4096/1: 1.618 (67.6); 4632/1: 1.566 (80.0); 4712/1: 1.565 (80.8); 5000/1: 1.552 (82.1); 6144/1: 1.783 (83.4); 6240/1: 1.688 (88.9); 6656/1: 1.704 (90.6); 6656/2: 1.708 (88.3); 7168/3: 1.796 (97.0); 7680/1: 1.841 (94.0); 7688/1: 1.797 (97.9); 8187/1: 1.76 (101.0); 8192/1: 1.767 (101.0); 12000/1: 1.928 (134.0); 15360/1: 2.061 (157.0); 16384/1: 1.986 (164.0); the one-file kernel, no snapshot: 1000/1: 1.152 (45.3); 1536/1: 1.318 (53.1); 2000/1: 1.246 (58.7); 3000/1: 1.306 (72.2); 3072/1: 1.332 (71.5); 4096/1: 1.273 (81.8); 5000/1: 1.371 (88.9); 6144/1: 1.454 (98.7); 45 stored sizes, none below 1.05; the accuracy check stored with every size reads passed (Kimi Delta Attention's recurrence over many tokens, vLLM's form)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.4.1 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the four kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] SGLang's form, 12 heads, head dim 128, `scale` 128^−0.5, `lower_bound` −5, 8 state slots, baseline fla's Triton `chunk_kda` as SGLang 0.5.22 calls it (with a snapshot: with its snapshot arguments); tokens / sequences: speedup (kernel µs) without a snapshot, then with one: 1024/1: 3.652 (34.8), 3.714 (34.9); 1536/1: 3.402 (39.9), 3.449 (40.2); 2048/1: 3.51 (45.2), 3.563 (45.4); 2048/2: 2.741 (51.6), 2.801 (52.5); 3072/1: 3.884 (55.4), 3.973 (55.7); 3346/1: 3.994 (57.6), 4.088 (57.8); 4096/1: 3.92 (66.9), 4.034 (66.9); 4096/2: 3.322 (70.2), 3.267 (69.9); 4096/4: 2.795 (75.8), 2.842 (75.1); 6144/1: 4.339 (85.2), 4.395 (85.2); 8192/1: 4.656 (102.0), 4.688 (103.0); 8192/2: 3.958 (104.0), 3.854 (103.0); 12288/1: 5.632 (133.0), 5.669 (134.0); 16320/1: 5.952 (166.0), 6.024 (166.0); 16384/1: 5.973 (165.0), 6.045 (166.0); 16384/2: 4.621 (169.0), 5.041 (174.0); 16384/4: 3.755 (181.0), 3.982 (182.0); 34 stored sizes, none below 1.05; the accuracy check stored with every size reads passed (Kimi Delta Attention's recurrence over many tokens, SGLang's form)
- S1 a comment in `kernel_3/kda_chunk.py` and `kernel_4/kda_chunk.py`, on the function that keeps the pointer arguments: "Made anew each call they cost about 12 us of host time (29 of them, against 1 us refilled)"; the source gives no conditions for the number
