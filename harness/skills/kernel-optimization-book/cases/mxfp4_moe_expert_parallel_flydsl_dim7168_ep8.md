---
title: "Expert-parallel MXFP4 MoE as one FlyDSL call on each of 8 GPUs (48 experts a GPU of 384, hidden 7168, top-6, inter 3072, MX-fp8 activations, clamped SwiGLU): quantization, fixed-slot dispatch, both GEMMs and the combine in one launch up to 512 tokens a GPU; two launches on a compact plan at 1024–8192"
kind: case
ops: [moe]
dtypes: [mxfp4, fp8, bf16]
regimes: ["tokens per GPU 1-256", "tokens per GPU 320-512", "tokens per GPU 1024-8192"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's MegaMoEV2 built for 8192 tokens a GPU, as stored with each kernel, one run per kernel", value: "1.093–1.355 at 1–256 tokens a GPU; 1.061–1.192 at 320–512; 0.975, 1.083, 0.998, 1.503 at 1024, 2048, 4096, 8192", gpu: MI355X, workload: "8 GPUs, 48 MXFP4 experts a GPU of 384 in aiter's gate/up-interleaved shuffle, MX-fp8 activations, SwiGLU limit 10, hidden 7168, top-6, inter 3072; 19 token counts a GPU from 1 to 8192", date: "2026-12"}
---

# Expert-parallel MXFP4 MoE as one call per GPU (8 GPUs, 48 experts each, hidden 7168, top-6, inter 3072)

A MoE layer whose 384 experts sit 48 to a GPU on 8 GPUs; every GPU calls the op once per step with its own tokens,
the kernel sends each token row to the GPUs holding its experts, runs both GEMMs there and sums the six results back
on the token's GPU: one launch a GPU up to 512 tokens, a quantization launch and one more from 1024. The sources
come from the small- and large-input paths of aiter's `MegaMoEV2`, which is also the baseline. A rank is one GPU; a
route one (token, expert) pair; an m-tile 32, 64 or 128 consecutive rows of one expert. Terms (fixed slots, compact
layout, parity halves) and what the protocol pays for:
[communication/ep_dispatch_combine](../communication/ep_dispatch_combine.md) §2. One rank's share as a fused MoE
under an expert mask: [cases/fused_moe_interleave_swiglu_hidden7168](fused_moe_interleave_swiglu_hidden7168.md).

| File under `sources/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (11 files, entry `kernel.py`) | FlyDSL, one launch a GPU: MX-fp8 quantization, dispatch into fixed slots, both GEMMs and the combine; buffers sized for 256 tokens a GPU; read `mega_moe_small_m.py` (1,672 lines); 1–256 tokens (11 sizes) | 5,089 |
| `kernel_2/` (11 files, entry `kernel.py`) | FlyDSL, the files of `kernel_1/` with the capacity in `kernel.py` set to 512 tokens a GPU; 320–512 tokens (4 sizes) | 5,089 |
| `kernel_3/` (13 files, entry `kernel.py`) | FlyDSL, a quantization launch, then one persistent launch on a compact plan with payload chunks, 128-row expert tiles and FP8 rows to the combine; read `mega_moe_large_m.py` (2,372 lines); 1024–8192 tokens (4 sizes) | 6,344 |

`mega_moe_fused_gemm.py` (the GEMM tiles and launch configurations) and `communication_ops_utils.py` (loads,
stores, fences, atomics with a memory scope) are the same file in the three folders.

## Applies when

- **Op.** Rank r holds global experts 48r to 48r + 47. A token row is rounded to MX-fp8 (e4m3, one E8M0 scale per
  32). In an expert: gate, up = x · W1 (6144 rows); gate clamped to at most `swiglu_limit`, up to ± the limit; y =
  SiLU(gate) · up, rounded to bf16 and again to MX-fp8; output y · W2. `out`, on the token's rank, is the bf16 sum
  over its 6 routes of routing weight × output.
- **Operands, per rank.** `hidden_states` bf16 (tokens × 7168); `w1` fp4 e2m1 (48 × 6144 × 7168) and `w2` (48 ×
  7168 × 3072), E8M0 scale per 1 × 32, aiter's gate/up-interleaved a16w4 shuffle; `topk_ids` int32 (tokens × 6),
  global, distinct within a token; `topk_weights` fp32; `swiglu_limit` 10.0; `out` bf16.
- **The group.** 8 ranks on mori's symmetric heap. The ranks wait on each other inside the kernel, so "every rank
  of the group calls it once per step, in the same order, on one stream"; a rank with no token calls too.
- **Baseline.** aiter's `MegaMoEV2` (`quant="a8w4"`), one instance per device and shape, built for 8192 tokens a
  rank, `forward(…, slice_output=True)`.
- **Sizes.** 1, 2, 4, 7, 8, 16, 32, 64, 128, 192, 256; 320, 384, 448, 512; 1024, 2048, 4096, 8192 tokens a rank.
- **Accuracy.** `bounded`: SQNR ≥ 20 dB on `out` against fp32 with the rounding points above; the check stored
  with each of the 19 sizes reads passed. FlyDSL 0.3.2, mori 1.2.4, aiter 0.1.21 or later.

## Counter-signals

- **1024 and 4096 tokens: 0.975 (894.0 µs) and 0.998 (2370.0 µs), both on `kernel_3/`; 1.083 at 2048, 1.503 at
  8192** *(field, E1)*. Read, not timed: it launches one configuration at every token count, that of its
  8192-token capacity ("Launch geometry, tile_m and producer counts are part of the cross-rank wire protocol, so
  every rank selects the MTPR config"), behind a quantization launch; its two features for skewed routing ("a rank
  receiving a hot expert does not slow the group") sit behind thresholds (§ Mechanism), and the op states no skew.
  With 6 rows a token arriving on a rank on average, the chunked GEMM2 claims are expected at 4096 and 8192 tokens
  and not at 1024 and 2048 (estimated), which does not sort the four sizes. No run separates what the 1.503 comes
  from.
- **320–512 tokens: 1.192, 1.19, 1.104, 1.061 — the small kernel fades towards its capacity** *(field, E1)*. The
  source keeps fixed slots up to 512 tokens a rank, "past it the main path is faster"; 513–1023 is not stored.
- **The kernels and the baseline reserve different capacities**: the baseline 8192 tokens a rank at every size,
  `kernel_1/` 256, `kernel_2/` 512. In aiter dbd8bf5 `MegaMoEV2` takes fixed slots only when at most 255 tokens are
  reserved ([communication/ep_dispatch_combine](../communication/ep_dispatch_combine.md) §2); which layout its
  instance ran was not read. The ratios at 1–512 tokens compare runtimes built for different capacities.
- **Every wait is an unbounded spin** (§ Code 5): no bound, no hand-off. The one-launch kernel asserts what its
  whole grid needs to be resident at once (at most two workgroups a CU, each with at most half of a CU's 160 KiB of
  LDS), because "The combine reducers spin until every CTA has taken its ticket". A grid not all resident, or a
  rank that does not call, leaves the others spinning (`../gemm/correctness.md` §4; a bounded wait with a hand-off:
  `../attention/split_kv.md` §2).
- **State is kept between calls; one launch in flight per instance.** The runtime, built once per shape, holds the
  dispatch buffers, counters, epoch and parity words; each call writes its `w2`, `w2` scales and `out` pointer into
  a table on the GPU (three host writes; how they were counted in the stored times is not recorded). Two calls of
  one shape at once on one rank share all of it (`../pitfalls/state_kept_across_calls.md`).
- **Fixed slots reserve the worst case**: every expert has room for every token of every rank, about 0.7 GB of
  the symmetric heap for the payload at capacity 256 and about 1.4 GB at 512 (estimated from the buffer shapes).
- **Shapes are written in.** The one-launch kernel raises unless 8 ranks of 48 experts and a GPU of 256 CUs (it
  splits work by XCD id); the persistent one unless (ranks, hidden, inter, experts, experts a rank, top-k,
  capacity, limit) = (8, 7168, 3072, 384, 48, 6, 8192, 10.0).
- **Branches the stored sizes may not take.** The one-launch kernel reads weights through the cache from 2560
  received rows, sends FP8 rows from 3584, both when an expert holds 256 rows. 512 tokens give about 3072 rows and
  64 an expert (estimated): the FP8-row branch is taken at no stored size, the cached-weight one at 448 and 512 only.
- **Not covered, not timed:** another group size (the op admits 1, 2, 4, 8, 16 ranks), another expert count a
  rank, skewed routing, a rank with no token, graph capture.

## Mechanism

**The one-launch kernel** (`kernel_1/`, `kernel_2/`; `compile_mega_moe_stage1` in `mega_moe_small_m.py`): 256 or
512 workgroups of 256 threads. Each takes a ticket from one counter (§ Code 1): ticket 0 is the owner, the next 64
to 224 are producers, and all consume GEMM work afterwards.

- **Gate.** The owner zeroes the work counters, flips the parity word, advances that parity's expected count by 8
  and opens the gate with a system-scope store of the launch's epoch. No handshake opens a launch: every launch ends
  in an exchange, so "a rank can only enter launch N+1 after every peer has entered launch N", and what a launch
  writes to its peers before its own plan is kept per parity.
- **Producers** (§ Code 2). A wave carries one route a round; before the gate it loads the route's expert, the
  destination's remote pointers and the row, and quantizes the row to MX-fp8. After the gate lane 0 claims a row of
  the expert's slot region with one system-scope `atomic_add` on the destination's counter, and the wave stores the
  row, its scales, the weight and (source rank × capacity + token) | slot << 24 straight into the destination's
  buffers. The last producer workgroup stores this rank's count for the parity to every peer.
- **Plan** (§ Code 3). The owner waits for all 8 sources' counts, takes one system-scope acquire, cuts each of the
  48 experts into m-tiles by a wave scan, and publishes one 64-bit word: epoch << 32 | rows in whole tiles | two
  decision bits. An expert past its slot capacity sets the row count to 0 and a status word.
- **Acquire, once per XCD** (§ Code 4). The workgroup that draws its XCD's work unit 0 waits for the plan word,
  takes an agent-scope acquire (dropping its XCD's L2) and republishes the word on a line of its XCD; the others
  wait for that line and drop only their L1.
- **GEMM1.** (m-tiles × 24 or 48 column tiles) cut into 8 equal slices, one an XCD, ends on groups of 4 column
  tiles so no output line is written by two XCDs. A unit is one m-tile × 256 or 128 gate/up rows; A is contiguous in
  the slot region (no gather); `MFMA_Scale` 16 × 16 × 128 on fp8 A and fp4 B; the epilogue clamps, applies SiLU(gate)
  · up and stores fp8 with a scale per 32. `w1` is streamed (cache policy 3) unless the plan bit says cache it.
- **GEMM2 and the scatter.** Each GEMM2 unit waits for its m-tile's ready epoch and drops its L1, weighs each row
  and writes it into the source rank's combine input at slot token × 6 + k, bf16 or fp8 with scales by the plan bit,
  with no cache bits ("the uncached shmem heap; non-temporal stores there are slower").
- **Combine** (§ Code 5). Each workgroup, its stores done, takes a ticket; the last stores the launch's flag (row
  format in the low bit) to every peer. The last 256 workgroups reduce: wait for all 8 peers' flags, drop their L1,
  add each token's 6 rows in slot order in fp32, store bf16 non-temporally.

The configuration by token bucket (the count rounded to the nearer of 1, 4, 8, …, 512; `mega_moe_fused_gemm.py`,
`small_m_config`):

| Bucket (stored token counts) | Workgroups | Producers | GEMM1 tile | GEMM2 tile |
|---|---|---|---|---|
| 1 (1, 2) | 256 | 64 | 32 rows × 256 | 32 × 256 |
| 4 (4) | 256 | 128 | 32 × 256 | 32 × 256 |
| 8 (7, 8) | 512 | 128 | 32 × 256 | 32 × 128 |
| 16 (16) | 512 | 96 | 32 × 128 | 32 × 128 |
| 32 (32) | 512 | 128 | 32 × 128 | 32 × 128 |
| 64 (64) | 512 | 224 | 32 × 128 | 32 × 256 |
| 128 (128) | 512 | 224 | 32 × 128 | 32 × 256 |
| 256 (192, 256, 320) | 512 | 224 | 64 × 128 | 64 × 256 |
| 512 (384, 448, 512) | 512 | 224 | 64 × 128 | 64 × 256 |

Bucket 1 reads `w1` through the cache. 64-row tiles from bucket 256: "at ~35+ rows per expert a 32-row tile splits
every expert in two and streams its weights twice". Ranks may launch different buckets in one step ("an idle rank
uses the 1-token bucket"), so counters and flags compare epochs independent of the grid size.

**The persistent kernel** (`kernel_3/`; `mega_moe_large_m.py`): `per_1x32_mx_quant`, then 256 workgroups of 512
threads. A barrier between the ranks opens the launch (§ Code 6; the single-buffered compact layout's barrier of
[communication/ep_dispatch_combine](../communication/ep_dispatch_combine.md) §2). 96 producer workgroups count this
rank's routes; the owner builds a compact plan with no per-expert reservation; producers copy rows in tasks of one
expert × 384 source rows, each chunk counting itself into the destination tiles, so GEMM1 waits for a tile's
payload, not the whole dispatch. GEMM1: 128-row tiles × 512 gate/up rows, 8 waves, A copied to LDS asynchronously,
weights cached; when one expert holds at least 1/8 of a rank's m-tiles a ready queue orders GEMM1 by payload
completion. GEMM2: 64 × 512 units, each waiting only for its GEMM1 tile; from 18,432 rows on the rank, or one expert
with 2048, a workgroup claims 3 consecutive m-blocks of one column block (8 when an expert has 2048 rows) so "the W2
slab stays hot across the chunk". Rows travel as fp8 with a scale per 32; the combine follows a barrier across the
ranks, a wave a token.

**Porting** (read; no port made). Taken from the call in `kernel_1/`, `kernel_2/`: the token count up to the
capacity (a `kernel.py` literal, a power of two, at most 512), hidden (a multiple of 1024 and of the GEMM2 tile) and
inter (2 × inter a multiple of the GEMM1 tile) from the shapes, the SwiGLU limit as a build constant; `kernel_3/`
checks every axis. Weights and `out` come by pointer each call, contiguous.
- **Another expert count a rank or group size.** The fixed-slot test is the literal pair (8, 48); the plan reads
  the per-expert counts on one wave (at most 64 experts a rank); the combine keeps one format word a peer; the
  configuration tables name this shape as their reference.
- **Another capacity.** Slot rows, the source id's token field and the producer rounds (⌈capacity × 6 /
  (producers × 4)⌉ routes a wave) follow it; so does the heap.
- **The thresholds** (2560 and 3584 rows, 256 rows an expert) carry the source's notes on uniform routing at
  384–512 tokens ("cached loads cost uniform routing at 384 tokens (2304 rows) and gain from 448 (2688)").

## Code

Entries 1–5 are from `kernel_1/mega_moe_small_m.py`, entry 6 from `kernel_3/mega_moe_large_m.py`; `comm_ops` is
`communication_ops_utils.py`.

### 1. Roles from an entry ticket; the owner flips the parity and opens the gate

From line 1026 (ticket) and 1065 (parity). `entry_inc` is 2 // (workgroups a CU), so either grid adds 512 to the
counter and `generation` counts launches. Not a counter per grid size: "per-grid-size epochs would let a flag left
by a launch of the other grid size pass (or block) the wait".

```python
        generation = ticket64 // fx.Int64(entry_unit)
        # ...
        owner = ticket == fx.Int32(0)
        producer = (ticket > fx.Int32(0)) & (ticket <= fx.Int32(dispatch_blocks))
        # ...
                next_parity = old_parity ^ fx.Int32(1)
                # ...
                    comm_ops.store_i32_system(gate_addr, fx.Int32(0), gate_epoch)
```

### 2. A producer claims a row of the destination's slot region and writes the route

`emit_direct_fixed_slot_payload` (line 250; the claim at line 288).

```python
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(local_expert) * fx.Int64(4), fx.Int32(1)
                        )
            # ...
            publish = valid_expert & (expert_offset < fx.Int32(fz_cap))
            payload_row = local_expert * fx.Int32(fz_cap) + expert_offset
```

### 3. The owner's plan: wait for every source, one acquire, the tiles, one published word

`emit_direct_fixed_slot_finalize` (line 330; the overflow scan from line 365, the word from line 402).

```python
            comm_ops.wait_i32_until_equals(a_source_done + fx.Int64(done_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
        # ...
        num_expert_tiles = (safe_count + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
        inclusive_tiles = _wave_inclusive_scan_i32(num_expert_tiles, lane)
        # ...
            comm_ops.store_i64_global_system(
                plan_nv[0], (fx.Int64(plan_nv[1]) << fx.Int64(32)) | fx.Int64(nv_flag))
```

### 4. One acquire per XCD, and the XCD's slice of the work

From line 1193; the slice at line 1224. Not a system-scope acquire in every wave or workgroup (on `MegaMoEV2`
moving it to once a workgroup was measured together with the launch barrier's removal:
[communication/ep_dispatch_combine](../communication/ep_dispatch_combine.md) §2).

```python
            if first_local == fx.Int32(0):
                plan_word = fx.Int64(comm_ops.spin_until_ge_i64(
                    _disp_ptr(DispatchSlot.PLAN_NV), plan_floor + fx.Int64(1)))
                comm_ops.fence_agent_acquire()
                comm_ops.store_i64_global_system(a_xcd_acq, plan_word)
            else:
                plan_word = fx.Int64(comm_ops.spin_until_ge_i64(a_xcd_acq, plan_floor + fx.Int64(1)))
                comm_ops.invalidate_l1()
```

### 5. The combine's ticket: the last workgroup publishes, the reducers wait for the peers

`fused_combine_tail` (line 651; the last ticket at line 681, the reducers at line 696). The wait,
`spin_until_ge_i64` (`communication_ops_utils.py` line 119), re-reads until the flag is reached, with no bound.

```python
        if fx.Int32(ticket) == last:
            if tx_i32 < fx.Int32(npes):
                # Every other WG's stores completed before its ticket; acquire them, then publish to peer tx.
                comm_ops.fence_system_acquire()
                comm_ops.fence_system_release()
```

```python
def spin_until_ge_i64(addr_i64, val):
    """Spin until a monotonic cross-device i64 flag is at least ``val``."""
    cur = fx.Int64(load_i64_acquire(addr_i64))
    while cur < fx.Int64(val):
        cur = fx.Int64(load_i64_acquire(addr_i64))
    return cur
```

### 6. `kernel_3/`: the barrier between the ranks, and the chunked GEMM2 claims

The owner's first 8 threads, one a peer (line 1461); the chunk thresholds (line 1301) and the decision after GEMM1
(line 1738), `G2_CHUNK` 3.

```python
                comm_ops.store_i32_system(remote_launch_ready, fx.Int32(fz_rank), launch_epoch)
                comm_ops.wait_i32_until_greater_than(
                    a_launch_ready + fx.Int64(peer) * fx.Int64(4), launch_epoch - fx.Int32(1)
                )
    # ...
    G2_CHUNK_MIN_ROWS = 3072 * fuse_topk
    G2_CHUNK_MIN_EXPERT_ROWS = 2048
```

## Result

Stored speedups, `MegaMoEV2` built for 8192 tokens a rank over the kernel, per size in E1 *(field, E1)*: `kernel_1/`
1.093 (2 tokens) to 1.355 (192), 118.0 to 405.0 µs from 1 to 256 tokens (3.4 times the time for 256 times the
tokens); `kernel_2/` 1.061–1.192, 431.0–590.0 µs (1.46 times from 256 tokens on `kernel_1/` to 512 on `kernel_2/`,
two runs); `kernel_3/` 0.975–1.503, 894.0–4350.0 µs (4.9 times from 1024 to 8192). Two sizes under 1, both on
`kernel_3/`. Not timed: the parts separately; the baseline built for the kernels' capacities; the two kernels at a
shared size; skewed routing; any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.3.2 or later, mori 1.2.4 or later and aiter 0.1.21 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the three kernels as of this month, one run per kernel; the ruler's settings, and which rank's time a value is, are not stored with the values] 8 ranks, 48 experts a rank, hidden 7168, top-6, inter 3072, SwiGLU limit 10, baseline aiter's `MegaMoEV2` (`a8w4`) built for 8192 tokens a rank; tokens a rank: speedup (µs); the one-launch kernel built for 256 tokens, 1: 1.222 (118.0); 2: 1.093 (161.0); 4: 1.224 (193.0); 7: 1.166 (237.0); 8: 1.182 (242.0); 16: 1.192 (304.0); 32: 1.18 (322.0); 64: 1.239 (330.0); 128: 1.216 (351.0); 192: 1.355 (382.0); 256: 1.295 (405.0); the same built for 512 tokens, 320: 1.192 (431.0); 384: 1.19 (444.0); 448: 1.104 (501.0); 512: 1.061 (590.0); the persistent kernel, 1024: 0.975 (894.0); 2048: 1.083 (1370.0); 4096: 0.998 (2370.0); 8192: 1.503 (4350.0); the accuracy check stored with every size reads passed (expert-parallel MXFP4 MoE, hidden 7168)
