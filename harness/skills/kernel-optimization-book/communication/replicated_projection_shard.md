---
title: "A projection every TP rank computes whole: when one rank's columns plus an all-gather is faster"
kind: topic
ops: [gemm]
dtypes: [bf16]
regimes: ["rows 8-8192", "N 4096, K 8192, the same input on 8 ranks", "N 8192, K 4096 after an all-reduce", "N 8192, K 40960, the same input on 8 ranks"]
gens: [gfx950]
flydsl: 0.3.2
sources:
  - vllm-project/vllm@v0.34.0:vllm/models/muse_spark/amd/model.py
  - vllm-project/vllm@v0.34.0:vllm/distributed/device_communicators/cuda_communicator.py
  - ROCm/aiter@a6c759b1:aiter/dist/device_communicators/custom_all_reduce.py
---

# Sharding a replicated projection across TP ranks

## Route here when

- A model gives every tensor-parallel rank the same rows and the whole weight of a projection (a replicated
  linear), so all ranks compute the same output, and the projection shows in the step's time.
- Deciding from which row count "each rank computes 1/8 of the output columns, then all-gather" beats the whole
  GEMM, or whether to shard by columns or by rows.
- A collective inside a captured graph costs more than expected: check which of aiter's two all-gather paths the
  framework calls (§2).

The dense GEMM itself is in `../gemm/INDEX.md`; EP's dispatch and combine in `ep_dispatch_combine.md`.

## Where this holds

- Eight MI355X on one node, vLLM 0.34.0's own TP group (aiter's custom all-reduce and all-gather as vLLM builds
  them), Muse Spark's MoE projections: the pooler (4096 x 8192, the same input on every rank) and the unpooler
  (8192 x 4096, applied to the all-reduced output of the experts under expert parallelism), and its DSpark
  draft's input fc (8192 x 40960, replicated, the same input on every rank), all bf16.
- Times are per call in a captured graph of 62 calls on 62 distinct weights (the weights come from HBM), every
  rank replaying at once, the slowest rank; row counts above 512 are eager loops by wall clock.
- Not measured: other TP sizes, other hidden sizes, links other than this node's, a second collective running at
  the same time.

## 1. What sharding trades

- Each rank multiplies its own eighth of the weight's rows (a view of the weight: output columns `512 r` to
  `512 r + 511`), so it reads 8 MiB of weight instead of 64 MiB and does an eighth of the multiply; one all-gather
  along the columns then gives every rank the whole output. The output is computed once across the group instead
  of eight times, and is bitwise the same on every rank.
- The collective has a fixed cost, so there is a crossover: below it the whole kernel wins, above it the shard
  wins by more as the rows grow. Measure it per projection; it was about 70 rows for a 4096 x 8192 pooler.
- Below that crossover a shard still wins where a faster kernel takes its shape: a skinny GEMM that holds the
  512 x 8192 shard and not the whole weight.
- At prefill sizes the collective is bound by the links, about as long as the bytes take.
- The wider the input, the lower the row count at which sharding starts: the whole multiply reads the whole
  weight whatever the row count, the collective only moves the output.
- Sharding the output of a projection whose input is itself the result of an all-reduce (the unpooler after the
  experts' reduce) gains much less: the all-reduce already moves the input once, and the gather moves an output
  twice as wide. Where it wins it wins in a window of row counts: a gate for it is a window measured per row
  count, not a threshold.
- **By rows instead**, for that case: reduce-scatter the partials by rows, multiply the whole weight on a rank's
  eighth of the rows, all-gather the rows. It replaces the all-reduce's second stage and the whole multiply by one
  wider gather, and pays at prefill sizes, not at the rows of a decode step.

## 2. The collective's fixed cost, and which path a framework calls

- aiter has two all-gather paths. Under capture `custom_all_gather` lets the peers read the shard in place (the
  registered path). `all_gather_unreg` first copies the shard into aiter's registered pool, a launch of its own,
  in a captured graph too; vLLM's `tp.all_gather` calls that one (S1).
- aiter's all-gather is taken only up to a size cap per rank (8 MiB with vLLM's pool, S2); past it vLLM falls back
  to RCCL. The kernel itself takes any input its registered pool holds (S3).
- RCCL's reduce-scatter (what vLLM's `tp.reduce_scatter` runs) sums in another order than aiter's all-reduce, with
  intermediate bf16 roundings. A row-sharded form that has to match the all-reduce calls aiter's.

## 3. Every rank must take the same path

- A rank that shards while another does not waits in the collective. Decide from what the ranks have alike (rows,
  shapes, the framework's config, whether a graph is being captured) and agree on anything else over the group's
  CPU channel before the first launch: run the sharded form beside the framework's own at a layer's first eager
  call of a row bucket and exchange the verdict.
- A first call whose rows are all zero or all alike (a capture's warm-up, a framework's profile run) cannot tell a
  shard out of place from one in place: run the check on rows of its own as well, different by row and, for
  per-rank partials, by rank.
- Send every probe all-reduce on every rank, then combine the answers: `all()` short-circuits on a rank's local result,
  and that rank skips a collective the others wait in.
- Run the check only on a pass where the framework's all-reduce reduces: inside a graph-capture window it may not, and
  the comparison there proves nothing.
- In a graph capture agree on the dispatcher's own verdict over the CPU group before the launch: a stride or alignment
  that differs on one rank makes it decline while the others poll it.
- Gather each rank's CU count at set-up and decline on every rank when one has fewer than the workgroups that poll each
  other's puts (a compute-partitioned GPU).
- Before exchanging HIP IPC handles gather the host names: a group that spans hosts passes a check of its ranks, and
  `hipIpcOpenMemHandle` then fails.
- Every wait on a peer gives up after the framework's own step timeout, records itself and sets the group's FAILED word,
  which the server checks after every step.
- The health word set past the deadline leaves the outputs potentially invalid: read it after every step, let the ranks
  vote on it every few steps and all raise at the same step. A failure is then seen up to that many steps late.
- A timed-out wait still returns normally from `run`, since a captured step cannot read the device back; a direct caller
  without that watcher gets no failure signal and must read the word itself.
- aiter's last-dimension gather divides a row into 16-byte packs and does not check the remainder: use it only for rows
  whose bytes are a multiple of 16.
- An exactly cancelling all-reduce input has a zero reference, against which no int4 codec meets an SNR bound: draw
  inputs that do not cancel, or bound those elements absolutely.
- A replicated kernel that is not deterministic already breaks "the same on every rank".
- A group's calls share counters and peer packets, so they are one sequence: every rank makes them in the same order,
  each after its previous call is done. State it, since nothing in the exchange enforces it.
- Trim the gathered vocabulary by the padding of the rank that has it, gathered with the row: each caller's own
  rank-local `pad` gives different argmax indices on the other ranks.
- A workload with `start = pad = 0` on every rank never exercises disjoint vocabulary offsets: draw each rank its own
  start and a nonzero pad on the last.
- Push a record's parts from where the pool keeps them, each at its own row stride: repacking the strided inputs first
  copies all `n_rows` records on every call, not the requests' own.
- A rank-local dispatch or setup failure leaves the others waiting inside the collective: gather every rank's verdict
  on every variant before the first launch, and after a failed one the launch each rank stopped at.

## Unverified records

These were recorded once on a serving stack and kernels this book does not carry; do not act on them without
measuring.

- § 1, the crossover: *(field, E1)* the local GEMM takes 10 to 17 us from 64 to 512 rows where the whole one takes
  19 to 46 us, and the all-gather 6 to 14 us on aiter's registered path. Sharded against the fastest whole kernel:
  16.4 against 18.1 us at 72 rows, 18.2 against 21.5 at 128, 27.1 against 37.5 at 384, 32.6 against 44.3 at 512.
  At 64 rows the whole kernel wins (16.9 against 17.8) and at 8 rows by more (12.2 against 14.7).
- § 1, below the crossover: *(field, E10)* at 16 to 32 rows vLLM's skinny GEMM (`wvSplitKrc`, exact) multiplies
  the 512 x 8192 shard in 6.5 to 6.6 us where aiter's tuned GEMM takes 8.9 to 10.7: 12.1 us sharded
  against 14.2 whole at 16 rows, 12.2 against 15.4 at 24, 12.4 against 15.7 at 32. At 8 rows no kernel takes the
  shard under 8.9 us and the whole kernel wins; past 32 rows the skinny kernel's workspace does not hold the
  shard.
- § 1, prefill sizes: *(field, E2)* at 8192 rows (eager) the sharded pooler takes 242 us against 371, the
  all-gather of the 64 MiB output 155 us.
- § 1, a wider input: *(field, E9)* a replicated 8192 x 40960 projection (a speculative-decoding draft's input
  fc, 640 MiB of weight, one call a step): 24.9 against 106.4 us at 8 rows, 29.9 against 123.2 at 64, 67.3 against
  231.2 at 384, 782 against 3552 at 8192 (eager). It wins at every row count; the pooler (64 MiB of weight) only
  from 72 rows.
- § 1, after an all-reduce: *(field, E3)* by columns, 64 to 512 rows: within 4 us of the unsharded tail either
  way. *(field, E11)* Against the whole unpooler as deployed (its kernel changes with the row count) the shard
  wins 6 to 13% from 192 to 416 rows, and under 5% at 128, 160 and from 432 rows.
- § 1, by rows: *(field, E4)* 576 against 702 us at 8192 rows, 301 against 358 at 4096, 102 against 108 at 1024;
  at 256 to 512 rows 2 to 5 us less than the unsharded tail, at 64 and 128 rows slower.
- § 2, the two all-gather paths: *(field, E5)* aiter's all-gather of a [rows, 512] bf16 shard along the columns:
  5.4 us at 8 rows, 6.2 at 64, 7.3 at 128, 11.9 at 384, 14.4 at 512 on the registered path, and 1.4 to 1.8 us more
  through vLLM's `tp.all_gather`.
- § 2, past the size cap: *(field, E6)* at 16 MiB a rank the copy-in all-gather called directly took 357 us where
  the RCCL fallback took 400.
- § 2, the reduce-scatter: *(field, E7)* RCCL's is slower than aiter's (9.5 to 22.4 us against 6.8 to 14.7 from
  64 to 512 rows of 4096 columns), and 64% of the outputs of a tail built on it differ from the all-reduce's,
  rel. L2 4.6e-3.
- § 3, determinism: *(field, E8)* aiter's tuned split-K kernel for the whole pooler gave eight different outputs
  on eight ranks from one input at 64 and 128 rows.

## Evidence

- E1 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (median of 7 interleaved rounds), 8 ranks on vLLM 0.34.0's TP group, captured graphs of 62 calls on 62 distinct weights, slowest rank; aiter a6c759b1] pooler 4096 x 8192, whole against sharded, 64 to 512 rows; the whole kernels' times at 64 and 384 rows on one GPU
- E2 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), same group, eager loops over 62 weights by wall clock] pooler at 8192 rows: whole 371, sharded 242, all-gather alone 155 us
- E3 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler] all-reduce of [rows, 4096] then the unpooler 8192 x 4096, whole against its 1024 output columns a rank plus an all-gather: 25.9 / 24.4 at 64 rows, 33.9 / 32.2 at 128, 45.6 / 43.7 at 256, 58.2 / 54.7 at 384, 65.3 / 67.4 at 512
- E4 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler to 512 rows, E2's above] the same tail by rows with aiter's reduce-scatter: 33.1 at 64 rows, 36.5 at 128, 42.8 at 256, 53.8 at 384, 61.1 at 512, 102.1 at 1024, 169.4 at 2048, 301.0 at 4096, 576.1 at 8192; unsharded 107.8, 188.8, 358.3, 702.3 from 1024 rows
- E5 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler, the all-gather alone] registered path against vLLM's copy-in path: 5.4 / 6.8 at 8 rows, 6.2 / 7.7 at 64, 7.3 / 8.9 at 128, 9.9 / 11.6 at 256, 11.9 / 13.6 at 384, 14.4 / 16.2 at 512
- E6 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E2's ruler] the unpooler on 1024 rows then an all-gather of [1024, 8192] a rank: 357 us with aiter's all_gather_unreg, 400 through vLLM's tp.all_gather
- E7 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler] reduce-scatter of [rows, 4096] by rows, aiter's against RCCL's, and the outputs of the row-sharded tail built on each against the all-reduce's
- E8 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1, one input on 8 ranks] aiter's gemm_a16w16 at M 64 and 128, N 4096, K 8192: 8 distinct checksums, rel. L2 against fp64 3.2 to 3.6e-3 (F.linear 1.66e-3)
- E9 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler on one weight to 384 rows, E2's above] a replicated bf16 projection 8192 x 40960, whole against its 1024 output columns a rank plus aiter's all-gather: 106.4 / 24.9 at 8 rows, 107.0 / 25.1 at 16, 123.2 / 29.9 at 64, 142.0 / 38.2 at 128, 231.2 / 67.3 at 384, 505 / 150 at 1024, 3552 / 782 at 8192; all-gather alone 6.1 at 8 rows, 19.7 at 384
- E10 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler] pooler at 16 / 24 / 32 rows: whole 14.24 / 15.41 / 15.74 (aiter's tuned GEMM; a FlyDSL bf16 GEMM for this shape 14.2 at 16 rows on one GPU), this rank's 512 x 8192 through aiter's tuned GEMM 8.94 / 10.52 / 10.69, through vLLM's wvSplitKrc 6.50 / 6.62 / 6.61, all-gather 5.43 / 5.44 / 5.56, sharded with wvSplitKrc 12.07 / 12.19 / 12.36; at 8 rows whole 12.21, shard 8.89, sharded 14.7
- E11 [2026-12, gfx950 (MI355X ×8), FlyDSL 0.5.0, N=1 (7 rounds), E1's ruler] unpooler 8192 x 4096 on rows equal on all ranks, whole as deployed (aiter's tuned GEMM, or a FlyDSL bf16 GEMM for this shape at the row counts it was built for) against its 1024 output columns a rank through F.linear plus aiter's registered all-gather, us: 128 rows 21.36 / 21.18, 160 22.52 / 22.02, 192 25.46 / 23.20, 224 28.05 / 24.55, 240 28.73 / 24.96, 256 29.27 / 25.86, 272 33.17 / 29.42, 288 33.71 / 30.75, 304 34.44 / 31.24, 320 34.96 / 30.93, 336 35.97 / 32.70, 352 37.13 / 33.07, 368 36.98 / 32.20, 384 37.70 / 32.72, 400 38.84 / 35.57, 416 39.18 / 36.73, 432 39.31 / 37.36, 448 39.86 / 38.08, 480 40.91 / 39.38, 512 41.65 / 40.82
- S1 vllm-project/vllm@v0.34.0:vllm/distributed/device_communicators/cuda_communicator.py:545 `_maybe_aiter_all_gather` calls `aiter_comm.all_gather_unreg`
- S2 ROCm/aiter@a6c759b1:aiter/dist/device_communicators/custom_all_reduce.py:2610 `should_custom_ag` takes an input up to `_cag_max_size`, by default `max_size / (2 * world_size)`
- S3 ROCm/aiter@a6c759b1:csrc/kernels/custom_all_reduce.cu:675 `all_gather_unreg` rejects only an input larger than the registered buffer
