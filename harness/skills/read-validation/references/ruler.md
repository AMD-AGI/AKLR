# How AKLR Times and Judges a Point

Sources: `aklr/core/validation/validators/bench/` (`_measure/` for the accuracy check, the timing and
the statistics, `_plan/` for what a Point is timed against, `_judge/` for the judging),
`aklr/core/platform/env.py`.

## Accuracy

- Each Point is checked on `--num-trials` input sets (default 3), drawn by the schema's
  distributions with a seed from the schema name, the workload and the trial. Each trial calls the
  kernel once, eagerly, the way dispatch calls it, and compares its outputs with the Reference's by
  the contract's error bounds. A Point that fails a trial stops there and has no timings.

## Timing

- Every call is replayed in a CUDA graph and preceded by a 1 GiB cache flush inside the graph, so
  weights and activations come from HBM on every call. A timing is the kernel tracer's GPU time per
  call in a 20 ms graph; a tracer fault is timed again once. The tracer times a kernel by a
  completion signal on its packet, and a packet behind a signalled one completes no sooner than
  about 4 µs after it. So the flushes carry no signal, and of a call's neighbouring kernels each
  is timed in the replays the other is not: a call's time is the sum of its kernels' means.
- Each trial's input set is timed once its check passes: the candidate and its opponent once each,
  in a seeded shuffled order (`bench_cudagraph` warms up and repeats the call itself). A trial's
  log ratio is `log(t_opponent / t_candidate)`.
- What a Point is timed against:

  | Case | Opponent | Threshold | Speedup written back |
  |---|---|---|---|
  | the base holds this very kernel at the Point | Baseline | Retain | measured |
  | the base serves another kernel, with a stored speedup s | Incumbent | Hard Entry | the speedup over the Incumbent × s |
  | the base serves another kernel, without one, and the op has a Baseline | Baseline | Hard Entry | measured |
  | the base serves another kernel, without one, and the op has no Baseline | Incumbent | Hard Entry | the speedup over the Incumbent |
  | nothing served, no base or a first release | Baseline | Retain | measured |
  | nothing served otherwise | Baseline | Hard Entry | measured |
  | neither a Baseline nor an Incumbent | nothing | - | 1.0 |

## Judging

- The gate is the mean log ratio over the trials, exponentiated: their geometric mean. No confidence
  bound: a ratio near a threshold can flip between runs. For the gate only, each trial's log ratio
  is clamped to ±ln 2: a report's `ratio` never shows more than 2.000. At either end, read the
  medians.
- Thresholds: Hard Entry 1.05 (`DEFAULT_MIN_SPEEDUP`; `not_faster` at or below it), Soft Entry 1.03
  (`DEFAULT_SOFT_MIN_SPEEDUP`; `AKLR_SOFT_MIN_SPEEDUP` sets another, at most Hard Entry),
  Retain 0.99 (`regressed` at or below it), and dispatch's `AKLR_MIN_SPEEDUP`, 1.05 by default,
  the stored `speedup` a Point needs to be served.
- A schema is admitted when at least one Point is correct and its speedup over its opponent, to 3
  decimals, reaches Hard Entry (>=, as dispatch compares a stored one), even where its gate was Retain;
  where nothing is timed, correctness is enough. A Point the base holds with this very kernel, at
  the same axes and scalars, admits from Soft Entry instead, so a kernel measured near Hard Entry
  does not fail `no_qualifying_workload` in one run and pass in the next. A Point new to the file
  admits from Hard Entry. Dispatch goes by the stored speedup, not this run's: one stored under
  `AKLR_MIN_SPEEDUP` is not served on its own (an `any_size` sibling that qualifies serves their
  shared key).
- Without `--base` (CI's manual runs, and a push to main that was force-pushed, or whose previous
  run was cancelled or could not be looked up) there is no base to say what was held, so the
  file's own stored measurement says it: a Point stored as passed at Soft Entry or more admits from
  Soft Entry, any other from Hard Entry. A PR's CI always has a base, and there a stored speedup
  earns nothing; a local run without `--base` is looser than CI for a kernel whose file already
  carries a speedup.
- A schema admitted with no Point at Hard Entry is listed under `Admitted at Soft Entry only`
  (`soft_admissions` in `report.json`, and a line of the console summary). On main the bot writes a
  measured speedup back when it differs from the stored one by more than 2%, so such a kernel can
  go from served to not served without a failure; the list is where that shows.
- The stored `speedup` is the geometric mean of the **unclamped** trials, to 3 decimals. A Point
  whose stored speedup is under 1.05 is never served.
- Without `--base`, nothing is served at the base: Points are held to Retain against the Baseline.
  Validate with `--base origin/main` before trusting a pass.

## What moves a result

- **Per-call weight caches miss.** A kernel that caches a prepared weight keyed on one tensor misses
  on every timed call, since each set brings its own weight, as a model's layers do. Measured on CI:
  a FlyDSL decode GEMM that re-packs `b` on a miss took 17.45 µs against the baseline's 7.12 µs at m = 4, and
  its stored 1.109 did not hold.
- **The dispatch floor.** A kernel reads about 2.2 µs or more whatever its work: a one-workgroup
  empty kernel takes 1.7 – 1.8 µs replayed back to back, signalled or not, and reads 2.0 – 2.5 µs
  behind the flush. The floor rises with the grid: 2.4 µs for an empty kernel of 256 workgroups,
  3.2 µs for one of 4096, each 0.4 – 0.7 µs over back to back. About 0.2 µs of that is there with
  no packet signalled (kernels replayed right behind a 1 GiB read take that much longer by CUDA
  events than behind a 16 MiB one); the rest was not separated from the flush. Work that keeps a kernel under its grid's floor does not
  show. Above it, a kernel up to 36 µs that reads no memory reads within 0.25 µs of its back-to-back
  time (one of 53 µs read 0.5 µs less), and
  one that reads memory reads it cold. A reading is not what the kernel adds to a graph, since one
  kernel's teardown overlaps the next one's launch: an empty kernel reads 0.25 – 0.7 µs more than
  it adds, three short kernels tried up to 0.35 µs less, and an add over 8M floats 6 µs less than
  the graph behind the flush grows by, which also holds what the add does to the next flush.
  Near the floor a gain is partly a fixed latency difference, which need not carry across nodes.
  Timings taken before the tracer chose which packets to signal read every kernel at 4.2 µs or
  more: the hip add + RMSNorm at hidden 6144 read 4.44 – 4.56 µs from 4 to 256 tokens then, and
  reads 2.66 – 3.58 µs now. The measurements are in
  [dispatch_floor.md](dispatch_floor.md).
- **Which replays time a kernel.** Two timed kernels next to each other on a queue, as in a call
  of two kernels or more, take turns over the replays to be signalled; a replay that does not time a
  kernel counts it at its mean over those that do. The second of two is never read in the first
  replay, and a graph of them needs two replays.
- **Fork and join.** A kernel on a forked stream or behind a join reads more than alone: 3.9 – 4.0
  against 2.7 µs on a forked stream, 8.5 – 8.8 against 8.0 µs behind the join; the cause was not
  separated. The forked and joined call read 17.5 µs where a graph of such calls grows by
  24 – 27 µs a call.
- **Another profiler in the process.** rocprofiler-sdk's kernel-dispatch tracing signals every
  kernel packet, and `torch.profiler` turns it on: an empty kernel read 3.3 – 3.5 µs inside
  `torch.profiler.profile` against 2.1 µs outside. Keep such tools out of the timing process.
- **Spike timings.** Under the former 32-round protocol, two candidate rounds at +35 % and +21 % over
  the median took a Point with a median ratio of 1.024 to a lower bound of 0.995. They come from the
  node: a CI run validating 88 schemas on 8 GPUs at once had spikes on both sides. With one timing
  per trial, a spike moves the geometric mean directly; the stored speedup includes it unclamped.
- **Node and load.** The same kernel sources (add + RMSNorm) validated on a development node and on
  CI's, which ran 88 schemas on 8 GPUs at once, moved per Point by −2.5 % to +2.3 %; the same node
  twice moved them by under 1 %. A margin of a few percent is node-dependent.
- **Sweeps are not the gate.** A config sweep's single-input-set median predicted the former
  protocol's lower bound within −6 % to +2 % in these runs. Settle choices worth 1 – 2 % with validate.
- **Hot caches overstate.** A benchmark that replays without flushing can keep a decode GEMM's weight
  in MI355X's 256 MB MALL; AKLR reads it from HBM every call (a 25 MB weight took ~6 µs, about
  4.2 TB/s). Re-tune a configuration found hot.
