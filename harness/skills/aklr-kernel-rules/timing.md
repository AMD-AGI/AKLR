# How AKLR measures a kernel

What AKLR's timer reads, who measures, and what the stored number does not say. Sources: `OpBench` and
`MeasurementProfile` in `aklr/core/validation/validators/bench/_measure/`, `bench_cudagraph` in
`aklr/core/utils/testing.py`, `aklr/plugins/aiter/README.md` § Inputs and workloads. Thresholds, the gate and what moves a result:
`harness/skills/read-validation/references/ruler.md`. Each general lesson stays in the book, linked from the row
that needs it.

## The ruler

| Part | What AKLR does |
|---|---|
| A reading | The call is captured several times in one CUDA graph, as many as fill 20 ms, each behind a 1 GiB read that empties L2 and MALL. The graph is replayed 10 times. A call's time is the sum of the device times of its kernels, read by AKLR's own rocprofiler-sdk tracer and averaged over the replays. The flush, host time and the gaps between kernels are left out. The reading is the median over the captured calls |
| A trial | A new input set, checked first ([validate.md](validate.md) § What bench does at each Point), then one reading of the kernel and one of its opponent, in a seeded shuffled order. `--num-trials` trials, 3 by default |
| The opponent | The file the base serves at the Point (the "incumbent") when it has a stored speedup, else the contract's baseline class, called as the engine calls it. Both are timed by the same clock on the trial's inputs |
| `speedup` | The geometric mean over the trials of opponent time / kernel time, to 3 decimals; against an incumbent, times the incumbent's stored speedup. A mean of 3 with no confidence bound: one trial's spike moves it |
| `microseconds` | The median of the kernel's readings over the trials, when the opponent is the baseline |
| The inputs | Per trial, drawn on the GPU from the contract's `distribution`s with a seed from the schema name, the workload and the trial; the workload's own scalars in every trial |

The report names the bench's protocol: a hash of the profile and of the measuring code. Compare numbers only between
reports that name the same one. A value stored by the former bench, as in a file CI has not measured again, is a
one-sided lower bound over 16 or 32 rounds on one input set.

## Who measures

- CI's GPU jobs run on a PR labelled `ci:gpu` and on every push to main. `aiter-test` times `aklr/plugins/aiter`
  against the baseline aiter of `stack.json`. `sglang-test` and `vllm-test` time their plugins' ops against the
  image's own code, and build and check `aklr/plugins/aiter` there without timing
  (`harness/skills/read-validation/references/ci.md`).
- A PR is judged on the merge of its head into its base. The numbers a kernel is served on are measured on main
  after the merge and written into the file by a bot PR. CI rewrites a stored value only when it moves by more
  than 2% (README § Inputs and workloads).
- A local validate runs the same ruler and writes its numbers under `--out`. It decides nothing. Use it to find
  the Points CI will demote, and to A/B ([validate.md](validate.md)).

## The floor

AKLR's timer is a per-kernel profiled timer. On it every kernel of a call reads at least about 4.4 µs on MI355X,
whatever it does. The measurements, taken on this tracer, are in the book's pitfall page on that floor
(`../kernel-optimization-book/pitfalls/INDEX.md` lists it). In AKLR this means:

- **A Point whose baseline reads 4–5 µs may be at the floor.** A kernel that is faster back to back can read
  parity there and be demoted as `not_faster`. A stored speedup near 1.0 at such a Point is not evidence that the
  Point has no headroom, and a small stored gain is a fixed latency difference that does not carry across nodes.
- **A call of n kernels reads at least n floors.** On this ruler, folding two launches into one is worth one floor,
  and where both sides sit on the floor the ratio is the ratio of their launch counts. A launch that zeroes
  counters, a dtype conversion in `run` and a separate reduce kernel each cost one.
- **A deployment's graph pays less per extra kernel than the floor**
  (`../kernel-optimization-book/triton/authoring.md` §7). A design chosen only to save floors gains less end to end
  than its stored speedup says.
- **Check it at your Point, before a campaign.** Look for baselines at 4–5 µs in a validate report, or in
  `$RUN/baseline.json` of a forge_task run. Time an empty kernel (a one-element `zero_`), the baseline and the
  candidate with AKLR's clock ([validate.md](validate.md) § Reproduce one trial outside validate). A side that
  reads about what the empty kernel reads is at the floor.

## What the number leaves out

| AKLR's bench | So | The general lesson |
|---|---|---|
| Host time is not in a reading | A cheaper launch path gains nothing here. An eager caller, such as an uncaptured prefill batch, pays it | `../kernel-optimization-book/pitfalls/eager_call_host_time.md` |
| The kernel has the GPU alone | A wait on another workgroup always completes. Run the stress check | [validate.md](validate.md) § Stress |
| Every call starts with cold caches | A configuration tuned on a hot cache can lose. Tune under the flush | `../kernel-optimization-book/gemm/small_m.md` §1 |
| A reading replays one trial's call, and a mutable input (a KV cache, a recurrent state) is replayed in place | A kernel that writes only what changed reads faster than it will in serving. Quote its time with the state refreshed before each call | `../kernel-optimization-book/pitfalls/state_kept_across_calls.md` |
| Each trial brings its own tensors, weights included, but a reading binds them once, warms the call up, then captures it, and a replay runs no Python | A kernel that caches a prepared weight keyed on the tensor misses only before the capture, in the trial's eager check and in the timer's first warm-up call. No timed call pays for the preparation, the stored speedup leaves it out, and no check of bench exposes the cache. It stays ruled out (SKILL.md, Stop table): a weight rewritten through `.data.copy_` keeps its address and `_version` | the same page; README § Semantics |
| Inputs come from the contract's `distribution`s, not from a model | Lengths, indices and routing can all take the fast path, have no locality, or never leave a tile empty. Read each input's `distribution` in the definition file and ask whether serving looks like it | `../kernel-optimization-book/pitfalls/degenerate_points.md` |
| A var axis that is not `any_size` is served only at the listed values | A speedup stored at a pool or table size the model never sends serves nothing | the same page |
| Every trial is checked and timed at the workload's own scalars | A scalar that changes the work, such as an iteration count, is run at the listed value only. A value elsewhere in its range is never run: test it yourself | — |
| The baseline's output is compared with nothing. Only a baseline that declines the Point is reported, as `baseline_unbound` | A baseline that computes wrong, or less, becomes the denominator. At a Point with a surprising ratio, check the baseline's output against the reference | `../kernel-optimization-book/pitfalls/baseline_silently_wrong.md` |
| The baseline is the installed build | `aklr/plugins/aiter` is timed against aiter at the commit in `stack.json`, an op of the sglang or vLLM plugin against the engine image's own code and aiter. A ratio taken on another build has another denominator. The report does not record aiter | `../kernel-optimization-book/pitfalls/measured_a_different_build.md` |
| Bench runs the `content` of the definition file | Editing a `kernel.py` beside it changes nothing. Put the file into the definition before you validate | the same page |
| The speedup of another harness is not this one | A KernelForge score, an eager probe and a back-to-back replay each differ from the stored value | `../kernel-optimization-book/pitfalls/speedup_from_another_ruler.md` |

## How far a number moves by itself

- The same sources at the same Point differ by a few percent between runs, more near the floor. The measured
  spreads are in `../kernel-optimization-book/triton/tuning.md` §1 and in ruler.md § What moves a result.
- Leave a margin over `AKLR_MIN_SPEEDUP`. A Point stored near 1.05 can go in and out of service from one CI run
  to another.
- Compare speedups at one Point only, and report both times. Across Points a ratio mixes the baseline's change
  with the kernel's.
- A gap of a few percent between two files' stored values, measured in different CI runs, says nothing about the
  two kernels. Time them in the same trials ([validate.md](validate.md) § A/B one change).

## Tracer faults

A `platform_fault` whose detail says `tracer:` is the timer failing on a call that did not raise: the tracer lost
records, not the kernel. AKLR has already read the call once more in place (`OpBench.time` in `_op_bench.py`). Run
validate again, on an idle machine. Do not keep or revert a change on it. `bench_cudagraph` called directly raises:
a harness of your own reads once more itself. The general lesson:
`../kernel-optimization-book/pitfalls/profiler_misses_kernels.md`.
