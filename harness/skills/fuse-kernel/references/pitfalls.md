# Pitfalls (each happened)

- **validate's floor flatters and hides.** A short kernel reads about 4.4 us on validate's clock with this branch's
  tracer, though not every one (a `fill_` launch read 2.1 us in round 26: time the one you remove): a removed
  launch reads as up to 4 us saved where serving saves 1.6, and two kernels under the floor cannot be told apart
  ([method.md](method.md), What one launch costs). Judge on both clocks (`opcheck`).
- **A warm single-GPU estimate undershot.** 32 calls back to back with warm caches predicted 0.44 ms a step for
  the quantizer-into-GEMM fusion; serving gained 0.86 ms: between a layer's two calls the caches go cold, and a
  removed kernel takes its cold reads with it. Price by launches, expect more, and measure in serving.
- **A route that never ran.** Routes installed for one framework version do not hook the next
  (`aklr hooks ... outside their version policy`); a route that hooks can still fall back on every call
  (`out_of_contract` for a KV pool above 2 GB; `no_workload` at row counts 40, 56, 80). `served` shows it in one
  screen; read it before and after.
- **Fusing what upstream already fused.** vLLM's monokernel paths and SGLang's newer images fuse whole layers at
  some row counts and flags; a chain taken from an older trace can be gone. Check the image the model is served
  with and the framework's in-flight PRs first.
- **validate called a slower kernel faster** (a one-launch kernel at 4 rows: [method.md](method.md), What a
  hand-off costs). Listed for that row it would have passed validation and slowed serving by a microsecond a layer.
- **The last finisher is not free.** The fold runs on one CU: against a spin fold it lost 15.6% at 128 rows and
  22% at 256; against a separate fold launch it lost at 128 rows on the wall clock while winning on validate's.
  List a fused kernel only for the rows where `opcheck` shows it winning on both clocks.
- **Redoing work in every workgroup is not always cheap.** A routing sort repeated by every workgroup lost on a
  wide grid; quantizing every row of a block lost until only live rows were quantized.
- **A profiler window stalls the server.** Exporting a trace window blocks serving for 10-20 s; client results
  of a run with windows are comparable only with another run with the same windows. Median ITL survives it,
  the mean does not.
- **Kernel names lie about kinds.** `_project_async` is a GEMM; a name with `reduce` may be a cross-rank
  collective. The tier A number from `chains` needs a catalogue written from source for the chains that matter.
- **The tracer has to be loaded first.** `census` and `opcheck` import `aklr.core.utils.testing` before the
  process's first kernel; otherwise the replays of a graph cannot be attributed.
- **Served in the census is not served in serving.** The census runs a kernel at workloads its file records as
  served. A row count the file marks `not_qualified`, an op whose aiter function has no route (kernels without a
  selector), an aiter build without the plugin interface (`aklr: this aiter has no plugin interface` in the log: a
  recipe that serves on the image's own aiter), a route outside its version policy: none of these shows in the
  census. Only `served` on the run's log does.
- **A baseline can hang the census.** Two MoE baselines spun on the CPU for ten minutes with an idle GPU under the
  tracer at 2 and 4 rows; the census has no watchdog. Split it (`census --shard I/N`, every Nth schema), give each
  shard its own lock's time limit (`gpu_task.sh run --minutes`), and rerun without the file that hung.
- **A prefill-sized workload under the replay clock.** A workload with a small first axis can still be 8K tokens:
  32 calls a graph, a thousand replays of it take tens of minutes. The replay timing keeps to a time budget; a
  census filter has to read the row axis, not the smallest axis.
- **The candidate that was not measured.** A check that builds the candidate from a copy of the incumbent's
  schema got the incumbent's kernel back from the builder's cache (the copy kept the cached content hash) and
  reported it as the candidate, right and no faster. `opcheck` re-hashes now; in any harness of your own, see
  that the candidate's row lists the candidate's kernel names.
- **The launch share is not the gain.** GLM-5.2's MXFP4 MoE in one launch returned 1-2% where its launches were
  38-42% of its replay time: they were stages ([method.md](method.md), What a stage boundary costs; Pricing).
- **A row nobody listed** (GLM-5.2's MXFP4 MoE: [coverage.md](coverage.md)). Run the scenario's committed kernels
  at unlisted rows (`opcheck --also`) before writing a kernel, and before pricing any fusion for that op.
- **A margin inside the spread.** Two kernels 0.1-0.3 us apart with 0.3 us between readings: `opcheck --repeat`.
  And compare a tool's numbers with its own only: `opcheck`'s replay clock read one kernel up to 1 us below a
  hand-written 32-call replay loop.
- **A disturbed run.** With another load on the GPU a 4-row incumbent read 64.6 us on validate against 24.2
  stored, and the candidate's replay doubled. `opcheck` flags a row whose incumbent is a quarter off its stored
  time; drop such a run.
- **A profiler that paces the step it measures.** Kimi-K3 on vLLM read as "the host limits vLLM"; it was the
  tracer, an open window making the runtime submit the graph node by node, and on a bare node the host's page
  migration under the server's pinned KV ([ledger.md](ledger.md), First, has both). `pace`
  shows the pattern; a run without windows decides.
- **Ranking a segment by its launches.** A KDA verify chain priced at 1.5% by its launches returned 8%: its heavy
  kernel was 8x its floor ([ledger.md](ledger.md), Three sources). Price heavy kernels before ranking.
- **A kernel's time on a second stream is not its floor.** A framework that overlaps two branches on two streams
  (vLLM's shared expert beside the router) shows both branches' kernels longer than they are alone: a 4 MB router
  GEMM read 19 us. Do not price such a kernel from the trace; time it alone.
- **A stretch off the critical path.** A fresh agent, given only this skill (2026-12-04), fused Kimi-K3.1's shared
  experts on vLLM (gate_up, SiTU and down: 3 launches to 2, right at 46 row counts, served at 15-125 rows on all 8
  ranks). It priced them at 2.5-2.9% of the step from another session's rocprofv3 trace of an earlier build, in
  which every graph node sat on one queue. End to end: +0.2%, decode steps unchanged (21.065 against 21.088 ms at
  40 rows). In the build it served, the shared experts run on a second stream beside the 90-110 us routed-experts
  kernel; a trace of that build showed them in parallel, and moving them to the main stream slowed the step by
  only 0.16-0.43 ms. Read the stream in the source and trace the build being served before pricing.
- **A segment named after a shared kernel.** A router GEMV that the sparse indexer also calls put every index
  layer's attention segment in the MoE's row of the ledger. Name a segment by kernels only it launches
  (the catalogue's `"segments"` table).
- **A disturbed micro-benchmark.** A stream join inside a graph read 85-110 us with a filler on the same GPU and
  3 us alone. Another process on the GPU makes every queue switch wait for its kernels.
- **Variants that were one binary.** FlyDSL keys a compiled kernel on the scalars, strings and tuples its closure
  holds, not on lists or dicts: four variants that differed in a list of stages timed alike to 0.01 us, because
  they were the first one compiled. Pass a structure as a tuple, and distrust variants that agree to the digit.
- **A counter in a small kernel** costs 3.0 us a launch: take the launch tag from the dispatch id
  ([method.md](method.md), A chain of GEMMs that pays).
- **An entry point with a knob.** audit's SA4 wants a schema's `run` to take exactly the contract's keyword-only
  parameters: a tuning switch on it fails the schema. Keep switches on an inner function.
- **A contract written from a function's branches, not from the checkpoint's layers.** sglang's
  `rocm_absorb_v_bmm` has a branch that hands a block-fp8 o_proj fp8 codes and scales. GLM-5.2's FP8 checkpoint
  never takes it: sglang 0.5.23 keeps a block-fp8 linear's scales in `weight_scale_inv`, the branch tests
  `weight_scale`, so o_proj gets the bf16 row and quantizes it inside its own linear. A contract, a baseline and
  a kernel were written for the pair of codes before the loader was read. Before a contract, read what the
  loader leaves on the layer (its attributes after `process_weights_after_loading`) and follow that through
  every early branch of the functions on the path.
- **A reference that divides on the GPU.** `x.abs().amax(-1) / 448.0` on a GPU tensor is a product with a rounded
  reciprocal: the scale comes out one ulp from IEEE's in about one row in thirty, and every code of that row that
  lands on a rounding tie moves (a row whose largest value is 3.25 has ties at every multiple of it by k/16). A
  kernel that matched sglang's quantizer and the CPU bit for bit read 37 dB on those rows against a reference
  computed on the GPU, and validate failed 2 of 28 workloads at 42-44 dB. A reference's divisions that feed a
  rounding go through float64 (`(amax.double() / 448.0).float()`), which is IEEE's float32 quotient on any
  device; a unit check computes the quantizer on the CPU.
- **Rows read one after another.** A GEMV workgroup that quantizes its rows in a loop of load, reduce through
  LDS, quantize pays each row's load latency and two barriers in turn: 0.55 us a row (7.4 us at 1 row, 9.4 at 4,
  11.6 at 8, on a 34 MB weight). Issuing the rows' loads together and exchanging all their maxima through LDS at
  once took 4 rows to 8.1 us; holding 8 rows' words in registers at once slowed the waves again (10.6 at 8 rows),
  batches of 4 did not (9.8).
- **A row left for a caller that was not the only one.** DeepSeek-V4.1's tail route left `wo_a`'s row unwritten for
  `MQALayer._project_wo_b`, "the function's one caller's next statement". The DSpark draft model's attention
  (`deepseek_v4_dspark.py`) calls the same module function and hands the row straight to its own `wo_b`: the
  served model failed at its first graph capture, in the arm that had no measured file at all (a route that
  leaves rows does so before any op is asked). Before a route leaves anything unwritten: grep every caller of
  the target across the model files, the draft model's included, and tie the route to the caller it was read
  on (here a context the route around `MQALayer.forward` sets; outside it the function is the framework's).
  And serve the model once with the routes installed before validating anything else on it.
- **A route target that is bound only on some machines.** Two routes targeted functions through the modules that
  import them (`deepseek_v4_fused_mhc.post_attention_norm`, `deepseek_v2_hip_moe.rocm_dsv3_router_split_k`),
  which import them only on gfx950 with aiter on. AKLR resolves every target at start and treats a name missing
  from a module it can import as a renamed target: a server on another GPU, or without `SGLANG_USE_AITER`,
  would have ended at start, for any model. Target the function where it is defined; sglang's registry carries
  the patch to every module that imported it (check: import both modules, apply the hooks, compare the
  bindings before and after).
- **A baseline with a launch the framework does not make.** A clone of the input inside the baseline's timed
  call made a fused op read 2.07-2.52x where it is 1.41-1.84x. Count the baseline's launches against the
  framework's own call path before believing a ratio.
- **Timing a build with a stage missing.** A diagnostic variant that leaves out a producer stage does not get
  faster: its consumers wait the full poll bound at every launch. Take a stage out by having it publish zeros,
  never by removing it.
- **A Triton kernel run from a string.** A committed Triton kernel's source taken out of its schema file and
  `exec`'d fails at its first launch (`No function definition found`): Triton reads the source back. Write it to
  a file and import it.
- **Workloads at row counts only one kind of graph runs.** Read the recipe first. main's daily Kimi-K3 vLLM recipe
  (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`) runs FULL_DECODE_ONLY: its startup logs `Cudagraph mode FULL_AND_PIECEWISE
  requires piecewise capture, but the loaded model provides neither a compiled submodule nor breakable CUDA graphs.
  Overriding to FULL_DECODE_ONLY`, and its graphs' rows are requests x tokens a request (5 n), unpadded. A recipe that
  keeps PIECEWISE also captures at `cudagraph_capture_sizes` (2, 4, ... 480: even): an op whose schemas listed the
  even counts only served at 2 and more requests and never at one (5 rows), and its "serves: first at 6 rows" log
  line came from the PIECEWISE capture; list both there. Eager prefill and mixed steps call an op at other rows
  still; the step log's scheduled tokens are the graphs' rows.
- **A schema whose point lists the scalars' dtypes.** `OpContract.narrow` rejects a point whose `dtypes` name the
  scalar inputs (`beta`, `routed_scaling_factor`) as "outside the domain": a point's dtypes are the tensors'; the
  scalars' values go into every workload's `scalars`.
- **A consumer that changes at a row count.** sglang 0.5.23's DeepSeek-V4.1 router is a split-K GEMV whose fp32
  partials a fused gate sums up to `gate.rocm_router_max_tokens` (64) rows, and `MoEGate.forward`'s bf16 GEMM past
  them. An op fused onto the router must write what the consumer at those rows takes: one op whose output is the
  partials up to 64 rows, another whose output is the bf16 logits past them, both behind one route on the
  producer (two `around` routes on one target chain and warn). Read the consumer's branch at every row count the
  schemas list before writing the contract.
- **A stale schema file in a copied tree.** A tree copied over an older copy keeps the older copy's schema files
  (rsync without `--delete`): validate then times those too, and an arm's measured overlay can carry them. Delete
  what the commit deleted.
- **A MoE timed on the contract's routing** (DeepSeek-V4.1, whose recipe puts the shared expert in every row with
  `--enforce-shared-experts-fusion`: [coverage.md](coverage.md) and SKILL.md, step 8). Read the served log's `point=` lines, not only per-contract row counts: a model's MoE and its draft's are
  different points of one contract.
- **Two cold weight streams and three hand-offs at ~100 rows.** DeepSeek-V4.1's attention front at 96 rows (wqkv_a 10
  MB fp8, RMSNorm + fp8 quant, wq_b 10 MB) lost to sglang's three launches (16.5 us) as one launch (18.8 us) and as
  two (19.3 us). Cold weights arrived at about 10 KB/us per CU here (method.md, What work costs inside one launch),
  so each GEMM needs ~4 us for its weights and sglang's GEMMs already sit there; the fused form needs a split-K
  reduce, a row-wide sum of squares and a codes hand-off between workgroups at 1.2-2.4 us each. Retried at 54-96 rows
  as two launches, one launch and one launch with a unit finish, the best read 0.87-0.91x at 72-96 rows. Before
  fusing a GEMM-norm-GEMM chain past ~50 rows, add the hand-offs' latency to the weights' arrival time and compare
  with the incumbent's launches.
- **One bad record in a profiler window.** A Qwen3.8-Next trace showed a bf16 GEMM family at 31% of the step (61
  calls at 97 us): one window held a single router GEMM recorded as 6.9 s, which, averaged over that window's steps
  and the other windows, added 14.7 ms to every step (the family is 8% without it). Read the per-window step times
  before ranking families; drop a window whose step time is far from the others, or take each family's median, not
  its mean.
- **A FlyDSL launch outside the graph.** A harness took a FlyDSL kernel's stream before the graph capture: the launch
  stayed outside the captured graph and its replay read 0.5 us for a GEMM that takes 4. Take the stream when the
  kernel is called.
- **Contract helpers with narrow shapes.** `StridedRows` reads its row stride from `T.shape[2]` and takes 3-D tensors
  only (a 2-D input forms no point on the fast key); a registered contract's presence attribute must allow both its
  values (an op that supports one bound only drops the attribute).
- **A contract axis only in a derived axis.** Kimi-K3.1's DFlash draft MLP op passed validate (1.16-1.53x at eight
  row counts) and served no call: every rank logged one `result=fallback reason=out_of_contract` and no `served`.
  The contract's `inter_size` appeared in no input's shape, only in the derived `gate_up_rows = 2 * inter_size`;
  the dispatcher does not solve a derived axis back, and the route passed no `out`, so the call formed no key.
  validate allocates its own output and never sees it. Write every axis an input's shape can give, or have the
  route pass `out`, and check the served lines (step 10) before an A/B: the DFlash op's first arm counted for
  nothing.
- **A wait-free fold that was right and slower.** Kimi-K3's split-K GEMMs had their polling fold swapped for the
  last finisher's, with a launch tag (12-06): right under every stress (1-64 CUs, the latest arrival rotated, stale
  tags, preemption), and 2-26% slower, up to 73% for a 16-way split (n1280), most for reducer kernels with many
  slices (n8448, 7 slices, 10-26%); 83 of 141 workloads fell under 1.05 and two files lost every workload. The
  polling fold ran its reduction beside producers still storing, or spread it over the slices (the book's E41:
  7-10%); the last finisher folds the others serially after its own main loop, on the critical path's tail. Pick
  the tile shape and the split anew with the fold, not the synchronization alone, and time the new fold before it
  replaces a waiting one.
- **One IR dump for two kernels.** `FLYDSL_DUMP_IR=1` names its files by the kernel's name, and builds of one
  source share it (`gemm_0`): dumping two variants in one process left the last one only (round 26). Dump each
  variant in a process of its own before reading counts off the ISA.
- **A faster front that lost the op.** Kimi-K3's SGLang MoE front at 64 rows ran 6.6 us faster split along K, but
  the split moved the shared experts' 11 MB down projection out of the router launch, where it ran beside the
  routing and cost nothing, into a launch of its own, bound by its bytes: +2.6-4.8 us, and the op lost on every clock
  (round 24, 12-06). At 128 rows the same front won (36.4 -> 24.4 us; the op 302.9 -> 293.4 cold). Price what a
  change moves out of its hiding place, and time the whole op, not the kernel you rewrote.
- **validate's first file reads low.** An unchanged copy of Kimi-K3's SGLang MoE op, timed as a candidate against
  itself, read 0.997 when it was the run's first file and 1.010 when it was second (round 24, 12-06): the first
  file's first trial runs about 9 us slow. The round's candidate read 1.040-1.041 first and 1.053-1.056 after a
  warm-up file, on either side of the 1.05 entry threshold. A new file counts as over 1.05 only when both readings are:
  measured alone (first in its run) and measured after a warm-up file (a copy of a costlier committed file of the op,
  saved as a new file: validate times only files new or changed against `--base`, so a committed file left as it is
  is not run, and both readings are the "alone" one; [tools.md](tools.md), validate); report both for a
  ratio of 1.03-1.07, and the self-copy's ratio as the ruler's offset. A repro (12-06) found the first file's first
  trial 3-4% slow on one side, the candidate's or the incumbent's (30 us and 300 us ops alike: a fraction, not a
  fixed time), so that file's ratio moves 1-1.6% either way; and the 300 us MoE op's self-copy read 0.989-1.009 in
  any position: on it the ruler cannot tell 1% apart. For a provider op under `--base` the opponent is the
  framework's baseline, not the incumbent: a self-copy reads its own speedup. Compare its microseconds with the
  ones CI stored, not its speedup: the baseline itself drifts, and a self-copy's speedup moved 0.97-1.09 while its
  microseconds stayed within -1.3 / +0.9% (round 27; round 26: within +0.9 / -1.7%). No first-file penalty showed
  at 20-40 us (rounds 26, 27: under 0.5%).
  validate times its files most expensive first (workloads x input bytes), not in the order they are given:
  "alone" is the file in a run of its own, and "after a warm-up" needs a warm-up file that costs more, copied as a
  new file (round 27 used another committed file of the op with twice the workloads).
- **A bench that bypassed the builder.** A FlyDSL kernel timed by importing its `kernel.py` as a plain package ran
  30-55 ms a call: without an explicit compiled function, FlyDSL 0.5 traces the whole kernel again in Python on
  every call. AKLR's builder installs a cache for schemas it loads, so served ops trace once. Load a candidate
  through the builder (`opcheck`, validate, or the builder's own loader), the path serving takes, in every
  single-card bench; a graph replay hides the cost, an eager call pays it.
- **A launch worth keeping.** Kimi-K3's SGLang MoE at 128 rows spends 4.6 us on `_build_jobs`, which writes the
  grouped GEMMs a compact job table in expert order. Nine ways of doing without it (round 25: atomics into
  per-expert slots, job = expert number, a lookup at each workgroup's start) all cost more than the launch, and the
  best was 1% slower than with it. Before removing a launch, price what it hands the next stages (order, density),
  not only its own time.
- **Per-kernel times differ between arms.** One file put in two arms of one comparison read 3-5 us apart per kernel
  (round 25). Compare per-kernel splits only within an arm or against a self-copy arm; for a margin of 1% or less,
  run one validate over [a self-copy, A, B].
- **A core dump in the checkout.** A GPU fault under a lock left a 17 GB core in the tree twice (round 25), and a
  scratch tree's `git add -A` once packed three of them (53 GB on NFS, 12-03). Start every GPU task with
  `ulimit -c 0` and `HSA_COREDUMP_PATTERN=/dev/null`, and look before `git add -A`.
