---
name: fuse-kernel
description: A method for deciding where a model's decode step should run as fused plugin-level ops (a route of the SGLang or vLLM plugin that replaces a stretch of a framework function with one AKLR op) - check that the trace is a picture of serving, cut the step into segments between collectives, see who runs each one, price a fused op by its three sources of return, pick the technique, and check the result in serving. Use when deciding what to fuse on a model AKLR serves, when a decode step is bound by kernel launches (small batches), or when asked to "fuse" kernels.
---

# Fusing kernels

A decode layer of most models AKLR serves is two **segments**, the kernels one rank launches between two
cross-GPU collectives (an attention segment and a MoE segment), and two **seams**, each a collective with the
kernels on both sides of it (TP1 has one segment a layer; Kimi-K3's DCP exchange adds a third collective to its
MLA layers). A framework runs a segment as 8-25 kernels and a seam as 3-5; a plugin-level op (a route of the
SGLang or vLLM plugin that replaces a stretch of a framework function with one AKLR op) runs a segment as the 3-8
its dependent heavy stages need, and the NVIDIA paths of both frameworks run a seam as one or two. Fusing is
choosing those stretches, on any model, by the same look: who runs each one today, what the reference design
fuses there, what a fused op would leave, and what that is worth where serving pays. It is not one kernel design.

## How to look at a model

Eight questions; most have a tool, the rest a reference, and the procedure below runs them.

1. **Is the trace a picture of serving?** A graph replay hands the step to the GPU and gets out of the way. A
   trace in which the host paces the step (one rank's GPU has no kernel running, the others wait for it inside
   their collectives) is either a tracer that changed what it measures or a step no kernel's speed can help:
   a run without the tracer tells which (`pace`).
2. **What are the step's segments and seams, and what share does each take?** Cut the step at the collectives
   and group the segments by kind (`segments`: the ledger); then look at what sits on both sides of each
   collective (`seams`).
3. **Who runs each one today?** An AKLR plugin op; framework kernels an op knows as its baseline (the op
   exists and is not serving: a coverage problem, not a fusion); kernels nobody knows; an upstream whole-layer
   kernel (`segments --served`, `served`, [coverage.md](references/coverage.md)); and what the image ships for the
   model that the recipe never enters, which no trace shows (`upstream`: the model package's flag-gated fused paths
   and what refuses them).
4. **What does the NVIDIA path of the same model fuse there?** It is the reference design: its fusions with no
   AMD counterpart are the candidate list, and its way of doing each one says how
   ([reference_paths.md](references/reference_paths.md)).
5. **What would a fused op leave of it?** Each kernel is heavy, whole, each or once by what it needs of the one
   before; light kernels ride with heavy ones, and a segment cannot go below its chain of dependent heavy stages
   without waits (`segments`: kernels -> fused; [method.md](references/method.md), Tiers). A seam's collective
   rides between its producer's epilogue and its consumer's prologue.
6. **What is it worth?** Three sources: the launches removed (1.6 us each in a replay), the riding kernels' own work,
   and each heavy kernel's distance from its floors (a floor is the bytes it must read over 6.2 TB/s, what a pure-DMA
   read reaches on MI355X, and at least 1.6 us, with a fold, a chain of stages in one launch and a write to the other
   ranks added; `gaps` prices it so, and `price` a whole step's lines against it, against 90% of it (a sprint) and
   80% (realistic), and the host's time a step against the graph nodes each line's fusion removes; the other floors
   are in [ledger.md](references/ledger.md), Three sources). The third is in no launch count and is often the
   largest, as far as a built kernel gets toward the floor (`stretch`; step 6). A small kernel's floor is not its
   bytes: a launch it keeps costs the launch and a load it waits for (`price`'s realistic floor takes 2.6 us a
   launch). MiniMax-M3.1-Flash's decode indexer at 1 request, a scorer and its top-16 at 4.4 and 3.9 us a call,
   priced at 7.0% of the step by its bytes; the two in one launch, right to the bit, could not go under about 3.5 us
   (a launch, two loads one after the other, the ranking): 4.0% at most, under the 5% a forge needs. What a forge
   will take is priced from a precedent, the ratio a kernel of the same family took on the same image (that day's
   if any), times the room to the floor, and said as a share of that room: the indexer forged as two ops, each
   keeping its launch (5.2 us of floor against 8.2), at the sparse decode's 1.665x read 1.3-1.5x, 1.6-2.3% at one
   request, six to nine tenths of its 2.5% room, opened with a stop at its third hour below 1.3x an op.
7. **Which function owns the stretch, and which technique does its shape call for?** One route replaces one
   binding; a seam is two routes whose ops agree on what crosses it. Fourteen shapes, each with where it is taught
   and a kernel that does it where one exists ([locate.md](references/locate.md),
   [techniques.md](references/techniques.md)).
8. **Does it hold where serving pays?** Right, fewer launches, faster on validate's clock and in a back-to-back
   replay, then in serving against the same build with the op switched off (`opcheck`, `diff`).

What the look has found ([references/ledger.md](references/ledger.md), [references/models/](references/models/)):

- A whole-layer kernel first, where a model has one or can get one. At the 1-8 rows it serves, AKLR's monokernel
  took GLM-5.2 FP8 to 4.00, 4.47 and 7.74 ms a token at 1, 2 and 8 requests, against 7.12, 9.59 and 10.74 for
  the routes and 5.69, 6.49 and 9.22 for the routes with `block_fp8_linear`; past its rows the routes serve. One
  can be carried in without a rewrite ([whole_layer.md](references/whole_layer.md)): Kimi-K3's layer from o_proj
  on and its KDA layers' front (sgl-amd-mono's launches as AKLR ops: the post-attention one over the TP group, the
  KDA front one rank's own; 1-8 rows, under the daily
  TP8 + DCP8 recipe that the upstream spec refuses) took 17.76 to 15.58 ms a token at one request (-12.3%) and
  nothing at 2-48, since 8 rows is one request's draft block. Its bench (random routing, against SGLang without
  AKLR's routes) read 1.85x at 8 rows and its first arms, in the image's own AITER, 14.6% and 23.3%: price a
  launch against the served stretch, the served routing and the recipe's container, at the daily concurrencies.
- Plugin-level ops for the rows a whole-layer kernel does not serve and the models without one. On 2026-12-01 no op
  covered the attention segment on any model line (9-16 launches where 6-8 would do, 25-59% of the step; by
  2026-12-04 Kimi-K3.1's vLLM stack covered it: read the stack being served), and where an AKLR op served the MoE
  segment it was within 0-3 launches of its depth (4-7 where 3-5 would do; expert stages at the bandwidth floor at
  few rows). What returned most was a heavy kernel rewritten where serving runs it (ledger.md, Three sources: +0.2%
  to -20% median ITL; a MoE timed on served routing, sparse decodes that read each shared key once). The launch count
  alone under-priced the ops that rewrote a heavy kernel by 1.4-5x where both were priced (ledger.md, Reading it).
  Merging the launches inside an AKLR kernel returned 0.1-0.5 us a call at 1-2 rows and lost from 4, unless the fold
  read tens of MB back (step 5). What did not pay is in [pitfalls.md](references/pitfalls.md).
- The NVIDIA paths of both frameworks, read for six model lines, fuse the seam first (the producer's epilogue
  publishes, the consumer's prologue sums and goes on with the residual, the norm, the quantizer; the MoE's finalize
  rides in), as chains of small kernels joined by dependent launches, which AMD does not have: the same stretch is
  one kernel here. AKLR's seams are inside whole-layer kernels and ops with `ranks` in their contract; the
  route-level one, `kimi_k3_latent_moe_tail` on vLLM, gains at 6-14 rows only ([ledger.md](references/ledger.md), The seams). On
  SGLang the seam is already one aiter kernel on GLM (all-reduce + residual + norm; two from 16 rows on FP8), most of
  whose time is the cross-GPU exchange and stays.

## Required context

- A GPU of the serving kind and the framework's image (steps 2, 8): no weights are needed for them. The tools
  are `harness/scripts/fuse_kernel` and `harness/scripts/op_census` beside it. From nothing to a ranked list: on the
  node, `gpu_task.sh box ... --recipe R` (a container on the job's cards, the recipe's serving AITER),
  `gpu_task.sh weights`, `gpu_task.sh run ... -- bash $T/harness/scripts/fuse_kernel/serve_trace.sh` (the daily
  recipe served, a trace a concurrency), `census --served` in a lock; then on the CPU `survey.sh --runs
  <serve_trace's output> --census ... --tree ... --out O --catalogue ...` reads steps 1, 3's served files and 4 a concurrency into
  `O/summary.md` (the command lines: [tools.md](references/tools.md), command by command). Run them
  from the checkout's root as
  `PYTHONPATH=harness/scripts python3 -m fuse_kernel <command>` (`-h` lists the commands; `census` and `opcheck`
  need the checkout's root). Copy both to run them elsewhere.
- `gpu_task.sh`'s defaults are the Crusoe cluster's: `GPULOCK_DIR` (where gpulock keeps its locks) and `SHARED`
  (the shared directories a box mounts at the same path), as are op_census's `binds` and `--checkout`. In another
  environment set them to its own.
- A serving trace of the model at the batch sizes it is served at, with AKLR on and `AKLR_TRACE=all`
  (torch-profiler windows: `serve_trace.sh` captures them; so does any `/start_profile` window). One rank's trace for
  the segments; every rank's, of the same window, for `pace`. On an image whose torch profiler records no GPU
  activity (Kimi-K3.1's own vLLM image, 020490a; not the stack's vLLM 0.35, where `serve_trace.sh`'s windows come
  first) take a rocprofv3 trace and convert its CSV with `harness/scripts/fuse_kernel/rocprof_trace.py` (the verify's
  tokens a request and a kernel that gives the rows, from the model's page). Never wrap `vllm serve` in rocprofv3
  from its start on vLLM 0.35 (pitfalls.md: a server rocprofv3 intercepts from its start that never got ready).
- [references/tools.md](references/tools.md): every tool by step, from a bare node to a served A/B, and where each
  still stops.
- [references/ledger.md](references/ledger.md): how to read a ledger, the ledger of every model line, what built
  ops returned against what the trace priced, the floors of the heavy kernels.
- [references/reference_paths.md](references/reference_paths.md): what the NVIDIA paths fuse on each model, what
  carries over to AMD and in which form, the gaps by model.
- [references/method.md](references/method.md): what a launch, a hand-off and a prologue cost on each clock, the
  tiers of fusion, pricing.
- [references/techniques.md](references/techniques.md) and the knowledge base (`aklr:kernel-optimization-book`, under
  harness/skills/kernel-optimization-book) for the kernel.
- [references/pitfalls.md](references/pitfalls.md): what has gone wrong.
- [references/models/](references/models/): one page per model line that has been through this procedure
  (segments, what is already fused, what AKLR serves, ranked candidates) and its kernel catalogue.
- For a new op: the op and plugin tutorials under `docs/`, and `aklr:open-pr`.

## Rules a campaign keeps

Lessons of a 72-hour campaign on DeepSeek-V4.1-Flash and of MiniMax-M3.1-Flash's daily row, which the procedure
below holds to on every model:

- **Tests take under a tenth of the time** (the user's rule, 12-13). An op goes on once validate passes (the
  contract's SNR and accuracy bounds): no e2e pair, GSM8K or NIAH, stress, repeat or diagnostic arm of its own.
  E2e and accuracy run at milestones: every op that has passed so far in one tree, one AKLR off/on pair at the daily
  levels, one pass, and one accuracy point. Stress and the bitwise checks run once, before a PR is pushed. Keep the
  ledger in the campaign's evaluation table: each hour, the test card-hours over the card-hours the campaign holds,
  and the session time tests took over the session's. A test that would take either past 10% waits for the next
  milestone. Machines go to the kernels first: one forge a card, several lines at once. MiniMax-M3.1-Flash's first
  12.7 hours ran an on/off pair, accuracy and stress after each op: tests took 98 of the 128 card-hours that ran (32%
  of those held), kernels 22. Under the rule its tests went to none from the next hour to its first milestone, three
  forges ran at once and then four, and the sparse decode forge went from 14 candidates past validate to 54 in under
  four hours (1.229x, then 1.665x).
- **A PR asks for Copilot's review once** (the user's rule, 12-13). Its findings are fixed and pushed, and no
  review is asked for again on the fixes: each new round finds something of the same kind. A later thread that
  argues from an extreme value the op never takes is answered in a line and resolved, with no change to the code.
- **FlyDSL first** (the user's rule, 12-13). The start a forge times, a hand-written skeleton and every candidate
  are FlyDSL; a kernel carried from the framework in another language is the baseline to beat, read for its
  structure. Another backend needs its reason in the brief and the progress: the FlyDSL feature the kernel needs
  and FlyDSL lacks, named. `forge_task prepare` refuses a Triton or Gluon run without `--why-not-flydsl` (the
  launcher's `FORGE_WHY_NOT_FLYDSL`) and writes the reason into the brief. Kernels forged before the rule keep their
  language where what is left of their line does not pay a rewrite (MiniMax-M3.1's draft attention in Triton, at
  2.5% a level or less), the reason said in the PR.
- **The daily e2e's recipe is the measure.** A gain is the daily CI row's, AKLR on against off, at its levels and
  request counts: price, pick and pair on that recipe. A lane's or a launch script's recipe traces a model; it does
  not decide what a change is worth (a model the daily e2e lacks gets its daily recipe first, then its price).
  The pair runs the daily recipe as it is: the daily row sets no `AKLR_MIN_SPEEDUP`, so AKLR serves an op only at
  the points validate measured at 1.05x or more, and an op under it at a served point gains the row nothing there;
  an arm with a setting the recipe lacks (the speedup floor at 0) is a diagnosis, not a gain. A PR gains where one
  level is past 2% against the off arm in throughput, a step's time or the TTFT, in every pass of the pair (the
  user's rule, 12-13: one level, not an average over the levels); `pair_report` says which (`## PR gate`).
  AKLR off against on is the row's gain, not one PR's: the on arm also serves main's routes for the model, which
  move the row on their own (MiniMax-M3.1-Flash's main, AKLR off against on: +2.9% decode rate at 1 request,
  -4.2% at 2). A PR's own share is read at a milestone: main's own off/on pair divided out is an estimate, and an
  arm with only its ops off (`--off "aklr=1 ... AKLR_DISABLE=<its ops>"`), at the level its ops weigh most, is run
  only where the test budget has room.
- **A gain is judged on verified drafts.** A speculative recipe's synthetic acceptance lands a wave's prefills
  together and moves throughput on its own (+11.7% synthetic against +2% verified for one change): every arm that
  judges a gain or accuracy has a verified version (`pair.sh` runs both by default), and accuracy runs without it.
- **Right is against the framework's own code.** validate checks a kernel against the reference alone, and a
  reference written beside the kernel shares its reading of serving's path: MiniMax-M3.1-Flash's MoE route passed
  validate at six row counts and served an acceptance length of 2.92 against 4.21 off. Neither validate nor the
  reference could say whether that was a misread path or noise; the next pair read 3.96 against 3.25 (the arms' own
  spread), and on serving's inputs the op agreed with vLLM's path at 46-50 dB. The accuracy gate is the
  candidate against the framework's own call by the contract's bounds (scaffold's baseline, `framework_call = True`,
  which opcheck and forge check) and its accuracy on serving's own inputs (`opcheck --inputs`); then the acceptance
  length on real prompts, a fixed seed a request, two runs an arm (`pair.sh`): one arm's two runs have read 20-30%
  apart, in opposite directions, and a move within an arm's own spread, or under 1.5% (a server started again moves
  it 1-2%), gates nothing.
- **A short level is read with its decode step.** The daily 8k1k row's c8 is 100 requests in about 60 s, so one
  first-token spike moves its throughput 6-7%: MiniMax-M3.1-Flash's c8 read -6.7% with AKLR on where its time per
  output token (3.8 ms) and its p90 first-token time were the off arm's, one request's p99 first token 1.3 s against
  5.3 s. Report each level's throughput with its TPOT beside it, and take c1-c8's final numbers from two runs that
  agree.
- **Nothing beside a timed arm.** A full-power filler on a node's other cards moved validate's time of one kernel
  from 331 to 350 us; time a pair or a forge round with those cards idle or holding no load.
- **A structural change is written by hand, then forged.** From a library kernel as it is, forge tunes what the kernel
  already does: 1.03-1.07x on three lines whose kernels stood 2-5x from their floors, over ten rounds whose briefs
  named the change first (a quantizer folded into a GEMM's loads, a request's KV read once for its verify rows, a
  stage's work rebalanced). Where the loss is structural (step 5, `stages`' findings), write the smallest correct
  skeleton of the new data flow, slow is fine, and forge that; a change a launch count states is held as the task's
  correctness (`FORGE_MAX_LAUNCHES`). `fuse_kernel triage --report <stages' report> [--forge-run <a forge run>]` tells
  each loss structure, tune or side branch, and whether a skeleton comes first (its criteria and their sources in its
  triage.json); for a single op, `triage --launches <its launches' times a case> --call-us <the call's>` reads the
  boundary between its own launches, structure where it is over a launch's cost, a later launch's weights can be
  loaded before the wait (the bytes the fold moves) and what is left once a boundary inside one launch and the
  residency the fold's registers take are paid is past the noise. A structure item has a ceiling before it has a
  skeleton: a fold that hides the next GEMM under a wait (an all-reduce's) gains at most that GEMM's time, read from
  the trace with its bandwidth and the wait's idle bandwidth (MiniMax-M3.1's post-MoE all-reduce + norm + MXFP8
  into the next layer's qkv GEMM: the GEMM 5.6 / 10.6 us at 8 / 128 rows, 3.3% / 3.1% of a step all hidden, about
  half that real, under the 3% a structure item is opened for); a read or a decode shared across rows gains at
  most the start's time for it, measured by taking it out of the start, times the share (pitfalls.md); a prefetch
  gains at most the served time less the warm time, not the cold less the warm (that qkv GEMM replayed cold, after
  its weights were read once, and warm: 6.1 / 5.1 / 4.7 us at 8 rows, 13.4 / 11.2 / 10.1 at 128; served, 5.6 and
  10.6, already half warm: 0.5-0.9 us a layer left, about 0.5% of a step). Under the bar, the item is not opened. `fuse_kernel skeleton new` starts one from the starting kernel
  for a triage item, `skeleton check` says ready or not against the start's stages (time, accuracy, launches; a stress
  at the largest rows where SKELETON.md lists a hand-off between workgroups), and `skeleton handoff` writes the
  forge's `before_loop.sh` and prints its settings and launcher command; it runs nothing. A forge is started for the
  hours it is to search: `launcher.sh ... start --search-hours H` gives the loop H hours and asks the job for H h + 50
  min (prepare before the loop, finalize after it), and its checkpoint is judged after LOOP_ENDED, by the best. An
  `--end` at the checkpoint's time is the run's end, not the search's: Kimi-K3.1's two forges so started searched 76
  minutes, 3 rounds, of the 3 hours meant. The loop runs on stack.json's AITER whatever the framework or the recipe
  (`FORGE_AITER=stack`, the default; `image`, the image's own, only when asked): the forge's `stack_aiter.sh` installs
  it as main's `install_aklr.sh` does for stack (the image's amd-aiter uninstalled first, since pip keeps an installed
  one of the same version, as vLLM 0.35's 0.1.30.post2 is; stack.json's commit from git with
  `AITER_USE_SYSTEM_TRITON=1`; its modules built under the cache's `aiter-jit`) and checks it: Triton's version as
  before, the installed copy's `direct_url.json` commit stack.json's, `import aiter` that copy; the progress line
  `1a STACK_OK` says the commit, FlyDSL's and Triton's versions, and a check that fails stops the start.

## Procedure

0. **Put the model in the daily e2e first.** Every "how much faster" is the daily 8k1k row's AKLR-on against its
   AKLR-off, so a model with no row under `benchmarks/perf/e2e_perf/recipes/` gets one before anything is measured:
   `python3 -m fuse_kernel daily-recipe --inferencex <InferenceX's inferencex-e2e at e2e.yaml's client> --lane
   <the model's lane> --family <F> --out <recipe>` takes the lane's serving as the rows already there took theirs
   (its arm without KV offload, one server at admission 2x the highest daily concurrency, prefix caching off, the
   draft at its golden acceptance length, stack.json's framework image) and names each source and each deviation in
   the recipe's notes; add the e2e.yaml block it prints and a plan test, then measure the row with e2e_perf's own
   plan and sweep on a node before the PR ([tools.md](references/tools.md#a-model-new-to-the-daily-e2e)).
1. **See that the trace is a picture of serving.** `python3 -m fuse_kernel pace <one trace per rank, same window>`:
   per rank, the share of the step with a kernel at work, inside collectives, and with no kernel running; the host's
   time inside the graph launch; across ranks, who arrives last at the collectives. `pace` calls a rank host-paced
   when its GPU idles for a fifth of the step, or when it waits in collectives for 30% of the step at 30 us or more
   a collective. A long graph launch alone does not: on ROCm the host's time inside hipGraphLaunch grows with the
   graph's kernels (3-5 us each on MI355X) and the call returns while the replay runs, so with `--step-ms` (the
   served step; survey.sh passes it) a step whose GPU idles under 5% and whose served step is within 10% of the
   trace's is GPU-paced however long the launch. `pace` also prints the host floor (the host's milliseconds a step:
   no change on the GPU takes the step below it unless the host's work shrinks too) and the heaviest waits with no
   kernel running (over 5 us each, by the kernels on both sides: inside a replay, the joins of two streams).
   Whatever it says, take the served step
   from a run of the same recipe without profiler windows and compare it with the trace's
   ([ledger.md](references/ledger.md), First): step 6 prices against it. SGLang: the client's median ITL of a run
   without windows is the verify step (one chunk a verify cycle), not a step worked out from the decode lines'
   throughput, which counts prefill (40.8 against 30.2 ms at 8 requests); vLLM: the client's median ITL, which holds
   over windows, times acceptance length over the stream interval (75.6 x 3.36 / 10 = 25.4 ms for Kimi-K3 at 8
   requests, its recipe streaming 10 tokens a chunk: `--stream-interval 10`); with one token a chunk (no
   `--stream-interval`, or 1) the median ITL is the step itself (DeepSeek-V4.1 at one request: 5.42 ms = TPOT 1.34 x
   acceptance 4.06). `survey.sh` reads the interval from the recipe's command. The trace's step is the first line
   of `segments` ("ms a step without the tracer"). If the step without windows is much shorter (on Kimi-K3's vLLM image the profiled step was 1.0-1.5x the
   served one under the CI pod's memory cap, more on a bare node: [ledger.md](references/ledger.md), First, has the numbers), the tracer paced the trace: use it for kernels, order and each
   kernel's time only. If it is as long, the host's wait is real: remove it before pricing any kernel. Then read each
   profiler window's step time on its own: windows of one run agree within a few percent. A window far from the
   others holds a bad record: drop it before ranking ([pitfalls.md](references/pitfalls.md), One bad record in a
   profiler window). Trace the build you will compare against, not an earlier one, and check that the trace shows the
   streams the served graph uses (one rocprofv3 trace of Kimi-K3.1's vLLM image put every graph node on one queue;
   the next build's showed the shared experts beside the routed ones).
2. **Count AKLR's own launches.** In the framework image, from the checkout's root: `python3 -m fuse_kernel census
   --served <the trace arm's server.log> --out census.jsonl` takes the scenarios that log names (a served scenario
   with no file runs its contract's closest file in its place); `--under aklr/plugins/<...>` narrows it by hand
   (provider ops and multi-rank ops left out read as other, 31-50% of Kimi-K3's vLLM step). Kimi-K3 SGLang at its daily recipe: 141 files, 3.5 minutes on one GPU. It runs every committed kernel at a few of its served workloads and its baseline under validate's tracer,
   and records the kernels one call launches (an op's directory: `grep -rlw <contract name without @version> aklr/plugins
   --include=*.py`, as ids are often built from parts; an op over several ranks is skipped: `skipped: 8 ranks`, count its launches from the
   trace). It is what tells `segments` whose kernel is whose; a kernel with more than one launch (AKLR's multi-launch
   kernels take 2-10 a call) is a candidate of the kind inside an AKLR op (its launches are folds and stages: merging
   them moves a hand-off into the kernel that costs what the launch did, and returns more only where the fold moves
   real bytes (step 5); [method.md](references/method.md), What a hand-off costs, What a stage boundary costs). It
   skips without an error what it cannot run. A log with no `[aklr op]` line gives an empty census: census then
   says why (`fuse_kernel served LOG` too): the routes and their fallback reasons, and, in the serving image, whether
   its AITER has the `aiter.plugin` entry point AKLR's provider ops attach through (an image's own AITER may not; a
   recipe with `"aiter": "stack"` installs one that does, and changes the baseline with it). It needs a git checkout, the served image's FlyDSL (a kernel that needs
   a newer one is skipped), and the measured files the server uses laid over the checkout (census reads the working
   tree's files, not `AKLR_MEASURED_DIR`; without them an op's unmeasured workloads read `no served workload`, except
   an op the `--served` log names `not_measured`, which census times at its listed workloads). Run it, and step 8, on one GPU between serving arms, not during one: an arm holds all eight
   GPUs from its start, through the minutes it loads.
3. **Rule out what is not fusion.** `python3 -m fuse_kernel served <server log>` lists which routes and which points
   of which ops AKLR answered, and why not; with `--tree <the served checkout>` it names the file behind each point
   by its kernel hash (a served line's label names the first scenario that built the same kernel, not the file),
   and every file listing the point with its stored speedup and the axes it was measured at. A served point stored
   under 1.15x is named (`(!) under 1.15x`), a file already in main as much as a new one: the contract draws its
   inputs alike for every point and serving does not (MiniMax-M3.1-Flash's fused_moe at 16 rows: 1.05x on uniform
   routes, about 50 experts of 128 read, where serving reads 29 a layer). Check it on serving's inputs (`opcheck
   --schema <its file> --inputs <a capture>` names a listed kernel slower than the baseline there) before its rows
   count as covered. A point logs once a process, whatever step ran it: one that only eager
   mixed steps run reads as served (Kimi-K3 vLLM's `kimi_k3_kda_decode_spec`: no decode step calls it), and one that a
   setup route warms at the server's start reads as served whether a decode step runs it or not (MiniMax-M3.1's glue
   setup warms every width); look for the op's kernel in a decode step of the trace (`serve_trace --profile 1`), one
   level a kind of width (one AKLR's op adds, one the framework keeps): the op's kernel names there, and none of the
   framework's kernels it replaces (`m31_decode_glue_s*` for the glue). It reads the lines of a server run with `AKLR_TRACE=all`, which a daily
   arm does not set: serve one check arm with it. The route lines of a run without it (`kda_pre does not take
   float8`) already say why a route declined. A segment made of framework kernels that an op knows as its baseline is
   a coverage gap (`not_measured`, logged with `scenario=-`: committed files CI has not measured, which serve
   nothing; `no_workload`, `out_of_contract`, a framework version the route does not list, a route that takes
   plain decode on a model served with verify steps, a call that never reaches the hooked function: Kimi-K3 SGLang's
   [f_a|b] runs through `tiny_gemm`, and its AKLR kernel logs no point): close it first, and see that the ops on the
   path are served by their fastest committed kernel ([coverage.md](references/coverage.md): `opcheck --also all`,
   `listing`, `relist`). A fused kernel is compared with what serves today. Before bringing a route to a model (a new
   framework version, a new row count), check the census against the trace, and do not bring it where its kernel
   takes more launches than the chain it replaces (Kimi-K3's latent MoE kernel takes 7 launches at 10 rows where the
   traced chain takes 6: the route alone gained nothing there). Grep the server log for `contract=<op>` too, not only
   the per-row summary: a call that misses the contract before its point is formed logs `point=-
   reason=out_of_contract` with no row count, and a summary by rows never shows it. What made served calls miss on
   2026-12-01 to 12-04, each with its op's bench passing: the framework hands the KV pool viewed as fp8 where the
   contract says uint8; the served page size (256, 128) is not the one the schema was built at (64); the served top-k
   width is 2051 and 2055 (2048 plus the uncompressed tail plus the draft's positions), not 2048; a model's KV pool
   is 2.18 GB where the contract caps a pool at 2 GB. Read the shapes, strides, dtypes and sizes of the served call
   (from the code, or one served run with the route and no kernel) before building the schema.
4. **See the segments.** `python3 -m fuse_kernel segments <rank trace>... --census <launch census> [--catalogue
   <model>.catalogue.json] [--served <AKLR lines>] [--stage S] [--bs LO-HI]`: the ledger by kind of segment, then the
   largest segments with who runs each ([ledger.md](references/ledger.md), Reading a ledger). A model with no
   `<model>.catalogue.json` under references/models/ has none yet (of those there, the Kimi ones carry `floors`; the
   others give `gaps` kinds and shares only): draft one with `fuse_kernel catalogue` (survey.sh drafts it), run without `--catalogue` (kinds guessed from names: an upper
   bound) and again after step 5; one that misses the image's kernels (`segments` says how much of the step it names
   nothing in) is copied and extended before it is used: `python3 -m fuse_kernel catalogue <trace> --census
   <census> [--base <the old catalogue>] --out <file>` drafts the kinds of every family (inferred, with who
   launches it) and a `floors_todo` table of the heaviest families to fill from the kernels' sources. A model served with speculative decoding has verify steps
   (`--stage`) of several rows per request, and the batch-size buckets count requests. `python3 -m fuse_kernel seams
   <rank trace>...` lists what sits on both sides of each collective, with each kernel's time; `chains` on the same
   trace lists each chain's kernels and what merging saves by tier. `python3 -m fuse_kernel gaps <rank trace>...
   --rows <rows a step> --catalogue <model>.catalogue.json --census <launch census> [--served <AKLR lines>]
   [--step-ms <step 1's>]` ranks each kernel site (a family with its neighbours) by what it returns at its floor, a
   share of the served step, and says who takes it: a provider op's site, a faster kernel for that op at the served
   rows (`--shepherd PERCENT` prints those as shepherd's manual strategy, for KernelForge); a plugin op's, a kernel
   inside that op; coverage, an op that does not serve there (step 3) (`coverage?`: a kernel beside a multi-kernel
   op's own, as often, its other stage); a new op, a contract first; `plugin?`, a kernel of a monokernel's route
   code the census cannot run (the log says whether the run served the monokernel; if it did, its route is the
   kernel to change); `framework whole-layer`, the framework's own whole-layer kernel (vLLM's dsv41_mono), named by
   no AKLR code: [whole_layer.md](references/whole_layer.md)'s class, priced as one launch, not fused. A light site with
   a floor under 2 us is a launch's worth: a fusion takes it (step 6); torch's generic kernels are glue, nobody's op.
   Who runs a site comes from the server log (`AKLR_TRACE=all`; `--tree <the checkout the server ran>`): the files
   it served at the site's rows (a served line names a file by its kernel's hash), and an op whose points at those
   rows all fell back runs nothing there (coverage); else from the census by name. A census that misses an op the
   run served misreads its sites (`gaps` names those ops); without one, AKLR's kernels are found by their raw names
   (`gemm_n7168_k1536_tiled_0`), FlyDSL `@flyc.kernel` and HIP `__global__` names, contract names and route code
   (`--raw` shows each site's raw name). Read the served configuration from the log's `server_args`, not the
   recipe alone; run `gaps` once a level with `--bs N` (that level's requests; `N-N` too) and `--rows` to the rows
   its steps have (`gaps` says when the log traces no point at those rows: a verify padded to a graph's size) (the trace's rows can differ from the counted run's, and AKLR serves other files at other rows); the
   draft model's steps are left out by default (`--stage`). `survey.sh` runs every level and opens its summary with
   one table across them, a family under one owner (or a floor's scenario, whatever family a level gives it) by its
   mean `adj` over the levels, then an op its rows split (a kernel built per row count) summed, then the ops that
   fell back at a level with the framework's kernels in their place (price those rows first: Kimi-K3's MoE at 384
   rows, 35-38% of the step at 48 requests). A row marked "a launch's floor" is an upper bound: opcheck prices it.
   A window with a step that stalled under the profiler (a kernel of two median steps or more: an all-reduce held
   2.6 s in 33 ms steps) has those steps left out and says so; survey ranks a level from another run's clean
   capture where there is one. With two captures (`--runs A,B`, another node or day) each row carries its range,
   and a row whose range reaches a neighbour's is marked: shares moved up to 5 points of a step between two nodes,
   so a rank inside that is not a finding.
   Rank there, as the daily score counts every level (one level's table can put first what the others put fifth: Kimi-K3 vLLM's kda_core, 4.6% of
   the step at 2 requests, 0.1-0.6% at the others). A site's gap counts only its time with no other kernel
   running, and the `adj` column prices it as step 6 does: nothing within 1.3x of the floor (marked done), half within 1.5x; a site with no floor is listed
   by that time too, and one wholly beside another stream's kernel needs none. Floors come from the
   catalogue's `floors` table, written once a model from its config
   ([CATALOGUE_FORMAT.md](references/models/CATALOGUE_FORMAT.md)), and, for a served GEMM, from the kernel
   optimization book's `harness/scripts/kernel_book/roofline.py` (`--book <a checkout of main with the book> --tree <the served checkout>`;
   it says when it finds no book; its MoE and attention floors
   assume uniform routing and the schema's context length, so those come from the catalogue). A served kernel
   slower than the framework kernel it replaces at nearby rows (the log's fallback rows, a trace of the op off) is
   a regression, not a gap: withdraw its listing at those rows.
   Before any floor is written, `fuse_kernel price` (survey.sh with `--model <the checkpoint> [--hits <fuse_kernel
   hits output>] [--attention-mb MB]`) prices every level from the checkpoint itself: the bytes a step must move
   (the experts serving reads, counted from a capture, the weights that are not experts, the head, the draft's, the
   KV), read off the safetensors headers, at the measured ceiling (6.2 TB/s on MI355X) and at 80% of it; a line of
   work's room (whole layer, experts, attention, dense, collectives, light kernels) as its time with no other kernel
   running less its floor spread over that time; where the step forks onto a side stream and joins back (a MoE's
   shared expert beside its routed experts, to the add), a `fork-join <line>` row priced as one kernel doing it all:
   its wall time less its kernels' bytes at the floor (MiniMax-M3.1 on vLLM: 36% and 41% of the served step at 1 and
   2 requests, where the experts' alone time read 8% and 12%); the step held at the host's time a step; with each
   level's served pass (`--served`, which survey.sh gives), the share of the wall its decode steps take and each
   bound three ways: the decode step's gain, the steps that carry a prefill (not priced: 0) and the wall's, the decode
   step's weighted by its share (MiniMax-M3.1 on vLLM at 8K in: 0.92 of the wall at 1 request, 0.66 at 16, 0.55 at
   48; a decode-step table that counted the wall as decode steps read c16 / c48 about twice what they could give;
   where those steps are the room, `fuse_kernel mixed` on a window taken under the load, its prefills in it, gives
   their share and prices them line by line at their tokens a step: the all-reduces carrying every token's row, the
   experts and dense weights at those rows, the attention listed and not priced, the GPU's idle share of those eager
   steps, each line named for the work it opens); the levels' mean gain, and which lines to open (5% of a step at some level), do by hand (2-5%) or only note. Read it first on a new
   model: it says where the room is before a kernel is read, and whether the goal is in reach without the
   largest line. It drafts the expert stages' `floors` (OUT/floors.json) for gaps. Without a capture it prices
   uniform routing and says so; a sparse or compressed attention needs `--attention-mb` (the config says only
   what a plain cache reads). Where another open change or team already holds a kernel family, `--claimed <JSON
   {pattern on the family name: who has it}>` lists it apart and judges the lines on the room left without it; read
   the other change's own description for the framework version and configuration it covers, and claim only what
   it serves on the recipe being priced.
5. **Locate and classify**, the largest segments and seams of step 4 first. Tie each one to the code
   ([locate.md](references/locate.md): the function that launches it, what each kernel needs of the one before, what
   is fused already, what AKLR serves there, the bytes each heavy kernel moves) and write it down as the model's page
   under [references/models/](references/models/), with a kernel catalogue (kinds, and a `"segments"` table that
   names the segments' kernels); a page that exists is the starting point, to be checked against the image being
   served. A fused path in the framework's source can be off for the checkpoint served: SGLang merges Kimi-K3's KDA
   in-projection into one GEMM only when `quant_config is None`, so the fp4 checkpoint runs three; read the path from
   the trace and the served log, not from the source alone. The kinds decide the tier
   ([method.md](references/method.md), Tiers), and the tier the technique and the risk. Take the lowest tier that
   removes the launches: tier A needs nothing shared between workgroups; A+ needs one atomic counter or launch tag; B
   needs bounded waits. At the plugin level a launch pays when its kernel's work can disappear into a neighbour (the
   kernels a framework launches on their own, quantizers, norms, casts, element-wise tails, are mostly of that sort),
   and the heavy kernel a framework runs there is often not at its floor. A hand-off inside a launch costs what the
   launch did, so A+ and B return only what comes with it: a light kernel whose work and hand-off hide behind the
   next GEMM's weight stream, a neighbour taken nearer its floor, a fold whose inputs are prefetched (method.md: A
   chain of GEMMs that pays; A light kernel before a heavy GEMM; What still pays past 16 rows). Merging the folds and
   stages of a committed AKLR kernel paid only at 1-2 rows, by less than the spread between readings (four kernels):
   keep that kind for row counts no kernel serves, unless the fold moves real bytes (it reads MBs back, takes
   several launches' time, or lets a later stage load its weights before waiting for the earlier one: `triage
   --launches` reads that boundary), which is priced by its time, with no stage cost taken off (Kimi-K3 SGLang's MLA decode
   combine, 8-12 us reading 32 MB back, went into its part kernel by a build mode the kernel already had: -0.85 /
   -1.1% median ITL at 8 / 16 requests, 10.7 / 18.4 us a call, more than the combine took, for the part ran faster
   too; step 7).
6. **List the candidates, price and pick.** Two lists: the ledger's segments and seams not run by a plugin op, and the
   model's NVIDIA path ([reference_paths.md](references/reference_paths.md): each fusion it has and AMD has not). For
   each, largest share first:
   - **Price**: the launches a fused op removes and the riding kernels' time (the ledger's `worth` counts these two
     only), then each heavy kernel against its floor ([ledger.md](references/ledger.md), Three sources;
     [method.md](references/method.md), Pricing); `python3 -m fuse_kernel stretch <trace> --kernels a,b,c` (each a
     regular expression searched in the family name: write `^gemm$`, as `gemm` alone matches `hgemm_bf16` too; `*` is any one
     kernel, an unnamed one too; `...` up to four of any name, where the order varies by concurrency) with
     `--one-launch-us N` prices all three for a named run (with `--catalogue`, only the light kernels ride) and gives
     the parts the rules below price (its line at the floor is the upper end, not a price); take its shares of the
     served step (step 1's, `--step-ms`), not the trace's, and then adjust them: on Kimi-K3 vLLM, on a bare node, the profiled step
     was 1.5-1.9x the served one (ledger.md, First), and the KDA decode's `stretch` line went from 1.4-1.5% of the trace's step at 8
     and 16 requests to 2.3-2.6% of the served one before the adjustments below (it returned 1.5-1.9% median ITL).
     Before any floor, look for a built kernel of the same stretch (the search of **Already shipped?** below: sibling
     stacks' branches, `git log --all --grep`, whole-layer kernels): where one exists, its time is the price (Kimi-K3
     SGLang's KDA verify with f_b and the gated norm read 1.1-3.3% of the step from its floors, across the bar, and
     1.3-1.45% at Kimi-K3.1's built kernel of the same stretch, under it). For a stretch inside an AKLR op, read the
     kernel's own build modes in the source the server runs (the stack's tree, not a newer checkout) before pricing a
     new one: a mode it already has may do the stretch in one launch, at rows its entry does not send there (step 7).
     `stretch` cannot match a run on a side stream (the 40-row `sort_quant` and gemm1 on stream 4): read that one
     from the trace by hand.
   - **Critical path.** Price only what is on the step's critical path: a stretch whose kernels run on a side stream
     beside a longer kernel returns nothing until it is the longer one. Read in the source which stream each candidate
     runs on, and see it on step 1's trace; `segments` and `diff` add kernel times, so parallel work counts twice (on
     Kimi-K3's vLLM trace at 8 requests, a quarter of the step; the MoE segment, 35% of it, runs 30% alone).
     `segments`' alone column and `stretch` print how much of the time runs with no other kernel beside it, the most
     removing it can save: Kimi-K3.1's shared experts on vLLM read 7% alone on a trace of the build that served them
     and 100% on one that had put every node on one queue; priced at 2.5-2.9% of the step from the latter, they
     returned +0.2% ([pitfalls.md](references/pitfalls.md), A stretch off the critical path). One op over the whole
     fork, both streams and the join, is another line of work: `price`'s `fork-join` row is its room.
   - **Adjust the trace's price.** A saving priced from a trace (each kernel's traced time times its calls) tends to
     overshoot where it is light kernels' traced time and kernels near their floor: the tracer adds about 1 us a
     kernel and a kernel timed alone has no neighbour to share the GPU with (two GLM-5.2 ops near their floor: 13% of
     the step priced, 3.5% returned, about 4x). So price each removed kernel once, and add: a light kernel near the
     launch floor at about 2.9 us in a served graph, its launch included (1.6 us under-prices it: ledger.md; ops of
     launches and riding kernels returned 1.2-2.5x their launch count: ledger.md, Reading it); a light kernel that
     does real work at its time; a second heavy kernel at its launch, or, where its weights join the first's GEMM on
     the same input, at its time less its weights' read ([method.md](references/method.md), Same input, several
     GEMMs: Kimi-K3 SGLang's [f_a|b], 2 MB at 10.4 us); the largest heavy kernel at what a built or similar kernel
     doing the same work reaches where one exists (look for it in the census: Kimi-K3.1's merged in-projection GEMM
     priced Kimi-K3's; pricing Kimi-K3's KDA decode at AKLR's `kimi_k3_kda_decode_spec`, which does the recurrence
     alone, under-priced it at 8 and 16 requests), else by its distance from its floor, halved within about 1.5x of
     the floor (within 1.3x there is nothing to take: ledger.md, Three sources) and kept where the saving is bytes
     not read (a Qwen3.8 kernel 8x above its floor: 8-9% priced, 8.4-10.7% returned). A heavy kernel priced at its
     floor is the most it can return, and a compute-bound one's peak floor more so (Kimi-K3's MLA decode: floors 6 /
     10 us at 8 / 16 requests, the fastest kernel built 27 / 34). A coverage gap cannot be priced offline: run the
     rows' committed kernels with `opcheck --also all` first. Where the fused op would also serve rows the incumbent
     leaves to the framework, a gap a committed kernel can close by listing is closed first (step 3) and the fusion
     held to the bar without it; where only the new op would close it, the op is held to the bar with both, for it
     returns both (Kimi-K3 SGLang's KDA in-projection at 16 requests, 128 rows: 1.7-2.5% without the gap, 2.7-3.5%
     with; it returned 2.0%). One `--one-launch-us` cannot describe an op of two dependent stages (f_a, then f_b):
     price each stage; one kept as its own launch saves nothing, and a GEMM of under a megabyte of weights folded
     into a stage that already holds its input is a riding kernel (Kimi-K3's f_b, 393 KB, in the KDA decode, whose
     kernel computes its input; in the in-projection f_b waits on f_a and stays a stage); `stretch` still counts such
     a GEMM as a heavy kernel's launch: add its time by hand. Add the cost of any stage it takes in to
     `--one-launch-us` (a quantizer's, by its rows: [method.md](references/method.md), What a prologue costs; a norm
     folded with a K-split GEMM's sums: 3.6-6.5 us a call on Kimi-K3.1 where the sums must be bitwise repeatable,
     less with the fold's inputs prefetched: method.md, What still pays past 16 rows), and where the rules leave a
     range across the bar, the return has fallen anywhere in it: weigh it with the work (Kimi-K3 vLLM's KDA decode at
     8 requests, 1.45-2.3% (a blind agent's price on the served step, the rules below applied), returned 1.9%; its latent up-projection, against the served step: 2.3 / 2.1% at 8 / 16
     requests with its floor kept, 1.4 / 1.25% with it halved, 0.6 / 0.5% for its launches alone; served, 0.18 ms a
     decode step at 16 requests, about the last: 2 us a call against 6.1 traced, its kernel 1.2 us under the addmm it
     replaced).
   - **Scale, then the bar.** A decode-step share is the median-ITL price; scaled, it is the throughput price, to
     hold against a throughput result. Scale it by the decode steps' share of the GPU time: run `chains` with
     `--phase decode`, `prefill` and `mixed` on the same traces and weigh each phase's steps by their milliseconds (a
     draft model's steps count with decode: `--stage DRAFT`; the first line of `chains`' output gives a phase's ms a
     step; SGLang runs prefill as its own EXTEND steps). Under SGLang's overlapped speculative decoding (SPEC_V2, `--speculative-algorithm NEXTN` with the
     replay kernels) the draft's steps run inside the decode step: `--stage DRAFT` finds none, and a decode step's
     counts include the draft's calls (Qwen3.8-Flash-Next: the full-vocabulary lm_head 4 times a step, the verify
     and three draft steps). Price per decode step as it is, and tell a draft kernel by its count (the draft's
     layers run once per draft step, the target's once per step). Prefill took a fifth to a third of it on Kimi-K3 SGLang at 8 and 16 requests; a window of prefill steps
     only (Kimi-K3 SGLang at 48) prices nothing at that batch size: capture another there; a window of no prefill
     step (Kimi-K3 vLLM at 16) does not give the share: take it from the client instead, the served step over TPOT
     times the acceptance length (32.7 / (14.9 x 3.36) = 0.65). Build it when the decode-step price, so adjusted, is
     2% or more at any batch size the recipe serves (`docs/acceptance_criteria.md` takes latency or throughput).
     Price them all, not only those you were asked about: Kimi-K3's KDA decode on vLLM, priced at 1-2.3% at 8 and 16
     requests and 3-5.6% at 1 and 2, was built and returned 1.5-4.7% median ITL. Below the bar, it rides along with
     the op that owns the stretch, or is dropped.
   - **What the framework already has, read and timed first.** A technique the framework ships for the stretch (a
     quantized all-reduce, another backend) is timed against what serves before an op is opened on it, and its own
     selection table read before that: vLLM 0.35's QuickReduce on MiniMax-M3.1's TP4 all-reduce at 48 requests (384
     rows, 4.72 MB of bf16) ran INT8 at 0.65x the custom all-reduce (0.81x cast to fp16) and only INT4 past 1x, at
     18 dB; its own table turns INT8 on for bf16 at TP4 from 64 MB. Two minutes on four cards closed that line.
   - **Already shipped?** Before starting one, check: a newer framework image, a
     whole-layer kernel flag (`fuse_kernel upstream --src <the framework's package for the model, from its image>
     --served-command "<the recipe's command>"`, or `survey.sh --framework-src`: each flag a module reads and each
     refusal function's reasons; MiniMax-M3.1-Flash's vLLM 0.35 image runs each sparse layer's whole FFN, the
     attention all-reduce to the MoE all-reduce, as one launch at 1-16 rows under `--monokernel`, which the daily
     recipe is refused for its NVFP4 KV, DSpark drafts and DBO, none of which that launch reads: carry such a path in
     before pricing anything it covers, and list what it does not match, as that checkpoint's MXFP8 shared experts
     against the launch's MXFP4 slot), an upstream PR, AKLR's own open PRs on the same function (on 2026-12-01 every model
     line had open PRs on its attention segment; on 2026-12-04 six PRs on Muse's ops opened in the hour before an op
     on the same functions was built), its ops with `ranks` in their contract and `aklr/plugins/sglang/monokernels`
     on origin/main (ops that span a collective and whole-layer kernels are not routes on a segment, and a census of
     routes does not show them), and its branches (`git branch -r | grep <the function's words>`, and `git log --all
     --grep <words>` for local and test branches: one of 2026-11-20 held a 626-line FlyDSL kernel for the stretch a
     later test rebuilt); without GitHub (no `gh`), read origin/main and the model's stack branch, and the open
     PRs' heads where the remote serves them (`git ls-remote origin 'refs/pull/*/head'`, then `git fetch origin
     pull/<n>/head` for a candidate); say in the report that the PR list was not read. The same stretch fused in a
     sibling image (Kimi-K3.1's vLLM image runs the KDA decode that Kimi-K3's does in three launches as one) is the
     plainest sign, and its kernel is a time to beat. Ask who owns the model and its functions, and check the PR list
     again before opening a PR.
   - **The work, then rank.** Price the work too. A kernel inside an op is a new schema for the whole contract,
     but not a rewrite of all of it: in the op's own language (Triton, gluon, FlyDSL as it is written) only the
     stage changes and the rest is copied. Kimi-K3's SGLang latent MoE is one Triton schema of about 2,000 lines; a
     FlyDSL rewrite of the whole op lost (its expert stages ran 209 us where the Triton ones ran 182), and round 24
     replaced only the front, in Triton, 36.4 -> 21-22 us at 128 rows. Rank by what returns against the hours to a
     checked kernel and the hours the machine has left. Without a trace, aiter's tuned tables
     (`aiter/configs/model_configs/*tuned_gemm*.csv`, the model's name at either end) give the incumbent GEMM's time
     at each row count.
7. **Write the kernel** in FlyDSL, as one launch per call, following [techniques.md](references/techniques.md)
   (reading order, rules, examples). Start from the nearest working kernel in the repository, not from nothing, and
   check its waits against techniques.md, Rules: a committed kernel can fold after a timed-out wait. Check its
   baseline too: one inherited baseline cached its results by `data_ptr`, and a reused address gave it a wrong
   answer. Before choosing the launch structure, add up its critical path from measured parts: the weights' arrival
   (5.5-7 TB/s over the whole GPU; a CU alone reads 10-40 KB/us depending on the loads it keeps in flight: method.md,
   What work costs inside one launch), each hand-off between workgroups (store, acknowledgement, flag, poll:
   method.md, Hand-offs under a weight stream, 1.5-2 us), and the tail after the last hand-off. A GEMM-norm-GEMM
   chain past about 50 rows loses that sum to the framework's launches ([pitfalls.md](references/pitfalls.md), Two
   cold weight streams). The layout rules that paid on 2026-12-01 to 12-04 (coalesced weight reads, a flag per 256
   bytes, a stage everything waits for kept off the workgroups that load weights, rows that share inputs on one
   workgroup) are in techniques.md, Rules.
   - At the plugin level: first the op. `python3 -m fuse_kernel scaffold <spec.json> --source <framework source>`
     writes the package (contract, api function, the route with the target's signature copied from source, stubs for
     the rest) from a spec of the op's tensors, and prints the steps that follow. The baseline it writes is the
     framework's own call of the target on the op's tensors (`framework_call = True`: opcheck and forge check each
     candidate against it), what the spec does not give a `TODO(baseline)` raised until filled; the author writes
     the reference's arithmetic, those TODOs and the predicate for the calls the op does not take. The baseline takes
     at each row count the path the framework takes there: a framework that switches path by width runs another
     kernel at some (vLLM's MiniMax-M3.1 decode glue runs its own one-launch FlyDSL kernel at 24-192 rows,
     decode.WIDTHS, and its stepwise path elsewhere: a baseline on the stepwise path at every width stored 2.04-3.21x
     where the served path gave 1.55-1.91x). Where that path's entry is the very point AKLR's route takes, the
     baseline calls what lies under it (`_setup_flydsl`, not `DecodeGlue.setup`), or the op is timed against itself. Where AKLR has no contract for a site (a dense GEMM, a new MoE shape behind a route),
     `python3 -m fuse_kernel scaffold --from-trace <a trace a concurrency> --kernel <family> --source <framework source>
     --contract <name> (--model <key> --config <config.json> --tp N | --calls <fk-calls/1>)` writes the spec itself:
     the kernel's definition, launcher and opaque op found in source, the caller picked by the kernel the trace has in
     front of the site (a quantizer: its call is deferred to the op by two routes of one group), the shapes from the
     model's adapter (`fuse_kernel/adapters/<key>.py`; none: it says so) or a capture of the calls, the baseline from
     the caller's own statements, a starting kernel carried from the framework's code (about 1.0x; state it keeps
     between calls taken out, or named), and a schema a served point with a workload a served row count. Left to the
     author: the reference's arithmetic, the docs, the description; it stops and says why at a kernel no Python
     launches (a HIP kernel), one aiter routes through `aiter.plugin` (a provider's op, not a route's: `--provider` writes it) or a
     whole-layer kernel (whole_layer.md: its package flattened by `fuse_kernel carry --package ... --audit`, a
     launch's op by `scaffold --whole-layer`). A library's Triton or Gluon kernel with no plugin route (an aiter
     attention kernel) is followed with `--source-extra aiter=<its source at the served commit>`: up the library's
     callers to the framework function calling into it, the route's caller (a static method such as
     `rocm_aiter_ops.<fn>` too; scaffold names who calls it, which must run eagerly), and the library's code carried
     into the starting kernel with its repository, files, commit and licence in the head; without the source, scaffold
     names the `--source-extra` it needs. The route must keep to the rule `aklr/plugins/vllm/hook.py` states (never an
     aiter function, nor a vLLM function that only calls one, unless the op fuses vLLM's own work into the same
     launch): where it breaks it, scaffold writes no route package, says so with the rule quoted, lists vLLM's own
     kernels next to the site that such an op could take in (each with its share of the site's calls, launches a
     step, time a launch and launching function), and `--provider` writes aiter's function as an op of AKLR's aiter
     provider instead, saying whether `aiter.plugin` routes it (without a route the op validates and times, and is
     served no call). Integer inputs that address others (prefix sums of rows + 1 entries, ids
     into a pool that -1 may pad, a value a row) are marked: a prefix sum's length a var axis the contract's
     constraints tie to the rows, an id list [rows, k] (viewed flat where the framework's code takes it), a
     TODO(index) in the contract in place of the distribution, listing those of `aklr/core/contract/semantics` that
     fit, and no schema until it is picked; a capture (`serve_trace --calls`) records an integer tensor's range, which
     says whether -1 pads it. The pools they address (a block table's pages too, by the ids that fit) are var axes of
     any size, drawn small in the workloads (served sizes are gigabytes a trial; a pool in the points keyed
     MiniMax-M3.1's sparse decode on one server's 97166 pages, and the next server's 102727 fell back); a scalar the framework passes from its configuration rather than the batch is served at that value in every graph-captured call (vLLM 0.35 captures attention metadata with max_seq_len = max_model_len, 1,048,576 in MiniMax-M3.1's daily recipe): the contract's range and the bench's workloads cover it and the ratio is timed there; an op whose ranks agree before a call keys the agreement on every axis its dispatcher reads (MiniMax-M3.1's indexer CP op, a range to 1<<18 and a key without max_seq_len: the agreement made eagerly at a small value was reused at capture, where the dispatcher declined out_of_contract, and milestone 2's on arm stopped at the engine's start, 12-14; its in-serving check had served eagerly, which never reaches the capture's values, so the check serves the daily recipe with its graphs); a uint8
     input of a format's bytes gets a TODO(bytes) with the distributions that take its shape; dims of equal size are
     one axis only where the source names them alike (the rest are listed to merge); an MX output pair is checked
     decoded together; a value every call passes alike is pinned in the route's condition; the baseline allocates
     the outputs the caller is handed. Once the TODOs are filled, `--schemas-only` writes the schemas alone.
     Then serve once with the route and no kernel (`serve_trace.sh ... --profile 0 --env
   AKLR_EXPORT=1 --env AKLR_EXPORT_DIR=<dir>`, as scaffold's printed steps say): `served` has to show the route called,
     and `python -m aklr export` gives the scenarios and row counts the kernel must cover (off the server, call
     `DispatcherRegistry.default().init_once()` first, or every call reads `no_schema` and nothing is exported; an
     export directory on the NFS stays empty, without an error). Rules: `docs/sglang_plugin_tutorial.md`,
     `docs/vllm_plugin_tutorial.md` (a vLLM route replaces a function looked up at run time inside an opaque custom
     op or an uncompiled model, never a traced one). AKLR installs a route on a method only where the caller's source
     holds `<method>(` as written (`forward(`); neither `scaffold` nor a test without the framework checks it, and a
     server with a route that fails it ends at start. One binding takes one route. A stretch across several functions
     or routes: look first for a hand-off the framework already has between them (SGLang's `_k3_onorm_*` stash on
     Kimi-K3, which its CUDA verify uses and its HIP verify does not); `scaffold` covers one caller's calls (a
     prologue and its target). A route that
     hands off through the framework's private attributes cannot be unit-tested (tests use public names only): its
     ops' `served` point lines and serving check it (an around route logs no dispatch line of its own). List who
     calls the target at each served row count, AKLR's own whole-layer ops included: at 5 and 10 rows Kimi-K3's
     `kimi_k3_layer_post` calls the attention module itself, past `_run_self_attn`, and a route on `_run_self_attn`
     missed those rows (it moved to `KimiK3DeltaAttention.forward`).
   - Inside an op: a new kernel for the same contract, no route and no contract change; the candidate is a
     directory with `kernel.py` (entry `run`, AKLR's kernel rules). First try
     the incumbent's own build modes at the shapes served: Kimi-K3's FlyDSL MLA decode had a `split` mode no
     entry point used, tuned for 12.5K keys a request where serving has 1.1K; running it in that mode, with a
     22-line entry, made the op 1.2-1.4x faster. Timing marks inside the kernel (techniques.md, the
     `s_memrealtime` rule) split its 28 us into start, steps and the merge. Before designing a new one, read
     the incumbent's launch boundaries: what crosses each one, how much each consumer reads of it, what each
     launch takes alone in a replay. Every one of those hand-offs moves inside the new kernel, and the last
     number is its whole budget; price the stages with method.md's list of what work costs inside one launch.
8. **Compile it with no GPU first, then check on one.** A FlyDSL kernel compiles for its architecture in the
   framework's image with no card: `python3 -m fuse_kernel compile-check --entry <a file>:<a function returning the
   launcher and the arguments it is traced with> --arch gfx950` (FLYDSL_GPU_ARCH, `flyc.compile(...,
   compile_only=True)`, the IR and ISA dumped) prints the compile's error where there is one, else the ISA's VGPRs as
   allocated, SGPRs, LDS, spills and the workgroups a CU holds: MiniMax-M3.1's c48 MoE front caught a `scf.if` on an
   i32 at its first compile and a loop unrolled at compile time (35,083 ISA lines to 5,226 as a runtime loop, 3
   workgroups a CU either way) before any card was asked for.
   **A kernel with MFMAs, its ISA read for registers in use**, no card: `python3 -m fuse_kernel mfma-hazard
   --schema <the op's schema files>` (or `--isa` on a .s, .amdgcn or code object) fails only where an MFMA's C is
   written sooner than LLVM's own rule allows. It warns where an accumulator is shifted into C under the result
   (MiniMax-M3.1's attention back half at 8 rows, wrong on a card: one case) and where a scale is written right
   after a scaled MFMA (refuted as a cause: Kimi-K3.1's layer_post does it and is right). Its hints are what LLVM
   schedules every day; read warnings and hints only to compare a build right on a card with one that is not
   (pitfalls.md: an MFMA whose registers the compiler handed on while it may still read them). The flow gates on it
   at three points: the forge's keep gate (every FlyDSL or Triton candidate, and the start), `pr-lint` and `pack-tree`
   (the schemas a branch or a milestone's tree changed). In the `gate` mode, the default (`FORGE_MFMA_MODE`,
   `--mfma-mode`), c-written alone fails: a candidate not kept, a start with no loop, a branch or a tree held, unless
   the finding is on the known exceptions (`mfma_hazard_exceptions.json` beside the tool: each with why and what to
   do before it is served; let through and said) or a reason is written down (`FORGE_MFMA_ALLOW`, `--mfma-allow`,
   kept with it); `log` says and records everything and holds nothing. The forge's record marks each candidate the
   loop kept with its verdict and c-written, for a look before validate on a card. c-written caught what validate's
   SQNR bound missed: Kimi-K3's SGLang EP8 A8W4 fused MoE (the first known exception) skips a 16-row chunk with no
   route on a branch where a VALU writes the MFMA's C 4 wait states after an 8-pass MFMA, where LLVM's own rule wants
   7 (its hazard recognizer, walking back across the branch's two predecessors with one visited set, counted only
   the long path); validate takes that branch every trial and passed at 35-38 dB against the 20 dB bound, the damage
   a few rows. The calibration: Kimi-K3.1's 1,973 ISAs from schemas right on validate read no false positive and
   that one true one; its 501 not measured, aiter's a4w4 two stages and MiniMax-M3.1's 73 read 0. The two empirical
   rules have no hardware timing behind them, and scale-written fell to Kimi-K3.1's layer_post: warnings, never
   held. A kernel the scan cannot read (no HIP driver compiles no Triton schema; a library that is a stand-in) is a
   skip, said with why, never held; the forge's gate compiles on its container's card first (MiniMax-M3.1's moe_wide
   asks for a device's tensors and builds nowhere else), the CPU's stand-ins where that fails, and pr-lint and
   pack-tree, run where there is no card, on the CPU; a multi-rank op, whose build joins a process group, is said
   "multi-rank op, not scanned" at all three. The last word on a kernel is still its bits against the
   reference, or the SQNR bound, on a card: the gate catches one hazard the bound cannot see, nothing more.
   **Then serving's calls against the op's key**, no card either: `python3 -m fuse_kernel key-check --schema <the
   op's schema files> --calls <the route's calls, every daily width: a capture's *.calls.json, else written from the
   framework's source with its graph and eager values>` prints each width SERVED or why not, names the argument the
   key turns away, and fails where a changed call (a dtype, a (1,) scale made 0-dim) is served; validate draws from
   the contract and never sees them (pitfalls.md: a call the key turns away that validate never makes).
   **Check on one GPU** (framework image, checkout root; on a shared node, `harness/scripts/fuse_kernel/gpu_task.sh`
   does the plumbing: `box` makes a container on the job's cards (`--gpu N[,M]`) and installs AKLR from the
   checkout on the recipe's serving AITER (`--recipe`), `run`
   takes that card's lock for one task with the recipe's `launch.env`, no core dumps and the tools on PYTHONPATH,
   refusing while another session waits for a card, `poll` reads it, `keep` copies what validate wrote before a
   preemption can take it; copy `harness/scripts` to a path the container mounts): `python3 -m fuse_kernel opcheck --schema <a committed
   kernel of the scenario> --kernel <dir> --rows <the rows served: requests x rows a request, or the log's point
   values>` prints, per row count, for the baseline, the
   incumbent and the candidate: whether the contract's own check passes, the kernels one call launches, and the
   microseconds per call on validate's clock and in a back-to-back graph replay. The candidate has to be right,
   launch fewer kernels, and win on both clocks at every row count it will be listed for; `--repeat N` when a margin
   is under 0.5 us, `--also <files>` to run the scenario's other committed kernels at the same rows,
   `--served-trace <a trace of the served model>` to be told when the baseline runs none of the kernels serving
   runs (GLM-5.2's o_proj: opcheck's baseline ran aiter's hgemm, serving ran its Triton GEMM),
   `--kernel DIR,DIR,...` for several variants at once (`fuse_kernel sweep --schema <file> --set 'NAME=A|B' --out
   DIR` writes them from a kernel's module-level constants: `--kernel "$(cat DIR/list)"`). On a shared
   node, build everything before a lock times anything: the candidate's kernels (FlyDSL `COMPILE_ONLY=1`, Triton
   with a CPU driver) and the baseline's JIT modules too (Kimi-K3's MoE baseline built aiter's `module_moe_asm` for
   minutes inside the first lock). Never build on a host where another session is measuring: a prewarm beside a vLLM
   arm stalled its engine four times for 60-120 s and halved its c1 throughput (12-06). Build on an idle node, or
   in your own lock's window. Then the stress
   the technique calls for (techniques.md, Stress: `opcheck --stress N` for an op's kernel through the builder;
   forge's `driver.py --stress` for a forge task, and for its pick `opcheck --stress` against the start's file too:
   bits that differ where the start's held fail it). Where a kernel at a small row count takes a few microseconds
   over its bytes, read where they go on the starting kernel before changing its structure: rocprofv3's counters
   (occupancy, the share of time its waves wait, VMEM issue) and ATT's stalls, the driver run once cold with no
   profiler first (pitfalls.md: a small row count's spare microseconds; a profiler driver never run without the
   profiler). ATT with rocprofv3 1.4.1 and the skill's decoder gives per-instruction totals only, no per-wave
   timeline: a prologue's, a K loop's and an epilogue's microseconds are not read from it. The baseline is the
   framework's own path; where AKLR already serves part of the stretch, time the
   candidate against the path as served too (Kimi-K3.1's shared MLP: 1.25-1.47x against vLLM's three kernels,
   1.08-1.28x against the path with AKLR's down projection in it). A replay alone flatters a kernel that serving runs
   beside another stream (Kimi-K3.1's shared-expert gate_up and SiTU at 40 rows took 8.0 us alone and 13.4 us in
   serving, beside the routed experts): read its time from a trace of the served build too. A replay over one set of
   weights flatters a kernel whose weights fit the MALL: `--cold` times both clocks on copies of the read-only
   weights, each call on the next copy, past the caches (hardware.json) and 8 GiB of addresses (`--cold K`: K
   copies) (Kimi-K3's 90 MB KDA in-projection: 24.1 us warm, 28.0 cold, and another tile won). validate's clock
   flushes the L2 and the MALL before each call but reads the same tensors at the same addresses: MiniMax-M3.1's
   routed experts at 128 rows read 80 us there and 125 us served (the kernels' own time in the trace), where a dense
   prefill MoE reading its whole 2 GB read the same on both; calibrate a cold clock on a served trace first. The same MoE at 128 rows on copies spread over 8 GiB of addresses still read about 80 us on validate's clock against 125 us served: that gap is not in the caches nor in the address translation. With `--cold` both columns are cold: CI's bar is validate's column of a run without it. For a kernel that streams
   its weights the cold replay and validate's clock decide, as serving reads weights cold: Kimi-K3's up-projection
   at 128 rows won cold (1.13x) and lost warm (0.94x) (round 26). When the cold replay and validate's clock disagree, a kernel has to win
   on both: validate is the bar CI measures, the cold replay what serving pays (an L2 prefetch started earlier ran
   faster cold and slower on validate, which flushes the caches before each call: round 28). Many variants fit one lock: keep their schemas
   outside the tree and pass them to `opcheck --also` (8 variants x 3 row counts in about a minute). The baseline runs in the
   shell's environment: set the recipe's `launch.env` first (a model with no recipe: the environment of the owner's
   launch script; without it Kimi-K3.1 on SGLang, `SGLANG_USE_AITER=1`, and Kimi-K3's f_b timed hipBLASLt, not
   the aiter path that serves; `gpu_task.sh run --recipe R` sets it), and on vLLM the IR op priority as the server
   sets it (`VllmConfig` runs `KernelConfig.set_platform_defaults`, `vllm/config/vllm.py`; the worker then calls
   `kernel_config.ir_op_priority.set_default()`, `vllm/v1/worker/worker_base.py`): without it a norm ran as nine
   torch kernels and opcheck read a 3.6x that serving never sees. opcheck has no switch for it: an op's baseline
   sets it where it needs it (Kimi-K3's vLLM ops do); check the baseline's kernel names against the trace
   (`opcheck --served-trace`). A contract's inputs are drawn by its own distributions, which may not be serving's: a MoE contract draws
   distinct uniform expert ids, and `validate --validators bench` times that draw, while served routing puts the
   shared expert in every row and skews the rest: aiter's MoE then reads fewer experts and gets faster, and a kernel
   tiled for even routing gets slower. Time a candidate whose speed depends on its inputs' values on inputs as served
   too against the served call: DeepSeek-V4.1's new work-list MoE kernel, 1.13x on the contract's inputs, was 0.95x on
   served routing and made 48 rows' decode step 8% slower; a committed MoE kernel listed at 48 rows from the
   contract's inputs (1.14-1.18x) made it 15% slower ([coverage.md](references/coverage.md)). A served count is measured at
   every width it stands for, never filled in between two (the daily's widths and every row the op's schema lists:
   `fuse_kernel routes --recipe --conc --schema` names each one missing, and forge_task, opcheck --inputs and a
   contract's draw take measured counts alone): MiniMax-M3.1's MoE contract drew 40 and 54 experts at 64 and 128 rows
   from a chord between 16 and 336, where serving reads 65 and 82; its kernel read 1.05-1.07x on that draw and
   0.94-1.02x on serving's routes, 80 us on validate's clock against 125 served. A forge run is timed on
   serving's inputs with `forge_task prepare --served-routes` (a MoE's routes) or `--served-maker module:function`
   (the op's own maker, kept with the op: one dict of inputs a rank for an op of several ranks); its driver times an
   op of several ranks (`ranks="tp_size"`, a whole layer's kernel) on a process a rank, the slowest rank's median
   (`harness/scripts/forge_task/README.md`).
9. **Validate and publish** as any kernel. Once it passes, read its points again on what was measured: `fuse_kernel reprice` (tools.md), every kernel the op replaces at its measured ratio; a price kept from before the forge (an estimated ratio, one of its kernels) put MiniMax-M3.1's indexer CP op at c8 under half of what it is. A gain is read against the start timed in the same run: `opcheck` prints
   each contender's ratio to the start (`--start`, the incumbent by default) beside its ratio to the baseline, and
   where the start did not build it says so and prints no ratio between candidates (MiniMax-M3.1's MoE op at 128
   rows: a change read -4.2% against another candidate, the start not built that round, and -1.4% / +2% against the
   start). A baseline that copies its result into an output the bench hands it (a required output: an allocated one
   is None in the bench's call, and a copy into it behind `is not None` never runs) is named with its line: where the
   call it stands for returns a tensor of its own, every ratio to it is high by the copy (a sweep's baseline that
   copied read MXFP8 GEMM configs at 1.14-1.70x vLLM's call, 1.006-1.127x without the copy). A baseline returns the
   framework's tensors, which the bench reads from its return, and copies into none. A forge's KEEP (its
   microseconds, its ratio to the anchor it read once at the start) only orders candidates on that card: the ratio a kernel is delivered at is read by `opcheck` against
   the framework's call on one card, in turns for a whole Williams square at least, on a machine of the daily e2e's
   kind (AKLR's e2e runs on SaFE pods: a kernel ran 3.3% slower on one than on a Slurm node, the framework's path the
   same on both, so that machine's ratio is the one the daily row sees; pitfalls.md: a forge's ratio that the
   validating machine did not give). A forge moved to another node
   reads its anchor again. Near the 1.05x a width needs to be served, the mean of those turns decides, not
   validate's one reading. A width the framework runs beside another stream's kernel (a shared expert on a side
   stream) is timed alone by both: it is served once timed beside that kernel or read in serving (MiniMax-M3.1's MoE
   op at 64 rows: 83 us on validate's card, 110 served, vLLM's 94; pitfalls.md: a width validate passed that serving
   ran beside a side stream). `opcheck --beside <module:function>` is that clock (the function, beside the model's
   package, launches the other stream's work at a row's width; `--beside-baseline-only` for a fused op that runs that
   work itself, beside a baseline without that work: the op it replaces, not the fused op's own baseline, which runs
   it in series and with the companion beside it runs it twice; opcheck names a baseline that launches the
   companion's kernels): its segment ratio to the baseline decides such a width. MiniMax-M3.1's MoE op with the shared
   expert folded in read 1.66 / 1.49 / 1.16x at 8 / 16 / 64 rows beside its own baseline, and 1.29 / 1.21 / 1.04x
   (vLLM's segment 55.6 / 67.5 / 115.4 us, the op's 43.3 / 55.8 / 110.8) beside the routed-only op's; validate's
   clock, the server's bar, read 1.02-1.04x at 64. It sets `DEBUG_HIP_GRAPH_MIN_OVERLAP=0`
   before the GPU runtime starts: unset, HIP runs a small graph's side-stream branch on the launching stream, in
   series, and the segment reads the sum of its parts (MiniMax-M3.1's MoE op at 64 rows: 102.0 us beside the shared
   GEMM against vLLM's 93.1, a segment of 0.91x where serving read 112 against 94, 0.88x, and alone 1.10x). A schema file (`forge_task publish` or `aklr:port-generated-kernels`;
   a variant of a committed kernel, from `sweep` or edited by hand, with `fuse_kernel adopt --schema <the committed
   file> --kernel <its directory> --rows <the rows it adds>`, which names and writes it as AKLR does),
   `python -m aklr export check`, `python -m aklr validate --base <ref> --validators audit,bench <schemas>` in a
   checkout that has the ref's history, where the ref is what serves the model today (origin/main, or the model's
   stack branch; on a node, a tree sent without .git, which `gpu_task.sh box` makes one commit tagged `base`: `git
   am` the branch's commits on it and pass `--base base`). A new contract needs its case in the framework's existing `tests/plugins/<framework>/cases.py`
   (`test_every_contract_has_an_op_case` fails without it); add it there, not in a new file. Without `--base` a new kernel is held to the retention threshold (0.99) and is not timed against
   the kernel that serves today; with it, to the entry threshold (1.05), read twice: the file alone and after a
   costlier warm-up file, both 1.05 or more (validate's first file reads 1-1.6% low: [pitfalls.md](references/pitfalls.md),
   validate's first file reads low). Its speedup is against the contract's
   baseline: where AKLR already serves part of the stretch it overstates what serving gains (Kimi-K3 SGLang's gated
   KDA verify: 3.2x against sglang's own path, 1.38-1.58x against what served). `--under` takes a directory: given a
   schema file it reports nothing to validate and passes. `forge_task publish` writes a vLLM plugin op's schema under
   `aiter/provider/`: move it to the op's `impls/`, and rename a file whose kernel changed to its new content hash.
   The measured file is written under `aklr_validation/schemas/`, not over the schema given: copy it back to serve it
   in a local arm (or point `AKLR_MEASURED_DIR` at it), never into a commit: only CI writes `speedup`, `accuracy` and
   `microseconds`, and audit reports a committed one as `perf_edited`. With measured files laid over the checkout,
   `audit` reports `perf_edited` for each of them; those lines are not the new kernel's. The dispatcher serves, per
   row, the file with the highest stored speedup, and an axis it does not key on (context length, `n_indices`) can
   differ between files: Kimi-K3's MLA decode incumbent was measured at 12.5K keys a request, the new file at 1,088,
   and the new file, 1.24-1.39x faster on served shapes, lost batches 5, 6, 7 and 10 to the incumbent's larger stored
   numbers. Compare the stored speedups row by row before serving, and measure at the served values of such an axis.
10. **Prove it in serving**, at a milestone with the other ops that passed validate since the last one, and stress
    before the PR is pushed (Rules: tests under a tenth of the time). The milestone's tree goes to the node or pod as
    one tarball from `fuse_kernel pack-tree --repo <checkout> --ref <the milestone's branch> --harness-ref <the
    skill's branch> --out <tree.tgz>` ([tools.md](references/tools.md)): a branch of main has none of the skill's
    tools, which the node runs from the tree (`gpu_task.sh`, `pair.sh`, `serve_trace.sh`, `route-check`), and
    pack-tree lays the skill's `harness/` over it, checks those are there and import, and writes nothing where they
    are not (MiniMax-M3.1's second milestone tree, archived from a branch of main, had none: its pod would have
    stopped at its first step); put the md5 it prints in the node's script. A pod on stack.json's AITER serves one
    tree's AKLR at a time (its one Python holds it): its jobs of different trees go one after another, as gpu_task's
    box enforces (pitfalls.md: two trees' jobs at once on a pod). Before any arm, `fuse_kernel route-check` in
    the framework's image on the tree: validate installs no route, and a route whose parameters differ from the
    function it replaces ends the server's start (a K3.1 milestone's on arm, rc 1, on a first parameter `spec`
    where vLLM's method takes `self`). Serve the model as the daily e2e does (its request count and warm-ups: `serve_trace.sh
    --profile 0 --prompts daily`, [tools.md](references/tools.md), an arm), without and with the change, same node, without
    profiler windows in the runs whose client numbers count, with `AKLR_TRACE=all` (it logs each route and point once
    a process; `served` below reads it), in a container capped at the CI pod's host memory (`gpu_task.sh box --memory
    1900g`): on a bare node, a recipe whose server registers host KV with the GPU driver (Kimi-K3's vLLM CPU offload,
    about 209 GB a rank) fills it, and the pages' migration held the first prefill for minutes with half the ranks at
    0% GPU, a stall the CI pod never sees. The first arm on a node fills the compile caches (Kimi-K3 on vLLM: 1,863
    FlyDSL kernels in 12 minutes of startup; another node stalled twice for 12 minutes mid-run) and does not count.
    Every arm then waits 1.5-3 minutes on the client's warm-up requests; an arm counts if, after its first generation
    line, its server log shows no stall (vLLM: no `Avg generation throughput: 0.0` and no `shm_broadcast` line;
    SGLang: no gap over 8 s between batch lines, decode or prefill, as a wave of 8K prompts prefills for 9-21 s with
    no decode line, and no decode line at zero throughput), and a polluted arm is rerun once. serve_trace's `c<C>
    plain: ... longest gap` checks the gaps (8 s between SGLang's batch lines, 20 s between vLLM's stats lines);
    grep vLLM's two strings yourself. A model with no recipe under `benchmarks/perf/e2e_perf/recipes/` (Kimi-K3.1-Pro has none) is served with
    the launch script its owner runs today, and measured with the daily e2e's client and concurrencies: a launch
    rebuilt from vLLM's published K3.1 preset left out the preset's AMD environment block the first time. Run the two
    arms one after the other: an arm's cleanup stops servers by process name, and a second arm in the same container
    dies with the first (a Qwen arm finished 24 of 80 requests that way). An arm with one op off: the daily harness's
    AKLR-on mode sets `AKLR_DISABLE=0` over the recipe's `launch.env` (`e2e_perf/runtime.py`), so `AKLR_DISABLE=<op>`
    there turns nothing off; pass it to the server another way (a Kimi-K3 arm "without kda_pre_fp8" ran with it):
    `serve_trace.sh --profile 0 --prompts <e2e.yaml's count> --env AKLR_DISABLE=<op>` sets it after the recipe's.
    `fuse_kernel served` on the new run, and a grep of the server log for `contract=<op>`: the route and the op's
    points read `served` at the served row counts, with no `not_measured`, `out_of_contract` or `no_workload` line for the op, and
    each row's kernel hash is the file you expect (`served --tree`) (four ops on 2026-12-01 to 12-04 passed bench and served no call: a
    dtype view, a page size, a top-k width, a pool over 2 GB; step 3).
    The served model must answer rightly, too: `stage-pod --check` and `pair.sh`'s accuracy arms run
    `accuracy.sh`'s sanity phase first (`sanity_eval.py`: a few questions any working model answers, "What is the
    capital of France?" -> Paris, through the chat template, greedy, each alone and then all at once: a wrong step
    size shows in the second), and one wrong answer fails the check (accuracy.sh exits 1 after its other evals,
    pair.sh keeps no `.done` for the arm and pair_report says it), whatever its served counts and acceptance length: a Kimi-K3.1 route taken inside a piecewise graph capture served
    noise on its short steps, answered "123 Main Street", and its check had passed on served counts and an
    acceptance length, which only compares the draft with the target. The same prompts' raw completions (each alone,
    then all at once) are said and gate only a base model's check (`SANITY_RAW=1`, `sanity_eval.py --raw`): a chat model continues a bare prompt
    with noise with every op off (MiniMax-M3.1-Flash on vLLM 0.35, AKLR off: 5 of 12 raw completions right, the
    four chat answers right; AKLR on: 2 of 12 and four), so compare a raw-completion failure with AKLR off before
    blaming an op. `python3 -m fuse_kernel diff --before <traces>
    --after <traces>` and `segments` on both: the fused families are gone, the new one is there, the segment is
    shorter; read the families' rows, not the step's total (on vLLM's profiled trace it carries the collectives'
    waits: -16% at 16 requests for a 1.6% change), nor the rows of kernels that run beside another stream (two
    profiled runs of Kimi-K3 on vLLM differed there by 0.3-1.7 ms a step; the op saved 0.59). The client's throughput
    and median ITL give the end-to-end gain (`aklr:open-pr` asks 2% for a new route). With speculative decoding,
    throughput and TPOT follow each arm's acceptance length. On SGLang median ITL counts one chunk a verify cycle and
    does not follow it (Kimi-K3's two SGLang base arms: 6.6% apart in throughput at 8 requests, acceptance 3.79
    against 4.03, 0.1% apart in median ITL); on vLLM a chunk is the stream interval's tokens, so compare step times
    (step 1's rule). A gain near the base arms' spread is read on more than one statistic, each turned into a saving
    a decode step (TPOT times the acceptance length; on vLLM, median ITL over the steps a chunk takes and mean ITL
    times the acceptance length over the stream interval; on SGLang an ITL is a step), and taken where they agree:
    Kimi-K3's latent up-projection on vLLM read 0.08 ms a step by median ITL and 0.18 by mean ITL and TPOT at 16
    requests, and 0.16-0.40 at 8, where two base arms were 0.7-0.9% apart; where they disagree, a log of each arm's
    step times decides. Report each arm's acceptance length: on Kimi-K3's vLLM daily recipe it is pinned
    (`"rejection_sample_method": "synthetic"`, 3.36: drafts are not checked), so its arms share it, and right
    answers need an arm without it. The base arms' spread is that of base arms of the same
    recipe on the same node: use those already run there, and add a second only where there are none. Before an arm,
    write the gain it should show: (served us a call before - after) x calls a step / the step, from validate's
    microseconds and the trace's call count, not the gap to the floor. Kimi-K3's up-projection on SGLang at 16 requests was
    priced at 1.7% to its floor; the kernel saved about 1.7 us of 18.6 on about 100 calls a step, 0.4%, and the arm
    read -0.9 to +0.4% in ITL, inside the base arms' spread (round 26, 12-06). A gain under the spread is shown by
    the served lines and a trace's per-kernel times (`fuse_kernel diff`), not by throughput. Add the op to
    the ledger's table of built ops (Three sources), with what the trace priced before.
    `pair.sh` runs all of this in one command and one lock (`gpu_task.sh run ... -- bash pair.sh --recipe R --model M
    --client C --out <shared dir> --on "<settings>" [--off ...] --conc <the daily levels> --control <levels the change
    should not move> --accuracy <a level> [--niah <make_niah.py's set>] [--repeat 2]`): off then on (ABAB with
    `--repeat 2`, the two offs' gap the drift), the daily counts, no profiler; both arms' accuracy with the synthetic
    acceptance removed (`serve_trace.sh --synthetic 0`, GSM8K in full and NIAH through `accuracy/accuracy.sh`, and
    the acceptance length on real prompts, a fixed seed a request, two runs an arm: `--al-runs`, `--al-prompts`); and
    both arms again verified (`--real always`, the default; `--real auto` only where the gain sits in the prefills,
    throughput 2 points over the decode rate or TTFT 5 points), as a synthetic acceptance lands a wave's prefills
    together (vLLM's INT8 QuickReduce on DeepSeek-V4.1 at
    48 requests: +6.4% throughput, +4.4% decode rate, -13.5% mean TTFT; it engages on the prefills' all-reduces too,
    so 8 requests was no clean control). `report.md` gives each level both ways, what does not count (within the
    drift, in the prefills, an accuracy change beyond its interval, an acceptance-length difference within the arms'
    own spread between their runs, under `--al-min-spread`'s 1.5% or with their runs interleaved) and the command;
    the acceptance length's gate fails only an on arm lower beyond those, every run, and a higher one is said, not
    failed; an arm already done
    (`<arm>.done` in the shared dir) is kept when the command runs again on another node. A milestone's pair is read
    in one command, `fuse_kernel milestone --pair <its out> --measured <the tree's measured copies> [--expect
    C=LO:HI,...]`: the levels both ways and their mean, each arm's decode share of its wall (the factor its next
    pricing weighs a decode-step saving by, read from the arm it is about), the ops served by level against the ops
    the tree registers (one registered and served nowhere named; the rows served at no level's count said beside, a
    prefill all-reduce's tokens or a capture's sizes; a point by requests, `n_reqs`, a level's at its concurrency:
    milestone 3 marked the prefill all-reduce and DSpark's two sampling ops unserved, all three served), each
    level's kernels compiled inside its timed window, an arm each (vLLM's jit_monitor, aiter's AOT build: such a
    level's pair is not read; pair_report says so in its counts column; milestone 4's c8, rerun alone, met one in an arm
    three times in four, +24.9% / +17.8% / +17.0% against a clean +20.1%, and pair.sh now primes a level run alone,
    `--prime auto`), and the priced estimate beside each level's
    gain (one more than 3 points outside named), with the accuracy: MiniMax-M3.1's first milestone read c1 +22.9% to
    c48 +2.7%, a mean of +11.3%, its routed MoE op served at c8 alone.
11. **Lint the branch before its PR is pushed**, every PR: `fuse_kernel pr-lint --repo <checkout> --branch <the PR's
    branch> --main origin/main` ([tools.md](references/tools.md); fetch main first) runs what CI's lint job and unit
    tests will, on the CPU, on the branch's tree and on main's: main's tests-scope, tests-layout and copyright scripts,
    ruff check and format at main's pinned version, env-docs, `python -m aklr export check`, the audit with no base,
    and pytest on the directories of the tests the branch changed. An error main gives too is main's and does not hold
    the PR; push only with none of the branch's own. A branch based on an older main misses the checks main has added
    since (the copyright header came after MiniMax-M3.1's first branches): pr-lint reads main's scripts, not the
    branch's. MiniMax-M3.1's six PR branches: tests-scope 26 and 12 lines on two of them before their owner fixed
    them; then all six clean but one, whose two FlyDSL schemas named no AITER version in `kernel.requires`, which
    `export check` fails and main passed; six Kimi-K3 tests failed on every branch and on main alike (the node's
    FlyDSL import), main's own.

## Stop

- Do not read step lengths or shares from a trace the host paces, nor throughput from a run with profiler windows
  in it (step 1): on the vLLM image the profiler slowed Kimi-K3's step (by how much:
  [ledger.md](references/ledger.md), First); median ITL survives windows.
- Do not fuse a segment whose route fell back in serving: fix the coverage first (step 3).
- Do not rank a segment by its launch count alone: price its heavy kernels against their floors (step 6). The ops
  that returned most rewrote a heavy kernel.
- Do not price a stretch that runs on a side stream beside a longer kernel (step 6).
- Do not fuse a MoE segment whose expert stages are at the bandwidth floor for the experts' sake: what is left is
  its light kernels, 0-6% of the step.
- Do not judge by validate's clock alone: on this branch's tracer it reads every short kernel at about 4.4 us, so it
  overpays a removed launch 2.5 times and cannot see a kernel faster than that floor
  ([method.md](references/method.md)).
- Do not let a workgroup wait without a bound for another, and do not add a zeroing or reduce launch to make a
  fold work: the launch is what is being removed ([techniques.md](references/techniques.md), Rules).
- Do not merge the folds and stages of a chain already fused to its depth and already served right at these rows (step 5; four in-op
  samples; `kimi_k3_latent_moe_tail` on vLLM gains at 6-14 rows only for the same reason). A removed launch whose
  kernel moves real bytes is priced by that kernel's time ([method.md](references/method.md), Pricing).
- Do not widen a fused kernel to row counts where it loses (step 8).
- Do not write a kernel for a row count nothing is listed for before running the scenario's committed kernels
  there ([coverage.md](references/coverage.md)).
- Do not list rows for a kernel whose speed depends on its inputs' values (routing, sparsity) from the contract's
  bench alone (step 8).
- Do not count an op as serving until the server log has its `contract=` lines with `served` (steps 3, 10).
- Do not take a saving priced from a trace as the end-to-end gain (step 6), and do not publish a kernel validated
  without `--base` (step 9).
