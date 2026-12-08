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
   kernel (`segments --served`, `served`, [coverage.md](references/coverage.md)).
4. **What does the NVIDIA path of the same model fuse there?** It is the reference design: its fusions with no
   AMD counterpart are the candidate list, and its way of doing each one says how
   ([reference_paths.md](references/reference_paths.md)).
5. **What would a fused op leave of it?** Each kernel is heavy, whole, each or once by what it needs of the one
   before; light kernels ride with heavy ones, and a segment cannot go below its chain of dependent heavy stages
   without waits (`segments`: kernels -> fused; [method.md](references/method.md), Tiers). A seam's collective
   rides between its producer's epilogue and its consumer's prologue.
6. **What is it worth?** Three sources: the launches removed (1.6 us each in a replay), the riding kernels' own work,
   and each heavy kernel's distance from its floors (a floor is the bytes it must read over 6.59 TB/s plus 1.6 us a launch, and 2.5 us more for the last
   workgroups once the stream takes 2 us; `gaps` prices it so, and for a kernel already faster than that shows its
   bytes' time alone; the other floors are in [ledger.md](references/ledger.md), Three sources). The third is in no launch count and is often the largest, as
   far as a built kernel gets toward the floor (`stretch`; step 6).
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
- A serving trace of the model at the batch sizes it is served at, with AKLR on and `AKLR_TRACE=all`
  (torch-profiler windows: `serve_trace.sh` captures them; so does any `/start_profile` window). One rank's trace for
  the segments; every rank's, of the same window, for `pace`. On an image whose torch profiler records no GPU
  activity (Kimi-K3.1's vLLM image) take a rocprofv3 trace and convert its CSV with
  `harness/scripts/fuse_kernel/rocprof_k31.py`.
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

## Procedure

1. **See that the trace is a picture of serving.** `python3 -m fuse_kernel pace <one trace per rank, same window>`:
   per rank, the share of the step with a kernel at work, inside collectives, and with no kernel running; the host's
   time inside the graph launch; across ranks, who arrives last at the collectives. A step is GPU-paced when the
   launch returns in about a millisecond and a collective lasts about 10 us. `pace` calls a rank host-paced when its
   GPU idles for a fifth of the step, when the host spends a fifth of the step inside the graph launch, or when it
   waits in collectives for 30% of the step at 30 us or more a collective. Whatever it says, take the served step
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
   skips without an error what it cannot run: it needs a git checkout, the served image's FlyDSL (a kernel that needs
   a newer one is skipped), and the measured files the server uses laid over the checkout (census reads the working
   tree's files, not `AKLR_MEASURED_DIR`; without them an op's unmeasured workloads read `no served workload`, except
   an op the `--served` log names `not_measured`, which census times at its listed workloads). Run it, and step 8, on one GPU between serving arms, not during one: an arm holds all eight
   GPUs from its start, through the minutes it loads.
3. **Rule out what is not fusion.** `python3 -m fuse_kernel served <server log>` lists which routes and which points
   of which ops AKLR answered, and why not; with `--tree <the served checkout>` it names the file behind each point
   by its kernel hash (a served line's label names the first scenario that built the same kernel, not the file),
   and every file listing the point with its stored speedup and the axes it was measured at. A point logs once a process, whatever step ran it: one that only eager
   mixed steps run reads as served (Kimi-K3 vLLM's `kimi_k3_kda_decode_spec`: no decode step calls it); look for the
   op's kernel in a decode step of the trace. It reads the lines of a server run with `AKLR_TRACE=all`, which a daily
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
   Rank there, as the daily score counts every level (one level's table can put first what the others put fifth: Kimi-K3 vLLM's kda_core, 4.6% of
   the step at 2 requests, 0.1-0.6% at the others). A site's gap counts only its time with no other kernel
   running, and the `adj` column prices it as step 6 does: nothing within 1.3x of the floor (marked done), half within 1.5x; a site with no floor is listed
   by that time too, and one wholly beside another stream's kernel needs none. Floors come from the
   catalogue's `floors` table, written once a model from its config
   ([CATALOGUE_FORMAT.md](references/models/CATALOGUE_FORMAT.md)), and, for a served GEMM, from the kernel
   optimization book's `analysis/roofline.py` (`--book <a checkout of main with the book> --tree <the served checkout>`;
   it says when it finds no book; its MoE and attention floors
   assume uniform routing and the schema's context length, so those come from the catalogue). A served kernel
   slower than the framework kernel it replaces at nearby rows (the log's fallback rows, a trace of the op off) is
   a regression, not a gap: withdraw its listing at those rows.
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
   keep that kind for row counts no kernel serves, unless the fold moves real bytes (it reads MBs back, or takes
   several launches' time), which is priced by its time, with no stage cost taken off (Kimi-K3 SGLang's MLA decode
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
     returned +0.2% ([pitfalls.md](references/pitfalls.md), A stretch off the critical path).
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
   - **Already shipped?** Before starting one, check: a newer framework image, a
     whole-layer kernel flag, an upstream PR, AKLR's own open PRs on the same function (on 2026-12-01 every model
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
     the rest) from a spec of the op's tensors, and prints the steps that follow; the author writes the reference's
     arithmetic, the baseline (the framework's own function for the whole replaced stretch) and the predicate for the
     calls the op does not take. Then serve once with the route and no kernel (`serve_trace.sh ... --profile 0 --env
   AKLR_EXPORT=1 --env AKLR_EXPORT_DIR=<dir>`, as scaffold's printed steps say): `served` has to show the route called,
     and `python -m aklr export` gives the scenarios and row counts the kernel must cover (off the server, call
     `DispatcherRegistry.default().init_once()` first, or every call reads `no_schema` and nothing is exported; an
     export directory on the NFS stays empty, without an error). Rules: `docs/sglang_plugin_tutorial.md`,
     `docs/vllm_plugin_tutorial.md` (a vLLM route replaces a function looked up at run time inside an opaque custom
     op or an uncompiled model, never a traced one). AKLR installs a route on a method only where the caller's source
     holds `<method>(` as written (`forward(`); neither `scaffold` nor a test without the framework checks it, and a
     server with a route that fails it ends at start. One binding takes one route. A stretch across several functions
     or routes: look first for a hand-off the framework already has between them (SGLang's `_k3_onorm_*` stash on
     Kimi-K3, which its CUDA verify uses and its HIP verify does not); `scaffold` covers one function. A route that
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
8. **Check on one GPU** (framework image, checkout root; on a shared node, `harness/scripts/fuse_kernel/gpu_task.sh`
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
   forge's `driver.py --stress` for a forge task). The baseline is the framework's own path; where AKLR already serves part of the stretch, time the
   candidate against the path as served too (Kimi-K3.1's shared MLP: 1.25-1.47x against vLLM's three kernels,
   1.08-1.28x against the path with AKLR's down projection in it). A replay alone flatters a kernel that serving runs
   beside another stream (Kimi-K3.1's shared-expert gate_up and SiTU at 40 rows took 8.0 us alone and 13.4 us in
   serving, beside the routed experts): read its time from a trace of the served build too. A replay over one set of
   weights flatters a kernel whose weights fit the MALL: `--cold K` adds a replay over K input sets in turn
   (Kimi-K3's 90 MB KDA in-projection: 24.1 us warm, 28.0 cold, and another tile won). For a kernel that streams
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
   contract's inputs (1.14-1.18x) made it 15% slower ([coverage.md](references/coverage.md)).
9. **Validate and publish** as any kernel: a schema file (`forge_task publish` or `aklr:port-generated-kernels`;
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
10. **Prove it in serving.** Serve the model as the daily e2e does (its request count and warm-ups: `serve_trace.sh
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
    dtype view, a page size, a top-k width, a pool over 2 GB; step 3). `python3 -m fuse_kernel diff --before <traces>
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
