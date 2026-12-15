# Method: what a launch costs, how far a chain can be fused, how a candidate is priced

All numbers: MI355X (gfx950), measured 2026-11-30 unless dated or a knowledge-base page is cited.

## What one launch costs, by clock

| Clock | One more short kernel | Use it for |
|---|---|---|
| CUDA-graph replay, back to back (what serving pays) | 1.54-1.61 us (k empty kernels in a graph, slope) | pricing a candidate; the real gain of a fused kernel |
| validate's clock (`bench_cudagraph`: kernels' traced time in a profiler scope, an L2 flush between calls) | a floor of about 2.2 us per short kernel (a one-workgroup empty kernel; more with the grid), 0.4-0.7 us over back to back, since #468 made the tracer signal only the timed kernels; before it 4.0-4.6 us (`kb/pitfalls/profiled_timer_floor.md`; `harness/skills/read-validation/references/dispatch_floor.md`): re-measure on your own tree | acceptance (speedup >= 1.05) |
| torch profiler in serving | 3.7-4.2 us floor per kernel | counting and ordering kernels, never their time |

Consequences:
- A validate reading is not what a kernel adds to a graph: an empty kernel reads 0.25-0.69 us more than it adds,
  three short kernels 0.06-0.34 us less (`dispatch_floor.md`, E11); before #468 a removed launch read about 4 us
  where serving gained 1.6. A fused kernel's validate speedup is not its serving gain.
- validate cannot rank kernels below its floor. Under the earlier tracer (before #468) a sparse-attention kernel in
  two launches read 8.66 us on validate and took 4.38 us in a replay; a one-launch kernel read 8.99 us and took
  8.27 us. `opcheck` prints both clocks.
- A trace's kernel durations carry the tracer's cost: `chains` removes about 1 us a kernel (ledger.md) to estimate
  the step without it. Client-side median ITL is the check.

## Where the launches are

- 94 serving points (8 model lines, SGLang and vLLM, AKLR off): 55-85% of a decode step's kernels are launch-bound;
  removing every launch inside a chain would save 15-25% of the step at concurrency 1-8, 5-12% at 10-24, 3-6% above,
  2% or less of a prefill step.
- AKLR's own kernels (census of 926 schema files, 1625 served workloads at main bbf6a308): 811 workloads take one
  launch per call, 265 two, 139 three, 110 four, 74 five, 226 six or more. Every MoE op takes 3-10; the GDN prefill
  ops 6-7; `mla_qkv_a_norm`, the Triton sparse-attention and indexer-prepare kernels 2.
- One worked case, end to end: GLM-5.2 FP8 (TP8, 8K/1K) launches a quantizer before each of 261 FP8 GEMMs per decode
  step. One FlyDSL launch for both (`block_fp8_linear`, the op switched off and on in the same build) removed 342
  launches a step: output throughput +13.7%, +19.8%, +10.3%, +8.7%, +3.9% at concurrency 1, 2, 8, 16, 48; median
  ITL 7.20 to 5.74 ms at concurrency 1, which is 4.3 us per launch removed against a floor of 1.6 (the fused kernel
  is also faster than the GEMM it replaces; SGLang's own HIP kernel for the same fusion gained 2.75 us per launch).

## Chains and segments

A chain is what one rank launches back to back between two cross-rank collectives (all-reduce, all-gather, NCCL):
nothing in it waits for another GPU. `chains` cuts each decode step into chains, groups identical ones, and marks a
kernel light when its traced time is within 8 us of the tracer's floor. A chain taken whole is a **segment**, the
unit a plugin-level op works in: `segments` ranks them by share of the step, by kind (attention, MoE) and by who
runs them ([ledger.md](ledger.md)).

- **A trace can show a step the host paces.** Every price on this page is a GPU price: it assumes a graph replay
  hands the step to the GPU. `pace` shows when a trace does not look like that (a rank's GPU with no kernel
  running, ranks waiting tens of microseconds in each collective); on the vLLM image that is the profiler, and
  the trace then gives kernels and their own times only ([ledger.md](ledger.md), First: is the trace a picture
  of serving).

- **Rows and requests.** A step's `bs` (and `--bs`) counts requests. Kernels, framework gates and AKLR workloads
  count rows. Without speculative decoding they are the same; a verify step of an n-token draft has n + 1 rows per
  request, and the framework may pad the rows to the sizes it captured graphs for. Say which one a number is.
- **Collectives without the name.** A framework can fold the cross-rank step into the kernel that consumes it; no
  kernel then has a collective's name and the step is cut at layers instead, which makes every tier number an upper
  bound. A catalogue entry of kind `collective` cuts the chain at such a kernel.
- **Side streams.** Kernels a framework issues on a second stream are ordered in the trace by when they ran, in
  between the main stream's. They cost their launch like any other, but removing one from a side stream shortens the
  step only if the main stream was waiting for it.
- **Kernels outside a graph.** A kernel the framework launches eagerly between graph segments (vLLM's break around
  its sparse indexer and attention) pays its host path, tens of microseconds, not 1.6: making it capturable is
  worth more than fusing it, and a chain can straddle the break.
- **Draft model.** `chains` leaves a draft model's steps out unless asked (`--stage DRAFT`): they are another
  model's layers, with their own chains.
- **No trace of the served framework.** A page can be written from source alone, or from another framework's or a
  stand-in model's trace: every count is then marked as read from source, and every share names the step time it
  borrows. The 2% line needs the model's own step time before any work starts.

## Tiers: how far a chain can be fused

Each kernel is one of three kinds by what it needs of its input: **heavy** (its output is split over the
workgroups: a GEMM, attention, MoE experts, however small), **whole** (needs output that several workgroups of the
kernel before it hold: a norm over a row, top-k, sort, a row quantizer, a reduction of split parts), **each**
(computed from one workgroup's own share of the previous output: element by element, or per token and head when
one workgroup holds that token's or head's columns). The same norm is `each` behind a kernel whose workgroup owns a
whole head and `whole` behind one that splits the head: the kind is of the pair, and the page says which.

| Tier | One launch holds | Workgroups share | Launches left |
|---|---|---|---|
| A | cheap work every workgroup repeats on data complete at launch (quantize the rows it reads, a norm, a cast), then one heavy kernel, then element-wise work on each workgroup's own share of the output | nothing | about one per heavy kernel |
| A+ | tier A, and the workgroup that finishes the heavy kernel last goes on alone with light work that needs the whole output (fold split parts, norm, top-k, quantize a row) | one atomic counter or launch-tagged slots; nobody waits | one per heavy kernel |
| B | several heavy stages; a later stage waits, with a bound and a hand-off, for the earlier one's output | flags or tagged mailboxes | one per chain |
| C | a whole layer, collectives included | peer memory between GPUs | a kernel carried in from where one exists: [whole_layer.md](whole_layer.md) |

`chains` prints the launches saved at tiers A, A+ and B as a share of the step. The kinds come from kernel names,
which is a first guess: `--catalogue FILE` (JSON `{"kernels": {"<family regex>": "heavy" | "whole" | "each" |
"once" | "collective"}}`;
a value may also be an object with `kind` and a note, see [models/CATALOGUE_FORMAT.md](models/CATALOGUE_FORMAT.md))
overrides them with kinds read from the kernels' source. Write the catalogue for the chains that matter before
trusting the tier A number, and read that number as an upper bound even then. The rule knows three kinds and the
order of launches, nothing else:
- it lets any light kernel in front of a heavy one be repeated by every workgroup, also one that writes state (a KV
  cache write, a recurrent state shift) or sums a bank into the residual stream, which may run only once: catalogue
  such a kernel as `once`, and the rule keeps it out of the heavy kernel's launch (at A+ the last finisher of the
  heavy kernel before it does it);
- it attaches a light kernel to the heavy kernel beside it in launch order, which is not always the one that
  produces or consumes its data;
- it cannot see two GEMMs on one input, or a kernel that does not depend on the layer, and one family name can
  be several different kernels of a layer (`hgemm_bf16` is six GEMMs in Kimi-K3).
The model's page says which of the launches the rule removes are real.

### What a hand-off costs: tier A+ is not free

A launch that tier A+ removes is worth 1.6 us plus the removed kernel's own work (2.2-2.6 us for a fold-and-norm
kernel of GLM-5.2's `mla_qkv_a_norm`), but the fused kernel pays for handing data from many workgroups to the one
that finishes (measured in that kernel, idle GPU):

| Step of a hand-off | Cost |
|---|---|
| a store other workgroups will read (`sc1`) and its acknowledge | 0.2-0.3 us |
| a store, then a load of what the others stored | about 0.5 us |
| one last-finisher level in a real kernel (publish, acknowledge, look, fold) | 0.85-0.95 us |
| each value the finisher reads from the others, on its one CU | about 0.6 ns per coherent load |
| an empty launch of 164-1312 workgroups (against 1 workgroup) | 1.85-1.9 us (1.7) |

With every workgroup publishing at once the acknowledge alone is 0.4-0.5 us for 0.5 MB and up to 1.0 us for 2 MB,
and an `sc1` store holds back the loads issued after it until it is acknowledged. It grows with the bytes: Kimi-K3's
MLA decode, 256 CUs writing their partials through at once, took 5-6 us for 24 MB before the merge could read them.

So a finisher that reads a thousand values breaks even, and one that reads a 2624-wide row for 16 tokens loses by
more than the launch was worth. The one-launch `mla_qkv_a_norm` (FlyDSL, last finisher runs the norms) against the
two-launch incumbent, replay us per call: 4.65 against 5.06 at 1 row, 5.42 against 5.21 at 2, 6.31 against 5.29 at 4,
7.84 against 5.44 at 8, 11.85 against 6.01 at 16. On validate's clock the same kernel reads as a win up to 4 rows
(10.18 against 10.80), which is the floor talking. A second kernel built the same way says the same: GLM-5.2's sparse
attention in one launch (every wave folds one slice of the output, bounded wait) against the two-launch Triton
kernel: 4.00 against 4.51 us at 1 row, 4.29 against 4.84 at 2, 5.09 against 5.14 at 4, 5.48 against 4.95 at 8, 6.51
against 6.02 at 16, while validate reads it faster at every row. Timed apart, the Triton merge launch costs 1.9-2.0
us, what an empty launch costs; the hand-off that replaces it costs 1.4-1.9 us.

**What that means for pricing.** A launch whose kernel is a light fold of another kernel's parts is worth about 0.5
us when fused, at 1-2 rows only: not the 1.6 us floor. A launch whose kernel's work disappears into its neighbour (a
quantizer redone by the GEMM's workgroups, an element-wise tail) is worth the floor and more (4.3 us in the worked
case). Price a split-and-fold candidate at 0.5 us a call (one whose fold reads tens of MB back by its time: Kimi-K3
SGLang's MLA decode combine returned -0.85 / -1.1% median ITL, SKILL.md step 5), and before designing one, time the
incumbent's kernels apart in a replay (`opcheck` on each, or a harness of your own): the second launch's time is the
whole budget of the hand-off. Count what the finisher reads at each row count; expect an A+ kernel that merges a
committed kernel's own fold to pay at 1-2 rows, and further only when the tail is a few values per token (a top-k of
a short list, a fold of a narrow output) or its inputs are prefetched (a fold paid to 160 rows: What still pays past
16 rows).

### What a stage boundary costs: tier B ties at best (merging a committed kernel's stages)

A wait does not remove what a launch costs: it moves it inside the kernel. GLM-5.2's MXFP4 MoE in one FlyDSL
launch (router GEMV, routing, gate-up, activation and quantization, down; every stage waits with a bound for the
one before it, and a stage that gives up is taken over by its producers) against the committed kernels, which
take 4 launches at 1-2 rows and 3 at 4-16; replay us per call, validate's clock in brackets:

| Rows | One launch | Committed kernel (launches) |
|---|---|---|
| 1 | 10.96 (14.0) | 11.06 (17.5), 4 |
| 2 | 12.87 (15.9) | 13.12 (19.2), 4 |
| 4 | 18.88 (23.4) | 17.94 (23.5), 3 |
| 8 | 31.37 (36.6) | 25.66 (32.6), 3 |
| 12 | 41.87 (49.1) | 36.26 (47.0), 3 |
| 16 | 57.83 (63.5) | 45.75 (53.5), 3 |

Three launches went and 0.1-0.25 us came back at 1-2 rows (the candidate was the lower one in 7 of 9 readings: a
margin inside the spread between readings); from 4 rows the one launch is slower. Why:

- A boundary between two stages of one launch costs 1.3-1.9 us, against the launch's 1.6: publish and acknowledge
  0.24 us, 0.5-0.7 us until another workgroup first sees the store, about 0.5 us for a load that is checked
  against the launch tag, 0.85 us for a fold of K splits; and what a `whole` kernel computed once (the top-k) is
  redone by every consumer. An atomic on a shared word is 0.27-0.30 us and they queue: 192 arrivals counted on
  one word took 4-6 us.
- From 4 rows the call is bound by its weight stream (53 MB up, 31 MB down at 4 rows), and the stages of one
  launch share the memory rate: the down stage's requests compete with the up stage it waits for.
- A waiting workgroup holds its slot. The kernel's 161 VGPRs in four-wave workgroups leave 768 resident against
  grids of 1536-2784 at 8-16 rows, so the up stage runs in rounds; the committed kernels' launches are 584-1168
  one-wave workgroups, all resident.

The FP8 sibling built the same way (one launch of 8-wave workgroups; a stage that waits too long recomputes what
it waited for) against the fastest committed kernel at each row: 11.68 against 12.08 us at 1 row (the lower one
in 5 of 5 readings), 18.48 against 18.43 at 2, 30.2 against 29.0 at 4, 52.6 against 47.0 at 8, 99.2 against 90.5
at 16, while validate's clock reads it 12-19% faster up to 8 rows.

MiniMax-M3.1-Flash's routed MoE at 40-96 rows (TP4, a16w4 FlyDSL gate-up and down, two launches 2.4-4.2 us apart,
the down stage's 84-113 MB of weights loadable before its wait: triage --launches called the boundary structure) in
one launch by hand: copy, gate-up and down workgroups by program id, each down tile issuing its first w2 tile, then
waiting, bounded, on its block's gate-up flags (sc0 sc1 stores, a 64-bit launch tag, a takeover past the bound), then
an acquire fence: right under `opcheck --stress 200`, and 1.34-1.64x the two launches' time (64 rows 80.7-81.0 us
against 57.0-57.1). Of the 23.8 us lost at 64 rows the acquire fence (buffer_inv sc1, once a down tile, about 1000 a
call) took 19.6; without it, unsafe, the fold still read 4.3 us slower, its hot paths at 131-174 VGPRs (2-3 waves a
SIMD) against the gate-up kernel's 112 (4): a stage streaming its weights at 5.4 TB/s lives on its residency, and
the boundary it would remove was 2.95 us.

So a tier B candidate that only merges a committed kernel's stages is priced at nothing: it ties at 1-2 rows and
loses above. What separates the launches of a
committed multi-launch kernel is a hand-off, and a hand-off costs a launch wherever it happens. Tier B is worth
building only for row counts where no kernel of the scenario is right, after checking that none is (Pricing).

### A chain of GEMMs that pays: what the stages overlap, and a launch tag that costs nothing

Three launches in a row on one token batch (GLM-5.2 MXFP4's attention front: AKLR's `mla_qkv_a_norm` in two
launches, then sglang's bf16 q_b_proj GEMM) as one FlyDSL launch, `mla_qkv_a_norm_q_b`: a qkv_a stage of 246
workgroups, a norm task a token, then q_b_proj's 128 tasks, each stage handing on through tagged mailboxes. Per
call from a graph over weight sets that do not fit the cache (cold weights, as a layer's are in serving), us:

| Tokens | One launch | Served now (2 launches + sglang's GEMM) | sglang's three calls |
|---|---|---|---|
| 1 | 10.87 | 13.88 | 15.25 |
| 2 | 11.56 | 14.14 | 15.46 |
| 4 | 12.64 | 14.09 | 15.60 |
| 8 | 13.91 | 14.26 | 15.67 |

Where the one launch's time is, at one token: an empty launch 1.59; the qkv_a GEMV 6.4 (32 MB; 5.9 with the
hidden rows in LDS and a window of 32 blocks); the norm stage 1.64; the q_b stage 1.72. Two boundaries cost what
two launches cost, as above. It still wins 3 us, for three reasons a candidate can be checked for beforehand:

- **A neighbour above its floor.** sglang's q_b GEMM alone takes 5.1 us for 8.4 MB (floor: a launch and 1.5 us).
  The fused kernel's q_b stage is its own GEMV. Time the chain's kernels apart first: the launches were worth
  0, the slow neighbour 2 us.
- **Work behind a wait.** q_b's weights (64 KB a workgroup, all of it in registers) load while the norm stage
  runs, so the q_b stage after the norm is the hand-off and 16 MFMAs. A stage whose weights do not fit a
  workgroup's registers has nothing to overlap.
- **No counter.** The whole-layer kernels tag their mailboxes with a step each launch moves on by counting its
  workgroups in with an atomic add: 3.0 us a launch (an empty launch of 256 workgroups reads 4.63 us with it, 1.59
  without), unseen in a 50 us layer and a quarter of a 12 us kernel. A launch has a tag of its own:
  `llvm.amdgcn.dispatch.id` (a queue's dispatches count up, a replayed graph's too) with `llvm.amdgcn.queue.ptr`,
  hashed to 32 bits and made odd. 13.09 us became 11.39.

What lost, on the same kernel: the norm as a prologue of every q_b task in a second launch (no boundary at all:
12.24 us at 1 token, 17.29 at 8: 128 workgroups each read the rows' sums and redo the norm); the mailboxes in
ordinary memory instead of memory past the caches (correct, 12.27); q_b's tasks normalizing from qkv_a's sums
(one boundary less, four times the polled bytes: 12.34 at 1 token, 19.8 at 8). The q_b stage grows with the
tokens (1.7 us at 1, 3.2 at 8: each of its workgroups polls every token's row), so the gain is gone at 8.

In serving (the daily recipe, one node, the op's measured file on and off): median inter-token time -3.4%, -2.5%,
-1.9% and +0.2% at 1, 2, 4 and 8 requests. Priced beforehand at 3 us x 78 layers of a 6.4 ms step: 3.6%.

**The same chain on another operand format** (DeepSeek-V4.1 Flash TP4: wqkv_a, q_norm with its fp8
quantization, wq_b; MXFP8 operands at ue8m0 scales per 32; `deepseek_v4_qkv_a_q_b_mxfp8`), us a call from a graph
over cold weights, sglang's three kernels timed apart in brackets:

| Rows | One launch | sglang's three launches |
|---|---|---|
| 1 | 7.88 | 11.90 (4.79 + 1.83 + 3.82) |
| 6 | 8.89 | 12.21 (4.87 + 1.99 + 3.92) |
| 12 | 9.79 | 12.80 (5.52 + 2.03 + 4.79) |
| 16 | 10.24 | 12.88 |

Both of sglang's GEMMs were already on their floors here (9.2 MB in 4.8 us), so what could come back was known
before a line was written: two launches, the norm's work, and wq_b's weight stream behind the two hand-offs,
about 3 us a layer. What building it added:

- **Cover every CU with the stage everything waits for.** A CU streamed 15-18 KB/us of cold weights here, whatever
  the other CUs did (What work costs inside one launch). wqkv_a on 112 workgroups of whole 16-row groups took 12.0
  us; on 224 workgroups of half groups 7.9. The later stage's weights ride on the same CUs, but are not issued ahead
  of the first stage's on a CU (+0.9 us): they compete for that CU's rate.
- **Operand loads issued after a wait come one at a time.** The compiler orders loads that follow a poll as
  load, wait, MFMA, load, wait, MFMA (ten steps were ten round trips): look for `s_waitcnt vmcnt(0)` before each
  MFMA in `22_final_isa.s` (`FLYDSL_DUMP_IR=1`). Polling the codes through the tagged mailbox into LDS in one go
  and reading the MFMA operands from LDS took the hand-off from 2.8 us (a done flag and device-scope reads) to
  1.7-2.1.
- A small poll as a gate in front of the big poll does not pay (+0.1 us).

### A light kernel before a heavy GEMM: the boundary hides behind the weights

The same recipe's next pair the other way round: the value absorb (aiter's batched fp8 GEMM, 1 MB of weights)
and then o_proj (a bf16 GEMM, 25 MB), as one FlyDSL launch, `mla_vc_o_proj`: 64 workgroups absorb (the tokens'
latents quantized in the task, one fp8 MFMA a wave), 192 run o_proj on the absorbed rows from a tagged mailbox.
Per call from a graph over cold weight sets, us:

| Tokens | One launch | Served now (aiter's absorb, sglang's o_proj) | The absorb alone | o_proj alone |
|---|---|---|---|---|
| 1 | 7.18 | 12.23 | 4.61 | 7.31 |
| 2 | 7.49 | 12.22 | 4.59 | 7.32 |
| 4 | 7.73 | 12.31 | 4.64 | 7.32 |
| 8 | 8.08 | 12.44 | 4.67 | 7.51 |

The fused launch costs what o_proj alone costs: the light kernel's whole 4.6 us went, at every token count. The
heavy stage's tasks issue their weights at the launch's start (a task's 131 KB fit its registers' window), and the
light stage and the boundary (2 us together) end before those have arrived. Compare the chain above, where the
light stage sat behind the heavy one and each boundary cost a launch.

So rank a pair by its order before anything else: **a light kernel that feeds a heavy GEMM returns its whole
time** (launch, work and the hand-off all behind the GEMM's weight stream), provided a GEMM task's weights fit
what it can issue ahead (a window of 32 blocks of 16 B a lane: 128 KB a workgroup); **a light kernel fed by a
heavy one returns a launch at best**. Time the two kernels apart first: the return is the light one's time.

Where the launch goes is the last step's to say, not the first's. o_proj's output has to be allocated inside
the symmetric memory `RowParallelLinear.forward` opens for the all-reduce, so the op cannot run where the
absorb is called. The absorb's route runs nothing: it returns the row unwritten and remembers it for that
o_proj; a route around the linear method's `apply` (`around=True`) runs the op when that o_proj is called on
that very row, and otherwise lets the framework's own absorb write the row and its linear run. Two rules keep
this safe: the first route checks everything that could make the op decline before it leaves the row (the
second has no cheap way back but the framework's own absorb), and both routes are declared for the same
framework versions (a row left where no second route is installed is never written).

Where the fused steps all sit in one layer's forward, a form with no unwritten row: an around route on the
layer's `forward` only names the layer (a context variable), since the first step is a generic linear `apply`
that cannot tell whose projection it runs; at that first step the op writes the outputs of every later step
too, and the later steps' routes hand them out when they are called on what the op produced (compared by
identity), running the framework's own step otherwise. A later step that never comes costs nothing but the
unused output (`deepseek_v4_qkv_a_q_b_mxfp8`: `MQALayer.forward`, `fp8_hip.apply_dense`, `q_norm_for_wq_b`).

Three more rules from the same day's routes:

- **Plan a bundle's routes together.** Two fusions of one model both needed the linear method's `apply`
  (`fp8_hip.apply_dense`): a target has one route, so the bundle has one route there that tries each op's step
  in turn and then the framework's own call. Fusions that share a route target are one change, not two.
- **Where the first route cannot see the downstream layer**, it leaves the row and the next function that has
  the layer decides (`_apply_wo_a_bf16_matmul` -> `MQALayer._project_wo_b` -> the linear's `apply`); the layer's
  downstream is remembered by the weight tensor (a weak reference), so that later calls the op will not take go
  straight to the framework instead of paying its kernel plus a copy.
- **On vLLM, hook only the model's own functions.** A stretch whose arguments are all at hand is one stateless
  route that replaces the function and adds the all-reduce itself (`MuseSparkAttention.back`); a two-step one
  hangs its second route on the `forward` the model's subclass inherits, learns which linear a norm's rows go
  to by weak reference, and asks the op's `fallback_reason` before it leaves a row. A gate that is a strided
  view of the QKV output is addressed by its stride, not through `_base`.

### The operand prologue: the same three stretches on every model line

A norm, an activation quantizer, a gate or a router that makes the operand of exactly one GEMM is the stretch the
two sections above pay for, and every model line has it in the same three places. Captured on the daily recipes
with AKLR on (2026-12-02, main 7ce3f948, one rank's windows at one request; us are traced, the tracer's about
1.0 us a kernel still in them: [ledger.md](ledger.md), and `chains.TRACER_US`):

| Stretch | GLM-5.2 (SGLang TP8) | DeepSeek-V4.1 Flash (SGLang TP4, 6 rows) | Qwen3.8-Flash-Next (SGLang TP1) |
|---|---|---|---|
| attention front: norm [quant] -> projection -> norm [quant] -> projection | qkv_a, two norms, q_b: built, -3.4% ITL alone | `_rmsnorm_sinkhorn` 6.6 -> wqkv_a 5.5 -> `_rmsnorm_fake_quant_fp8` 4.3 -> wq_b 4.2, x36 a step: 4-5% | `_per_token_group_quant_8bit` 3.3 -> `kernel_gemm` 6.5, x115, and -> `Cijk` 6.6, x36: up to 3.5% |
| attention tail: small projection [gate] -> quant -> output projection | value absorb, o_proj: built, -6% ITL alone | `_combine` 4.4 -> `_wo_a_partial` 4.6 -> `_wo_a_reduce` 4.5 -> `_mxfp8_quant` 4.4 -> wo_b, x30: 3% | in the row above (`_fused_sigmoid_mul` -> quant -> GEMM) |
| MoE front: norm -> router -> gate [sort, quant] -> expert stage 1 | not built | `_rmsnorm_sinkhorn` 6.6 -> `_router_gemv_split_k` 4.5 -> `_router_gate` 4.5 -> `_stage1_0` 21.0, x40: 5-9% | built (#413, main 43c6b8b47) |

Both built GLM pairs together: -9.2 / -8.2 / -6.6 / -3.5% median inter-token time at 1, 2, 4 and 8 requests on
the MXFP4 checkpoint, -12.1 / -11.0 / -8.6 / -5.1% on the FP8 one (same node, same build, the op's measured file
laid over or not).

So on a new model line, before anything else:

1. `chains` on a captured step, and read the rows marked *into neighbour* and the chains printed with `|`: every
   run of light kernels that ends in a heavy one is a candidate, whoever owns the function.
2. Price it with `stretch --kernels <the run>`: its second figure ("if the riding kernels' work goes with them")
   is the one that holds when the light kernels come before the GEMM; the launch count alone is the figure for
   light kernels after it. Hold it against the 2% bar (SKILL.md, step 6).
3. Check who serves the heavy kernel (`served`): an AKLR kernel takes the prologue as a stage; a library GEMM is
   replaced by a GEMV of the same operand format (the stretch only pays at the rows a GEMV serves, 8-16).
4. Read the open PRs for the same function before writing a line (three of the nine cells above were taken).
5. One kernel skeleton serves all of them: a workgroup a row for the operand (add, norm, quantize; into a
   tagged mailbox or a buffer with a done flag), the GEMV's workgroups issuing their weights before they wait
   for it. What changes from model to model is the operand format (block-fp8 at f32 scales per 128, MXFP8 at
   e8m0 scales per 32, per-channel FP8, MXFP4) and what rides in the first stage.
6. The route goes where the last step allocates its output (above), and is declared for the framework versions
   whose branch it was read on.

### A quantizer as the prologue: no boundary at all, and the second GEMM of the same rows

A prologue whose rows do not depend on each other (an activation quantizer) needs no first stage and no
mailbox: every GEMM workgroup quantizes the rows itself, behind its own first weight loads. What that costs is
set by how the workgroup reads the rows, not by the arithmetic. Qwen3.8-Flash-Next's per-token, per-channel FP8
linears (`ptpc_fp8_linear`, K 2560, N 16384, 42 MB a weight; a GPU, graph over weight sets past the cache, us a
call; the library pair is sglang's quantizer launch and aiter's `gemm_a8w8_bpreshuffle`):

| Rows | Library pair | Rows read thread by thread, 4 at a time | 8 lanes a 128-value unit, by cache line | and row tiles stacked |
|---|---|---|---|---|
| 1 | 11.8 | 8.8 | 8.5 | |
| 4 | 12.1 | 8.8 | 8.7 | |
| 8 | 12.1 | 10.6 | 9.3 | |
| 16 | 11.5 | 14.1 | 10.3 | |
| 32 | 13.4 | not built | 15.4 (two workgroups a weight tile) | 12.7 |
| 64 | 18.4 | not built | 23.2 | 18.1 |

- **Lay the quantizer out for the loads.** Eight lanes take one 128-value unit of a row, 16 bytes a lane of each
  of its two cache lines; a unit's largest value is three lane shuffles; 16 units a pass go through the wave's
  own LDS area and come back in MFMA operand order. A row then costs 0.12 us, not 0.36.
- **A scale over the whole row** (per token) takes a pass of its own: every wave scans its part of K for the
  largest values, the waves meet once in LDS, and the quantizing pass reads the rows a second time from the
  caches. Two LDS barriers a launch; no second launch, no mailbox.
- **From 17 rows, stack the row tiles in the workgroup** and multiply each weight tile it has loaded with every
  row tile. A second workgroup for the second row tile reads the weight again: it does not fit an XCD's L2.
- **Where it stops.** Against a library GEMM that is already at the bandwidth roof the kernel returns the
  quantizer's launch and no more, and only while its own quantizing stays under that: here to 16 rows on the
  42 MB weight, to 8 on a 15.7 MB one of K 6144 (a workgroup's rows are K values wide). Time every row count
  the recipe serves and list only the ones 1.1x ahead; the others stay the library's.

**A second GEMM of the same rows rides for nothing more than its weights.** The GDN's `in_proj_qkvz` (16384
columns) and `in_proj_ba` (96 columns, row-major) read the same normalized rows; sglang quantizes them twice and
launches four kernels. In one launch (`ptpc_fp8_linear_pair`), us a call:

| Rows | Four launches | One launch | The 16384 linear alone in one launch |
|---|---|---|---|
| 1 | 20.2 | 10.5 | 8.5 |
| 8 | 21.2 | 10.9 | 9.3 |
| 16 | 20.5 | 12.0 | 10.3 |
| 32 | 22.6 | 14.5 | 12.7 |
| 64 | 26.9 | 19.3 | 18.1 |

The second linear's two launches go at every row count, where the first linear alone is level with the library
from 32 rows. How its tiles are given out decides the result:

- Six workgroups appended to the grid for its six 16-row tiles: 10.1 us at 1 row but 16.3 at 32 and 23.4 at 64.
  The grid then has more workgroups than CUs, the extra ones share a CU with a first-linear workgroup, and both
  run their quantizing at half speed.
- One appended workgroup that owns all six tiles: 19 us at 1 row. Its weight is small but cold (the big
  weight's stream has pushed it out of the caches), and a row-major tile costs a workgroup about 1.5 us.
- **One tile each on the first linear's last six workgroups** (they own five tiles, the others four): the
  table above. No workgroup more than the first linear alone has, and no workgroup much heavier than another.

So for a pair of GEMMs on one operand: keep the grid of the larger one, hand the smaller one's tiles out one a
workgroup, and time 1 row and the largest row count before choosing; the two ends disagree.

**Time the light kernel in front of the fused kernel before writing its stage.** A rider is worth its own time
in a graph minus what the fused form pays to take it in. On the same linears the gated norm and the
sigmoid-mul in front of them each cost 1.7-1.9 us, of which 1.6 is the launch: a first stage with a mailbox
(1.6-1.7 us a boundary, part of it hidden) or a recompute in every workgroup (about 1 us at 4 rows) leaves under
a microsecond a call. A quantizer went in for nothing because the GEMM's workgroups had to read the rows anyway;
a norm with a gate does not.

### Hand-offs under a weight stream: who waits, on how many workgroups, for how much

Four fused kernels built on 2026-12-02 (DeepSeek-V4.1's attention front, attention tail and MoE front, Muse
Spark's norm + GEMM pairs) agree on what a boundary inside a launch costs once the launch is also streaming
weights, and on how to lay the stages out:

- **A boundary under a weight stream is 1.5-2 us**: the store's acknowledgement, the mark, and the poll are a
  memory round trip each, behind the stream. So a light kernel in front is priced at 1.6 us + its own work -
  about 1 us, not at its whole time (Muse's gated norm before o_proj: 6.05 -> 5.22 us at 1 row; its boundary
  norm before the QKV GEMM: 11.8 -> 11.3 at 8 rows, a tie).
- **A producer that reads as much as a GEMV slice cannot hide.** Cold reads were about 25 GB/s a CU here, and the roof
  is reached only with all 256 CUs streaming. Muse's boundary norm reads 144 KB a row: alone it takes 2.5 us,
  under the weight stream it is seen after 7.1, and a head start of 0.4-3 us does not help.
- **Hand over the smallest thing the next stage cannot compute.** Where a GEMV's operand depends on one scalar
  a row (a norm's 1/rms), publish the scalar: the GEMV's workgroups read the raw rows themselves and normalize
  them, and both their weights and the raw rows load during the wait (DeepSeek-V4.1's FFN norm + router GEMV:
  4.24 us against 8.13 at 1 row, 4.74 against 8.68 at 16).
- **A wave sees a mark only after the loads it issued before it.** Loads return in the order their wave issued
  them, so a wave that issued its weights first learns of the mark when the weights are all in. Give the waiting
  to waves that issue nothing first (4 waves stream weights, 4 poll and read the rows), or issue the mark's load
  where a counted `s_waitcnt vmcnt(n)` can stop at it; loads the compiler tracks and hand-issued ones mixed
  wait for all.
- **One thread polls one mark.** Every lane reading every row's mark: 13.9 us a launch at 8 rows; one thread a
  mark: 12.1.
- **Fewer waiters, to a point.** wo_b a 16-row group a workgroup (256 workgroups read the codes): 10.0 us at 6
  rows; two groups a workgroup on 160: 9.3; four on 80: 11.5, because their weights are not in by the time the
  first stage ends.
- **Wide workgroups for the row task, few of their waves on the weights.** A 16-wave workgroup for a row's norm:
  4.1 us against 7.0 with 4 waves; but only 4 of the 16 stream weights and run MFMAs (all 16: 10.2 us; 4:
  8.3-9.0).
- **Work hosted in another kernel's launch is timed apart before it is priced.** sglang's FFN norm launch is
  4.7 us, of which about 3 us is the Sinkhorn it hosts for the hyper-connection boundary; in a workgroup of its
  own with fewer instructions (each lane sums one value; the middle rounds divide by the hardware reciprocal,
  only the last rounds as IEEE) the norm and Sinkhorn took 4.2 us against 7.0 as first written.
- **Two GEMMs that do not depend on each other have no boundary**: on the same rows they are one launch for the
  larger one's time (the pair above); on Muse a boundary norm and a GEMV in one launch without waiting on each
  other took 8.72 us against 11.5 apart.

Measured on the same GPUs (K3.1, 2026-12-02), two limits to keep in mind: a small-row GEMM's
re-reads of the x operand and its weight loads draw on one budget, about 8.7 64-lane loads a microsecond a wave,
hot or cold, so a kernel that reads a weight unit and an x unit per MFMA cannot reach the read-bandwidth roof;
and a result pushed to another GPU and polled there costs at least 6 us (13-20 ns a 16-byte lane store a CU, in
series), so splitting a replicated GEMM eight ways across the ranks and gathering does not pay at 10-40 rows
(15.8 against 14.8 us).

### The same four kernels re-laid: what the hand-off's form is worth

GLM-5.2's four fused attention kernels (built first, at 1-8 rows) were laid out again with the lessons above and
extended to 16 rows. A call from a graph over cold weights, us (the library's launches / the first kernel / the
second):

| Rows | qkv_a + norms + q_b, bf16 | absorb + o_proj, bf16 | qkv_a + norms + q_b, FP8 | absorb + o_proj, FP8 |
|---|---|---|---|---|
| 1 | 13.75 / 10.86 / 10.88 | 12.48 / 6.98 / 6.98 | 12.85 / 10.27 / 7.86 | 13.14 / 5.53 / 5.54 |
| 4 | 14.14 / 12.44 / 11.69 | 12.58 / 7.73 / 7.46 | 13.32 / 10.99 / 8.90 | 13.63 / 6.74 / 6.75 |
| 8 | 14.18 / 13.78 / 12.35 | 12.73 / 8.09 / 7.60 | 14.02 / 11.89 / 10.14 | 13.82 / 8.25 / 7.70 |
| 12 | 15.01 / 15.62 / 13.12 | 11.76 / 8.65 / 7.82 | 13.98 / - / 10.93 | 13.92 / 9.86 / 8.50 |
| 16 | 14.38 / 17.63 / 14.02 | 11.36 / 9.24 / 8.19 | 13.86 / - / 11.61 | 13.48 / 11.55 / 9.45 |

What moved them:

- **The hand-off's form follows its readers.** One reader: tagged value pairs. Many readers: plain values and
  a done flag, from 3 rows on the bf16 q_b, 2 on the bf16 o_proj, 6 on the FP8 o_proj; the FP8 q_b stays on
  pairs to 16 rows. The two forms cannot share a mailbox: a plain value may equal a tag.
- **A wave's loads come back in issue order, and it holds about 56 16-byte results at once.** An input's
  loads issued in one go took 1.1 us off the FP8 q_b at 1 row and removed a 1.8 us step at 11 rows; weights
  issued ahead cut to "56 minus the input's loads" took 0.9-1.3 us off the bf16 q_b at 13-16 rows.
- **A cheap shared input is recomputed by each task at few rows, computed once at more**: the FP8 q_b
  quantizes its own slice in every task to 5 rows (8.73 -> 7.86 us at 1 row), one stage does it above.
- **Each task copies its slice of the input into LDS once**: 0.4 / 1.1 / 1.4 us at 4 / 8 / 12 rows.
- Tried and useless: bigger tasks to free workgroups (+1.9 us from 11 rows), a done flag per producer
  (+0.3-0.6), a norm task for two tokens (+2.5). The kernel loaded second in a process reads 0.1-0.2 us
  faster: swap the order when two builds are compared. The incumbent was timed again first: sglang's o_proj
  changes kernel above 8 rows, and the serving `mla_qkv_a_norm` exists at 1, 2, 4, 8, 12 and 16 rows only.

### What still pays past 16 rows

Four model lines built on 2026-12-02 gave the same answer: an operand prologue fused into a GEMM returns its
launches up to about 16 rows of a rank and little after. The served numbers (median inter-token time at 1, 2 and
8 requests): GLM-5.2 -9.2 / -8.2 / -3.5% (MXFP4; -9.7 / -8.5 / -6.3% and -2.1% at 16 requests once its kernels
were laid out again, below), Qwen3.8-Flash-Next -5.4 / -4.1 / -1.5%, DeepSeek-V4.1 Flash
-9.2 / -8.5 / -0.8% (6, 12 and 48 rows a rank; the last figure from the one op extended to 48 rows). Muse Spark on
vLLM: -4.2 / -1.1 / -0.2% (8, 16 and 64 rows a rank), and -2.5% at 64 rows and -2.3% at 128 once the router rode
on a blocked pooler (below). Past 16 rows the library GEMMs are bound by their work, a fused
kernel's per-row cost (quantizing the rows in every workgroup, or polling every token's operand: 0.09 us a
token a consumer) grows, and a mailbox pair of GEMMs falls behind the library's. Two shapes kept paying:

- **A second kernel that rides on the first's workgroups for its weights only**: Qwen's pair of projections
  (1.40x at 64 rows), Muse's router beside its pooler (bf16 and fp32 weights; the small GEMM need not use MFMA:
  a row a workgroup, fp32 multiply-adds by columns in registers, on the rows the big GEMM already holds in LDS).
  Past 16 rows the rider has to be laid on a GEMM that itself scales: Muse's first pair (stacked row tiles) was
  0.96x at 32 rows; with AKLR's blocked split-K pooler as the base and the router's three bf16 planes as 768
  more weight rows of the same MFMA it is 1.26x at 32 rows, 1.34x at 64 and 1.36x at 128.
- **A small GEMV behind a scalar**: DeepSeek-V4.1's FFN norm + router is flat from 16 to 48 rows on sglang's side
  (8.7 -> 10.0 us), and the fused kernel stays 1.5x ahead at 48 once only the waited-for part is a stage: the
  tokens' 1/rms, one token a wave (four a wave: 6.85 us at 32 rows; one: 5.30), with the normalized rows written
  by the router task that already holds them (48 rows: 8.9 -> 6.5 us). What nobody waits for may share a
  workgroup behind a short waited-for stage, not behind a long one (+3 us).

Two more from Kimi-K3 (2026-12-03), both past 16 rows:

- **Two GEMMs of the same rows and the light kernel that reads one of them**: Kimi-K3's MoE front on vLLM (the
  gate's 896 columns, the router's top-16 of them, the latent down projection's 3584 columns: 64 MB of bf16
  weights) in one launch. Up to 26 rows each down workgroup holds 16 weight rows over all of K and the gate rides
  on the first quarter of its K walk (the gate's 56 tiles split four ways over K, one tile a workgroup), so the
  launch streams both weights once at the cold-read roof: 12.2 us at 5 rows where the three launches take about
  21. A wave a token picks the experts once the gate's 224 planes are flagged. Past 26 rows every workgroup
  re-reading all of x costs 0.2 us a row (the 64 MB stream is the same, the L2 traffic is not): there a split-K
  layout takes over (1.4-1.6x at 28-100 rows, 1.1x at 240 against what serves).
- **A GEMM whose operand is a small light kernel's output, its weights read before the hand-off**: Kimi-K3.1's
  MoE front split (SiTU of the shared experts' gate and up, the latent's cast, the router) and the shared down
  projection (11 MB) in one launch, 1-256 rows: the down workgroups load their weight rows into registers as
  MFMA operands, then wait on per-token flags and stream the SiTU products through an LDS ring. 5.4-6.6 us at
  1-32 rows (two launches: 10-11), 8.7 at 80 (12.4), 13.5 at 240 (19.5). Two things decided it: the router must
  not share a wave with the waited-for SiTU (behind it the whole launch took 8.3 us at 1 row; on its own wave
  6.3), and the grid must fit the compute units once (224 down workgroups plus the tokens' fit to 64 rows; at
  72 rows it was 11.4 us against 7.5 at 64, so past that the down workgroups take 64 columns, not 32).

The same hand-off stops paying a little further on, and the served numbers say where (2026-12-03). DeepSeek-V4.1's
attention tail (wo_a, quantizer, wo_b: 27 MB) and front (wqkv_a, norm and quantizer, wq_b) were carried from 16 to
48 rows with plain codes behind one flag a token: 1.42-1.64x and 1.19-1.24x, and the served inter-token time at 8
requests went from -0.8% to -5.1%. Three lines carried further did not pay, each for a measured reason:

- the front at 66-96 rows (0.92-0.98x): its first GEMM needs 224 of the 256 compute units, which leaves 32 for 96
  tokens' norms; a workgroup that hosts a norm and also runs part of the second GEMM sees its flags only behind its
  own weight loads (about 1 us worse), and sglang's path grows only 1.3 us from 48 to 96 rows;
- Muse Spark's gated norm into o_proj at 64-128 rows (1.04x, 0.96x): the hand-off of the gated rows costs 1.5-2.5 us
  in every layout tried, about the 2 us of the norm launch it saves, and each compute unit re-reads 2 KB a row;
- Kimi-K3.1's latent norm into its up projection at 65-384 rows (0.83-0.92x): the norm launch is 2.4-3.1 us without
  a tracer (4.4 us under one), and a K-split GEMM whose sums must be bitwise repeatable pays 3.6-6.5 us to fold them
  in the launch; the framework's own GEMM folds with bf16 atomic adds and is not repeatable at those rows.
  That loss is the design, not the kind: Kimi-K3's same stretch on vLLM (aiter's norm and a hipBLASLt addmm 3-4x
  its floor, 8-12 us) won 1.13-1.93x at 15-160 rows in one launch whose last arriver folds the K slices' partial
  sums and the rows' sums of squares together, with the norm weight applied to the weight slices and the fold's
  inputs prefetched; two builds without the last three were 1.2x and 1.38x. Served, it returned about 2 us a call
  (0.18 ms a decode step at 16 requests), under the 2.4-3.1 us the norm launch takes without a tracer.

So before carrying a hand-off past 48 rows: time the light kernel without a tracer (it is the most a fusion can
save), and count the compute units the first stage leaves for the waited-for work at the largest row count.

Before extending a fused kernel's rows: find where the framework's own path changes kernel (DeepSeek-V4.1's
wo_a is a GEMV at 1 row, split + reduce to 8, `torch.bmm` above; its router is split-K to 64 rows), time the
incumbent again there, and extrapolate the consumer's per-token cost before writing anything (the tail came
out at 1.07x at 48 rows on paper and was not written). Tile and ring parameters are swept at both ends: on
Muse's router + pooler 2 waves and a ring of 4 took 13.7 us at 8 rows, a ring of 2 22.9, and 4 waves 14.6-24.0.

### What work costs inside one launch

Measured inside the two one-launch MoE kernels (marks read from a call inside a graph replay); use it to price a
design before writing it:

- A CU's cold reads ran at 10-40 KB/us, by kernel: about 10 in DeepSeek-V4.1's attention front at 96 rows, 15-18
  in its wqkv_a stage at 1-16 rows (MXFP8, one launch), 25 for Muse's boundary norm's rows, 38 in the two
  one-launch MoE kernels here (however many of a CU's waves asked); about 100 KB/us that hit the L2 through plain
  loads, but through LDS DMA an L2 hit loads no faster than a cold read (about 38 KB/us: Kimi-K3's MoE front at 128
  rows, half its bytes re-read activations, estimated 14 us at 100 and ran 22.5). Writing split-K partial planes
  costs their bytes (15 MB in about 3.5 us, 4.3 TB/s): a wider tile that loads less can lose it back in planes and
  their fold. Choose a split-K GEMM's tile by the bytes each CU loads, which are about
  2 * (K / s) * (r + c) for an r-row, c-column tile split s ways (r * c / s = M * N / workgroups); L2 hits count
  the same. Kimi-K3's up-projection (N 7168, K 3584) won at 128 rows with s = 2 and one workgroup a 56-column band
  of all rows, and at 256 with two workgroups a 112-column band, half the rows each; its 192 rows could
  not go under 745 KB a CU. Where the split's tail is as long as what it saves, stop: Kimi-K3's KDA output
  projection (N 7168, K 1536, 64-128 rows, 7-9 us) lost every two- and four-way split to its 2-3 us tail.
  The per-CU rate is a measured property of a kernel, not a constant: the same 7168 x 1536 kernel loaded about
  47 KB/us a CU cold and 75 warm; deeper operand rings did not help (slower at 2-3 times the depth), more CUs
  issuing the weight stream did (32 idle CUs prefetching into the L2: 7.75 -> 6.86 us cold at 64 rows; 224 -> 256
  computing CUs: 9.10 -> 8.60 at 128). Time the rate on the kernel family before pricing a tile by it. A two-way split's tail (store the plane, wait for the ack, exchange, read the other,
  write C) cost 1.9-3.3 us on those 20-25 us kernels: price it, it is not free at two either. Exchange per lane,
  not per wave: with each lane deciding who arrived last, the fold's reads split over both workgroups; one exchange a
  wave (lane 0, then a broadcast) put whole waves on one side and lost 0.8-0.9 us at 192 and 256 rows. A deeper K
  step that leaves fewer waves or stages in the LDS loses too: bk 128 on two waves ran 25.7 and 31.0 us against
  20.7 and 23.7. In a stage of thousands of short workgroups bound by a CU's load rate, a delay at each
  workgroup's start costs delay x workgroups / resident slots, and so does an empty workgroup between live ones:
  Kimi-K3's MoE gate_up at 128 rows (about 9,700 workgroups) lost 3-4 us to 0.4-0.6 us of job lookup each, and the
  job table's order was worth 12-15 us to its two grouped GEMMs (expert order, compact). An atomic the launch does
  not wait on still holds its end: about 37 on one word added 2.8 us, 1.3 us over 8 copies. A stage's time
  is its bytes per CU over the rate its kernel ran at. A call's working set
  against the L2 (4 MiB per XCD) decides which: each launch of a committed kernel fit, the fused kernel's whole set
  (5.7 MB per XCD at one row) did not.
- Reading what other CUs just wrote takes 0.3-0.5 us a round trip, 0.7-1.0 while nontemporal streams run; 1024
  coherent dwords nobody is writing take 0.16-0.25 us. The number of 64-byte lines a load touches matters more
  than the number of values (the 0.6 ns a value above is the quiet case).
- `vmcnt` counts in order: a poll issued behind prefetch loads waits for them (one first poll round took 4 us).
  The compiler hoists a poll's loads out of its loop unless something in the loop clobbers memory.
- Primitives: an `sc1` load 0.11 us, a plain load 0.07, an `sc1` store with its acknowledge 0.30, an LDS store
  and barrier 0.05-0.08, `s_memrealtime` 7.5 ns; a wave runs about 350 instructions a microsecond (top-8 of 256
  by max-and-pop: 0.08 us a rank).
- A kernel in a replay reads its own time plus 1.5 us; a committed kernel's launch timed alone reads 2.0-2.05.
- A lone launch misleads: its XCDs start 0.9-2.3 us apart (0.27 us in a replay), and a replay repeats the inputs,
  so a committed kernel's weights sit in the L2 there (one up launch: 3.07 us alone, 3.72 in sequence).

Two more ways to remove a launch that are not tiers of a chain:
- **Same input, several GEMMs**: one GEMM on concatenated weights. The weights have to be merged once, at load, by
  whoever owns them; a repack per call loses (`kb/cases/bf16_glm52_wide_n.md`).
- **Layer-invariant small kernels** (a compare, a length plus a constant, a plan) launched once per layer: compute
  once per step.

## Pricing a candidate

    launch_price = launches removed per call x 1.6 us x calls per step   (not a kernel's floor: that is gaps')
    share  = launch_price / the served step                       (SKILL step 1; chains prints the trace's)
    calls  = every site the op's point serves in a step: one provider point can serve several layers (Kimi-K3's
             7168 x 1536 GEMM is the KDA and the MLA output projection, 93 calls a step; a fusion with one
             neighbour reaches only that neighbour's 69)

What a removed launch returns depends on what happens to its kernel's work (replay clock, measured):

| The removed launch's kernel | Returns, per call |
|---|---|
| its work disappears into a neighbour: a quantizer redone by the GEMM that reads it, a cast, an element-wise tail, a run of light kernels with no heavy one between (tier A) | the floor, plus the removed kernel's own time, minus what the neighbour pays to redo it (below); about 2 us a launch in the worked case at 1-16 rows |
| a light fold of another kernel's split parts, done by the last finisher (tier A+, merging a committed kernel's own fold) | about 0.5 us, at 1-2 rows only; a loss from 4-8 rows (two kernels); a fold that reads MBs back by its time (SKILL.md step 5) |
| a heavy stage behind a bounded wait (tier B, merging a committed kernel's stages) | 0.1-0.4 us at 1 row, a tie at 2, a loss from 4 rows (two kernels) |

**Count a candidate's calls on the captured step, at the recipe's rows.** `chains` prints how many times a
step runs each chain; an export's `n_calls` counts graph captures and warm-ups, not calls a step (Qwen3.8's GDN
pair: 36 a verify pass on the step, read as 12 from the export, and the first estimate was a third of what the
arms then measured). With speculative decoding a token cycle is a verify pass at `rows a request x requests`
(4, 8, 32 rows at 1, 2, 8 requests on Qwen3.8-Flash-Next) plus the draft steps at one row a request: a kernel
is priced at each served request count by the rows it still takes there, and a kernel that stops at 8 rows
returns nothing from 2 requests on.

**The worked case, taken apart.** `block_fp8_linear` returned 4.3 us per launch removed (SGLang's own kernel of the
same fusion 2.75), but only about half of that is fusion. Replay us per call on a 2048 x 2048 weight at 1 row: the
chain (quantizer launch, then aiter's GEMM) 6.13; SGLang's own one-launch kernel of the same fusion 3.23; the FlyDSL
kernel 2.07. The quantizer's launch and its own work are about 2.1 us of the 4.06 saved on this replay clock (the 4.3 above
is served); the rest is a GEMM that is
faster than the one it replaces, which a GEMM-only kernel would have gained without fusing anything. Price the two
apart: a faster heavy kernel is priced against the baseline's heavy kernel, and the fusion at the floor plus the
removed kernel's time.

**What a prologue costs.** A quantizer redone by the GEMM's workgroups costs each workgroup about one microsecond
per 37,000 BF16 elements it quantizes (2048 x 2048: +0.8 us from 1 to 16 rows; 2624 x 6144: +2.6 us), and every
row is quantized N / n_tile times over, whatever the row count. So the fusion pays while `rows in a tile x K /
37,000` stays under the launch it removes: easily at 1-16 rows, about even at 64 rows for K around 2000, and not
at 192 rows for K of 4096 and more. That is why upstream's own fused paths stop at 8 or 16 rows: where upstream
stops is a price signal, read it before pricing (`locate.md`).

**A kernel that is not light is priced by its time.** The floor is the price of a launch whose kernel does almost
nothing. Torch's glue (a `cat`, a cast, a `repeat`, a `.contiguous()`) is that at 8 rows and a real pass over
memory at 384: one copy of Kimi-K3's MLA prologue reads 5.7 us at 8 rows and 68.7 us at 384, and the run it
belongs to is 0.5% of the step by the floor and about 5.9% by time. For a kernel whose traced time is above the
tracer's floor at the served rows, the price is that time less the tracer's share. `chains` prints, per step, the
kernels that only move, cast or fill data, by time and by the floor: where the two differ, price by time.

**From a price to the end-to-end gain.** A price summed from a trace (each kernel's traced time saved, times its
calls) tends to overshoot where the saving is light kernels' traced time and near-floor kernels: the tracer's
microsecond a kernel is in every traced time, and a kernel timed alone on one GPU has no neighbour and no rank to
wait for. On 2026-12-04 two GLM-5.2 MXFP4 ops (a sparse decode at 1.29-1.51x, a one-launch MoE at 1.38-1.43x) priced
together at about 13% of a one-request step from the trace and returned 3.5% in serving, and a FlyDSL FFN speed-up
priced at under 1% did not show above the 1.5% spread between arms. Where the saving is bytes a kernel 8x above its
floor no longer reads, the price held (Qwen3.8's sparse decode: 8-9% priced, 8.4-10.7% measured). Halve a price made
of near-floor kernels before holding it against the 2% bar: the GLM-5.2 pair overshot about 4x, but part of that
was its launches, which are priced apart and not halved (ledger.md, Reading it); take a run of riding kernels at about their served time, and measure arms only for a bundle
whose price after that clears it. The launch floor of 1.6 us under-prices a light kernel: about 2.9 us in a served
graph (ledger.md).

`chains` prints the launches of tiers A, A+ and B at the floor. Read the tier A share as the reachable one (an
upper bound: the catalogue and the page decide which of its launches are real) and the A+ and B shares as where
the launches are, not as a gain.

A workload is served when its file records it correct and at 1.05 times the baseline or better
(`AKLR_MIN_SPEEDUP`): "speedup above 1" is not served. Price a candidate at its row of the table above and hold
that share against SKILL.md's bar (step 6). A candidate inside an AKLR op is counted from the
census, its launches minus one times the op's calls per step, plus the time of what the removed launches did
(`stretch`): Kimi-K3's SGLang MLA decode combine, 24 a step, was 0.14% of the step by its launches and 0.8-0.9%
by its time (it read back 32 MB), and serving returned -0.85 / -1.1% median ITL.

**Correct is the framework's own code within the contract's bounds.** A file records a workload correct against
the op's reference, written beside the kernel: a misreading of serving's path both share (a scale, a normalization,
a padding) passes validate and shows only in serving, as MiniMax-M3.1-Flash's MoE route did (validate passed at six
row counts; acceptance length 2.92 on, 4.21 off). The accuracy gate is two numbers: the candidate against the
framework's own call for the stretch by the contract's bounds (scaffold writes that baseline, `framework_call =
True`; opcheck's `baseline_accuracy:` lines and the forge driver's gate read it), and its accuracy on serving's own
inputs (`opcheck --inputs`, a served capture). An acceptance length is read from at least two runs an arm on real
prompts with a fixed seed a request (`pair.sh`'s al runs): one arm's two runs have read 20-30% apart, in opposite
directions, so one run an arm decides nothing; a difference counts beyond the larger arm's spread and a floor of
1.5% (the al runs are phases of one server and read almost alike, where a server started again moves the acceptance
length 1-2% on MiniMax-M3.1) with every run on one side, and it fails a change only where the on arm is lower.

A coverage gap is priced by what the op gains where it is served: the stored speedup of the nearest scenario's kernel
times the op's share of the step, after checking with `opcheck` that the op's baseline is what the traced image runs
there (a stored speedup against another code path does not carry over). Rows that share a route target are priced
together: they are delivered together.

A row count nothing is listed for, or a listed kernel that is not the fastest committed one, is not a fusion
problem and is settled first: [coverage.md](coverage.md).

For a kernel inside an op, also look at what share of the kernel's own time its extra launches are:
`(launches - 1) x 1.6 us / replay us` from `opcheck`. Where it is small the kernel is bound by its work and fusing
buys little, whatever the launch count. Where it is large, look at what the extra launches' kernels do: of the
kernels below, the ones with the largest shares (the two MoE kernels, `mla_qkv_a_norm`, the sparse attention)
were fused into one launch by this procedure and returned 0.1-0.5 us a call at 1-2 rows, because their extra
launches are folds and stages, not work that can disappear:

| Kernel (rows) | Launches | Replay us | Extra launches' share |
|---|---|---|---|
| GLM-5.2 MoE, FP8 and MXFP4 (1) | 4 | 12.6, 11.3 | 38-42% |
| `mla_qkv_a_norm` (1-16) | 2 | 4.9-5.8 | 28-33% |
| GLM-5.2 sparse attention, Triton (1) | 2 | 4.4 | 36% |
| Muse Spark MoE (1, 8, 16, 40) | 3 | 17.4, 37.8, 60.9, 101.9 | 18%, 8%, 5%, 3% |
| Kimi-K3 latent MoE (8, 16) | 3, 5 | 62.1, 115.2 | 5%, 6% |
| DeepSeek-V4.1 TP4 MoE, work-list kernel (48, 96) | 4 | 114-185, 164-248 | 8-12% |

The last row was tried three ways on 2026-12-04 (prep folded into stage 1, the route-order sum folded into stage
2 by a per-token last arriver, the two stages as one launch): none saved 3 us a layer at 48 or 96 rows. The fold
into stage 2 put a 2-4 us atomic round trip at the end of every stage-2 workgroup; the merged stages needed
uncached writes and reads of the intermediate and a poll that waited behind the weights. A MoE's prep and combine
launches stay unless the step's own topk producer takes them.

Across the 30 contracts with a kernel of two or more launches at 64 rows or fewer (274 workloads timed): the share
is 30-53% at 1-8 rows for the MoE ops of GLM-5.2, MiniMax-M2 and Qwen, the GDN and gated-attention decode ops, the
sparse-attention, indexer-prepare and `mla_qkv_a_norm` kernels and the two-launch `fused_moe` FlyDSL kernels at one
row; under 10% for the prefill ops, `mla_decode_fwd`, Kimi-K3's MLA decode and the MXFP4 MoE at 8 rows and more.
