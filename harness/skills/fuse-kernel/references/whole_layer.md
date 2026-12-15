# Bringing a whole-layer kernel in

A whole-layer kernel takes what route-level fusion cannot reach: the light kernels of a layer and the collectives
between them, in one launch a rank. The [ledger](ledger.md#whole-layer-kernels) says when it is worth it (the
light kernels' and collectives' share of the step at the rows served; a whole-layer kernel takes about half of
it). This page is how to bring one into AKLR when a kernel of that kind already exists somewhere: the framework's
own plugin, another framework's path, another model's. Written from three cases: GLM-5.3's (PR #355, a rewrite),
Kimi-K3's layer launch (carried over, section [Kimi-K3](#kimi-k3)) and GLM-5.2's MXFP4 checkpoint on GLM-5.3's
launch (a second weight format on a launch AKLR already has, section
[A second checkpoint format](#a-second-checkpoint-format-on-a-launch-aklr-has)).

## Split its time first

How far the framework's own whole-layer kernel is from its floor, and where it loses, before carrying or
forging anything:

1. `survey` names it: one launch a layer that holds the layer's GEMVs and its collectives.
2. Its source says whether it stamps itself (a timeline build that stores a clock per workgroup at each stage's
   end). Without stamps `fuse_kernel stages` says it cannot split it: adding them is the first change.
3. The adapter, `fuse_kernel/adapters/<model>.py` (what it gives: `stages.py`): the launch built on random weights
   the framework's own checks accept, its stamp points, its stages in order with the bytes each reads, and the
   routing steered to the distinct experts serving reads (`hits`, or recorded routes with `--routes`).
4. `fuse_kernel stages` on the GPUs (`--report` again on the CPU): each stage's start, end, time, bytes and share
   of the read ceiling, by its latest workgroup and by its 90th-percentile one (`dur90`), and which workgroup
   ends it in most steps.
5. The flags set the forge's direction:
   - a gap (a long stretch before a large weight read that reads little): issue those weights earlier, under it;
   - a tail (the grid waits on a few workgroups): spread the stage, or give the idle workgroups the next loads;
     the tool names the workgroups when the same few are late in most steps;
   - a side branch (a tail whose workgroups end after the next stage's 90th percentile: the grid went on without
     them): not the chain, so its time by the latest workgroup is not a saving; read `dur90` and look for what
     does wait on those workgroups further on;
   - a fence (a stage's first workgroup ends after the previous stage's last): hand over by tile, with flags;
   - an imbalance (the workgroups' own times in the stage fall in heaps, "68 of 256 take 35 us, 188 take 17
     us"): tasks dealt unevenly (324 tiles over 256 workgroups, 68 take two) or a role that only part of the grid
     plays; the next stage waits for the upper heap. Deal the tasks evenly (smaller tiles, a split of the last
     round) before touching the stage's inner loop. A workgroup's own time holds its wait for its inputs too.
   A stage at the ceiling is at its floor already.
6. A candidate (a forge's, a hand change) on the same cases: `stages --kernel <its directory or schema file>`
   (the adapter builds its launches from the candidate: `KERNELS`), then `stages --report <its run> --against
   <the starting kernel's run>`: which stage the change took its time from, and whether a flag went. The starting
   kernel's run takes the same path, `--kernel` with its committed schema file: a carried launch can be built
   otherwise than the framework's own.

## The order of work

1. **Size it** from a served trace, not from the plugin's claim: the step's make-up at each concurrency
   (`segments`), and which rows the daily recipe serves (a draft block of 7 is 8 rows a request: a kernel
   limited to 8 rows serves one request). A path the image ships and the recipe is refused (`fuse_kernel
   upstream`) is measured as it is before anything is carried: the recipe relaxed until upstream takes it, both
   arms alike but for the flag (`pair.sh --off "recipe=A" --on "recipe=B" --real never`), the served rows. That
   took an hour of one node for MiniMax-M3.1-Flash's FFN launch, and it read 8 rows -2.1% and 16 rows +0.7% against
   the stock path (decode rate -2.3% and +0.9%): not carried, where carrying it meant three patches and a
   shared-expert rewrite.
2. **Read what exists as limits**, in the source: rows, TP sizes, features it refuses (context parallelism,
   speculative decoding, a KV dtype), which layer kinds get a launch and which stay the framework's, what it
   leaves out at both ends, and the framework release it was written against. A plugin that refuses the daily
   recipe has never been measured on it.
3. **Map the stretch three ways before writing anything** (one page each, with lines):
   - the framework's own path, call by call: what each computes, on which tensor (attribute path, shape,
     layout), with which kernel, where it rounds, and where the ranks' sums are;
   - the launch, stage by stage: who computes what, what it reads, what it hands on, what crosses ranks;
   - where the two differ in bits. Three kinds matter and each is a decision: a quantization format (4-bit
     against 8-bit activations is not a rounding detail: 17 dB on the layer's output on drawn inputs), work the
     framework replicates and the launch splits over the ranks, and rounding points.
4. **Cut the launch into ops**: one op a launch, `ranks="tp_size"` where it sums over the group. What the launch
   is built for and varies by layer (bank rows read, a block's first layer) is an attr, as the routes' ops have
   it (`attn_res`): every layer variant is then a scenario with its own kernel file, checked and timed at the
   rows served, and its relation to a shape (rows read against rows held) is a constraint. As a scalar one
   measured point would serve every variant, but CI checks one of them at each row count (a schema file holds
   one workload a set of axes) and no constraint reaches it. Scalars are for values the kernel reads at run
   time (an epsilon, a scale). The files repeat the sources; so do the GLM-5.3 launch's nine.
5. **Carry the kernel, do not rewrite it**, when its source is to hand and already in the op's language: flatten
   its package into the schema's one directory, and keep every change in a list of exact replacements a script
   applies (`fuse_kernel carry --package`, [On a vLLM runner method](#on-a-vllm-runner-method)), so the next
   upstream version is one rerun. Every carried file says where it comes from, as AKLR's
   other carried files do: the repository, the file, the commit, what was changed, and its licence where that
   is not AKLR's; the script writes the notice from its list. The commit of a copy found in an image: the one
   whose tree's blob hashes equal `git hash-object` of the files. Host code the port leaves without a caller
   (an environment reader, a source hash) goes too. What AKLR's op model forces:
   - no step: an op is called once a launch and cannot hang a host-side bump on the step. The launch's epoch
     (its mailbox tag) moves on the device, once a launch: every workgroup's first thread counts itself in when
     it is through, the last one stores the next epoch; every access of that word is device-scope. Both kinds
     of double-buffered regions then follow the epoch's parity.
   - the ranks' handshake runs over torch.distributed's default group, whatever its backend (SGLang's is nccl,
     the bench's has both): `all_gather_object`, no CPU all-reduce.
   - audit: no `global`; no `open()`; `torch.tensor` and `torch.as_tensor` only in functions reached from a
     `functools.cache`d one. A class's body counts as the launch's, so set-up code is functions.
6. **Reference by composition**: the layer's reference is the existing ops' references in the framework's order
   (here `add_attn_res`, `fused_moe`'s, the linears), each rank's call on the calling rank's device, sums in
   rank order. Where the launch splits replicated work, the reference takes each share from its rank's call:
   the bench draws every rank's inputs on their own, so a reference written for one copy rejects the kernel.
   Check on the CPU that one rank equals the composition bit for bit before any GPU time.
7. **Baseline call for call**, the framework's functions on the call's tensors, the group's sums through its
   own communicator. validate's bench times it and does not check its outputs; marked `framework_call = True`
   (scaffold's are), opcheck and the forge driver check each candidate against it by the contract's bounds,
   which catches a reference that shares the kernel's misreading of serving's path.
8. **Spec: wrap, do not re-implement.** Keep the model's forward; give each covered layer's `forward` a wrapper
   that takes the launch only inside a routed step (the spec's forward sets the step's rows and calls the
   class's own). Start the launch where the framework's module would run: a stand-in for the module's quant
   method hands its input over and returns a placeholder, so both attention kinds reach it the same way.
   Every assumption the routing could not check (rows read, a missing prefix) raises: a captured graph cannot
   fall back. Accept the configurations that were served, no others (a speculative algorithm the launch was
   never run under is a path nobody has walked: the first review found a crash on it). Where a route of the
   same stretch exists, make its checks: it lists what the stretch's kernels assume (the verify kernel, trees,
   ragged windows, snapshots). A width is served where every layer variant is.
9. **Have it read cold before it is reported**: a reviewer who has the diff and the repository's review skill,
   not the author's account of it. It found here what the author's runs could not: the unserved path, the
   variants CI would not check, the notices.
10. **On the GPUs, in this order**: accuracy without timing at every row count and layer variant (two minutes
   on eight GPUs); then timing; then the daily recipe's two arms without profiler windows, AKLR's routes against
   the monokernel. Both in the daily recipe's container (its AITER and FlyDSL: a launch that compiles under one
   FlyDSL release is not thereby compiled under the next) and on the latest main with its measured values: an
   arm on the image's own AITER and the morning's main read 21.4 ms where the recipe's reads 17.8.
   `validate` needs the checkout to be a git repository, with `origin/main` for `--base`; its audit fails
   (`perf_edited`) on a tree that has other files' measured values laid over it, so validate on the clean head
   and lay them over for the arms.

## On a vLLM runner method

A whole-layer kernel vLLM drives from a runner (the model calls `runner.forward(...)` once a layer, the runner picks
the launch from a dictionary of builds and keeps the scratch, the epoch and the peer memory): `scaffold
--from-trace` cannot follow a launcher held at run time, so the launch is carried and the route wraps the method.

1. **Carry the package**: `fuse_kernel carry --package <package> --entry <module with the builds> --replacements
   <list> --out D --audit`. The list (JSON or YAML) renames modules that share a name, adds the framework's launch
   helper (`add: {launch.py: {carry: <module>.<function>}}`) and holds every other change as an exact replacement
   with its count. The runner is not carried: it is what the op's runtime replaces. `--audit` names what AKLR's
   audit rejects, file and line, before any schema holds the files: an environment read, a `global` or `nonlocal`
   anywhere, a class whose methods call `torch.tensor` (its methods are launch code).
2. **One op a launch**: `fuse_kernel scaffold --whole-layer <spec> --aklr <checkout> --kernel-dir D`, from the
   launch's parameters in its order, each a weight, input, scalar, output or runtime; the build key's fields are
   attrs, the TP size `ranks`. The runner's state goes so: a step width's scratch to `runtime.scratch` (a compile
   function's), the epoch to `runtime.state(...).epoch` (moved on by the launch itself), the peer heap to
   `runtime.state(...).peers` (handshake over the default group), a buffer one launch hands the next to the first
   op's output and the second's input. The schemas come last, once the package is filled in: `--schemas-only`
   with the spec's `points` (in the framework's layout variant: its shuffled weights, its padded pages) and `rows`.
3. **The route** wraps the runner's per-layer method whole: `@vllm_route("<the model's caller>",
   "<runner class>.forward", versions=...)`. vLLM's own eligibility and step checks stay as they are; on a key's
   first eager call the ranks agree on the dispatcher's verdict (`aklr.plugins.vllm.ranks.agreed`), then every rank
   serves or every rank calls the original; a key first met inside a capture raises. A launch of the layer that
   stays vLLM's and shares the hand-offs gets the kernel runtime's epoch word.
4. **The baseline** builds and calls the runner's own launch with the same arguments, its own scratch and peers:
   about 1.00x to start. scaffold writes it so: the runner's class imported inside the method (a failed import
   raises NotImplementedError saying the baseline is unavailable and why, never a stand-in of ours), the method
   called on the class made without its `__init__`, and a `TODO(baseline)` for the arguments' names and the
   runner's state, raised until filled.

## Reading the bench's timing

The opponent is the framework's own stretch, not what serves today: where routes already replace part of it,
price the launch against the served stretch from a trace (the stretch's kernels less the tracer, plus its
collectives). And the bench routes at random: 8 rows pick about 120 distinct experts, where 8 consecutive tokens
of a request pick far fewer. A launch whose time is a constant plus a per-expert term (the experts' weights
stream at the card's bandwidth) is slower in the bench than in serving by that term's difference; fit the two
from the row counts.

## Traps met

- The `f8f6f4` MFMA lays an 8-bit operand out differently from a 4-bit one: lane group j's low 16 bytes are K
  16 j .. of the step and its high 16 bytes K 64 + 16 j .., where a 4-bit operand's 16 bytes are K 32 j ...
  Changing an operand's format means changing which bytes a lane loads, not only their count. Copy the pairing
  from a kernel that already mixes the two.
- An LDS load moves at most 128 bits: an eight-word operand is two loads joined.
- A launch compiled by running it: every rank compiles the same sequence at the same time, and the waits'
  deadline has to outlast the slowest compile.
- A reference that rounds the router's logits where the kernel does not swaps the 16th pick on near ties, a
  quarter of that token's routed output: state the logits as the kernel keeps them.
- A launch that writes state it also computed the inputs of (a projection's output into a convolution's window,
  the convolution's output into a ring) cannot be held to a per-element bound: next to zero, the other bf16
  neighbour is many times the value. Bound the pool by SQNR, from the kernel's measured figure: a run with bounds
  no kernel meets (300 dB) makes the report print every tensor's SQNR.
- The stream entering a layer may be a handle that still owes a sum, not a tensor (the dense layer's output):
  the layer's wrapper lets the framework's boundary complete it before it reads a shape.
- A lane shuffle under a mask hands a lane its own value where the other lane is masked off: two lanes' halves
  joined into a word inside an `if` only the even lanes take came out as the even lane's half twice (0 dB, every
  other stage exact). Shuffle while both lanes run, store under the mask.
- A group reduction by lane shuffles needs the whole group in or out of the branch it runs in: put the
  quantization of a 32- or 128-group under conditions that are uniform over its threads (a task's part, a count
  that is a multiple of the group).
- 4-bit inputs make of a last-bit difference in the experts' input a whole E2M1 step: a launch whose stages
  each equal torch on the launch's own intermediates still reads 15-20 dB against the reference at the layer's
  output. Take the bound from the route op of the same stretch, and state the measured figure beside it.
- A copy of the checkout on shared storage keeps every schema file ever pushed: a changed kernel has a new
  file name, the old file stays beside it, and `validate` reports it (`schema_invalid` once the contract moved,
  a second kernel for the scenario otherwise). The first run of the port here failed on two such files and on
  nothing else. Push a list of the build's files and drop the others.
- A dispatch key computed by hand needs the call as the api function forms it: every parameter of the contract,
  at its default where the caller passes none (an allocated output is `None`). A call short of one keys as
  nothing, which reads like a contract mismatch and is not one.

## A second checkpoint format on a launch AKLR has

GLM-5.2's Quark MXFP4 checkpoint on GLM-5.3's FP8 launch. The architecture and the config are the FP8
checkpoint's; the tensors are not: the experts are MXFP4 (E2M1 bytes, an E8M0 code a row and 32 values), every
other linear the launch reads as block FP8 is plain bf16, and the norms, w_kc and w_vc, the pools and the tables
are as on FP8. How it went, in the order that worked:

1. **A table of every tensor the launch reads on both checkpoints** (attribute path, shape, dtype, layout, who
   computes with it in the framework's own path, where the input is rounded), and of the launch's stages against
   it: which bake the format in (15 of 23 here) and which do not care.
2. **Every stage reads the checkpoint's own tensors, in the arithmetic the framework runs on them.** The
   experts: MXFP4 weights as the framework holds them, their inputs quantized to MXFP4 per 1 x 32 by aiter's
   rule, both operands' scale codes handed to the MFMA. The other linears: bf16, row-major, no scale. The
   first build here took the short way for those, as sgl-amd-mono does: the spec copied each bf16 matrix to
   block FP8 at build (2.7 GiB a rank) and the attention's stages stayed. It served and was fast (the table
   below), and the cold review stopped it, rightly:
   - a spec converts only where nothing is lost (main refuses a router that is not exact in bf16); a block-FP8
     copy puts a linear's output 29 dB from the bf16 one, on three linears a layer;
   - the op's baseline and reference were then the FP8 linears', not the layer the framework runs on this
     checkpoint: the recorded speedup is against another path, and the accuracy check says nothing about the
     distance to the checkpoint's own layer;
   - the prefill still runs the bf16 linears: decode queries made through the copies read KV rows and index
     keys written without them.
   A copy is a way to size a launch in an afternoon, not a kernel to ship: the stages that bake a storage in
   are the port. Here that was one module of 130 lines (a GEMV on row-major bf16 weights over the 16x16x32
   MFMA, with the launch's own LM head as the pattern, and the inputs' stores without their quantization) and
   twenty replacements; it passed accuracy on its first run on the GPUs.
3. **Contracts derived, not cloned**: a function takes the FP8 op's contract and returns it with the experts'
   four tensors, their axes, layouts and detect facts replaced, the stream's bound the route op's of the same
   stretch (`deepseek_v2_mxfp4_moe`). New contract ids: one tensor's dtypes cannot mix 4-bit and wider. The
   reference is the FP8 layer's with the MoE swapped for the route op's reference, the baseline likewise.
4. **The kernel as a table of exact replacements** over the sources of main's launch (taken from its schema
   file), each with the count it must match, and one new module for the format's helpers: main's next version
   of the launch is one rerun. 29 replacements and 180 lines of helpers here.
5. **In two steps that each serve**: the narrow rows' stages first (1-4 rows), the entry refusing the rest;
   then the wide rows'. The spec serves each layer kind at the widths its op has, so the first step is already
   a server to measure, and the second step's helpers are the first's with a window.
6. **The spec**: the layer kind by the experts' scheme; the config gate by the checkpoint's quantization
   config, as upstream reads it; what was not served stays refused (speculative decoding: the draft layer's
   experts are bf16 on this checkpoint). The dense layers run the FP8 op on their copies.
7. **Before any GPU time, the spec on a stand-in of a rank's layers at real shapes, on the CPU**: the kinds,
   no reason against them, the copy against its weight, and each kind's call keyed against its schema's points
   at every row count. One minute; it is the check `validate` cannot make, since `validate` draws its own
   inputs.
8. **What the bound still sees, on the CPU, before it is trusted**: run the contract's own reference with one
   term dropped or halved at a time (the attention, the residual, the MoE, one scale code in four) and read
   the SQNR against the bound. Here the stream's bound was the route op's 10 dB and the experts' scales were
   drawn as that op draws them, which made the MoE's term 13 to 22 times the stream: the layer without its
   attention still read 40-52 dB and without its residual 22-27 dB. A layer op's bound has to hold every term:
   draw the terms at the sizes that make it (the MoE at a tenth of the stream keeps the stream's 30 dB bound
   and holds the MoE to 10 dB). Then read the kernel's margin under it from the measured SQNR: at a fifth of
   the stream the launch passed by 1.3 dB, which the next compiler release could take; at a tenth, by 7 dB.
   The sizes are the scenario's: the group's sum of the MoE grows with the ranks, so a ratio set on one rank
   is 2.8 times that at TP8.
9. **On the GPUs**: accuracy, timing, the two arms; then the measured SQNR of every workload from a copy of
   the checkout whose contract bounds the stream at 300 dB (the report then states each figure). When a first
   run reads 0 dB: reference variants behind an environment switch (zero or shared weights, no activation
   rounding) to see which stage, a one-GPU test of the format's helpers against torch, and a hook that reads
   the launch's mailboxes back after it ran. The first two put the fault outside the helpers in minutes; the
   third named the stage.

The port that reads bf16 (`glm53_moe_layer_mxfp4`, `glm53_moe_index_layer_mxfp4` and `glm53_dense_index_layer_bf16`)
was built and measured but is not in AKLR, which holds the FP8 launch's `glm53_moe_layer`, `glm53_moe_index_layer`
and `glm53_dense_index_layer`: what follows is the record, not code to open. On eight MI355X, validate's clock,
against the layer SGLang runs on this checkpoint:

| Op | The launch at 1-8 rows, us | SGLang's layer, us | Ratio | SQNR, dB (bound) |
|---|---|---|---|---|
| `glm53_moe_layer_mxfp4` | 52.4 - 94.0 | 132 - 158 | 2.8 - 1.5 | 37.1 - 38.8 (30) |
| `glm53_moe_index_layer_mxfp4` | 75.5 - 133.2 | 156 - 198 | 2.2 - 1.5 | 34.7 - 38.5 (25) |
| `glm53_dense_index_layer_bf16` | 77.2 - 135.9 | 137 - 177 | 1.9 - 1.3 | 45.4 - 46.3 (30) |

32 workloads pass under the FP8 layers' own bounds. Served, every decoder layer one launch (same recipe, one
node, both arms on it), median time per token in ms and tokens a second:

| Requests | AKLR's routes | AKLR's monokernel | Change | tok/s, routes | tok/s, monokernel |
|---|---|---|---|---|---|
| 1 | 6.40 | 4.42 | -30.9% | 149.1 | 213.5 (+43.2%) |
| 2 | 6.65 | 4.87 | -26.8% | 276.0 | 371.8 (+34.7%) |
| 4 | 7.37 | 5.59 | -24.2% | 469.7 | 609.8 (+29.8%) |
| 8 | 8.28 | 7.50 | -9.3% | 759.6 | 852.7 (+12.3%) |

No weight is copied (the build holds 0.6 GiB where the copies held 3.2). The bf16 weights are twice the bytes
of the FP8 copies: 6 us a layer, 0.45 ms of a step, the price of the checkpoint's own arithmetic. The three
dense layers as launches are worth 2% of the step (the first served run left them to SGLang: 4.51 ms at one
request).

The copy variant's figures, for the comparison (not a kernel to ship, by step 2). On eight MI355X, validate's
clock: `glm53_moe_layer_mxfp4` 46.6 / 51.5 / 56.6 / 61.6 / 71.4 / 76.5 / 84.8 /
86.1 us at 1-8 rows against SGLang's layer at 143-190 us (3.3x to 2.0x; the FP8 launch reads 48.7 us at one
row); `glm53_moe_index_layer_mxfp4` 67-126 us (4.2x to 2.0x). 20 workloads pass, at 15-20 dB. Served on the
daily recipe (the image's own AITER, FlyDSL 0.4.0, one node, container and checkout, no profiler windows; the
arms differ by `--enable-amd-monokernel`), median time per token in ms and tokens a second:

| Requests | AKLR's routes | AKLR's monokernel | Change | tok/s, routes | tok/s, monokernel |
|---|---|---|---|---|---|
| 1 | 6.42 | 3.86 | -39.9% | 148.7 | 242.4 (+63.0%) |
| 2 | 6.68 | 4.28 | -35.9% | 275.1 | 417.4 (+51.8%) |
| 4 | 7.39 | 5.04 | -31.8% | 468.7 | 664.7 (+41.8%) |
| 8 | 8.31 | 6.88 | -17.2% | 757.9 | 913.5 (+20.5%) |

With the narrow rows alone served, 8 requests read 7.76 ms (-6.6%): a step of 8 requests is not always 8 rows.
The sizing run with sgl-amd-mono's launch had said 3.70 / 3.73 / 7.20 ms at 1 / 2 / 8 requests: the size was
right, and a launch already in AKLR was the shorter way to it than carrying a second one. Both are the copy's
arithmetic in the attention.

## Kimi-K3

The layer from o_proj on as one launch a rank, `kimik3_post_attn`: o_proj and the group's sum, the MLP side's
attention-residual read, the latent MoE, the group's sums; 1-8 rows at TP8, under TP8 + DCP8 with DSpark (the
attention stays SGLang's and AKLR's routes'). The kernel is sgl-amd-mono's (16 files, 5,326 lines), carried with
three changes of the kinds above; a second variant changes the routed experts' inputs from MXFP4, upstream's, to
MXFP8, the recipe's (90 lines). On eight MI355X, validate's clock:

| Rows | The launch, us (MXFP4 inputs) | (MXFP8 inputs) | SGLang's stretch, us | Ratio |
|---|---|---|---|---|
| 1 | 58.5 | 59.0 | 124.5 | 2.18 |
| 2 | 63.3 | 64.3 | 141.1 | 2.29 |
| 4 | 74.7 | 77.1 | 155.6 | 2.10 |
| 8 | 99.2 | 105.2 | 184.6 | 1.85 |

All 15 layer variants pass accuracy against the reference in both variants. The launch is about 52 us plus
0.39 us a distinct expert (2.06 MB of weights each on a rank).

The first serving arms of this launch ran in the image's own AITER on the morning's main and read 21.4 ms a
token at one request for AKLR's routes, where the daily recipe's stack and that day's main read 17.8 ms: the
launch looked twice as good as it is (14.6% and, with the second launch, 23.3%). The figures below are the
recipe's.

The KDA layers' front as a second launch, `kimik3_kda_front`, one rank's own: the attention side's
attention-residual read, the two in-projection weights SGLang 0.5.23 holds (upstream's launch wants them merged),
f_b, the causal convolution, the gated delta rule over the request's 8 draft tokens in ReplaySSM ring mode and the
gated output norm; eight of SGLang's launches. It reads and writes SGLang's own pools (the convolution's state
and windows, the rings), where upstream kept a buffer of its own that a step-wide hook staged and handed back,
which an op cannot have. 12 files, 2,959 lines carried; the new arguments ride the launch's unused ones, so its
signature lists stay. On MI355X, validate's clock, 8 rows: 34.4-36.9 us against SGLang's 62.9-71.4 us (1.80-2.01x);
the 15 layer variants pass, the layer's output at 53 dB at the least and the written pools at 83 dB.

Served with both launches on the daily recipe (stack AITER and FlyDSL 0.5.0, main with its measured values, one
node, container and checkout, no profiler windows; the arms differ by `--enable-amd-monokernel`), median time
per token, ms:

| Requests | AKLR's routes | + both launches | Change | tok/s, routes | tok/s, launches |
|---|---|---|---|---|---|
| 1 | 17.76 | 15.58 | -12.3% | 194.5 | 233.4 |
| 2 | 19.40 | 19.51 | +0.6% | 362.6 | 363.8 |
| 8 | 30.45 | 30.48 | +0.1% | 785.9 | 774.6 |
| 16 | 39.46 | 39.54 | +0.2% | 1020.8 | 1008.8 |
| 48 | 76.09 | 76.23 | +0.2% | 1246.3 | 1257.4 |

- The two launches take 2.2 ms off a one-request step, over 92 and 67 layers: today's routes already run most
  of both stretches as fused ops, so a launch returns far less than the bench's 85 us and 31 us a layer against
  SGLang without them.
- Nothing moves from 2 requests on: the launches stop at 8 rows, one request's draft block. A launch capped at
  one request pays at one request; price it on the daily list's concurrencies, not on the bench.
- Throughput at one request reads +20%, of which the accepted draft length's draw is 7 points (3.49 against
  3.73 tokens a step): compare arms of a speculative model by the time per token.
- The spec takes the front only where the stream entering the layer is written (the first covered layer's
  still owes the dense layer's sum) and AKLR serves the op; elsewhere SGLang's attention runs and hands
  o_proj's input over. What is left at 8 rows: the 24 full-attention layers' attention (with the DCP
  exchange), the embedding, the head and the draft model.
- For scale: the whole decode and draft step of DeepSeek-V4.1 vendored from the same upstream (PR #432, a spec
  without contracts) reads +58.5% throughput at one request at TP4; GLM-5.3's whole layer (PR #355) 53% less time per
  token at one request (3.21 -> 1.52 ms; on GLM-5.2 FP8 its launches took 44%). Two launches of a layer whose
  attention stays the framework's return a quarter of that.
