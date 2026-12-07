# The tools, step by step: what each does and where it stops

Four from-zero tests (12-06/07: Qwen3.8-Flash-Next on one GPU, DeepSeek-V4.1-Flash at TP4 on SGLang and at TP2 on
vLLM, GLM-5.2 at TP8) ran the whole method with these tools. An agent with only the skill went from a bare node to a served A/B in 1.5-2
hours. What follows is what each step's tool does and what it still leaves to you.

## On the node (`harness/scripts/fuse_kernel/gpu_task.sh`, `serve_trace.sh`)

| Step | Command | Leaves to you |
|---|---|---|
| the checkout | a tree that holds the model's recipe and its plugin route (e2e.yaml's entry, the model's MoE block) | a tree older than the model's PRs serves another route, or has no recipe: check before the first lock |
| a container on the job's cards | `gpu_task.sh box --name C --image IMG@sha256:... --work W --gpu N[,M] --tree T` | nothing; it maps only those cards (rocm-smi lists them alone), installs AKLR's stack, tags a git-less tree `base` |
| the weights | `gpu_task.sh weights --work W --src <hub snapshot>` (24 copies at once) | pick the revision e2e.yaml names |
| one GPU task | `gpu_task.sh run --name C --work W --gpu N --tag T [--recipe R] -- CMD`, then `poll`, `keep` | one lock a task, under 15 minutes; never chain them; the lock is the gpu-share skill's `gpulock` (on PATH, or `GPULOCK=<its command>`) |
| a served trace a concurrency | `run ... -- bash serve_trace.sh --recipe R --model M --out O --client <inferencex-e2e> --conc <e2e.yaml's>` | on vLLM the window is a time: --steps times the plain pass's median ITL (1-10 s); warm the caches once with one concurrency (a cold TP4 start: 631 s); a server whose cold start alone outlasts the lock (DeepSeek-V4.1 on vLLM 0.34 at TP2: about 15 minutes of weight loading, bound by the CPU work on each shard, not the disk: 120 cores busy, no NVMe reads) needs a longer lock from the card's owner: the start's progress lines tell where a cut one stood |
| an arm | `serve_trace.sh ... --profile 0 [--env AKLR_MEASURED_DIR=<validate's files>]` | the base arms' spread on the same node |
| serving's own inputs | `serve_trace.sh ... --capture "<contract regex>;<calls a point>;<dir>"` (eager, 64 tokens) | copy the directory off the node before it goes; it records an op none of whose files is measured too (every call `not_measured`); an eager first request builds the framework's JIT modules (aiter's module_moe_asm: minutes), so start once with graphs (`--conc 1 --profile 0`) to build them first; tensors under FK_CAPTURE_MAX_MB (64) are kept each call (Qwen3.8: 46 calls, 4.4 GB) |
| the launch census | `run ... -- python3 -m fuse_kernel census --under a,b --served <server.log> --out F` | nothing; an unfinished census is named by every reader |

## On the CPU (from the checkout's root, `PYTHONPATH=harness/scripts`)

| Step | Command | Leaves to you |
|---|---|---|
| steps 1-5 a concurrency | `survey.sh --runs <serve_trace output> --census F --tree T --out O [--catalogue C]` | read the summary; without a catalogue it drafts one (kinds only) |
| a catalogue for a new model | `fuse_kernel catalogue <every concurrency's trace> --census F [--base old] --out C` | confirm kinds near the tracer floor; fill `floors_todo` (GEMM floors come computed from their scenarios) |
| who serves each point | `fuse_kernel served LOG --tree T [--measured DIR]` | nothing |
| a stretch's price | `fuse_kernel stretch TRACE --kernels a,*,b,...,c` | name the stretch |
| a step's change | `fuse_kernel diff --before ... --after ...` | nothing |

## On one GPU, for a candidate

| Step | Command | Leaves to you |
|---|---|---|
| variants | `fuse_kernel sweep --schema F --set NAME=A|B --set TABLE=@file --out D` | a function body is edited by hand |
| right, launches, both clocks | `fuse_kernel opcheck --schema F --kernel $(cat D/list) --cold 16 [--repeat 3] [--served-trace TR] [--inputs DIR]` | `--served-trace` warns when the baseline is not serving's path; `--inputs` times serving's own inputs |
| stress | `fuse_kernel stress --schema F --kernel D --axis A --rows ...` (or `opcheck --stress N`) | nothing; it runs without the kernel tracer, which drops a stream's CU mask |
| coverage | `opcheck --also all --json R`, `fuse_kernel listing R`, `fuse_kernel relist R --root T [--apply]` | an input-bound kernel (MoE, top-k, routing, sparse) is listed only from an `--inputs` audit |
| a scenario with no file (a coverage gap) | `fuse_kernel rescenario --schema <a neighbour's file> --set AXIS=V --rows ... --out F` (or `--capture DIR`) | the kernel must read its shapes from its inputs: opcheck names the rows where no committed kernel is right (Qwen3.8's MoE files of 4096/256 re-aimed at the served 2560/768: wrong or refused at every row), which a listing cannot fix: a new kernel |
| validate | `python -m aklr validate --base base --validators audit,bench <files>` | both readings (alone, after a costlier warm-up file) |

## Where the tools still stop
- **Floors of input-bound ops** need serving's counts: `fuse_kernel hits --inputs <capture>` gives the experts a MoE
  call reads a row count (from its ids, or the plain top-k of its router logits) as a floor's `experts_hit`, and
  `--lengths` the keys an attention call reads a row. Both read only calls that reach an AKLR op: an attention no
  op routes (vLLM's sparse MLA on DeepSeek-V4.1) has no capture and no length; its floor stays open. Qwen3.8-Flash-Next (12-07, top-10 of 512): 36 rows read 113 experts,
  where uniform routing reads about 258; 122 rows 270 against about 467.
- **The floor's fixed parts** (1.6 us a launch, 2.5 us of spread) overstate some kernels: `gaps` says so, with the
  bytes alone.
- **Kernel names that change with the row count** (GLM-5.2's MoE stages at 1-2 rows and at 8) need floors and
  segment patterns for each.
- **A census stand-in** (a served scenario with no file runs its contract's closest file) can run another kernel
  for one stage of a multi-kernel op (DeepSeek-V4.1's fused_moe on vLLM: moe1 found, gemm2_a4w4 not): `gaps` marks
  such a kernel, launched next to the op's own as often, `coverage?` with the op named, not `new op`.
- **A served call the contract does not describe** (vLLM's fused_moe on DeepSeek-V4.1: 2-D scales padded from 36
  blocks to 40, the contract's 3-D 36) cannot be timed with `--inputs`: `rescenario --capture` and `opcheck
  --inputs` name the mismatch; that is the op's owner's, report it.
