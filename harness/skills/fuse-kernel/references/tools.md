# The tools, step by step: what each does and where it stops

Four from-zero tests (12-06/07: Qwen3.8-Flash-Next on one GPU, DeepSeek-V4.1-Flash at TP4 on SGLang and at TP2 on
vLLM, GLM-5.2 at TP8) ran the whole method with these tools, and a fifth the served-input audit end to end. An agent with only the skill went from a bare node to a served A/B in 1.5-2
hours. What follows is what each step's tool does and what it still leaves to you. The daily e2e's models, their
weights' revisions and concurrencies are in `benchmarks/perf/e2e_perf/e2e.yaml`, their recipes under
`benchmarks/perf/e2e_perf/recipes/`; its client is InferenceX's `inferencex-e2e` directory (`infx.bench_serving`),
a checkout copied to the node.

## On the node (`harness/scripts/fuse_kernel/gpu_task.sh`, `serve_trace.sh`)

Put the checkout (with its `harness/scripts`) under WORK and run that copy's `gpu_task.sh`: the box mounts WORK
(and /shared_nfs) only, and a task starts in its `--tree`, so the commands below name the tools by their path in
the tree (`bash harness/scripts/fuse_kernel/serve_trace.sh`).

| Step | Command | Leaves to you |
|---|---|---|
| the checkout | a tree that holds the model's recipe and its plugin route (e2e.yaml's entry, the model's MoE block) | a tree older than the model's PRs serves another route, or has no recipe: check before the first lock |
| a container on the job's cards | `gpu_task.sh box --name C --image IMG@sha256:... --work W --gpu N[,M] --tree T --recipe R [--memory 1900g]` (AKLR installed on the recipe's serving AITER, its `aiter` key, and its framework; without `--recipe` the image's own AITER and `--framework`, sglang by default (every box ran stack.json's AITER before, not the recipe's); the framework's AKLR stack: the default is sglang, and a vLLM model needs `--framework vllm`) (the cap of the daily CI pod: a vLLM recipe with CPU KV offload, Kimi-K3's, filled the bare node and its first prefill stalled for minutes; on a running box, `docker update --memory 1900g --memory-swap 1900g C`) | nothing; it maps the job's cards (on a job that sees every card, --gpu's alone, and rocm-smi lists them alone), installs AKLR's stack, tags a git-less tree `base`; an image not on the node is named, not pulled (docker run would pull tens of GB with no time limit): pull it first with `timeout 1800 docker pull IMG@sha256:...` where the node's owner agrees |
| the weights | `gpu_task.sh weights --work W --src <hub snapshot>` (24 copies at once; each source file leaves the page cache once copied) | pick the revision e2e.yaml names; a recipe's other hub models (a speculative draft: Kimi-K3's DSpark) are copied the same way, and serve_trace takes their hub names to these copies (the container is offline; it names one with no copy); weights already on the node in another's directory are not copied: `box --ro DIR` mounts it read-only, and `serve_trace --hub $W/models` finds a draft copied into yours |
| the weights in the page cache | `gpu_task.sh warm --model W/models/<hub dir> [--readers 48]` (on the host, no card, no lock: Kimi-K3's 1.5 TB in about 2 minutes) | it says how much of them the cache holds, and warns under 90%: the load reads the rest cold (read under the lock, Kimi-K3's weights kept 8 cards idle 21 minutes) |
| the node at a glance | `gpu_task.sh look [--name C] [--work W]` (read only) | read it before each lock: take one only beside fillers or nothing (a measured arm next to a build or a parse reads wrong), and never while someone waits |
| one GPU task | `gpu_task.sh run --name C --work W --gpu N[,M...] --tag T --tree T --recipe R [--minutes 15] -- CMD` (a server of TP n locks its n cards; without `--tree` the task starts in WORK), then `poll --work W --tag T`, `keep --work W --tag T --to D [--tree T]`; `stop --name C --work W --tag T` ends it early (the lock comes back as on a normal end; a task still waiting for its lock: the wait ends, no `--name` needed); `cpu --name C --work W --tag T [--tree T] -- CMD` runs with no card and no lock | one lock a task, 15 minutes by default (a cold server start's first lock: `--minutes 30` or more, below); never chain them; the lock is asked for at `run`, not at `box`: when a slot opens, start `box` and `run` together (the task waits in its lock for a box still being built, 10 minutes at most), or build the box before; another owner's lock taken in the 2 minutes a box takes queued a one-card check behind it, twice in an afternoon; the lock is the gpu-share skill's `gpulock` (on PATH, or `GPULOCK=<its command>`) |
| a served trace a concurrency | `run ... -- bash harness/scripts/fuse_kernel/serve_trace.sh --recipe R --model M --out O --client <inferencex-e2e> --conc <e2e.yaml's>` | on vLLM the window is a time: --steps times a step, the plain pass's median ITL over the steps a streamed chunk spans (the recipe's `--stream-interval` over the acceptance length), 1-10 s; warm the caches once with one concurrency (DeepSeek-V4.1 on SGLang at TP4: 631 s cold, 301 s warm; Kimi-K3 SGLang TP8: 22.4 minutes cold, 8 of them reading 1.5 TB of weights no page cache held and 11-14 capturing graphs and building aiter's JIT modules, then 3.9 minutes warm: give the first lock 30 minutes, later ones the concurrencies' own time; Kimi-K3 on vLLM TP8: 1793 s cold, its weights read through mmap at 17 s a shard; 3039 s on a fresh node, no JIT cache: weights 21.5 minutes, KV planning 6, 96 graph sizes at 9.5 s each, then 6 minutes at 0% GPU, each rank's 209 GB of CPU KV offload taken (serve_trace drops the model's files from the page cache once every rank has loaded, for what the recipe pins: with them left, 230 GiB stayed free, pages kept migrating, and c48's window held a 102 s all-reduce); 631 s with them in the page cache, which `gpu_task.sh warm` fills before the lock (`--warm 48` does it under the lock) and then says how much of them the cache holds: under 90% it warns, and the load reads the rest cold (on a 2.75 TB node, kernel 6.5, kswapd took back a terabyte of the warm read and left 1.5 TB free: 35% held, the load at cold speed); a server whose cold start alone outlasts the lock (DeepSeek-V4.1 on vLLM 0.34 at TP2: about 15 minutes of weight loading, bound by the CPU work on each shard, not the disk: 120 cores busy, no NVMe reads) needs a longer lock from the card's owner: the start's progress lines tell where a cut one stood |
| an arm | `serve_trace.sh ... --profile 0 --prompts daily [--env AKLR_MEASURED_DIR=<validate's files>]` (the daily e2e's count, max(10 x C, 100) requests after 2 x C warm-ups; the default 2 x C is a step time, not an arm's number) | the base arms' spread on the same node |
| serving's own inputs | `serve_trace.sh ... --capture "<contract regex>;<calls a point>;<dir>"` (eager, 64 tokens) | copy the directory off the node before it goes; it records an op none of whose files is measured too (every call `not_measured`); an eager first request builds the framework's JIT modules (aiter's module_moe_asm: minutes), so start once with graphs (`--conc 1 --profile 0`) to build them first; tensors under FK_CAPTURE_MAX_MB (64) are kept, each once (a weight's scales: later calls name the file that holds them) |
| the launch census | `run ... -- python3 -m fuse_kernel census --under aklr/plugins --served <server.log> --rows <each concurrency's rows> --out F` (only the scenarios the log names; `--rows` adds the listed workloads nearest the served rows, as a framework swaps a baseline's kernels by rows: Kimi-K3 vLLM's kda_core baseline runs wvSplitK at 5 rows, Triton's GEMM at 10-40, hgemm_bf16 from 45); `--shard I/N` takes every Nth schema from I, one card each, and the shards' files joined (`cat`) are one census (Kimi-K3 vLLM's 353 schemas: about 20 minutes on one card) | nothing; an unfinished census, or shard, is named by every reader |

## On the CPU (from the checkout's root, `PYTHONPATH=harness/scripts`)

| Step | Command | Leaves to you |
|---|---|---|
| steps 1-5 a concurrency | `survey.sh --runs <serve_trace output> [--census F] --tree T --out O [--catalogue C]` | read the summary: its first table is every concurrency at once (a kernel family under one owner, its sites summed, by its mean adjusted gap over the concurrencies; a site whose floor names a scenario is one row by that scenario, `gemm/hgemm_bf16 [gemm_n7168_k3584]`, since one GEMM can take another family and owner at another concurrency; an op whose kernel is built per row count, several rows, follows summed in one row (Kimi-K3 SGLang's latent MoE front: 11 rows, 4.3% of the step together, first, where the first single row is 2.0%); then the ops that fell back at a level, the framework's kernels in their place by their share (Kimi-K3's MoE at 48 requests, 384 rows, no kernel listed: 35% of SGLang's step, 38% of vLLM's, a "-" in the gap rows); the floorless sites after it by their share with no other kernel running, a site wholly beside another stream asking for no floor), what to take first when the daily score is all of them (two captures of Kimi-K3's vLLM recipe on two nodes, one census, ranked the same first five within 0.05 points of the step), and a concurrency's own table follows; the optimization book in T (`--book`, by default T) floors from its roofline the GEMM sites an AKLR gemm schema serves and the catalogue does not (Kimi-K3 SGLang's floorless gemm sites: 3.5% of the step without it, 1.5% with it); without a catalogue it drafts one (kinds only); its rows are the requests times the verify's tokens, and `gaps` says when the log traces no point at those rows (a server pads a verify to a graph's size): rerun gaps with the log's, and it names the served kernels no schema file under T holds (another checkout than the server ran: their sites read no owner) |
| a catalogue for a new model | `fuse_kernel catalogue <every concurrency's trace> --census F [--base old] --out C` | confirm kinds near the tracer floor; fill `floors_todo` (GEMM floors come computed from their scenarios) |
| who serves each point | `fuse_kernel served LOG --tree T [--measured DIR]` | nothing |
| a stretch's price | `fuse_kernel stretch TRACE --kernels a,*,b,...,c` | name the stretch |
| a step's change | `fuse_kernel diff --before ... --after ...` | nothing |

## On one GPU, for a candidate

| Step | Command | Leaves to you |
|---|---|---|
| variants | `fuse_kernel sweep --schema F --set 'NAME=A\|B' --set TABLE=@file --out D` (several tables: `--set 'TABLE=@a.py|b.py'`, one @ for them all) | a function body is edited by hand |
| right, launches, both clocks | `fuse_kernel opcheck --schema F --kernel $(cat D/list) --cold 16 [--repeat 3] [--served-trace TR] [--inputs DIR]` | `--served-trace` warns when the baseline is not serving's path; `--inputs` times serving's own inputs; --cold is cut to the sets that pass 1 GiB and fit half the card (Kimi-K3's MLA decode, a 9 GiB KV pool a set: 2), and a contender out of memory reads UNMEASURED, which decides no row (it read "no committed kernel is right" at every row before); the row axis is the one the file varies, or of several varied together the first of n_tokens, batch, m (`--axis` names another), and a row no file lists is left out where other axes vary with it; the other axes of a row are the files' points, not serving's (Kimi-K3's MLA decode files list 7500 keys a request, serving reads about 1.1K: 8K context over DCP 8): `--set n_indices=1100*batch --set n_offsets=batch+1` times every row there (integer arithmetic of the row's axes; timings only, no listing or relist reads those records; the MLA incumbent read 27.7 / 36.8 / 56.3 us at 8 / 16 / 48 requests so, 65.3 / 110.0 / 295.7 at its file's points), or `--inputs` on a capture; `served --tree`'s n_indices is the index buffer's capacity (96 x 1M), not the keys a call reads; a committed kernel runs only within the rows its file lists (past them Kimi-K3's MLA file of batch 1-2 faulted the GPU and took the process; `--past-range` runs them anyway, and then `--json` keeps the rows before and `fuse_kernel listing R` names the contender it died in); a row a file lists with no measurement awaits the measuring bot, not a relist |
| stress | `fuse_kernel stress --schema F --kernel D --axis A --rows ...` (or `opcheck --stress N`) | nothing; it runs without the kernel tracer, which drops a stream's CU mask |
| coverage | `opcheck --also all --json R`, `fuse_kernel listing R`, `fuse_kernel relist R --root T [--apply]`; `gaps ... --opcheck R` then reads `no kernel` where no committed file is right and 1.05x faster at the site's rows (Kimi-K3's gemm_n7168_k3584 at 128: 1.02x validate, 0.91x replay: a new kernel, not a listing); a row past every file's own rows is not timed and is named apart (`--past-range` times it, at the risk of a GPU fault) | an input-bound kernel (MoE, top-k, routing, sparse) is listed only from an `--inputs` audit; a site of a contract with several shapes (gemm) is settled only where its floor names its `scenario`; on served inputs the listing also names a row whose listed kernel is wrong there, or slower than the baseline (its file's speedup is the contract's inputs'): serving runs it, and relist leaves the row to you |
| a scenario with no file (a coverage gap) | `fuse_kernel rescenario --schema <a neighbour's file> --set AXIS=V --rows ... --out F` (or `--capture DIR`) | the kernel must read its shapes from its inputs: opcheck names the rows where no committed kernel is right (Qwen3.8's MoE files of 4096/256 re-aimed at the served 2560/768: wrong or refused at every row), which a listing cannot fix: a new kernel |
| a variant as a file | `fuse_kernel adopt --schema <the committed file> --kernel D --rows R` (axes that vary with the rows, Kimi-K3's kda_core: `--workload n_seqs=2,n_tokens=10,n_slots=11`, repeated) | nothing: it writes the committed file with the variant's sources and only rows R, unmeasured, named as AKLR names it, beside the committed one (which goes on serving its rows); a variant identical to the committed kernel is a listing (`relist`) |
| validate | `python -m aklr validate --base base --validators audit,bench <files>` | both readings (alone, after a costlier warm-up file); validate benches only files new or changed against `--base`, so a committed file named first as the warm-up is not run and both readings are the "alone" one (Kimi-K3, 12-07): warm up with a copy of a costlier committed file saved as a new file |

## One model from zero, in order

What ran Kimi-K3 from a bare node to a served A/B on SGLang and on vLLM (12-07, 12-08), with the flags whose absence
cost a lock. On the node host, `GPULOCK` set (gpulock's command where it is not on PATH) and `GPULOCK_OWNER` (the name
others see in its status: `fuse-kernel` by default), the checkout `T` under the work directory `W`:

```bash
F=$T/harness/scripts/fuse_kernel; R=$T/benchmarks/perf/e2e_perf/recipes/<family>/mi355x/<framework>/serving.<model>.json
# a container and the weights, no lock: the daily image by digest (stack.json), the recipe's AITER, the CI pod's memory
bash $F/gpu_task.sh box --name C --image <image@sha256:...> --work $W --gpu 0,1,2,3,4,5,6,7 --tree $T \
  --recipe $R --memory 1900g
bash $F/gpu_task.sh weights --work $W --src <hub snapshot at e2e.yaml's revision>
# a recipe's draft is pinned by name only (e2e.yaml pins the model's revision): copy the hub snapshot of exactly that
# name (Kimi-K3 SGLang's RadixArk/Kimi-K3-DSpark; vLLM's recipe takes Inferact/Kimi-K3-DSpark, another model)
# (weights already on the node in another's directory D: no copy; box --ro D mounts it read-only, serve with
#  --model D/<hub dir>, a draft missing beside it copied by `weights` into $W/models and found with serve_trace --hub $W/models)
# the weights into the page cache, before the lock (the cards free while 1.5 TB is read): it says what the cache holds
# right before the lock: a server beside it can take the pages back meanwhile (Kimi-K3 on SGLang, 12-08: 81% held at
# the warm, 22% twenty minutes later beside a vLLM server pinning 1.8 TB, and its start read 1.5 TB cold, 22 minutes);
# serve_trace counts it again before it starts the server and warns under 90%: stop there, warm again, take a new lock
bash $F/gpu_task.sh warm --model $W/models/<hub dir, models--org--name>
# every daily concurrency's trace in one lock where the node is yours: a cold start takes 30-50 minutes on a fresh
# node, about 10 with the weights cached and the JIT caches under W built. On a node others measure on, where a
# lock lasts 15 minutes: one lock a server start, --conc 1 first (a cut cold start leaves its JIT modules in W's
# cache, so the next starts warm, about 4 minutes), then two concurrencies a lock, the lock released between.
# A start that alone fills a lock needs a longer one from whoever hands out the cards: Kimi-K3 SGLang with the
# weights cached took 13 minutes (75 s of weights, 10 of aiter JIT and graph capture), its 5 levels 10 more: one
# 40-minute lock between others' arms, taken with run --turn (the hand-out is the queue). The lock's owner is
# GPULOCK_OWNER (default fuse-kernel), its command GPULOCK where gpulock is not on PATH
bash $F/gpu_task.sh run --name C --work $W --gpu 0,1,2,3,4,5,6,7 --tag t1 --tree $T --recipe $R --minutes 90 -- \
  bash harness/scripts/fuse_kernel/serve_trace.sh --recipe $R --model $W/models/<hub dir, models--org--name> --out $W/run1 \
  --client <inferencex-e2e> --conc <e2e.yaml's>
#   each concurrency prints "cN window: K decode steps ...": capture again one it warns about (too few steps, or a
#   kernel of two median steps or more: a stall under the profiler)
# the launch census at the rows serving ran (requests x verify tokens, every concurrency), a shard a card
for i in 0 1 2 3 4 5 6 7; do
  bash $F/gpu_task.sh run --name C --work $W --gpu $i --tag census$i --tree $T --recipe $R --minutes 15 -- \
    python3 -m fuse_kernel census --under aklr/plugins --served $W/run1/server.log --rows <r1,r2,...> \
    --shard $i/8 --out $W/census.$i.jsonl
done
# when every census<i> polls done: cat $W/census.[0-7].jsonl > $W/census.jsonl
# steps 1, 3 and 4 on the CPU, after copying run1 and the census off the node
# --catalogue: references/models/<model>[_<framework>].catalogue.json, the framework's own where there is one
# (Kimi-K3 on vLLM: kimi_k3_vllm; on SGLang: kimi_k3); left out, survey drafts one
bash harness/scripts/fuse_kernel/survey.sh --runs run1 --census census.jsonl --tree $T --out survey \
  --catalogue <the model's catalogue> --shepherd 1
# a candidate on one card, back on the node in a lock: opcheck against the served trace (--kernel D the candidate's
# directory; without it the incumbent and the baseline alone), then stress, adopt (a variant), validate
bash $F/gpu_task.sh run --name C --work $W --gpu 0 --tag op1 --tree $T --recipe $R --minutes 15 -- \
  python3 -m fuse_kernel opcheck --schema <file> --kernel <D> --also all --rows <rows> --cold 16 \
  --served-trace <rank 0 trace> --json $W/op.jsonl
# the arms, A then B in one lock, never released between them, the daily e2e's counts
S=harness/scripts/fuse_kernel/serve_trace.sh
bash $F/gpu_task.sh run ... --tag ab --minutes 90 -- bash -c "bash $S ... --profile 0 --prompts daily --out A; \
  bash $S ... --profile 0 --prompts daily --env AKLR_MEASURED_DIR=<validate's files> --out B"
```

## A served model from a bare node, command by command

The section above, shorter, with `look`, an op's captured inputs and the cleanup.
`W` is a work directory on the node's local disk, `T` the checkout copied there (no .git needed), `C` the
container, `R` the recipe in `T`, `M` the model's copy. Everything runs on the node's host; copy `$W/out` off the
node for the CPU half.

```bash
G=$T/harness/scripts/fuse_kernel/gpu_task.sh; S=$T/harness/scripts/fuse_kernel/serve_trace.sh
export GPULOCK='<gpulock command>' GPULOCK_OWNER=<you>
$G look --work $W                                   # who holds which card, the load: before anything heavy
$G weights --work $W --src <hub snapshot at e2e.yaml's revision>
$G weights --work $W --src <snapshot of each other hub model R names>   # a speculative draft
$G box --name C --image <stack.json's image@sha256:...> --work $W --gpu 0,1,...,N-1 --tree $T --recipe R
$G look --name C --work $W                          # both copies done, the box up and idle
# one lock a server's life; the first start compiles: warm it alone, then a profiled concurrency or two a run
$G run --name C --work $W --gpu 0,...,N-1 --tag warm --tree $T --recipe R -- \
  bash $S --recipe R --model $W/models/<M> --out $W/out/warm --client <inferencex-e2e> --conc 1 --profile 0
$G run --name C --work $W --gpu 0,...,N-1 --tag s1 --tree $T --recipe R -- \
  bash $S --recipe R --model $W/models/<M> --out $W/out/s1 --client <inferencex-e2e> --conc 1,8
$G poll --work $W --tag s1
$G run --name C --work $W --gpu 0 --tag census --tree $T --recipe R -- \
  python3 -m fuse_kernel census --served $W/out/s1/server.log --out $W/out/census.jsonl
$G run --name C --work $W --gpu 0,...,N-1 --tag s2 --tree $T --recipe R -- \
  bash $S --recipe R --model $W/models/<M> --out $W/out/s2 --client <inferencex-e2e> --conc 16,48
# an input-bound op's served inputs (its contract from the [aklr op] lines), then its audit on one card
$G run --name C --work $W --gpu 0,...,N-1 --tag cap --tree $T --recipe R -- \
  bash $S --recipe R --model $W/models/<M> --out $W/out/cap --client <inferencex-e2e> --conc 1,8,48 \
  --capture "<contract>;4;$W/cap"
$G run --name C --work $W --gpu 0 --tag op --tree $T --recipe R -- \
  python3 -m fuse_kernel opcheck --schema <its file> --inputs $W/cap --also all --json $W/out/R.jsonl
# leaving: the box, then the directory (root's files through a throwaway container of the image)
docker rm -f C; docker run --rm -v $W:$W --entrypoint rm <image> -rf $W/out $W/cap $W/models $W/cache $W/logs
```

On the CPU, from a checkout's root with `PYTHONPATH=harness/scripts`:

```bash
bash harness/scripts/fuse_kernel/survey.sh --runs out/s1 --census out/census.jsonl --tree . --out ana/s1
python3 -m fuse_kernel hits --inputs cap
python3 -m fuse_kernel listing out/R.jsonl && python3 -m fuse_kernel relist out/R.jsonl --root .
```

Wait between locks while `look` shows someone waiting ("wanted by"); a lock that ends mid-start says in its
log's progress lines which stage it cut.

## Where the tools still stop
- **Floors of input-bound ops** need serving's counts: `fuse_kernel hits --inputs <capture>` gives the experts a MoE
  call reads a row count (from its ids, or the plain top-k of its router logits) as a floor's `experts_hit`, and
  `--lengths` the keys an attention call reads a row. Both read only calls that reach an AKLR op: an attention no
  op routes (vLLM's sparse MLA on DeepSeek-V4.1) has no capture and no length; its floor stays open. Qwen3.8-Flash-Next (12-07, top-10 of 512): 36 rows read 113 experts,
  where uniform routing reads about 258; 122 rows 270 against about 467. Counts at some row counts serve the others: linear
  between two, past the ends the nearest one's share of uniform routing, and such a floor is marked an estimate
  (`(~)` in the across table). Kimi-K3 vLLM's MoE with uniform routing floored at 1.8x its time at 40 rows (102 us
  against 58); with SGLang's counts at 8 and 64 rows, its c48 (240 rows) framework MoE reads 14.7% of the step
  above its floor, an estimate until a capture at 240 rows counts them.
- **A kernel under its floor** (`gaps` says "under its floor", for one over 10% faster than its floor: within that the
  roofs' own spread, a kernel at its floor) has its bytes counted too high, or its experts_hit:
  a floor is the bytes' time, at least a launch's 1.6 us, which a kernel that streams hides (until 12-08 the floor
  added the launch and 2.5 us of tail to the bytes: on Kimi-K3's traces 48 SGLang sites and 47 vLLM sites ran under
  their floors, the AKLR GEMMs at the bytes' time among them, and kernels at 1.5x their bytes read as done).
- **A slow kernel under a launch's floor** (`gaps` says "its floor is a launch's", the across table "a launch's
  floor: an upper bound") moves few bytes and takes long for another reason: a serial recurrence, a wait. Its gap
  counts all but 1.6 us and ranks it too high (Kimi-K3 SGLang's KDA verify, first across the levels at 2.2% of the
  step, already 3.3x its native path): price it by `opcheck` against the native path before taking it.
- **Kernel names that change with the row count** (GLM-5.2's MoE stages at 1-2 rows and at 8) need floors and
  segment patterns for each. A floorless GEMM site where a GEMM floor idle at this level sits after the same kernel
  gets "one at this position for another family": the same op, its backend's kernel changed with the rows (Kimi-K3
  SGLang's KDA in-proj, hgemm_bf16 to 256 rows, hipBLASLt's split-K Cijk at 384): add the family to that floor's
  middle if the shape is the same. Else a floorless site gets its family's floors under other neighbours, the one
  whose scenario is in its raw name first, then those no site of these steps matches, marked (a neighbour the build
  no longer launches: Kimi-K3 SGLang 1.0.0's g_proj and o_proj, keyed around mla_output_gate, after AKLR's DCP
  combine took its place), and such a site is listed from 0.2% of the step.
- **A census stand-in** (a served scenario with no file runs its contract's closest file) can run another kernel
  for one stage of a multi-kernel op (DeepSeek-V4.1's fused_moe on vLLM: moe1 found, gemm2_a4w4 not): `gaps` marks
  such a kernel, launched next to the op's own as often, `coverage?` with the op named, not `new op`.
- **No census** (a trace priced away from GPUs, another tool's capture): `gaps` runs on the trace and the
  catalogue alone (the standard library, seconds a trace), and who runs a site reads `no census`, not `new op`:
  without the census nothing names the op that launches a kernel (Kimi-K3 SGLang at 8 requests read `new op` at
  every site, its latent MoE plugin's own kernels too, before 12-09). `survey.sh` runs without `--census` too (segments
  skipped), and reads another capture's layout: `traces/<run>_c<C>/w<K>/` and `results/` (its command, its
  plain passes' `c<C>/result.json`), as SGLang 1.0.0's traces of 12-09 came.
- **A gap is a bound, not a saving.** `adj` prices a site against its floor, but the framework's own kernel there
  may already be near the best a kernel reaches: Kimi-K3 SGLang 1.0.0's KDA in-projection at 128 rows read 1.54% of
  the step to take (27.7 us against a 14.2 us floor), and the committed kernel of the nearest rows, listed at 128,
  ran 1.08-1.10x aiter's tuned hgemm: about 0.2%. Where an op falls back for no workload at the served rows, time
  the nearest committed kernel there first (opcheck, or a forge task's prepare) and open a forge only on what that
  leaves.
- **An op that never served** for want of what the tree holds (`[aklr op] ... reason=not_measured` or `no_schema`
  on every call): `gaps --served` names it first, as its sites run the framework's kernels and read as theirs (vLLM
  0.35.0 on PR #574's tree: kda_core, kda_pre_fp8, layer_post and latent_up_proj; aiter's KDA decode then ranked
  first at 2.5% of the step). A measured copy (validate into `AKLR_MEASURED_DIR`) or a tree with their values serves them.
- **Another tool reading the gaps** (a pipeline that ranks hotspots): it reads `gaps --also-json`'s lines, whose
  fields and version [GAPS_FORMAT.md](GAPS_FORMAT.md) gives, and no code of this package; this package runs as
  it does without such a reader.
- **A window of few steps** (Kimi-K3 vLLM at 16 requests, twice: 7 and 4 decode steps, one GEMM held 27 s and its all-reduce 14-18 s, none of it in the plain pass) was the host's page migration on a bare node, not the kernel: in a container capped at the CI pod's memory (`box --memory 1900g`) the same window held 111 steps. serve_trace counts the window's decode steps and its longest kernel and warns; cap the memory and capture again before reading such a kernel as slow.
- **A served call the contract does not describe** (vLLM's fused_moe on DeepSeek-V4.1: 2-D scales padded from 36
  blocks to 40, the contract's 3-D 36) cannot be timed with `--inputs`: `rescenario --capture` and `opcheck
  --inputs` name the mismatch; that is the op's owner's, report it.
