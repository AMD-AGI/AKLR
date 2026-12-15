# forge_task

Let KernelForge's agents write and tune the kernel of one AKLR schema, then put the kernel they end with back
into AKLR.

A schema without a kernel is a problem waiting for one: `aklr/plugins/aiter/provider/<op>/impls/<language>/<name>/*.json` with an
empty `kernel.sources`. `forge_task` turns it into a task for KernelForge's optimization loop and writes the
result back. KernelForge does the optimizing, with its own commands; `forge_task` adds only what is AKLR's:

- a **driver** that checks each candidate with `python -m aklr validate` and times it with AKLR's own timer;
- a **brief** for the agents: what the operator computes, its workloads, and where AKLR's rules are;
- AKLR's **baseline** as the time to beat, workload by workload.

```
schema without a kernel ── prepare ──▶ KernelForge task ── forge-loop ──▶ the kernel the loop kept
the kernel the loop kept ── forge-ablate, forge-finalize ──▶ one reviewed commit
one reviewed commit ── publish ──▶ aklr/plugins/aiter ── aklr validate ──▶ your pull request
```

## Before you start

- An MI355X (gfx950) machine, inside the ROCm container you run AKLR in.
- A clone of AKLR that is yours alone: while a candidate is checked, the driver writes it into `aklr/plugins/aiter/`.
- AKLR installed in that container from your clone (`pip install -e .`), and the baseline that its validate run times
  against, as `CONTRIBUTING.md` § The AITER baseline installs it. The skill's forge template (`fuse_kernel/forge/`)
  runs every loop on stack.json's AITER unless `FORGE_AITER=image` asks for the image's: its `stack_aiter.sh` installs
  it as main's `scripts/install_aklr.sh` does for stack (the image's amd-aiter uninstalled first, since pip keeps an
  installed one of the same version; stack.json's commit from git with `AITER_USE_SYSTEM_TRITON=1`; its modules built
  under the cache's `aiter-jit`, which the container exports as `AITER_JIT_DIR`) and checks Triton's version is the
  image's, the installed copy's `direct_url.json` commit is stack.json's and `import aiter` is that copy; the
  progress line `1a STACK_OK` says the commit, FlyDSL's and Triton's versions, and a check that fails stops the start.
- In that container:

  ```bash
  pip install "flydsl==0.3.2" "ruff==0.15.12"   # the ruff that .pre-commit-config.yaml pins
  pip install -e "<your Hyperloom checkout>[forge]"    # KernelForge, from Hyperloom's AKLR branch
  ```

- The Claude Code CLI, logged in: `claude -p "reply ok"` answers. KernelForge's agents run through it.
- `git config user.name` and `user.email` set in the AKLR clone: they author the delivered commit.

## Run a campaign

Run every command from the AKLR clone's root. The example optimizes `bmm_n128_k512`; `ls -d
aklr/plugins/aiter/provider/*/impls/*/*/` lists the schema names.

**1. Prepare the task.** A few minutes on one GPU; no agent runs yet.

```bash
RUN=~/aklr-runs/bmm_n128_k512
HIP_VISIBLE_DEVICES=0 python harness/scripts/forge_task prepare --schema bmm_n128_k512 --run-dir $RUN
```

It checks the starting kernel with AKLR, records AKLR's baseline times and writes the task into `$RUN`. A plain GEMM
schema starts from torch. Any other needs `--starting-kernel <kernel.py>`, or `--starting-kernel <dir>` for a kernel
of several files: every `*.py` in the directory, `kernel.py` among them.

Which kernel to start from: ask the book. `python harness/scripts/kernel_book/advise.py <the
schema's json>` lists, in its part 2, the case pages written for the op with the whole kernels behind them
(`harness/scripts/kernel_book/sources/<page>/`), and in part 3 the kernels delivered for the op's other shapes. Pass the nearest as
`--starting-kernel`, with `--kernel-backend` set to its language (`flydsl`, `triton` or `gluon`): the loop then starts
from a kernel that already ran on this GPU. The starting kernel has to pass AKLR on every workload, so one written for
another shape may need the sizes written into it changed first; its case page lists them. A HIP kernel cannot be a
starting kernel: read it for its structure.

**2. Optimize.** Hours, and the agents cost money from here: in the Kimi-K3 runs, about $10 an hour on a GEMM
and $17 on a MoE. Run it inside `tmux`:

```bash
$RUN/forge_loop.sh --max-hours 12 --model claude-opus-5-5 --gpu 0 \
  --lanes 1 --no-experience-kb --no-kb-warmstart --no-pr-kb
```

The options go to KernelForge's `forge-loop`: one agent at a time (`--lanes 1`), and no reading or writing of
KernelForge's shared knowledge stores (the three `--no-` options). A round takes 20–70 minutes; the loop stops
early once the directions it knows are mined out.

**3. Watch and steer.** `$RUN/workspace/forge_experiments/dashboard.html` shows the score, every round, and each
workload against AKLR's serving bar (1.05× the baseline). To leave the agents a message, which they read from
the next round on:

```bash
python -m kernelforge.cli forge-say --workspace $RUN/workspace "focus on m<=64"
```

**4. Stop or resume.** `touch $RUN/workspace/.stop` stops after the current round; Ctrl-C stops now. To go on
later, `rm -f $RUN/workspace/.stop` and run `$RUN/forge_loop_resume.sh` with the same options and
`--max-hours <hours left>`.

The two scripts name the book's folder as it was when the task was prepared. A task prepared while the folder was
`harness/skills/kb` is pointed at today's folder first:

```bash
sed -i 's#/harness/skills/kb\b#/harness/skills/kernel-optimization-book#g' $RUN/forge_loop.sh $RUN/forge_loop_resume.sh
```

**5. Review the result**, once the loop has ended. One to two hours:

```bash
A=$(pwd) W=$RUN/workspace
# What each kept round is worth: pays, within noise, or faster without it
python -m kernelforge.cli forge-ablate --workspace $W --gpus 0
# An agent reviews the whole change against AKLR's checks and squashes it into one commit
# The review's guides: FlyDSL's own code-cleanup skill (linked, not kept in this repository) and what this
# repository corrects in it. They go in a folder of their own: the review agent may edit the guides' folder.
mkdir -p $RUN/review_guide && cp $A/harness/skills/kernel-optimization-book/flydsl/guides.md $RUN/review_guide/
curl -sSfL https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-code-cleanup/SKILL.md \
  -o $RUN/review_guide/flydsl_code_cleanup.md
python -m kernelforge.cli forge-finalize --workspace $W --gpu 0 --model claude-opus-5-5 \
  --author "$(git config user.name) <$(git config user.email)>" \
  --lint "python -m ruff check --no-fix --config $A/pyproject.toml" \
  --lint "python -m ruff format --check --config $A/pyproject.toml" \
  --review-guide $RUN/review_guide/flydsl_code_cleanup.md --review-guide $RUN/review_guide/guides.md
# The same answer, as the schema's determinism asks, on a stream limited to a few CUs and beside a second call of
# its own: a kernel whose workgroups wait for each other does not give it, and validate cannot tell
HIP_VISIBLE_DEVICES=0 python $W/driver.py --stress
# What the kernel optimization book (its flydsl/ folder included) should learn from the run, as a patch for you to review
python -m kernelforge.cli forge-distill --workspace $W --model claude-opus-5-5 \
  --skill-dir $A/harness/skills/kernel-optimization-book --out $RUN/knowledge_patch \
  --reference $A --guide CONTRIBUTING.md \
  --lint "python maintenance/book_lint.py --errors-only --repo-root {repo}"
```

Their reports are `$W/forge_experiments/ablation.md` and `finalize.md`, and `$RUN/knowledge_patch/distill.md`.
For a Triton kernel, leave out `--review-guide` and skip `forge-distill`.

**6. Deliver.**

```bash
python harness/scripts/forge_task publish $RUN
python -m aklr export check && python -m aklr validate --base origin/main <the path publish printed>
```

`publish` writes the reviewed kernel into `aklr/plugins/aiter/` as the schema's kernel, with `kernel.requires` pinning the
installed toolchain of its language as the lower bound unless the schema already pins one; lower it if the kernel
runs on an older release. Give validate that path: with none, it
checks only the schema files a change touches, and only when it touches nothing else; on a branch that also changes
code, it checks every schema in AKLR, which takes hours. Commit the kernel as `aklr/plugins/aiter/README.md` describes and
open a pull request. What the run taught goes into the same pull request: apply
`$RUN/knowledge_patch/knowledge_patch.diff`, then review it item by item as the book's `CONTRIBUTING.md` says --
edits to existing pages in place, new pages in their folder, reviewed in the kernel's pull request. A change to the method itself
(this README, the driver, the `forge-loop-campaign` skill) goes into a pull request of its own.

An AI agent can run the whole campaign: the `forge-loop-campaign` skill in `harness/skills/` guides it.
To have GEAK (AMD-AGI/GEAK) optimize the task instead of KernelForge, follow the `geak-campaign` skill.

## What `prepare` writes

```
$RUN/
├── forge_loop.sh          starts KernelForge's loop on this task; options given to it go to forge-loop
├── forge_loop_resume.sh   resumes it after a stop or a crash
├── schema.json            the schema, as read
├── baseline.json          AKLR's baseline time per workload, the time to beat
├── aklr_validate/         AKLR's report on each kernel the driver checked
├── pmc/<label>/           the hardware counters of the kernel (forge/pmc_round.py): report.md, summary.json, each pass's output
├── served_inputs.pt       with --served-*: serving's inputs; start_kernel/ beside it, the kernel they are checked against
└── workspace/             KernelForge's git workspace: kernel.py, driver.py, program.md (the brief)
```

Options: `--schema-file <file>` instead of `--schema <name>`; `--starting-kernel <kernel.py|dir>`; `--kernel-backend
flydsl|triton|gluon` (default `flydsl`); `--anchor start` to score against the starting kernel instead of AKLR's
baseline; `--run-dir` (default `./aklr-runs/<schema>-<time>`); `--served-routes`, `--served-hits` or `--served-maker`
with `--served-sets` to time on serving's inputs (below); `--rows 64,128` to hold the task to the workloads at those
values of the schema's row axis (a brief's first step: the next step is a task of its own, started from this one's kernel).

The driver's own `--profile-run [--profile-case CASE] [--profile-iters N]` calls the candidate as a profiler wants it:
the candidate's own calls, eager, no timer, one case (a workload's id; a served workload's each served set), by default
the largest workload, 6 calls.

A family: `--schema` (or `--schema-file`) again for each schema of one contract at other shapes, one kernel for all of
them. The driver publishes the candidate as every schema's kernel, validates them in one run and scores every schema's
workloads, each a case `<schema>/<workload>`; the run holds `schema.json` and `schema_<i>.json`. A loop scored on one
shape tunes the kernel to it alone (a dense GEMM's: +6.8% on its shape, 0.995-1.008x on five siblings). Serving's
inputs are each schema's own (`--served-*` called with each), saved by those cases.

An op of several ranks (`ranks`, a TP group's) is timed on one process a rank. With `FORGE_RANKS_POOL=1` (the forge
container sets it) the bench and the served check run on a pool of rank processes beside the workspace
(`rank_pool/`) that outlive the call: each rank joins its group and builds its calls (a layer's weights, serving's
sets) once, and a call has them import the candidate again and time it, where a call that spawned its ranks took
1.5-3 minutes for a two-rank layer kernel. A workload's served sets share its readings (each set ceil(rounds / sets), at least 5;
`FORGE_SERVED_ROUNDS` gives each set that many): a two-rank layer kernel's 18 cases took 57-59 s a call at 30 each. The pool ends after `FORGE_RANKS_IDLE` seconds idle (1200), on a `stop`
file, or when a request fails or is not answered in `FORGE_RANKS_TIMEOUT` (1800), the next call starting another.

`--max-launches N`: a candidate whose call launches more than N kernels (one call captured in a graph, its kernel
nodes counted, on every rank of an op of several) is not correct, and the brief says so: a structural change the
task needs (a quantizer folded into a GEMM's loads, one launch) is then the task, not advice a loop may not take.
The starting kernel may start over the cap (the framework's own two launches, to be made one): prepare's first check
keeps its sources' digest, and that kernel passes with a line saying so; its candidates are held to the cap.

After the verdict, each case's accuracy margin: `accuracy: <case> <output> err X / bound Y / margin Z (<measure>)`, by
AKLR's own error bound (SQNR in dB above its floor, or the worst element's share of its tolerance), each served set's
rel_l2 against the starting kernel; prepare's check keeps the starting kernel's table (`start_accuracy.json`), and a
case whose margin falls under half of it is named (`accuracy_margin: ... shrank from A to B`), the verdict unchanged.
KernelForge keeps no driver's output (a round's `validation.txt` reads `Full suite: PASS`), so every check also appends
to `accuracy.jsonl` beside the workspace, in one write: a `check` record (the time; `mode` `start` for prepare's check
of the starting kernel, else `check`; the workspace's git `head` and the kernel's `kernel_sha256`; `allclose`; what was
`not_measured`), then a `row` record a case's tensor (`against` the reference, `served` sets or the framework's
`baseline`; `err`, `bound`, `margin`, `unit`, `measure`, `passed`; a reference row's `shrank` and `start_margin`).

## How a candidate is judged

- **Correct** when `python -m aklr validate --validators audit,bench` finds nothing wrong on any workload: a wrong
  output on one workload rejects the candidate. The bench runs whatever the audit reports, so the driver reads both:
  an audit that did not pass rejects every workload (`not_audited`), whatever the bench found.
- **Right against the framework too**, where the op's baseline says it is the framework's own call for the stretch
  (its class's `framework_call = True`, what `fuse_kernel scaffold` writes): after validate's verdict the driver runs
  the baseline on validate's first trial's inputs and checks the candidate against its outputs by the contract's
  bounds and check (`baseline_accuracy:` lines, err / bound / margin as the `accuracy:` lines). Past them the
  candidate is not correct (`baseline_mismatch`); a baseline that cannot run fails it too, its import error said
  (`baseline_unavailable`); one that declines a workload leaves it to validate. Validate checks against the
  reference alone, and a reference that misreads serving's path (a scale, a normalization, a padding) passes a kernel
  that misreads it the same way. prepare's `--no-baseline-gate` (`FORGE_BASELINE_GATE=0`) turns it off.
- **The same bits on the same inputs** where the starting kernel's held: the driver runs the candidate twice more on
  validate's first trial's inputs and judges the runs by opcheck's stress verdict (`fuse_kernel.opcheck`'s
  `stress_verdict`, one rule for both tools). A run the contract fails, or bits that differ where the start's held
  (prepare's own check of the starting kernel, kept in `start_accuracy.json`), is not correct (`nondeterministic`,
  the first element that differs said with both values); where the start's bits differ too (a sum by atomic adds),
  a row more than 3 dB further from the first run than the start's worst row is not correct, and any other passes,
  not bitwise (stress's `differing`, its row reading and `SPREAD_DB`). A MiniMax-M3.1 draft attention's forged kernel
  raced: each request's fifth row at 29 dB, some elements of the wrong sign, two runs apart, its 20 dB bound on the
  whole tensor met. The schema's `compare.determinism` `bounded`, or prepare's `--allow-nondeterministic`
  (`FORGE_NONDETERMINISTIC=1`), holds no candidate to the start's bits.
- **Every row within the bound**: each bounded tensor is also read by its first dimension (a row) and, with three or
  more, by its first two (a row's head), by the bound's own measure (an SQNR in dB, a tolerance's worst element's
  share): the worst slice is said on its `accuracy:` line (`worst slice out[5] by dim 0 (of 112): err ... / margin
  ...`) and in `accuracy.jsonl`, and a slice past the bound against the reference is not correct
  (`slice_mismatch`). Under an SQNR bound the worst slice is also held to how far under the whole tensor it reads,
  against the starting kernel's at the same case: more than `--slice-drift-db` (3 dB, `FORGE_SLICE_DRIFT_DB`; 0
  off) further under is not correct (`slice_drift`). The draft attention's race wrote its bad rows at 23-35 dB, over
  the 20 dB bound, about 10 dB under the whole (33-45 dB); the correct versions (the skeleton, the forge's rounds
  1-10) read 0.6-0.7 dB under at most; at 3 dB all 62 racing batches were caught, no correct one. A start whose worst
  slices were not recorded leaves it said, not judged. prepare's `--no-slice-gate` (`FORGE_SLICE_GATE=0`) says both
  without judging.
- **`fuse_kernel mfma-hazard`'s reading**, where the forge template gates the driver (its container's step 3c,
  every FlyDSL or Triton candidate): the candidate's schemas are compiled on the CPU and its ISA read for an MFMA
  whose registers something overwrites while it may still read them, its verdict said in the check's output and kept
  in the candidate's `mfma_hazard` record of `accuracy.jsonl`: fail (c-written, LLVM's own rule), warn
  (scale-written, which Kimi-K3.1's layer_post disproved, and c-shifted-in: never held), skip (not read, why said:
  never held), known (every c-written on a known exception: never held), pass (hints counted).
  `FORGE_MFMA_MODE=gate`, the default, makes a c-written candidate not correct (`aklr_findings: mfma_hazard: FAIL
  c-written ...`) and a c-written start start no loop, unless `FORGE_MFMA_ALLOW=<why>`; `log` holds nothing. Each kept
  candidate is marked in `mfma_hazard.jsonl` and progress with its c-written result, for a look before validate on a
  card. c-written caught a hazard validate's 20 dB bound passed at 35-38 dB (Kimi-K3's SGLang EP8 A8W4 fused MoE, the
  first known exception); over 1,973 ISAs right on validate it read no false positive. The card's bits against the
  reference, or the SQNR bound, stay the last word.
- **Fast** by AKLR's graph timer on AKLR's timing inputs. A candidate is kept only when it beats the kernel kept so
  far by more than the measured noise.
- The score is the baseline's time over the candidate's, per workload, averaged over the workloads.
- The agents cannot edit `driver.py`.

## Serving's inputs, and an op of several ranks

- **Serving's inputs.** A contract draws its inputs by its own distributions, which may not be serving's (a MoE's
  uniform routes). `prepare --served-routes <capture> [--served-hits <json>]` (a MoE's routes) or `--served-maker
  <package.module:function | file.py:function>` (the op's own maker, kept with the op, imported from `--aklr-root`;
  called once a workload as `function(schema, workload, sets)`) saves sets of serving's inputs as
  `$RUN/served_inputs.pt`: `{"inputs": {workload: [set, ...]}}`, a set `{input: tensor}` (every rank's) or a list of
  one such dict a rank, in rank order. Each set is a case of its own, `<workload>#served<i>`, timed in place of the
  contract's draw and checked against the starting kernel (outputs and the inputs it writes, on every rank), which
  is then the anchor. validate still checks the contract's draw. An op whose served inputs are a framework
  function's calls (an attention's index streams and positions: `serve_trace.sh --calls`) takes
  `harness/scripts/forge_task/calls_maker.py:make`: the calls at a workload's rows, from the capture beside the
  schema (`<schema less .json>.calls/`, with its `maker.json`: argument names, required inputs, index streams to move
  into the contract's smaller pools).
- **An op of several ranks** (a contract with `ranks`, such as `tp_size`): `--bench-mode` spawns one process a rank,
  each on device `<rank>` of those visible, joined in one process group (gloo and nccl, as validate's ranks, at a
  file rendezvous in a new temporary directory). Each rank times its own share, of the trial's draw for the group or
  of a served set, with AKLR's graph timer; a case's time is the slowest rank's median, and `rank_ms` lines on stderr
  give each rank's. validate runs the op on as many devices, `--profile-run` on every rank; `--stress` does not run
  it. Give the run as many idle cards, visible to it (`HIP_VISIBLE_DEVICES=0,1 $RUN/forge_loop.sh ...`), and pass
  forge-loop no `--gpu` (it makes one card visible) and no `--nproc-per-node` (KernelForge's own launch, which this
  driver does not use).

## When something goes wrong

| Message | What to do |
|---|---|
| `AKLR does not pass the starting kernel on every workload` | fix the starting kernel on the workloads listed |
| `AKLR timed no baseline for …` | the schema has nothing to time against: prepare again with `--anchor start` |
| `run directory … is not empty` | give each task a directory of its own |
| `Kineto recorded no kernels for a single call` | the profiler lost a trace, usually on a busy machine: try again, or on an idle one |
| `stress: differs from the call alone: …` | the kernel's workgroups wait for each other (a split-K fold that polls flags), or its concurrent calls share scratch memory: make it wait-free, the last workgroup to arrive on an atomic counter doing the fold, before you publish. Counters that must start at zero are zeroed in the call: scratch from `torch.empty` holds whatever was there |
| `stress: hung, no result within 60 s: …` | the same defect, a wait with no bound: the kernel never finished on that stream. The check stops there, since the device is still running it |
| `ranks: rank N failed: …` | an op of several ranks: rank N raised (its traceback follows) and the others were ended with it |
| `the op runs on N ranks, one a device; M are visible` | make N idle cards visible to the run (`HIP_VISIBLE_DEVICES`) and give forge-loop no `--gpu` |
| `served inputs: … holds K ranks' inputs; the op runs on N` | the served sets were made for another count of ranks: make them again, one dict a rank |

## Tests

`python -m pytest harness/tests/forge_task` runs on a CPU against an AKLR stand-in. Two tests also need
KernelForge installed (they read the driver's output with KernelForge's own parsers), and two need torch (they
build the timed calls and read a report with this checkout's AKLR); each is skipped without it. `test_ranks.py`
times an op of two ranks in a gloo group on the CPU, the GPU timer a clock each modeled kernel advances; it takes
about a minute and a half.
