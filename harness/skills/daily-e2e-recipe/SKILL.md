---
name: daily-e2e-recipe
description: Put a model in the daily end-to-end performance CI and in AgentX - write its serving recipe and its e2e.yaml block, or its AgentX recipe (the points an issue lists) and its agentx.yaml block, from the InferenceX lane its owners run (a vLLM or an SGLang lane), on the CPU, with every source and every deviation named. Use when a model that has no row in benchmarks/e2e_perf/e2e.yaml or benchmarks/agentx/agentx.yaml needs one, or when a recipe should be regenerated from its lane.
---

# A model new to the daily e2e

Every "how much faster" of AKLR is the daily 8k1k row's AKLR-on against its AKLR-off, so a model with no recipe under
`benchmarks/e2e_perf/recipes/` gets one before anything else is measured. A recipe is the server's command and
environment, one server for every concurrency of the model's e2e.yaml row. The lane InferenceX runs the model on
is the source: `configs/<vendor>-master.yaml` (image, model, search space) and
`benchmarks/single_node/srt-slurm-recipes/<srt-recipe-dir>/<file>[:<selector>]` (base arguments and environment, and
the `override_*` and `zip_override_*` variants of per-point values), at the InferenceX commit benchmarks/inferencex.yaml
pins, or at the commit that has the lane. An agentic lane or a fixed-sequence one with 8k1k points will do.

```bash
cd benchmarks
python3 -m recipe_gen daily-recipe --inferencex <inferencex-e2e> --lane <lane id> --family <F> \
  --display-name "<name>" --hub <HF hub holding the model> \
  --out e2e_perf/recipes/<F>/<target>/<framework>/serving.<model>.json
```

`<inferencex-e2e>` is the `inferencex-e2e` directory of a checkout, clean at the commit the notes then name (the tool
refuses one with changes). The tool reads the lane with InferenceX's own matrix from it (`expand_full_sweep`,
`select_recipe`, `build_overrides`; they need PyYAML and pydantic), so a lane's points, the variant
its launcher runs at each and what a throughput run changes in it are what they are at that commit. `--aklr`, whose
stack.json names the images, is the checkout the tool is in unless given.

What it writes, and what it leaves to you:

- **The point**: the lane's point without KV offload (`--kv-offloading dram` for its offload arm) at its highest
  concurrency, or `--point CONC[@tp=4+...]` (the keys of `--agentx-points` below); where two arms serve it (Ergo's c8
  is on TP8 and on TP4) the tool stops and lists them. The server is the variant InferenceX's launcher runs there.
  An argument or variable the lane sets differently at another daily concurrency (its points of the same tensor
  parallel size) is listed in the notes, fixed at its value at the point.
- **One server for every daily concurrency** (`--conc`, e2e.yaml's), admission 2x the highest (`max-num-seqs`;
  `max-running-requests` and `cuda-graph-max-bs-decode` on SGLang), the lane's values at its points in the notes.
  A vLLM point of data-parallel replicas is refused (a row serves one tensor-parallel group), and a lane that leaves
  the tensor parallel size to the engine gets it written out, as e2e_perf reads the GPUs from it.
  `--server CONCS@POINT` (repeatable) serves some daily concurrencies from a further server taken at another point,
  as `servers` in the recipe (Kimi-K3's c1 and c2 at the lane's c1 point, where it drafts more tokens); the main
  server serves the rest, and each server is admitted 2x its own highest concurrency.
- **Prefix caching off**, the daily prompts being random (`--no-enable-prefix-caching`, `--disable-radix-cache`);
  vLLM's is on unless turned off, so the flag is written whatever the lane says. `--keep-prefix-caching` keeps the
  lane's, as a model whose serving needs its cache does (Qwen3.8's SGLang row keeps its radix cache for page-aligned
  QSA prefill), and a lane that offloads KV (a vLLM `kv-transfer-config`, an SGLang host cache or mamba radix
  strategy) keeps the cache it is built on.
- **The draft as the lane's throughput runs serve it** (InferenceX's `build_overrides`): at the golden acceptance
  length of its token count (synthetic rejection on vLLM, `SGLANG_SIMULATE_ACC_*` on SGLang), with what those runs
  drop beside it (a Kimi vLLM lane's tool and reasoning parsers). The target then does not check the drafts, so the
  row measures speed, not accuracy; `--real-acceptance` verifies for real, as InferenceX's runs that verify (run both
  for a model that matters, and report both rows).
- **No framework monokernel flag** (`--monokernel`, `--enable-amd-monokernel`, vLLM's `decode_backend`
  `latency_specialized`): a daily point is ordinary decode;
  `--keep-monokernel` keeps it.
- **The framework image stack.json names**, on the image's own AITER (`--aiter image`, the recipe has no `aiter` key) or
  on stack.json's (`--aiter stack`, which install_aklr.sh installs over the image's, removing the image's amd-aiter
  first: an image whose AITER has stack.json's version takes it as well). The runtimes document `stack` as the AITER with
  the `aiter.plugin` interface, through which the enabled mode serves AITER's ops from AKLR's kernels
  ([benchmarks/agentx/README.md](../../../benchmarks/agentx/README.md) section 3.1), and the default is `image`: take
  what the family's other rows of the framework take, and say why in `--aiter-note`.
- **`HF_HUB_OFFLINE`** and the 7200 s ready timeout of every e2e recipe; a `tokenizer-path` at the model's own
  repository is left out, so the server reads the tokenizer of the snapshot it serves, as the client does.
- **The e2e.yaml block** is printed, its id the lane's prefix and precision without dots (`glm5.3flash` gives
  `glm53flash-fp8`; e2e_perf and AgentX take `[a-z0-9][a-z0-9_-]{0,63}` and the tool refuses any other `--model-id`) and
  its revision from `--hub`'s `refs/main`; add it with the family's targets.

What it does not check, and the notes cannot say: whether the stack's framework version starts the model at all
(an architecture the version does not register, as vLLM 0.35.0 with a model newer than it), a flag the lane's image
names differently from the stack's (SGLang 1.0.0's `--speculative-dflash-block-size` for a dev image's
`--speculative-num-draft-tokens`), a variable the stack's version does not read, the draft's own revision pin, and
per-point tuning such as a graph capture list that has to cover the admission. On SGLang 1.0.0 with stack.json's AITER,
JIT kernels that include AITER's headers (a DSA model's decode, the fused indexer) look for them where the image's own
AITER has them and the pip install does not: Kimi-K3.1-Pro's SGLang row runs its command under bash to link them, its
notes say how, and whether another model needs it only a GPU run shows. A row that was edited by hand after the tool
wrote it names its own deviations in its notes.

# A model's AgentX points

AgentX (`benchmarks/agentx`) measures a model at the points an issue lists, each at its own concurrency, on the
server InferenceX's recipe launches for that point, with the AgentX client's environment. Its recipe,
`benchmarks/agentx/recipes/<F>/<target>/<framework>/serving.<model>.json`, holds those points (the server's command
and environment and the client's environment of each), and `agentx.yaml` registers the model and where its recipe comes
from. The same lane is the source, so the same command writes it:

```bash
cd benchmarks
python3 -m recipe_gen daily-recipe --inferencex <inferencex-e2e> --lane <lane id> --family <F> \
  --agentx-points '1,4@kv=dram,24@dcp=4' --revision <weights commit> --model-id <id> --display-name "<name>" \
  --precision <agentx.yaml's> --aiter stack \
  --agentx-out agentx/recipes/<F>/<target>/<framework>/serving.<model>.json
```

`--agentx-out` goes with `--agentx-points`; with `--out` as well one run writes both recipes, and either may be given
alone. The `agentx.yaml` block is printed (`--revision` the weights' commit): add it under `models:`
([benchmarks/agentx/README.md](../../../benchmarks/agentx/README.md) section 3.2). Its `ref` is the commit of the
InferenceX checkout the recipe was read at, which AgentX's report prints and plan only reads as a locator, so `main`
(as the older entries have) plans just the same but names no reading; keep the commit unless the owners want the entry to
follow the lane.

**The points are an input.** Which points a model is measured at is a choice (the issue lists the ones on the lane's
Pareto frontier), so give the list as the issue states it, inline or as a file:

- `--agentx-points '1,4@kv=dram,24@dcp=4'`: each `CONC` or `CONC@KEY=VALUE[+KEY=VALUE]`, the keys `kv` (`none` or
  `dram`), `tp`, `ep`, `dcp` and `arm` (the arm's name as the recipe has it, e.g. `tp4-ep4-dram-hicache-spec-mtp`).
- `--agentx-points points.yaml`: a list, or `points:` with a list, of `4` or `{conc: 4, kv: dram, tp: 4}`.

A point is the lane's own point at that concurrency. When more than one arm of the lane serves it (Ergo's c8 is on
TP8 and on TP4) the tool stops and lists the arms: say which with a key. A point no arm serves, and a lane whose points
take their servers from more than one srt recipe file, are refused with the reason, as are a multinode lane and one
that runs on another target than MI355X (the block registers `mi355x`).

What it writes, and what it leaves to you:

- **Each point's server as InferenceX launches it**: the variant of the point's concurrency and tensor parallel size
  merged over the base, selected by InferenceX's own `select_recipe`, with the lane's admission, prefix cache and
  monokernel flag. A point keeps the lane's values; nothing is changed but the draft and the two additions below.
- **The draft as the lane's throughput runs serve it**, as in the daily recipe (`--real-acceptance` verifies for
  real), and **`HF_HUB_OFFLINE`**; the ready timeout is the lane's `VLLM_ENGINE_READY_TIMEOUT_S` (7200 s where it
  sets none), which the point's `runtime.ready_timeout_s` repeats.
- **The client's environment**: the point's `CONC`, `TP`, `EP_SIZE`, `DCP_SIZE`, `KV_OFFLOADING`, speculation
  (`SPEC_ALGORITHM`, `SPEC_DRAFT_MODEL`, using InferenceX's names when available), the recipe's own benchmark
  variables (including `KV_OFFLOAD_DRAM_SIZE` for DRAM offload; a DRAM point without it is rejected; not `GPU_COUNT`,
  which AgentX's plan sets), and AgentX's fixed settings (`DURATION=3600`, `IS_AGENTIC`, `AIPERF_*`). Some MI355X DRAM
  lanes (glm5.2-fp8 SGLang among them) declare no `KV_OFFLOAD_DRAM_SIZE`: leave those points out and add them to the
  recipe by hand. Only `none` and `dram` offload are supported.
- **Arm names** from the arm's parallelism (`dpa` for DP attention), KV offloading and speculation
  (`tp8-ep1-dcp8-dram-vllm-simple-spec-mtp`).

What it does not do: the registry's `display_name`, `precision` and id are yours (`--display-name`, `--precision`,
`--model-id`; the defaults are the model's name, the lane's precision and `<model-prefix>-<precision>` without dots), and the
points of one recipe come from one InferenceX commit. The cautions of the daily recipe (a stack that does not start
the model, a flag named differently, a variable the stack does not read, the draft's revision pin) hold here, and a
deviation made by hand is named in `agentx.yaml` next to the `ref`, as K3's is.

Check it before the PR on the CPU: `cd benchmarks && python3 -m agentx check-recipes`, and `python3 -m agentx plan
--models <id> --targets mi355x --out <dir>` reports the run `resolved` with the points' count.

# Before the PR

- **The weights.** `--hub` is an HF hub cache (`models--<org>--<name>/snapshots/<revision>`), read for `refs/main`, the
  revision. A `refs/main` can name a snapshot of the metadata alone, with the shards under another revision: the tool
  then warns on stderr that the snapshot holds no safetensors, or lacks shards its index names, and for AgentX that
  `refs/main` is not exactly the revision (the runtime's offline tokenizer reads the ref verbatim, so another revision or
  a trailing newline stops it: the revision to pin is the one `refs/main` names). A hub that cannot be read where the
  tool runs (`--revision` instead of `--hub`) is not checked: look at `snapshots/<revision>` and `refs/main` there, and
  have the hub's maintainers link the shards into the snapshot `refs/main` names.
- **The row's numbers**, as CI measures them: e2e_perf's own plan, sweep and report on a node, from the checkout that
  adds the row ([benchmarks/e2e_perf/README.md](../../../benchmarks/e2e_perf/README.md) section 2.3), the whole node
  one lock. A request that allows the CPU only stops at `e2e_perf plan`, `agentx check-recipes` and `agentx plan` and
  the PR's `Not run` says so.
- **The AITER cache.** stack.json's AITER comes without built modules and builds each at its first call, into
  `<cache>/aiter-jit` (`--cache` of the sweep); install_aklr.sh builds `module_deepgemm_opus` alone. The cache a run starts
  with holds what other models' servers built, so a new model's first server compiles its own while it loads:
  GLM-5.3-Flash's AKLR-off server, building an fp8 MoE (CK) module, was ready in 8.4 minutes against 4.4 with the cache.
  Serve a new model once on the cache before a timed run, so its modules are built and its first server is not the
  slow one.
- **Tests.** The generic plan tests (`tests/benchmarks`) plan every row of e2e.yaml, so a row needs none of its own;
  add one, as the Kimi-K3.1-Pro and MiniMax-M3 rows have, only for something the row has to keep that they do not see
  (a pinned draft, the command's bash wrapper, the GPU count and AITER its plan names).
- **Labels.** open-pr counts `benchmarks/` as code, which asks for `ci:gpu`; the kernel playbook gives `ci:gpu` to
  a change under `aklr/**` or `tests/**`, so a PR of recipes and registry rows alone has none. What measures a row is
  its own CI: the `ci:e2e-perf-mi355x` and `ci:agentx-mi355x` labels, and an allowlisted reviewer's
  `/e2e-perf-mi355x <id>` or `/agentx-mi355x <id>` comment naming the model, which a PR run never publishes
  ([e2e_perf](../../../benchmarks/e2e_perf/README.md) section 1.2, [agentx](../../../benchmarks/agentx/README.md)
  section 1.2). The labels are the owner's to add.
