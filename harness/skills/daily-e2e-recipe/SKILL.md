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
the `override_*` and `zip_override_*` variants of per-point values), at the InferenceX commit e2e.yaml pins as its
client, or at the commit that has the lane.

```bash
cd harness/scripts
python3 -m fuse_kernel daily-recipe --inferencex <inferencex-e2e> --lane <lane id> --family <F> \
  --display-name "<name>" --hub <HF hub holding the model> --aklr ../.. \
  --out ../../benchmarks/e2e_perf/recipes/<F>/<target>/<framework>/serving.<model>.json
```

`<inferencex-e2e>` is the `inferencex-e2e` directory of a checkout. The tool imports InferenceX's own planner from
it (`expand_variants`, `spec_parameters`, `acceptance_length`: PyYAML and the standard library are all they need), so
a lane's selector, a null that deletes a key and a golden curve's identity mean what they mean at that commit.

What it writes, and what it leaves to you:

- **The arm**: the lane's arm without KV offload (`--kv-offloading dram` for its offload arm) at the point the arm
  serves highest (`--point` another); the variant InferenceX binds to that point: every base argument and variable,
  the variant's values merged over them (`--variant` names one when several fit). An argument or variable the lane
  sets differently at another daily concurrency is listed in the notes, fixed at its value at the point.
- **One server for every daily concurrency** (`--conc`, e2e.yaml's), admission 2x the highest (`max-num-seqs`;
  `max-running-requests` and `cuda-graph-max-bs-decode` on SGLang).
- **Prefix caching off**, the daily prompts being random (`--no-enable-prefix-caching`, `--disable-radix-cache`);
  `--keep-prefix-caching` keeps the lane's, and a lane that offloads KV (a vLLM `kv-transfer-config`, an SGLang host
  cache or mamba radix strategy) keeps the cache it is built on.
- **The draft at InferenceX's golden acceptance length** of its token count, as the lane's throughput runs
  (synthetic rejection on vLLM, `SGLANG_SIMULATE_ACC_*` on SGLang). The target then does not check the drafts, so the
  row measures speed, not accuracy; `--real-acceptance` keeps the lane's verification (run both for a model that
  matters, and report both rows).
- **No framework monokernel flag** (`--monokernel`, `--enable-amd-monokernel`): a daily point is ordinary decode;
  `--keep-monokernel` keeps it.
- **The framework image stack.json names**, on its own AITER (`--aiter image`, the recipe has no `aiter` key) or on
  stack.json's (`--aiter stack`; `--aiter-note` says why): install_aklr.sh's stack path installs stack.json's AITER over
  the image's, so on an image whose AITER already is that commit as a wheel it stops with `KeyError: 'vcs_info'`;
  serve such an image's own AITER, which carries `aiter.plugin`.
- **`HF_HUB_OFFLINE`** and the 7200 s ready timeout of every e2e recipe.
- **The e2e.yaml block** is printed (the revision from `--hub`'s `refs/main`); add it with the family's targets, and a
  plan test as the family's rows have one.

What it does not check, and the notes cannot say: whether the stack's framework version starts the model at all
(an architecture the version does not register, as vLLM 0.35.0 with a model newer than it), a flag the lane's image
names differently from the stack's (SGLang 1.0.0's `--speculative-dflash-block-size` for a dev image's
`--speculative-num-draft-tokens`), a variable the stack's version does not read, the draft's own revision pin, and
per-point tuning such as a graph capture list that has to cover the admission. A row that was edited by hand after
the tool wrote it names its own deviations in its notes.

The row's numbers, as CI measures them, before the PR: e2e_perf's own plan, sweep and report on a node, from the
checkout that adds the row ([benchmarks/e2e_perf/README.md](../../../benchmarks/e2e_perf/README.md) section 2.3),
the whole node one lock. `--hub` is an HF hub cache (`models--<org>--<name>/snapshots/<revision>`).

# A model's AgentX points

AgentX (`benchmarks/agentx`) measures a model at the points an issue lists, each at its own concurrency, on the
server InferenceX's recipe launches for that point, with the AgentX client's environment. Its recipe,
`benchmarks/agentx/recipes/<F>/<target>/<framework>/serving.<model>.json`, holds those points (the server's command
and environment and the client's environment of each), and `agentx.yaml` registers the model and where its recipe comes
from. The same lane is the source, so the same command writes it:

```bash
cd harness/scripts
python3 -m fuse_kernel daily-recipe --inferencex <inferencex-e2e> --lane <lane id> --family <F> \
  --agentx-points '1,4@kv=dram,24@dcp=4' --revision <weights commit> --model-id <id> --display-name "<name>" \
  --precision <agentx.yaml's> --aiter stack \
  --agentx-out ../../benchmarks/agentx/recipes/<F>/<target>/<framework>/serving.<model>.json
```

`--agentx-out` goes with `--agentx-points`; with `--out` as well one run writes both recipes, and either may be given
alone. The `agentx.yaml` block is printed (the InferenceX checkout's commit is its `ref`, `--revision` the weights'
commit): add it under `models:`.

**The points are an input.** Which points a model is measured at is a choice (the issue lists the ones on the lane's
Pareto frontier), so give the list as the issue states it, inline or as a file:

- `--agentx-points '1,4@kv=dram,24@dcp=4'`: each `CONC` or `CONC@KEY=VALUE[+KEY=VALUE]`, the keys `kv` (`none` or
  `dram`), `tp`, `ep`, `dcp` and `arm` (the arm's name as the recipe has it, e.g. `tp4-ep4-dram-hicache-spec-mtp`).
- `--agentx-points points.yaml`: a list, or `points:` with a list, of `4` or `{conc: 4, kv: dram, tp: 4}`.

A point is the lane's own point at that concurrency. When more than one arm of the lane serves it (Ergo's c8 is on
TP8 and on TP4) the tool stops and lists the arms: say which with a key. A point no arm serves, and a lane whose points
take their servers from more than one srt recipe file, are refused with the reason, as is a multinode lane.

What it writes, and what it leaves to you:

- **Each point's server as InferenceX launches it**: the variant of the point's concurrency and tensor parallel size
  merged over the base, selected by InferenceX's own `select_recipe`, with the lane's admission, prefix cache and
  monokernel flag. A point keeps the lane's values; nothing is changed but the draft and the two additions below.
- **The draft at InferenceX's golden acceptance length** as in the daily recipe (`--real-acceptance` keeps the lane's
  verification) and **`HF_HUB_OFFLINE`**; the ready timeout is the lane's `VLLM_ENGINE_READY_TIMEOUT_S` (7200 s where it
  sets none), which the point's `runtime.ready_timeout_s` repeats.
- **The client's environment**: the point's `CONC`, `TP`, `EP_SIZE`, `DCP_SIZE`, `KV_OFFLOADING`, `TOTAL_CPU_DRAM_GB`
  (the DRAM share InferenceX gives the point, 0 without offload), the speculation (`SPEC_ALGORITHM`,
  `SPEC_DRAFT_MODEL`), the recipe's own benchmark variables, and AgentX's fixed ones (`DURATION` 3600,
  `IS_AGENTIC`, `AIPERF_*`).
- **Arm names** from the arm's parallelism, KV offloading and speculation (`tp8-ep1-dcp8-dram-vllm-simple-spec-mtp`).

What it does not do: the registry's `display_name`, `precision` and id are yours (`--display-name`, `--precision`,
`--model-id`; the defaults are the model's name, the lane's precision and `<model-prefix>-<precision>`), and the
points of one recipe come from one InferenceX commit. The cautions of the daily recipe (a stack that does not start
the model, a flag named differently, a variable the stack does not read, the draft's revision pin) hold here, and a
deviation made by hand is named in `agentx.yaml` next to the `ref`, as K3's is.

Check it before the PR on the CPU: `cd benchmarks && python3 -m agentx check-recipes`, and `python3 -m agentx plan
--models <id> --targets mi355x --out <dir>` reports the run `resolved` with the points' count.
