---
name: daily-e2e-recipe
description: Put a model in the daily end-to-end performance CI - write its serving recipe and its e2e.yaml block from the InferenceX lane its owners run (a vLLM or an SGLang lane), on the CPU, with every source and every deviation named in the recipe's notes. Use when a model that has no row in benchmarks/e2e_perf/e2e.yaml needs one, or when a row's recipe should be regenerated from its lane.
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
