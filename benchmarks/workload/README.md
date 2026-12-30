# Run a workload on chosen AKLR versions

`python3 -m workload` runs a workload the benchmarks already define, with AKLR on, on one or two versions of AKLR. The caller picks the workload, the versions and a few parameters. The server's command, environment and image come from the definition: a group of [`e2e.yaml`](../e2e_perf/e2e.yaml) and its [recipe](../e2e_perf/recipes), served and measured by the code of the daily e2e.

Run it from `benchmarks/`:

```bash
workload=dsv41flash-fp4-tp4/mi355x/sglang/8k1k   # <model>/<target>/<framework>/<workload>

# The definition, the exact launch and what may be changed. Needs no GPU.
python3 -m workload show --workload $workload --version new.json

# Both versions in turn on this machine: old new, new old. One version alone gives the noise.
python3 -m workload measure --workload $workload --concurrency 48 \
  --version old.json --version new.json --repeats 2 --out /tmp/measure

# Some prefill and some decode steps of every rank in the engine's profiler, for TraceLens. Measures nothing.
# --prefill-steps and --decode-steps change how many, 4 and 16 by default.
python3 -m workload profile --workload $workload --concurrency 48 \
  --version new.json --tracelens /path/to/TraceLens --out /tmp/profile

# Every call AKLR serves, and every fallback with its reason.
python3 -m workload served --workload $workload --concurrency 48 --version new.json --out /tmp/served
```

All but `show` run inside the pinned image on the GPU machine, prepared as for `e2e_perf sweep --in-container`: `scripts/install_aklr.sh` has run and its `aklr.env` is loaded, `AKLR_EXECUTION_FILE` names the image's inspection, and `HF_HUB_CACHE` holds the weights.

## Versions

A version file names a checkout, and optionally the measured schemas its new kernels need. Relative directories start at the file.

```json
{
  "checkout": "/work/new",
  "measured": "/work/measured",
  "new_kernels": ["aklr/plugins/<...>/impls/<language>/<name>/<uuid>.json"],
  "overrides": {"mem-fraction-static": "0.88"},
  "packages": {"sglang": "/work/packages/sglang"}
}
```

- `measured` is laid out like the checkout, as the `schemas/` directory `aklr validate` writes. The server reads it through `AKLR_MEASURED_DIR`.
- `new_kernels` must be served. AKLR falls back silently from a kernel without measurements, so the run is refused when one has none. `measure` first checks on a separate server, with `AKLR_TRACE=all`, that each of them serves a call.
- `overrides` changes a serving argument (named without dashes, `on` or `off` when it takes no value) or an environment variable. Each needs `--grant`, a file from the workload's owner with the permitted values: `{"arguments": {"mem-fraction-static": ["0.88", "0.9"]}, "env": {}}`. Without a grant, nothing can be changed.
- `packages` names copies of packages that the image has installed, the engine for instance, to load in their place: for an experiment that changes one. The server's `PYTHONPATH` directory links each, and the run fails unless the server would load the package from its copy.

Versions switch without a reinstall: each server gets a `PYTHONPATH` directory that links the checkout's `aklr` and declares its entry points, which come before those of the AKLR installed in the image. `results.json` records the files AKLR and its plugins were loaded from.

## Results

| Exit code | `outcome` | Meaning |
| ---: | --- | --- |
| 0 | `measured`, `captured`, `served` | Done |
| 1 | `failed` | A server, a client or a capture failed; see `error` |
| 2 | none, no `results.json` | The request was refused before anything started |
| 3 | `invalid` | A new kernel was not served, so nothing was measured; `error` has the reasons |

`results.json` holds the identity of the run (AKLR commits and digests, image, weights revision, hardware, launch) and every repetition with all the client's metrics. `comparison` gives, by concurrency, each version's mean total throughput, P90 TTFT and P90 TPOT, the change from the first version to the second, and the noise: the widest spread between repetitions of one version, `null` with a single repetition. `served.json` lists what each version served, and which of AKLR's routes the engine called. `profile` writes `traces/` and `manifest.json`, whose `traces/graph_capture_profile` is TraceLens's `--capture_folder`.
