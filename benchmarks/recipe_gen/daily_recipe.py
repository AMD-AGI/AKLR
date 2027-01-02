# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A model's daily e2e recipe from an InferenceX lane: ``recipe_gen daily-recipe``.

The daily e2e (``benchmarks/e2e_perf``) serves each model by one recipe, ``recipes/<family>/<target>/<framework>/
serving.<model>.json``, one server for every concurrency of e2e.yaml, AKLR off then on. A model that is not in it yet
takes its serving from the InferenceX lane its owners run (``configs/<vendor>-master.yaml``: the lane's image, model,
search space; ``benchmarks/single_node/srt-slurm-recipes/<srt-recipe-dir>/<file>[:<selector>]``: the base arguments and
environment, and the ``override_*`` and ``zip_override_*`` variants of per-point values), as the rows already there
took theirs. A vLLM or an SGLang lane, read by InferenceX's own matrix from the checkout:

- the lane's point (its agentic points, or its 8k1k fixed-sequence ones) without KV offload at its highest
  concurrency, or ``--point`` (``CONC[@kv=dram+tp=4...]``): the recipe variant InferenceX's launcher runs there;
- one server for every daily concurrency, admission 2x the highest; or, with ``--server CONCS@POINT``, a further
  server for some of them taken at another point of the lane (its own admission 2x their highest), and the main one
  for the rest;
- prefix caching off: the daily random prompts share no prefix (``--keep-prefix-caching`` keeps the lane's; a lane
  that offloads KV keeps the cache it is built on);
- the draft as the lane's throughput runs serve it (InferenceX's ``build_overrides``): acceptance at the golden length
  of its token count, so the target does not check the drafts and such a recipe measures speed, not accuracy
  (``--real-acceptance`` verifies for real);
- no framework monokernel flag (``--monokernel``, ``--enable-amd-monokernel``, vLLM's ``decode_backend``
  ``latency_specialized`` in ``--additional-config``; ``--keep-monokernel`` keeps the lane's): every point is on
  ordinary decode;
- the framework image stack.json names, on its own AITER (``--aiter image``, the recipe without the key) or on
  stack.json's (``--aiter stack``);
- ``HF_HUB_OFFLINE`` and the 7200 s ready timeout of every e2e recipe.

Every source is named at its commit in the recipe's notes, and every deviation from the lane listed there. The
e2e.yaml block to add is printed.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

HEAD = ("served-model-name", "host", "port", "model-path")
READY_S = 7200
AGENTIC = "agentic-coding"
# the daily workload: a fixed-sequence lane's points at it serve the daily e2e as an agentic lane's do
DAILY_SEQUENCE = (8192, 1024)
IMAGES = {"vllm": "vllm_image", "sglang": "sglang_image"}
# e2e_perf's and AgentX's model_config.validate_id; "all" selects every model there
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# the checkout this file is in: <root>/benchmarks/recipe_gen/daily_recipe.py
DEFAULT_AKLR_ROOT = Path(__file__).resolve().parents[2]
# a lane that offloads KV (a vLLM connector, an SGLang host cache) keeps the prefix cache it is built on
KEEPS_RADIX = ("enable-hierarchical-cache", "mamba-radix-cache-strategy")
# the flag that turns the framework's own monokernel on, which the daily e2e leaves off: a point is ordinary decode
MONOKERNEL = {"vllm": "monokernel", "sglang": "enable-amd-monokernel"}
# the engine's flag for its running requests, and the one it sizes its decode graphs by
ADMISSION = {"vllm": ("max-num-seqs",), "sglang": ("max-running-requests", "cuda-graph-max-bs-decode")}
# the tensor parallel flags e2e_perf reads the recipe's GPUs from
TP_FLAGS = ("tensor-parallel-size", "tp-size", "tp")
# a point's choice of arm: the key of --point and --agentx-points, and the row field it reads
KEYS = {"kv": "kv-offloading", "tp": "tp", "ep": "ep", "dcp": "dcp-size"}


@contextlib.contextmanager
def on_path(inferencex: Path, fresh: bool = True):
    """The checkout's ``infx`` importable, with no bytecode written into it (a checkout is read only), and with the
    modules of another checkout dropped when ``fresh``."""
    if fresh:
        for name in [m for m in sys.modules if m == "infx" or m.startswith("infx.")]:
            del sys.modules[name]
    written = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(inferencex))
    try:
        yield
    finally:
        sys.path.remove(str(inferencex))
        sys.dont_write_bytecode = written


def no_bytecode(fn):
    """``fn`` with no bytecode written while it runs: InferenceX's functions import more of the checkout when called."""

    @functools.wraps(fn)
    def call(*args, **kwargs):
        written = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            return fn(*args, **kwargs)
        finally:
            sys.dont_write_bytecode = written

    return call


def planner(inferencex: Path) -> SimpleNamespace:
    """InferenceX's own reading of a lane, from the checkout it is read from (it needs PyYAML and pydantic): the lane's
    points (``expand_full_sweep``), the environment the launcher reads for a point, the recipe variant it runs there
    (``select_recipe``), what a throughput run changes in it (``build_overrides``: the golden acceptance length of a
    speculative worker), a worker's speculation and its golden length, and the speculation identity the client
    records where the checkout has it.
    The checkout's code is the reading at the commit the notes name."""
    try:
        with on_path(inferencex):
            from infx.matrix.generate import FullSweepOptions, expand_full_sweep
            from infx.matrix.validation import load_runner_file
            from infx.srt_slurm import synthetic_acceptance
            from infx.srt_slurm.single_node import select_recipe
            from infx.srt_slurm.variants import expand_variants

            try:
                from infx.srt_slurm.bind import point_environment
            except ImportError:  # before InferenceX's infx restructure (#5622)
                from infx.srt_slurm.generate import point_environment
            try:
                from infx.srt_slurm.spec_identity import speculation_facts
            except ImportError:  # before the client recorded InferenceX's own identity
                speculation_facts = None
            runners = load_runner_file(str(inferencex / "configs" / "runners.yaml"))
    except (ImportError, AttributeError) as error:
        raise SystemExit(
            f"daily-recipe: {inferencex} has no InferenceX planner to read the lane with: {error}"
        ) from error

    def points(lane: str, entry: dict, scenarios: list[str] | None) -> list[dict]:
        try:
            options = FullSweepOptions(scenario_types=scenarios)
            return expand_full_sweep({lane: entry}, runners, options=options, root=inferencex)
        except ValueError as error:
            raise SystemExit(f"daily-recipe: InferenceX expands no point of {lane}: {error}") from error

    def variant(row: dict) -> tuple[str, dict]:
        """(the variant's name, its recipe): what InferenceX runs at the point."""
        try:
            path, recipe = select_recipe(
                str(inferencex / row["srt-recipe"]),
                point_environment(row),
                root=inferencex,
                expand=expand_variants,
            )
        except (ValueError, KeyError, OSError) as error:
            raise SystemExit(
                f"daily-recipe: InferenceX binds no one recipe to c{row['conc']} of {arm_name(row)}: {error}"
            ) from error
        return str(path).rsplit("/", 1)[-1].partition(":")[2], recipe

    return SimpleNamespace(
        points=no_bytecode(points),
        variant=no_bytecode(variant),
        environment=no_bytecode(point_environment),
        build_overrides=no_bytecode(synthetic_acceptance.build_overrides),
        spec_parameters=no_bytecode(synthetic_acceptance.spec_parameters),
        acceptance_length=no_bytecode(synthetic_acceptance.acceptance_length),
        speculation=speculation_facts and no_bytecode(speculation_facts),
    )


def lane_entry(inferencex: Path, lane: str) -> tuple[Path, dict]:
    """The lane's master config file and its entry."""
    for path in sorted((inferencex / "configs").glob("*-master.yaml")):
        entry = (yaml.safe_load(path.read_text()) or {}).get(lane)
        if entry:
            return path, entry
    raise SystemExit(f"daily-recipe: no lane {lane} in {inferencex / 'configs'}/*-master.yaml")


def checkout_commit(inferencex: Path) -> str:
    """The commit the checkout is at, which the outputs name as their source: refused when the checkout is not one,
    or has changes the commit does not."""
    run = functools.partial(subprocess.run, capture_output=True, text=True, cwd=inferencex)
    sha = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    if not sha:
        raise SystemExit(f"daily-recipe: {inferencex} is not in a git checkout; the outputs name its commit")
    if changed := run(["git", "status", "--porcelain", "--", "."]).stdout.strip():
        raise SystemExit(
            f"daily-recipe: {inferencex} has changes its commit {sha[:9]} does not, which no output could name: "
            + changed.splitlines()[0]
        )
    return sha


def model_id(args, entry: dict) -> str:
    """The model's id in e2e.yaml and agentx.yaml: ``--model-id``, else the lane's prefix and precision with what the
    ids do not allow (a dot) left out; refused when e2e_perf or AgentX would refuse it."""
    chosen = args.model_id or re.sub(
        r"[^a-z0-9_-]", "", f"{entry['model-prefix']}-{entry['precision']}".lower()
    )
    if not MODEL_ID.fullmatch(chosen) or chosen == "all":
        raise SystemExit(
            f"daily-recipe: model id {chosen!r} is not one e2e_perf and AgentX take "
            f"({MODEL_ID.pattern}, not all); give --model-id"
        )
    return chosen


def scalar(value) -> str:
    """``value`` as a YAML scalar that reads back as the same string."""
    text = str(value)
    return text if yaml.safe_load(text) == text and text.strip() == text else json.dumps(text)


def point_spec(token: str) -> dict:
    """``CONC`` or ``CONC@KEY=VALUE[+KEY=VALUE...]``, the keys of ``KEYS`` and ``arm``: ``{conc, key: value...}``."""
    conc, _, rest = token.strip().partition("@")
    spec: dict = {"conc": conc}
    for pair in filter(None, rest.split("+")):
        key, _, value = pair.partition("=")
        spec[key.strip()] = value.strip()
    return spec


def checked_spec(item) -> dict:
    """A point's choice of arm: its concurrency as an int, its keys known."""
    item = dict(item) if isinstance(item, dict) else {"conc": item}
    try:
        conc = int(item.pop("conc"))
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"daily-recipe: a point needs a concurrency: {item!r}") from error
    if unknown := sorted(set(item) - set(KEYS) - {"arm"}):
        raise SystemExit(f"daily-recipe: a point has no key {', '.join(unknown)} (kv, tp, ep, dcp, arm)")
    return {"conc": conc, **{k: str(v) for k, v in item.items()}}


def arm_name(row: dict) -> str:
    """The arm's name: its parallelism, KV offloading and speculation, as AgentX's recipes name them."""
    backend = (row.get("kv-offload-backend") or {}).get("name")
    spec = row.get("spec-decoding", "none")
    return (
        f"tp{row.get('tp') or 1}-ep{row.get('ep') or 1}"
        + (f"-dcp{row['dcp-size']}" if int(row.get("dcp-size") or 1) > 1 else "")
        + ("-dpa" if row.get("dp-attn") else "")
        + f"-{row.get('kv-offloading', 'none')}"
        + (f"-{backend}" if backend else "")
        + (f"-spec-{spec}" if spec != "none" else "")
    )


def fits(row: dict, spec: dict) -> bool:
    have = {
        "kv": row.get("kv-offloading", "none"),
        "tp": row.get("tp"),
        "ep": row.get("ep") or 1,
        "dcp": row.get("dcp-size") or 1,
    }
    return (
        row["conc"] == spec.get("conc", row["conc"])
        and all(str(have[k]) == spec[k] for k in KEYS if k in spec)
        and spec.get("arm", arm_name(row)) == arm_name(row)
    )


def resolve(rows: list[dict], spec: dict) -> dict:
    """The one row of the lane that serves the point, else refused with the arms that do (or, with none, the arms it
    has)."""
    found = [row for row in rows if fits(row, spec)]
    if len(found) == 1:
        return found[0]
    keys = "+".join(f"{k}={v}" for k, v in spec.items() if k != "conc")
    given = f"@{keys}" if keys else ""
    arms = ", ".join(sorted({arm_name(r) for r in found or rows}))
    if found:
        raise SystemExit(
            f"daily-recipe: c{spec['conc']}{given} fits {len(found)} arms of the lane; "
            f"add @arm=NAME (or tp=, kv=, ep=, dcp=): {arms}"
        )
    raise SystemExit(f"daily-recipe: no arm of the lane serves c{spec['conc']}{given}; its arms: {arms}")


def throughput(
    infx: SimpleNamespace, recipe: dict, framework: str, environment: dict
) -> tuple[dict, list[str]]:
    """(the recipe as the lane's run at the point serves it, the keys that leaves out): InferenceX's
    ``build_overrides`` applied, which simulates a speculative worker's golden acceptance on a throughput run (and
    drops what does not go with it) or turns a simulated one back into verification on a run that verifies."""
    try:
        overrides = infx.build_overrides(recipe, framework, environment)
    except ValueError as error:
        raise SystemExit(
            f"daily-recipe: no golden acceptance length for {environment['MODEL_PREFIX']} ({error})"
        ) from error
    out, unset = copy.deepcopy(recipe), []
    pairs = iter(overrides)
    for flag, target in zip(pairs, pairs):
        path, _, value = target.partition("=")
        *parents, key = path.split(".")
        node = out
        for part in parents:
            node = node.setdefault(part, {})
        if flag == "--unset":
            if node.pop(key, None) is not None:
                unset.append(key)
        else:
            node[key] = json.loads(value)
    return out, unset


def _agg(recipe: dict) -> dict:
    return recipe.get("roles", {}).get("agg", {})


def _unset(value) -> str:
    return "unset" if value is None else _show(value)


def _show(value) -> str:
    if value is None or value is False:
        return "off"
    if value is True:
        return "on"
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= 40 else text[:37] + "..."


def per_point(
    mine: dict, others: list[tuple[int, dict]], point: int, scope: str = "every concurrency"
) -> list[str]:
    """Each argument and variable the lane sets differently at another daily point than at ``point``, which one
    server for every concurrency fixes at its value there."""
    out = []
    here = {
        **{f"args.{k}": v for k, v in _agg(mine).get("args", {}).items()},
        **{f"env.{k}": v for k, v in _agg(mine).get("env", {}).items()},
    }
    keys = sorted(
        {k for k in here}
        | {f"{part}.{k}" for _, r in others for part in ("args", "env") for k in _agg(r).get(part, {})}
    )
    for key in keys:
        part, name = key.split(".", 1)
        if part == "args" and name in sum(ADMISSION.values(), ()):
            continue
        theirs = dict.fromkeys((c, json.dumps(_agg(r).get(part, {}).get(name))) for c, r in others)
        differ = [(c, json.loads(v)) for c, v in theirs if v != json.dumps(here.get(key))]
        if differ:
            out.append(
                f"{name} {_show(here.get(key))} at {scope}, as at c{point} "
                f"(the lane's {', '.join(f'c{c}: {_show(v)}' for c, v in differ)})"
            )
    return out


def admission_notes(
    admission: int, keys: tuple[str, ...], points: list[tuple[int, dict]], scope: str = "every concurrency"
) -> list[str]:
    """The deviations of one server with the same admission, in each of ``keys``, at every concurrency, against what
    the lane sets at its points."""
    notes = []
    for key in keys:
        # a concurrency two arms serve is listed once a value
        lane = list(dict.fromkeys((c, json.dumps(_agg(r).get("args", {}).get(key))) for c, r in points))
        lane = [(c, json.loads(v)) for c, v in lane]
        same = {json.dumps(v) for _, v in lane} == {json.dumps(admission)}
        theirs = f"the lane's {', '.join(f'c{c}: {_unset(v)}' for c, v in lane)}"
        if key == keys[0]:
            notes.append(
                f"one server for {scope} of the daily e2e with admission 2x the highest "
                f"({admission} sequences" + (", as the lane's at every point)" if same else f"; {theirs})")
            )
        elif not same:
            notes.append(f"{key} {admission} at {scope}, as the admission ({theirs})")
    return notes


def emit(key: str, value, framework: str) -> list[str]:
    if value is None or value is False:
        return []
    if value is True:
        return [f"--{key}"]
    if isinstance(value, list) and framework == "sglang":
        return [f"--{key}", *map(str, value)]
    if isinstance(value, (dict, list)):
        return [f"--{key}", json.dumps(value)]
    return [f"--{key}", str(value)]


def daily_rows(infx: SimpleNamespace, lane: str, entry: dict) -> list[dict]:
    """The lane's points the daily e2e can take: its agentic ones, or its fixed-sequence ones at 8k1k."""
    return [
        row
        for row in infx.points(lane, entry, None)
        if row.get("scenario-type") == AGENTIC or (row.get("isl"), row.get("osl")) == DAILY_SEQUENCE
    ]


def build(args) -> tuple[dict, str, list[str]]:
    """(the recipe, the e2e.yaml block, the deviations its notes list)."""
    inferencex = Path(args.inferencex).resolve()
    infx = planner(inferencex)
    config_path, entry = lane_entry(inferencex, args.lane)
    framework = entry.get("framework")
    if framework not in IMAGES:
        raise SystemExit(f"daily-recipe: a vLLM or an SGLang lane only so far (this one is {framework})")
    if entry.get("multinode"):
        raise SystemExit("daily-recipe: a single-node lane only (the daily e2e serves one node)")
    commit = checkout_commit(inferencex)
    rows = daily_rows(infx, args.lane, entry)
    spec = checked_spec(point_spec(args.point)) if args.point else {}
    spec.setdefault("kv", args.kv_offloading)
    if "conc" not in spec:
        served = [r["conc"] for r in rows if fits(r, spec)]
        if not served:
            raise SystemExit(f"daily-recipe: the lane has no arm with KV offloading {spec['kv']}")
        spec["conc"] = max(served)
    row = resolve(rows, spec)
    point, tp = row["conc"], int(row.get("tp") or 1)
    name, recipe = infx.variant(row)
    concs = [int(c) for c in args.conc.split(",")]
    # the lane's points of the same tensor parallel size at the other daily concurrencies, each as InferenceX runs it
    others = [
        (r["conc"], infx.variant(r)[1])
        for r in sorted(rows, key=lambda r: r["conc"])
        if int(r.get("tp") or 1) == tp and r["conc"] in concs and r["conc"] != point
    ]
    environment = {
        **infx.environment(row),
        "EVAL_ONLY": "true" if args.real_acceptance else "false",
        "IS_AGENTIC": "1",
    }
    served, unset = throughput(infx, recipe, framework, environment)
    agg = _agg(served)
    values = dict(agg.get("args", {}))
    env = {k: str(v) for k, v in agg.get("env", {}).items()}
    if framework == "vllm" and int(values.get("data-parallel-size") or 1) > 1:
        raise SystemExit(
            f"daily-recipe: c{point} of {arm_name(row)} serves data parallel ({values['data-parallel-size']} "
            "replicas); a daily recipe serves one tensor-parallel group"
        )
    admission = 2 * max(concs)
    scope = getattr(args, "scope", None) or "every concurrency"
    # the running requests, and the decode graphs sized by them where the lane sets those
    admitted = tuple(k for k in ADMISSION[framework] if k == ADMISSION[framework][0] or k in values)
    deviations = admission_notes(
        admission, admitted, sorted([(point, recipe), *others], key=lambda p: p[0]), scope
    )
    deviations += per_point(recipe, others, point, scope)
    mono = MONOKERNEL[framework]
    if values.get(mono) and not args.keep_monokernel:
        del values[mono]
        deviations.append(
            f"no --{mono}, so every point is on ordinary decode (AKLR's monokernels are mono's)"
        )
    extra = values.get("additional-config")
    if framework == "vllm" and isinstance(extra, str) and not args.keep_monokernel:
        extra = json.loads(extra)
        if extra.get("decode_backend") == "latency_specialized":
            del extra["decode_backend"]
            values["additional-config"] = json.dumps(extra, separators=(",", ":"))
            deviations.append(
                "no decode_backend latency_specialized in additional-config, so every point is on ordinary decode "
                "(AKLR's monokernels are mono's)"
            )
    for key in admitted:
        values[key] = admission
    if not any(k in values for k in TP_FLAGS):
        values["tensor-parallel-size"] = tp
        deviations.append(
            f"tensor-parallel-size {tp} written out (the lane leaves it to the engine's default)"
        )
    if spec["kv"] == "none" and any(r.get("kv-offloading", "none") != "none" for r in rows):
        deviations.append("the KV cache on the GPUs at every point (the lane's offload arms left out)")
    if values.get("tokenizer-path") == entry["model"]:
        del values["tokenizer-path"]
        deviations.append(
            "no tokenizer-path: the server reads the tokenizer of the snapshot it serves (the lane names the model's "
            "repository, which resolves to the hub's refs/main)"
        )
    vllm_prefix = (
        framework == "vllm" and not values.get("kv-transfer-config") and not args.keep_prefix_caching
    )
    if vllm_prefix:
        was = values.get("enable-prefix-caching")
        values["enable-prefix-caching"] = False  # written as --no-enable-prefix-caching
        if was is not False:
            deviations.append(
                "prefix caching off (the daily random prompts share no prefix"
                + ("; vLLM turns it on by default)" if was is None else ")")
            )
    if (
        framework == "sglang"
        and not args.keep_prefix_caching
        and not values.get("disable-radix-cache")
        and not any(values.get(k) for k in KEEPS_RADIX)
    ):
        values["disable-radix-cache"] = True
        deviations.append("the radix cache off (the daily random prompts share no prefix)")
    length = None if args.real_acceptance else infx.acceptance_length(recipe, framework, environment)
    if length is not None:
        tokens = infx.spec_parameters(agg, framework)["num_speculative_tokens"]
        deviations.append(
            f"{'synthetic rejection' if framework == 'vllm' else 'simulated acceptance'} at InferenceX's golden "
            f"acceptance length {length:g} of {tokens} draft tokens, as the lane's throughput runs"
        )
    elif infx.spec_parameters(_agg(recipe), framework) != infx.spec_parameters(agg, framework):
        deviations.append(
            "the lane's simulated acceptance turned into verification (the draft verifies for real)"
        )
    if unset:
        deviations.append(
            f"{', '.join(unset)} of the lane left out, as InferenceX's "
            + ("throughput runs leave them out" if length is not None else "runs that verify leave them out")
        )
    stack = json.loads((Path(args.aklr) / "stack.json").read_text())
    image = stack.get(IMAGES[framework], "")
    deviations.append(
        f"stack.json's framework image ({image.split('@')[0]}) in place of the lane's ({entry['image'].split('@')[0]})"
        + (", on that image's own AITER" if args.aiter == "image" else ", with stack.json's AITER")
        + (f" ({args.aiter_note})" if args.aiter_note else "")
    )
    env.setdefault("HF_HUB_OFFLINE", "1")
    deviations.append("HF_HUB_OFFLINE of every e2e recipe")
    if framework == "vllm":
        was = env.get("VLLM_ENGINE_READY_TIMEOUT_S")
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = str(READY_S)
        if was not in (None, str(READY_S)):
            deviations.append(f"the {READY_S} s ready timeout of every e2e recipe (the lane's {was})")
    command = (
        ["vllm", "serve", "${E2E_MODEL_PATH}"]
        if framework == "vllm"
        else ["python3", "-m", "sglang.launch_server", "--model-path", "${E2E_MODEL_PATH}"]
    )
    command += emit("served-model-name", values.get("served-model-name") or entry["model"], framework)
    command += ["--host", "127.0.0.1", "--port", "${E2E_PORT}"]
    for key in sorted(k for k in values if k not in HEAD):
        if key == "enable-prefix-caching" and vllm_prefix:
            command.append("--no-enable-prefix-caching")
        else:
            command += emit(key, values[key], framework)
    tp = int(next(values[k] for k in TP_FLAGS if k in values))
    scenario = row.get("scenario-type") or f"{row.get('isl')}/{row.get('osl')} fixed-sequence"
    notes = (
        f"InferenceX at {commit[:9]}: the lane {args.lane} ({config_path.relative_to(inferencex)}), its {scenario} arm "
        f"(tp {tp}, kv-offloading {row.get('kv-offloading', 'none')}, spec-decoding {row.get('spec-decoding', 'none')}) "
        f"as its c{point} point takes it from {row['srt-recipe'].partition(':')[0]}"
        + (f":{name}" if name else "")
        + ": every base argument and environment variable"
        + (f" and the {name} overrides" if name else "")
        + ". Deviations: "
        + "; ".join(deviations)
        + "."
    )
    recipe = {"schema": 1, "gpus": tp, "served_model_name": values.get("served-model-name") or entry["model"]}
    if args.aiter == "stack":
        recipe["aiter"] = "stack"
    recipe["launch"] = {"command": command, "env": dict(sorted(env.items()))}
    recipe["runtime"] = {"ready_timeout_s": READY_S, "poll_s": 10, "point_timeout_s": 3600}
    recipe["notes"] = notes
    revision = args.revision or _hub_revision(args.hub, entry["model"])
    block = (
        f"  {scalar(model_id(args, entry))}:\n"
        f"    display_name: {scalar(args.display_name or entry['model'].split('/')[-1])}\n"
        f"    family: {scalar(args.family)}\n"
        "    weights:\n"
        f"      repo: {scalar(entry['model'])}\n"
        f"      revision: {scalar(revision)}\n"
        f"    concurrency: [{', '.join(str(c) for c in getattr(args, 'daily', None) or concs)}]\n"
    )
    return recipe, block, deviations


def with_servers(args) -> tuple[dict, str, list[str]]:
    """``build`` for the main server, at the concurrencies no ``--server`` takes, and each further server at its own
    point; the recipe lists those under ``servers``, each with its own notes."""
    concs = [int(c) for c in args.conc.split(",")]
    specs = []
    for spec in args.server:
        served, _, point = spec.partition("@")
        if not point:
            raise SystemExit(f"daily-recipe: --server {spec}: CONCS@POINT, as 1,2@1")
        specs.append(([int(c) for c in served.split(",")], point))
    taken = [c for served, _ in specs for c in served]
    if len(set(taken)) != len(taken) or not set(taken) < set(concs):
        raise SystemExit(
            "daily-recipe: --server takes distinct daily concurrencies and leaves the main server some"
        )
    if not specs:
        return build(args)

    def scope(served: list[int]) -> str:
        return ", ".join(f"c{c}" for c in served)

    def at(served: list[int], **more) -> SimpleNamespace:
        return SimpleNamespace(
            **{
                **vars(args),
                "conc": ",".join(map(str, served)),
                "scope": scope(served),
                "daily": concs,
                **more,
            }
        )

    rest = [c for c in concs if c not in taken]
    recipe, block, deviations = build(at(rest))
    notes = recipe.pop("notes")
    recipe["servers"] = []
    for served, point in specs:
        made, _, theirs = build(at(served, point=point))
        if (made["gpus"], made["served_model_name"]) != (recipe["gpus"], recipe["served_model_name"]):
            raise SystemExit(
                f"daily-recipe: the {scope(served)} server is not the main server's size or name"
            )
        recipe["servers"].append({"concurrency": served, "launch": made["launch"], "notes": made["notes"]})
        deviations += [f"{scope(served)}: {d}" for d in theirs]
    recipe["notes"] = notes
    return recipe, block, deviations


def _hub_revision(hub: str | None, repo: str) -> str:
    if not hub:
        return "<the revision the HF hub holds>"
    ref = Path(hub) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else "<no refs/main in the hub>"


def hub_gaps(hub: str | None, repo: str, revision: str, agentx: bool) -> list[str]:
    """What keeps the hub's copy of ``repo`` at ``revision`` from serving it: no snapshot, no weight shards (refs/main
    can name a snapshot of the metadata alone), the shards its index names missing; for AgentX, a refs/main that is
    not exactly the revision (its runtime's offline tokenizer reads the ref verbatim)."""
    if not hub or revision.startswith("<"):
        return []
    model = Path(hub) / ("models--" + repo.replace("/", "--"))
    snapshot = model / "snapshots" / revision
    gaps = []
    if not snapshot.is_dir():
        return [f"the hub has no snapshot {revision} of {repo}"]
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text()).get("weight_map", {}).values()))
    else:
        shards = sorted(path.name for path in snapshot.glob("*.safetensors"))
    missing = [name for name in shards if not (snapshot / name).exists()]
    if not shards:
        gaps.append(f"the hub's snapshot {revision[:9]} of {repo} holds no safetensors")
    elif missing:
        gaps.append(
            f"the hub's snapshot {revision[:9]} of {repo} lacks {len(missing)} of {len(shards)} weight shards "
            f"({missing[0]}...): a sweep cannot load it"
        )
    ref = model / "refs" / "main"
    if agentx and (not ref.is_file() or ref.read_text() != revision):
        gaps.append(
            f"refs/main of {repo} is {repr(ref.read_text()) if ref.is_file() else 'missing'}, not {revision!r}: "
            "AgentX's runtime wants exactly the revision in it, no trailing newline"
        )
    return gaps


def add_arguments(p) -> None:
    p.add_argument(
        "--inferencex",
        required=True,
        help="InferenceX's inferencex-e2e directory, at benchmarks/inferencex.yaml's commit",
    )
    p.add_argument("--lane", required=True, help="the lane's id in configs/<vendor>-master.yaml")
    p.add_argument("--conc", default="1,2,8,16,48", help="the daily concurrencies (e2e.yaml's for the model)")
    p.add_argument(
        "--point",
        default=None,
        help="the lane point the server is taken at: CONC[@kv=dram+tp=4+ep=..+dcp=..+arm=NAME] (default the highest "
        "concurrency of the arm --kv-offloading names)",
    )
    p.add_argument(
        "--server",
        action="append",
        default=[],
        metavar="CONCS@POINT",
        help="a further server for some daily concurrencies, taken at another point of the lane: 1,2@1 serves c1 and "
        "c2 as the lane's c1 point; POINT as --point (repeatable; the main server serves the rest)",
    )
    p.add_argument(
        "--kv-offloading",
        choices=("none", "dram"),
        default="none",
        help="the lane's arm by its KV offloading (default none: the KV cache on the GPUs)",
    )
    p.add_argument(
        "--aiter",
        choices=("image", "stack"),
        default="image",
        help="the AITER the image serves on: its own, or stack.json's installed over it (the one with aiter.plugin)",
    )
    p.add_argument("--aiter-note", default="", help="why that AITER, for the notes")
    p.add_argument("--keep-prefix-caching", action="store_true")
    p.add_argument("--keep-monokernel", action="store_true", help="keep the lane's framework monokernel flag")
    p.add_argument(
        "--real-acceptance",
        action="store_true",
        help="the draft verified for real, as InferenceX's runs that verify: no golden acceptance length (speed and "
        "accuracy at once)",
    )
    p.add_argument(
        "--aklr", default=str(DEFAULT_AKLR_ROOT), help="the AKLR checkout (its stack.json; default this one)"
    )
    p.add_argument(
        "--hub", default=None, help="an HF hub cache holding the model (its refs/main: the revision)"
    )
    p.add_argument("--revision", default=None)
    p.add_argument(
        "--model-id",
        default=None,
        help="the model's id in e2e.yaml and agentx.yaml (default <model-prefix>-<precision>, without dots)",
    )
    p.add_argument("--display-name", default=None)
    p.add_argument("--family", required=True, help="e2e.yaml's family: the recipe's directory")
    p.add_argument("--out", default=None, help="the daily e2e recipe file to write")
    p.add_argument(
        "--agentx-points",
        default=None,
        help="the lane's AgentX points to write a recipe for: CONC[@kv=dram+tp=4...] comma-separated, or a YAML file "
        "(see agentx_recipe.py); with --agentx-out",
    )
    p.add_argument("--agentx-out", default=None, help="the AgentX recipe file to write")
    p.add_argument(
        "--precision", default=None, help="agentx.yaml's precision of the model (default the lane's)"
    )


def run(args) -> int:
    if bool(args.agentx_points) != bool(args.agentx_out):
        raise SystemExit("daily-recipe: --agentx-points and --agentx-out go together")
    if not args.out and not args.agentx_out:
        raise SystemExit(
            "daily-recipe: --out (the daily e2e recipe), --agentx-out (its AgentX points) or both"
        )
    _, entry = lane_entry(Path(args.inferencex).resolve(), args.lane)
    revision = args.revision or _hub_revision(args.hub, entry["model"])
    for gap in hub_gaps(args.hub, entry["model"], revision, bool(args.agentx_out)):
        print(f"daily-recipe: warning: {gap}", file=sys.stderr)
    if args.agentx_out:
        from . import agentx_recipe

        agentx_recipe.run(args)
        if not args.out:
            return 0
    recipe, block, deviations = with_servers(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recipe, indent=1) + "\n")
    print(f"recipe: {out}")
    print("e2e.yaml models: (its targets as the family's other rows)")
    print(block, end="")
    print("deviations, in its notes:")
    for d in deviations:
        print(f"  - {d}")
    return 0
