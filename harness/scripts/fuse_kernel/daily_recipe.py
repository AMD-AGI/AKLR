"""A model's daily e2e recipe from an InferenceX lane: ``fuse_kernel daily-recipe``.

The daily e2e (``benchmarks/e2e_perf``) serves each model by one recipe, ``recipes/<family>/<target>/<framework>/
serving.<model>.json``, one server for every concurrency of e2e.yaml, AKLR off then on. A model that is not in it yet
takes its serving from the InferenceX lane its owners run (``configs/<vendor>-master.yaml``: the lane's image, model,
search space; ``benchmarks/single_node/srt-slurm-recipes/<srt-recipe-dir>/<file>[:<selector>]``: the base arguments and
environment, and the ``override_*`` and ``zip_override_*`` variants of per-point values), as the rows already there
took theirs. A vLLM or an SGLang lane:

- the lane's arm without KV offload (``--kv-offloading dram`` for its offload arm), at the point the arm serves
  highest or ``--point``: the variant InferenceX's own planner binds to that point, every base argument and variable
  with the variant's values merged over them (its own ``expand_variants``, imported from the checkout);
- one server for every daily concurrency, admission 2x the highest;
- prefix caching off: the daily random prompts share no prefix (``--keep-prefix-caching`` keeps the lane's; an SGLang
  lane with a host cache keeps its radix cache anyway);
- a speculative draft's verification replaced by acceptance at the golden length of its token count, as the lane's
  throughput runs do (synthetic rejection on vLLM, ``SGLANG_SIMULATE_ACC_*`` on SGLang; the length is InferenceX's
  own ``golden_length``): the target does not check the drafts, so such a recipe measures speed, not accuracy
  (``--real-acceptance`` keeps the lane's verification);
- no framework monokernel flag (``--monokernel``, ``--enable-amd-monokernel``; ``--keep-monokernel`` keeps the lane's):
  every point is on ordinary decode;
- the framework image stack.json names, on its own AITER (``--aiter image``, the recipe without the key) or on
  stack.json's (``--aiter stack``);
- ``HF_HUB_OFFLINE`` and the 7200 s ready timeout of every e2e recipe.

Every source is named at its commit in the recipe's notes, and every deviation from the lane listed there. The
e2e.yaml block to add is printed.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

HEAD = ("served-model-name", "host", "port", "model-path")
READY_S = 7200
SRT_RECIPES = "benchmarks/single_node/srt-slurm-recipes"
# the thinking mode InferenceX's AgentX throughput points take their golden acceptance length in
THINKING = "thinking_on"
IMAGES = {"vllm": "vllm_image", "sglang": "sglang_image"}
# e2e_perf's and AgentX's model_config.validate_id
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# a lane that offloads KV (a vLLM connector, an SGLang host cache) keeps the prefix cache it is built on
KEEPS_RADIX = ("enable-hierarchical-cache", "mamba-radix-cache-strategy")
# what InferenceX's synthetic_acceptance.build_overrides sets on an SGLang worker beside the length itself
SGLANG_SIMULATED = {
    "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
}
# the flag that turns the framework's own monokernel on, which the daily e2e leaves off: a point is ordinary decode
MONOKERNEL = {"vllm": "monokernel", "sglang": "enable-amd-monokernel"}
# the engine's flag for its running requests, and the one it sizes its decode graphs by
ADMISSION = {"vllm": ("max-num-seqs",), "sglang": ("max-running-requests", "cuda-graph-max-bs-decode")}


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


def planner(inferencex: Path) -> SimpleNamespace:
    """InferenceX's own reading of a recipe, from the checkout the lane is read from: the variants its planner binds
    to a point (``expand_variants``), a speculative worker's parameters, and the golden acceptance length its
    throughput runs simulate (``acceptance_length``); PyYAML and the standard library are all they need. The
    checkout's code is the reading at the commit the notes name, so a lane's selector, a null that deletes a key and
    a curve's identity mean what they mean there."""
    try:
        with on_path(inferencex):
            from infx.srt_slurm import synthetic_acceptance
            from infx.srt_slurm.variants import expand_variants

            acceptance_length, spec_parameters = (
                synthetic_acceptance.acceptance_length,
                synthetic_acceptance.spec_parameters,
            )
    except (ImportError, AttributeError) as error:
        raise SystemExit(
            f"daily-recipe: {inferencex} has no InferenceX planner to read the lane with: {error}"
        ) from error
    return SimpleNamespace(
        expand_variants=expand_variants, spec_parameters=spec_parameters, acceptance_length=acceptance_length
    )


def lane_entry(inferencex: Path, lane: str) -> tuple[Path, dict]:
    """The lane's master config file and its entry."""
    for path in sorted((inferencex / "configs").glob("*-master.yaml")):
        entry = (yaml.safe_load(path.read_text()) or {}).get(lane)
        if entry:
            return path, entry
    raise SystemExit(f"daily-recipe: no lane {lane} in {inferencex / 'configs'}/*-master.yaml")


def model_id(args, entry: dict) -> str:
    """The model's id in e2e.yaml and agentx.yaml: ``--model-id``, else the lane's prefix and precision with what the
    ids do not allow (a dot) left out; refused when e2e_perf or AgentX would refuse it."""
    chosen = args.model_id or re.sub(
        r"[^a-z0-9_-]", "", f"{entry['model-prefix']}-{entry['precision']}".lower()
    )
    if not MODEL_ID.fullmatch(chosen):
        raise SystemExit(
            f"daily-recipe: model id {chosen!r} is not one e2e_perf and AgentX take ({MODEL_ID.pattern}); give --model-id"
        )
    return chosen


def arm(entry: dict, point: int | None, offload: str) -> tuple[str, dict, int]:
    """(scenario, the search-space arm whose KV offloading is ``offload`` and that serves ``point``, the point): the
    arm with the highest point, and that point, unless ``point`` is given."""
    highest = None
    for scenario, groups in entry.get("scenarios", {}).items():
        for group in groups:
            for a in group.get("search-space", []):
                concs = a.get("conc-list", [])
                if a.get("kv-offloading", "none") != offload or not concs:
                    continue
                if point is not None and point in concs:
                    return scenario, a, point
                if point is None and (highest is None or max(concs) > highest[2]):
                    highest = (scenario, a, max(concs))
    if highest is None:
        raise SystemExit(
            f"daily-recipe: the lane has no arm with KV offloading {offload}"
            + (f" at {point}" if point else "")
        )
    return highest


def _agg(recipe: dict) -> dict:
    return recipe.get("roles", {}).get("agg", {})


def _point(recipe: dict) -> str:
    return str(recipe.get("benchmark", {}).get("env", {}).get("CONC", ""))


def _tp(recipe: dict) -> int | None:
    """The tensor parallel size the recipe sets, None where it leaves the engine's."""
    size = _agg(recipe).get("args", {}).get("tensor-parallel-size")
    return None if size is None else int(size)


def variant(infx: SimpleNamespace, raw: dict, selector: str, point: int, tp: int) -> tuple[str, dict, list]:
    """(the variant's name, its recipe, the bundle's variants of the same tensor parallel size). A plain recipe is
    its own variant, and a bundle of the base alone is its base. With no selector the one whose CONC is ``point``
    and whose TP the arm's: srtctl runs each variant at its own point."""
    if "base" not in raw:
        return "", raw, []
    every = infx.expand_variants(raw, None)
    same = [(n, r) for n, r in every if _tp(r) in (None, tp)]
    if not selector and not any(_point(r) for _, r in every):
        return "", raw["base"], []  # no variant is for a point: the base is the recipe
    chosen = (
        infx.expand_variants(raw, selector)
        if selector
        else [(n, r) for n, r in same if _point(r) == str(point)]
    )
    if len(chosen) != 1:
        found = ", ".join(n for n, _ in chosen) or "none"
        raise SystemExit(
            f"daily-recipe: {len(chosen)} variants of the lane's recipe fit c{point} at TP{tp} ({found}); "
            "name one with --variant (override_<name> or zip_override_<name>[<i>])"
        )
    return chosen[0][0], chosen[0][1], same


def _unset(value) -> str:
    return "unset" if value is None else _show(value)


def _show(value) -> str:
    if value is None or value is False:
        return "off"
    if value is True:
        return "on"
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= 40 else text[:37] + "..."


def per_point(mine: dict, same: list, concs: list[int], point: int) -> list[str]:
    """Each argument and variable the lane sets differently at another daily point than at ``point``, which one
    server for every concurrency fixes at its value there."""
    out = []
    here = {
        **{f"args.{k}": v for k, v in _agg(mine).get("args", {}).items()},
        **{f"env.{k}": v for k, v in _agg(mine).get("env", {}).items()},
    }
    others = [
        (int(_point(r)), r)
        for _, r in same
        if _point(r).isdigit() and int(_point(r)) in concs and int(_point(r)) != point
    ]
    keys = sorted(
        {k for k in here}
        | {f"{part}.{k}" for _, r in others for part in ("args", "env") for k in _agg(r).get(part, {})}
    )
    for key in keys:
        part, name = key.split(".", 1)
        if part == "args" and name in sum(ADMISSION.values(), ()):
            continue
        theirs = [(c, _agg(r).get(part, {}).get(name)) for c, r in sorted(others, key=lambda x: x[0])]
        differ = [(c, v) for c, v in theirs if json.dumps(v) != json.dumps(here.get(key))]
        if differ:
            out.append(
                f"{name} {_show(here.get(key))} at every concurrency, as at c{point} "
                f"(the lane's {', '.join(f'c{c}: {_show(v)}' for c, v in differ)})"
            )
    return out


def lane_admission(
    recipe: dict, same: list, concs: list[int], point: int, framework: str
) -> dict[int, object]:
    """The lane's admission (its engine's running-requests flag) at each daily concurrency it has a variant for, and
    at ``point``."""
    key = ADMISSION[framework][0]
    lane = {point: _agg(recipe).get("args", {}).get(key)}
    for _, r in same:
        if _point(r).isdigit() and int(_point(r)) in concs:
            lane.setdefault(int(_point(r)), _agg(r).get("args", {}).get(key))
    return dict(sorted(lane.items()))


def admission_note(admission: int, lane: dict[int, object]) -> str:
    """The deviation of one server with the same admission at every concurrency, against what the lane sets at its
    points."""
    note = f"one server for every concurrency of the daily e2e with admission 2x the highest ({admission} sequences"
    if {json.dumps(v) for v in lane.values()} == {json.dumps(admission)}:
        return note + ", as the lane's at every point)"
    return note + f"; the lane's {', '.join(f'c{c}: {_unset(v)}' for c, v in lane.items())})"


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


def acceptance(
    infx: SimpleNamespace, entry: dict, a: dict, recipe: dict, framework: str
) -> tuple[float, int] | None:
    """(the golden acceptance length of the worker's draft, its draft tokens) where it speculates and its
    verification is not synthetic already, else None."""
    spec = infx.spec_parameters(_agg(recipe), framework)
    if not spec or (framework == "vllm" and spec.get("rejection_sample_method") == "synthetic"):
        return None
    environment = {
        "MODEL_PREFIX": entry["model-prefix"],
        "THINKING_MODE": THINKING,
        "EVAL_ONLY": "false",
        "IS_AGENTIC": "1",
        "SPEC_DECODING": str(a.get("spec-decoding", "none")),
    }
    try:
        length = infx.acceptance_length(recipe, framework, environment)
    except ValueError as error:
        raise SystemExit(
            f"daily-recipe: no golden acceptance length for {entry['model-prefix']} ({error})"
        ) from error
    return None if length is None else (length, spec["num_speculative_tokens"])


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
    scenario, a, point = arm(entry, args.point, args.kv_offloading)
    file, _, selector = a["srt-recipe"].partition(":")
    srt_path = inferencex / SRT_RECIPES / entry["srt-recipe-dir"] / file
    if not srt_path.is_file():
        raise SystemExit(
            f"daily-recipe: no single-node srt recipe {srt_path.relative_to(inferencex)} in the checkout"
        )
    name, recipe, same = variant(
        infx, yaml.safe_load(srt_path.read_text()), args.variant or selector, point, int(a.get("tp", 1))
    )
    agg = _agg(recipe)
    values = dict(agg.get("args", {}))
    env = {k: str(v) for k, v in agg.get("env", {}).items()}
    concs = [int(c) for c in args.conc.split(",")]
    admission = 2 * max(concs)
    deviations = [admission_note(admission, lane_admission(recipe, same, concs, point, framework))]
    deviations += per_point(recipe, same, concs, point)
    mono = MONOKERNEL[framework]
    if values.get(mono) and not args.keep_monokernel:
        del values[mono]
        deviations.append(
            f"no --{mono}, so every point is on ordinary decode (AKLR's monokernels are mono's)"
        )
    for key in ADMISSION[framework]:
        if key == ADMISSION[framework][0] or key in values:
            values[key] = admission
    if args.kv_offloading == "none" and any(
        s.get("kv-offloading", "none") != "none"
        for group in entry["scenarios"][scenario]
        for s in group.get("search-space", [])
    ):
        deviations.append("the KV cache on the GPUs at every point (the lane's offload arms left out)")
    vllm_prefix = (
        framework == "vllm"
        and values.get("enable-prefix-caching")
        and not values.get("kv-transfer-config")
        and not args.keep_prefix_caching
    )
    sglang_radix = (
        framework == "sglang"
        and not args.keep_prefix_caching
        and not values.get("disable-radix-cache")
        and not any(values.get(k) for k in KEEPS_RADIX)
    )
    if vllm_prefix:
        deviations.append("prefix caching off (the daily random prompts share no prefix)")
    if sglang_radix:
        values["disable-radix-cache"] = True
        deviations.append("the radix cache off (the daily random prompts share no prefix)")
    gold = None if args.real_acceptance else acceptance(infx, entry, a, recipe, framework)
    if args.real_acceptance and framework == "sglang":
        # InferenceX unsets the simulation of a run that verifies for real, as here
        for key in ("SGLANG_SIMULATE_ACC_LEN", *SGLANG_SIMULATED):
            if env.pop(key, None) is not None:
                deviations.append(f"{key} of the lane left out (the draft verifies for real)")
    if gold is not None:
        length, tokens = gold
        if framework == "vllm":
            spec = values["speculative-config"]
            spec = json.loads(spec) if isinstance(spec, str) else dict(spec)
            spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=length)
            values["speculative-config"] = json.dumps(spec)
        else:
            env.update(SGLANG_SIMULATE_ACC_LEN=f"{length:g}", **SGLANG_SIMULATED)
        deviations.append(
            f"{'synthetic rejection' if framework == 'vllm' else 'simulated acceptance'} at InferenceX's golden "
            f"acceptance length {length:g} of {tokens} draft tokens, as the lane's throughput runs"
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
    commit = (
        subprocess.run(
            ["git", "-C", str(inferencex), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or "?"
    )
    tp = int(values.get("tensor-parallel-size", a.get("tp", 1)))
    notes = (
        f"InferenceX at {commit}: the lane {args.lane} ({config_path.relative_to(inferencex)}), its {scenario} arm "
        f"(tp {tp}, kv-offloading {a.get('kv-offloading', 'none')}, spec-decoding {a.get('spec-decoding', 'none')}) "
        f"as its c{point} point takes it from {srt_path.relative_to(inferencex)}"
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
        f"  {model_id(args, entry)}:\n"
        f"    display_name: {args.display_name or entry['model'].split('/')[-1]}\n"
        f"    family: {args.family}\n"
        "    weights:\n"
        f"      repo: {entry['model']}\n"
        f"      revision: {revision}\n"
        f"    concurrency: [{', '.join(str(c) for c in concs)}]\n"
    )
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
    if agentx and ref.is_file() and ref.read_text() != revision:
        gaps.append(
            f"refs/main of {repo} is {ref.read_text()!r}, not {revision!r}: AgentX's runtime wants exactly the "
            "revision in it, no trailing newline"
        )
    return gaps


def add_arguments(p) -> None:
    p.add_argument(
        "--inferencex", required=True, help="InferenceX's inferencex-e2e directory, at e2e.yaml's client"
    )
    p.add_argument("--lane", required=True, help="the lane's id in configs/<vendor>-master.yaml")
    p.add_argument("--conc", default="1,2,8,16,48", help="the daily concurrencies (e2e.yaml's for the model)")
    p.add_argument(
        "--point", type=int, default=None, help="the lane point the arm is taken at (default its highest)"
    )
    p.add_argument(
        "--kv-offloading",
        choices=("none", "dram"),
        default="none",
        help="the lane's arm by its KV offloading (default none: the KV cache on the GPUs)",
    )
    p.add_argument(
        "--variant",
        default=None,
        help="the srt recipe's variant (override_<name> or zip_override_<name>[<i>]) when the lane's row names none "
        "and several fit the point",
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
        help="keep the lane's verification of the draft: no golden acceptance length (speed and accuracy at once)",
    )
    p.add_argument("--aklr", default=".", help="the AKLR checkout (its stack.json)")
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
    recipe, block, deviations = build(args)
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
