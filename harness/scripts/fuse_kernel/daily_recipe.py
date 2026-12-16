"""A model's daily e2e recipe from an InferenceX lane: ``fuse_kernel daily-recipe``.

The daily e2e (``benchmarks/perf/e2e_perf``) serves each model by one recipe, ``recipes/<family>/<target>/<framework>/
serving.<model>.json``, one server for every concurrency of e2e.yaml, AKLR off then on. A model that is not in it yet
takes its serving from the InferenceX lane its owners run (``configs/<vendor>-master.yaml``: the lane's image, model,
search space; ``benchmarks/single_node/srt-slurm-recipes/<srt-recipe-dir>/<srt-recipe>``: the base arguments and
environment, and ``zip_override_*`` blocks of per-concurrency values), as the rows already there took theirs:

- the lane's arm without KV offload, at the point the arm serves highest (its last ``conc-list`` entry) or ``--point``:
  every base argument and variable, and each ``zip_override`` value at that point;
- one server for every daily concurrency, admission (``max-num-seqs``) 2x the highest;
- prefix caching off: the daily random prompts share no prefix (``--keep-prefix-caching`` keeps the lane's);
- a speculative draft's rejection replaced by synthetic rejection at the golden acceptance length of its token count
  (``infx/golden_al_distribution``), as the lane's throughput runs do;
- the framework image stack.json names, on its own AITER (``--aiter image``, the recipe without the key) or on stack.json's
  (``--aiter stack``);
- ``HF_HUB_OFFLINE`` and the 7200 s ready timeout of every e2e recipe.

Every source is named at its commit in the recipe's notes, and every deviation from the lane listed there. The e2e.yaml
block to add is printed.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import yaml

HEAD = ("served-model-name", "host", "port")
READY_S = 7200


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def lane_entry(inferencex: Path, lane: str) -> tuple[Path, dict]:
    """The lane's master config file and its entry."""
    for path in sorted((inferencex / "configs").glob("*-master.yaml")):
        entry = (yaml.safe_load(path.read_text()) or {}).get(lane)
        if entry:
            return path, entry
    raise SystemExit(f"daily-recipe: no lane {lane} in {inferencex / 'configs'}/*-master.yaml")


def arm(entry: dict, point: int | None) -> tuple[str, dict, int]:
    """(scenario, the search-space arm without KV offload serving ``point``, the point)."""
    for scenario, arms in entry.get("scenarios", {}).items():
        for spaces in arms:
            for a in spaces.get("search-space", []):
                if a.get("kv-offloading", "none") != "none":
                    continue
                concs = a.get("conc-list", [])
                if point is None or point in concs:
                    return scenario, a, point if point is not None else max(concs)
    raise SystemExit(
        "daily-recipe: the lane has no arm without KV offload" + (f" at {point}" if point else "")
    )


def zip_values(srt: dict, point: int) -> tuple[str, dict, dict]:
    """(the zip_override serving ``point``, its arguments at the point, its per-point lists)."""
    for name, block in srt.items():
        if not name.startswith("zip_override"):
            continue
        concs = [str(c) for c in block.get("benchmark", {}).get("env", {}).get("CONC", [])]
        if str(point) not in concs:
            continue
        i = concs.index(str(point))
        args = block.get("roles", {}).get("agg", {}).get("args", {})
        at = {k: (v[i] if isinstance(v, list) else v) for k, v in args.items()}
        return name, at, {k: v for k, v in args.items() if isinstance(v, list)} | {"CONC": concs}
    return "", {}, {}


def golden(inferencex: Path, prefix: str, method: str, tokens: int, thinking: bool) -> tuple[Path, float]:
    """The golden acceptance length of ``tokens`` draft tokens from the lane model's file for ``method``."""
    for path in sorted((inferencex / "infx" / "golden_al_distribution").glob(f"*__{method}__*.yaml")):
        data = yaml.safe_load(path.read_text()) or {}
        for model, modes in data.items():
            if _norm(model) != _norm(prefix) or not isinstance(modes, dict):
                continue
            mode = modes.get("thinking_on" if thinking else "thinking_off") or next(iter(modes.values()))
            if tokens in mode:
                return path, float(mode[tokens])
    raise SystemExit(f"daily-recipe: no golden acceptance length for {prefix} {method} at {tokens} tokens")


def emit(key: str, value) -> list[str]:
    if value is None or value is False:
        return []
    if value is True:
        return [f"--{key}"]
    if isinstance(value, (dict, list)):
        return [f"--{key}", json.dumps(value)]
    return [f"--{key}", str(value)]


def build(args) -> tuple[dict, str]:
    inferencex = Path(args.inferencex).resolve()
    config_path, entry = lane_entry(inferencex, args.lane)
    scenario, a, point = arm(entry, args.point)
    srt_path = (
        inferencex / "benchmarks/single_node/srt-slurm-recipes" / entry["srt-recipe-dir"] / a["srt-recipe"]
    )
    srt = yaml.safe_load(srt_path.read_text())
    if entry.get("framework") != "vllm":
        raise SystemExit("daily-recipe: a vLLM lane only so far (its command is `vllm serve`)")
    agg = srt["base"]["roles"]["agg"]
    zip_name, at, lists = zip_values(srt, point)
    values = {**agg.get("args", {}), **at}
    env = {k: str(v) for k, v in {**agg.get("env", {})}.items()}
    concs = [int(c) for c in args.conc.split(",")]
    admission = 2 * max(concs)
    deviations = [
        f"one server for every concurrency of the daily e2e with admission 2x the highest ({admission} sequences, "
        "the lane 2x each point's)"
    ]
    for key, per in lists.items():
        if key in ("CONC", "max-num-seqs") or len({json.dumps(v) for v in per}) == 1:
            continue
        word = {None: "off", False: "off", True: "on"}
        mine = at.get(key)
        others = [
            f"c{c}: {word.get(v, v) if not isinstance(v, (dict, list)) else json.dumps(v)}"
            for c, v in zip(lists["CONC"], per)
            if json.dumps(v) != json.dumps(mine)
        ]
        deviations.append(
            f"{key} {word.get(mine, mine)} at every concurrency, as at c{point} (the lane's {', '.join(others)})"
        )
    values["max-num-seqs"] = admission
    if any(
        s.get("kv-offloading", "none") != "none"
        for spaces in entry["scenarios"][scenario]
        for s in spaces.get("search-space", [])
    ):
        deviations.append("the KV cache on the GPUs at every point (the lane's offload arms left out)")
    prefix_off = values.get("enable-prefix-caching") and not args.keep_prefix_caching
    if prefix_off:
        deviations.append("prefix caching off (the daily random prompts share no prefix)")
    gold = None
    if "speculative-config" in values:
        spec = json.loads(values["speculative-config"])
        if spec.get("rejection_sample_method") != "synthetic":
            gold_path, gold = golden(
                inferencex,
                entry["model-prefix"],
                spec["method"],
                int(spec["num_speculative_tokens"]),
                "reasoning-parser" in values,
            )
            spec["rejection_sample_method"] = "synthetic"
            spec["synthetic_acceptance_length"] = gold
            values["speculative-config"] = json.dumps(spec)
            deviations.append(
                f"synthetic rejection at the golden acceptance length {gold} of {spec['num_speculative_tokens']} "
                f"draft tokens ({gold_path.relative_to(inferencex)}), as the lane's throughput runs"
            )
    stack = json.loads((Path(args.aklr) / "stack.json").read_text())
    image = stack.get("vllm_image", "")
    deviations.append(
        f"stack.json's framework image ({image.split('@')[0]}) in place of the lane's ({entry['image'].split('@')[0]})"
        + (", on that image's own AITER" if args.aiter == "image" else ", with stack.json's AITER")
        + (f" ({args.aiter_note})" if args.aiter_note else "")
    )
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", str(READY_S))
    deviations.append("HF_HUB_OFFLINE of every e2e recipe")
    command = ["vllm", "serve", "${E2E_MODEL_PATH}"]
    command += emit("served-model-name", values.get("served-model-name"))
    command += ["--host", "127.0.0.1", "--port", "${E2E_PORT}"]
    for key in sorted(k for k in values if k not in HEAD):
        if key == "enable-prefix-caching" and prefix_off:
            command.append("--no-enable-prefix-caching")
        else:
            command += emit(key, values[key])
    commit = (
        subprocess.run(
            ["git", "-C", str(inferencex), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or "?"
    )
    tp = int(values.get("tensor-parallel-size", a.get("tp", 1)))
    notes = (
        f"InferenceX at {commit}: the lane {args.lane} ({config_path.relative_to(inferencex)}), its {scenario} arm "
        f"(tp {tp}, kv-offloading none, spec-decoding {a.get('spec-decoding', 'none')}) as its c{point} point takes it "
        f"from {srt_path.relative_to(inferencex)}: every base argument and environment variable"
        + (f" and the {zip_name} arguments" if zip_name else "")
        + ". Deviations: "
        + "; ".join(deviations)
        + "."
    )
    recipe = {"schema": 1, "gpus": tp, "served_model_name": values.get("served-model-name")}
    if args.aiter == "stack":
        recipe["aiter"] = "stack"
    recipe["launch"] = {"command": command, "env": dict(sorted(env.items()))}
    recipe["runtime"] = {
        "ready_timeout_s": int(env["VLLM_ENGINE_READY_TIMEOUT_S"]),
        "poll_s": 10,
        "point_timeout_s": 3600,
    }
    recipe["notes"] = notes
    revision = args.revision or _hub_revision(args.hub, entry["model"])
    block = (
        f"  {args.model_id or entry['model-prefix'] + '-' + entry['precision']}:\n"
        f"    display_name: {args.display_name or entry['model'].split('/')[-1]}\n"
        f"    family: {args.family}\n"
        "    weights:\n"
        f"      repo: {entry['model']}\n"
        f"      revision: {revision}\n"
        f"    concurrency: [{', '.join(str(c) for c in concs)}]\n"
    )
    return recipe, block


def _hub_revision(hub: str | None, repo: str) -> str:
    if not hub:
        return "<the revision the HF hub holds>"
    ref = Path(hub) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.is_file() else "<no refs/main in the hub>"


def add_arguments(p) -> None:
    p.add_argument(
        "--inferencex", required=True, help="InferenceX's inferencex-e2e directory, at e2e.yaml's client"
    )
    p.add_argument("--lane", required=True, help="the lane's id in configs/<vendor>-master.yaml")
    p.add_argument("--conc", default="1,2,8,16,48", help="the daily concurrencies (e2e.yaml's for the model)")
    p.add_argument(
        "--point", type=int, default=None, help="the lane point the arm is taken at (default its highest)"
    )
    p.add_argument("--aiter", choices=("image", "stack"), default="image")
    p.add_argument("--aiter-note", default="", help="why that AITER, for the notes")
    p.add_argument("--keep-prefix-caching", action="store_true")
    p.add_argument("--aklr", default=".", help="the AKLR checkout (its stack.json)")
    p.add_argument(
        "--hub", default=None, help="an HF hub cache holding the model (its refs/main: the revision)"
    )
    p.add_argument("--revision", default=None)
    p.add_argument("--model-id", default=None, help="e2e.yaml's id (default <model-prefix>-<precision>)")
    p.add_argument("--display-name", default=None)
    p.add_argument("--family", required=True, help="e2e.yaml's family: the recipe's directory")
    p.add_argument("--out", required=True, help="the recipe file to write")


def run(args) -> int:
    recipe, block = build(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recipe, indent=1) + "\n")
    print(f"recipe: {out}")
    print("e2e.yaml models: (its targets as the family's other rows)")
    print(block, end="")
    print("deviations, in its notes:")
    for d in recipe["notes"].split("Deviations: ", 1)[1].rstrip(".").split("; "):
        print(f"  - {d}")
    return 0
