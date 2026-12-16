"""AgentX points of an InferenceX lane as a recipe and a registry block: ``fuse_kernel daily-recipe --agentx-points``.

AgentX (``benchmarks/agentx``) measures a model at the points its InferenceX lane publishes, each at its own
concurrency, on the server InferenceX's recipe launches for that point, with the AgentX client's environment. Its
recipe, ``recipes/<family>/<target>/<framework>/serving.<model>.json``, lists the points to run, each with the
server's command and environment as InferenceX has them and the client's environment; ``agentx.yaml`` registers the
model and where its recipe comes from. Which points a model is measured at is a choice (the points on the lane's
measured Pareto frontier, as an issue lists them), so the points are an input: a small list that can be copied from an
issue,

- inline, ``--agentx-points '1,4@kv=dram,24@dcp=4'``: each ``CONC`` or ``CONC@KEY=VALUE[+KEY=VALUE...]``, the keys
  ``kv`` (none or dram), ``tp``, ``ep``, ``dcp`` and ``arm`` (the arm's name) choosing among the lane's arms that
  serve ``CONC``; or
- a YAML file, ``--agentx-points points.yaml``: a list, or ``points:`` with a list, of ``CONC`` or
  ``{conc: 4, kv: dram, tp: 4}``.

A point that fits more than one arm of the lane is refused with the arms it fits. Each point is what the lane's
planner binds to it (the variant of its concurrency and tensor parallel size, merged over the base), with the
verification of a speculative draft replaced by acceptance at the golden length of its draft tokens, as the lane's
throughput runs inject it; ``HF_HUB_OFFLINE`` is added, and the ready timeout is the lane's (7200 s where it sets none). Nothing else
of the lane's is changed: a point keeps its admission, its prefix cache and its monokernel flag.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import daily_recipe as dr

AGENTIC = "agentic-coding"
KEYS = {"kv": "kv-offloading", "tp": "tp", "ep": "ep", "dcp": "dcp-size"}
# the AgentX client's environment that no lane sets: the values every recipe of AgentX has
CLIENT = {
    "AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS": "3600",
    "AIPERF_EXPERIMENTAL_FAST": "0",
    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID": "false",
    "AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING": "1",
    "DURATION": "3600",
    "ENABLE_AGENTX_POWER": "false",
    "EVAL_ONLY": "false",
    "IS_AGENTIC": "1",
    "IS_MULTINODE": "false",
    "REQUIRE_POWER": "0",
}
# the client environment InferenceX binds to a point: which of the point's workflow variables are the AgentX client's
POINT_ENVIRONMENT = (
    "CONC",
    "TP",
    "EP_SIZE",
    "PP_SIZE",
    "DCP_SIZE",
    "PCP_SIZE",
    "DP_ATTENTION",
    "KV_OFFLOADING",
    "TOTAL_CPU_DRAM_GB",
    "MODEL",
    "MODEL_PREFIX",
    "PRECISION",
    "FRAMEWORK",
)
RUNNER_LABEL = "conductor-mi355x"
CONFIG_FILE = "inferencex-e2e/configs/amd-master.yaml"


def parse(text: str) -> list[dict]:
    """The points of ``--agentx-points``: a YAML file's, or the inline list's. Each is ``{conc, kv?, tp?, ep?, dcp?,
    arm?}``."""
    path = Path(text)
    if "@" not in text and "," not in text and path.is_file():
        data = yaml.safe_load(path.read_text())
        raw = data.get("points", []) if isinstance(data, dict) else data
    else:
        raw = []
        for token in text.replace(";", ",").split(","):
            token = token.strip()
            if not token:
                continue
            conc, _, rest = token.partition("@")
            item: dict = {"conc": conc}
            for pair in filter(None, rest.split("+")):
                key, _, value = pair.partition("=")
                item[key.strip()] = value.strip()
            raw.append(item)
    points = []
    for item in raw or []:
        item = dict(item) if isinstance(item, dict) else {"conc": item}
        try:
            conc = int(item.pop("conc"))
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit(f"daily-recipe: an AgentX point needs a concurrency: {item!r}") from error
        unknown = sorted(set(item) - set(KEYS) - {"arm"})
        if unknown:
            raise SystemExit(
                f"daily-recipe: an AgentX point has no key {', '.join(unknown)} (kv, tp, ep, dcp, arm)"
            )
        points.append({"conc": conc, **{k: str(v) for k, v in item.items()}})
    if not points:
        raise SystemExit("daily-recipe: --agentx-points has no point")
    return points


def name(row: dict) -> str:
    """The arm's name in the recipe: its parallelism, KV offloading and speculation, as AgentX's recipes name them."""
    backend = (row.get("kv-offload-backend") or {}).get("name")
    spec = row.get("spec-decoding", "none")
    return (
        f"tp{row.get('tp') or 1}-ep{row.get('ep') or 1}"
        + (f"-dcp{row['dcp-size']}" if int(row.get("dcp-size") or 1) > 1 else "")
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
        row["conc"] == spec["conc"]
        and all(str(have[k]) == spec[k] for k in KEYS if k in spec)
        and spec.get("arm", name(row)) == name(row)
    )


def resolve(rows: list[dict], spec: dict) -> dict:
    """The one row of the lane that serves the point, else refused with the arms that do (or, with none, the arms it
    has)."""
    found = [row for row in rows if fits(row, spec)]
    if len(found) == 1:
        return found[0]
    keys = "+".join(f"{k}={v}" for k, v in spec.items() if k != "conc")
    given = f"@{keys}" if keys else ""
    arms = ", ".join(sorted({name(r) for r in found or rows}))
    if found:
        raise SystemExit(
            f"daily-recipe: c{spec['conc']}{given} fits {len(found)} arms of the lane; add @arm=NAME (or tp=, kv=, ep=, dcp=): {arms}"
        )
    raise SystemExit(f"daily-recipe: no arm of the lane serves c{spec['conc']}{given}; its arms: {arms}")


def machine(inferencex: Path) -> SimpleNamespace:
    """InferenceX's own expansion of a lane into its points (each with its DRAM share, from the runners' inventory) and
    its selection of the one recipe variant the launcher runs for a point, from the checkout."""
    try:
        with dr.on_path(inferencex, fresh=False):
            from infx.matrix.generate import FullSweepOptions, expand_full_sweep
            from infx.matrix.validation import load_runner_file
            from infx.srt_slurm.generate import point_environment
            from infx.srt_slurm.single_node import select_recipe
            from infx.srt_slurm.variants import expand_variants
    except ImportError as error:
        raise SystemExit(
            f"daily-recipe: {inferencex} has no InferenceX matrix to read an AgentX point with: {error}"
        ) from error
    runners = load_runner_file(str(inferencex / "configs" / "runners.yaml"))

    def points(lane: str, entry: dict) -> list[dict]:
        options = FullSweepOptions(scenario_types=[AGENTIC])
        with dr.on_path(inferencex, fresh=False):
            return expand_full_sweep({lane: entry}, runners, options=options, root=inferencex)

    def variant(row: dict) -> dict:
        """The recipe variant InferenceX runs for the point."""
        try:
            with dr.on_path(inferencex, fresh=False):
                return select_recipe(
                    str(inferencex / row["srt-recipe"]),
                    point_environment(row),
                    root=inferencex,
                    expand=expand_variants,
                )[1]
        except (ValueError, KeyError) as error:
            raise SystemExit(
                f"daily-recipe: InferenceX binds no one recipe to c{row['conc']} of {name(row)}: {error}"
            ) from error

    return SimpleNamespace(points=points, variant=variant, environment=point_environment)


def spec_identity(spec: dict, row: dict) -> tuple[str, str]:
    """(SPEC_ALGORITHM, SPEC_DRAFT_MODEL) of the client's environment: the draft method and its model, ``native`` for a
    model's own head; an EAGLE lane's is the point's ``spec-decoding`` (mtp)."""
    method = str(spec.get("method", "")).lower()
    algorithm = method if method and method != "eagle" else row.get("spec-decoding", "none")
    return algorithm, spec.get("model") or "native"


def point(infx, mx, entry: dict, row: dict, args) -> dict:
    framework = entry["framework"]
    recipe = mx.variant(row)
    agg = dr._agg(recipe)
    values = dict(agg.get("args", {}))
    env = {k: str(v) for k, v in agg.get("env", {}).items()}
    gold = None if args.real_acceptance else dr.acceptance(infx, entry, row, recipe, framework)
    if gold is not None:
        length, _ = gold
        if framework == "vllm":
            config = values["speculative-config"]
            config = json.loads(config) if isinstance(config, str) else dict(config)
            config.update(rejection_sample_method="synthetic", synthetic_acceptance_length=length)
            values["speculative-config"] = json.dumps(config)
        else:
            env.update(SGLANG_SIMULATE_ACC_LEN=f"{length:g}", **dr.SGLANG_SIMULATED)
    if args.real_acceptance and framework == "sglang":
        for key in ("SGLANG_SIMULATE_ACC_LEN", *dr.SGLANG_SIMULATED):
            env.pop(key, None)
    spec = infx.spec_parameters(agg, framework) or {}
    env.setdefault("HF_HUB_OFFLINE", "1")
    if framework == "vllm":
        env.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", str(dr.READY_S))
    head = (
        ["vllm", "serve", "${AGENTX_MODEL_PATH}"]
        if framework == "vllm"
        else ["python3", "-m", "sglang.launch_server", "--model-path", "${AGENTX_MODEL_PATH}"]
    )
    command = head + dr.emit(
        "served-model-name", values.get("served-model-name") or entry["model"], framework
    )
    command += ["--host", "127.0.0.1", "--port", "${AGENTX_PORT}"]
    for key in sorted(k for k in values if k not in dr.HEAD):
        command += dr.emit(key, values[key], framework)
    environment = mx.environment(row)
    algorithm, draft = spec_identity(spec, row)
    client = {
        **{
            k: str(v)
            for k, v in recipe.get("benchmark", {}).get("env", {}).items()
            if k != "ENABLE_AGENTX_POWER"
        },
        **CLIENT,
        **{k: environment[k] for k in POINT_ENVIRONMENT if k in environment},
        "SPEC_ALGORITHM": algorithm,
        "SPEC_DRAFT_MODEL": draft,
    }
    # a point's DRAM share is the generator's in some InferenceX versions and the recipe's own in others
    if "TOTAL_CPU_DRAM_GB" not in client:
        if row.get("kv-offloading", "none") != "none":
            raise SystemExit(
                f"daily-recipe: InferenceX gives no DRAM share to c{row['conc']} of {name(row)} (TOTAL_CPU_DRAM_GB)"
            )
        client["TOTAL_CPU_DRAM_GB"] = "0"
    if environment.get("KV_OFFLOAD_BACKEND_METADATA"):
        client["KV_OFFLOAD_BACKEND_METADATA"] = environment["KV_OFFLOAD_BACKEND_METADATA"]
        client["KV_OFFLOAD_BACKEND"] = row["kv-offload-backend"]["name"]
    return {
        "arm": name(row),
        "conc": row["conc"],
        "served_model_name": values.get("served-model-name") or entry["model"],
        "gpus": int(environment["GPU_COUNT"]),
        "launch": {"command": command, "env": dict(sorted(env.items()))},
        "client_env": dict(sorted(client.items())),
        "runtime": {
            "port": None,
            "ready_timeout_s": int(env.get("VLLM_ENGINE_READY_TIMEOUT_S", dr.READY_S)),
            "poll_s": 10,
            "point_timeout_s": 30000,
        },
    }


def build(args, ix: Path, config_path: Path, entry: dict, infx: SimpleNamespace) -> tuple[dict, str]:
    """(the AgentX recipe of the lane's points that ``--agentx-points`` lists, the agentx.yaml block to add)."""
    framework = entry.get("framework")
    if framework not in dr.IMAGES:
        raise SystemExit(f"daily-recipe: a vLLM or an SGLang lane only so far (this one is {framework})")
    if entry.get("multinode"):
        raise SystemExit("daily-recipe: a single-node lane only (AgentX serves one node per point)")
    mx = machine(ix)
    rows = mx.points(args.lane, entry)
    chosen = [resolve(rows, spec) for spec in parse(args.agentx_points)]
    files = {row["srt-recipe"].partition(":")[0] for row in chosen}
    points = [point(infx, mx, entry, row, args) for row in chosen]
    if len(files) != 1:
        raise SystemExit(
            f"daily-recipe: the points take their servers from {len(files)} srt recipes ({', '.join(sorted(files))}); list one recipe's points"
        )
    keys = [(p["arm"], p["conc"]) for p in points]
    if len(set(keys)) != len(keys):
        raise SystemExit("daily-recipe: --agentx-points lists a point twice")
    points.sort(key=lambda p: (p["arm"], p["conc"]))
    recipe = {"schema": 4, "source": {"kind": "inferencex", "config_key": args.lane}, "points": points}
    model_id = dr.model_id(args, entry)
    precision = args.precision or entry["precision"]
    sha = subprocess.run(
        ["git", "-C", str(ix), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if not sha:
        raise SystemExit(
            f"daily-recipe: {ix} is not in a git checkout; agentx.yaml's recipe_source takes its commit"
        )
    block = (
        f"  {model_id}:\n"
        "    enabled: true\n"
        f"    display_name: {args.display_name or entry['model'].split('/')[-1]}\n"
        f"    family: {args.family}\n"
        f"    precision: {precision}\n"
        "    weights:\n"
        f"      repo: {entry['model']}\n"
        f"      revision: {args.revision or dr._hub_revision(args.hub, entry['model'])}\n"
        "    targets:\n"
        "      mi355x:\n"
        "        hardware:\n"
        "          gpu_name_pattern: '\\bMI355X\\b'\n"
        "          gpu_arch: gfx950\n"
        "          gpu_count: 8\n"
        f"        runner_label: {RUNNER_LABEL}\n"
        "        frameworks:\n"
        f"          {framework}:\n"
        + ("            aiter: stack\n" if args.aiter == "stack" else "")
        + "            recipe_source:\n"
        "              kind: inferencex\n"
        "              repo: SemiAnalysisAI/InferenceX\n"
        f"              ref: {sha}\n"
        f"              config_key: {args.lane}\n"
        "              expect:\n"
        f"                config_file: {CONFIG_FILE}\n"
        f"                recipe: inferencex-e2e/{next(iter(files))}\n"
        f"                model: {entry['model']}\n"
        f"                model-prefix: {entry['model-prefix']}\n"
        f"                framework: {framework}\n"
        "                runner_pattern: mi355x\n"
    )
    return recipe, block


def run(args) -> int:
    """Write the AgentX recipe to ``--agentx-out`` and print the agentx.yaml block and what each point took."""
    ix = Path(args.inferencex).resolve()
    infx = dr.planner(ix)
    config_path, entry = dr.lane_entry(ix, args.lane)
    recipe, block = build(args, ix, config_path, entry, infx)
    out = Path(args.agentx_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recipe, indent=1) + "\n")
    print(f"AgentX recipe: {out} ({len(recipe['points'])} points)")
    print("agentx.yaml models:")
    print(block, end="")
    print("points:")
    for p in recipe["points"]:
        print(
            f"  - {p['arm']} c{p['conc']}: {p['gpus']} GPUs, TOTAL_CPU_DRAM_GB {p['client_env']['TOTAL_CPU_DRAM_GB']}"
        )
    return 0
