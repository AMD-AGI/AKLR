# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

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
planner binds to it (the variant its launcher runs there), as the lane's throughput runs serve it (InferenceX's
``build_overrides``: the draft at the golden length of its tokens); ``HF_HUB_OFFLINE`` is added, and the ready timeout
is the lane's (7200 s where it sets none). Nothing else of the lane's is changed: a point keeps its admission, its
prefix cache and its monokernel flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import daily_recipe as dr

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
    "MODEL",
    "MODEL_PREFIX",
    "PRECISION",
    "FRAMEWORK",
)
# the client environment AgentX's plan sets (benchmarks/agentx/serving_config.py RUN_CLIENT_ENV), which a recipe must not;
# InferenceX's binding writes GPU_COUNT into the recipe's benchmark.env
PLAN_OWNED = ("WEKA_LOADER_OVERRIDE", "GPU_COUNT")
# the KV offload modes AgentX's recipes take (InferenceX's lanes also offload to nvme and dram-nvme)
KV_OFFLOADING = ("none", "dram")
TARGET = "mi355x"
RUNNER_LABEL = "conductor-mi355x"


def parse(text: str) -> list[dict]:
    """The points of ``--agentx-points``: a YAML file's, or the inline list's. Each is ``{conc, kv?, tp?, ep?, dcp?,
    arm?}``."""
    path = Path(text)
    if "@" not in text and "," not in text and path.is_file():
        data = yaml.safe_load(path.read_text())
        raw = data.get("points", []) if isinstance(data, dict) else data
    else:
        raw = [dr.point_spec(token) for token in text.replace(";", ",").split(",") if token.strip()]
    points = [dr.checked_spec(item) for item in raw or []]
    if not points:
        raise SystemExit("daily-recipe: --agentx-points has no point")
    return points


def spec_identity(spec: dict, row: dict) -> tuple[str, str]:
    """(SPEC_ALGORITHM, SPEC_DRAFT_MODEL) of the client's environment where the checkout does not say them: the draft
    method and its model, ``native`` for a model's own head; an EAGLE lane's is the point's ``spec-decoding`` (mtp)."""
    method = str(spec.get("method", "")).lower()
    algorithm = method if method and method != "eagle" else row.get("spec-decoding", "none")
    return algorithm, spec.get("model") or "native"


def point(infx: SimpleNamespace, entry: dict, row: dict, args) -> dict:
    framework = entry["framework"]
    mode = row.get("kv-offloading", "none")
    if mode not in KV_OFFLOADING:
        raise SystemExit(
            f"daily-recipe: c{row['conc']} of {dr.arm_name(row)} offloads KV to {mode}; AgentX recipes take "
            f"{' or '.join(KV_OFFLOADING)} only"
        )
    _, recipe = infx.variant(row)
    environment = infx.environment(row)
    verify = {**environment, "EVAL_ONLY": "true"} if args.real_acceptance else environment
    served, _ = dr.throughput(infx, recipe, framework, verify)
    agg = dr._agg(served)
    values = dict(agg.get("args", {}))
    env = {k: str(v) for k, v in agg.get("env", {}).items()}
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
    spec = infx.spec_parameters(agg, framework) or {}
    algorithm, draft = (
        infx.speculation(entry["model-prefix"], spec)
        if infx.speculation and spec
        else spec_identity(spec, row)
    )
    client = {
        **{
            k: str(v)
            for k, v in recipe.get("benchmark", {}).get("env", {}).items()
            if k != "ENABLE_AGENTX_POWER" and k not in PLAN_OWNED
        },
        **CLIENT,
        **{k: environment[k] for k in POINT_ENVIRONMENT if k in environment},
        "SPEC_ALGORITHM": algorithm,
        "SPEC_DRAFT_MODEL": draft,
    }
    # a DRAM point's host pool is the recipe's own, in its benchmark.env; some lanes declare none
    if mode == "dram" and not client.get("KV_OFFLOAD_DRAM_SIZE"):
        raise SystemExit(
            f"daily-recipe: InferenceX's recipe declares no host pool (KV_OFFLOAD_DRAM_SIZE) for c{row['conc']} of "
            f"{dr.arm_name(row)}; leave the point out and add it to the AgentX recipe by hand"
        )
    if environment.get("KV_OFFLOAD_BACKEND_METADATA"):
        client["KV_OFFLOAD_BACKEND_METADATA"] = environment["KV_OFFLOAD_BACKEND_METADATA"]
        client["KV_OFFLOAD_BACKEND"] = row["kv-offload-backend"]["name"]
    return {
        "arm": dr.arm_name(row),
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
    if TARGET not in str(entry.get("runner", "")):
        raise SystemExit(
            f"daily-recipe: the lane runs on {entry.get('runner')}; the registry block is for the {TARGET} target"
        )
    sha = dr.checkout_commit(ix)
    rows = infx.points(args.lane, entry, [dr.AGENTIC])
    chosen = [dr.resolve(rows, spec) for spec in parse(args.agentx_points)]
    files = {row["srt-recipe"].partition(":")[0] for row in chosen}
    if len(files) != 1:
        raise SystemExit(
            f"daily-recipe: the points take their servers from {len(files)} srt recipes ({', '.join(sorted(files))}); "
            "list one recipe's points"
        )
    keys = [(dr.arm_name(row), row["conc"]) for row in chosen]
    if len(set(keys)) != len(keys):
        raise SystemExit("daily-recipe: --agentx-points lists a point twice")
    points = sorted((point(infx, entry, row, args) for row in chosen), key=lambda p: (p["arm"], p["conc"]))
    recipe = {"schema": 4, "source": {"kind": "inferencex", "config_key": args.lane}, "points": points}
    block = (
        f"  {dr.scalar(dr.model_id(args, entry))}:\n"
        "    enabled: true\n"
        f"    display_name: {dr.scalar(args.display_name or entry['model'].split('/')[-1])}\n"
        f"    family: {dr.scalar(args.family)}\n"
        f"    precision: {dr.scalar(args.precision or entry['precision'])}\n"
        "    weights:\n"
        f"      repo: {dr.scalar(entry['model'])}\n"
        f"      revision: {dr.scalar(args.revision or dr._hub_revision(args.hub, entry['model']))}\n"
        "    targets:\n"
        f"      {TARGET}:\n"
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
        f"                config_file: inferencex-e2e/{config_path.relative_to(ix)}\n"
        f"                recipe: inferencex-e2e/{next(iter(files))}\n"
        f"                model: {dr.scalar(entry['model'])}\n"
        f"                model-prefix: {dr.scalar(entry['model-prefix'])}\n"
        f"                framework: {framework}\n"
        f"                runner_pattern: {TARGET}\n"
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
            f"  - {p['arm']} c{p['conc']}: {p['gpus']} GPUs, KV_OFFLOAD_DRAM_SIZE {p['client_env'].get('KV_OFFLOAD_DRAM_SIZE', '-')}"
        )
    return 0
