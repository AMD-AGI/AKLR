# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check reviewed recipe serving.json files and derive the run-layer fields that plan adds."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

from utils import image as ci_image
from utils.files import sha256_json
from utils.image import pinned_image
from utils.inferencex import PIN
from utils.inferencex import client as inferencex_client

from agentx.model_config import RECIPE_SOURCE_KINDS
from agentx.utils import SCHEMA

POLICY = "pareto"
SOURCE_KINDS = RECIPE_SOURCE_KINDS
# The one agentx.yaml recipe_source key a recipe's source repeats beside kind.
SOURCE_LOCATORS = {"inferencex": "config_key", "cookbook": "url"}
RECIPE_SCHEMA = Path(__file__).resolve().parent / "recipes/serving.schema.json"
# Shared by every recipe and fixed by maintainers, the client in benchmarks/inferencex.yaml and the trace in
# RECIPE_SCHEMA's $defs; plan copies them in.
TEMPLATE_TOP = ("client", "trace")
# The framework's CI image, pinned by digest in stack.json; plan copies it in.
CI_TOP = ("image",)
# Identity owned by agentx.yaml; plan copies it in.
AGENTX_TOP = ("model", "target", "framework", "weights", "hardware")
# Fields owned by plan; a recipe file must not contain them.
RUN_TOP = ("plan_id", "grid_sha256", "arms", "selection")
RUN_POINT = ("exp_name", "hashes", "trace")
RECIPE_POINT = ("arm", "conc", "served_model_name", "gpus", "launch", "client_env", "runtime")
# Client env keys set by plan; GPU_COUNT sets the GPU count used for per-GPU throughput.
RUN_CLIENT_ENV = ("WEKA_LOADER_OVERRIDE", "GPU_COUNT")
# Serving topology recorded with the result; TP x PP_SIZE x PCP_SIZE must equal gpus.
TOPOLOGY_ENV = ("TP", "PP_SIZE", "PCP_SIZE", "DCP_SIZE", "EP_SIZE")
# KV_OFFLOADING modes AKLR supports (InferenceX also has nvme and dram-nvme); 'dram' requires
# KV_OFFLOAD_DRAM_SIZE, KV_OFFLOAD_BACKEND and KV_OFFLOAD_BACKEND_METADATA, and 'none' none of them.
KV_OFFLOADING = ("none", "dram")
KV_OFFLOAD_ENV = ("KV_OFFLOAD_DRAM_SIZE", "KV_OFFLOAD_BACKEND", "KV_OFFLOAD_BACKEND_METADATA")
# Host DRAM pool format accepted by the AgentX client (positive integer + unit).
KV_POOL_SIZE = re.compile(r"[1-9][0-9]*(GB|GiB|TB|TiB)")
# Plan derives device placement from each point's gpus.
DEVICE_ENV = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
RUNTIME_LIMITS = ("ready_timeout_s", "point_timeout_s", "poll_s")
RUN_FIELDS = ("selection", "plan_id")
SHA1 = re.compile(r"[0-9a-f]{40}")
# exp_name, and the arm inside it, names a result directory, so it must stay a single safe path component.
EXP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class RecipeError(ValueError):
    pass


class SelectionError(ValueError):
    pass


def recipe_name(model_id: str) -> str:
    return f"serving.{model_id}.json"


def recipe_path(config: str | Path, definition: dict) -> Path:
    """recipes/<family>/<target-id>/<framework>/serving.<model-id>.json beside agentx.yaml."""
    return (
        Path(config).resolve().parent
        / "recipes"
        / definition["family"]
        / definition["target"]["id"]
        / definition["framework"]["id"]
        / recipe_name(definition["model"]["id"])
    )


def point_id(point: dict) -> str:
    return f"{point['arm']}:{point['conc']}"


def exp_name(model_id: str, point: dict) -> str:
    return f"{model_id}-{point['arm']}-c{point['conc']}"


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise RecipeError(message)


def _strings(value) -> bool:
    return isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )


def _check_topology(label: str, env: dict, gpus: int) -> None:
    for name in TOPOLOGY_ENV:
        value = env.get(name)
        _expect(
            isinstance(value, str) and value.isdigit() and int(value) > 0,
            f"point {label} client_env.{name} must be a positive integer string",
        )
    _expect(
        int(env["TP"]) * int(env["PP_SIZE"]) * int(env["PCP_SIZE"]) == gpus,
        f"point {label} client_env TP x PP_SIZE x PCP_SIZE must equal gpus ({gpus})",
    )
    _expect(
        env.get("DP_ATTENTION") in ("true", "false"),
        f"point {label} client_env.DP_ATTENTION must be 'true' or 'false'",
    )


def _backend_name(metadata: str) -> str | None:
    """The name in KV_OFFLOAD_BACKEND_METADATA, as the AgentX client parses it: a JSON object of a non-empty name
    and an optional non-empty version; None when it is not one."""
    try:
        value = json.loads(metadata)
    except (TypeError, ValueError):
        return None
    if (
        not isinstance(value, dict)
        or set(value) not in ({"name"}, {"name", "version"})
        or not all(isinstance(item, str) and item for item in value.values())
    ):
        return None
    return value["name"]


def _check_kv_offload(label: str, env: dict) -> None:
    """Require the pool size and the backend with its metadata when KV_OFFLOADING is 'dram', and none of them
    otherwise."""
    mode = env.get("KV_OFFLOADING")
    _expect(mode in KV_OFFLOADING, f"point {label} client_env.KV_OFFLOADING must be one of {KV_OFFLOADING}")
    _expect(
        "KV_OFFLOAD_NVME_SIZE" not in env,
        f"point {label} client_env.KV_OFFLOAD_NVME_SIZE must be unset; AKLR offloads KV to DRAM only",
    )
    if mode != "dram":
        leaked = [name for name in KV_OFFLOAD_ENV if name in env]
        _expect(not leaked, f"point {label} client_env must not set {leaked} without KV offload")
        return
    size = env.get("KV_OFFLOAD_DRAM_SIZE")
    _expect(
        isinstance(size, str) and KV_POOL_SIZE.fullmatch(size) is not None,
        f"point {label} client_env.KV_OFFLOAD_DRAM_SIZE must be the host pool with its unit, such as '766GB'",
    )
    backend = env.get("KV_OFFLOAD_BACKEND")
    _expect(
        isinstance(backend, str) and backend not in ("", "none"),
        f"point {label} client_env.KV_OFFLOAD_BACKEND must name the offload backend",
    )
    _expect(
        _backend_name(env.get("KV_OFFLOAD_BACKEND_METADATA")) == backend,
        f"point {label} client_env.KV_OFFLOAD_BACKEND_METADATA must be JSON with name {backend!r} "
        "and an optional version",
    )


def check_point_runtime(label: str, point: dict) -> None:
    """Check the runtime and client settings sweep needs, so a bad recipe fails before a GPU job."""
    runtime = point.get("runtime")
    _expect(isinstance(runtime, dict), f"point {label} needs runtime settings")
    for field in RUNTIME_LIMITS:
        value = runtime.get(field)
        _expect(
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value > 0,
            f"point {label} runtime.{field} needs a finite positive value",
        )
    _expect("port" in runtime, f"point {label} runtime.port is required; use null for a free port")
    port = runtime["port"]
    _expect(
        port is None or (type(port) is int and 0 < port < 65536),
        f"point {label} runtime.port must be null or a TCP port",
    )
    env = point.get("client_env") or {}
    _expect(
        isinstance(env.get("MODEL_PREFIX"), str) and re.fullmatch(r"\S+", env["MODEL_PREFIX"]) is not None,
        f"point {label} client_env.MODEL_PREFIX must name the model, as InferenceX does",
    )
    _check_kv_offload(label, env)
    _expect(
        env.get("CONC") == str(point.get("conc")),
        f"point {label} client_env.CONC must equal its conc, which labels the result",
    )
    _expect(
        env.get("AIPERF_EXPERIMENTAL_FAST") == "0",
        f"point {label} client_env.AIPERF_EXPERIMENTAL_FAST must be '0'; fast mode replaces DURATION",
    )


def _check_source(source: dict, configured: dict) -> None:
    """Require the recipe to come from the source agentx.yaml names for this run."""
    kind = configured["kind"]
    _expect(
        source.get("kind") == kind, f"recipe source.kind must be {kind!r}, as agentx.yaml recipe_source says"
    )
    key = SOURCE_LOCATORS[kind]
    extra = sorted(set(source) - {"kind", key})
    _expect(not extra, f"recipe source holds only kind and {key}; remove {extra}")
    _expect(
        source.get(key) == configured.get(key),
        f"recipe source.{key} must be {configured.get(key)!r}, as agentx.yaml recipe_source says",
    )


def template(path: Path | None = None) -> dict:
    """The client every recipe runs with, from benchmarks/inferencex.yaml, and the trace, fixed in the recipe
    schema's $defs."""
    path = Path(path or RECIPE_SCHEMA)
    defs = json.loads(path.read_text(encoding="utf-8")).get("$defs") or {}
    _expect("client" not in defs, f"{path.name} must not pin a client; {PIN.name} does")
    trace = (defs.get("trace") or {}).get("const")
    _expect(
        isinstance(trace, dict)
        and all(isinstance(trace.get(key), str) and trace[key] for key in ("loader", "repo"))
        and SHA1.fullmatch(str(trace.get("revision"))),
        f"{path.name} $defs.trace.const needs loader, repo and a pinned revision",
    )
    return {"client": inferencex_client(), "trace": trace}


def check_recipe(recipe: dict, definition: dict) -> None:
    """Validate a recipe file against the schema 4 contract and agentx.yaml."""
    _expect(isinstance(recipe, dict) and recipe.get("schema") == SCHEMA, f"recipe schema must be {SCHEMA}")
    leaked = [key for key in TEMPLATE_TOP if key in recipe]
    _expect(
        not leaked, f"recipe contains fields plan adds from {PIN.name} and {RECIPE_SCHEMA.name}: {leaked}"
    )
    leaked = [key for key in CI_TOP if key in recipe]
    _expect(not leaked, f"recipe contains fields plan reads from {ci_image.STACK.name}: {leaked}")
    leaked = [key for key in AGENTX_TOP if key in recipe]
    _expect(not leaked, f"recipe contains agentx.yaml-owned fields: {leaked}")
    leaked = [key for key in RUN_TOP if key in recipe]
    _expect(not leaked, f"recipe contains plan-owned fields: {leaked}")
    _expect(
        "notes" not in recipe or (isinstance(recipe["notes"], str) and recipe["notes"]),
        "recipe.notes must be a non-empty string",
    )
    _expect(isinstance(recipe.get("source"), dict), "recipe.source must be an object")
    source = recipe["source"]
    _expect(source.get("kind") in SOURCE_KINDS, f"recipe source.kind must be one of {SOURCE_KINDS}")
    _check_source(source, definition["recipe_source"])
    points = recipe.get("points")
    _expect(isinstance(points, list) and points, "recipe.points must be a nonempty list")
    ids = []
    for point in points:
        _expect(
            isinstance(point, dict)
            and isinstance(point.get("arm"), str)
            and EXP_NAME.fullmatch(point["arm"]),
            "every point needs an arm name of letters, digits, '.', '_' or '-'",
        )
        _expect(type(point.get("conc")) is int and point["conc"] > 0, "point conc must be a positive integer")
        label = point_id(point)
        ids.append(label)
        leaked = [key for key in RUN_POINT if key in point]
        _expect(not leaked, f"point {label} contains plan-owned fields: {leaked}")
        unknown = sorted(set(point) - set(RECIPE_POINT) - set(RUN_POINT))
        _expect(not unknown, f"point {label} contains unknown fields: {unknown}")
        _expect(
            isinstance(point.get("served_model_name"), str) and point["served_model_name"],
            f"point {label} needs served_model_name",
        )
        _expect(
            type(point.get("gpus")) is int and 0 < point["gpus"] <= definition["hardware"]["gpu_count"],
            f"point {label} gpus must fit the target hardware",
        )
        launch = point.get("launch")
        _expect(
            isinstance(launch, dict)
            and isinstance(launch.get("command"), list)
            and launch["command"]
            and all(isinstance(arg, str) for arg in launch["command"])
            and _strings(launch.get("env")),
            f"point {label} launch needs a command list and string env",
        )
        leaked = sorted(set(DEVICE_ENV) & set(launch["env"]))
        _expect(not leaked, f"point {label} launch.env must not set devices: {leaked}")
        _expect(_strings(point.get("client_env")), f"point {label} client_env must map strings")
        framework = definition["framework"]["id"]
        _expect(
            point["client_env"].get("FRAMEWORK") == framework,
            f"point {label} client_env.FRAMEWORK must be {framework!r}, the framework this recipe is filed under",
        )
        leaked = sorted(set(RUN_CLIENT_ENV) & set(point["client_env"]))
        _expect(not leaked, f"point {label} client_env contains plan-owned keys: {leaked}")
        _check_topology(label, point["client_env"], point["gpus"])
        check_point_runtime(label, point)
    _expect(len(ids) == len(set(ids)), "recipe points must have unique ARM:CONC ids")


def spec_sha256(spec: dict) -> str:
    """Hash the serving configuration without per-run fields."""
    return sha256_json({k: v for k, v in spec.items() if k not in RUN_FIELDS})


def seal_selection(selection: dict) -> dict:
    """Seal which points are selected; their launch settings are compared point by point."""
    selection["selection_sha256"] = sha256_json(
        {"points": sorted(selection["points"]), "points_requested": selection.get("points_requested")}
    )
    selection["manifest_sha256"] = sha256_json({k: v for k, v in selection.items() if k != "manifest_sha256"})
    return selection


def build_run(recipe: dict, definition: dict, image: str | None = None) -> dict:
    """Add agentx.yaml identity, the pinned CI image, the schema's client and trace, and plan-owned fields:
    exp_name, env, trace, arms, hashes and a sealed selection. image defaults to the framework's CI image now."""
    check_recipe(recipe, definition)
    image = image or ci_image.run_image(definition["framework"]["id"], definition["hardware"]["gpu_arch"])
    _expect(pinned_image(image), f"execution image {image!r} must be pinned by digest")
    spec = {"schema": SCHEMA, **{key: copy.deepcopy(definition[key]) for key in AGENTX_TOP}}
    spec["image"] = {"run": image}
    spec.update(copy.deepcopy(recipe))
    fixed = template()
    spec["client"] = fixed["client"]
    trace = fixed["trace"]
    advisory = definition.get("advisory_env") or {}
    for point in spec["points"]:
        point["exp_name"] = exp_name(definition["model"]["id"], point)
        launch = point["launch"]
        clash = sorted(set(advisory) & set(launch["env"]))
        if clash:
            raise RecipeError(f"advisory env {clash} would override what recipe point {point_id(point)} sets")
        point["hashes"] = {
            "serve_spec_sha256": sha256_json({"command": launch["command"], "env": launch["env"]})
        }
        devices = {"HIP_VISIBLE_DEVICES": ",".join(str(index) for index in range(point["gpus"]))}
        launch["env"] = dict(sorted({**launch["env"], **advisory, **devices}.items()))
        run_env = {"WEKA_LOADER_OVERRIDE": trace["loader"], "GPU_COUNT": str(point["gpus"])}
        point["client_env"] = dict(sorted({**point["client_env"], **run_env}.items()))
        point["trace"] = copy.deepcopy(trace)
    spec["arms"] = {}
    for name in dict.fromkeys(point["arm"] for point in spec["points"]):
        mine = [point for point in spec["points"] if point["arm"] == name]
        spec["arms"][name] = {
            "concs": [point["conc"] for point in mine],
            "arm_serve_sha256": sha256_json({p["conc"]: p["hashes"]["serve_spec_sha256"] for p in mine}),
        }
    spec["grid_sha256"] = sha256_json([[p["arm"], p["conc"]] for p in spec["points"]])
    spec["selection"] = full_selection(spec)
    return spec


def full_selection(spec: dict) -> dict:
    """Seal a selection of every point in a serving plan whose points carry their hashes."""
    selection = {
        "points": [point_id(p) for p in spec["points"]],
        "policy": POLICY,
        "duration": None,
        "points_requested": None,
        "serve_sha256": sha256_json({point_id(p): p["hashes"]["serve_spec_sha256"] for p in spec["points"]}),
    }
    selection["spec_sha256"] = spec_sha256(spec)
    return seal_selection(selection)


def narrow_selection(selection: dict, points: str | None, duration: int | None) -> dict:
    """Restrict a selection to smoke points and an optional duration override."""
    result = copy.deepcopy(selection)
    if points:
        wanted = [value.strip() for value in points.split(",")]
        if len(set(wanted)) != len(wanted) or not all(wanted):
            raise SelectionError("--points must list distinct ARM:CONC ids")
        missing = sorted(set(wanted) - set(selection["points"]))
        if missing:
            raise SelectionError(f"points are not in the recipe selection: {missing}")
        result["points"] = [p for p in selection["points"] if p in wanted]
        result["points_requested"] = ",".join(result["points"])
    result["duration"] = duration
    return seal_selection(result)


def validate_manifest(selection: dict) -> None:
    """Check a sealed selection."""
    if selection.get("policy") != POLICY:
        raise SelectionError("Unsupported point selection; regenerate the plan")
    if selection.get("manifest_sha256") != sha256_json(
        {k: v for k, v in selection.items() if k != "manifest_sha256"}
    ):
        raise SelectionError("Selection manifest was modified; regenerate the plan")
    if not selection.get("points"):
        raise SelectionError("Selection manifest is empty")


def selected_points(spec: dict) -> list[dict]:
    selection = spec.get("selection", {})
    validate_manifest(selection)
    if selection.get("spec_sha256") != spec_sha256(spec):
        raise SelectionError("Serving configuration changed after selection; regenerate the plan")
    wanted = set(selection["points"])
    points = [p for p in spec["points"] if point_id(p) in wanted]
    if len(points) != len(wanted):
        raise SelectionError("Selected points no longer exist in the serving plan")
    return points
