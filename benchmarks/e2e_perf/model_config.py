# SPDX-License-Identifier: MIT
"""Read e2e.yaml and the e2e recipes, one per model, target and serving framework."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from utils.files import read_json
from utils.gh import ConfigError
from utils.inferencex import PIN, client

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_CONFIG = APP_DIR / "e2e.yaml"
PLUGIN_SWITCHES = {"sglang": "AKLR_SGLANG_PLUGIN", "vllm": "AKLR_VLLM_PLUGIN"}
# The AITER a recipe's two modes serve on: the image's own (the default), or stack.json's, installed over it, which
# has the aiter.plugin through which AKLR serves AITER's ops.
AITER_SOURCES = ("image", "stack")
TP_FLAGS = ("--tp", "--tp-size", "--tensor-parallel-size", "-tp")
WORKLOAD_INTS = ("isl", "osl", "num_prompts_per_conc", "min_num_prompts")


def positive_int(value) -> bool:
    return type(value) is int and value > 0


def valid_concurrency(concurrency) -> bool:
    return (
        isinstance(concurrency, list)
        and bool(concurrency)
        and all(positive_int(conc) for conc in concurrency)
        and len(set(concurrency)) == len(concurrency)
    )


def check_workloads(workloads, path) -> None:
    if not isinstance(workloads, list) or not workloads:
        raise ConfigError(f"{path} needs workloads as a non-empty list")
    ids = []
    for workload in workloads:
        if not isinstance(workload, dict):
            raise ConfigError(f"{path}: every workload must be a mapping")
        ids.append(validate_id(workload.get("id"), "workload"))
        if not all(positive_int(workload.get(key)) for key in WORKLOAD_INTS):
            raise ConfigError(f"{path}: workload {ids[-1]} needs positive ints {', '.join(WORKLOAD_INTS)}")
        if type(workload.get("seed")) is not int:
            raise ConfigError(f"{path}: workload {ids[-1]} needs an int seed")
        dry_run = workload.get("dry_run_prompts_per_conc")
        if type(dry_run) is not int or dry_run < 0:
            raise ConfigError(f"{path}: workload {ids[-1]} needs dry_run_prompts_per_conc as an int ≥ 0")
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: workload ids must be distinct")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ConfigError(f"{path} needs a models mapping")
    if "client" in config:
        raise ConfigError(f"{path}: the client is the InferenceX checkout {PIN.name} pins; remove client")
    config["client"] = client()
    check_workloads(config.get("workloads"), path)
    for model_id, model in config["models"].items():
        if not valid_concurrency(model.get("concurrency")):
            raise ConfigError(
                f"{path}: model {model_id} needs concurrency as a non-empty list of distinct positive ints"
            )
    return config


def validate_id(value, kind: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value):
        raise ConfigError(f"invalid {kind} id {value!r}; use 1–64 lowercase letters, digits, '_' or '-'")
    return value


def group_key(model: str, target: str, framework: str) -> str:
    return f"{model}/{target}/{framework}"


def group_path(model: str, target: str, framework: str) -> Path:
    if framework not in PLUGIN_SWITCHES:
        raise ConfigError(f"invalid framework {framework!r}; use one of {', '.join(PLUGIN_SWITCHES)}")
    return (
        Path("models")
        / validate_id(model, "model")
        / "targets"
        / validate_id(target, "target")
        / "frameworks"
        / framework
    )


def selection(value: str, known: list[str], kind: str) -> set[str]:
    if value == "all":
        return set(known)
    chosen = {item.strip() for item in value.split(",") if item.strip()}
    if unknown := sorted(chosen - set(known)):
        raise ConfigError(f"unknown {kind}: {', '.join(unknown)}; choose from {', '.join(known)} or all")
    return chosen


def model_workloads(config: dict, model: dict) -> list[dict]:
    return [{**workload, "concurrency": model["concurrency"]} for workload in config["workloads"]]


def groups(config: dict, models: str = "all", frameworks: str = "all") -> list[dict]:
    """Every selected model × target × framework group, in e2e.yaml order."""
    model_ids = selection(models, list(config["models"]), "model")
    framework_ids = selection(frameworks, list(PLUGIN_SWITCHES), "framework")
    out = []
    for model_id, model in config["models"].items():
        validate_id(model_id, "model")
        if model_id not in model_ids:
            continue
        for target_id, target in model["targets"].items():
            for framework in target["frameworks"]:
                group_path(model_id, target_id, framework)
                if framework not in framework_ids:
                    continue
                out.append(
                    {
                        "model": {"id": model_id, "display_name": model["display_name"]},
                        "target": {"id": target_id},
                        "framework": {"id": framework},
                        "family": model["family"],
                        "weights": dict(model["weights"]),
                        "hardware": dict(target["hardware"]),
                        "workloads": model_workloads(config, model),
                    }
                )
    return out


def recipe_path(group: dict, root: Path = APP_DIR / "recipes") -> Path:
    return (
        root
        / group["family"]
        / group["target"]["id"]
        / group["framework"]["id"]
        / f"serving.{group['model']['id']}.json"
    )


def check_launch(launch, gpus, path: Path, where: str) -> None:
    """A server's launch: a command with one tensor-parallel size, ``gpus``, and an environment."""
    if not isinstance(launch, dict) or not isinstance(launch.get("command"), list):
        raise ConfigError(f"{path}: {where} needs launch.command as a list")
    if not isinstance(launch.get("env"), dict):
        raise ConfigError(f"{path}: {where} needs launch.env as a mapping")
    command = launch["command"]
    flags = [index for index, arg in enumerate(command[:-1]) if arg in TP_FLAGS]
    if len(flags) != 1 or not positive_int(gpus) or command[flags[0] + 1] != str(gpus):
        raise ConfigError(f"{path}: gpus must equal the one tensor-parallel size in {where}'s command")


def check_servers(recipe: dict, concurrency: list[int], path: Path) -> None:
    """``servers``: more servers a mode starts, each serving some of the model's concurrencies with its own launch;
    the recipe's own launch serves the rest, so at least one."""
    servers = recipe.get("servers", [])
    if not isinstance(servers, list):
        raise ConfigError(f"{path}: servers must be a list")
    taken: set[int] = set()
    for index, server in enumerate(servers):
        where = f"servers[{index}]"
        if not isinstance(server, dict) or not valid_concurrency(server.get("concurrency")):
            raise ConfigError(
                f"{path}: {where} needs concurrency as a non-empty list of distinct positive ints"
            )
        concs = set(server["concurrency"])
        if not concs <= set(concurrency):
            raise ConfigError(f"{path}: {where} serves concurrencies the model does not run")
        if concs & taken:
            raise ConfigError(f"{path}: {where} serves a concurrency another server serves")
        taken |= concs
        check_launch(server.get("launch"), recipe.get("gpus"), path, where)
    if servers and not set(concurrency) - taken:
        raise ConfigError(f"{path}: the recipe's launch serves no concurrency; drop one server")


def load_recipe(group: dict, root: Path = APP_DIR / "recipes") -> dict:
    path = recipe_path(group, root)
    if not path.is_file():
        raise ConfigError(f"missing recipe {path}")
    recipe = read_json(path)
    gpus = recipe.get("gpus")
    check_launch(recipe.get("launch"), gpus, path, "launch")
    if gpus > group["hardware"]["gpu_count"]:
        raise ConfigError(f"{path}: gpus {gpus} exceeds the target's {group['hardware']['gpu_count']}")
    if recipe.get("aiter", "image") not in AITER_SOURCES:
        raise ConfigError(f"{path}: aiter must be one of {', '.join(AITER_SOURCES)}")
    check_servers(recipe, group["workloads"][0]["concurrency"], path)
    return recipe
