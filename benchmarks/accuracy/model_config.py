# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Read accuracy.yaml and the accuracy recipes, one per model, target and serving framework."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from utils.files import read_json
from utils.gh import ConfigError
from utils.inferencex import PIN
from utils.inferencex import client as inferencex_client
from utils.targets import hardware, selected_targets

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_CONFIG = APP_DIR / "accuracy.yaml"
RECIPES = APP_DIR / "recipes"
PLUGIN_SWITCHES = {"sglang": "AKLR_PLUGIN_SGLANG", "vllm": "AKLR_PLUGIN_VLLM"}
AITER_SOURCES = ("image", "stack")
TP_FLAGS = ("--tp", "--tp-size", "--tensor-parallel-size", "-tp")
# The flag that bounds a request's prompt plus output, per framework.
LENGTH_FLAGS = {"sglang": "--context-length", "vllm": "--max-model-len"}
PLACEHOLDERS = ("${ACC_MODEL_PATH}", "${ACC_PORT}")
# Settings that replace real outputs or acceptance with made-up ones; accuracy must never run with them.
SYNTHETIC = re.compile(r"synthetic|simulate|dummy", re.IGNORECASE)
SUITES = ("gsm8k", "niah")
RUNTIME_KEYS = ("ready_timeout_s", "poll_s", "suite_timeout_s")


def positive_int(value) -> bool:
    return type(value) is int and value > 0


def positive_number(value) -> bool:
    return type(value) in (int, float) and value > 0


def pinned_sha(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{40}", value))


def pinned_package(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+", value))


def check_dataset(value, where: str) -> None:
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("repo"), str)
        or not pinned_sha(value.get("revision"))
    ):
        raise ConfigError(f"{where} needs a dataset repo and a 40-hex revision")


def check_suites(config: dict, path) -> None:
    suites = config.get("suites")
    if not isinstance(suites, dict) or set(suites) != set(SUITES):
        raise ConfigError(f"{path}: suites must be exactly {', '.join(SUITES)}")
    gsm8k, niah = suites["gsm8k"], suites["niah"]
    if not all(positive_int(gsm8k.get(key)) for key in ("num_fewshot", "samples")):
        raise ConfigError(f"{path}: suites.gsm8k needs positive ints num_fewshot and samples")
    if gsm8k.get("metric") not in ("strict-match", "flexible-extract"):
        raise ConfigError(f"{path}: suites.gsm8k.metric must be strict-match or flexible-extract")
    lengths, tasks = niah.get("lengths"), niah.get("tasks")
    if not isinstance(lengths, list) or not lengths or not all(positive_int(x) for x in lengths):
        raise ConfigError(f"{path}: suites.niah.lengths must be a non-empty list of positive ints")
    if lengths != sorted(set(lengths)):
        raise ConfigError(f"{path}: suites.niah.lengths must be distinct and ascending")
    if (
        not isinstance(tasks, list)
        or not tasks
        or not all(isinstance(x, str) and x.startswith("niah_") for x in tasks)
    ):
        raise ConfigError(f"{path}: suites.niah.tasks must list RULER niah_* tasks")
    if not all(positive_int(niah.get(key)) for key in ("samples", "max_gen_toks", "max_conc")):
        raise ConfigError(f"{path}: suites.niah needs positive ints samples, max_gen_toks and max_conc")
    if not positive_number(niah.get("kv_fraction")) or niah["kv_fraction"] > 1:
        raise ConfigError(f"{path}: suites.niah.kv_fraction must be in (0, 1]")
    for name in SUITES:
        if not positive_number(suites[name].get("min_tolerance")):
            raise ConfigError(f"{path}: suites.{name}.min_tolerance must be a positive number")
        check_dataset(suites[name].get("dataset"), f"{path}: suites.{name}")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ConfigError(f"{path} needs a models mapping")
    client = config.get("client")
    if not isinstance(client, dict) or not (
        isinstance(client.get("lm_eval"), dict) and pinned_sha(client["lm_eval"].get("sha"))
    ):
        raise ConfigError(f"{path}: client needs lm_eval with a repo and a 40-hex sha")
    if "inferencex" in client:
        raise ConfigError(f"{path}: client.inferencex is the InferenceX checkout {PIN.name} pins; remove it")
    client["inferencex"] = inferencex_client()
    packages = client.get("packages")
    if not isinstance(packages, list) or not all(pinned_package(package) for package in packages):
        raise ConfigError(f"{path}: client.packages must list name==version pins")
    nltk_data = client.get("nltk_data")
    if (
        not isinstance(nltk_data, dict)
        or not isinstance(nltk_data.get("repo"), str)
        or not pinned_sha(nltk_data.get("sha"))
        or not re.fullmatch(r"[0-9a-f]{64}", str(nltk_data.get("punkt_tab_sha256")))
    ):
        raise ConfigError(f"{path}: client.nltk_data needs a repo, a 40-hex sha and punkt_tab's sha256")
    reference = config.get("reference")
    if (
        not isinstance(reference, dict)
        or not positive_int(reference.get("repeats"))
        or reference["repeats"] < 2
    ):
        raise ConfigError(f"{path}: reference.repeats must be an int of at least 2")
    if not positive_number(reference.get("sigmas")):
        raise ConfigError(f"{path}: reference.sigmas must be a positive number")
    check_suites(config, path)
    for model_id, model in config["models"].items():
        validate_id(model_id, "model")
        if not positive_int(model.get("concurrency")):
            raise ConfigError(f"{path}: model {model_id} needs concurrency as a positive int")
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


def groups(config: dict, models: str = "all", frameworks: str = "all", targets: str = "all") -> list[dict]:
    """Every selected model × target × framework group, in accuracy.yaml order."""
    model_ids = selection(models, list(config["models"]), "model")
    target_ids = selected_targets(targets)
    framework_ids = selection(frameworks, list(PLUGIN_SWITCHES), "framework")
    out = []
    for model_id, model in config["models"].items():
        if model_id not in model_ids:
            continue
        for target_id, target in model["targets"].items():
            for framework in target["frameworks"]:
                group_path(model_id, target_id, framework)
                if framework not in framework_ids or target_id not in target_ids:
                    continue
                out.append(
                    {
                        "model": {"id": model_id, "display_name": model["display_name"]},
                        "target": {"id": target_id},
                        "framework": {"id": framework},
                        "family": model["family"],
                        "weights": dict(model["weights"]),
                        "hardware": hardware(target_id),
                        "concurrency": model["concurrency"],
                    }
                )
    return out


def recipe_path(group: dict, root: Path = RECIPES) -> Path:
    return (
        root
        / group["family"]
        / group["target"]["id"]
        / group["framework"]["id"]
        / f"accuracy.{group['model']['id']}.json"
    )


def flag_value(command: list[str], flags: tuple[str, ...]) -> str | None:
    """The value of the one flag of flags in command, as --flag value or --flag=value; None when absent."""
    found = []
    for index, arg in enumerate(command):
        name, equals, value = arg.partition("=")
        if name in flags:
            found.append(value if equals else command[index + 1] if index + 1 < len(command) else None)
    if len(found) > 1:
        raise ConfigError(f"{' / '.join(flags)} is given {len(found)} times")
    return found[0] if found else None


# RULER fills a NIAH prompt until it plus max_gen_toks reaches the length, counting with the bare
# tokenizer; the server adds special tokens on top, so a length runs only with this slack to spare.
NIAH_HEADROOM = 256


def niah_fits(length: int, context: int) -> bool:
    return length + NIAH_HEADROOM <= context


def max_model_len(recipe: dict, framework: str) -> int:
    value = flag_value(recipe["launch"]["command"], (LENGTH_FLAGS[framework],))
    if value is None or not value.isdigit() or int(value) <= 0:
        raise ConfigError(f"the launch command needs {LENGTH_FLAGS[framework]} <tokens>")
    return int(value)


def recipe_errors(recipe, group: dict) -> list[str]:
    """Every way the recipe breaks the accuracy rules; empty when plan accepts it."""
    if not isinstance(recipe, dict) or recipe.get("schema") != 1:
        return ["schema must be 1"]
    launch, runtime = recipe.get("launch"), recipe.get("runtime")
    if not isinstance(launch, dict) or not isinstance(launch.get("command"), list) or not launch["command"]:
        return ["launch.command must be a non-empty list"]
    command, env = launch["command"], launch.get("env", {})
    errors = []
    if not all(isinstance(arg, str) for arg in command):
        return ["launch.command must hold only strings"]
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        errors.append("launch.env must map strings to strings")
        env = {}
    if not isinstance(recipe.get("served_model_name"), str) or not recipe["served_model_name"]:
        errors.append("served_model_name must be a non-empty string")
    if not isinstance(runtime, dict) or not all(positive_number(runtime.get(key)) for key in RUNTIME_KEYS):
        errors.append(f"runtime needs positive {', '.join(RUNTIME_KEYS)}")
    for placeholder in PLACEHOLDERS:
        if command.count(placeholder) != 1:
            errors.append(f"launch.command must hold {placeholder} once, as its own argument")
    if bad := [arg for arg in command if "${" in arg and arg not in PLACEHOLDERS]:
        errors.append(f"unknown placeholders: {', '.join(bad)}")
    if bad := [arg for arg in command if SYNTHETIC.search(arg)] + [
        f"{k}={v}" for k, v in env.items() if SYNTHETIC.search(k) or SYNTHETIC.search(v)
    ]:
        errors.append(f"synthetic or simulated settings are not allowed: {', '.join(bad)}")
    gpus = recipe.get("gpus")
    try:
        tp = flag_value(command, TP_FLAGS)
    except ConfigError as error:
        tp, errors = None, [*errors, str(error)]
    if not positive_int(gpus) or tp != str(gpus):
        errors.append("gpus must equal the one tensor-parallel size in the launch command")
    elif gpus > group["hardware"]["gpu_count"]:
        errors.append(f"gpus {gpus} exceeds the target's {group['hardware']['gpu_count']}")
    if recipe.get("aiter", "image") not in AITER_SOURCES:
        errors.append(f"aiter must be one of {', '.join(AITER_SOURCES)}")
    try:
        max_model_len(recipe, group["framework"]["id"])
    except ConfigError as error:
        errors.append(str(error))
    return errors


def load_recipe(group: dict, root: Path = RECIPES) -> dict:
    path = recipe_path(group, root)
    if not path.is_file():
        raise ConfigError(f"missing recipe {path}")
    recipe = read_json(path)
    if errors := recipe_errors(recipe, group):
        raise ConfigError(f"{path}: {'; '.join(errors)}")
    return recipe
