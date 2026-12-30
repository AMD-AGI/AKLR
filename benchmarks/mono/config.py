# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Read mono.yaml and each group's recipe.

mono.yaml is read with mono.model_config. A group's recipe, serving.<model>.json, is an AgentX recipe of one point
at concurrency 1 measured for `duration_s`, the server both sides share, and `sides`: what each side adds to it. A
group measures the sides its recipe names, AKLR's always.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml
from utils.gh import ConfigError
from utils.targets import selected_targets

from mono.common import target_path
from mono.model_config import model_config, select_runs

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = APP_DIR / "mono.yaml"
SCHEMA = 1
# The framework's own mono kernel with AKLR off, then AKLR's with AKLR on.
SIDES = ("baseline", "aklr")
MODES = {"baseline": "disabled", "aklr": "enabled"}
# What a side adds to the shared point's server: environment, and arguments after its command.
SIDE_FIELDS = ("env", "args")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict):
        raise ConfigError(f"{path} needs a models mapping")
    duration = config.get("duration_s")
    if type(duration) is not int or duration <= 0:
        raise ConfigError(f"{path} needs duration_s, a positive number of seconds")
    return config


def group_path(model: str, target: str, framework: str) -> Path:
    """A group's directory in a plan, the results and the site, its ids checked."""
    return target_path(model, target, framework)


def group_config(config: dict, model_id: str, target_id: str, framework_id: str) -> dict:
    """A group as mono.model_config merges it, with its known_failing side and reason when mono.yaml names one. Its weights
    pin no revision: the sweep loads the one copy the shared HF hub cache holds."""
    group = model_config(config, model_id, target_id, framework_id, pinned=False)
    known = config["models"][model_id]["targets"][target_id]["frameworks"][framework_id].get("known_failing")
    if known is not None:
        valid = (
            isinstance(known, dict) and known.get("side") in SIDES and isinstance(known.get("reason"), str)
        )
        if not valid:
            raise ConfigError(
                f"models.{model_id}.targets.{target_id}.frameworks.{framework_id}.known_failing needs a side "
                f"({', '.join(SIDES)}) and a reason"
            )
        group["known_failing"] = {"side": known["side"], "reason": known["reason"]}
    return group


def groups(config: dict, models: str = "all", frameworks: str = "all", targets: str = "all") -> list[dict]:
    """Every selected model/target/framework group on the selected targets, in mono.yaml order."""
    target_ids = selected_targets(targets)
    selected = [
        group_config(config, model_id, target_id, framework_id)
        for model_id, target_id, framework_id in select_runs(config, models, "all", frameworks)
        if target_id in target_ids
    ]
    if not selected:
        raise ConfigError(f"no group selected on {', '.join(sorted(target_ids))}")
    return selected


def check_recipe(recipe: dict, path: Path, duration: int) -> None:
    """A group's recipe: one point, at concurrency 1, measured for duration seconds."""
    points = recipe.get("points") if isinstance(recipe, dict) else None
    if not isinstance(points, list) or len(points) != 1 or not isinstance(points[0], dict):
        raise ConfigError(f"{path}: a mono recipe holds one point")
    point = points[0]
    if point.get("conc") != 1:
        raise ConfigError(f"{path}: the point's concurrency must be 1")
    if (point.get("client_env") or {}).get("DURATION") != str(duration):
        raise ConfigError(
            f"{path}: the point's client_env.DURATION must be {duration}, mono.yaml's duration_s"
        )


def option(arg: str) -> str:
    """A command-line option's name: --tp of --tp=8 as of --tp."""
    return arg.split("=", 1)[0]


def side_recipes(recipe: dict, path: Path, duration: int) -> dict[str, dict]:
    """Each side's recipe, in SIDES order: the shared one with what the side adds. A side adds environment the
    shared server does not set and arguments it does not pass, so a side never changes what the other reads as
    shared."""
    sides = recipe.get("sides") if isinstance(recipe, dict) else None
    if not isinstance(sides, dict) or "aklr" not in sides or set(sides) - set(SIDES):
        raise ConfigError(f"{path}: sides needs aklr, optionally baseline, and no other side")
    shared = {key: value for key, value in recipe.items() if key != "sides"}
    check_recipe(shared, path, duration)
    launch = shared["points"][0].get("launch")
    if (
        not isinstance(launch, dict)
        or not isinstance(launch.get("command"), list)
        or not isinstance(launch.get("env"), dict)
    ):
        raise ConfigError(f"{path}: the point's launch needs a command list and an env mapping")
    # an option by its name, whether its value follows it or is joined to it by "="
    shared_options = {option(arg) for arg in launch["command"] if arg.startswith("-")}
    recipes = {}
    for side in (side for side in SIDES if side in sides):
        adds = sides[side]
        env = adds.get("env", {}) if isinstance(adds, dict) else None
        args = adds.get("args", []) if isinstance(adds, dict) else None
        if (
            not isinstance(adds, dict)
            or set(adds) - set(SIDE_FIELDS)
            or not isinstance(env, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in env.items())
            or not isinstance(args, list)
            or not all(isinstance(arg, str) for arg in args)
        ):
            raise ConfigError(f"{path}: sides.{side} holds only env (strings) and args (a list of strings)")
        clash = sorted(set(env) & set(launch["env"])) + [
            arg for arg in args if arg.startswith("-") and option(arg) in shared_options
        ]
        if clash:
            raise ConfigError(
                f"{path}: sides.{side} sets {clash}, which the shared point sets; move it to each side"
            )
        mine = copy.deepcopy(shared)
        served = mine["points"][0]["launch"]
        served["command"] += args
        served["env"].update(env)
        recipes[side] = mine
    return recipes
