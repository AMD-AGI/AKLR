# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Read mono.yaml and each group's side recipes.

mono.yaml has agentx.yaml's shape, read with AgentX's model configuration. A group measures the sides it has a
recipe for, AKLR's always: each an AgentX recipe of one point at concurrency 1 measured for `duration_s`.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from agentx.model_config import model_config, select_runs
from agentx.serving_config import recipe_path as agentx_recipe_path
from agentx.utils import target_path
from utils.gh import ConfigError

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = APP_DIR / "mono.yaml"
SCHEMA = 1
# The framework's own mono kernel with AKLR off, then AKLR's with AKLR on.
SIDES = ("baseline", "aklr")
MODES = {"baseline": "disabled", "aklr": "enabled"}
# Why a group's sweep saved no results, where they would be: the SaFE job's own failure, which safe_gpu_job.py
# leaves in FAILED (the pod replaced, the reports cut short) or NOT_RUN (no node took the pod).
SWEEP_ERROR = "sweep_error.txt"
JOB_REASONS = ("FAILED", "NOT_RUN")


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
    """A group as AgentX defines it, with its known_failing side and reason when mono.yaml names one. Its weights
    pin no revision: the pod loads the one copy the shared HF hub cache holds."""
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


def groups(config: dict, models: str = "all", frameworks: str = "all") -> list[dict]:
    """Every selected model/target/framework group, in mono.yaml order."""
    return [
        group_config(config, model_id, target_id, framework_id)
        for model_id, target_id, framework_id in select_runs(config, models, "all", frameworks)
    ]


def recipe_path(config_path: str | Path, group: dict, side: str) -> Path:
    """recipes/<family>/<target>/<framework>/serving.<model>.<side>.json beside mono.yaml."""
    path = agentx_recipe_path(config_path, group)
    return path.with_name(f"{path.name.removesuffix('.json')}.{side}.json")


def check_recipe(recipe: dict, path: Path, duration: int) -> None:
    """A side's recipe: one point, at concurrency 1, measured for duration seconds."""
    points = recipe.get("points") if isinstance(recipe, dict) else None
    if not isinstance(points, list) or len(points) != 1 or not isinstance(points[0], dict):
        raise ConfigError(f"{path}: a side's recipe holds one point")
    point = points[0]
    if point.get("conc") != 1:
        raise ConfigError(f"{path}: the point's concurrency must be 1")
    if (point.get("client_env") or {}).get("DURATION") != str(duration):
        raise ConfigError(
            f"{path}: the point's client_env.DURATION must be {duration}, mono.yaml's duration_s"
        )
