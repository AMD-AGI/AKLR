# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The machines the benchmarks measure on, from benchmarks/targets.yaml: each its arch, its GPUs and its runner."""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

import yaml

from utils.gh import ConfigError

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ROOT / "benchmarks" / "targets.yaml"
# The machines AKLR knows; device.py imports torch, which the plan jobs have not, so it is read, not imported.
DEVICE = ROOT / "aklr" / "core" / "platform" / "device.py"
FIELDS = ("machine", "arch", "gpu_name_pattern", "gpu_count", "runner")


def known_machines(path: Path = DEVICE) -> dict[str, str]:
    """Each Machine's name and the arch _ARCH_OF gives it."""
    members: dict[str, dict[str, str]] = {"Arch": {}, "Machine": {}}
    arch_of = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name in members:
            for statement in node.body:
                if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant):
                    members[node.name][statement.targets[0].id] = statement.value.value
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "_ARCH_OF":
            arch_of = {key.attr: value.attr for key, value in zip(node.value.keys, node.value.values)}
    return {members["Machine"][machine]: members["Arch"][arch] for machine, arch in arch_of.items()}


@cache
def load_targets(path: Path = TARGETS) -> dict[str, dict]:
    """targets.yaml's targets by id, each checked against the machines AKLR knows."""
    targets = (yaml.safe_load(path.read_text()) or {}).get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ConfigError(f"{path} needs a targets mapping")
    machines = known_machines()
    for target_id, target in targets.items():
        where = f"{path.name}: targets.{target_id}"
        if not isinstance(target, dict) or sorted(target) != sorted(FIELDS):
            raise ConfigError(f"{where} needs exactly {', '.join(FIELDS)}")
        if target["machine"] not in machines or target_id != target["machine"].lower():
            raise ConfigError(f"{where}: the id is a Machine's name in lower case: {', '.join(machines)}")
        if target["arch"] != machines[target["machine"]]:
            raise ConfigError(f"{where}: {target['machine']} is of {machines[target['machine']]}")
        if type(target["gpu_count"]) is not int or target["gpu_count"] <= 0:
            raise ConfigError(f"{where}.gpu_count must be a positive integer")
        for key in ("gpu_name_pattern", "runner"):
            if not isinstance(target[key], str) or not target[key].strip() or "\n" in target[key]:
                raise ConfigError(f"{where}.{key} must be a nonempty string")
        try:
            re.compile(target["gpu_name_pattern"])
        except re.error as error:
            raise ConfigError(f"{where}: invalid gpu_name_pattern: {error}") from error
    return targets


def target(target_id: str) -> dict:
    targets = load_targets()
    if target_id not in targets:
        raise ConfigError(f"unknown target {target_id!r}; targets.yaml has {', '.join(targets)}")
    return targets[target_id]


def hardware(target_id: str) -> dict:
    """The GPUs a run on the target must see, as a run's plan records them."""
    found = target(target_id)
    return {
        "gpu_name_pattern": found["gpu_name_pattern"],
        "gpu_arch": found["arch"],
        "gpu_count": found["gpu_count"],
    }


def runner(target_id: str) -> str:
    return target(target_id)["runner"]


def machine_label(target_id: str) -> str:
    """The PR label that runs a benchmark on the target's machine, ci:<target id>, as ci:mi355x."""
    return f"ci:{target_id}"


def selected_targets(value: str = "all") -> set[str]:
    """The targets a selection names: `all` of targets.yaml's, or their ids, comma-separated."""
    known = list(load_targets())
    if value == "all":
        return set(known)
    chosen = {item.strip() for item in value.split(",") if item.strip()}
    if not chosen or chosen - set(known):
        raise ConfigError(
            f"unknown target in {value!r}; choose from {', '.join(known)}, comma-separated, or all"
        )
    return chosen
