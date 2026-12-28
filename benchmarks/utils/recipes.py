# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The recipes' layout, every benchmark's: recipes/<family>/<target>/<framework>/<file>, each file one its
configuration names (a model's family, its targets of targets.yaml, their frameworks), and each it names there.

python3 -m utils.recipes, from benchmarks/: every file out of place, missing or named by no model, and why.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from utils.targets import load_targets

BENCHMARKS = Path(__file__).resolve().parents[1]
FRAMEWORKS = ("sglang", "vllm")


@dataclass(frozen=True)
class Layout:
    """A benchmark's recipes: the configurations that name them, and each model's files, by its id and side."""

    directory: str
    configs: tuple[str, ...]
    names: tuple[str, ...]  # file names, of {model}; the first is required, the others not
    others: tuple[str, ...] = ()  # files of recipes/ that are no recipe


LAYOUTS = (
    # problem_points.yaml's models are served by e2e's recipes, on e2e.yaml's workloads
    Layout("e2e_perf", ("e2e.yaml", "problem_points.yaml"), ("serving.{model}.json",)),
    Layout("accuracy", ("accuracy.yaml",), ("accuracy.{model}.json",)),
    Layout("agentx", ("agentx.yaml",), ("serving.{model}.json",), others=("serving.schema.json",)),
    # a group without the framework's own mono kernel measures AKLR's alone
    Layout("mono", ("mono.yaml",), ("serving.{model}.aklr.json", "serving.{model}.baseline.json")),
)


def named(layout: Layout, root: Path, targets: dict) -> tuple[dict[Path, bool], list[str]]:
    """The recipes the configurations name, each whether it is required, and what in them is out of place."""
    recipes: dict[Path, bool] = {}
    errors = []
    for name in layout.configs:
        config = yaml.safe_load((root / layout.directory / name).read_text()) or {}
        for model_id, model in (config.get("models") or {}).items():
            for target_id, target in (model.get("targets") or {}).items():
                where = f"{layout.directory}/{name}: models.{model_id}.targets.{target_id}"
                if target_id not in targets:
                    errors.append(f"{where}: no target of targets.yaml ({', '.join(targets)})")
                for framework in target.get("frameworks") or ():
                    if framework not in FRAMEWORKS:
                        errors.append(f"{where}: framework {framework!r} is none of {', '.join(FRAMEWORKS)}")
                    directory = Path(str(model.get("family"))) / target_id / framework
                    for index, file in enumerate(layout.names):
                        path = directory / file.format(model=model_id)
                        recipes[path] = recipes.get(path, False) or index == 0
    return recipes, errors


def layout_errors(root: Path = BENCHMARKS, targets: dict | None = None) -> list[str]:
    """Every recipe file out of place, missing, or named by no model of its benchmark's configurations."""
    targets = load_targets() if targets is None else targets
    errors = []
    for layout in LAYOUTS:
        recipes, out_of_place = named(layout, root, targets)
        errors += out_of_place
        directory = root / layout.directory / "recipes"
        names = " or ".join(layout.configs)
        for path, required in recipes.items():
            if required and not (directory / path).is_file():
                errors.append(f"{layout.directory}/recipes/{path}: missing; {names} names it")
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory)
            if path.is_file() and relative not in recipes and relative.as_posix() not in layout.others:
                errors.append(f"{layout.directory}/recipes/{relative}: no model of {names} names it")
    return errors


def main() -> int:
    errors = layout_errors()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
