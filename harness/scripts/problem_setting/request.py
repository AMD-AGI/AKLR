# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A set-problems request: from an issue's words to one trusted point of the e2e registry (a model, a target, a
serving framework, a workload at a concurrency), or why there is none.

The registry is e2e.yaml's daily matrix with problem_points.yaml's models, each served by its trusted recipe. The
issue only selects among those points: its words are matched against the registry's own names (a model's display
name or weights repo, a target's id, a framework's id, a workload's lengths), and nothing it says is run or passed on.
A word that names two points, or none, is reported, never guessed.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "benchmarks"))

from e2e_perf import model_config  # noqa: E402

POINTS = REPO / "benchmarks" / "e2e_perf" / "problem_points.yaml"
FIELDS = ("model", "framework", "target", "workload", "concurrency")


def registry(points: Path = POINTS) -> dict:
    """e2e.yaml with problem_points.yaml's models joined (a model in both is an error)."""
    config = model_config.load_config()
    extra = yaml.safe_load(points.read_text())["models"]
    if both := sorted(set(extra) & set(config["models"])):
        raise model_config.ConfigError(f"{points}: models already in e2e.yaml: {', '.join(both)}")
    for model_id, model in extra.items():
        if not model_config.valid_concurrency(model.get("concurrency")):
            raise model_config.ConfigError(
                f"{points}: model {model_id} needs concurrency as distinct positive ints"
            )
    return config | {"models": config["models"] | extra}


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def model_names(model: dict) -> set[str]:
    """A model's names as a request may write them, keyed: its display name, that name but its last word (the
    precision, by the registry's naming), and its weights repo's name."""
    display = model["display_name"].split()
    names = {
        key(" ".join(display)),
        key(" ".join(display[:-1])),
        key(model["weights"]["repo"].split("/")[-1]),
    }
    return names - {""}


def lengths(text: str) -> tuple[int, int] | None:
    """The input and output lengths a request names: "8K in / 1K out", "8k1k", "isl 8192 osl 1024"."""
    t = text.lower()
    if m := re.search(r"isl\D{0,3}(\d+).{0,40}?osl\D{0,3}(\d+)", t):
        return int(m[1]), int(m[2])
    if m := re.search(r"(\d+)\s*k\s*(?:tokens?\s*)?(?:in(?:put)?)?\s*[/,x×-]?\s*(\d+)\s*k\b", t):
        return int(m[1]) * 1024, int(m[2]) * 1024
    return None


def read(text: str, config: dict, groups: list[dict]) -> dict:
    """The request's fields, each the registry's ids its words name (a set: none, one or several)."""
    t, k = text.lower(), key(text)
    models = {
        g["model"]["id"]
        for g in groups
        if any(n in k for n in model_names(config["models"][g["model"]["id"]]))
    }
    # where a request names a model and also a longer name of it (a precision), the longer one wins
    longest = {m: max(len(n) for n in model_names(config["models"][m]) if n in k) for m in models}
    if models:
        models = {m for m in models if longest[m] == max(longest.values())}
    workload = lengths(text)
    concurrency = re.search(r"(?:concurrency|conc\.?|并发)\D{0,6}(\d+)|\bc(\d+)\b", t)
    mode = re.search(r"aklr\W{0,3}(on|off|enabled|disabled)\b", t)
    return {
        "model": sorted(models),
        "framework": sorted(
            {g["framework"]["id"] for g in groups if re.search(rf"\b{g['framework']['id']}\b", t)}
        ),
        "target": sorted({g["target"]["id"] for g in groups if re.search(rf"\b{g['target']['id']}\b", t)}),
        "workload": sorted(
            {w["id"] for w in config["workloads"] if workload == (w["isl"], w["osl"]) or key(w["id"]) in k}
        ),
        "concurrency": sorted({int(next(x for x in concurrency.groups() if x))} if concurrency else set()),
        "mode": "enabled" if mode and mode[1] in ("on", "enabled") else "disabled",
    }


def resolve(text: str, points: Path = POINTS) -> dict:
    """The plan of a request: ready (one trusted point, workload and concurrency), or why not: details missing,
    ambiguous (several points), or no trusted point."""
    config = registry(points)
    groups = model_config.groups(config)
    fields = read(text, config, groups)
    plan = {"schema": "set-problems-plan/1", "request": fields, "status": "ready", "why": None}
    missing = [f for f in FIELDS if not fields[f]]
    several = [f for f in FIELDS if len(fields[f]) > 1]
    found = [
        g
        for g in groups
        if all(not fields[f] or g[f]["id"] in fields[f] for f in ("model", "framework", "target"))
    ]
    if missing:
        plan |= {"status": "needs_details", "why": "the request does not name: " + ", ".join(missing)}
    elif several or len(found) > 1:
        plan |= {
            "status": "ambiguous",
            "why": "the request names several: " + ", ".join(several or ["points"]),
        }
    elif not found:
        plan |= {"status": "no_point", "why": "no trusted point serves this model, target and framework"}
    if not found or len(found) > 1 or missing or several:
        plan["candidates"] = [
            model_config.group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]) for g in found
        ]
        return plan
    group = found[0]
    concurrency = fields["concurrency"][0]
    if concurrency not in group["workloads"][0]["concurrency"]:
        return plan | {
            "status": "no_point",
            "why": f"concurrency {concurrency} is not one of the point's {group['workloads'][0]['concurrency']}",
        }
    recipe_path = model_config.recipe_path(group)
    recipe = model_config.load_recipe(group)
    workload = next(w for w in group["workloads"] if w["id"] == fields["workload"][0])
    return plan | {
        "point": {
            "key": model_config.group_key(
                group["model"]["id"], group["target"]["id"], group["framework"]["id"]
            ),
            "model": group["model"],
            "target": group["target"],
            "framework": group["framework"],
            "weights": group["weights"],
            "hardware": group["hardware"],
            "recipe": str(recipe_path.relative_to(REPO)),
            "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
            "gpus": recipe["gpus"],
            "aiter": recipe.get("aiter", "image"),
        },
        "workload": {k: v for k, v in workload.items() if k != "concurrency"},
        "concurrency": concurrency,
        "mode": fields["mode"],
        "client": config["client"],
    }
