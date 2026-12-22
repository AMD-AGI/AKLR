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
FIELDS = ("model", "framework", "target", "workload", "concurrency", "mode")
# words that ask for the problems and nothing after them; without them Shepherd takes the executable ones on
PROBLEMS_ONLY = re.compile(
    r"\bproblems? only\b|\bonly (?:set|the) problems\b|\b(?:without|no|do not|don't) optimi[sz]|只出题|不要?优化",
    re.I,
)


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
    """A model's names as a request may write them: its display name, that name but its last word (the precision,
    by the registry's naming), and its weights repo's name."""
    display = model["display_name"].split()
    names = {" ".join(display), " ".join(display[:-1]), model["weights"]["repo"].split("/")[-1]}
    return {n for n in names if key(n)}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# words a request writes next to a model's name that are no part of it: a parallelism, a concurrency, a length
SERVING = re.compile(r"(?:tp|dp|ep|pp|cp|dcp)\d*|c\d+|\d+k?|aklr")


def spans(
    name: str, text: str, own: set[str], others: set[str], known: set[str]
) -> tuple[list[tuple[int, int]], list[tuple[str, int, int]]]:
    """Where the text writes `name` whole, and where it writes it as the start of a name the registry does not hold.

    Whole: its words joined by spaces, hyphens, dots, slashes or underscores, or by nothing, not running on into
    another word through one of those or directly ("Model-3" is not named by "Model-3-Lite" or "Model-30"), and not
    followed by a word of another registered model's name ("Model-3 Lite", where the registry names a "Lite" model).
    Followed after a space by a capitalized word that is none of its model's (`own`), of the registry's (`known`: frameworks,
    targets, workloads) or of a serving's (SERVING) ("Model-3 Max"), it names a variant the registry does not hold:
    that is returned (with where it is written), never read as the base model."""
    t = text.lower()
    pattern = r"(?<![a-z0-9])" + r"[\s./_-]*".join(map(re.escape, words(name))) + r"(?![./_-]?[a-z0-9])"
    found, unknown = [], []
    for m in re.finditer(pattern, t):
        follower = (
            re.match(r"[ \t]+([A-Za-z0-9][A-Za-z0-9.]*)", text[m.end() :]) if len(t) == len(text) else None
        )
        after = re.match(r"\W*([a-z0-9]+)", t[m.end() :])
        if (
            after and after[1] in others
        ):  # another registered model's word: its name, or a variant of this one
            if follower:
                unknown.append(
                    (f"{text[m.start() : m.end()]} {follower[1]}", m.start(), m.end() + follower.end())
                )
            continue
        if follower and follower[1] != follower[1].lower():
            w = words(follower[1])
            if not (set(w) <= own | known | others or all(SERVING.fullmatch(x) for x in w)):
                unknown.append(
                    (f"{text[m.start() : m.end()]} {follower[1]}", m.start(), m.end() + follower.end())
                )
                continue
        found.append(m.span())
    return found, unknown


def lengths(text: str) -> set[tuple[int, int]]:
    """The input and output lengths a request names: "8K in / 1K out", "8k1k", "isl 8192 osl 1024"."""
    t = text.lower()
    found = {(int(a), int(b)) for a, b in re.findall(r"isl\D{0,3}(\d+).{0,40}?osl\D{0,3}(\d+)", t)}
    found |= {
        (int(a) * 1024, int(b) * 1024)
        for a, b in re.findall(r"(\d+)\s*k\s*(?:tokens?\s*)?(?:in(?:put)?)?\s*[/,x×-]?\s*(\d+)\s*k\b", t)
    }
    return found


def read(text: str, config: dict, groups: list[dict]) -> dict:
    """The request's fields, each the registry's ids its words name (a set: none, one or several: a request that
    names two of a field is ambiguous, never read as its first)."""
    t, k = text.lower(), key(text)
    ids = {g["model"]["id"] for g in groups}
    own = {m: {w for n in model_names(config["models"][m]) for w in words(n)} for m in ids}
    vocabulary = set().union(*own.values()) if own else set()
    known = {w for g in groups for f in ("framework", "target") for w in words(g[f]["id"])}
    known |= {w for x in config["workloads"] for w in words(x["id"])}
    # its weights repo's full id names a model too (its owner's words are no model's)
    found_at, unknown = {}, []
    for m in ids:
        found_at[m] = []
        for n in model_names(config["models"][m]) | {config["models"][m]["weights"]["repo"]}:
            at, doubts = spans(n, text, own[m], vocabulary - own[m], known)
            found_at[m] += at
            unknown += doubts
    # a name written on into a registered model's longer name is that model's, not a variant the registry lacks
    unregistered = {
        u for u, a, b in unknown if not any(x <= a and b <= y for at in found_at.values() for x, y in at)
    }
    # a model named only inside another's longer name ("Model-3" in "Model-3 FP8" where both are registered) is not
    # named; two models named apart are both named (the request is then ambiguous)
    models = {
        m
        for m, at in found_at.items()
        if any(
            not any(o != m and a <= x and y <= b and (a, b) != (x, y) for o in ids for a, b in found_at[o])
            for x, y in at
        )
    }
    found = lengths(text)
    concurrency = {
        int(a or b) for a, b in re.findall(r"(?:concurrency|conc\.?|并发)\D{0,6}(\d+)|\bc(\d+)\b", t)
    }
    modes = {
        "enabled" if m in ("on", "enabled") else "disabled"
        for m in re.findall(r"aklr\W{0,3}(on|off|enabled|disabled)\b", t)
    }
    return {
        "model": sorted(models),
        "framework": sorted(
            {g["framework"]["id"] for g in groups if re.search(rf"\b{g['framework']['id']}\b", t)}
        ),
        "target": sorted({g["target"]["id"] for g in groups if re.search(rf"\b{g['target']['id']}\b", t)}),
        "workload": sorted(
            {w["id"] for w in config["workloads"] if (w["isl"], w["osl"]) in found or key(w["id"]) in k}
        ),
        "concurrency": sorted(concurrency),
        "mode": sorted(modes) or ["disabled"],  # AKLR off unless the request says on
        "unregistered": sorted(unregistered),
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
    if fields["unregistered"]:  # a variant the registry does not hold is not its base model
        plan |= {
            "status": "no_point",
            "why": "the request names "
            + ", ".join(f"'{u}'" for u in fields["unregistered"])
            + ", which no trusted point serves",
        }
        plan["candidates"] = [
            model_config.group_key(g["model"]["id"], g["target"]["id"], g["framework"]["id"]) for g in found
        ]
        return plan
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
        "mode": fields["mode"][0],
        "client": config["client"],
        "forge": not PROBLEMS_ONLY.search(text),
    }
