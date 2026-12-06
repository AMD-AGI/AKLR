# SPDX-License-Identifier: MIT
"""Each group's AKLR on / off gain over the runs site-data's e2e/runs/ archives, in history.json.

Only on / off ratios are kept: the CI machines change from run to run, so absolute throughput is not
comparable across runs. A segment is everything a run's measurement depends on but the AKLR commit;
a change against the previous run is shown only within a segment and between two complete runs.
An attempt that saved no results is archived as attempt.json; it belongs to no segment.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from e2e_perf.model_config import group_path
from e2e_perf.utils import pair, read_json, sha256_json, write_json

SCHEMA = 1
WINDOW_DAYS = 7
QUANTS = ("mxfp4", "fp4", "fp8", "bf16")
# What may sit between a model's name and its quantization in a PR title: GLM-5.2 FP8, Kimi-K3 MXFP4.
BEFORE_QUANT = re.compile(r"(?:flash|next|open|k\d|\d)*?(mxfp4|fp4|fp8|bf16)")

Changes = Callable[[str, str], dict]


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def same_quant(quant: str) -> str:
    return "fp4" if quant == "mxfp4" else quant


def keywords(display_name: str) -> list[str]:
    """The model's name without quantization, 'Open' or a TP size, and its series (glm52, qwen38)."""
    words = [
        word
        for word in display_name.split()
        if norm(word) not in {*QUANTS, "open"} and not re.fullmatch(r"tp\d+", norm(word))
    ]
    full = norm(" ".join(words))
    series = re.match(r"[a-z]+\d+", full)
    found = {full, series.group(0) if series else ""}
    return sorted(key for key in found if len(key) >= 5)


def quants(model_id: str, display_name: str) -> set[str]:
    named = {same_quant(quant) for quant in QUANTS if quant in norm(display_name)}
    return named or {quant for quant in ("fp8", "fp4", "bf16") if quant in model_id}


def related(title: str, keys: list[str], model_quants: set[str]) -> bool:
    """Whether a PR title names the model: one mention not followed by another quantization is enough."""
    text = norm(title)
    for key in keys:
        start = text.find(key)
        while start >= 0:
            after = BEFORE_QUANT.match(text[start + len(key) :])
            if not after or not model_quants or same_quant(after.group(1)) in model_quants:
                return True
            start = text.find(key, start + 1)
    return False


def segment(run: dict) -> str:
    """What the measurement depends on but the AKLR commit: image, recipe, workloads, client, weights, GPUs,
    the server's installed packages (an AITER pin installed over the image) and its environment overrides."""
    parts = ("image", "recipe_sha256", "workloads", "client", "weights", "gpus")
    overrides = ((run.get("execution") or {}).get("server_environment") or {}).get("overrides")
    found = {part: run.get(part) for part in parts}
    return sha256_json({**found, "server_packages": run.get("server_packages"), "overrides": overrides})[:12]


def segment_starts(runs: list[dict]) -> set[int]:
    """The indexes of runs whose segment differs from the last run before them that has one."""
    starts, last = set(), None
    for i, run in enumerate(runs):
        if run["segment"] is None:
            continue
        if last is not None and run["segment"] != last:
            starts.add(i)
        last = run["segment"]
    return starts


def latest_segment(runs: list[dict]) -> list[dict]:
    """The runs since the latest segment began; runs without a segment inside it are kept."""
    known = [run["segment"] for run in runs if run["segment"] is not None]
    if not known:
        return []
    tail = []
    for run in reversed(runs):
        if run["segment"] not in (None, known[-1]):
            break
        tail.append(run)
    return tail[::-1]


def record(results: dict, repo_url: str) -> dict:
    """One run of a group, from its archived results."""
    run = results["run"]
    comparison = pair(results)
    run_id = str(run.get("id"))
    return {
        "run_id": run_id,
        "run_url": f"{repo_url}/actions/runs/{run_id}" if run_id.isdigit() else None,
        "at": run.get("finished_at") or run.get("started_at"),
        "commit": run.get("aklr_sha"),
        "segment": segment(run),
        "status": comparison["status"],
        "matched": comparison["matched"],
        "expected": comparison["expected"],
        "tput": comparison["tput_geomean_ratio"],
        "intvty": comparison["intvty_geomean_ratio"],
        "points": [
            {"workload": row["workload"], "conc": row["conc"], "tput": row["tput_ratio"]}
            for row in comparison["rows"]
        ],
    }


def failed_record(attempt: dict) -> dict:
    """One attempt of a group that saved no results, from its archived attempt.json."""
    return {
        "run_id": str(attempt["run_id"]),
        "run_url": attempt.get("run_url"),
        "at": attempt.get("at"),
        "commit": attempt.get("commit"),
        "segment": None,
        "status": attempt["status"],
        "error": attempt.get("error"),
        "matched": 0,
        "expected": attempt.get("expected"),
        "tput": None,
        "intvty": None,
        "points": [],
    }


def collect(section: Path, key: str, repo_url: str) -> list[dict]:
    """The group's archived runs and attempts without results, oldest first; unreadable archives are skipped."""
    relative = group_path(*key.split("/"))
    runs: dict[str, dict] = {}
    for path in sorted(section.glob(f"runs/*/{relative.as_posix()}/*.json")):
        if path.name not in ("results.json", "attempt.json"):
            continue
        try:
            if path.name == "results.json":
                runs[path.parent.relative_to(section).parts[1]] = record(read_json(path), repo_url)
            else:
                runs.setdefault(path.parent.relative_to(section).parts[1], failed_record(read_json(path)))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{key}: skipped {path.relative_to(section)}: {type(error).__name__}: {error}")
    return sorted(runs.values(), key=lambda run: (run["at"] or "", run["run_id"]))


def delta(current: dict, previous: dict | None) -> dict | None:
    """The change against the previous complete run; none for an incomplete run or the first one."""
    if current["status"] != "ok":
        return {"skipped": True}
    if previous is None:
        return None
    return {
        "vs": previous["run_id"],
        "tput": current["tput"] / previous["tput"],
        "intvty": current["intvty"] / previous["intvty"]
        if current["intvty"] and previous["intvty"]
        else None,
        "cross": current["segment"] != previous["segment"],
    }


def changes_between(base: str, head: str, changes: Changes, cached: dict | None) -> dict:
    """The PRs landed on main between two measured commits, from the cache when it holds the same range."""
    if cached and cached.get("base") == base and cached.get("head") == head and not cached.get("error"):
        return cached
    found = changes(base, head)
    return {
        "base": base,
        "head": head,
        "count": len(found.get("entries") or []),
        "error": found.get("error"),
        "prs": [
            {"number": item["number"], "title": item["title"], "url": item.get("url")}
            for item in found.get("entries") or []
            if item.get("number") is not None
        ],
    }


def build(runs: list[dict], keys: list[str], model_quants: set[str], changes: Changes, cache: dict) -> list:
    """Each run with its change against the previous complete run and the related PRs landed since it."""
    previous = None
    for run in runs:
        run["delta"] = delta(run, previous)
        base, head = (previous or {}).get("commit"), run["commit"]
        if base and head and "unknown" not in (base, head):
            landed = changes_between(base, head, changes, (cache.get(run["run_id"]) or {}).get("landed"))
            landed["related"] = [
                pr["number"] for pr in landed["prs"] if related(pr["title"], keys, model_quants)
            ]
            run["landed"] = landed
        else:
            run["landed"] = None
        if run["status"] == "ok":
            previous = run
    return runs


def history_path(section: Path, key: str) -> Path:
    return section / group_path(*key.split("/")) / "history.json"


def read(section: Path, key: str) -> dict | None:
    path = history_path(section, key)
    try:
        data = read_json(path) if path.is_file() else None
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("schema") == SCHEMA else None


def update(
    section: Path, key: str, model: dict, repo_url: str, changes: Changes, prior: dict | None = None
) -> dict:
    """Write the group's history.json from the archived runs; prior is an earlier history to reuse PRs from."""
    keys = keywords(model["display_name"])
    cache = {run["run_id"]: run for run in ((prior or read(section, key) or {}).get("runs") or [])}
    runs = build(
        collect(section, key, repo_url),
        keys,
        quants(key.split("/")[0], model["display_name"]),
        changes,
        cache,
    )
    history = {"schema": SCHEMA, "group": key, "keywords": keys, "runs": runs}
    if runs:
        write_json(history_path(section, key), history)
    return history


def find(history: dict | None, run_id: str | None) -> dict | None:
    return next((run for run in (history or {}).get("runs", []) if run["run_id"] == str(run_id)), None)


def window(runs: list[dict], days: int = WINDOW_DAYS) -> list[dict]:
    """The runs of the last days, ending at the latest run."""
    dated = [run for run in runs if run.get("at")]
    if not dated:
        return []
    end = parse(dated[-1]["at"])
    return [run for run in dated if parse(run["at"]) > end - timedelta(days=days)]


def parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
