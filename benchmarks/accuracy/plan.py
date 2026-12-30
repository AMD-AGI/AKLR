# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan the groups to evaluate, and for each whether its reference must be (re)built first.

A group's reference (AKLR off, each suite repeated) holds while its reference key, everything but the AKLR
commit, matches the published one. The daily phase (AKLR on, once) runs unless its run key and a complete
result are already published and the reference holds.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from utils import image as ci_image
from utils.files import read_json, sha256_json, utc_now, write_json
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger, summarize, write_outputs
from utils.pr_scope import apply_pr_scope
from utils.targets import runner, selected_targets, target

from accuracy.model_config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    group_key,
    group_path,
    groups,
    load_config,
    load_recipe,
    max_model_len,
    recipe_path,
)
from accuracy.utils import SCHEMA

NAME = "AKLR accuracy"
COMMAND = "/accuracy"
MODES = ("auto", "daily", "reference")


def reference_key(
    gpu_runner: str, image: str, recipe: dict, group: dict, config: dict, aiter: str | None = None
) -> str:
    """Everything a reference depends on; AKLR is off there, so not the AKLR commit. aiter is the AITER commit
    a recipe on stack.json's AITER serves on, None on the image's own (the image pins it)."""
    return sha256_json(
        {
            "gpu_runner": gpu_runner,
            "image": image,
            "aiter": aiter,
            "recipe_sha256": sha256_json(recipe),
            "weights": group["weights"],
            "concurrency": group["concurrency"],
            "suites": config["suites"],
            "client": config["client"],
            "reference": config["reference"],
        }
    )


def run_key(aklr_sha: str, reference: str) -> str:
    return sha256_json({"aklr_sha": aklr_sha, "reference_key": reference})


def published(latest: Path | None) -> dict:
    """The groups site-data's accuracy/latest.json holds, by model/target/framework key."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = read_json(latest)
    return data.get("groups", {}) if isinstance(data, dict) and data.get("schema") == SCHEMA else {}


def valid_reference(entry: dict | None, key: str) -> dict | None:
    reference = (entry or {}).get("reference") if isinstance(entry, dict) else None
    if isinstance(reference, dict) and reference.get("key") == key and reference.get("complete") is True:
        return reference
    return None


def phases(mode: str, reference: dict | None, repeats: int) -> list[dict]:
    daily = {"name": "daily", "mode": "enabled", "repeats": 1}
    if mode == "reference" or (mode == "auto" and reference is None):
        return [{"name": "reference", "mode": "disabled", "repeats": repeats}, daily]
    return [daily]


def build(args: argparse.Namespace) -> dict:
    config = load_config(args.config)
    selected = groups(config, args.models, args.frameworks, args.targets)
    if not selected:
        raise ConfigError(f"no group selected on {', '.join(sorted(selected_targets(args.targets)))}")
    out = args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    previous = published(args.latest)
    manifest = {
        "schema": SCHEMA,
        "run_id": str(args.run_id),
        "created_at": utc_now(),
        "mode": args.mode,
        "groups": [],
    }
    for group in selected:
        ids = (group["model"]["id"], group["target"]["id"], group["framework"]["id"])
        key = group_key(*ids)
        item = {
            "model": group["model"],
            "target": group["target"],
            "framework": group["framework"],
            "status": "planned",
            "run_key": None,
            "reference_key": None,
            "phases": [],
            "error": None,
        }
        try:
            recipe = load_recipe(group)
            image = ci_image.run_image(group["framework"]["id"], target(group["target"]["id"])["arch"])
            item.update(runner=runner(group["target"]["id"]), image=image)
            aiter = ci_image.stack_aiter() if recipe.get("aiter", "image") == "stack" else None
            item["reference_key"] = reference_key(item["runner"], image, recipe, group, config, aiter)
            item["run_key"] = run_key(args.commit, item["reference_key"])
            item["gpus"] = recipe["gpus"]
            reference = valid_reference(previous.get(key), item["reference_key"])
            item["phases"] = phases(args.mode, reference, config["reference"]["repeats"])
            entry = previous.get(key) or {}
            if (
                not args.force
                and len(item["phases"]) == 1
                and entry.get("run_key") == item["run_key"]
                and entry.get("complete") is True
            ):
                item["status"] = "skipped"
            else:
                write_json(
                    out / group_path(*ids) / "plan.json",
                    {
                        "schema": SCHEMA,
                        **group,
                        "image": {"run": image},
                        "recipe": recipe,
                        "recipe_sha256": sha256_json(recipe),
                        "recipe_path": recipe_path(group).relative_to(REPO_ROOT).as_posix(),
                        "max_model_len": max_model_len(recipe, group["framework"]["id"]),
                        "client": config["client"],
                        "suites": config["suites"],
                        "reference_config": config["reference"],
                        "aklr_sha": args.commit,
                        "run_key": item["run_key"],
                        "reference_key": item["reference_key"],
                        "mode": args.mode,
                        "phases": item["phases"],
                        "reference": reference,
                    },
                )
        except Exception as error:
            item.update(status="resolve-failed", error=f"{type(error).__name__}: {error}"[:1000])
            print(f"ERROR [{key}]: {item['error']}", file=sys.stderr)
        manifest["groups"].append(item)
    write_json(out / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m accuracy plan", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", default="all", help="model ids, comma-separated, or all")
    parser.add_argument("--frameworks", default="all", help="sglang, vllm, comma-separated, or all")
    parser.add_argument("--targets", default="all", help="targets of targets.yaml, comma-separated, or all")
    parser.add_argument("--commit", required=True, help="the AKLR commit to evaluate")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="auto",
        help="auto builds a reference only where none holds; reference rebuilds it; daily never builds one",
    )
    parser.add_argument(
        "--latest", type=Path, help="site-data accuracy/latest.json; missing means none published"
    )
    parser.add_argument("--force", action="store_true", help="evaluate every selected group, skipping none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    parser.add_argument(
        "--pr-comments",
        type=Path,
        help=f"JSON list of PR comments ({{user, body, url}}, oldest first); the latest allowlisted reviewer's "
        f"`{COMMAND} <model ids or all>` selects the models, and without one the plan fails",
    )
    parser.add_argument(
        "--pr-labels",
        type=Path,
        help="JSON list of the PR's label names (with --pr-comments); its machine labels, ci:<target>, choose the "
        "targets, and without one the run is skipped",
    )
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST_FILE)
    parser.add_argument("--manual-actor", help="GitHub login that started a manual run")
    parser.add_argument("--manual-ref", help="Git ref of a manual run (with --manual-actor)")
    args = parser.parse_args(argv)
    if (args.manual_actor is None) != (args.manual_ref is None):
        parser.error("--manual-actor and --manual-ref go together")
    try:
        check_manual_trigger(args, NAME)
        if args.pr_comments is not None:
            note, skip = apply_pr_scope(args, COMMAND, "accuracy", list(load_config(args.config)["models"]))
            summarize(note)
            if skip:
                write_outputs([], skipped=True)
                return 0
        manifest = build(args)
    except (ConfigError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    evaluated = [item for item in manifest["groups"] if item["status"] != "skipped"]
    ready = [
        {
            "model": item["model"]["id"],
            "target": item["target"]["id"],
            "framework": item["framework"]["id"],
            "runner": item["runner"],
            "image": item["image"],
            "job_index": index,
        }
        for index, item in enumerate(manifest["groups"])
        if item["status"] == "planned"
    ]
    write_outputs(ready, skipped=not evaluated)
    lines = [f"## {NAME}: plan ({args.mode})", "", "| Group | Status | Phases |", "| --- | --- | --- |"]
    for item in manifest["groups"]:
        key = group_key(item["model"]["id"], item["target"]["id"], item["framework"]["id"])
        status = "no change, skipped" if item["status"] == "skipped" else item["status"]
        steps = " → ".join(f"{p['name']} ×{p['repeats']} (AKLR {p['mode']})" for p in item["phases"]) or "—"
        lines.append(f"| {key} | {status} | {steps} |")
    if not evaluated:
        lines += ["", "No change in any group; skipped."]
    summarize("\n".join(lines) + "\n")
    return 0
