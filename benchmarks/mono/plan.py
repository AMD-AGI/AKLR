# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan the groups to measure: each side's serving plan from the group's recipe (mono.serving_config), and the
group's run key. A group whose run key and complete result are already published is skipped."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from utils import image as ci_image
from utils.files import read_json, sha256_json, utc_now, write_json
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger, summarize, write_outputs
from utils.pr_scope import apply_pr_scope
from utils.site import group_key

from mono import serving_config as sc
from mono.config import (
    DEFAULT_CONFIG,
    SCHEMA,
    group_path,
    groups,
    load_config,
    side_recipes,
)
from mono.model_config import select_models

NAME = "Mono kernel"
COMMAND = "/mono"


def run_key(aklr_sha: str, serving: dict[str, dict]) -> str:
    """Everything a group's measurement depends on: the AKLR commit and each side's serving plan (its image,
    weights, recipe, client and trace); a change in any part measures the group again."""
    return sha256_json(
        {"aklr_sha": aklr_sha, "sides": {side: sc.spec_sha256(spec) for side, spec in serving.items()}}
    )


def published(latest: Path | None) -> dict:
    """The groups site-data's mono/latest.json holds, by model/target/framework key."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = read_json(latest)
    return data.get("groups", {}) if isinstance(data, dict) and data.get("schema") == SCHEMA else {}


def unchanged(entry: dict | None, key: str) -> bool:
    return isinstance(entry, dict) and entry.get("run_key") == key and entry.get("complete") is True


def build(args: argparse.Namespace) -> dict:
    config = load_config(args.config)
    selected = groups(config, args.models, args.frameworks, args.targets)
    out = args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    previous = published(args.latest)
    manifest = {"schema": SCHEMA, "run_id": str(args.run_id), "created_at": utc_now(), "groups": []}
    images: dict[tuple[str, str], str] = {}
    for group in selected:
        ids = (group["model"]["id"], group["target"]["id"], group["framework"]["id"])
        key = group_key(*ids)
        item = {
            "model": group["model"],
            "target": group["target"],
            "framework": group["framework"],
            "sides": [],
            "status": "planned",
            "run_key": None,
            "error": None,
        }
        try:
            framework = group["framework"]["id"]
            arch = group["hardware"]["gpu_arch"]
            if (framework, arch) not in images:
                images[framework, arch] = ci_image.run_image(framework, arch)
            image = images[framework, arch]
            item.update(runner=group["target"]["runner_label"], image=image)
            path = sc.recipe_path(args.config, group)
            if not path.is_file():
                raise ConfigError(f"missing recipe {path}")
            recipes = side_recipes(read_json(path), path, config["duration_s"])
            item["sides"] = list(recipes)
            serving = {side: sc.build_run(recipe, group, image) for side, recipe in recipes.items()}
            gpus = {spec["points"][0]["gpus"] for spec in serving.values()}
            if len(gpus) != 1:
                raise ConfigError(
                    f"the sides serve on different GPU counts {sorted(gpus)}; tok/s/GPU would not compare"
                )
            item["run_key"] = run_key(args.commit, serving)
            item["gpus"] = gpus.pop()
            if not args.force and unchanged(previous.get(key), item["run_key"]):
                item["status"] = "skipped"
            else:
                write_json(
                    out / group_path(*ids) / "plan.json",
                    {
                        "schema": SCHEMA,
                        **group,
                        "sides": item["sides"],
                        "image": {"run": image},
                        "duration_s": config["duration_s"],
                        "serving": serving,
                        "aklr_sha": args.commit,
                        "run_key": item["run_key"],
                    },
                )
        except Exception as error:
            item.update(status="resolve-failed", error=f"{type(error).__name__}: {error}"[:1000])
            print(f"ERROR [{key}]: {item['error']}", file=sys.stderr)
        manifest["groups"].append(item)
    write_json(out / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mono plan", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", default="all", help="model ids, comma-separated, or all")
    parser.add_argument("--frameworks", default="all", help="sglang, vllm, comma-separated, or all")
    parser.add_argument("--targets", default="all", help="targets of targets.yaml, comma-separated, or all")
    parser.add_argument("--commit", required=True, help="the AKLR commit to measure")
    parser.add_argument(
        "--latest", type=Path, help="site-data mono/latest.json; missing means none published"
    )
    parser.add_argument("--force", action="store_true", help="measure every selected group, skipping none")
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
            note, skip = apply_pr_scope(args, COMMAND, NAME, select_models(load_config(args.config)))
            summarize(note)
            if skip:
                write_outputs([], skipped=True)
                return 0
        manifest = build(args)
    except (ConfigError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    measured = [item for item in manifest["groups"] if item["status"] != "skipped"]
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
    write_outputs(ready, skipped=not measured)
    lines = [f"## {NAME}: plan", "", "| Group | Sides | Status |", "| --- | --- | --- |"]
    for item in manifest["groups"]:
        key = group_key(item["model"]["id"], item["target"]["id"], item["framework"]["id"])
        status = "no change, skipped" if item["status"] == "skipped" else item["status"]
        lines.append(f"| {key} | {', '.join(item['sides'])} | {status} |")
    if not measured:
        lines += ["", "No change in any group; skipped."]
    summarize("\n".join(lines) + "\n")
    return 0
