# SPDX-License-Identifier: MIT
"""Plan the groups the daily RL run measures, on a CPU, before a GPU is asked for (as benchmarks/e2e_perf/plan.py).

    python3 -m rl_e2e plan --commit <AKLR sha> --aiter-sha <stack.json's aiter> \\
        --latest <site-data's rl/latest.json> --out <fresh dir>

A group is a model of recipes/rl_e2e.yaml. One published under the same run key, and complete, is skipped: it takes
no GPU. Writes <out>/manifest.json, which report.py takes, and a plan.json per planned group for run_daily.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from agentx.utils import target_path
from utils.files import read_json, sha256_json, write_json
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger, summarize, write_outputs
from utils.image import pinned_image
from utils.site import group_key

REPO = Path(__file__).resolve().parent
CONFIG = REPO / "recipes" / "rl_e2e.yaml"
# of the plan, of a run's results.json and of latest.json
SCHEMA = 1
# what serves the rollouts: the framework of a group's key, model/target/framework
FRAMEWORK = "sglang"


def load_config() -> dict:
    config = yaml.safe_load(CONFIG.read_text())
    image = config["image"]
    if not pinned_image(image) or "@" not in image:
        raise ConfigError(
            f"{CONFIG}: `image` must be the Miles image pinned by digest, name[:tag]@sha256:..."
        )
    return config


def configured_groups() -> list[str]:
    """The keys of the configured groups, in page order."""
    return [group_key(name, model["target"], FRAMEWORK) for name, model in load_config()["models"].items()]


def resolve_recipe(model: dict) -> dict:
    """What a group runs, with the files it names read in. Its digest is in the run key."""
    daily = model["daily"]
    calibration = yaml.safe_load((REPO / daily["sweep"]["calibration"]).read_text())
    return {
        **model,
        "miles_args": yaml.safe_load((REPO / model["miles_args"]).read_text()),
        # the noise the sweep is judged against, not when it was written
        "sweep_calibration": {name: calibration[name] for name in ("protocol_id", "floor_pct", "points")},
        "eval_set_sha256": read_json(REPO / daily["e2e"]["eval"]["set"])["sha256"],
    }


def published(latest: Path | None) -> dict:
    """The groups latest.json holds, by key. An empty file, or one of another schema: none."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = read_json(latest)
    return data["groups"] if data.get("schema") == SCHEMA else {}


def build(args: argparse.Namespace) -> dict:
    config, previous, out = load_config(), published(args.latest), args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    groups = []
    for model_id, model in config["models"].items():
        recipe = resolve_recipe(model)
        # everything the measurement depends on: a change in any part measures the group again
        measured = {
            "aklr_sha": args.commit,
            "image": config["image"],
            "aiter_sha": args.aiter_sha,
            "recipe_sha": sha256_json(recipe),
        }
        run_key = sha256_json(measured)
        key = group_key(model_id, model["target"], FRAMEWORK)
        group = {
            "key": key,
            "model": model_id,
            "name": model["name"],
            "target": model["target"],
            "run_key": run_key,
        }
        before = previous.get(key) or {}
        same = before.get("run_key") == run_key
        if same and before.get("complete") and not args.force:
            groups.append({**group, "status": "skipped"})
            continue
        why = "the run key changed"
        if args.force:
            why = "forced"
        elif not before:
            why = "no published result"
        elif same:
            why = "the published result is not complete"
        path = target_path(model_id, model["target"], FRAMEWORK) / "plan.json"
        write_json(out / path, {"schema": SCHEMA, **group, **measured, "recipe": recipe})
        groups.append({**group, "status": "planned", "why": why, "plan": path.as_posix()})
    manifest = {"schema": SCHEMA, "run_id": os.environ.get("GITHUB_RUN_ID", "local"), "groups": groups}
    write_json(out / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--commit", required=True, help="the AKLR commit to measure")
    parser.add_argument("--aiter-sha", required=True, help="the AITER commit the engines run")
    parser.add_argument("--latest", type=Path, help="the published latest.json; missing means none published")
    parser.add_argument("--force", action="store_true", help="measure every group, skipping none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manual-actor", help="who started a manual run: one of the allowlist's reviewers")
    parser.add_argument("--manual-ref", help="the ref a manual run was started from: refs/heads/main")
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST_FILE)
    args = parser.parse_args(argv)
    try:
        check_manual_trigger(args, "RL end-to-end")
        manifest = build(args)
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for group in manifest["groups"]:
        summarize(
            f"RL run, {group['key']}: {group['status']}" + (f" ({group['why']})" if "why" in group else "")
        )
    planned = [group for group in manifest["groups"] if group["status"] == "planned"]
    write_outputs(
        [{name: group[name] for name in ("model", "target", "plan")} for group in planned], not planned
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
