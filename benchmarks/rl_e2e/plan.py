#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plan the groups the daily RL run measures, on a CPU, before a GPU is asked for (as benchmarks/e2e_perf/plan.py).

    python3 -m rl_e2e plan --commit <AKLR sha> --aiter-mode stack --aiter-sha <stack.json's aiter> \\
        --latest <site-data's rl/latest.json> --out <fresh dir>

A group is a model of recipes/rl_e2e.yaml. One published under the same run key, and complete, is skipped: it takes
no GPU. Writes <out>/manifest.json, which report.py takes, and a plan.json per planned group for run_daily.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from agentx.utils import target_path
from utils.files import read_json, sha256_json, utc_now, write_json
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger
from utils.image import pinned_image
from utils.site import group_key

REPO = Path(__file__).resolve().parent
CONFIG = REPO / "recipes" / "rl_e2e.yaml"
# Of the plan, of a run's results.json and of latest.json.
SCHEMA = 1
# What serves the rollouts: the framework of a group's key, model/target/framework.
FRAMEWORK = "sglang"


def run_key(*, aklr_sha: str, gpu_runner: str, miles_image_digest: str, aiter_mode: str, aiter_sha: str,
            recipe_sha: str, model_weights_rev: str, dataset_sha: str, seed: int) -> str:  # fmt: skip
    """Everything a group's measurement depends on; a change in any part measures the group again."""
    parts = dict(locals())
    missing = sorted(name for name, value in parts.items() if value in (None, ""))
    if missing:
        raise ConfigError(f"the run key needs {missing}: a part left out would make two different runs one")
    return sha256_json(parts)


def load_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or config.get("schema") != "rl_e2e/1":
        raise ConfigError(f"{path}: not an rl_e2e/1 config")
    return config


def configured_groups() -> list[str]:
    """The keys of the configured groups, in page order."""
    return [
        group_key(name, model["target"], FRAMEWORK) for name, model in load_config(CONFIG)["models"].items()
    ]


def miles_image(config: dict) -> str:
    image = config.get("image")
    if not pinned_image(image) or "@" not in image:
        raise ConfigError(
            "the config's `image` must be the Miles image pinned by digest, name[:tag]@sha256:..."
        )
    return image


def resolve_recipe(model: dict) -> dict:
    """What a group runs, with the files it names read in. Its digest is the run key's recipe_sha."""
    daily = model["daily"]
    calibration = yaml.safe_load((REPO / daily["sweep"]["calibration"]).read_text())
    return {
        **{name: model[name] for name in ("name", "miles_model_key", "target", "topology", "max_response_len",
                                          "rollout_seed")},
        "miles_recipe": yaml.safe_load((REPO / model["recipe"]).read_text()),
        "daily": daily,
        # the noise the sweep is judged against, not when it was written
        "sweep_calibration": {"protocol_id": calibration["protocol_id"], "floor_pct": calibration["floor_pct"],
                              "sigma_pair_pct": {name: point.get("sigma_pair_pct")
                                                 for name, point in calibration["points"].items()}},
        "eval_sets_sha256": read_json(REPO / daily["e2e"]["eval"]["sets"])["sha256"],
    }  # fmt: skip


def published(latest: Path | None) -> dict:
    """The groups latest.json holds, by key. An empty file, or one of another schema: none."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = read_json(latest)
    return data["groups"] if data.get("schema") == SCHEMA else {}


def build(args: argparse.Namespace) -> dict:
    config = load_config(CONFIG)
    image = miles_image(config)
    digest = image.rsplit("@", 1)[1]
    previous = published(args.latest)
    out = args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    head = {"schema": SCHEMA, "run_id": os.environ.get("GITHUB_RUN_ID", "local"), "created_at": utc_now()}
    groups = []
    for model_id, model in config["models"].items():
        recipe = resolve_recipe(model)
        parts = {
            "aklr_sha": args.commit,
            "gpu_runner": args.gpu_runner,
            "miles_image_digest": digest,
            "aiter_mode": args.aiter_mode,
            "aiter_sha": args.aiter_sha,
            "recipe_sha": sha256_json(recipe),
            "model_weights_rev": model["weights"]["revision"],
            "dataset_sha": model["dataset"]["sha256"],
            "seed": model["seed"],
        }
        key = group_key(model_id, model["target"], FRAMEWORK)
        group = {"key": key, "model": model_id, "name": model["name"], "target": model["target"], "run_key": run_key(**parts)}  # fmt: skip
        before = previous.get(key) or {}
        same = before.get("run_key") == group["run_key"]
        if same and before.get("complete") is True and not args.force:
            groups.append({**group, "status": "skipped"})
            continue
        why = ("forced" if args.force else "no published result" if not before else
               "the published result is not complete" if same else "the run key changed")  # fmt: skip
        plan = {**head, "key": key, "model_id": model_id, "target": model["target"], "run_key": group["run_key"],
                "run_key_parts": parts, "recipe": recipe, "image": {"run": image, "digest": digest}}  # fmt: skip
        path = target_path(model_id, model["target"], FRAMEWORK) / "plan.json"
        write_json(out / path, plan)
        groups.append({**group, "status": "planned", "why": why, "plan": path.as_posix()})
    manifest = {**head, "aklr_sha": args.commit, "groups": groups}
    write_json(out / "manifest.json", manifest)
    return manifest


def write_outputs(manifest: dict) -> None:
    """What a workflow reads: whether there is anything to measure, and the matrix of the groups that are planned."""
    planned = [{k: g[k] for k in ("model", "target", "plan")} for g in manifest["groups"] if g["status"] == "planned"]  # fmt: skip
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write(f"skipped={'false' if planned else 'true'}\n")
            output.write(f"matrix={json.dumps(planned, separators=(',', ':'))}\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write("## RL run: plan\n\n| Group | Status |\n| --- | --- |\n")
            summary.writelines(
                f"| {g['key']} | {'no change, skipped' if g['status'] == 'skipped' else 'planned: ' + g['why']} |\n"
                for g in manifest["groups"]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--commit", required=True, help="the AKLR commit to measure")
    parser.add_argument("--gpu-runner", default="aklr-safe", help="the GPU backend that measures")
    parser.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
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
    write_outputs(manifest)
    print(json.dumps({"groups": {g["key"]: g["status"] for g in manifest["groups"]}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
