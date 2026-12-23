#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plan the groups an RL run measures, on a CPU, before a GPU is asked for (as benchmarks/e2e_perf/plan.py).

    python3 -m rl_e2e plan --track track_b --commit <AKLR sha> --aiter-mode stack --aiter-sha <stack.json's aiter> \\
        --latest <site-data's rl/rl_e2e/latest.json> --out <fresh dir>
    python3 -m rl_e2e plan --track convergence --arm on --seed 1234 --steps 100 --eval-set <name> ...

A group is a model of recipes/rl_e2e.yaml for one track: the daily job (track_b) or one arm of the long run
(convergence). A group published under the same run key, and complete, is skipped: it takes no GPU.

Writes <out>/manifest.json and a plan.json per planned group, which run_track_b.py and report.py take (--plan). A
long run at another length or on another eval set also gets the recipe so changed as <out>/rl_e2e.yaml: the run and
its verdict take it as --config, so that the run key, the run and its baselines' band say the same.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from utils.files import read_json, sha256_json, utc_now, write_json
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger
from utils.image import pinned_image

REPO = Path(__file__).resolve().parent
SCHEMA = "rl_e2e/plan/1"
LATEST_SCHEMA = "rl_e2e/latest/1"
TRACKS = ("track_b", "convergence")
# the commit part of an AKLR-off long run's key: such a run loads no AKLR, whatever the commit
AKLR_OFF = "aklr-off"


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


def miles_image(config: dict) -> str:
    image = config.get("image")
    if not pinned_image(image) or "@" not in image:
        raise ConfigError(
            "the config's `image` must be the Miles image pinned by digest, name[:tag]@sha256:..."
        )
    return image


def long_run_config(config: dict, steps: int | None, eval_set: str | None) -> dict:
    """The recipe with every model's long run at this length and on this eval set (None: the recipe's own)."""
    changed = {}
    if steps is not None:
        if steps <= 0:
            raise ConfigError(f"--steps {steps}: a long run has at least one step")
        changed["steps"] = steps
    known = {path.stem: path for path in (REPO / "recipes" / "eval_sets").glob("*.json")}
    if eval_set is not None and eval_set not in known:
        raise ConfigError(f"--eval-set {eval_set!r} is not a manifest of recipes/eval_sets ({sorted(known)})")
    models = {}
    for model_id, model in config["models"].items():
        long_run = {**model["convergence"], **changed}
        if eval_set is not None:
            long_run["eval"] = {**long_run["eval"], "sets": str(known[eval_set].relative_to(REPO))}
        models[model_id] = {**model, "convergence": long_run}
    return {**config, "models": models}


def resolve_recipe(model: dict, track: str, arm: str | None) -> dict:
    """What a group runs, with the files it names read in. Its digest is the run key's recipe_sha."""
    recipe = {
        **{name: model[name] for name in ("name", "miles_model_key", "target", "topology", "max_response_len",
                                          "rollout_seed")},
        "miles_recipe": yaml.safe_load((REPO / model["recipe"]).read_text()),
    }  # fmt: skip
    if track == "track_b":
        scored = model["track_b"]["e2e"]["eval"]
        calibration = yaml.safe_load((REPO / model["track_b"]["sweep"]["calibration"]).read_text())
        recipe["track_b"] = model["track_b"]
        # the noise the sweep is judged against, not when it was written
        recipe["sweep_calibration"] = {"protocol_id": calibration["protocol_id"], "floor_pct": calibration["floor_pct"],
                                       "sigma_pair_pct": {name: point.get("sigma_pair_pct")
                                                          for name, point in calibration["points"].items()}}  # fmt: skip
    else:
        scored = model["convergence"]["eval"]
        # the verdict's settings judge a run and do not change it: editing one measures nothing again
        recipe["convergence"] = {k: model["convergence"][k] for k in ("steps", "eval")}
        recipe["arm"] = arm
    recipe["eval_sets_sha256"] = read_json(REPO / scored["sets"])["sha256"]
    return recipe


def published(latest: Path | None) -> dict:
    """The groups latest.json holds, by key. An empty file, or one of another schema: none."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = read_json(latest)
    return data["groups"] if data.get("schema") == LATEST_SCHEMA else {}


def build(args: argparse.Namespace) -> dict:
    if args.track == "convergence" and args.trigger == "schedule":
        raise ConfigError("the long run is started by hand alone, not by a schedule")
    config = load_config(REPO / "recipes" / "rl_e2e.yaml")
    derived = args.steps is not None or args.eval_set is not None
    if derived:
        if args.track != "convergence":
            raise ConfigError("--steps and --eval-set are a long run's (--track convergence)")
        config = long_run_config(config, args.steps, args.eval_set)
    image = miles_image(config)
    digest = image.rsplit("@", 1)[1]
    previous = published(args.latest)
    out = args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    arm = args.arm if args.track == "convergence" else None
    head = {"schema": SCHEMA, "run_id": os.environ.get("GITHUB_RUN_ID", "local"), "created_at": utc_now(), "track": args.track}  # fmt: skip
    groups = []
    for model_id, model in config["models"].items():
        recipe = resolve_recipe(model, args.track, arm)
        parts = {
            "aklr_sha": AKLR_OFF if arm == "off" else args.commit,
            "gpu_runner": args.gpu_runner,
            "miles_image_digest": digest,
            "aiter_mode": args.aiter_mode,
            "aiter_sha": args.aiter_sha,
            "recipe_sha": sha256_json(recipe),
            "model_weights_rev": model["weights"]["revision"],
            "dataset_sha": model["dataset"]["sha256"],
            "seed": args.seed if args.seed is not None else model["seed"],
        }
        key = "/".join(filter(None, (model_id, model["target"], args.track, arm)))
        group = {"key": key, "model": model_id, "target": model["target"], "arm": arm, "run_key": run_key(**parts)}  # fmt: skip
        before = previous.get(key) or {}
        same = before.get("run_key") == group["run_key"]
        if same and before.get("complete") is True and not args.force:
            groups.append({**group, "status": "skipped"})
            continue
        why = ("forced" if args.force else "no published result" if not before else
               "the published result is not complete" if same else "the run key changed")  # fmt: skip
        plan = {**head, "key": key, "model_id": model_id, "target": model["target"], "arm": arm, "run_key": group["run_key"],
                "run_key_parts": parts, "recipe": recipe, "image": {"run": image, "digest": digest}}  # fmt: skip
        write_json(out / key / "plan.json", plan)
        groups.append({**group, "status": "planned", "why": why, "plan": f"{key}/plan.json"})
    if derived:
        out.mkdir(parents=True, exist_ok=True)
        (out / "rl_e2e.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = {
        **head,
        "aklr_sha": args.commit,
        "config": "rl_e2e.yaml" if derived else None,
        "groups": groups,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def write_outputs(manifest: dict) -> None:
    """What a workflow reads: whether there is anything to measure, and the matrix of the groups that are planned."""
    planned = [{k: g[k] for k in ("model", "target", "arm", "plan")} for g in manifest["groups"] if g["status"] == "planned"]  # fmt: skip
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
    parser.add_argument("--track", choices=TRACKS, default="track_b")
    parser.add_argument("--commit", required=True, help="the AKLR commit to measure")
    parser.add_argument("--gpu-runner", default="aklr-safe", help="the GPU backend that measures")
    parser.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
    parser.add_argument("--aiter-sha", required=True, help="the AITER commit the engines run")
    parser.add_argument("--trigger", choices=("manual", "schedule"), default="manual")
    parser.add_argument("--latest", type=Path, help="the published latest.json; missing means none published")
    parser.add_argument("--force", action="store_true", help="measure every group, skipping none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="default: the model's")
    parser.add_argument(
        "--arm", choices=("off", "on"), default="off", help="of a long run: off, a golden baseline"
    )
    parser.add_argument("--steps", type=int, help="a long run's length (default: the recipe's)")
    parser.add_argument(
        "--eval-set", help="a long run's fixed eval, a name of recipes/eval_sets (default: the recipe's)"
    )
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
    print(json.dumps({"track": args.track, "groups": {g["key"]: g["status"] for g in manifest["groups"]}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
