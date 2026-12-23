#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plan the groups an RL run measures: skip a group whose run key and complete result are already published.
The same shape as benchmarks/e2e_perf/plan.py.

    python3 -m rl_e2e plan --track track_b --commit <AKLR sha> --gpu-runner aklr-safe --aiter-mode stack \\
        --aiter-sha <stack.json's aiter> --latest <site-data's rl/rl_e2e/latest.json> --out <fresh dir>

A group is a model of recipes/rl_e2e.yaml on its target, for one track: `track_b` (the daily job: the sweep, then
the 25-step pair with its eval after the last step) or `convergence` (the L4 long run). Its run key is a digest of
everything its measurement depends on (the recipe's part holds the steps, the checks asked for and the digest of
the eval set a run is scored on):

    run_key = sha256(aklr_sha, gpu_runner, miles_image_digest, aiter_mode, aiter_sha, recipe_sha,
                     model_weights_rev, dataset_sha, seed)

The long run is on demand (`convergence.trigger: on_demand` in the recipe): before a release, before a change of
precision or of the MoE core, by hand. A schedule that plans it (--trigger schedule) gets the group back as
`on-demand` and nothing is measured; a call by hand (--trigger manual, the default) plans it.

A scheduled run plans first, on a CPU. A group whose published entry in latest.json has this run
key and is complete is `skipped`: nothing it depends on changed since it was measured, and it takes no GPU. A
change in any part measures it again; --force measures every group. Where the AKLR-on arm's measurements come
from is part of the commit: the schemas committed on it, which on main are those the bot wrote back. A re-test of a fix that is not merged (run_track_b.py --measured-dir with an `aklr validate`
run's validation-report/schemas, AKLR's native AKLR_MEASURED_DIR) is never planned here and never published.

It writes <out>/manifest.json (every group with its status: planned, skipped, disabled, on-demand, resolve-failed) and a
plan.json for each planned group (<out>/<model>/<target>/<track>/plan.json), which rl_e2e/run_track_b.py takes
(--plan) and rl_e2e/report.py publishes the run key of. With GITHUB_OUTPUT set it also writes `skipped` and
`matrix` there. Exit 0 when the plan was made (also when everything is skipped), 1 when it could not be.

The Miles image is the config's `image`, pinned by digest (--image-digest states another copy's, for a run outside
CI). A manual run is an allowlisted reviewer's, from main (--manual-actor, --manual-ref, --allowlist: as the other
benchmarks' plans). A long run asked for at another length or on another fixed eval than the recipe's (--steps,
--eval-set) gets the recipe so changed as <out>/rl_e2e.yaml, which the run and its verdict then take as --config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from utils.files import sha256_json, utc_now
from utils.gh import ALLOWLIST_FILE, ConfigError, check_manual_trigger
from utils.image import pinned_image

# benchmarks/rl_e2e: recipes/, gates/, runners/, profilers/ and site/ are under it
REPO = Path(__file__).resolve().parent
SCHEMA = "rl_e2e/plan/1"
LATEST_SCHEMA = "rl_e2e/latest/1"
TRACKS = ("track_b", "convergence")
GPU_RUNNERS = ("aklr-safe", "aklr-gpu")
RUN_KEY_PARTS = ("aklr_sha", "gpu_runner", "miles_image_digest", "aiter_mode", "aiter_sha", "recipe_sha",
                 "model_weights_rev", "dataset_sha", "seed")  # fmt: skip


NAME = "RL end-to-end"


def run_key(*, aklr_sha: str, gpu_runner: str, miles_image_digest: str, aiter_mode: str, aiter_sha: str,
            recipe_sha: str, model_weights_rev: str, dataset_sha: str, seed: int) -> str:  # fmt: skip
    """Everything a group's measurement depends on; a change in any part measures the group again."""
    parts = {
        "aklr_sha": aklr_sha,
        # the backends serve differently (SaFE's pod turns SGLang's CPU affinity off)
        "gpu_runner": gpu_runner,
        "miles_image_digest": miles_image_digest,
        "aiter_mode": aiter_mode,
        "aiter_sha": aiter_sha,
        "recipe_sha": recipe_sha,
        "model_weights_rev": model_weights_rev,
        "dataset_sha": dataset_sha,
        "seed": seed,
    }
    missing = sorted(name for name, value in parts.items() if value in (None, ""))
    if missing:
        raise ConfigError(f"the run key needs {missing}: a part left out would make two different runs one")
    return sha256_json(parts)


def group_key(model: str, target: str, track: str) -> str:
    return f"{model}/{target}/{track}"


def load_config(path: Path) -> dict:
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    if (
        not isinstance(config, dict)
        or config.get("schema") != "rl_e2e/1"
        or not isinstance(config.get("models"), dict)
    ):
        raise ConfigError(f"{path}: not an rl_e2e/1 config with models")
    return config


def miles_image(config: dict) -> str:
    """The Miles image every group runs in, as the config pins it: name[:tag]@sha256:<digest>. Its digest is a
    part of the run key. It is pinned in the config and not in stack.json: a change to stack.json re-measures
    every kernel on main, and no kernel is measured in this image."""
    image = config.get("image")
    if not pinned_image(image) or "@" not in image:
        raise ConfigError(
            "the config's `image` must be the Miles image pinned by digest, name[:tag]@sha256:..."
        )
    return image


def long_run_config(config: dict, *, steps: int | None, eval_set: str | None, repo: Path = REPO) -> dict:
    """The config of a long run asked for at another length or on another fixed eval than the recipe's (a manual
    run's `steps` and `eval_set`): every enabled model's `convergence` section with that length and that manifest.
    The plan, the run and its verdict all read this one config, so the run key, the run and the golden baselines'
    band (which is of a step count and an eval set) say the same."""
    if steps is not None and steps <= 0:
        raise ConfigError(f"--steps {steps}: a long run has at least one step")
    sets = None
    if eval_set is not None:
        sets = f"recipes/eval_sets/{eval_set}.json"
        if not eval_set.replace("_", "").isalnum() or not (repo / sets).is_file():
            known = sorted(path.stem for path in (repo / "recipes" / "eval_sets").glob("*.json"))
            raise ConfigError(f"--eval-set {eval_set!r} is not a manifest of recipes/eval_sets ({known})")
    models = {}
    for model_id, model in config["models"].items():
        long_run = model.get("convergence")
        if model.get("enabled") and isinstance(long_run, dict):
            long_run = {**long_run, **({} if steps is None else {"steps": steps})}
            if sets is not None:
                long_run["eval"] = {**long_run["eval"], "sets": sets}
            model = {**model, "convergence": long_run}
        models[model_id] = model
    return {**config, "models": models}


# the commit part of an AKLR-off long run's key: such a run loads no AKLR, whatever the commit
AKLR_OFF = "aklr-off"


def resolve_recipe(model: dict, track: str, repo: Path = REPO, arm: str | None = None) -> dict:
    """What a group runs, with the files it names read in: the Miles recipe, and for the daily track the sweep's
    calibration, for the long run the fixed eval's manifest digest. Its digest is the run key's recipe_sha."""
    import yaml

    if track not in model:
        raise ConfigError(f"the model has no `{track}` section")
    if not model.get("recipe"):
        raise ConfigError("the model names no Miles recipe")
    recipe = {
        "name": model["name"],
        "miles_model_key": model.get("miles_model_key"),
        "target": model["target"],
        "topology": model["topology"],
        "max_response_len": model.get("max_response_len"),
        "miles_recipe": yaml.safe_load((repo / model["recipe"]).read_text()),
        # what the run does. The long run's verdict settings (red lines, delta_biz, the target score, how many
        # baselines a band needs) judge a run and do not change it: editing one measures nothing again
        track: model[track] if track == "track_b" else {k: model[track].get(k) for k in ("steps", "eval")},
        "data_order": model.get("data_order"),
    }
    if track == "convergence":
        # a golden baseline (AKLR off) and a candidate (AKLR on) of one seed are two measurements, with two keys
        recipe["arm"] = arm or "off"
    if track == "track_b":
        calibration = yaml.safe_load((repo / model["track_b"]["sweep"]["calibration"]).read_text())
        # the noise the sweep is judged against: the protocol and each point's sigma, not when it was written
        recipe["sweep_calibration"] = {"protocol_id": calibration["protocol_id"], "floor_pct": calibration["floor_pct"],
                                       "sigma_pair_pct": {name: point.get("sigma_pair_pct")
                                                          for name, point in calibration["points"].items()}}  # fmt: skip
        # the problems the pair is scored on after its last step: the manifest's digest, not its path
        scored = (model["track_b"].get("e2e") or {}).get("eval") or {}
        if scored.get("enabled"):
            recipe["eval_sets_sha256"] = json.loads((repo / scored["sets"]).read_text())["sha256"]
    else:
        manifest = json.loads((repo / model["convergence"]["eval"]["sets"]).read_text())
        recipe["eval_sets_sha256"] = manifest["sha256"]
    return recipe


def published(latest: Path | None) -> dict:
    """The groups latest.json holds, by model/target/track key."""
    if latest is None or not latest.is_file() or not latest.read_text().strip():
        return {}
    data = json.loads(latest.read_text())
    return data.get("groups", {}) if isinstance(data, dict) and data.get("schema") == LATEST_SCHEMA else {}


def unchanged(entry: dict | None, key: str) -> bool:
    return isinstance(entry, dict) and entry.get("run_key") == key and entry.get("complete") is True


def selected(config: dict, models: str) -> list[tuple[str, dict]]:
    names = list(config["models"]) if models == "all" else [m for m in models.split(",") if m]
    unknown = sorted(set(names) - set(config["models"]))
    if unknown:
        raise ConfigError(f"models {unknown} are not in the config ({sorted(config['models'])})")
    return [(name, config["models"][name]) for name in names]


def build(args: argparse.Namespace) -> dict:
    import yaml

    config = load_config(args.config)
    derived = args.steps is not None or args.eval_set is not None
    if derived:
        if args.track != "convergence":
            raise ConfigError("--steps and --eval-set are a long run's (--track convergence)")
        config = long_run_config(config, steps=args.steps, eval_set=args.eval_set, repo=args.repo)
    groups = selected(config, args.models)
    if not groups:
        raise ConfigError("no group selected")
    out = args.out.resolve()
    if (out / "manifest.json").exists():
        raise ConfigError(f"plan already exists in {out}; choose a fresh output directory")
    if derived:
        # what the run and its verdict are given as --config in the recipe's place
        out.mkdir(parents=True, exist_ok=True)
        (out / "rl_e2e.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    previous = published(args.latest)
    # the digest the caller states (a run outside CI, of another copy of the image), else the config's pin
    image = None if args.image_digest else miles_image(config)
    digest = args.image_digest or image.rsplit("@", 1)[1]
    manifest = {"schema": SCHEMA, "run_id": str(args.run_id), "created_at": utc_now(), "track": args.track,
                "aklr_sha": args.commit, "gpu_runner": args.gpu_runner, "schemas": config.get("schemas", "committed"),
                "config": "rl_e2e.yaml" if derived else None, "groups": []}  # fmt: skip
    arm = args.arm if args.track == "convergence" else None
    for model_id, model in groups:
        key = group_key(
            model_id, model.get("target", "?"), args.track if arm is None else f"{args.track}/{arm}"
        )
        item = {"key": key, "model": model_id, "target": model.get("target"), "track": args.track, "arm": arm, "status": "planned",
                "run_key": None, "error": None}  # fmt: skip
        if not model.get("enabled"):
            item["status"] = "disabled"
            manifest["groups"].append(item)
            continue
        if (
            args.track == "convergence"
            and args.trigger == "schedule"
            and (model.get("convergence") or {}).get("trigger") == "on_demand"
        ):
            # the long run is not a schedule's to start: it is planned by hand, before a release
            item["status"] = "on-demand"
            manifest["groups"].append(item)
            continue
        try:
            recipe = resolve_recipe(model, args.track, args.repo, arm)
            parts = {
                "aklr_sha": AKLR_OFF if arm == "off" else args.commit,
                "gpu_runner": args.gpu_runner,
                "miles_image_digest": digest,
                "aiter_mode": args.aiter_mode,
                "aiter_sha": args.aiter_sha,
                "recipe_sha": sha256_json(recipe),
                "model_weights_rev": (model.get("weights") or {}).get("revision"),
                "dataset_sha": (model.get("dataset") or {}).get("sha256"),
                "seed": args.seed if args.seed is not None else model.get("seed"),
            }
            item["run_key"] = run_key(**parts)
            if not args.force and unchanged(previous.get(key), item["run_key"]):
                item["status"] = "skipped"
                item["published"] = {k: previous[key].get(k) for k in ("run_id", "published_at", "verdict")}
            else:
                plan = {"schema": SCHEMA, "key": key, "model_id": model_id, "model": model["name"],
                        "target": model["target"], "track": args.track, "arm": arm, "run_id": str(args.run_id),
                        "run_key": item["run_key"], "run_key_parts": parts, "recipe": recipe,
                        "schemas": config.get("schemas", "committed"), "created_at": manifest["created_at"],
                        "image": {"run": image, "digest": digest},
                        "why": "forced" if args.force and unchanged(previous.get(key), item["run_key"]) else
                               "no published result" if key not in previous else
                               "the published result is not complete" if previous[key].get("run_key") == item["run_key"]
                               else "the run key changed"}  # fmt: skip
                if key in previous and previous[key].get("run_key_parts"):
                    before = previous[key]["run_key_parts"]
                    plan["changed_parts"] = sorted(
                        name for name in RUN_KEY_PARTS if before.get(name) != parts[name]
                    )
                path = out / key / "plan.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
                item["plan"] = str(path.relative_to(out))
                item["why"] = plan["why"]
                if "changed_parts" in plan:
                    item["changed_parts"] = plan["changed_parts"]
        except Exception as error:  # one group that does not resolve does not take the others with it
            item.update(status="resolve-failed", error=f"{type(error).__name__}: {error}"[:1000])
            print(f"ERROR [{key}]: {item['error']}", file=sys.stderr)
        manifest["groups"].append(item)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def write_outputs(manifest: dict) -> None:
    """What a workflow reads: whether there is anything to measure, and the matrix of the groups that are planned."""
    planned = [{"model": g["model"], "target": g["target"], "track": g["track"], "arm": g.get("arm"), "plan": g["plan"]}
               for g in manifest["groups"] if g["status"] == "planned"]  # fmt: skip
    lines = [
        f"skipped={'false' if planned else 'true'}",
        f"matrix={json.dumps(planned, separators=(',', ':'))}",
    ]
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write("\n".join(lines) + "\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        rows = ["## RL scheduled run: plan", "", "| Group | Status |", "| --- | --- |"]
        rows += [
            f"| {g['key']} | {'no change, skipped' if g['status'] == 'skipped' else g['status']} |"
            for g in manifest["groups"]
        ]
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(
                "\n".join(rows) + ("\n\nNo change in any group; skipped.\n" if not planned else "\n")
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=REPO / "recipes" / "rl_e2e.yaml")
    parser.add_argument(
        "--repo", type=Path, default=REPO, help="where the config's relative paths are read from"
    )
    parser.add_argument("--track", choices=TRACKS, default="track_b")
    parser.add_argument("--models", default="all", help="model ids, comma-separated, or all")
    parser.add_argument("--commit", required=True, help="the AKLR commit to measure")
    parser.add_argument(
        "--gpu-runner", choices=GPU_RUNNERS, default="aklr-safe", help="the GPU backend that measures"
    )
    parser.add_argument(
        "--image-digest",
        help="the Miles image's digest (not its tag: a tag moves); default: the one the config's `image` is pinned by",
    )
    parser.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
    parser.add_argument("--aiter-sha", required=True, help="the AITER commit the engines run")
    parser.add_argument("--seed", type=int, help="default: the model's")
    parser.add_argument(
        "--steps", type=int, help="--track convergence: the long run's length, where it is not the recipe's"
    )
    parser.add_argument(
        "--eval-set",
        help="--track convergence: the fixed eval's manifest (a name of recipes/eval_sets), where it is not the "
        "recipe's. With either, <out>/rl_e2e.yaml is the config the run and its verdict take",
    )
    parser.add_argument("--arm", choices=("off", "on"), default="off",
                        help="--track convergence: off, a golden baseline (its key does not hold the AKLR commit: it "
                        "loads none), or on, a candidate")  # fmt: skip
    parser.add_argument("--trigger", choices=("manual", "schedule"), default="manual",
                        help="what starts this plan: a schedule plans no group whose recipe says `trigger: on_demand` "
                        "(the long run); a call by hand plans it")  # fmt: skip
    parser.add_argument("--latest", type=Path, help="the published latest.json; missing means none published")
    parser.add_argument("--force", action="store_true", help="measure every selected group, skipping none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    parser.add_argument("--manual-actor", help="who started a manual run: one of the allowlist's reviewers")
    parser.add_argument("--manual-ref", help="the ref a manual run was started from: refs/heads/main")
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST_FILE)
    args = parser.parse_args(argv)
    try:
        check_manual_trigger(args, NAME)
        manifest = build(args)
    except (ConfigError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    write_outputs(manifest)
    print(json.dumps({"plan": str(args.out / "manifest.json"), "track": args.track,
                      "groups": {g["key"]: g["status"] for g in manifest["groups"]},
                      "skipped": not any(g["status"] == "planned" for g in manifest["groups"])}))  # fmt: skip
    return 1 if any(g["status"] == "resolve-failed" for g in manifest["groups"]) else 0


if __name__ == "__main__":
    sys.exit(main())
