# SPDX-License-Identifier: MIT
"""Plan, run and report one model/target/framework group locally."""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path

from perf_utils.gh import ConfigError

from e2e_perf import plan, report, sweep
from e2e_perf.model_config import (
    PLUGIN_SWITCHES,
    REPO_ROOT,
    group_path,
    load_config,
    validate_id,
)
from e2e_perf.utils import read_json, utc_now


def resolve_group(config: dict, model: str, target: str | None, framework: str | None) -> tuple[str, str]:
    """The one target and framework this pipeline measures."""
    if model == "all" or "," in model:
        raise ConfigError("pipeline tests one model; pass --model <id>")
    validate_id(model, "model")
    models = config.get("models")
    if not isinstance(models, dict) or model not in models:
        known = ", ".join(models) if isinstance(models, dict) else ""
        raise ConfigError(f"unknown model {model!r}; choose from {known}")
    targets = models[model].get("targets")
    if not isinstance(targets, dict) or not targets:
        raise ConfigError(f"models.{model}.targets must define hardware, runner_label and frameworks")
    if target is None:
        if len(targets) != 1:
            raise ConfigError(
                f"select exactly one target for {model} with --target; targets: {', '.join(targets)}"
            )
        target = next(iter(targets))
    else:
        validate_id(target, "target")
        if target not in targets:
            raise ConfigError(f"unknown target {model}/{target}; targets: {', '.join(targets)}")
    frameworks = targets[target].get("frameworks")
    if not isinstance(frameworks, list) or not frameworks:
        raise ConfigError(f"models.{model}.targets.{target}.frameworks must list sglang or vllm")
    if framework is None:
        if len(frameworks) != 1:
            raise ConfigError(
                f"select exactly one framework for {model}/{target} with --framework; "
                f"frameworks: {', '.join(frameworks)}"
            )
        framework = frameworks[0]
    elif framework not in PLUGIN_SWITCHES:
        raise ConfigError(f"invalid framework {framework!r}; use one of {', '.join(PLUGIN_SWITCHES)}")
    elif framework not in frameworks:
        raise ConfigError(f"unknown framework {model}/{target}/{framework}; enabled: {', '.join(frameworks)}")
    return target, framework


def cleanup(root: Path, args: argparse.Namespace) -> bool:
    ok = True
    persistent = [Path(value).resolve() for value in (args.work, args.cache) if value is not None]
    for name in ("work", "cache"):
        if getattr(args, name) is not None:
            continue
        path = root / name
        if any(value == path or path in value.parents for value in persistent):
            continue
        try:
            if path.is_symlink():
                path.unlink()
            elif path.exists():
                shutil.rmtree(path)
        except OSError as error:
            ok = False
            print(f"ERROR: unable to remove temporary directory {path}: {error}", file=sys.stderr)
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m e2e_perf pipeline", description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model", required=True, help="One model id; all and model lists are not accepted")
    parser.add_argument("--target", help="One target id; optional only when the model has one target")
    parser.add_argument("--framework", help="sglang or vllm; optional only when the target has one framework")
    parser.add_argument("--commit", required=True, help="The AKLR commit to measure")
    parser.add_argument("--hub", type=Path, required=True, help="Host HF hub cache with the pinned weights")
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh run directory containing plan/, results/ and site/"
    )
    parser.add_argument(
        "--work", type=Path, help="Persistent runtime workspace; default is deleted after the run"
    )
    parser.add_argument(
        "--cache", type=Path, help="Persistent kernel cache; default cache is deleted after the run"
    )
    parser.add_argument("--run-id", help="Shared run identifier for all stages; generated if omitted")
    parser.add_argument("--latest", type=Path, help="site-data e2e/latest.json; missing means none published")
    parser.add_argument(
        "--force", action="store_true", help="Measure the group even when the published result matches"
    )
    parser.add_argument("--run-url", help="CI run link shown in the report")
    args = parser.parse_args(argv)
    if args.config is None:
        from e2e_perf.model_config import DEFAULT_CONFIG

        args.config = DEFAULT_CONFIG
    root = args.out.resolve()
    created = False
    try:
        config = load_config(args.config)
        target, framework = resolve_group(config, args.model, args.target, args.framework)
        relative = group_path(args.model, target, framework)
        if root.exists():
            raise ValueError(f"pipeline output already exists: {root}; choose a fresh directory")
        if not args.hub.is_dir():
            raise ValueError(f"HF hub directory does not exist: {args.hub}")
        if args.run_id is not None and not args.run_id.strip():
            raise ValueError("--run-id cannot be empty")
        if not args.commit.strip():
            raise ValueError("--commit cannot be empty")
        run_id = args.run_id or f"local-{uuid.uuid4().hex[:12]}"
        work = (args.work or root / "work").resolve()
        cache = (args.cache or root / "cache").resolve()
        if any(path.is_relative_to(REPO_ROOT.resolve()) for path in (root, work, cache)):
            raise ValueError("run, work and cache directories must be outside the source checkout")
        plan_args = argparse.Namespace(
            config=args.config,
            models=args.model,
            frameworks=framework,
            commit=args.commit,
            gpu_runner="aklr-gpu",
            latest=args.latest,
            force=args.force,
            out=root / "plan",
            run_id=run_id,
        )
        root.mkdir(parents=True, exist_ok=False)
        created = True
        print(f"[{utc_now()}] pipeline {run_id}: creating plan in {root / 'plan'}", flush=True)
        manifest = plan.build(plan_args)
        groups = manifest.get("groups", [])
        if (
            len(groups) != 1
            or groups[0]["model"]["id"] != args.model
            or groups[0]["target"]["id"] != target
            or groups[0]["framework"]["id"] != framework
        ):
            raise ValueError("pipeline plan must contain exactly the requested model, target and framework")
    except (ConfigError, ValueError, OSError) as error:
        print(f"ERROR: pipeline planning failed: {error}", file=sys.stderr)
        if created:
            cleanup(root, args)
        return 1

    failed = False
    interrupt_code = 0
    cleanup_safe = True
    group = groups[0]
    label = f"{args.model}/{target}/{framework}"
    if group["status"] == "resolve-failed":
        failed = True
        print(f"ERROR [{label}]: {group.get('error') or 'group plan was not resolved'}", file=sys.stderr)
    elif group["status"] == "skipped":
        print(f"[{utc_now()}] pipeline {run_id}: {label} unchanged, skipped", flush=True)
    elif group["status"] != "planned":
        failed = True
        print(f"ERROR [{label}]: unexpected plan status {group['status']!r}", file=sys.stderr)
    else:
        print(f"[{utc_now()}] pipeline {run_id}: testing {label}", flush=True)
        command = [
            "--plan",
            str(root / "plan" / relative / "plan.json"),
            "--hub",
            str(args.hub.resolve()),
            "--out",
            str(root / "results" / relative),
            "--cache",
            str(cache / relative),
            "--work",
            str(work / relative),
            "--run-id",
            run_id,
        ]
        try:
            code = sweep.main(command)
            if code:
                failed = True
                print(f"ERROR [{label}]: local benchmark exited with {code}", file=sys.stderr)
                if code in (130, 143, -2, -15):
                    interrupt_code = 128 - code if code < 0 else code
        except KeyboardInterrupt:
            interrupt_code = 130
            cleanup_safe = False
        except Exception as error:
            failed = True
            cleanup_safe = False
            print(f"ERROR [{label}]: {error}", file=sys.stderr)

    print(f"[{utc_now()}] pipeline {run_id}: generating report", flush=True)
    try:
        site = report.build(
            root / "plan/manifest.json", root / "results", root / "site", args.run_url, args.config
        )
        failed |= any(item["status"] != "ok" for item in site["groups"])
        print(f"Report: {root / 'site/index.html'}", flush=True)
    except Exception as error:
        failed = True
        print(f"ERROR: pipeline report failed: {error}", file=sys.stderr)
    results_path = root / "results" / relative / "results.json"
    try:
        if results_path.is_file():
            run = read_json(results_path)["run"]
            cleanup_safe &= isinstance(run, dict) and not run.get("container_cleanup_failed")
    except (OSError, ValueError, KeyError, TypeError):
        cleanup_safe = False
    if cleanup_safe:
        failed |= not cleanup(root, args)
    else:
        failed = True
        print(
            f"ERROR: temporary work and cache retained because container cleanup could not be confirmed: {root}",
            file=sys.stderr,
        )
    return interrupt_code or (1 if failed else 0)
