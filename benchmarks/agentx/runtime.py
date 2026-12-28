# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run a target's planned points and record measurements."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml
from utils.files import begin_attempt, read_json, sha256_json, utc_now, write_json
from utils.identity import aklr_sha, observed_hardware, server_packages, source_dirty
from utils.image import ENVIRONMENT_POLICY, execution_identity, validate_hardware
from utils.inferencex import FetchError, fetch
from utils.server import (
    CleanupError,
    available_port,
    execution_env,
    port_free,
    run_client,
    stop,
    wait_gpus_idle,
    wait_ready,
)

from agentx.serving_config import (
    EXP_NAME,
    POLICY,
    RecipeError,
    SelectionError,
    check_point_runtime,
    point_id,
    selected_points,
)
from agentx.utils import (
    EMPTY_RESULTS,
    INTERACTIVITY_METRIC,
    aklr_switches,
    full_response_interactivity,
    pending_results,
    points_framework,
    valid_metrics,
)

INFERENCEX_SPARSE = (
    "/inferencex-e2e/infx/",
    "/inferencex-e2e/configs/",
    "/inferencex-e2e/benchmarks/*/srt-slurm-recipes/",
    "/inferencex-e2e/benchmarks/runtime_settings.sh",
    "/inferencex-e2e/uv.lock",
    "/inferencex-e2e/pyproject.toml",
)
# Upstream policy mapping MODEL_PREFIX to an agentx-harness version constraint (legacy, else default).
HARNESS_VERSIONS = "configs/agentx-harness-versions.yaml"
# Constraint patterns allowed in HARNESS_VERSIONS, matching InferenceX validation.
DEFAULT_HARNESS = re.compile(r"~=1\.1\.[1-9][0-9]*")
LEGACY_HARNESS = re.compile(r"~=1\.0\.[0-9]+")
# Prefixes InferenceX retired (Kimi-K3 in 4ad91b35, DeepSeek-V4-Pro in 3041a7f9) before adding per-model
# harness selection (9c0cb316). Keep them on the 1.0 line they were measured on.
RETIRED_HARNESS = {"kimik3": "~=1.0.15", "dsv4": "~=1.0.15"}
# Placeholder port for pre-run client environment checks; the actual serving port is chosen at run time.
CHECK_PORT = 8000


def metrics_of(aggregate: dict, gpus: int) -> dict:
    if aggregate.get("num_gpus") != gpus:
        raise ValueError(
            f"AgentX client counted {aggregate.get('num_gpus')!r} GPUs, the point uses {gpus}; "
            "throughput per GPU would be wrong"
        )
    request = aggregate["request_metrics"]
    metrics = {
        "tput_per_gpu": request["throughput"]["per_gpu"]["total_tput_tps"],
        INTERACTIVITY_METRIC: full_response_interactivity(aggregate),
        "num_requests_successful": aggregate.get("num_requests_successful"),
    }
    if not valid_metrics(metrics):
        raise ValueError("Invalid metrics: axes must be non-boolean finite positive numbers")
    return metrics


def harness_version(inferencex_e2e: Path, model_prefix: str) -> str:
    """Return the agentx-harness constraint for model_prefix from InferenceX's policy or RETIRED_HARNESS."""
    path = inferencex_e2e / HARNESS_VERSIONS
    try:
        policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise RuntimeError(f"cannot read the AgentX harness policy {path}: {error}") from error
    legacy = policy.get("legacy") if isinstance(policy, dict) else None
    if not (
        isinstance(policy, dict)
        and set(policy) == {"default", "legacy"}
        and isinstance(policy["default"], str)
        and DEFAULT_HARNESS.fullmatch(policy["default"])
        and isinstance(legacy, dict)
        and all(
            isinstance(prefix, str)
            and re.fullmatch(r"\S+", prefix)
            and isinstance(pin, str)
            and LEGACY_HARNESS.fullmatch(pin)
            for prefix, pin in legacy.items()
        )
    ):
        raise RuntimeError(
            f"{path} is not the AgentX harness policy: a ~=1.1.N default and ~=1.0.N legacy pins"
        )
    pinned = sorted(set(RETIRED_HARNESS) & set(legacy))
    if pinned:
        raise RuntimeError(f"{path} pins {pinned} now; drop them from agentx.runtime.RETIRED_HARNESS")
    if not re.fullmatch(r"\S+", model_prefix):
        raise RuntimeError(f"invalid AgentX model prefix {model_prefix!r}")
    return legacy.get(model_prefix) or RETIRED_HARNESS.get(model_prefix) or policy["default"]


def validate_runtime(points: list[dict]) -> None:
    names = [point.get("exp_name") for point in points]
    if not all(isinstance(name, str) and EXP_NAME.fullmatch(name) for name in names):
        raise RuntimeError("every point needs an exp_name that is a single safe path component")
    if len(names) != len(set(names)):
        raise RuntimeError("point exp_name values must be unique")
    for point in points:
        try:
            check_point_runtime(point_id(point), point)
        except RecipeError as error:
            raise RuntimeError(str(error)) from error


PREPARE_TRACES = """
import json, os, subprocess, sys
from pathlib import Path
from infx.bench.agentic.venv import Runtime, bootstrap
runtime_dir, dataset, revision = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
runtime = Runtime(runtime_dir)
if bootstrap(runtime):
    sys.exit("AgentX runtime bootstrap failed")
offline = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
env = {k: v for k, v in os.environ.items() if k not in offline}
subprocess.run([str(runtime.hf), "download", "--repo-type", "dataset", dataset, "--revision", revision], env=env, check=True)
ref = Path(env['HF_HUB_CACHE']) / ('datasets--' + dataset.replace('/', '--')) / 'refs' / 'main'
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(revision)
load = '''
import json, sys
from datasets import load_dataset
revision = {"revision": sys.argv[2]} if len(sys.argv) > 2 else {}
data = load_dataset(sys.argv[1], split="train", streaming=False, trust_remote_code=False, **revision)
print(json.dumps({"fingerprint": data._fingerprint, "files": data.cache_files, "rows": data.num_rows}))
'''
prepared = subprocess.check_output([str(runtime.python), "-c", load, dataset, revision], env=env)
offline_env = {**env, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
subprocess.run([str(runtime.hf), "download", "--repo-type", "dataset", dataset],
               env=offline_env, check=True)
replayed = subprocess.check_output([str(runtime.python), "-c", load, dataset], env=offline_env)
if json.loads(prepared) != json.loads(replayed):
    sys.exit("offline trace loading differs from the pinned preparation")
"""


def trace_datasets_cache(host: dict, dataset: str, revision: str) -> Path:
    """Isolate datasets' fallback cache by trace revision."""
    return host["datasets_cache"] / sha256_json([dataset, revision])


RESOLVE_LOADERS = """
import json, sys
from infx.bench.agentic import traces
print(json.dumps({loader: traces.resolve("", loader)[1] for loader in json.loads(sys.argv[1])}))
"""


CHECK_CLIENT = """
import json, sys
from infx.bench.agentic.run import Plan
from infx.results.agentic import build_result
errors = []
for name, env, gpus in json.load(sys.stdin):
    try:
        Plan.from_env(env)
        counted = build_result([], {}, env)["num_gpus"]
        if counted != gpus:
            errors.append(f"{name}: the client counts {counted} GPUs, the point uses {gpus}")
    except (Exception, SystemExit) as error:
        errors.append(f"{name}: {type(error).__name__}: {error}")
print(json.dumps(errors))
"""


def client_environment(point: dict, host: dict, port: int, out: Path) -> dict:
    """Build the AgentX client environment for a point serving on port and writing under out."""
    return {
        **execution_env(),
        **point["client_env"],
        **host["client_env_overrides"],
        "PORT": str(port),
        "SERVED_MODEL_NAME": point["served_model_name"],
        "TOKENIZER": host["tokenizer"],
        "AIPERF_SERVER_METRICS_URLS": f"http://127.0.0.1:{port}/metrics",
        "AIPERF_RUNTIME_DIR": str(host["agentx_runtime_dir"]),
        "HF_DATASETS_CACHE": str(
            trace_datasets_cache(host, point["trace"]["repo"], point["trace"]["revision"])
        ),
        "HF_HUB_CACHE": str(host["trace_hub"]),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "RESULT_DIR": str(out / "agentic"),
        "RESULT_FILENAME": point["exp_name"],
        "AGENTIC_OUTPUT_DIR": str(out),
        "PYTHONPATH": str(host["inferencex_e2e"]),
    }


def verify_client_env(host: dict, points: list[dict], out: Path, labels: list[str] | None = None) -> None:
    """Validate each point's environment with the pinned client on CPU before starting any server. Errors name each
    point by its label, its exp_name by default."""
    labels = labels or [point["exp_name"] for point in points]
    environments = [
        (label, client_environment(point, host, CHECK_PORT, out / point["exp_name"]), point["gpus"])
        for label, point in zip(labels, points, strict=True)
    ]
    done = subprocess.run(
        [sys.executable, "-c", CHECK_CLIENT],
        cwd=host["inferencex_e2e"],
        env={**execution_env(), "PYTHONPATH": str(host["inferencex_e2e"])},
        input=json.dumps(environments),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"the AgentX client's checks did not run: {done.stderr.strip()[-400:]}")
    errors = json.loads(done.stdout)
    if errors:
        raise RuntimeError("the AgentX client rejects the environment of " + "; ".join(errors))


def verify_trace_loaders(host: dict, points: list[dict]) -> None:
    """Require the pinned client to replay, for each point's loader, the dataset its trace records."""
    loaders = sorted({p["client_env"]["WEKA_LOADER_OVERRIDE"] for p in points})
    done = subprocess.run(
        [sys.executable, "-c", RESOLVE_LOADERS, json.dumps(loaders)],
        cwd=host["inferencex_e2e"],
        env={**execution_env(), "PYTHONPATH": str(host["inferencex_e2e"])},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(
            f"the AgentX client rejects the trace loaders {loaders}: {done.stderr.strip()[-400:]}"
        )
    datasets = json.loads(done.stdout)
    for point in points:
        loader, repo = point["client_env"]["WEKA_LOADER_OVERRIDE"], point["trace"]["repo"]
        if datasets.get(loader) != repo:
            raise RuntimeError(
                f"point {point_id(point)}: loader {loader} replays {datasets.get(loader)!r}, "
                f"but its trace is {repo!r}"
            )


def prepare_traces(host: dict, points: list[dict], log_path: Path, labels: list[str] | None = None) -> None:
    """Validate points against the pinned client, bootstrap its venv, and prepare/verify offline traces. labels
    name the points in the client's errors (verify_client_env)."""
    verify_trace_loaders(host, points)
    verify_client_env(host, points, log_path.parent / "client-check", labels)
    prefixes = {point["client_env"]["MODEL_PREFIX"] for point in points}
    if len(prefixes) != 1:
        raise RuntimeError(
            f"a run's points share one AgentX runtime, but name model prefixes {sorted(prefixes)}"
        )
    harness = harness_version(host["inferencex_e2e"], prefixes.pop())
    sources = {(p["trace"]["repo"], p["trace"]["revision"]) for p in points}
    if len(sources) != len({repo for repo, _ in sources}):
        raise RuntimeError("a run cannot use different revisions of the same trace dataset")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for dataset, revision in sorted(sources):
        with log_path.open("a") as log:
            code = run_client(
                [sys.executable, "-c", PREPARE_TRACES, str(host["agentx_runtime_dir"]), dataset, revision],
                cwd=host["inferencex_e2e"],
                env={
                    **execution_env(),
                    "PYTHONPATH": str(host["inferencex_e2e"]),
                    "HF_HUB_CACHE": str(host["trace_hub"]),
                    "HF_DATASETS_CACHE": str(trace_datasets_cache(host, dataset, revision)),
                    "AGENTX_HARNESS_VERSION": harness,
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(p["runtime"]["point_timeout_s"] for p in points),
            )
        if code:
            raise RuntimeError(f"preparing the AgentX traces failed; see {log_path}")


def run_live(point: dict, out: Path, host: dict) -> dict:
    runtime = point["runtime"]
    waited = wait_gpus_idle()
    if waited >= 1:
        print(f"  waited {waited:.0f} s for GPU VRAM to reach 0%", flush=True)
    port = runtime["port"] if runtime["port"] is not None else available_port()
    if not port_free(port):
        raise RuntimeError(f"port {port} is already in use")
    started = time.monotonic()
    budget = runtime["point_timeout_s"]
    placeholders = {
        "${AGENTX_MODEL_PATH}": host["model_path"],
        "${AGENTX_PORT}": str(port),
    }
    command = [placeholders.get(arg, arg) for arg in point["launch"]["command"]]
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen(
            command,
            env={**execution_env(host["server_image_env"]), **point["launch"]["env"]},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        wait_ready(
            f"http://127.0.0.1:{port}", server, min(runtime["ready_timeout_s"], budget), runtime["poll_s"]
        )
        with (out / "client.log").open("w") as log:
            code = run_client(
                [str(host["agentx_runtime_dir"] / "venv/bin/python"), "-m", "infx.bench", "agentic"],
                cwd=host["inferencex_e2e"],
                env=client_environment(point, host, port, out),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(0, budget - (time.monotonic() - started)),
            )
        if code:
            raise RuntimeError(f"AgentX client exited with code {code}")
        return read_json(out / f"{point['exp_name']}.json")
    finally:
        stop(server)


def run_point(point: dict, out: Path, host: dict) -> dict:
    record = {
        "arm": point["arm"],
        "conc": point["conc"],
        "exp_name": point["exp_name"],
        "serve_spec_sha256": point["hashes"]["serve_spec_sha256"],
        "status": "ok",
        "error": None,
        "started_at": utc_now(),
    }
    out.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    try:
        aggregate = run_live(point, out, host)
        record.update(metrics_of(aggregate, point["gpus"]))
        record["raw_data"] = aggregate
    except (RuntimeError, OSError, KeyError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}"[:500])
        if isinstance(error, CleanupError):
            record["cleanup_failed"] = True
    record["elapsed_s"] = round(time.monotonic() - began, 1)
    return record


def client_packages(host: dict) -> dict:
    script = "import json,importlib.metadata as m; print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"
    return json.loads(
        subprocess.check_output(
            [str(host["agentx_runtime_dir"] / "venv/bin/python"), "-c", script],
            text=True,
            timeout=60,
            env=execution_env(),
        )
    )


def hub_cache() -> Path:
    return Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))


def draft_models(points: list[dict]) -> list[tuple[str, str | None]]:
    """The separate draft models that the points' vLLM --speculative-config names, with their revisions."""
    drafts = set()
    for point in points:
        command = point["launch"]["command"]
        for flag, value in zip(command, command[1:]):
            if flag == "--speculative-config":
                config = json.loads(value)
                if isinstance(config, dict) and config.get("model"):
                    drafts.add((config["model"], config.get("revision")))
    return sorted(drafts, key=str)


def check_draft_models(points: list[dict], hub: Path) -> None:
    """Servers run offline against a read-only hub, so each draft model must already be there at a pinned
    revision."""
    for repo, revision in draft_models(points):
        if Path(repo).is_absolute():
            if not Path(repo).is_dir():
                raise RuntimeError(f"draft model {repo} not found")
            continue
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(
                f"draft model {repo} needs a pinned 40-character revision in --speculative-config"
            )
        snapshot = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if not snapshot.is_dir():
            raise RuntimeError(f"draft model snapshot {snapshot} not found; prefill the HF hub cache")


def host_settings(args: argparse.Namespace, serving: dict) -> dict:
    weights = serving["weights"]
    trace_hub = args.work / "hf-traces-hub"
    trace_hub.mkdir(parents=True, exist_ok=True)
    model_path, tokenizer = args.model_path, args.model_path
    if model_path is None:
        model_dir = hub_cache() / ("models--" + weights["repo"].replace("/", "--"))
        model_path = model_dir / "snapshots" / weights["revision"]
        # Offline tokenizers require refs/main at the pinned revision.
        tokenizer = weights["repo"]
        main = model_dir / "refs" / "main"
        if not main.is_file():
            raise RuntimeError(
                f"{main} is missing; prepare refs/main at the pinned {weights['revision']} "
                "for the AgentX client's offline tokenizer"
            )
        main_revision = main.read_text()
        if main_revision != weights["revision"]:
            raise RuntimeError(
                f"{main} must contain exactly the pinned revision {weights['revision']}, "
                "with no trailing newline or whitespace; the AgentX client's offline tokenizer "
                "uses the ref contents verbatim"
            )
        # Reuse pinned weights in the writable trace hub.
        model_link = trace_hub / model_dir.name
        if model_link.is_symlink() and model_link.resolve() != model_dir.resolve():
            model_link.unlink()
        if not model_link.exists():
            model_link.symlink_to(model_dir.resolve(), target_is_directory=True)
        if model_link.resolve() != model_dir.resolve():
            raise RuntimeError(f"trace hub contains a conflicting model cache: {model_link}")
    if not Path(model_path).is_dir():
        raise RuntimeError(f"model snapshot {model_path} not found; prefill the HF hub cache")
    client = serving["client"]
    inferencex_dir = fetch(
        client["repo"], client["sha"], args.work / "inferencex", INFERENCEX_SPARSE, "inferencex-e2e/uv.lock"
    )
    overrides = {"DURATION": str(args.duration)} if args.duration else {}
    return {
        "model_path": str(model_path),
        "tokenizer": str(tokenizer),
        "inferencex_e2e": inferencex_dir / "inferencex-e2e",
        "agentx_runtime_dir": args.work / "agentx-runtime",
        "datasets_cache": args.work / "hf-datasets",
        "trace_hub": trace_hub,
        "client_env_overrides": overrides,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m agentx.runtime", description=__doc__)
    parser.add_argument("--serving", type=Path, required=True, help="serving.json for one model target")
    parser.add_argument("--out", type=Path, required=True, help="directory for results.json")
    parser.add_argument("--work", type=Path, default=Path("/tmp/agentx-work"))
    parser.add_argument("--model-path", help="default: the pinned revision in $HF_HUB_CACHE")
    parser.add_argument("--duration", type=int, help="override DURATION (smoke runs only)")
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    args = parser.parse_args(argv)
    args.out, args.work = args.out.resolve(), args.work.resolve()
    attempt_id = begin_attempt(args.out, EMPTY_RESULTS)
    if args.model_path:
        args.model_path = str(Path(args.model_path).resolve())
    serving = read_json(args.serving)
    selection = serving.get("selection", {})
    policy = selection.get("policy")
    if policy != POLICY:
        parser.error("serving.json has no Pareto selection; regenerate it with plan")
    args.duration = args.duration if args.duration is not None else selection.get("duration")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    try:
        points = selected_points(serving)
    except SelectionError as error:
        parser.error(str(error))
    try:
        results = pending_results(
            serving,
            points,
            {
                "id": str(args.run_id),
                "attempt_id": attempt_id,
                "aklr_sha": aklr_sha(),
                "source_dirty": source_dirty(),
                "host": socket.gethostname(),
                "points_requested": selection.get("points_requested"),
                "duration_override_s": args.duration,
                "model_path_override": args.model_path,
            },
        )
    except (ValueError, KeyError, TypeError) as error:
        results = read_json(args.out / "results.json")
        results["run"].update(error=str(error), finished_at=utc_now())
        write_json(args.out / "results.json", results)
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    records = results["points"]
    write_json(args.out / "results.json", results)
    write_json(args.out / "selection.json", selection)
    try:
        validate_runtime(points)
        framework = points_framework(points)
        execution, image_defaults = execution_identity(serving)
        hardware = observed_hardware()
        validate_hardware(hardware, serving["hardware"])
        if any(p["gpus"] > len(hardware["devices"]) for p in points):
            raise ValueError("planned point requires more GPUs than are visible")
        for target in (results, results["control"]):
            target["run"].update(execution=execution, hardware=hardware)
        host = host_settings(args, serving)
        check_draft_models(points, hub_cache())
        host["server_image_env"] = image_defaults
        print(f"[{utc_now()}] preparing the AgentX traces", flush=True)
        prepare_traces(host, points, args.out / "prepare_traces.log")
        packages = client_packages(host)
        serving_packages = server_packages(framework)
        for target in (results, results["control"]):
            target["run"]["client_packages"] = packages
            target["run"]["server_packages"] = serving_packages
    except (
        RuntimeError,
        FetchError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        results["run"].update(error=str(error), finished_at=utc_now())
        write_json(args.out / "results.json", results)
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for mode, target in (("disabled", results["control"]), ("enabled", results)):
        target["run"]["started_at"] = utc_now()
        measurements = {}
        for planned in points:
            point = copy.deepcopy(planned)
            point["launch"]["env"].update(aklr_switches(framework, mode))
            measurement = {
                "environment_policy": ENVIRONMENT_POLICY,
                "server_image_env_sha256": execution["server_environment"]["defaults_sha256"],
                "weights": serving["weights"],
                "launch": point["launch"],
                "client_env": {**point["client_env"], **host["client_env_overrides"]},
                "runtime": point["runtime"],
                "model_path_override": args.model_path,
                "trace": point["trace"],
                "trace_policy": "revision-isolated-v1",
            }
            measurements[point["exp_name"]] = measurement
            print(f"[{utc_now()}] AKLR {mode} · {point['arm']} c{point['conc']}", flush=True)
            record = run_point(
                point, args.out / "attempts" / attempt_id / mode / "points" / point["exp_name"], host
            )
            record.update(measurement=measurement, measurement_sha256=sha256_json(measurement))
            print(f"  -> {record['status']} {record.get('error') or ''}", flush=True)
            target["points"].append(record)
            target["run"]["finished_at"] = utc_now()
            if record.get("cleanup_failed"):
                error = f"AKLR {mode} {point['arm']} c{point['conc']}: {record['error']}"
                for interrupted in (target, results):
                    interrupted["run"].update(
                        completed=False, cleanup_failed=True, error=error, finished_at=utc_now()
                    )
                write_json(args.out / "results.json", results)
                print(f"ERROR: {error}", file=sys.stderr)
                return 1
            write_json(args.out / "results.json", results)
        for arm, spec in target["serving"]["arms"].items():
            spec["arm_measurement_sha256"] = sha256_json(
                {p["conc"]: measurements[p["exp_name"]] for p in points if p["arm"] == arm}
            )
        target["run"]["completed"] = True
        write_json(args.out / "results.json", results)
    all_records = results["control"]["points"] + records
    successful = sum(r["status"] == "ok" and valid_metrics(r) for r in all_records)
    failed = len(all_records) - successful
    status = "Failed" if not successful else "Partial success" if failed else "Success"
    print(
        f"{status}: {successful}/{len(all_records)} measurement points successful; "
        f"{failed} failed; wrote {args.out / 'results.json'}"
    )
    return 0 if successful else 1


if __name__ == "__main__":
    sys.exit(main())
