# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Evaluate one group in its container: each planned phase serves one server and runs every suite on it.

The reference phase serves AKLR off and repeats each suite; the daily phase serves AKLR on, once.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from utils.files import begin_attempt, hub_view, read_json, snapshot, utc_now, write_json
from utils.identity import REPO_ROOT, observed_hardware, server_packages, source_dirty
from utils.image import execution_identity, validate_hardware
from utils.inferencex import FetchError, fetch
from utils.server import (
    CleanupError,
    available_port,
    execution_env,
    port_free,
    run_client,
    start_server,
    stop,
    wait_gpus_idle,
    wait_ready,
)

from accuracy import prefetch
from accuracy.model_config import PLUGIN_SWITCHES, niah_fits
from accuracy.suites import gsm8k, niah
from accuracy.utils import SCHEMA


def switches(framework: str, mode: str) -> dict[str, str]:
    """AKLR's environment for a mode, as e2e_perf sets it: disabled turns AKLR and both plugins off."""
    on = "1" if mode == "enabled" else "0"
    return {
        "AKLR_PLUGIN": on,
        PLUGIN_SWITCHES[framework]: on,
        "AKLR_PLUGIN_AITER": on,
    }


def pending_results(plan: dict, run_fields: dict) -> dict:
    """Results with the plan's identity and no scores, so a failure before evaluating still names its group."""
    return {
        "schema": SCHEMA,
        "model": plan["model"],
        "target": plan["target"],
        "framework": plan["framework"],
        "run": {
            "started_at": utc_now(),
            "finished_at": utc_now(),
            "completed": False,
            "error": None,
            "run_key": plan["run_key"],
            "reference_key": plan["reference_key"],
            "image": plan["image"],
            "expected_hardware": plan["hardware"],
            "weights": plan["weights"],
            "client": plan["client"],
            "suites": plan["suites"],
            "reference_config": plan["reference_config"],
            "concurrency": plan["concurrency"],
            "max_model_len": plan["max_model_len"],
            "recipe_sha256": plan["recipe_sha256"],
            "recipe_path": plan["recipe_path"],
            "gpus": plan["recipe"]["gpus"],
            **run_fields,
        },
        "phases": {phase["name"]: phase_record(plan, phase) for phase in plan["phases"]},
    }


def phase_record(plan: dict, phase: dict) -> dict:
    return {
        "mode": phase["mode"],
        "repeats": phase["repeats"],
        "switches": switches(plan["framework"]["id"], phase["mode"]),
        "kv_tokens": None,
        "niah_concurrency": {},
        "runs": [],
        "error": None,
        "started_at": None,
        "finished_at": None,
    }


def rebuild_stale_reference(plan: dict, results: dict, revision: str) -> None:
    """Mode auto builds the reference again when the one the plan reuses was evaluated on other weights: the
    hub cache holds one copy of a repository, unpinned, and the plan cannot see which."""
    reference = plan.get("reference")
    if plan.get("mode", "auto") != "auto" or reference is None or "reference" in results["phases"]:
        return
    if (reference.get("weights") or {}).get("revision") == revision:
        return
    print(f"  the reference served other weights than {revision}; building it again", flush=True)
    phase = {"name": "reference", "mode": "disabled", "repeats": plan["reference_config"]["repeats"]}
    plan["phases"] = [phase, *plan["phases"]]
    results["phases"] = {"reference": phase_record(plan, phase), **results["phases"]}


def evaluate(argv: list[str], env: dict[str, str], cwd: Path, log: Path, timeout: float) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as output:
        code = run_client(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=timeout)
    if code:
        raise RuntimeError(f"lm-eval exited with code {code}")


def phase_items(plan: dict) -> list[tuple[str, int | None]]:
    """The suite items of one repeat, in order: GSM8K, then NIAH from the shortest length."""
    return [("gsm8k", None), *(("niah", length) for length in plan["suites"]["niah"]["lengths"])]


def keep_results(raw: Path, kept: Path) -> None:
    """Copy lm-eval's results_*.json into the reports; its per-sample logs stay in the work directory."""
    for source in raw.rglob("results_*.json"):
        target = kept / source.relative_to(raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def run_phase(
    plan: dict, phase: dict, host: dict, out: Path, scratch: Path, record: dict, save: Callable[[], None]
) -> None:
    """Start one server and run every repeat of every suite on it; a dead server leaves the rest not completed."""
    recipe, suites = plan["recipe"], plan["suites"]
    runtime = recipe["runtime"]
    record["started_at"] = utc_now()
    out.mkdir(parents=True, exist_ok=True)
    waited = wait_gpus_idle()
    if waited >= 1:
        print(f"  waited {waited:.0f} s for GPU VRAM to reach 0%", flush=True)
    port = available_port()
    if not port_free(port):
        raise RuntimeError(f"port {port} is already in use")
    base_url = f"http://127.0.0.1:{port}"
    placeholders = {"${ACC_MODEL_PATH}": host["model_path"], "${ACC_PORT}": str(port)}
    command = [placeholders.get(arg, arg) for arg in recipe["launch"]["command"]]
    env = {
        **execution_env(host["image_env"]),
        **recipe["launch"]["env"],
        **switches(plan["framework"]["id"], phase["mode"]),
    }
    log = out / "server.log"
    server = start_server(command, env, log)
    try:
        down = None
        try:
            wait_ready(base_url, server, runtime["ready_timeout_s"], runtime["poll_s"])
        except RuntimeError as error:
            down = f"server not ready: {error}"
        if down is None:
            record["kv_tokens"] = niah.kv_tokens(log.read_text(errors="replace"), plan["framework"]["id"])
        record["niah_concurrency"] = {
            str(length): niah.concurrency(record["kv_tokens"], length, suites["niah"])
            for length in suites["niah"]["lengths"]
            if niah_fits(length, plan["max_model_len"])
        }
        save()
        for repeat in range(1, phase["repeats"] + 1):
            run = {"repeat": repeat, "gsm8k": None, "niah": {}}
            record["runs"].append(run)
            for suite, length in phase_items(plan):
                name = f"{phase['name']} #{repeat} {suite}" + (f" {length}" if length else "")
                if length is not None and not niah_fits(length, plan["max_model_len"]):
                    run["niah"][str(length)] = {
                        "status": "n/a",
                        "error": f"exceeds the context {plan['max_model_len']}",
                    }
                    continue
                conc = plan["concurrency"] if length is None else record["niah_concurrency"][str(length)]
                item = {"status": "ok", "error": None, "conc": conc, "started_at": utc_now()}
                began = time.monotonic()
                if down is None and server.poll() is not None:
                    down = f"server exited with code {server.returncode}"
                if down is not None:
                    item.update(status="not-completed", error=down)
                else:
                    print(f"[{utc_now()}] AKLR {phase['mode']} · {name} · c{conc}", flush=True)
                    item_dir = Path(f"r{repeat}") / (suite if length is None else f"niah-{length}")
                    where, raw = out / item_dir, scratch / item_dir / "lm-eval"
                    try:
                        if length is None:
                            task = gsm8k.write_task(host["inferencex"], where / "tasks", suites["gsm8k"])
                            argv = gsm8k.argv(
                                host["python"], base_url, recipe["served_model_name"], task,
                                conc, plan["max_model_len"], raw, suites["gsm8k"],
                            )  # fmt: skip
                            pythonpath = os.pathsep.join([str(host["patch"]), str(host["inferencex"])])
                            try:
                                evaluate(
                                    argv,
                                    {**host["env"], "PYTHONPATH": pythonpath},
                                    host["inferencex"],
                                    where / "client.log",
                                    runtime["suite_timeout_s"],
                                )
                            finally:
                                keep_results(raw, where / "lm-eval")
                            item.update(gsm8k.parse(where / "lm-eval", suites["gsm8k"]))
                        else:
                            tasks = niah.write_tasks(where / "tasks", suites["niah"], length)
                            argv = niah.argv(
                                host["python"], base_url, recipe["served_model_name"], host["model_path"],
                                conc, plan["max_model_len"], tasks, length, raw, suites["niah"],
                            )  # fmt: skip
                            try:
                                evaluate(
                                    argv, host["env"], where, where / "client.log", runtime["suite_timeout_s"]
                                )
                            finally:
                                keep_results(raw, where / "lm-eval")
                            item.update(niah.parse(where / "lm-eval", suites["niah"], length))
                    except CleanupError:
                        raise
                    except (
                        RuntimeError,
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError,
                        subprocess.SubprocessError,
                    ) as error:
                        item.update(status="failed", error=f"{type(error).__name__}: {error}"[:500])
                item["elapsed_s"] = round(time.monotonic() - began, 1)
                print(
                    f"  -> {name} {item['status']} {item.get('score', '')} {item['error'] or ''}", flush=True
                )
                if length is None:
                    run["gsm8k"] = item
                else:
                    run["niah"][str(length)] = item
                save()
        record["error"] = down
    finally:
        stop(server)
        record["finished_at"] = utc_now()


def gsm8k_patch(inferencex: Path, work: Path) -> Path:
    """InferenceX loads its lm-eval patch as sitecustomize from a directory of its own; do the same."""
    directory = work / "lm-eval-patch"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_bytes((inferencex / gsm8k.PATCH).read_bytes())
    return directory


def checkout_sha() -> str:
    """The commit checked out here, not GITHUB_SHA, which names the commit the plan was made for."""
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=False
    )
    return done.stdout.strip() or "unknown"


def items(results: dict) -> list[dict]:
    return [
        item
        for phase in results["phases"].values()
        for run in phase["runs"]
        for item in [run["gsm8k"], *run["niah"].values()]
        if item is not None
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m accuracy.runtime", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="plan.json of one group")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hub", type=Path, default=os.environ.get("HF_HUB_CACHE"))
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    args = parser.parse_args(argv)
    out, work = args.out.resolve(), args.work.resolve()
    attempt_id = begin_attempt(out, {"schema": SCHEMA, "phases": {}})
    plan = read_json(args.plan)
    results = pending_results(
        plan,
        {
            "id": str(args.run_id),
            "attempt_id": attempt_id,
            "aklr_sha": checkout_sha(),
            "source_dirty": source_dirty(),
            "host": socket.gethostname(),
        },
    )
    run = results["run"]

    def save() -> None:
        run["finished_at"] = utc_now()
        write_json(out / "results.json", results)

    def fail(error: str) -> int:
        run["error"] = error
        save()
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    save()
    try:
        if args.hub is None:
            raise RuntimeError("--hub or HF_HUB_CACHE must name the HF hub cache")
        # The results carry the plan's run key, which names its commit: another checkout's scores must not.
        if run["aklr_sha"] != plan["aklr_sha"]:
            raise RuntimeError(
                f"the checkout is {run['aklr_sha']}, not the planned commit {plan['aklr_sha']}"
            )
        execution, image_env = execution_identity(plan)
        hardware = observed_hardware()
        validate_hardware(hardware, plan["hardware"])
        # The server and the client's tokenizer both read the one snapshot; the results record its revision.
        model_path = snapshot(plan["weights"], Path(args.hub))
        run["weights"] = {**plan["weights"], "revision": model_path.name}
        # The servers inherit it: a draft model named without a revision resolves offline through the view.
        os.environ["HF_HUB_CACHE"] = str(hub_view(Path(args.hub), work / "hf-hub"))
        rebuild_stale_reference(plan, results, model_path.name)
        client = plan["client"]["inferencex"]
        inferencex = (
            fetch(
                client["repo"],
                client["sha"],
                work / "inferencex",
                ("/inferencex-e2e/infx/evals/",),
                "inferencex-e2e/infx/evals",
            )
            / "inferencex-e2e"
        )
        patch = gsm8k_patch(inferencex, work)
        print(f"[{utc_now()}] preparing lm-eval and the datasets", flush=True)
        prepared = prefetch.prepare(work, plan["client"], plan["suites"], out / "prefetch.log")
        host = {
            "model_path": str(model_path),
            "inferencex": inferencex,
            "patch": patch,
            "python": prepared["python"],
            "env": prepared["env"],
            "image_env": image_env,
        }
        run.update(
            execution=execution,
            hardware=hardware,
            server_packages=server_packages(plan["framework"]["id"]),
            client_versions=prepared["versions"],
        )
    except (
        RuntimeError,
        FetchError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        return fail(f"{type(error).__name__}: {error}")
    for phase in plan["phases"]:
        try:
            run_phase(
                plan,
                phase,
                host,
                out / "attempts" / attempt_id / phase["name"],
                work / "lm-eval" / attempt_id / phase["name"],
                results["phases"][phase["name"]],
                save,
            )
        except (CleanupError, RuntimeError, OSError) as error:
            return fail(f"{phase['name']} (AKLR {phase['mode']}): {type(error).__name__}: {error}")
        save()
    run["completed"] = True
    down = [f"{name}: {phase['error']}" for name, phase in results["phases"].items() if phase["error"]]
    run["error"] = "; ".join(down) or None
    save()
    evaluated = [item for item in items(results) if item["status"] != "n/a"]
    ok = sum(item["status"] == "ok" for item in evaluated)
    print(f"{ok}/{len(evaluated)} evaluations ok; wrote {out / 'results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
