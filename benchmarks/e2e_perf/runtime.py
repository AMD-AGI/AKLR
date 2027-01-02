# SPDX-License-Identifier: MIT
"""Measure one group in its container: AKLR off, then on, each mode serving its workload points from the recipe's
servers."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from utils.files import begin_attempt, hub_view, read_json, snapshot, utc_now, write_json
from utils.identity import aklr_sha, observed_hardware, server_packages, source_dirty
from utils.image import execution_identity, validate_hardware
from utils.inferencex import FetchError, fetch
from utils.server import (
    CleanupError,
    available_port,
    execution_env,
    port_free,
    start_server,
    stop,
    wait_gpus_idle,
    wait_ready,
)

from e2e_perf import client
from e2e_perf.model_config import PLUGIN_SWITCHES
from e2e_perf.utils import SCHEMA, metrics_of, read_into_page_cache

MODES = ("disabled", "enabled")


def switches(framework: str, mode: str) -> dict[str, str]:
    """AKLR's environment for a mode: disabled turns off AKLR and the framework's plugin, and leaves AKLR out of
    aiter's providers; enabled turns the three on (an AITER without aiter.plugin has no providers to join)."""
    on = "1" if mode == "enabled" else "0"
    return {
        "AKLR_DISABLE": "0" if mode == "enabled" else "1",
        PLUGIN_SWITCHES[framework]: on,
        "AKLR_AITER_PLUGIN": on,
    }


def pending_results(plan: dict, run_fields: dict) -> dict:
    """Results with the plan's identity and no points, so a failure before measuring still names its group."""
    framework = plan["framework"]["id"]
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
            "image": plan["image"],
            "expected_hardware": plan["hardware"],
            "weights": plan["weights"],
            "client": plan["client"],
            "workloads": plan["workloads"],
            "recipe_sha256": plan["recipe_sha256"],
            "gpus": plan["recipe"]["gpus"],
            "launch": plan["recipe"]["launch"],
            **({"servers": plan["recipe"]["servers"]} if plan["recipe"].get("servers") else {}),
            **run_fields,
        },
        "modes": {
            mode: {
                "switches": switches(framework, mode),
                "points": [],
                "error": None,
                "started_at": None,
                "finished_at": None,
            }
            for mode in MODES
        },
    }


def scalars(result: dict) -> dict:
    """The result's summary values; per-request lists stay in the result file."""
    return {key: value for key, value in result.items() if not isinstance(value, (list, dict))}


def servers(recipe: dict, concurrency: list[int]) -> list[tuple[str, dict, list[int]]]:
    """(log file, launch, concurrencies) of each server a mode starts, the lowest concurrency first: the recipe's
    ``servers``, then its own launch for the concurrencies they leave."""
    extra = [(server["launch"], server["concurrency"]) for server in recipe.get("servers", [])]
    taken = {conc for _, concs in extra for conc in concs}
    out = [(f"server-c{'-c'.join(map(str, sorted(concs)))}.log", launch, concs) for launch, concs in extra]
    out.append(("server.log", recipe["launch"], [conc for conc in concurrency if conc not in taken]))
    return sorted(out, key=lambda server: min(server[2]))


def run_mode(plan: dict, mode: str, host: dict, out: Path, record: dict, save: Callable[[], None]) -> None:
    """Start each server in turn and run its workload points against it; a dead server leaves its points not
    completed."""
    recipe = plan["recipe"]
    record["started_at"] = utc_now()
    out.mkdir(parents=True, exist_ok=True)
    workloads = plan["workloads"]
    concurrency = list(dict.fromkeys(conc for workload in workloads for conc in workload["concurrency"]))
    downs = []
    try:
        for log, launch, concs in servers(recipe, concurrency):
            points = [
                (workload, conc)
                for workload in workloads
                for conc in workload["concurrency"]
                if conc in concs
            ]
            down = run_server(plan, mode, host, out, log, launch, points, record, save)
            if down is not None:
                downs.append(f"{log}: {down}" if recipe.get("servers") else down)
        record["error"] = "; ".join(downs) or None
    finally:
        record["finished_at"] = utc_now()


def run_server(
    plan: dict,
    mode: str,
    host: dict,
    out: Path,
    log: str,
    launch: dict,
    points: list[tuple[dict, int]],
    record: dict,
    save: Callable[[], None],
) -> str | None:
    """Start one server and run ``points`` against it; returns why the server was down, if it was."""
    recipe = plan["recipe"]
    runtime = recipe["runtime"]
    waited = wait_gpus_idle()
    if waited >= 1:
        print(f"  waited {waited:.0f} s for GPU VRAM to reach 0%", flush=True)
    port = available_port()
    if not port_free(port):
        raise RuntimeError(f"port {port} is already in use")
    base_url = f"http://127.0.0.1:{port}"
    placeholders = {"${E2E_MODEL_PATH}": host["model_path"], "${E2E_PORT}": str(port)}
    command = [placeholders.get(arg, arg) for arg in launch["command"]]
    env = {
        **execution_env(host["image_env"]),
        **launch["env"],
        **switches(plan["framework"]["id"], mode),
    }
    server = start_server(command, env, out / log)
    try:
        down = None
        try:
            wait_ready(base_url, server, runtime["ready_timeout_s"], runtime["poll_s"])
        except RuntimeError as error:
            down = f"server not ready: {error}"
        while host["weights_mapped"]:  # a server has loaded them, or will not
            try:
                host["weights_mapped"].pop().close()
            except BufferError:  # a read its budget left behind still holds this one
                pass
        for workload, conc in points:
            name = f"{workload['id']}/c{conc}"
            point = {
                "workload": workload["id"],
                "conc": conc,
                "status": "ok",
                "error": None,
                "started_at": utc_now(),
            }
            began = time.monotonic()
            if down is None and server.poll() is not None:
                down = f"server exited with code {server.returncode}"
            if down is not None:
                point.update(status="not-completed", error=down)
            else:
                print(f"[{utc_now()}] AKLR {mode} · {name}", flush=True)
                result = out / workload["id"] / f"c{conc}" / "result.json"
                result.parent.mkdir(parents=True, exist_ok=True)
                dry_run = result.parent / "dry-run" / "result.json"
                served = (base_url, recipe["served_model_name"], host["model_path"], workload, conc)
                try:
                    if workload["dry_run_prompts_per_conc"]:
                        dry_run.parent.mkdir(exist_ok=True)
                        code = client.run(
                            client.client_argv(*served, dry_run, dry_run=True),
                            host["inferencex"],
                            dry_run.parent / "client.log",
                            runtime["point_timeout_s"],
                        )
                        point["dry_run_s"] = round(time.monotonic() - began, 1)
                        if code:
                            raise RuntimeError(f"dry run client exited with code {code}")
                        completed = read_json(dry_run).get("completed")
                        if completed != client.dry_run_prompts(workload, conc):
                            raise ValueError(
                                f"dry run: {completed} of {client.dry_run_prompts(workload, conc)} requests completed"
                            )
                    code = client.run(
                        client.client_argv(*served, result),
                        host["inferencex"],
                        result.parent / "client.log",
                        runtime["point_timeout_s"],
                    )
                    if code:
                        raise RuntimeError(f"client exited with code {code}")
                    raw = read_json(result)
                    requests = client.num_prompts(workload, conc)
                    point.update(metrics_of(raw, recipe["gpus"], requests), raw=scalars(raw))
                except CleanupError:
                    raise
                except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                    point.update(status="failed", error=f"{type(error).__name__}: {error}"[:500])
            point["elapsed_s"] = round(time.monotonic() - began, 1)
            print(f"  -> {name} {point['status']} {point['error'] or ''}", flush=True)
            record["points"].append(point)
            save()
        return down
    finally:
        stop(server)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m e2e_perf.runtime", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="plan.json of one group")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hub", type=Path, default=os.environ.get("HF_HUB_CACHE"))
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    args = parser.parse_args(argv)
    out, work = args.out.resolve(), args.work.resolve()
    attempt_id = begin_attempt(out, {"schema": SCHEMA, "modes": {}})
    plan = read_json(args.plan)
    results = pending_results(
        plan,
        {
            "id": str(args.run_id),
            "attempt_id": attempt_id,
            "aklr_sha": aklr_sha(),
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
        execution, image_env = execution_identity(plan)
        hardware = observed_hardware()
        validate_hardware(hardware, plan["hardware"])
        model_path = snapshot(plan["weights"], Path(args.hub))
        run["weights"] = {**plan["weights"], "revision": model_path.name}
        # The servers inherit it: a draft model named without a revision resolves offline through the view.
        os.environ["HF_HUB_CACHE"] = str(hub_view(Path(args.hub), work / "hf-hub"))
        host = {
            "model_path": str(model_path),
            "inferencex": fetch(
                plan["client"]["repo"],
                plan["client"]["sha"],
                work / "inferencex",
                ("/inferencex-e2e/infx/",),
                "inferencex-e2e/infx",
            )
            / "inferencex-e2e",
            "image_env": image_env,
            "weights_mapped": [],
        }
        run.update(
            execution=execution, hardware=hardware, server_packages=server_packages(plan["framework"]["id"])
        )
    except (RuntimeError, FetchError, OSError, ValueError, KeyError, TypeError) as error:
        return fail(f"{type(error).__name__}: {error}")
    try:
        # as long as a server gets to become ready: past that the read is no help to it
        budget = plan["recipe"]["runtime"]["ready_timeout_s"]
        size, seconds, host["weights_mapped"] = read_into_page_cache(
            Path(host["model_path"]), budget_s=budget
        )
        stopped = f", stopped at its {budget} s" if seconds >= budget else ""
        print(
            f"read {size / 2**30:.1f} GiB of weights into the page cache in {seconds:.0f} s{stopped}",
            flush=True,
        )
    except OSError as error:  # the server reads them itself
        print(f"weights not read into the page cache: {error}", flush=True)
    for mode in MODES:
        try:
            run_mode(plan, mode, host, out / "attempts" / attempt_id / mode, results["modes"][mode], save)
        except (CleanupError, RuntimeError, OSError) as error:
            return fail(f"AKLR {mode}: {type(error).__name__}: {error}")
        save()
    run["completed"] = True
    down = [
        f"AKLR {mode}: {results['modes'][mode]['error']}" for mode in MODES if results["modes"][mode]["error"]
    ]
    run["error"] = "; ".join(down) or None
    save()
    points = [point for mode in MODES for point in results["modes"][mode]["points"]]
    ok = sum(point["status"] == "ok" for point in points)
    print(f"{ok}/{len(points)} measurement points ok; wrote {out / 'results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
