# SPDX-License-Identifier: MIT
"""Measure one group in its container: AKLR off, then on, each mode one server running every workload point."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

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


class Server(NamedTuple):
    process: subprocess.Popen
    base_url: str


def start(command: list[str], env: dict[str, str], host: dict, log: Path, cwd: Path | None = None) -> Server:
    """Wait for idle GPUs, then start a recipe's command on a free port, with env over the image's defaults."""
    waited = wait_gpus_idle()
    if waited >= 1:
        print(f"  waited {waited:.0f} s for GPU VRAM to reach 0%", flush=True)
    port = available_port()
    if not port_free(port):
        raise RuntimeError(f"port {port} is already in use")
    placeholders = {"${E2E_MODEL_PATH}": host["model_path"], "${E2E_PORT}": str(port)}
    process = start_server(
        [placeholders.get(arg, arg) for arg in command],
        {**execution_env(host["image_env"]), **env},
        log,
        cwd,
    )
    return Server(process, f"http://127.0.0.1:{port}")


def await_ready(server: Server, runtime: dict, host: dict) -> str | None:
    """Why the server did not become ready, None once it is; either way the weights' mappings are let go."""
    down = None
    try:
        wait_ready(server.base_url, server.process, runtime["ready_timeout_s"], runtime["poll_s"])
    except RuntimeError as error:
        down = f"server not ready: {error}"
    while host["weights_mapped"]:  # a server has loaded them, or will not
        try:
            host["weights_mapped"].pop().close()
        except BufferError:  # a read its budget left behind still holds this one
            pass
    return down


def client_target(plan: dict, server: Server, host: dict, workload: dict, conc: int) -> tuple:
    """The first arguments of client.client_argv."""
    return (server.base_url, plan["recipe"]["served_model_name"], host["model_path"], workload, conc)


def dry_run(
    plan: dict, server: Server, host: dict, workload: dict, conc: int, out: Path, record: dict
) -> None:
    """Send the point's unscored dry run, all of which must complete; record its seconds in ``record``."""
    began = time.monotonic()
    result = out / "dry-run" / "result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    code = client.run(
        client.client_argv(*client_target(plan, server, host, workload, conc), result, dry_run=True),
        host["inferencex"],
        result.parent / "client.log",
        plan["recipe"]["runtime"]["point_timeout_s"],
    )
    record["dry_run_s"] = round(time.monotonic() - began, 1)
    if code:
        raise RuntimeError(f"dry run client exited with code {code}")
    completed, expected = read_json(result).get("completed"), client.dry_run_prompts(workload, conc)
    if completed != expected:
        raise ValueError(f"dry run: {completed} of {expected} requests completed")


def measure_point(
    plan: dict, server: Server, host: dict, workload: dict, conc: int, out: Path, down: str | None
) -> dict:
    """The point's record: its metrics, or why it has none; ``down`` is why the server cannot be measured."""
    point = {
        "workload": workload["id"],
        "conc": conc,
        "status": "ok",
        "error": None,
        "started_at": utc_now(),
    }
    began = time.monotonic()
    if down is not None:
        point.update(status="not-completed", error=down)
    else:
        result = out / workload["id"] / f"c{conc}" / "result.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        try:
            if workload["dry_run_prompts_per_conc"]:
                dry_run(plan, server, host, workload, conc, result.parent, point)
            code = client.run(
                client.client_argv(*client_target(plan, server, host, workload, conc), result),
                host["inferencex"],
                result.parent / "client.log",
                plan["recipe"]["runtime"]["point_timeout_s"],
            )
            if code:
                raise RuntimeError(f"client exited with code {code}")
            raw = read_json(result)
            requests = client.num_prompts(workload, conc)
            point.update(metrics_of(raw, plan["recipe"]["gpus"], requests), raw=scalars(raw))
        except CleanupError:
            raise
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            point.update(status="failed", error=f"{type(error).__name__}: {error}"[:500])
    point["elapsed_s"] = round(time.monotonic() - began, 1)
    return point


def measure_points(
    plan: dict,
    server: Server,
    host: dict,
    out: Path,
    record: dict,
    save: Callable[[], None],
    label: str,
) -> None:
    """Run every workload point against one server; a dead server leaves the rest not completed."""
    down = await_ready(server, plan["recipe"]["runtime"], host)
    for workload in plan["workloads"]:
        for conc in workload["concurrency"]:
            name = f"{workload['id']}/c{conc}"
            if down is None and server.process.poll() is not None:
                down = f"server exited with code {server.process.returncode}"
            if down is None:
                print(f"[{utc_now()}] {label} · {name}", flush=True)
            point = measure_point(plan, server, host, workload, conc, out, down)
            print(f"  -> {name} {point['status']} {point['error'] or ''}", flush=True)
            record["points"].append(point)
            save()
    record["error"] = down


def run_mode(plan: dict, mode: str, host: dict, out: Path, record: dict, save: Callable[[], None]) -> None:
    """Start one server in an AKLR mode and run every workload point against it."""
    launch = plan["recipe"]["launch"]
    record["started_at"] = utc_now()
    out.mkdir(parents=True, exist_ok=True)
    env = {**launch["env"], **switches(plan["framework"]["id"], mode)}
    server = start(launch["command"], env, host, out / "server.log")
    try:
        measure_points(plan, server, host, out, record, save, f"AKLR {mode}")
    finally:
        stop(server.process)
        record["finished_at"] = utc_now()


def prepare_host(plan: dict, hub: Path | None, work: Path, run: dict) -> dict:
    """Verify the image and the GPUs, find the weights and fetch the client; ``run`` gets the identity of each."""
    if hub is None:
        raise RuntimeError("--hub or HF_HUB_CACHE must name the HF hub cache")
    execution, image_env = execution_identity(plan)
    hardware = observed_hardware()
    validate_hardware(hardware, plan["hardware"])
    model_path = snapshot(plan["weights"], Path(hub))
    run["weights"] = {**plan["weights"], "revision": model_path.name}
    # The servers inherit it: a draft model named without a revision resolves offline through the view.
    os.environ["HF_HUB_CACHE"] = str(hub_view(Path(hub), work / "hf-hub"))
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
    return host


def cache_weights(plan: dict, host: dict) -> None:
    """Read the weights into the page cache and keep them mapped until the first server is ready."""
    # as long as a server gets to become ready: past that the read is no help to it
    budget = plan["recipe"]["runtime"]["ready_timeout_s"]
    try:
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
        host = prepare_host(plan, args.hub, work, run)
    except (RuntimeError, FetchError, OSError, ValueError, KeyError, TypeError) as error:
        return fail(f"{type(error).__name__}: {error}")
    cache_weights(plan, host)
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
