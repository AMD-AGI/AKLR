# SPDX-License-Identifier: MIT
"""Measure one group in its container: each side's AgentX point once, the baseline with AKLR off, then the AKLR
side with AKLR on, on its own server."""

from __future__ import annotations

import argparse
import copy
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

from agentx.runtime import check_draft_models, client_packages, host_settings, prepare_traces, run_point
from agentx.serving_config import selected_points
from agentx.utils import aklr_switches, read_json, sha256_json, utc_now, write_json
from e2e_perf.utils import read_into_page_cache, snapshot
from perf_utils.identity import aklr_sha, observed_hardware, server_packages, source_dirty
from perf_utils.image import ENVIRONMENT_POLICY, execution_identity, validate_hardware
from perf_utils.inferencex import FetchError

from mono.config import MODES, SCHEMA


def pending_results(plan: dict, run_fields: dict) -> dict:
    """Results with the plan's identity and no measurement, so a failure before measuring still names its group."""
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
            "duration_s": plan["duration_s"],
            **run_fields,
        },
        "sides": {
            side: {
                "mode": MODES[side],
                "switches": aklr_switches(framework, MODES[side]),
                "point": None,
                "started_at": None,
                "finished_at": None,
            }
            for side in plan["sides"]
        },
    }


def side_point(plan: dict, side: str) -> dict:
    """The side's one planned point, with AKLR's switches for its mode."""
    (point,) = selected_points(plan["serving"][side])
    point = copy.deepcopy(point)
    point["launch"]["env"].update(aklr_switches(plan["framework"]["id"], MODES[side]))
    return point


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mono.runtime", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="plan.json of one group")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hub", type=Path, default=os.environ.get("HF_HUB_CACHE"))
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    args = parser.parse_args(argv)
    out, work = args.out.resolve(), args.work.resolve()
    attempt_id = uuid.uuid4().hex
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
        points = {side: side_point(plan, side) for side in plan["sides"]}
        if args.hub is None:
            raise RuntimeError("--hub or HF_HUB_CACHE must name the HF hub cache")
        execution, image_env = execution_identity(plan["serving"]["aklr"])
        hardware = observed_hardware()
        validate_hardware(hardware, plan["hardware"])
        # The server and the client's tokenizer both read the pinned snapshot, whatever the hub's refs/main.
        model_path = snapshot(plan["weights"], Path(args.hub))
        host = host_settings(
            argparse.Namespace(work=work, model_path=str(model_path), duration=None), plan["serving"]["aklr"]
        )
        host["server_image_env"] = image_env
        check_draft_models(list(points.values()), Path(args.hub))
        print(f"[{utc_now()}] preparing the AgentX traces", flush=True)
        prepare_traces(host, list(points.values()), out / "prepare_traces.log")
        run.update(
            execution=execution,
            hardware=hardware,
            client_packages=client_packages(host),
            server_packages=server_packages(plan["framework"]["id"]),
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
    save()
    mapped = []
    try:
        # A server loads a cold checkpoint a few shards at a time; whole files read side by side are faster.
        budget = max(point["runtime"]["ready_timeout_s"] for point in points.values())
        size, seconds, mapped = read_into_page_cache(model_path, budget_s=budget)
        print(f"read {size / 2**30:.1f} GiB of weights into the page cache in {seconds:.0f} s", flush=True)
    except OSError as error:  # the server reads them itself
        print(f"weights not read into the page cache: {error}", flush=True)
    for side, point in points.items():
        record = results["sides"][side]
        record["started_at"] = utc_now()
        print(f"[{utc_now()}] {side} (AKLR {MODES[side]}) · {point['arm']} c{point['conc']}", flush=True)
        measured = run_point(point, out / "attempts" / attempt_id / side, host)
        measurement = {
            "environment_policy": ENVIRONMENT_POLICY,
            "server_image_env_sha256": execution["server_environment"]["defaults_sha256"],
            "weights": plan["weights"],
            "model_path": str(model_path),
            "launch": point["launch"],
            "client_env": {**point["client_env"], **host["client_env_overrides"]},
            "runtime": point["runtime"],
            "trace": point["trace"],
        }
        measured.update(measurement=measurement, measurement_sha256=sha256_json(measurement))
        record.update(point=measured, finished_at=utc_now())
        print(f"  -> {measured['status']} {measured.get('error') or ''}", flush=True)
        save()
        # The first server has loaded the weights; the mappings that kept them cached go.
        while mapped:
            try:
                mapped.pop().close()
            except BufferError:  # a read its budget left behind still holds this one
                pass
        if measured.get("cleanup_failed"):
            return fail(f"{side}: {measured['error']}")
    run["completed"] = True
    save()
    ok = [side for side, record in results["sides"].items() if record["point"]["status"] == "ok"]
    print(f"{len(ok)}/{len(points)} sides measured; wrote {out / 'results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
