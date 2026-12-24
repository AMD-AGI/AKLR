# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A set-problems run's GPU capture, in the point's serving image on its GPUs, AKLR installed as the daily e2e
installs it. Two servers of the point's trusted recipe, AKLR as the plan's mode:

  timing  the recipe as it serves (its graphs on). The daily client first measures the point as the daily e2e does
          (its dry run, then its requests: timing/client.json), then runs the same load longer; once the point's
          concurrency runs steadily, WINDOWS profiler windows of STEPS steps each open one after the other, the
          framework naming every step, no shapes: timing/traces/w<N>/, a trace a rank.
  shape   the recipe without graphs, the router's calls recorded (recorder/): w0 a wave of C requests' prefills and
          first decode steps with every op's input dims, w1 three decode steps of a second wave with Python stacks:
          shape/traces/w<N>/ and shape/calls/. Its times are no number. (A prefill's stacks are left out: a window
          over one 8K prefill with stacks did not export in 10 minutes.)

Then analyse sets the problems from them (result.json, problems/). capture.json records what ran: the image, the
packages, the hardware, the weights, each server's command and what the capture changed in the recipe, and why.

A framework is captured where FRAMEWORKS has its profiler's and gauges' endpoints and its router's function.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "benchmarks"))

from e2e_perf import client  # noqa: E402
from e2e_perf.runtime import switches  # noqa: E402
from utils.server import (  # noqa: E402
    available_port,
    execution_env,
    start_server,
    stop,
    wait_gpus_idle,
    wait_ready,
)

from . import weights  # noqa: E402

RECORDER = Path(__file__).resolve().parent / "recorder"
PASSES = ("timing", "shape")
WINDOWS, STEPS = 2, 256
SETTLE_S = 20  # after the load holds, before the first window
STEADY_S = 900  # for the load to hold, and for a wave to decode together
WINDOW_S = 1200  # for a window's traces, before /stop_profile ends it
EXPORT_S = 900  # for the traces after /stop_profile
DRAIN_S = 120
POLL_S = 2


def sglang_eager() -> list[str]:
    """SGLang 1.0 split --disable-cuda-graph into its two halves."""
    major = int(metadata.version("sglang").split(".")[0])
    return (
        ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        if major >= 1
        else ["--disable-cuda-graph"]
    )


FRAMEWORKS = {
    "sglang": {
        # SGLang 1.0 serves its admin endpoints (start_profile, stop_profile, abort_request) only to an admin key
        "admin_flag": "--admin-api-key",
        "metrics_flag": "--enable-metrics",
        "eager": sglang_eager,
        "profiler_env": "SGLANG_TORCH_PROFILER_DIR",
        "running": "sglang:num_running_reqs",
        "queued": "sglang:num_queue_reqs",
        # the router's arguments, and the weights the router's GEMM and the experts are given (op_census.problems reads
        # each by its function's name): how a weight is stored is a mark on its tensor, which no trace shows
        "calls": [
            "sglang.srt.layers.moe.topk:select_experts",
            "sglang.srt.layers.rocm_linear_utils:aiter_dsv3_router_gemm",
            "aiter.fused_moe:fused_moe",
        ],
    },
}


class CaptureError(RuntimeError):
    """A pass could not capture what the census needs."""


def http(
    base: str, path: str, key: str | None, body: dict | None = None, timeout: float = 600
) -> tuple[int, str]:
    request = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        method="GET" if body is None else "POST",
    )
    request.add_header("Content-Type", "application/json")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")
    except OSError as error:
        return 0, str(error)


class Run:
    """One capture: the plan, the paths, the server's identity and the events it logs."""

    def __init__(
        self, plan: dict, out: Path, model_path: Path, inferencex: Path, image_env: dict, repo: Path = REPO
    ):
        self.plan, self.out, self.model_path, self.inferencex = plan, out, model_path, inferencex
        self.image_env = image_env
        self.framework = FRAMEWORKS[plan["point"]["framework"]["id"]]
        recipe_path = repo / plan["point"]["recipe"]
        self.recipe = json.loads(recipe_path.read_text())
        self.ranks = plan["point"]["gpus"]
        self.key = secrets.token_hex(16)  # the admin key of this run's servers, on the pod's localhost alone
        self.servers: dict[str, dict] = {}
        self.events = None
        self.base = ""

    def event(self, kind: str, **fields) -> None:
        self.events.write(json.dumps({"t": round(time.time(), 3), "event": kind, **fields}) + "\n")
        self.events.flush()
        print(f"[{time.strftime('%H:%M:%S')}] {kind} {json.dumps(fields)[:300]}", flush=True)

    def gauges(self) -> dict[str, float]:
        code, text = http(self.base, "/metrics", None, timeout=10)
        out: dict[str, float] = {}
        for name in (self.framework["running"], self.framework["queued"]):
            for value in re.findall(
                rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+(\S+)", text if code == 200 else "", re.M
            ):
                out[name] = out.get(name, 0.0) + float(value)
        return out

    @contextmanager
    def server(self, name: str, eager: bool, env: dict[str, str]):
        """The recipe's server, AKLR as the plan's mode, profiling allowed; `eager`: without graphs."""
        recipe, out = self.recipe, self.out / name
        out.mkdir(parents=True, exist_ok=True)
        port = available_port()
        self.base = f"http://127.0.0.1:{port}"
        fill = {"${E2E_MODEL_PATH}": str(self.model_path), "${E2E_PORT}": str(port)}
        command = [fill.get(arg, arg) for arg in recipe["launch"]["command"]]
        changes = [
            [self.framework["admin_flag"], "<this run's key>", "the profiler's endpoints are an admin's"]
        ]
        command += [self.framework["admin_flag"], self.key]
        if self.framework["metrics_flag"] not in command:
            command.append(self.framework["metrics_flag"])
            changes.append(
                [self.framework["metrics_flag"], None, "the load is read from the server's gauges"]
            )
        if eager:
            flags = self.framework["eager"]()
            command += flags
            changes.append([" ".join(flags), None, "shapes and calls reach Python only in eager steps"])
        base = {**execution_env(self.image_env), **recipe["launch"]["env"]}
        if "PYTHONPATH" in env and base.get("PYTHONPATH"):  # the image's own path stays behind the capture's
            env = env | {"PYTHONPATH": os.pathsep.join([env["PYTHONPATH"], base["PYTHONPATH"]])}
        environment = {
            **base,
            **switches(self.plan["point"]["framework"]["id"], self.plan["mode"]),
            self.framework["profiler_env"]: str(out / "profiles"),
            **env,
        }
        self.servers[name] = {
            "command": [arg if arg != self.key else "<redacted>" for arg in command],
            "changes": changes,
            "env": {k: v for k, v in environment.items() if k not in self.image_env},
        }
        waited = wait_gpus_idle()
        began = time.monotonic()
        server = start_server(command, environment, out / "server.log")
        try:
            wait_ready(self.base, server, recipe["runtime"]["ready_timeout_s"], recipe["runtime"]["poll_s"])
            self.servers[name] |= {
                "gpus_idle_wait_s": round(waited),
                "ready_s": round(time.monotonic() - began),
            }
            self.event("server_ready", server=name, seconds=self.servers[name]["ready_s"])
            yield server
        finally:
            stop(server)
            self.event("server_stopped", server=name)

    def client(self, workload: dict, conc: int, result: Path) -> subprocess.Popen:
        """The daily client on `workload` at `conc`, in its own process group, its log beside its result."""
        result.parent.mkdir(parents=True, exist_ok=True)
        argv = client.client_argv(
            self.base, self.recipe["served_model_name"], str(self.model_path), workload, conc, result
        )
        with (result.parent / "client.log").open("ab") as log:
            return subprocess.Popen(
                argv,
                cwd=self.inferencex,
                env={**execution_env(), "PYTHONPATH": str(self.inferencex), "PYTHONUNBUFFERED": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    def drain(self, load: subprocess.Popen | None = None) -> None:
        """End the load: the client, then the requests it leaves running (a closed connection does not abort them)."""
        if load is not None and load.poll() is None:
            os.killpg(load.pid, signal.SIGTERM)
            try:
                load.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(load.pid, signal.SIGKILL)
                load.wait(timeout=30)
        http(self.base, "/abort_request", self.key, {"abort_all": True}, timeout=30)
        deadline = time.monotonic() + DRAIN_S
        while time.monotonic() < deadline:
            g = self.gauges()
            if not g.get(self.framework["running"]) and not g.get(self.framework["queued"]):
                return
            time.sleep(POLL_S)
        self.event("not_drained", gauges=self.gauges())

    def traces(self, wdir: Path) -> list[Path]:
        """The window's traces once one a rank is whole (gzip reads to the end), else none."""
        files = (
            sorted(f for f in wdir.iterdir() if re.search(r"\.json(\.gz)?$", f.name)) if wdir.is_dir() else []
        )
        if len(files) < self.ranks:
            return []
        try:
            for f in files:
                if f.suffix == ".gz":
                    with gzip.open(f, "rb") as g:
                        while g.read(1 << 24):
                            pass
        except (OSError, EOFError):
            return []
        return files

    def window(
        self, wdir: Path, steps: int, shapes: bool, stack: bool, load: subprocess.Popen | None = None
    ) -> None:
        """Open a profiler window of `steps` steps and wait for its traces. A window short of its steps (its load
        ended first) is ended by /stop_profile, as is one not whole after WINDOW_S."""
        wdir.mkdir(parents=True, exist_ok=True)
        body = {
            "output_dir": str(wdir),
            "num_steps": steps,
            "activities": ["CPU", "GPU"],
            "with_stack": stack,
            "record_shapes": shapes,
            "profile_prefix": wdir.name,
            "detailed_annotations": True,
        }
        began = time.monotonic()
        code, text = http(self.base, "/start_profile", self.key, body, timeout=WINDOW_S)
        self.event("window_start", window=wdir.name, status=code, steps=steps, shapes=shapes, stack=stack)
        if code != 200:
            raise CaptureError(f"{wdir}: /start_profile answered {code}: {text[:300]}")
        ended = None
        while time.monotonic() - began < WINDOW_S and not (found := self.traces(wdir)):
            if load is not None and load.poll() is not None:
                ended = ended or time.monotonic()
                if time.monotonic() - ended > 30 * POLL_S:  # its load is done, the window short of its steps
                    break
            time.sleep(POLL_S)
        if not found:
            code, text = http(self.base, "/stop_profile", self.key, {}, timeout=EXPORT_S)
            self.event("window_stopped", window=wdir.name, status=code, body=text[:200])
            deadline = time.monotonic() + EXPORT_S
            while time.monotonic() < deadline and not (found := self.traces(wdir)):
                time.sleep(POLL_S)
        self.event(
            "window_done", window=wdir.name, traces=len(found), seconds=round(time.monotonic() - began)
        )
        if not found:
            raise CaptureError(f"{wdir}: no trace for each of {self.ranks} ranks")

    def steady(self, load: subprocess.Popen, log: Path, conc: int, warmups: bool, settle: bool) -> None:
        """Wait for the client's `warmups` to end (a window opened on them would close on an idle server), then for
        90% of `conc` requests to run five readings in a row, then SETTLE_S where `settle`, else with none queued (a
        wave decoding together)."""
        floor, held, began = math.ceil(0.9 * conc), 0, time.monotonic()
        while warmups and load.poll() is None and time.monotonic() - began < STEADY_S:
            if "Warmup completed" in log.read_text(errors="replace"):
                break
            time.sleep(POLL_S)
        while load.poll() is None and time.monotonic() - began < STEADY_S:
            g = self.gauges()
            holds = g.get(self.framework["running"], 0) >= floor and (
                settle or not g.get(self.framework["queued"])
            )
            held = held + 1 if holds else 0
            if held >= 5:
                self.event("steady", gauges=g)
                if settle:
                    time.sleep(SETTLE_S)
                return
            time.sleep(POLL_S)
        raise CaptureError(f"never {floor} of {conc} requests running steadily in {STEADY_S} s")

    def timing(self) -> None:
        plan, out = self.plan, self.out / "timing"
        workload, conc = plan["workload"], plan["concurrency"]
        with self.server("timing", eager=False, env={}):
            # the point as the daily e2e measures it, no profiler open: the comment's serving numbers
            self.measure(workload, conc, out)
            # the windows: the same load, twice the requests and seeds of its own, so it outlasts them
            longer = workload | {
                "num_prompts_per_conc": 2 * workload["num_prompts_per_conc"],
                "min_num_prompts": 2 * workload["min_num_prompts"],
                "seed": workload["seed"] + 104729,
            }
            log = out / "load" / "client.log"
            load = self.client(longer, conc, out / "load" / "result.json")
            try:
                self.steady(load, log, conc, warmups=longer["warmups_per_conc"] > 0, settle=True)
                for i in range(WINDOWS):
                    if load.poll() is not None:
                        raise CaptureError(f"the load ended before window w{i}")
                    self.window(out / "traces" / f"w{i}", STEPS, shapes=False, stack=False)
            finally:
                self.drain(load)

    def measure(self, workload: dict, conc: int, out: Path) -> None:
        """The daily e2e's point: its dry run, then its requests, each to the end (client.run)."""
        timeout = self.recipe["runtime"]["point_timeout_s"]
        served = (self.base, self.recipe["served_model_name"], str(self.model_path), workload, conc)
        runs = [(out / "dry-run" / "result.json", True)] if workload["dry_run_prompts_per_conc"] else []
        for result, dry_run in [*runs, (out / "client.json", False)]:
            result.parent.mkdir(parents=True, exist_ok=True)
            log = result.parent / ("client.log" if dry_run else "client.json.log")
            code = client.run(
                client.client_argv(*served, result, dry_run=dry_run), self.inferencex, log, timeout
            )
            self.event("dry_run" if dry_run else "measured", code=code)
            if code or not result.is_file():
                raise CaptureError(
                    f"the daily client's {'dry ' if dry_run else ''}run exited with code {code}"
                )

    def shape(self) -> None:
        out, conc = self.out / "shape", self.plan["concurrency"]
        armed = out / ".armed"
        armed.unlink(missing_ok=True)
        env = {
            "PYTHONPATH": str(RECORDER),
            "PS_CALLS": "|".join(self.framework["calls"]),
            "PS_CALLS_OUT": str(out / "calls"),
            "PS_CALLS_ARMED": str(armed),
        }
        wave = self.plan["workload"] | {
            "warmups_per_conc": 0,
            "num_prompts_per_conc": 1,
            "min_num_prompts": 1,
        }
        with self.server("shape", eager=True, env=env):
            armed.touch()  # the start's dummy batches are behind: the calls from here on are served ones
            self.servers["shape"]["changes"].append(
                [
                    "recorder/sitecustomize.py first on PYTHONPATH",
                    None,
                    "the router's calls, rank 0, eager steps",
                ]
            )
            # w0: the window first, then a wave of C requests: their prefills (however they batch) and decode steps
            # after them, every op's input dims
            load = self.client(
                wave | {"osl": 64, "seed": wave["seed"] + 7919}, conc, out / "wave0" / "result.json"
            )
            try:
                self.window(out / "traces" / "w0", conc + 12, shapes=True, stack=False, load=load)
            finally:
                self.drain(load)
            # w1: a second wave, once it decodes together: three steps with Python stacks (slow: few steps)
            load = self.client(
                wave | {"osl": 256, "seed": wave["seed"] + 15013}, conc, out / "wave1" / "result.json"
            )
            try:
                self.steady(load, out / "wave1" / "client.log", conc, warmups=False, settle=False)
                self.window(out / "traces" / "w1", 3, shapes=True, stack=True, load=load)
            finally:
                self.drain(load)


def providers(repo: Path, env: dict | None = None) -> dict[str, bool | None]:
    """Whether the served image imports each provider the checkout's schemas live in (aklr/plugins/<lib>/provider,
    served through <lib>.plugin): True, False, or None where the probe could not tell."""
    out = {}
    for d in sorted((repo / "aklr" / "plugins").glob("*/provider")):
        module = f"{d.parent.name}.plugin"
        # its library absent: no provider; its library failing to import: unknown
        probe = (
            "import importlib.util, sys\n"
            "try:\n    print(int(importlib.util.find_spec(sys.argv[1]) is not None))\n"
            "except ModuleNotFoundError:\n    print(0)\n"
        )
        try:
            done = subprocess.run(
                [sys.executable, "-c", probe, module], capture_output=True, text=True, timeout=600, env=env
            )
            out[module] = bool(int(done.stdout.strip().splitlines()[-1])) if done.returncode == 0 else None
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            out[module] = None
    return out


def traced(root: Path) -> list[dict]:
    """The traces a pass wrote: too large to leave the pod, each named by its size and digest."""
    import hashlib

    out = []
    for f in sorted(root.glob("traces/w*/*")):
        digest = hashlib.sha256()
        with f.open("rb") as data:
            while chunk := data.read(1 << 24):
                digest.update(chunk)
        out.append(
            {"file": str(f.relative_to(root)), "bytes": f.stat().st_size, "sha256": digest.hexdigest()}
        )
    return out


def capture(
    plan: dict,
    out: Path,
    work: Path,
    roots: list[str],
    manifest: dict,
    level: str,
    repo: Path = REPO,
    passes: tuple[str, ...] = PASSES,
) -> dict:
    """The passes of a ready plan into `out` (plan.json, timing/, shape/, capture.json): both, or the one an earlier
    capture of the same point lacks. The weights are the point's
    revision under the trusted `roots`, checked against its `manifest` to `level` (weights.resolve). capture.json
    says what was verified: the recipe, the image (where a registry inspection names it), the weights."""
    import hashlib

    from e2e_perf.utils import read_into_page_cache
    from utils.files import utc_now
    from utils.identity import observed_hardware, server_packages
    from utils.image import execution_identity, run_image, validate_hardware
    from utils.inferencex import fetch

    point, framework = plan["point"], plan["point"]["framework"]["id"]
    if plan.get("status") != "ready" or framework not in FRAMEWORKS:
        raise CaptureError(f"no capture for a {plan.get('status')} plan of framework {framework}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    record: dict = {"schema": "set-problems-capture/1", "started_at": utc_now(), "verified": {}}

    def save() -> None:
        record["finished_at"] = utc_now()
        (out / "capture.json").write_text(json.dumps(record, indent=1))

    try:
        recipe = repo / point["recipe"]
        if hashlib.sha256(recipe.read_bytes()).hexdigest() != point["recipe_sha256"]:
            raise CaptureError(f"{point['recipe']} is not the recipe the plan names")
        record["verified"]["recipe"] = point["recipe_sha256"]
        image = run_image(framework)
        if os.environ.get("AKLR_EXECUTION_FILE"):
            record["execution"], image_env = execution_identity({"image": {"run": image}})
            record["verified"]["image"] = record["execution"]["image_id"]
        else:  # a run off the pipeline: the image stack.json pins, as its runner pulled it
            record["execution"], image_env = {"image_reference": image}, {}
        record["hardware"] = observed_hardware()
        validate_hardware(record["hardware"], point["hardware"])
        pinned = point["weights"]
        if (manifest["repo"], manifest["revision"]) != (pinned["repo"], pinned.get("revision")):
            raise CaptureError(
                f"the manifest is of {manifest['repo']}@{manifest['revision']}, not the point's weights"
            )
        model_path, record["weights"] = weights.resolve(roots, manifest, level)
        save()
        if model_path is None:
            raise CaptureError(
                f"no trusted root holds {pinned['repo']}@{pinned['revision']} whole: see capture.json"
            )
        record["verified"]["weights"] = level
        record["packages"] = server_packages(framework)
        record["providers"] = providers(repo)
        inferencex = fetch(
            plan["client"]["repo"],
            plan["client"]["sha"],
            work / "inferencex",
            ("/inferencex-e2e/infx/",),
            "inferencex-e2e/infx",
        )
        save()
        budget = json.loads(recipe.read_text())["runtime"]["ready_timeout_s"]
        size, seconds, mapped = read_into_page_cache(model_path, budget_s=budget)
        record["page_cache"] = {"gib": round(size / 2**30, 1), "seconds": round(seconds)}
    except (CaptureError, RuntimeError, OSError, ValueError, KeyError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        save()
        return record
    run = Run(plan, out, model_path, inferencex / "inferencex-e2e", image_env, repo)
    record["passes"] = {}
    for name in passes:
        (out / name).mkdir(parents=True, exist_ok=True)
        with (out / name / "events.jsonl").open("a") as run.events:
            try:
                getattr(run, name)()
                record["passes"][name] = {"complete": True}
            except (CaptureError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                record["passes"][name] = {
                    "complete": False,
                    "error": f"{type(error).__name__}: {error}"[:1000],
                }
                run.event("pass_failed", error=record["passes"][name]["error"])
        if name == "timing":
            while mapped:  # its server has loaded them
                try:
                    mapped.pop().close()
                except BufferError:
                    pass
        record["passes"][name] |= {"server": run.servers.get(name), "traces": traced(out / name)}
        save()
    if "timing" not in passes:
        return record
    model = point["model"]["id"]
    (out / "timing" / "point.json").write_text(
        json.dumps(
            {
                "id": f"{model}-{plan['workload']['id']}-c{plan['concurrency']}-{plan['mode']}",
                "config_key": f"e2e_perf:{model}",
                "variant": f"{plan['workload']['id']}-{plan['mode']}",
                "gpus": point["gpus"],
                "row": {
                    "image": image,
                    "model": f"{point['weights']['repo']}@{point['weights'].get('revision')}",
                    "framework": framework,
                    "conc": plan["concurrency"],
                },
            },
            indent=1,
        )
    )
    save()
    return record


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="problem_setting capture", description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="the run's directory")
    ap.add_argument("--work", type=Path, required=True, help="the client's checkout goes here")
    ap.add_argument(
        "--weights-root",
        action="append",
        help="hub:<dir> or dir:<dir>, a trusted mount to look for the weights in, repeated; default hub:$HF_HUB_CACHE",
    )
    ap.add_argument(
        "--weights-manifest", type=Path, required=True, help="the revision's files (weights.manifest)"
    )
    ap.add_argument("--weights-check", choices=weights.LEVELS, default="content")
    ap.add_argument(
        "--only", choices=PASSES, help="one pass, to complete an earlier capture of the same point and image"
    )
    a = ap.parse_args(argv)
    roots = a.weights_root or (
        [f"hub:{os.environ['HF_HUB_CACHE']}"] if os.environ.get("HF_HUB_CACHE") else []
    )
    if not roots:
        ap.error("--weights-root or HF_HUB_CACHE names where the weights are")
    record = capture(
        json.loads(a.plan.read_text()),
        a.out.resolve(),
        a.work.resolve(),
        roots,
        json.loads(a.weights_manifest.read_text()),
        a.weights_check,
        passes=(a.only,) if a.only else PASSES,
    )
    passes = record.get("passes", {})
    print(f"{a.out}/capture.json: {record.get('error') or {k: v['complete'] for k, v in passes.items()}}")
    return 0 if passes and all(p["complete"] for p in passes.values()) else 1
