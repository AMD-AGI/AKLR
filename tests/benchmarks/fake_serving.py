# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A fake `sglang` server, InferenceX client and GPU host, so that the benchmark runtimes run without a GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Records its arguments and environment, answers what the runtimes ask of SGLang, and logs an op's dispatch when
# AKLR_TRACE is on. FAKE_SERVER (JSON, in the recipe's environment) says how it misbehaves.
SERVER = """#!{python}
import glob, gzip, http.server, json, os, sys
from pathlib import Path

options = json.loads(os.environ.get("FAKE_SERVER", "{{}}"))
with open("{starts}", "a") as log:
    log.write(json.dumps({{"argv": ["sglang", *sys.argv[1:]], "env": dict(os.environ)}}) + "\\n")
if options.get("exit"):
    sys.exit(options["exit"])
if os.environ.get("AKLR_TRACE") == "all":
    for line in options.get("trace", []):
        print(line, flush=True)
if "--enable-profile-cuda-graph" in sys.argv:
    graphs = Path(os.environ["SGLANG_TORCH_PROFILER_DIR"], "graph_capture_profile")
    graphs.mkdir(parents=True)
    (graphs / "DecodeCudaGraphRunner_bs_1_rank0.json.gz").write_bytes(gzip.compress(b"{{}}"))


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # Requests wait to be prefilled until something was captured.
        waiting = 0 if glob.glob(os.environ.get("SGLANG_TORCH_PROFILER_DIR", "") + "/*-TP-*") else 1
        load = {{"num_running_reqs": options.get("running", 48), "num_waiting_reqs": waiting}}
        loads = {{"loads": [load]}}
        self.answer(200, loads if self.path.startswith("/v1/loads") else {{}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{{}}")
        with open("{posts}", "a") as log:
            log.write(json.dumps({{"path": self.path, "body": body}}) + "\\n")
        if self.headers.get("Authorization") != "Bearer " + os.environ.get("SGLANG_ADMIN_API_KEY", ""):
            # SGLang's profiler takes only its admin key, and refuses everyone when it was started without one.
            return self.answer(403, {{}})
        if self.path == "/start_profile":
            step = "EXTEND" if body["profile_id"] == "prefill" else "DECODE"
            for rank in range(4):
                events = [f'"cat": "user_annotation", "name": "step[{{step}} bs=48]"'] * body["num_steps"]
                events += ['"cat": "kernel", "name": "gemm"'] * options.get("kernels", 3)
                path = Path(body["output_dir"], f"{{body['profile_id']}}-TP-{{rank}}.trace.json.gz")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(gzip.compress("\\n".join(events).encode()))
        # As SGLang answers when num_steps has already ended the profile.
        self.answer(500 if self.path == "/stop_profile" else 200, {{}})

    def answer(self, status, body):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# Writes the result of the nth call from the "results" list beside it (the last one repeats).
CLIENT = """
import json, sys, time
from pathlib import Path

def option(name):
    return sys.argv[sys.argv.index(name) + 1]

here = Path(__file__).parent
with open(here / "calls", "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
print("Starting main benchmark run...", flush=True)
settings = json.loads((here / "settings.json").read_text())
is_dry_run = Path(option("--result-dir")).name == "dry-run"
if not is_dry_run:
    time.sleep(settings["point_s"])
measured = here / "measured"
index = len(measured.read_text()) if measured.exists() else 0
values = settings["results"][min(index, len(settings["results"]) - 1)]
if not is_dry_run:
    measured.write_text("x" * (index + 1))
result = {"completed": int(option("--num-prompts")), "p90_ttft_ms": 500.0, "p90_tpot_ms": 20.0, "itls": [1]}
if not is_dry_run:
    result.update(values)
Path(option("--result-dir"), option("--result-filename")).write_text(json.dumps(result))
"""


class FakeHost:
    """What the fake processes recorded, and the settings of the next ones."""

    def __init__(self, root: Path):
        self.root = root
        self.hub = root / "hub"
        self.client = root / "inferencex"
        self.package = self.client / "inferencex-e2e" / "infx" / "bench_serving"

    def set_client(self, *results: dict, point_s: float = 0) -> None:
        settings = {"results": results or [{"total_token_throughput": 4000.0}], "point_s": point_s}
        (self.package / "settings.json").write_text(json.dumps(settings))

    def _records(self, path: Path) -> list:
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    @property
    def servers(self) -> list[dict]:
        return self._records(self.root / "starts")

    @property
    def posts(self) -> list[dict]:
        return self._records(self.root / "posts")

    @property
    def client_calls(self) -> list[list[str]]:
        return self._records(self.package / "calls")


def install(root: Path, monkeypatch, repo: str = "deepseek-ai/DeepSeek-V4.1-Flash") -> FakeHost:
    """Put the fakes in place of `sglang`, InferenceX, the GPUs and the image's inspection."""
    from e2e_perf import runtime

    host = FakeHost(root)
    snapshot = host.hub / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "weights.safetensors").write_bytes(b"weights")
    host.package.mkdir(parents=True)
    (host.package.parent / "__init__.py").touch()
    (host.package / "__init__.py").touch()
    (host.package / "benchmark_serving.py").write_text(CLIENT)
    host.set_client()
    binaries = root / "bin"
    binaries.mkdir()
    server = binaries / "sglang"
    server.write_text(SERVER.format(python=sys.executable, starts=root / "starts", posts=root / "posts"))
    server.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries), prepend=":")
    monkeypatch.setenv("HF_HUB_CACHE", str(host.hub))
    monkeypatch.setattr(runtime, "wait_gpus_idle", lambda: 0)
    monkeypatch.setattr(runtime, "observed_hardware", lambda: {"devices": [{"name": "MI355X"}]})
    monkeypatch.setattr(runtime, "validate_hardware", lambda observed, expected: None)
    monkeypatch.setattr(
        runtime, "execution_identity", lambda plan: ({"image_id": "sha256:1"}, {"FROM_IMAGE": "1"})
    )
    monkeypatch.setattr(runtime, "server_packages", lambda framework: {framework: "1.0.0"})
    monkeypatch.setattr(runtime, "fetch", lambda *args: host.client)
    return host
