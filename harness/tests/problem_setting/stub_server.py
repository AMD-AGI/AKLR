# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A stand-in serving framework for capture's tests: the endpoints a capture calls, CPU only.

    stub_server.py --port P --tensor-parallel-size N [--admin-api-key K] [anything else]

/health and /v1/models answer once it runs; /metrics gives the running requests the stub client posts to /stub/load
(and /abort_request clears); /start_profile, with the admin key, writes a trace a rank into its output_dir, copied
from STUB_TRACES/<pass>/<profile_prefix>/ where that holds them, else an empty one. With PS_CALLS set (the recorder
loaded) it copies STUB_CALLS's fk-calls documents into PS_CALLS_OUT, as served calls would leave them. It logs its argv, the environment a
capture sets and each profile request to STUB_LOG (JSON lines). STUB_REFUSE names a window it refuses, as
<pass>/<profile_prefix> (its output_dir is <run>/<pass>/traces/<prefix>).
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
ranks = int(argv[argv.index("--tensor-parallel-size") + 1])
key = argv[argv.index("--admin-api-key") + 1] if "--admin-api-key" in argv else None
state = {"running": 0}


def log(kind: str, **fields) -> None:
    with open(os.environ["STUB_LOG"], "a") as out:
        out.write(json.dumps({"kind": kind, **fields}) + "\n")


def profile(body: dict) -> None:
    out, prefix = Path(body["output_dir"]), body["profile_prefix"]
    source = Path(os.environ.get("STUB_TRACES", "/nonexistent")) / out.parent.parent.name / prefix
    out.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for f in sorted(source.iterdir()):
            shutil.copy(f, out / f.name)
        return
    for rank in range(ranks):
        with gzip.open(out / f"{prefix}-TP-{rank}.trace.json.gz", "wt") as f:
            json.dump({"traceEvents": []}, f)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def answer(self, code: int, text: str = "{}") -> None:
        self.send_response(code)
        self.end_headers()
        self.wfile.write(text.encode())

    def do_GET(self) -> None:
        if self.path == "/metrics":
            n = state["running"]
            self.answer(
                200, f'sglang:num_running_reqs{{tp_rank="0"}} {n}\nsglang:num_queue_reqs{{tp_rank="0"}} 0\n'
            )
        else:
            self.answer(200)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        admin = self.headers.get("Authorization") == f"Bearer {key}"
        if self.path == "/stub/load":
            state["running"] = body["running"]
            return self.answer(200)
        if self.path in ("/start_profile", "/stop_profile", "/abort_request"):
            log(self.path.strip("/"), body=body, admin=admin)
            if not admin:
                return self.answer(401, "admin key required")
            if self.path == "/abort_request":
                state["running"] = 0
            elif self.path == "/start_profile":
                window = f"{Path(body['output_dir']).parent.parent.name}/{body['profile_prefix']}"
                if window == os.environ.get("STUB_REFUSE"):
                    return self.answer(400, "refused")
                threading.Timer(0.2, profile, (body,)).start()
            return self.answer(200)
        self.answer(404)


log(
    "start",
    argv=argv,
    env={
        k: os.environ.get(k)
        for k in ("PS_CALLS", "PS_CALLS_ARMED", "PYTHONPATH", "SGLANG_TORCH_PROFILER_DIR", "AKLR_DISABLE")
    },
)
if os.environ.get("PS_CALLS") and os.environ.get("STUB_CALLS"):
    Path(os.environ["PS_CALLS_OUT"]).mkdir(parents=True, exist_ok=True)
    for f in Path(os.environ["STUB_CALLS"]).glob("*.calls.json"):
        shutil.copy(f, Path(os.environ["PS_CALLS_OUT"]) / f.name)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
