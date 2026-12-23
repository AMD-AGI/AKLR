# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`python -m sglang.launch_server` for the tests: an HTTP server on a CPU with a rollout engine's endpoints and
the lines AKLR logs at start-up, whose speed the environment sets.

    FAKE_MS_PER_STEP      one decode step, milliseconds (default 0.4)
    FAKE_PREFILL_TOK_S    prefill throughput, tokens a second (default 4e6)
    FAKE_OVERLAY_SPEEDUP  a server started with AKLR_MEASURED_DIR decodes this many times faster (default 1)
    FAKE_MODEL_PATH       what /model_info says the server serves (default: its --model-path)
    FAKE_FAIL             "start": exit 3 before listening; "generate": answer 500 to /generate

A batch's requests arrive together and sleep alike, as rows of one decode batch do.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KERNELS = [("Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x16", 40.0), ("fused_moe_bf16_kernel", 30.0),
           ("gdn_decode_kernel", 20.0)] * 10  # fmt: skip


def write_trace(profile: dict) -> None:
    """A chrome trace as SGLang's profiler leaves one in output_dir when its window closes."""
    events = [{"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 990, "dur": 5, "pid": 1, "tid": 1}]
    events += [{"ph": "X", "cat": "kernel", "name": name, "ts": 1000 + 50 * i, "dur": dur, "pid": 0, "tid": 7,
                "args": {"correlation": i}} for i, (name, dur) in enumerate(KERNELS)]  # fmt: skip
    os.makedirs(profile["output_dir"], exist_ok=True)
    name = f"{profile.get('profile_prefix', 'profile')}-{int(time.time() * 1000)}-TP-0.trace.json"
    with open(os.path.join(profile["output_dir"], name), "w") as trace:
        json.dump({"traceEvents": events}, trace)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path")
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--host", default="127.0.0.1")
    args, _ = parser.parse_known_args()
    env = os.environ
    if env.get("FAKE_FAIL") == "start":
        print("RuntimeError: the fake server was told to fail", flush=True)
        return 3
    speedup = float(env.get("FAKE_OVERLAY_SPEEDUP", "1")) if env.get("AKLR_MEASURED_DIR") else 1.0
    step_s = float(env.get("FAKE_MS_PER_STEP", "0.4")) / 1000.0 / speedup
    prefill_tok_s = float(env.get("FAKE_PREFILL_TOK_S", "4e6"))

    if "aklr" in env.get("SGLANG_PLUGINS", "").split(",") and env.get("AKLR_SGLANG_PLUGIN") == "1":
        if importlib.util.find_spec("aklr") is None:
            print("ModuleNotFoundError: No module named 'aklr'", flush=True)
            return 3
        print("aklr hooks 8 sglang functions on sglang 1.0.1.dev99", flush=True)
        print(f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid={os.getpid()} "
              "targets=fake", flush=True)  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {"model_path": env.get("FAKE_MODEL_PATH", args.model_path)})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if self.path.startswith("/start_profile"):
                write_trace(payload)
            if not self.path.startswith("/generate"):
                return self.reply(200, {})
            if env.get("FAKE_FAIL") == "generate":
                return self.reply(500, {"error": "the fake server was told to fail"})
            prompt, new = len(payload["input_ids"]), payload["sampling_params"]["max_new_tokens"]
            time.sleep(prompt / prefill_tok_s + new * step_s)
            experts = "A" * (64 * (prompt + new)) if payload.get("return_routed_experts") else None
            self.reply(200, {"text": "", "meta_info": {"routed_experts": experts, "prompt_tokens": prompt,
                                                        "completion_tokens": new, "cached_tokens": 0}})  # fmt: skip

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.request_queue_size = 256
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
