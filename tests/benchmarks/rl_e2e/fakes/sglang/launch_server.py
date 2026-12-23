# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`python -m sglang.launch_server` for the tests: an HTTP server on a CPU with a rollout engine's endpoints and
the lines AKLR logs at start-up, whose speed the environment sets.

    FAKE_MS_PER_STEP     one decode step, milliseconds (default 0.4)
    FAKE_PREFILL_TOK_S   prefill throughput, tokens a second (default 4e6)
    FAKE_NOISE_PCT       each server's speed is drawn once, this many percent around the nominal (default 0)
    FAKE_SEED            seed of that draw; the server's pid is mixed in unless FAKE_SEED_EXACT=1
    FAKE_OVERLAY_SPEEDUP a server started with AKLR_MEASURED_DIR is this many times faster at decode (default 1)
    FAKE_STARTUP_S       seconds until /health_generate answers 200 (default 0.1)
    FAKE_MODEL_PATH      what /get_model_info says the server serves (default: its --model-path)
    FAKE_FAIL            "start": exit 3 before listening; "generate": answer 500 to /generate
    FAKE_TARGET_LINES    a file whose lines a traced server (AKLR_TRACE) started with AKLR_MEASURED_DIR logs:
                         `[aklr op] ...`; FAKE_TARGET_LINES_NO_OVERLAY is the same for one started without it

A batch's requests arrive together and sleep alike, as rows of one decode batch do: a request of n new tokens
after a prompt of p tokens takes p / FAKE_PREFILL_TOK_S + n * FAKE_MS_PER_STEP / 1000 seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path")
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--host", default="127.0.0.1")
    args, _ = parser.parse_known_args()
    env = os.environ
    if env.get("FAKE_FAIL") == "start":
        print(
            "Traceback (most recent call last):\nRuntimeError: the fake server was told to fail", flush=True
        )
        return 3
    seed = int(env.get("FAKE_SEED", "0"))
    rng = random.Random(seed if env.get("FAKE_SEED_EXACT") == "1" else seed * 1000003 + os.getpid())
    speed = 1.0 + rng.gauss(0.0, float(env.get("FAKE_NOISE_PCT", "0")) / 100.0)
    if env.get("AKLR_MEASURED_DIR"):
        speed *= float(env.get("FAKE_OVERLAY_SPEEDUP", "1"))
    step_s = float(env.get("FAKE_MS_PER_STEP", "0.4")) / 1000.0 / speed
    prefill_tok_s = float(env.get("FAKE_PREFILL_TOK_S", "4e6")) * speed
    ready_at = time.time() + float(env.get("FAKE_STARTUP_S", "0.1"))
    pid = os.getpid()

    if "aklr" in env.get("SGLANG_PLUGINS", "").split(",") and env.get("AKLR_SGLANG_PLUGIN") == "1":
        import importlib.util

        if importlib.util.find_spec("aklr") is None:
            print(
                "Traceback (most recent call last):\nModuleNotFoundError: No module named 'aklr'", flush=True
            )
            return 3
        print("aklr hooks 8 sglang functions on sglang 1.0.1.dev99", flush=True)
        print(f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid={pid} "
              "targets=fake", flush=True)  # fmt: skip
        # FAKE_TARGET_LINES_NO_OVERLAY: the lines of a traced server started without AKLR_MEASURED_DIR
        traced_lines = env.get(
            "FAKE_TARGET_LINES" if env.get("AKLR_MEASURED_DIR") else "FAKE_TARGET_LINES_NO_OVERLAY"
        )
        if env.get("AKLR_TRACE") and traced_lines:
            with open(traced_lines) as lines:
                for line in lines:
                    print(line.rstrip("\n").replace("{pid}", str(pid)), flush=True)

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
            if self.path.startswith("/model_info"):
                return self.reply(404, {})  # as a server that has only the older name
            if self.path.startswith("/get_model_info"):
                return self.reply(200, {"model_path": env.get("FAKE_MODEL_PATH", args.model_path)})
            ready = time.time() >= ready_at
            self.reply(200 if ready else 503, {"ready": ready})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path.startswith("/start_profile"):
                # as SGLang's profiler: a chrome trace in output_dir once the window closes (FAKE_PROFILE=fail: 500;
                # FAKE_PROFILE=empty: a trace without a GPU kernel event)
                if env.get("FAKE_PROFILE") == "fail":
                    return self.reply(500, {"error": "the fake server was told to refuse a profile"})
                kernels = [] if env.get("FAKE_PROFILE") == "empty" else [
                    {"ph": "X", "cat": "kernel", "name": name, "ts": 1000 + 50 * i, "dur": dur, "pid": 0, "tid": 7,
                     "args": {"correlation": i}}
                    for i, (name, dur) in enumerate([("Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x16", 40.0),
                                                     ("fused_moe_bf16_kernel", 30.0), ("gdn_decode_kernel", 20.0)] * 10)
                ]  # fmt: skip
                os.makedirs(payload["output_dir"], exist_ok=True)
                name = f"{payload.get('profile_prefix', 'profile')}-{int(time.time() * 1000)}-TP-0.trace.json"
                with open(os.path.join(payload["output_dir"], name), "w") as trace:
                    json.dump({"traceEvents": [{"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 990, "dur": 5,
                                                "pid": 1, "tid": 1}, *kernels]}, trace)  # fmt: skip
                return self.reply(200, {"success": True})
            if not self.path.startswith("/generate"):
                return self.reply(200, {})
            if env.get("FAKE_FAIL") == "generate":
                return self.reply(500, {"error": "the fake server was told to fail"})
            prompt = len(payload.get("input_ids", []))
            new = int(payload.get("sampling_params", {}).get("max_new_tokens", 1))
            time.sleep(prompt / prefill_tok_s + new * step_s)
            experts = "A" * (64 * (prompt + new)) if payload.get("return_routed_experts") else None
            self.reply(200, {"text": "", "meta_info": {"routed_experts": experts, "prompt_tokens": prompt,
                                                        "completion_tokens": new, "cached_tokens": 0}})  # fmt: skip

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.request_queue_size = 256
    print(f"fake sglang server pid={pid} port={args.port} step_s={step_s:.6f}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
