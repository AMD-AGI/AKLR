# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`python -m sglang.launch_server` for the tests: an HTTP server on a CPU with a rollout engine's endpoints. A decode
step takes a millisecond, a prefill 50 us a token; a batch's requests sleep together, as rows of one batch do."""

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--model-path")
parser.add_argument("--port", type=int)
args, _ = parser.parse_known_args()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"model_path": args.model_path})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if not self.path.startswith("/generate"):
            return self.reply({})
        prompt, new = len(payload["input_ids"]), payload["sampling_params"]["max_new_tokens"]
        time.sleep(prompt * 5e-5 + new * 1e-3)
        experts = "A" * (64 * (prompt + new)) if payload.get("return_routed_experts") else None
        self.reply({"text": "", "meta_info": {"routed_experts": experts, "prompt_tokens": prompt,
                                              "completion_tokens": new, "cached_tokens": 0}})  # fmt: skip


if os.environ.get("AKLR_SGLANG_PLUGIN") == "1":
    print(f"aklr hooks 8 sglang functions on sglang 1.0.1\naklr applied 9/9 sglang hooks on sglang 1.0.1; "
          f"role=scheduler pid={os.getpid()} targets=fake", flush=True)  # fmt: skip
ThreadingHTTPServer.daemon_threads, ThreadingHTTPServer.request_queue_size = True, 256
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
