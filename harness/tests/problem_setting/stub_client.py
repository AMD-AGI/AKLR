# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A stand-in for the daily client in capture's tests, called with client_argv's arguments: it holds
--max-concurrency requests running on the stub server for 0.3 s (the daily point's dry and measured runs) or 3 s
(--stub-load-s: the capture's longer load and its waves), says its warm-ups are done, and writes its result as the client does (--stub-result:
a result file to copy instead, for a run but the longer load)."""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

argv = sys.argv[1:]


def arg(name: str) -> str:
    return argv[argv.index(name) + 1]


def load(n: int) -> None:
    request = urllib.request.Request(
        arg("--base-url") + "/stub/load", data=json.dumps({"running": n}).encode(), method="POST"
    )
    urllib.request.urlopen(request, timeout=10).read()


prompts, conc = int(arg("--num-prompts")), int(arg("--max-concurrency"))
long = Path(arg("--result-dir")).name != "dry-run" and arg("--result-filename") != "client.json"
load(conc)
if int(arg("--num-warmups")):
    print("Warmup completed.", flush=True)
time.sleep((float(arg("--stub-load-s")) if "--stub-load-s" in argv else 3) if long else 0.3)
load(0)
result = Path(arg("--result-dir")) / arg("--result-filename")
if "--stub-result" in argv and not long:
    shutil.copy(arg("--stub-result"), result)
else:
    result.write_text(json.dumps({"completed": prompts, "output_throughput": 1.0, "median_tpot_ms": 1.0}))
