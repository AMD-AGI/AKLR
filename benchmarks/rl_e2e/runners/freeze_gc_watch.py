#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Post /freeze_gc to each rollout engine of a Miles run once it is ready, one JSON line an engine to --out.

    freeze_gc_watch.py --log <run>.log --out freeze_gc.jsonl

Miles starts its engines with --skip-server-warmup. SGLang then posts /freeze_gc to itself from a thread that can lose
the race with its own socket bind ("post-warmup freeze_gc failed"), which leaves the engine's GC unfrozen.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

ENGINES = 4
TIMEOUT_S = 3600.0
POLL_S = 2.0
HOST = re.compile(r"--host[ =']+([\w.\-]+)")
PORT = re.compile(r"--port[ =']+(\d+)")


def engines_of(text: str) -> list[tuple[str, int]]:
    """The rollout engines' (host, port), in the order Miles launched them."""
    found: list[tuple[str, int]] = []
    for line in text.splitlines():
        _, launched, arguments = line.partition("sglang.launch_server")
        host, port = HOST.search(arguments), PORT.search(arguments)
        if launched and host and port and (host[1], int(port[1])) not in found:
            found.append((host[1], int(port[1])))
    return found


def call(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, str]:
    """GET, or POST with a payload: (status, reply), status -1 where the engine did not answer."""
    request = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})  # fmt: skip
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode(errors="replace")[:300]
    except OSError as error:
        return -1, repr(error)[:300]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    done: set[tuple[str, int]] = set()
    while len(done) < ENGINES and time.time() - started < TIMEOUT_S:
        for host, port in engines_of(args.log.read_text(errors="replace")):
            if (host, port) in done or call(f"http://{host}:{port}/health", timeout=10)[0] != 200:
                continue
            ready_s = round(time.time() - started, 1)
            status, reply = call(f"http://{host}:{port}/freeze_gc", {})
            done.add((host, port))
            row = {
                "host": host,
                "port": port,
                "ready_s": ready_s,
                "freeze_gc_status": status,
                "freeze_gc_reply": reply,
            }
            with args.out.open("a") as out:
                out.write(json.dumps(row) + "\n")
        time.sleep(POLL_S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
