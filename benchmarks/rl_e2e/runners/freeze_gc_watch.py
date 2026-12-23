#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Post /freeze_gc to each rollout engine of a Miles run once it is ready, and log what it answered.

Miles starts its engines with --skip-server-warmup; SGLang then posts /freeze_gc to itself from a thread that can
lose the race with its own socket bind ("post-warmup freeze_gc failed"), leaving the engine's GC unfrozen. This
watcher reads the run log for each engine's launch line (`sglang.launch_server ... --host H ... --port P`), waits
for GET /health to answer 200, then POSTs /freeze_gc, and appends one JSON line per engine to --out:
host, port, seconds from --t0 to ready, the reply. It exits once --expected engines are done (or on --timeout).
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.request

LAUNCH = re.compile(r"sglang\.launch_server\b.*?--host[ =']+([\w.\-]+).*?--port[ =']+(\d+)")
LAUNCH_PORT_FIRST = re.compile(r"sglang\.launch_server\b.*?--port[ =']+(\d+).*?--host[ =']+([\w.\-]+)")


def call(method: str, url: str, timeout: float = 30.0) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=b"{}" if method == "POST" else None,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")[:200].strip()
    except Exception as e:  # reported, not raised
        return -1, repr(e)[:200]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--t0", type=float, default=time.time())
    p.add_argument("--expected", type=int, default=4)
    p.add_argument("--timeout", type=float, default=3600.0)
    a = p.parse_args()
    seen: set[tuple[str, str]] = set()
    done: list[dict] = []
    lock = threading.Lock()

    def engine(host: str, port: str) -> None:
        base = f"http://{host}:{port}"
        while time.time() - a.t0 < a.timeout:
            if call("GET", base + "/health", 10)[0] == 200:
                break
            time.sleep(2)
        ready = time.time()
        status, body = call("POST", base + "/freeze_gc", 120)
        row = {
            "host": host,
            "port": int(port),
            "ready_s_from_t0": round(ready - a.t0, 1),
            "freeze_gc_status": status,
            "freeze_gc_reply": body,
        }
        with lock:
            done.append(row)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"[freeze_gc_watch] {row}", flush=True)

    threads = []
    pos = 0
    while time.time() - a.t0 < a.timeout and len(done) < a.expected:
        try:
            with open(a.log, errors="replace") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
        except FileNotFoundError:
            chunk = ""
        for line in chunk.splitlines():
            if "launch_server" not in line:
                continue
            m = LAUNCH.search(line)
            hp = (m.group(1), m.group(2)) if m else None
            if hp is None:
                m = LAUNCH_PORT_FIRST.search(line)
                hp = (m.group(2), m.group(1)) if m else None
            if hp and hp not in seen:
                seen.add(hp)
                t = threading.Thread(target=engine, args=hp, daemon=True)
                t.start()
                threads.append(t)
        time.sleep(2)
    for t in threads:
        t.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
