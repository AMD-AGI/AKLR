#!/usr/bin/env python3
"""niah_eval.py [--port P | --cmd-json server_cmd.json] --model NAME --data niah8k.jsonl [--par 16] [--out file]: score make_niah.py's
set against an OpenAI-compatible /v1/completions server: greedy, 128 new tokens, a prompt scores the share of its
answers found verbatim in the completion (RULER's string_match_all). Prints each task's score and the mean."""

import argparse
import json
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int)
    p.add_argument("--cmd-json")
    p.add_argument("--data", required=True)
    p.add_argument("--par", type=int, default=16)
    p.add_argument("--model", required=True, help="the served model name")
    p.add_argument("--out")
    a = p.parse_args()
    port = a.port
    if port is None:
        cmd = json.load(open(a.cmd_json))
        cmd = cmd.get("command", cmd) if isinstance(cmd, dict) else cmd
        port = int(cmd[cmd.index("--port") + 1])
    rows = [json.loads(x) for x in open(a.data)]
    url = f"http://127.0.0.1:{port}/v1/completions"

    def one(row):
        body = {"model": a.model, "prompt": row["prompt"], "max_tokens": 128, "temperature": 0}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read())
        return out["choices"][0]["text"], (out.get("usage") or {}).get("prompt_tokens", 0)

    t0 = time.time()
    with ThreadPoolExecutor(a.par) as ex:
        outs = list(ex.map(one, rows))
    lat = time.time() - t0
    by = defaultdict(list)
    detail = []
    for row, (text, ptok) in zip(rows, outs):
        s = sum(ans in text for ans in row["answers"]) / len(row["answers"])
        by[row["task"]].append(s)
        detail.append(
            {"task": row["task"], "score": s, "answers": row["answers"], "out": text, "prompt_tokens": ptok}
        )
    tasks = {t: 100 * sum(v) / len(v) for t, v in sorted(by.items())}
    ptoks = sorted(d["prompt_tokens"] for d in detail)
    msg = (
        "Score: "
        + " ".join(f"{t} {s:.1f}" for t, s in tasks.items())
        + f" mean {sum(tasks.values()) / len(tasks):.1f} | prompts {len(rows)}, prompt tokens median {ptoks[len(ptoks) // 2]}"
        + f" | Latency: {lat:.1f} s"
    )
    print(msg, flush=True)
    if a.out:
        Path(a.out).write_text(msg + "\n" + json.dumps(detail))


if __name__ == "__main__":
    main()
