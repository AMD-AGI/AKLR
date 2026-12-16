"""rocprof_trace.py <kernel_trace.csv> <out prefix> [--tokens N] [--rows-from KERNEL:LANES] [--step-kernel NAME]: one
rank's rocprofv3 --kernel-trace CSV of a vLLM server as torch-profiler-shaped JSON (one .json.gz per collection
window) that op_census.trace / fuse_kernel can read.

A vLLM image whose torch profiler records no GPU activity (ROCm 10, torch 2.13) is traced by rocprof. This adds what
fuse_kernel needs and rocprof does not have:
- a step span per step, cut at --step-kernel (vLLM's `_prepare_pos_seq_lens_kernel`, once a step), named as vLLM
  names it: `execute_context_<cr>(<ct>)_generation_<gr>(<gt>)`. Rows come from --rows-from's grid (LANES a row: a
  model's kernel that runs once a step with a lane group per row) or, where it is not given or not served, --tokens
  x (requests) from the step kernel's grid (256 a request, plus 256); a step with a kernel whose name has `prefill`
  is a context step (rows unknown: 1 request, 0 tokens). Requests = rows / --tokens (the verify's tokens a request:
  the draft's plus 1; 1 without speculative decoding).
- one marker runtime call per step (name `rocprof_step`, not a graph launch: the host's time is not in the CSV), with
  every kernel of the step correlated to it.
Kernel names are cut at the first '(' (template arguments kept). A model's values are on its page
(references/models/).
"""

import argparse
import csv
import gzip
import json
import re


def short(n):
    return re.sub(r"\(.*", "", n)


def main(path, prefix, tokens=1, rows_from=None, step_kernel="_prepare_pos_seq_lens_kernel"):
    rows_kernel, lanes = (
        (rows_from.rsplit(":", 1)[0], int(rows_from.rsplit(":", 1)[1])) if rows_from else (None, 0)
    )
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            rows.append((s, e, r["Kernel_Name"], int(r.get("Grid_Size_X") or 0), r.get("Queue_Id") or "0"))
    rows.sort()
    wins, cur = [], [rows[0]]
    for r in rows[1:]:
        if r[0] - max(x[1] for x in cur[-50:]) > 30e9:
            wins.append(cur)
            cur = []
        cur.append(r)
    wins.append(cur)
    for wi, w in enumerate(wins):
        t0 = 0  # absolute: ranks of one node share the clock (pace aligns them)
        steps, cur = [], []
        for r in w:
            if step_kernel in r[2] and cur:
                steps.append(cur)
                cur = []
            cur.append(r)
        steps.append(cur)
        steps = steps[1:-1]  # whole steps only
        ev = []
        nd = 0
        for i, st in enumerate(steps):
            ts = (st[0][0] - t0) / 1e3
            end = (max(x[1] for x in st) - t0) / 1e3
            if any("prefill" in x[2] for x in st):
                name = "execute_context_1(0)_generation_0(0)"
            else:
                g = [x[3] // lanes for x in st if x[2].startswith(rows_kernel)] if rows_kernel else []
                g = g or [tokens * (x[3] // 256 - 1) for x in st if step_kernel in x[2]]
                rows_ = g[0] if g else 0
                name = f"execute_context_0(0)_generation_{max(rows_ // tokens, 1) if rows_ else 0}({rows_})"
                nd += 1
            ev.append(
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": name,
                    "pid": 1,
                    "tid": 1,
                    "ts": ts,
                    "dur": end - ts,
                }
            )
            ev.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "rocprof_step",
                    "pid": 1,
                    "tid": 1,
                    "ts": ts,
                    "dur": 0.0,
                    "args": {"correlation": i},
                }
            )
            for s, e, n, _g, q in st:
                ev.append(
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": short(n),
                        "pid": 0,
                        "tid": int(q) if str(q).isdigit() else 0,
                        "ts": (s - t0) / 1e3,
                        "dur": (e - s) / 1e3,
                        "args": {"correlation": i},
                    }
                )
        out = f"{prefix}_w{wi}.json.gz"
        with gzip.open(out, "wt") as f:
            json.dump({"traceEvents": ev}, f)
        print(f"{out}: {len(steps)} steps ({nd} without prefill), {sum(len(s) for s in steps)} kernels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("prefix")
    ap.add_argument(
        "--tokens", type=int, default=1, help="the verify's tokens a request (the draft's plus 1)"
    )
    ap.add_argument("--rows-from", help="KERNEL:LANES, a kernel once a step whose grid is LANES a row")
    ap.add_argument(
        "--step-kernel", default="_prepare_pos_seq_lens_kernel", help="the kernel that starts a step"
    )
    a = ap.parse_args()
    main(a.csv, a.prefix, a.tokens, a.rows_from, a.step_kernel)
