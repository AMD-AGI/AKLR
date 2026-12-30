# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A census as Markdown: what was captured, the checks, then per phase the operator classes and every kernel."""

from __future__ import annotations

PHASE_ORDER = ("prefill", "decode", "mixed", "idle", "unknown", "(no step)", "(no launch record)")


def _f(x, nd=1):
    return "" if x is None else f"{x:.{nd}f}"


def markdown(c: dict, top: int = 30) -> str:
    p = c["point"]
    out = [f"# {p.get('id')}", "", "; ".join(f"{k}: {v}" for k, v in p.items() if k != "id"), ""]
    ch = c["checks"]
    out += [
        "## Capture and checks",
        "",
        f"- windows: {len(c['windows'])}; ranks per window: {ch['ranks']}; "
        f"GPU busy {100 * ch['busy_share']:.1f}% of the captured wall time",
        f"- activity outside every step: {100 * ch['no_step_share']:.2f}%; without a launch record: "
        f"{100 * ch['unmatched_share']:.2f}%; launched after a step's span (its tail): {100 * ch['tail_share']:.2f}%; "
        f"host-cache traffic before a prefill moved to it: {100 * ch['cache_traffic_moved_share']:.2f}%",
        "- rank spread of activity time within a window: "
        + (
            f"{100 * ch['rank_activity_spread']:.1f}%"
            if ch["rank_activity_spread"] is not None
            else "one rank"
        ),
        f"- steps with no GPU work recorded: {ch['steps_without_gpu_work'] or 'none'}",
        f"- CUDA-graph launches with none of their kernels recorded: "
        f"{100 * ch['graph_launches_without_kernels']:.1f}% of {ch['graph_launches']}"
        + (
            " - NOT A RESULT: the profiler missed whole graphs (ROCm graph packet capture)"
            if ch["graph_launches_without_kernels"] > 0.01
            else ""
        ),
        f"- steps after the profiler's last GPU record (its buffer filled; left out of every number): "
        f"{ch['steps_after_last_record']} ({100 * ch['steps_after_last_record_share']:.1f}% of the steps)",
        f"- GPU stalls left out (a call > 50x its kernel's median and > 1 s): {ch['stalls']}"
        + (
            f", {ch['stall_us_per_rank'] / 1e3:.0f} ms per rank: "
            + "; ".join(f"{x['name'][:40]} {x['us'] / 1e3:.0f} ms ({x['where']})" for x in c["stalls"][:5])
            if ch["stalls"]
            else ""
        ),
        "",
    ]
    out += [
        "## Phases",
        "",
        "| phase | steps | stages | median bs | tokens | ms per rank | ms per step | share |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    phases = sorted(
        c["phases"].items(), key=lambda kv: PHASE_ORDER.index(kv[0]) if kv[0] in PHASE_ORDER else 99
    )
    for ph, v in phases:
        st = ", ".join(f"{k} {n}" for k, n in sorted(v["stages"].items()))
        out.append(
            f"| {ph} | {v['steps']} | {st} | {_f(v['bs_median'], 0)} | {v['tokens']} | "
            f"{v['us_per_rank'] / 1e3:.2f} | {_f(v['us_per_step'] / 1e3 if v['us_per_step'] else None, 3)} | "
            f"{100 * v['share_of_all']:.1f}% |"
        )
    for ph, _ in phases:
        ops = [o for o in c["ops"] if o["phase"] == ph]
        out += [
            "",
            f"## {ph}: operator classes",
            "",
            "| class | kernels | calls/step | us/step | ms per rank | share of phase | share of all |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for o in ops:
            out.append(
                f"| {o['op_class']} | {o['distinct_kernels']} | {_f(o['calls_per_step'])} | "
                f"{_f(o['us_per_step'])} | {o['us_per_rank'] / 1e3:.2f} | {100 * o['share_of_phase']:.2f}% | "
                f"{100 * o['share_of_all']:.2f}% |"
            )
        ks = [k for k in c["kernels"] if k["phase"] == ph]
        out += [
            "",
            f"### {ph}: kernels ({len(ks)} distinct; top {min(top, len(ks))} by time, all in census.json)",
            "",
            "| share | class | calls/step | us/step | p50 us | kernel |",
            "|---:|---|---:|---:|---:|---|",
        ]
        for k in ks[:top]:
            out.append(
                f"| {100 * k['share_of_phase']:.2f}% | {k['op_class']} | {_f(k['calls_per_step'])} | "
                f"{_f(k['us_per_step'])} | {_f(k['p50_us'])} | `{k['name'][:150]}` |"
            )
    return "\n".join(out) + "\n"
