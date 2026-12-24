# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What four rollout engines log, as gates/engine_log.py and gates/pair_verdict.py read it, whole unless told
otherwise, and the schema they serve."""

import json

from rl_e2e.gates.engine_log import REQUIRED_ROUTES
from rl_e2e.gates.verify_bench_contract import kernel_hash

MODEL = "qwen35-35b-a3b"
PIDS = (501, 502, 503, 504)
HOOKED = "aklr hooks 8 sglang functions on sglang 1.0.1"
# the schema the committed recipe registers, with a stand-in for its kernel
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
SOURCES = [{"path": "gemm.py", "content": "def gemm(): pass"}]
SOURCE = {"language": "flydsl", "entry_point": "gemm", "sources": SOURCES}
KERNEL = f"flydsl:gemm_n2048_k4096:{kernel_hash(SOURCE)[:12]}"


def schema(speedup: float | None = 1.5) -> str:
    """The registered schema's text, one of its two workloads measured; None: neither."""
    measured = {} if speedup is None else {"accuracy": "passed", "speedup": speedup}
    named = {"contract_id": "gemm@1.0", "name": "gemm_n2048_k4096"}
    return json.dumps(
        named | {"kernel": SOURCE, "workloads": [{"axes": {"m": 4}}, {"axes": {"m": 8}} | measured]}
    )


def recipe(registered: str = SCHEMA) -> str:
    """What a run is judged by in its checkout's recipe."""
    return json.dumps({"models": {MODEL: {"daily": {"expect_served": [registered]}}}})


def applied(pid: int, *, routes=REQUIRED_ROUTES, asks: str = "true") -> str:
    return (
        f"aklr applied {len(routes)} sglang hooks on sglang 1.0.1; pid={pid} aiter_asks_aklr={asks} "
        f"targets={','.join(routes)}"
    )


def dispatched(pid: int, rows: int, *, contract: str = "gemm@1.0", kernel: str | None = KERNEL) -> str:
    result = f"served kernel={kernel} reason=-" if kernel else "fallback kernel=- reason=no_workload"
    return f"[aklr op] pid={pid} contract={contract} scenario=gemm_n2048_k4096 point=m={rows},n=2048 result={result}"


def epoch(pid: int, number: int, loaders: int = 784) -> str:
    return (
        f"(CommandActor pid=9) [2026-12-16 03:00:00 PID{pid}] aklr weight epoch {number} (end_weight_update): "
        f"0 callbacks, weight_loader on {loaders} of 966 parameters"
    )


def compared(pid: int) -> str:
    return f"[2026-12-22 10:00:00 PID{pid}] [WeightChecker] handle action=compare allow_quant_error=False"


# sglang carries on from this warning and its traceback, which the next record of the log ends
TOLERATED = ["post-warmup freeze_gc failed", "Traceback (most recent call last):"]
OFF = [*TOLERATED, *map(compared, PIDS)]


def on(updates: int) -> list[str]:
    """An AKLR-on arm's lines: every engine serves the GEMM at 1, 2, 4 and 8 rows and falls back at 16."""
    lines = [*OFF, HOOKED, *map(applied, PIDS), *(dispatched(pid, 16, kernel=None) for pid in PIDS)]
    lines += [dispatched(pid, rows) for pid in PIDS for rows in (1, 2, 4, 8)]
    return lines + [epoch(pid, number) for number in range(1, updates + 1) for pid in PIDS]
