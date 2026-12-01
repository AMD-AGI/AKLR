"""attention/grid_dispatch.md §4, line 115: "Trust a greedy "N slots per XCD" simulator for the first-order profile
only. (E13, E12, E15) It predicted the LPT gain (2.3% against 2.9% measured on the dq kernel; on a forward 2.29%
against 2.34%), but two second-order phasings it priced 3.8% faster measured within noise and 0.4% slower."

E13/E12/E15's kernels are not on this machine. Here the greedy model (workgroup i to XCD i % 8, to that XCD's
first free slot; a workgroup's time = its causal key tiles + 1 tile of fixed cost) prices the ascending/descending
and middle-out/descending makespan ratios of check_1's arms (aiter's gfx950 assembly causal forward in group mode,
v3group/), at 32 slots per XCD (one workgroup per CU) and at 64 (two, E13's count). The readings are the per-round
time ratios of the two orders; ``claimed`` is the model's ratio; within 3% counts as predicted.
"""
import sys; sys.path.insert(0, "/exp")
import heapq
import math
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule",
        "page": "attention/grid_dispatch.md", "statements": [115]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
PLACES = [(12, 1696), (12, 3072), (12, 4096), (12, 8192), (12, 16384), (48, 2048)]
FIXED_COST = 1.0  # tiles


def _makespan(works, slots_per_xcd, n_xcd=8):
    xcds = [[0.0] * slots_per_xcd for _ in range(n_xcd)]
    end = 0.0
    for i, w in enumerate(works):
        t = heapq.heappop(xcds[i % n_xcd]) + w
        heapq.heappush(xcds[i % n_xcd], t)
        end = max(end, t)
    return end


def _works(heads, n_q, order):
    n = math.ceil(n_q / 128)
    idx = list(range(n))
    if order == "desc":
        idx = idx[::-1]
    elif order == "mid":
        mid = (n - 1) // 2
        idx = [mid + ((i + 1) // 2 if i % 2 else -(i // 2)) for i in range(n)]
    return [j + 1 + FIXED_COST for j in idx for _ in range(heads)]


def run():
    v3 = kb.load_dir(HERE / "v3group")
    arms = {"group order descending (LPT)": v3.make_run("desc"),
            "group order ascending (in-order)": v3.make_run("asc"),
            "group order middle-out": v3.make_run("mid")}
    D, A, M = list(arms)
    points = []
    for heads, n_q in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads},
                                      workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
        case = task.cases[0]
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)["output"]
            assert acc.get("snr_db", -1) >= 25.0, (case, label, acc)
        here = dict(arms)
        if heads == 12 and n_q == 8192:
            here[D + ", second label"] = arms[D]
        times = kb.time_kernels(task, case, here)
        base = {"op": "mla_prefill_varlen", "n_heads": heads, "n_q": n_q, "n_kv": n_q, "causal": True,
                "workgroups": heads * math.ceil(n_q / 128),
                "kernel": "aiter fmha_v3_varlen_fwd group mode, 128-row q tiles"}
        if heads == 12 and n_q == 8192:
            points.append(kb.point(base, times[D], times[D + ", second label"], labels=(D, D + ", second label"), control=True,
                                   line=115))
        for other, name in ((A, "ascending/descending"), (M, "middle-out/descending")):
            ratios = [b / a for a, b in zip(times[D], times[other])]
            for slots in (32, 64):
                model = _makespan(_works(heads, n_q, "asc" if other == A else "mid"), slots) / \
                    _makespan(_works(heads, n_q, "desc"), slots)
                points.append(kb.value(dict(base, model_slots_per_xcd=slots), ratios, unit="ratio",
                                       what=f"time ratio {name}, against the greedy model at {slots} slots per XCD",
                                       claimed=model, tolerance_pct=3.0, line=115))
    return {"points": points,
            "finding": "greedy N-slots-per-XCD model against measured order ratios on aiter's assembly causal "
                       "forward: right in sign at 32 slots per XCD, off in size; at 64 slots it predicts no gain "
                       "where 18-27% was measured"}
