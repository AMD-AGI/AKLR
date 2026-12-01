"""attention/grid_dispatch.md §4 "Dispatch order is a list schedule".

line 98: "The dispatcher issues workgroups in block-id order, so the grid order is the schedule. Under a causal mask
the work of a q-tile grows as (q_tile + 1) * BLOCK_M / BLOCK_KV: dispatch in descending q-tile order (longest
processing time first)." (E11, E12: +1.1% to +2.5% on a dq kernel and a Primus-Turbo hd64 forward, neither here)
line 106: "Do not assume in-order is already right." (E13) -- aiter's own causal grid read against LPT.
line 108: "Monotone -> descending" -- middle-out against descending on the monotone causal profile.
Also: aiter's own causal grid, which pairs q tile i with tile n-1-i in one workgroup (a constant profile, heads
fastest: aiter_meta/csrc/cpp_itfs/mha_fwd.cu get_grid_dim), against LPT dispatch of unpaired tiles (lines 98, 106).

The kernels of the evidence are not on this machine. The relation is measured on the kernel that the delivered
mla_prefill_varlen kernel (f11f028bedd82c4a) runs at 1025..2047 rows: aiter's gfx950 assembly forward
(fmha_v3_varlen_fwd, 128-row Q tiles, causal) in group mode, one group per 128-row Q block, every group one
workgroup per head and the group the slowest grid axis, so the group order is the dispatch order (v3group/).
The axis that decides it: workgroups (12 heads x n_q/128 blocks, or 48 heads) against one round of 256 CUs.
"""
import sys; sys.path.insert(0, "/exp")
import math
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule",
        "page": "attention/grid_dispatch.md", "statements": [98, 106, 108]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
# (heads, n_q): workgroups = heads * ceil(n_q / 128): 168, 288, 384, 768, 1536 at 12 heads; 768 at 48 heads
PLACES = [(12, 1696), (12, 3072), (12, 4096), (12, 8192), (12, 16384), (48, 2048)]
MIN_SNR_DB = 25.0  # the delivered kernel reads 26.3-26.5 dB against the fp8 baseline at 1696 and 8192 rows


def run():
    import torch

    points = []
    v3 = kb.load_dir(HERE / "v3group")
    delivered = kb.load_impl(TEMPLATE)
    arms = {"group order descending (LPT)": v3.make_run("desc"),
            "group order ascending (in-order)": v3.make_run("asc"),
            "group order middle-out": v3.make_run("mid"),
            "aiter plain causal grid (head+tail tile pairs)": v3.make_run("plain")}
    notes = []
    for heads, n_q in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads},
                                      workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
        case = task.cases[0]
        here = dict(arms)
        if heads == 12 and n_q == 1696:  # the delivered kernel's own group-mode path (no pairing at 168 workgroups)
            here["delivered mla_prefill_varlen (group order descending)"] = delivered.run
        outs = {}
        for label, fn in here.items():
            acc = kb.accuracy(task, fn, case)["output"]
            assert acc.get("snr_db", -1) >= MIN_SNR_DB, (case, label, acc)
        call = task.kernel_call(case)  # one set of inputs for every arm: a new call draws new inputs
        with kb.card():
            for label, fn in here.items():
                call["output"].zero_()
                fn(**call)
                torch.cuda.synchronize()
                outs[label] = call["output"].clone()
        ref = outs["group order descending (LPT)"]
        for label in ("group order ascending (in-order)", "group order middle-out"):
            assert torch.equal(outs[label], ref), (case, label, "not bit-identical to descending")
        if heads == 12 and n_q == 1696:
            here["group order descending (LPT), second label"] = here["group order descending (LPT)"]
        times = kb.time_kernels(task, case, here)
        wgs = heads * math.ceil(n_q / 128)
        place = {"op": "mla_prefill_varlen", "n_heads": heads, "n_q": n_q, "n_kv": n_q, "causal": True,
                 "workgroups": wgs, "kernel": "aiter fmha_v3_varlen_fwd group mode, 128-row q tiles"}
        d = times["group order descending (LPT)"]
        points.append(kb.point(place, d, times["group order ascending (in-order)"],
                               labels=("group order descending (LPT)", "group order ascending (in-order)"),
                               claim="a", original=False, line=98))
        points.append(kb.point(place, d, times["aiter plain causal grid (head+tail tile pairs)"],
                               labels=("group order descending (LPT)", "aiter plain causal grid (head+tail tile pairs)"),
                               original=False, line=106))
        points.append(kb.point(place, d, times["group order middle-out"],
                               labels=("group order descending (LPT)", "group order middle-out"),
                               claim="a", original=False, line=108))
        if heads == 12 and n_q == 1696:
            points.append(kb.point(place, times["delivered mla_prefill_varlen (group order descending)"],
                                   times["group order ascending (in-order)"],
                                   labels=("delivered mla_prefill_varlen (group order descending)",
                                           "group order ascending (in-order)"),
                                   claim="a", original=False, line=98))
            points.append(kb.point(place, d, times["group order descending (LPT), second label"],
                                   labels=("group order descending (LPT)", "group order descending (LPT), second label"),
                                   control=True, line=98))
    return {"points": points,
            "finding": "descending (LPT) group order against ascending, middle-out and aiter's own causal grid on "
                       "aiter's assembly causal forward, from one round of workgroups (168) to six (1536)"}
