"""attention/grid_dispatch.md §4 on the kernel the section itself cites.

line 98: "... Under a causal mask the work of a q-tile grows as (q_tile + 1) * BLOCK_M / BLOCK_KV: dispatch in
descending q-tile order (longest processing time first)." (E11, E12)  line 100: "FlyDSL's fp8 forward does this by
reversing the q-block index under causal (init_causal_lpt_order)".
line 113: "Do not make q-blocks the fastest axis under causal; it clusters unequal work (FlyDSL records 7% ...)."

Arms, all aiter's FlyDSL gfx950 fp8 causal forward (copied from aiter/ops/flydsl/kernels, one folder each), on the
mla_prefill_varlen contract (12 heads, qk 192, v 128, one sequence, q/k/v rounded to fp8 as the contract allows):
- fa8_lpt: as shipped: grid (heads, q-blocks, batch), q-block index reversed (descending, LPT);
- fa8_inorder: the reversal removed (ascending q-blocks, heads fastest);
- fa8_qfast: grid (q-blocks, heads, batch): q-block the fastest axis, still reversed.
Axis: workgroups (heads x q-blocks of 128 or 256 rows, the kernel's own choice) against 256 CUs.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule",
        "page": "attention/grid_dispatch.md", "statements": [98, 113]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
PLACES = [(12, 1696), (12, 4096), (12, 8192), (12, 16384), (48, 2048), (48, 8192)]
MIN_SNR_DB = 25.0  # the delivered kernel's fp8 path reads 26.3 dB against the baseline at 8192 rows


def run():
    import torch

    lpt, inorder, qfast = (kb.load_dir(HERE / f"fa8_{v}") for v in ("lpt", "inorder", "qfast"))
    arms = {"fp8 FA, heads fastest, q-blocks descending (LPT)": lpt.run,
            "fp8 FA, heads fastest, q-blocks ascending": inorder.run,
            "fp8 FA, q-blocks fastest (descending), heads next": qfast.run}
    L, A, Q = list(arms)
    points = []
    for heads, n_q in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads},
                                      workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
        case = task.cases[0]
        outs = {}
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)["output"]
            assert acc.get("snr_db", -1) >= MIN_SNR_DB, (case, label, acc)
        call = task.kernel_call(case)  # one set of inputs for every arm: a new call draws new inputs
        with kb.card():
            for label, fn in arms.items():
                call["output"].zero_()
                fn(**call)
                torch.cuda.synchronize()
                outs[label] = call["output"].clone()
        for label in (A, Q):
            assert torch.equal(outs[label], outs[L]), (case, label, "not bit-identical to the shipped order")
        here = dict(arms)
        if heads == 12 and n_q == 8192:
            here[L + ", second label"] = lpt.run
        times = kb.time_kernels(task, case, here)
        place = {"op": "mla_prefill_varlen", "n_heads": heads, "n_q": n_q, "n_kv": n_q, "causal": True,
                 "kernel": "aiter FlyDSL fp8 flash-attention forward (dualwave), no KV split"}
        points.append(kb.point(place, times[L], times[A], labels=(L, A), claim="a", line=98))
        points.append(kb.point(place, times[L], times[Q], labels=(L, Q), claim="a", line=113))
        if heads == 12 and n_q == 8192:
            points.append(kb.point(place, times[L], times[L + ", second label"], labels=(L, L + ", second label"),
                                   control=True, line=98))
    return {"points": points,
            "finding": "aiter's FlyDSL fp8 causal forward: shipped descending q-block order against ascending and "
                       "against q-block-fastest grid, 12 to 48 heads, 1696 to 16384 rows"}
