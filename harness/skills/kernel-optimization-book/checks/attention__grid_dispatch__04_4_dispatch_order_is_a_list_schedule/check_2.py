"""attention/grid_dispatch.md §4, line 108: "Choose the order from the profile shape. Monotone -> descending.
Unimodal -> start in the middle and walk out (i -> mid +- i/2, O(1) index math, bit-identical). (E14) Rectangular
causal plus a finite window gave a tent of trip counts (2 at the ends, 16 in the middle); ascending and descending
both start on a narrow 2-trip band (descending was not timed); middle-out cut body time 4.3% and wall 2.7% against
ascending. Constant -> nothing to win."

E14's kernel (gpt-oss fused attention backward) is not on this machine. The relation is measured on aiter's gfx950
assembly causal forward in group mode (v3tent/): one group per 128-row Q block, group j reading the last
128 * min(j + 1, n - j) keys of its causal range, so the walks form a tent (1 tile at the ends, n/2 in the middle);
the group order is the dispatch order. The tent is a probe of list scheduling, not the op's attention: the outputs
are checked against a float32 reference of the same tent on one head, and the three orders bit-identical.
Axis: workgroups (heads x n_q/128) against one round of 256 CUs; tent height n/2 tiles.
"""
import sys; sys.path.insert(0, "/exp")
import math
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule",
        "page": "attention/grid_dispatch.md", "statements": [108]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
PLACES = [(12, 2048), (12, 4096), (12, 8192), (12, 16384), (48, 4096)]  # 192, 384, 768, 1536, 1536 workgroups
MIN_SNR_DB = 30.0


def _reference_check(tent, call, out):
    """Head 0 of every block against a float32 softmax over the block's tent keys, causal aligned at the end."""
    import torch

    q, k, v, scale = call["q"][:, 0].float(), call["k"][:, 0].float(), call["v"][:, 0].float(), float(call["sm_scale"])
    noise = signal = 0.0
    for j, (k0, k1) in enumerate(tent.walks(q.shape[0])):
        r0 = j * 128
        s = (q[r0:k1] @ k[k0:k1].T) * scale
        rows = torch.arange(r0, k1, device=q.device)[:, None]
        cols = torch.arange(k0, k1, device=q.device)[None, :]
        s = s.masked_fill(cols > rows, float("-inf"))
        ref = torch.softmax(s, -1) @ v[k0:k1]
        got = out[r0:k1, 0].float()
        noise += float(((got - ref) ** 2).sum())
        signal += float((ref ** 2).sum())
    return 10 * math.log10(signal / max(noise, 1e-30))


def run():
    import torch

    tent = kb.load_dir(HERE / "v3tent")
    arms = {"tent, group order middle-out": tent.make_run("mid"),
            "tent, group order ascending": tent.make_run("asc"),
            "tent, group order descending": tent.make_run("desc")}
    points = []
    for heads, n_q in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads},
                                      workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
        case = task.cases[0]
        call = task.kernel_call(case)
        outs = {}
        with kb.card():
            for label, fn in arms.items():
                call["output"].zero_()
                fn(**call)
                torch.cuda.synchronize()
                outs[label] = call["output"].clone()
            snr = _reference_check(tent, call, outs["tent, group order middle-out"])
        assert snr >= MIN_SNR_DB, (case, snr)
        for label, out in outs.items():
            assert torch.equal(out, outs["tent, group order middle-out"]), (case, label)
        here = dict(arms)
        if n_q == 8192 and heads == 12:
            here["tent, group order middle-out, second label"] = arms["tent, group order middle-out"]
        times = kb.time_kernels(task, case, here)
        place = {"op": "mla_prefill_varlen (tent probe)", "n_heads": heads, "n_q": n_q, "profile": "tent",
                 "tent_height_tiles": math.ceil(n_q / 128) // 2, "workgroups": heads * math.ceil(n_q / 128),
                 "kernel": "aiter fmha_v3_varlen_fwd group mode, 128-row q tiles"}
        m = times["tent, group order middle-out"]
        points.append(kb.point(place, m, times["tent, group order ascending"],
                               labels=("tent, group order middle-out", "tent, group order ascending"),
                               claim="a", original=False, line=108))
        points.append(kb.point(place, m, times["tent, group order descending"],
                               labels=("tent, group order middle-out", "tent, group order descending"),
                               claim="a", original=False, line=108))
        if n_q == 8192 and heads == 12:
            points.append(kb.point(place, m, times["tent, group order middle-out, second label"],
                                   labels=("tent, group order middle-out", "tent, group order middle-out, second label"),
                                   control=True, line=108))
    return {"points": points,
            "finding": "middle-out against ascending and descending dispatch of a tent of key walks on aiter's "
                       "assembly forward, from one round of workgroups (192) to six (1536)"}
