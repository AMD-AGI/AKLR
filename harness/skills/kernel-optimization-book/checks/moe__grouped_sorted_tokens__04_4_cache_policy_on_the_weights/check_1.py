"""moe/grouped_sorted_tokens.md § 4 "Cache policy on the weights", lines 176 and 182.

line 182 (E46): "On an MXFP4 fused MoE (hidden 6144, 128 experts, top-4, inter 768, an atomic stage 2 that asks for
`b_nt` 2 up to 1024 tokens and 0 above), the whole call at 512 tokens took 217.5 µs with `nt` on the w2 loads and
256.8 µs without (1.18×); at 3112 tokens, where it asks for 0, 359.2 and 358.5 µs."

line 176 (unmarked): "FlyDSL's switch. `mxfp_moe` stage 1 ... streams B non-temporally at small M, where no tile
reuses another's weights, and switches to cached loads once total M-blocks ≥ experts ..."

Arms: aiter's fused_moe as the baseline runs it (aiter 0.1.30.dev236+ga6c759b1f), the tuned row kept and only the
non-temporal flag of one stage's weight loads set or cleared (aiter_w2_policy/kernel.py). On this aiter the E46
shape's stage 2 at 512-8192 tokens is the v2 "layout" GEMM2 (`flydsl_moe2_layout_*`, mxmoe_gemm_v2.py), whose
`_nt` token does reach the w2 loads (`BufferCopy128b(2 if use_nt else 0)`): the relation E46 measured (w2 nt
against cached, whole call) is measured on it. Stage 1's toggle is `_bnt0` on `flydsl_moe1_*` rows and `_nt` on
`flydsl_mxmoe_g1_*` rows (not buildable at BM 128).

Each place also records the sorted M-blocks of the call against the experts (the quantity FlyDSL's switch reads),
computed from the call's own topk_ids with the row's tile-M.
"""
import sys

sys.path.insert(0, "/exp")
import re
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights",
        "page": "moe/grouped_sorted_tokens.md", "statements": [176, 182]}

HERE = Path(__file__).resolve().parent
E46 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_swiglu_has_swiglu_limit_shuffled_16x16_"
       "model_dim6144_n_experts128_topk4_inter_dim768/727df7871700d649.json")
P4 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_"
      "topk11_inter_dim512/657d1f53cca5f5d9.json")
SNR_FLOOR = 40.0  # dB against the baseline; the baseline's own atomic stage 2 reads 47-72 dB against itself


def _tile_m(name):
    m = re.search(r"_t?(\d+)x(\d+)x(\d+)", name)
    return int(m.group(1))


def _blocks(call, tile_m):
    import torch

    ids = call["topk_ids"].flatten().long()
    counts = torch.bincount(ids, minlength=int(ids.max()) + 1)
    return int(((counts + tile_m - 1) // tile_m).sum())


def run():
    mod = kb.load_dir(HERE / "aiter_w2_policy")
    points = []
    plan = [  # (template, shape tag, tokens, original place?, stage-1 toggle buildable)
        (E46, dict(model_dim=6144, n_experts=128, topk=4, inter_dim=768), 512, True, True),
        (E46, dict(model_dim=6144, n_experts=128, topk=4, inter_dim=768), 3112, True, False),
        (E46, dict(model_dim=6144, n_experts=128, topk=4, inter_dim=768), 1024, False, True),
        (E46, dict(model_dim=6144, n_experts=128, topk=4, inter_dim=768), 2048, False, True),
        (E46, dict(model_dim=6144, n_experts=128, topk=4, inter_dim=768), 8192, False, False),
        (P4, dict(model_dim=4096, n_experts=513, topk=11, inter_dim=512), 128, False, True),
        (P4, dict(model_dim=4096, n_experts=513, topk=11, inter_dim=512), 2048, False, True),
    ]
    notes = []
    for template, shape, tokens, original, s1 in plan:
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": tokens}]))
        case = task.cases[0]
        arms = {"s2 nt": mod.make(w2_nt=True), "s2 cached": mod.make(w2_nt=False)}
        if s1:
            arms.update({"s1 nt": mod.make(w1_nt=True), "s1 cached": mod.make(w1_nt=False)})
        names = {}
        for label, run_ in arms.items():
            acc = kb.accuracy(task, run_, case)["out"]
            names[label] = dict(mod.last_names)
            if not acc.get("snr_db", 0) >= SNR_FLOOR:
                raise RuntimeError(f"{case} {label}: SNR {acc} under {SNR_FLOOR} dB")
        if original and tokens == 512:
            arms["s2 nt (again)"] = arms["s2 nt"]
        times = kb.time_kernels(task, case, arms)
        call = task.kernel_call(case)
        s2 = names["s2 nt"]["stage2"]
        s2_tm = _tile_m(s2)
        place = {"op": "fused_moe", **shape, "n_tokens": tokens, "dtype": "mxfp4 a4w4"}
        row2 = re.sub(r"_nt(?=_|$)", "", s2)
        points.append(kb.point(
            {**place, "stage": 2, "stage2_kernel": row2, "m_blocks": _blocks(call, s2_tm)},
            times["s2 nt"], times["s2 cached"], labels=("w2 loads non-temporal", "w2 loads cached"),
            claim=("a" if tokens == 512 else "tie") if original else None, original=original, line=182))
        if "s2 nt (again)" in times:
            points.append(kb.point({**place, "stage": 2, "stage2_kernel": row2}, times["s2 nt"], times["s2 nt (again)"],
                                   labels=("w2 nt", "w2 nt, same arm"), control=True, line=182))
        if s1:
            s1n = names["s1 cached"]["stage1"]
            tm1 = _tile_m(s1n)
            blocks = _blocks(call, tm1)
            # FlyDSL's switch: non-temporal while M-blocks < experts, cached from there
            rule = "a" if blocks < shape["n_experts"] else "b"
            points.append(kb.point(
                {**place, "stage": 1, "stage1_kernel": s1n, "m_blocks": blocks},
                times["s1 nt"], times["s1 cached"], labels=("w1 loads non-temporal", "w1 loads cached"),
                claim=rule, original=False, line=176))
        notes.append(f"{tokens}: {names}")
    return {"points": points, "finding": "w2/w1 non-temporal against cached on aiter's tuned rows, whole call",
            "kernels": notes}
