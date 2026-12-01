"""moe/grouped_sorted_tokens.md § 4 "Cache policy on the weights", line 191.

line 191 (unmarked, a condition of line 188's per-block policy): "the reuse exists only if same-expert neighbours
share an XCD: with the hardware XCD order (no remap), adjacent M-blocks of an N-fastest grid are `grid.x` workgroups
apart, so `grid.x` must be a multiple of 8".

Arms (aiter_mixed_s2, as in check_3): aiter's mixed fp4 stage 2 (atomic, tile-M 32, no XCD remap) from the copy, w2
all non-temporal, all cached, or cached on repeated M-blocks only; and the same with tile-N 256 instead of 128. At
hidden 7168 (the 33-expert, top-9, inter-2048 MoE of check_3 widened from 6144), tile-N 128 gives grid.x 56 (a
multiple of 8: an M-block's neighbour is on the same XCD) and tile-N 256 gives 28 (the neighbour is 4 XCDs away;
the block two away is back on the same XCD). The tuned row is replaced by
`flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2` + `flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2` (the
33-expert MoE's own rows at 256 tokens); tile-N is overridden at compile time.
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights",
        "page": "moe/grouped_sorted_tokens.md", "statements": [191]}

HERE = Path(__file__).resolve().parent
E33 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
       "topk9_inter_dim2048/fa7e6f02d24a4982.json")
ROW = (32, "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2")
SNR_FLOOR = 40.0


def _blocks(call, tile_m):
    import torch

    ids = call["topk_ids"].flatten().long()
    per_expert = (torch.bincount(ids) + tile_m - 1) // tile_m
    return int(per_expert.sum()), int(per_expert[per_expert >= 2].sum())


def run():
    mod = kb.load_dir(HERE / "aiter_mixed_s2")
    points = []
    shape = {"model_dim": 7168, "n_experts": 33, "topk": 9, "inter_dim": 2048}
    for tokens in (128, 256):
        task = kb.Task(kb.schema_text(E33, axes={"model_dim": 7168, "model_blocks": 224},
                                      workloads=[{"n_tokens": tokens}]))
        case = task.cases[0]
        rows = {tokens: ROW}
        arms = {}
        for tn in (128, 256):
            arms[f"tn{tn} nt"] = mod.make(b_nt=2, tile_n=tn, rows=rows)
            arms[f"tn{tn} cached"] = mod.make(b_nt=0, tile_n=tn, rows=rows)
            arms[f"tn{tn} per block"] = mod.make(b_nt=2, block_policy=1, tile_n=tn, rows=rows)
        for label, run_ in arms.items():
            acc = kb.accuracy(task, run_, case)["out"]
            if not acc.get("snr_db", 0) >= SNR_FLOOR:
                raise RuntimeError(f"{case} {label}: SNR {acc} under {SNR_FLOOR} dB")
        if tokens == 256:
            arms["tn128 nt (again)"] = arms["tn128 nt"]
        T = kb.time_kernels(task, case, arms)
        blocks, repeated = _blocks(task.kernel_call(case), 32)
        for tn in (128, 256):
            grid_x = 7168 // tn
            place = {"op": "fused_moe", **shape, "n_tokens": tokens, "dtype": "mxfp4 a4w4", "stage": 2,
                     "stage2_tile": f"32x{tn}x256", "grid_x": grid_x, "m_blocks": blocks,
                     "repeated_blocks": repeated}
            same_xcd = grid_x % 8 == 0
            points.append(kb.point(place, T[f"tn{tn} per block"], T[f"tn{tn} nt"],
                                   labels=("w2 cached on repeated blocks, nt elsewhere", "w2 nt on every block"),
                                   claim="a" if same_xcd else "tie", line=191))
            points.append(kb.point(place, T[f"tn{tn} cached"], T[f"tn{tn} nt"],
                                   labels=("w2 cached on every block", "w2 nt on every block"),
                                   claim="a" if same_xcd else "tie", line=191))
        if "tn128 nt (again)" in T:
            points.append(kb.point({"op": "fused_moe", **shape, "n_tokens": tokens, "stage2_tile": "32x128x256"},
                                   T["tn128 nt"], T["tn128 nt (again)"], labels=("w2 nt", "w2 nt, same arm"),
                                   control=True, line=191))
    return {"points": points,
            "finding": "cached-w2 gain with grid.x a multiple of 8 (56) against not (28), hardware XCD order"}
