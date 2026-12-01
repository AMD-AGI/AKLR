"""moe/grouped_sorted_tokens.md § 4 "Cache policy on the weights", lines 188, 195, 197.

line 188 (E8): "Non-temporal is a property of each load, not of the operand. Choosing per M-block — cached when a
neighbour in sorted order has the same expert (`sorted_expert_ids[blk ± 1] == expert`), non-temporal otherwise —
gained 1.82% over all-non-temporal on an a4w4 score over 8–128 tokens."
line 195 (E9): "compile the branch only when the host knows a repeat is possible (tokens > block M): the if/else
duplicates the GEMM body, and small batches that could not repeat a block paid up to 2.1% for it."
line 197 (E10): "A skip-the-block bound can underestimate reuse. A probe that skipped the repeated blocks bounded the
gain at 1.0 µs at 64 tokens and 9.9 µs at 128; the cached version saved 1.82 µs at 64 tokens, beyond the bound, but
6.66 µs at 128, under it."

Arms (aiter_mixed_s2: aiter's fused_moe, its mixed fp4 stage 2 built from a copy, make_patched.py), whole call:
  all non-temporal (b_nt 2), all cached (b_nt 0), per M-block (block_policy 1: the GEMM body emitted twice under a
  run-time branch on the neighbours' expert ids, cached on repeated blocks, nt on the rest), and the skip probe
  (block_policy 2: repeated blocks not computed; output wrong by design, timed only).
Shapes: hidden 6144, 33 experts, top-9, inter 2048 (aiter's tuned rows use this stage 2), and E46's shape (hidden
6144, 128 experts, top-4, inter 768) with its rows replaced by mixed-stage-2 rows (as in check_2).
Each place records the M-blocks and the repeated M-blocks (blocks of an expert with two or more) of the call.
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights",
        "page": "moe/grouped_sorted_tokens.md", "statements": [188, 195, 197]}

HERE = Path(__file__).resolve().parent
E46 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_swiglu_has_swiglu_limit_shuffled_16x16_"
       "model_dim6144_n_experts128_topk4_inter_dim768/727df7871700d649.json")
E46_ROWS = {
    512: (32, "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w4_fp4", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2"),
    1024: (32, "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w4_fp4", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2"),
}
E33 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
       "topk9_inter_dim2048/fa7e6f02d24a4982.json")
SNR_FLOOR = 40.0  # dB against the baseline; the baseline's own atomic stage 2 reads 47-72 dB against itself


def _blocks(call, tile_m):
    import torch

    ids = call["topk_ids"].flatten().long()
    per_expert = (torch.bincount(ids) + tile_m - 1) // tile_m
    return int(per_expert.sum()), int(per_expert[per_expert >= 2].sum())


def run():
    mod = kb.load_dir(HERE / "aiter_mixed_s2")
    points = []
    shape33 = {"model_dim": 6144, "n_experts": 33, "topk": 9, "inter_dim": 2048}
    shape46 = {"model_dim": 6144, "n_experts": 128, "topk": 4, "inter_dim": 768}
    plan = [(E33, shape33, 16, None), (E33, shape33, 64, None), (E33, shape33, 96, None), (E33, shape33, 128, None),
            (E33, shape33, 256, None), (E33, shape33, 2048, None),
            (E46, shape46, 512, E46_ROWS), (E46, shape46, 1024, E46_ROWS)]
    for template, shape, tokens, rows in plan:
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": tokens}]))
        case = task.cases[0]
        arms = {
            "all nt": mod.make(b_nt=2, rows=rows),
            "all cached": mod.make(b_nt=0, rows=rows),
            "per block": mod.make(b_nt=2, block_policy=1, rows=rows),
            "skip probe": mod.make(b_nt=2, block_policy=2, rows=rows),
        }
        for label in ("all nt", "all cached", "per block"):
            acc = kb.accuracy(task, arms[label], case)["out"]
            if not acc.get("snr_db", 0) >= SNR_FLOOR:
                raise RuntimeError(f"{case} {label}: SNR {acc} under {SNR_FLOOR} dB")
        kb.accuracy(task, arms["skip probe"], case)  # built before timing; its output is not checked
        tile_m = mod.last_compile["tile_m"]
        if tokens == 128:
            arms["all nt (again)"] = arms["all nt"]
        T = kb.time_kernels(task, case, arms)
        blocks, repeated = _blocks(task.kernel_call(case), tile_m)
        place = {"op": "fused_moe", **shape, "n_tokens": tokens, "dtype": "mxfp4 a4w4", "stage": 2,
                 "stage2_tile_m": tile_m, "m_blocks": blocks, "repeated_blocks": repeated}
        points.append(kb.point(place, T["per block"], T["all nt"],
                               labels=("w2 cached on repeated blocks, nt elsewhere", "w2 nt on every block"),
                               claim="a" if repeated else None, line=188))
        points.append(kb.point(place, T["per block"], T["all cached"],
                               labels=("w2 cached on repeated blocks, nt elsewhere", "w2 cached on every block"),
                               claim=None, line=188))
        if not repeated:  # the branch compiled where no block can repeat
            points.append(kb.point(place, T["all nt"], T["per block"],
                                   labels=("w2 nt, no branch", "w2 per-block branch (nothing repeats)"),
                                   claim="a", line=195))
        if repeated:
            gain = [n - p for n, p in zip(T["all nt"], T["per block"])]
            bound = [n - s for n, s in zip(T["all nt"], T["skip probe"])]
            points.append(kb.value(place, gain, what="per-block gain over all-nt, us", line=197))
            points.append(kb.value(place, bound, what="skip-probe bound (all-nt minus probe), us", line=197))
            points.append(kb.value(place, [g - b for g, b in zip(gain, bound)],
                                   what="gain minus bound, us (> 0: the bound underestimates)", line=197))
        if "all nt (again)" in T:
            points.append(kb.point(place, T["all nt"], T["all nt (again)"], labels=("w2 nt", "w2 nt, same arm"),
                                   control=True, line=188))
    return {"points": points,
            "finding": "per-M-block w2 cache policy (cached on repeated blocks) against all-nt / all-cached"}
