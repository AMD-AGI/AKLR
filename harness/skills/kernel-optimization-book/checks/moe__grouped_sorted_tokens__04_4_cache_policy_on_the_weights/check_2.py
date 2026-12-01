"""moe/grouped_sorted_tokens.md § 4 "Cache policy on the weights", lines 182, 200, 205.

line 182: "aiter's mixed stage 2 ignores the tuned row's `b_nt`. Its fp4 and fp8 stage-2 builder takes `b_nt` and
drops it, so a row named `_bnt2` loads w2 cached like `_bnt0`" (and E46: w2 nt against cached, 1.18x at 512 tokens).
line 200 (E11): "Marking the B-scale loads non-temporal on single-read blocks lost 1.7%."
line 205 (E12): "One workgroup walking two M-blocks of an expert ... scored 8.5% lower than the all-non-temporal
baseline; an XCD swizzle that grouped same-expert blocks scored 16.6% lower. Bypassing L1 (`sc0`/GLC) on the
cached blocks scored the same as plain cached".

Arms: aiter's fused_moe as the baseline runs it on a shape whose tuned rows use the mixed fp4 stage 2
(`flydsl_moe2_afp4_wfp4_*`, compile_mixed_moe_gemm2_common): hidden 6144, 33 experts, top-9, inter 2048. "aiter
builder" is aiter's own (b_nt dropped). "copy" is aiter_mixed_s2/mixed_moe_gemm_2stage_common_kb.py, the same
builder with `cache_modifier=b_nt` on the w2 load and a cache modifier for the w2-scale loads (make_patched.py),
every other compile argument the tuned row's; one argument at a time is overridden. Whole call timed.

E46's own shape (hidden 6144, 128 experts, top-4, inter 768, clamped SwiGLU) runs the v2 layout stage 2 on this aiter
(check_1); here its tuned row is replaced by mixed-stage-2 rows of the kind E46 measured (an atomic stage 2 asking for
b_nt 2 up to 1024 tokens and 0 above): at 512 and 1024 tokens `flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w4_fp4` +
`flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2`, at 3112 (aiter's tier 4096) `..._t64x128x256_w3_bnt0_fp4` +
`flydsl_moe2_afp4_wfp4_bf16_t64x128x256_atomic`.
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights",
        "page": "moe/grouped_sorted_tokens.md", "statements": [182, 200, 205]}

HERE = Path(__file__).resolve().parent
E46 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_swiglu_has_swiglu_limit_shuffled_16x16_"
       "model_dim6144_n_experts128_topk4_inter_dim768/727df7871700d649.json")
E46_ROWS = {
    512: (32, "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w4_fp4", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2"),
    1024: (32, "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w4_fp4", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2"),
    4096: (64, "flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w3_bnt0_fp4", "flydsl_moe2_afp4_wfp4_bf16_t64x128x256_atomic"),
}
E33 = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
       "topk9_inter_dim2048/fa7e6f02d24a4982.json")
SNR_FLOOR = 40.0  # dB against the baseline; the baseline's own atomic stage 2 reads 47-72 dB against itself


def _blocks(call, tile_m):
    import torch

    ids = call["topk_ids"].flatten().long()
    counts = torch.bincount(ids, minlength=int(ids.max()) + 1)
    return int(((counts + tile_m - 1) // tile_m).sum())


def run():
    mod = kb.load_dir(HERE / "aiter_mixed_s2")
    points = []
    kernels = []
    shape33 = {"model_dim": 6144, "n_experts": 33, "topk": 9, "inter_dim": 2048}
    shape46 = {"model_dim": 6144, "n_experts": 128, "topk": 4, "inter_dim": 768}
    plan = [  # template, shape, tokens, replaced rows, original place, more arms
        (E46, shape46, 512, E46_ROWS, True, True),
        (E46, shape46, 3112, E46_ROWS, True, False),
        (E46, shape46, 1024, E46_ROWS, False, False),
        (E33, shape33, 16, None, False, True),
        (E33, shape33, 256, None, False, True),
        (E33, shape33, 2048, None, False, False),
    ]
    for template, shape, tokens, rows, original, more in plan:
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": tokens}]))
        case = task.cases[0]
        arms = {
            "aiter builder, row's b_nt": mod.make(shipped=True, rows=rows),
            "copy, w2 cached": mod.make(b_nt=0, rows=rows),
            "copy, w2 nt": mod.make(b_nt=2, rows=rows),
            "copy, w2 nt, scales nt": mod.make(b_nt=2, bscale_cache=2, rows=rows),
        }
        if more:  # decode rows, persist_m 1
            arms["copy, w2 sc0"] = mod.make(b_nt=1, rows=rows)
            arms["copy, w2 nt, 2 M-blocks a workgroup"] = mod.make(b_nt=2, persist_m=2, rows=rows)
            arms["copy, w2 nt, XCD swizzle"] = mod.make(b_nt=2, xcd_swizzle=1, rows=rows)
        compiled = {}
        for label, run_ in arms.items():
            acc = kb.accuracy(task, run_, case)["out"]
            compiled[label] = {k: mod.last_compile.get(k) for k in
                               ("builder", "tile_m", "tile_n", "tile_k", "b_nt", "persist_m", "xcd_swizzle")}
            if not acc.get("snr_db", 0) >= SNR_FLOOR:
                raise RuntimeError(f"{case} {label}: SNR {acc} under {SNR_FLOOR} dB")
        if tokens == 256 or (original and tokens == 512):
            arms["copy, w2 nt (again)"] = arms["copy, w2 nt"]
        times = kb.time_kernels(task, case, arms)
        row = compiled["aiter builder, row's b_nt"]
        call = task.kernel_call(case)
        place = {"op": "fused_moe", **shape, "n_tokens": tokens, "dtype": "mxfp4 a4w4", "stage": 2,
                 "stage2_tile": f"{row['tile_m']}x{row['tile_n']}x{row['tile_k']}", "row_b_nt": row["b_nt"],
                 "m_blocks": _blocks(call, row["tile_m"])}
        T = times
        points.append(kb.point(place, T["copy, w2 cached"], T["aiter builder, row's b_nt"],
                               labels=("w2 cached (b_nt 0 honoured)", f"aiter's builder given b_nt {row['b_nt']}"),
                               claim="tie", line=182))
        # E46's comparison: the row's stage 2 with nt on the w2 loads against aiter's build of it
        points.append(kb.point(place, T["copy, w2 nt"], T["aiter builder, row's b_nt"],
                               labels=("w2 loads non-temporal", "w2 loads cached (aiter's build)"),
                               claim=("a" if tokens == 512 else "tie") if original else None, original=original,
                               line=182))
        points.append(kb.point(place, T["copy, w2 nt"], T["copy, w2 nt, scales nt"],
                               labels=("w2 nt, w2 scales cached", "w2 nt, w2 scales nt"), claim="a", line=200))
        if "copy, w2 sc0" in T:
            points.append(kb.point(place, T["copy, w2 cached"], T["copy, w2 sc0"],
                                   labels=("w2 cached", "w2 sc0 (GLC, L1 bypass)"), claim="tie", line=205))
        if "copy, w2 nt, 2 M-blocks a workgroup" in T:
            points.append(kb.point(place, T["copy, w2 nt"], T["copy, w2 nt, 2 M-blocks a workgroup"],
                                   labels=("w2 nt, one M-block a workgroup", "w2 nt, persist_m 2"), claim="a",
                                   line=205))
            points.append(kb.point(place, T["copy, w2 nt"], T["copy, w2 nt, XCD swizzle"],
                                   labels=("w2 nt, hardware XCD order", "w2 nt, aiter XCD swizzle group 1"),
                                   claim="a", line=205))
        if "copy, w2 nt (again)" in T:
            points.append(kb.point(place, T["copy, w2 nt"], T["copy, w2 nt (again)"],
                                   labels=("w2 nt", "w2 nt, same arm"), control=True, line=182))
        kernels.append({**shape, "n_tokens": tokens, "compiled": compiled})
    return {"points": points, "kernels": kernels,
            "finding": "aiter's mixed fp4 stage 2: b_nt drop, and w2 / w2-scale cache policy, persist_m, XCD swizzle"}
