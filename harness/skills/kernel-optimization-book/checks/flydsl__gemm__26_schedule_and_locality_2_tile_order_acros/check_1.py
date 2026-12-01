"""flydsl/gemm.md, schedule_and_locality §2 Tile order across XCDs, line 318 (unmarked, no evidence):
"FlyDSL's own `_xcd_swizzle` (`kernels/gemm/fp8_gemm_4wave.py`) is a contiguous-chunk remap plus `GROUP_M = 4`,
used only when the grid has >= 4·256 workgroups and a multiple of 8; otherwise linear."

fp8_gemm_4wave.py is not on this machine, so the code description is not read here. What the gate implies for an
author (the remap + GROUP_M=4 order pays only at >= 1024 workgroups, linear below) is measured on the delivered FP8
8-wave kernel (gemm_a8w8 n=6288 k=7168, 256-wide tiles, 25 N tiles) by forcing its 8-wave tile order:
linear (xcd_swizzle=0), XCD chunk remap + GROUP_M=4, and the delivered remap (GROUP_M 5 at m=2048, 8 above).
Grid of the 8-wave launch: m=2048 250 WG, m=4096 500, m=8192 750 (+ 4-wave tail), m=12288 1200, m=16384 1600.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__gemm__26_schedule_and_locality_2_tile_order_acros", "page": "flydsl/gemm.md",
        "statements": [318]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
MS = (2048, 4096, 8192, 12288, 16384)
WG = {2048: 250, 4096: 500, 8192: 750, 12288: 1200, 16384: 1600}


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in MS]))
    delivered = kb.load_impl(TEMPLATE)
    linear = kb.load_dir(HERE / "linear")
    group4 = kb.load_dir(HERE / "group4")
    arms = {"delivered XCD remap GROUP_M 5/8": delivered.run, "linear order": linear.run,
            "XCD chunk remap GROUP_M 4": group4.run}
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, fn in arms.items():
            r = kb.accuracy(task, fn, case)
            acc[f"{case} {label}"] = {k: v.get("snr_db", v) for k, v in r.items()}
            print(case, label, r)
        t = kb.time_kernels(task, case, dict(arms, **{"delivered (copy)": delivered.run}))
        place = {"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m, "workgroups_8w": WG[m], "tile": "256x256 8-wave"}
        # the gate's implication: GROUP_M=4 remap beats linear only at >= 1024 WG; claim 'a' there, 'b' below
        claim = "a" if WG[m] >= 1024 else "b"
        points.append(kb.point(place, t["XCD chunk remap GROUP_M 4"], t["linear order"],
                               labels=("XCD chunk remap GROUP_M 4", "linear order"), claim=claim, line=318))
        points.append(kb.point(place, t["delivered XCD remap GROUP_M 5/8"], t["linear order"],
                               labels=("delivered XCD remap GROUP_M 5/8", "linear order"), line=318))
        if m == 4096:
            points.append(kb.point(place, t["delivered XCD remap GROUP_M 5/8"], t["delivered (copy)"],
                                   labels=("delivered", "delivered (copy)"), control=True, line=318))
    return {"points": points, "accuracy": acc,
            "finding": "8-wave FP8 GEMM n=6288 k=7168: XCD remap + GROUP_M vs linear tile order across 250..1600 workgroups"}
