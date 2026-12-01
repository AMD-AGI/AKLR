"""flydsl/gemm.md, schedule_and_locality §2 Tile order across XCDs, line 318 (unmarked, no evidence):
"FlyDSL's own `_xcd_swizzle` (`kernels/gemm/fp8_gemm_4wave.py`) is a contiguous-chunk remap plus `GROUP_M = 4`,
used only when the grid has >= 4·256 workgroups and a multiple of 8; otherwise linear."

Small grids (one round or less on 256 CUs): the delivered FP8 gemm_a8w8 n=6288 k=7168 runs its 4-wave
tile_m x 128 kernel for m <= 1024 (50 N tiles) with an XCD remap + GROUP_M (8 or 5) order; the arm 'small_linear'
forces that launch's order linear. Grid: m=64 50 WG, m=256 200, m=640 250, m=1024 400.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__gemm__26_schedule_and_locality_2_tile_order_acros", "page": "flydsl/gemm.md",
        "statements": [318]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
# m -> (tile_m, delivered GROUP_M, workgroups)
PLACES = {64: (64, 8, 50), 256: (64, 8, 200), 640: (128, 5, 250), 1024: (128, 4, 400)}


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    delivered = kb.load_impl(TEMPLATE)
    linear = kb.load_dir(HERE / "small_linear")
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        tm, gm, wg = PLACES[m]
        for label, fn in (("delivered", delivered.run), ("linear", linear.run)):
            acc[f"{case} {label}"] = {k: v.get("snr_db", v) for k, v in kb.accuracy(task, fn, case).items()}
        t = kb.time_kernels(task, case, {"remap": delivered.run, "linear": linear.run, "remap (copy)": delivered.run})
        place = {"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m, "workgroups": wg, "tile": f"{tm}x128 4-wave"}
        points.append(kb.point(place, t["remap"], t["linear"],
                               labels=(f"XCD chunk remap GROUP_M {gm}", "linear order"), claim="b", line=318))
        if m == 640:
            points.append(kb.point(place, t["remap"], t["remap (copy)"], labels=("remap", "remap (copy)"),
                                   control=True, line=318))
    return {"points": points, "accuracy": acc,
            "finding": "4-wave FP8 GEMM n=6288 k=7168, 50..400 workgroups: XCD remap + GROUP_M vs linear tile order"}
