"""gemm/epilogue.md section 3, line 128, E13: "C stored straight from registers against the LDS-staged store: 8 B stores
in the non-persistent kernel 195.0 / 121.2 against 165.0 / 102.5 us at m=16384 / 9397 ... (bf16 GEMM N 7168 x K 768)".

Kernel: the delivered bf16 GEMM N=7168 K=768 (be15706702063e46, m 8..16384). Its m > 4096 rows run the persistent
256x256 pipelined builder ("p"), whose epilogue stages C per wave through LDS (epilogue_slice). Arm n7168_k768_direct:
the same source with only epilogue_slice replaced by per-fragment 8 B register stores (operands are already swapped,
so a lane holds 4 adjacent columns). At m=9397 the 12288 bucket also runs a 96x64 tail launch over the last 181 rows,
which keeps its own (staged) epilogue in both arms.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [128]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k768/be15706702063e46.json"
TILES = {6144: "256x256 persistent", 9397: "256x256 persistent + 96x64 tail", 16384: "256x256 persistent"}


def run():
    points = []
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in TILES]))
    staged = kb.load_impl(T)
    direct = kb.load_dir(os.path.join(HERE, "n7168_k768_direct"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in (("staged", staged), ("direct", direct)):
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)
        arms = {"staged": staged.run, "direct": direct.run}
        if m == 16384:
            arms["staged_again"] = staged.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 768, "m": m, "tile": TILES[m]}
        points.append(kb.point(dict(place), t["staged"], t["direct"],
                               labels=("C staged per wave through LDS, 16 B stores", "direct register store, 8 B per lane"),
                               claim="a", original=m in (9397, 16384), line=128))
        if m == 16384:
            points.append(kb.point(dict(place), t["staged"], t["staged_again"],
                                   labels=("staged", "staged again"), control=True, line=128))
    return {"points": points, "finding": "LDS-staged vs 8 B register-direct C store on the persistent N7168 K768 GEMM"}
