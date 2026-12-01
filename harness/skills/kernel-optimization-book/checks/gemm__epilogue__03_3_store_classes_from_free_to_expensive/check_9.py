"""gemm/epilogue.md section 3, line 111 (second kernel) and line 128 (narrow tiles): the row-permuted B fill as an
address change that turns a lane's two 8 B fragment stores into one 16 B store, at small m.

Kernel: the delivered bf16 GEMM N=7168 K=512 for m 2..64 (862651698bc1ad5b), whose config table has a PAIR flag: B
rows filled so that "within each 32-row block, LDS row 16j+4q+v holds column 8q+4j+v", a lane's two N fragments then
hold 8 adjacent columns stored as one 16 B vector. Arm n7168_k512_small_nopair: the same source with PAIR off on every
row (B rows in order, one 8 B store per fragment). The m=32 row (32x32 tiles, one fragment per wave) has no PAIR.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [111, 128]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k512/862651698bc1ad5b.json"
TILES = {16: "16x64", 64: "32x64", 128: "64x64"}


def run():
    points = []
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in TILES]))
    paired = kb.load_impl(T)
    plain = kb.load_dir(os.path.join(HERE, "n7168_k512_small_nopair"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in (("paired", paired), ("plain", plain)):
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)
        arms = {"paired": paired.run, "plain": plain.run}
        if m == 64:
            arms["paired_again"] = paired.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 512, "m": m, "tile": TILES[m], "C_bytes": m * 7168 * 2}
        points.append(kb.point(dict(place), t["paired"], t["plain"],
                               labels=("row-permuted B fill, 16 B C stores", "B fill in order, 8 B C stores"),
                               claim="a", line=111))
        if m == 64:
            points.append(kb.point(dict(place), t["paired"], t["paired_again"],
                                   labels=("row-permuted B fill", "row-permuted B fill again"), control=True, line=111))
    return {"points": points, "finding": "row-permuted B fill (16 B C stores) vs in-order fill (8 B) at N7168 K512 m 16-128"}
