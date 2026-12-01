"""gemm/epilogue.md section 3, line 111:
"First, see whether the reorder can be an address change. When the output column is the B operand's slow axis (NT:
output column = B row), permute B's rows in the G2S fill: within each 2W-row block, LDS row W*t + m takes global row
2*m + t ... (field, E10) This gave +2.4-2.8% on a grouped fp8 NT GEMM (three token distributions):
buffer_store_short 160->32, buffer_store_dword 0->64 ..."
Line 110 "How to choose:" is the list's heading.

E10's kernel (a grouped fp8 NT GEMM of another project) is not on this machine. The relation is general for an NT GEMM
whose lanes store C from registers: measured on the delivered bf16 GEMM N=2048 K=2048 (5a9a1fa1, m 256..4096), whose
builder fills B with exactly this perfect shuffle (PAIR, `_src_offsets(..., perm=True)`) so that fragments 2j, 2j+1
of a lane hold adjacent columns and C goes out as paired-dword (4 B) stores.
  arm "row-permuted B fill, 4 B paired stores": the delivered kernel.
  arm "B fill in order, 2 B scalar stores"     : n2048_k2048_scalar/ (PAIR=False, one buffer_store_short per value);
                                                  everything else identical.
m=256 runs the delivered K-split route (KW=4, which never pairs), so the arms differ only at m 512..4096.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [110, 111]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k2048/5a9a1fa180113692.json"
TILES = {512: "64x64", 1024: "128x64", 2048: "128x128", 4096: "256x128"}


def run():
    points = []
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in TILES]))
    paired = kb.load_impl(T)
    scalar = kb.load_dir(os.path.join(HERE, "n2048_k2048_scalar"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in (("paired", paired), ("scalar", scalar)):
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)
        arms = {"paired": paired.run, "scalar": scalar.run}
        if m == 2048:
            arms["paired_again"] = paired.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 2048, "k": 2048, "m": m, "tile": TILES[m], "C_bytes": m * 2048 * 2}
        points.append(kb.point(dict(place), t["paired"], t["scalar"],
                               labels=("row-permuted B fill, 4 B paired-dword C stores",
                                       "B fill in order, 2 B scalar C stores"),
                               claim="a", original=False, line=111))
        if m == 2048:
            points.append(kb.point(dict(place), t["paired"], t["paired_again"],
                                   labels=("row-permuted B fill", "row-permuted B fill again"), control=True, line=111))
    return {"points": points, "finding": "row-permuted B fill (paired dword stores) vs in-order fill (short stores) "
                                         "on the bf16 N2048 K2048 GEMM, m 512..4096"}
