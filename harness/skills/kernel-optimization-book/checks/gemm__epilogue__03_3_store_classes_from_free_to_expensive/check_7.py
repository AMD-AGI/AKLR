"""gemm/epilogue.md section 3, the cross-lane store classes on a kernel that is here.

Line 118: "When the output column is the operand's fast axis (NN/TN), use the row merge ... Pack each row pair
(v_cvt_pk_bf16_f32) first, then swap the packed dwords. (E11) Swapping unpacked f32 values on a grouped fp8 GEMM took
64 permlanes and gained +0.13%; swapping packed pairs took 32 and gained +0.43-0.83% ... Price a cross-lane
primitive by the output values it moves per instruction."
Line 124: "(E12, E9) On grouped GEMMs of the same family, every other option that paid cross-lane VALU or an LDS round
trip for a wider store lost: CShuffle -21% ..., DPP pairing -1.1% ..., a transposed-accumulator wide store -0.7 to
-4.1% ... The gains were the free address permutation and the packed-row merge above."

E11/E12/E9's grouped fp8 / MXFP4 kernels are not on this machine. The relations are measured on the delivered bf16
GEMM N=7168 K=1536 (f3ec187f, NT, MFMA operands swapped so a lane holds 4 adjacent columns of one row) with four
epilogues built from its source (make_variants.py), all bit-identical in output:
  delivered            : CShuffle (8 B LDS writes, barrier, 16 B global stores)
  n7168_k1536_direct   : register-direct, 8 B per lane per fragment, no cross-lane op
  n7168_k1536_rowmerge : row merge, packed: cvt to bf16 pairs, 1 permlane16_swap per packed dword (2 per fragment
                         pair), then one 16 B store per lane per fragment pair
  n7168_k1536_rowmerge_f32 : row merge, unpacked: 4 permlane16_swap of f32 values per fragment pair, then cvt, 16 B store
At m <= 128 the tiles have one 16-column fragment per wave, so the row-merge arms fall back to the direct store there;
places are m >= 256.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [118, 124]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k1536/f3ec187fc9c5a36c.json"
TILES = {256: "128x128 nonpersistent", 893: "128x128 nonpersistent", 2732: "160x256 persistent 8-wave",
         16384: "256x256 persistent 8-wave"}


def run():
    points = []
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in TILES]))
    arms_k = {"cshuffle": kb.load_impl(T),
              "direct": kb.load_dir(os.path.join(HERE, "n7168_k1536_direct")),
              "rm_packed": kb.load_dir(os.path.join(HERE, "n7168_k1536_rowmerge")),
              "rm_f32": kb.load_dir(os.path.join(HERE, "n7168_k1536_rowmerge_f32"))}
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in arms_k.items():
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)
        arms = {k: v.run for k, v in arms_k.items()}
        if m == 893:
            arms["rm_packed_again"] = arms_k["rm_packed"].run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 1536, "m": m, "tile": TILES[m]}
        points.append(kb.point(dict(place), t["rm_packed"], t["rm_f32"],
                               labels=("row merge, packed bf16 dwords swapped (1 permlane16_swap / 2 values)",
                                       "row merge, f32 values swapped (1 permlane16_swap / 1 value)"),
                               claim="a", original=False, line=118))
        points.append(kb.point(dict(place), t["rm_packed"], t["direct"],
                               labels=("row merge, packed, 16 B stores", "direct register store, 8 B per lane"),
                               claim="a", original=False, line=118))
        points.append(kb.point(dict(place), t["direct"], t["cshuffle"],
                               labels=("direct register store, 8 B per lane (no cross-lane op)",
                                       "CShuffle via LDS, 16 B stores"),
                               claim="a", original=False, line=124))
        points.append(kb.point(dict(place), t["rm_packed"], t["cshuffle"],
                               labels=("row merge, packed, 16 B stores", "CShuffle via LDS, 16 B stores"),
                               claim="a", original=False, line=124))
        if m == 893:
            points.append(kb.point(dict(place), t["rm_packed"], t["rm_packed_again"],
                                   labels=("row merge, packed", "row merge, packed again"), control=True, line=118))
    return {"points": points, "finding": "row merge packed vs f32, against direct and CShuffle, bf16 N7168 K1536"}
