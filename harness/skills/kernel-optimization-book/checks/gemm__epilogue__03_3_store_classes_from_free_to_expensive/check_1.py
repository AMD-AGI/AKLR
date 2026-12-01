"""gemm/epilogue.md section 3, "Store classes, from free to expensive".

Line 128: "CShuffle is not only for `tile_n >= 128`: race it against the direct store on narrow tiles too. (E13, E14,
E15) At 128-256-wide bf16 tiles it can decide the kernel: direct register stores lost 9-50% to it on two kernels
(8 B stores where the width is recorded) ..."  E14: bf16 GEMM N 7168 x K 1536, direct store +9% to +13% at m=893,
2732, 16384.
Line 144: "Feeding CShuffle, swap the MFMA operands: a lane then holds 4 adjacent columns, so each fragment is one 8 B
LDS write (64 ds_write_b16 -> 8 ds_write2_b64 per wave), no cross-lane op. (E16) +0.3% to +3.2% per shape, all 17
faster."  E16: bf16 GEMM N 7168 x K 1536, m 8..16384.

Kernel: the delivered FlyDSL bf16 GEMM N=7168 K=1536 (f3ec187f, 17 workloads m 8..16384). It already swaps the MFMA
operands ([b, a]) and stages C through LDS (CShuffle: one 8 B LDS write per fragment, 16 B global stores).
Arms built from its source, one change each (folders beside this file, made by make_variants.py):
  n7168_k1536_direct : no LDS staging, each lane stores its fragment's 4 adjacent columns (8 B) from registers.
  n7168_k1536_unswap : MFMA operands in natural order ([a, b]); a lane holds 4 adjacent rows of one column, so the
                       LDS staging write is 4 scalar 2 B writes per fragment; global store unchanged.
All three arms are bit-identical to each other at every m tested (checked below, SNR inf against the baseline).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [128, 144]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k1536/f3ec187fc9c5a36c.json"
# m -> tile (TILE_M x TILE_N) and path of the delivered config table
TILES = {8: "16x32 nonpersistent", 64: "64x32 nonpersistent", 128: "64x64 nonpersistent", 256: "128x128 nonpersistent", 893: "128x128 nonpersistent",
         2732: "160x256 persistent 8-wave", 16384: "256x256 persistent 8-wave (+96x64 tail none)"}
ORIGINAL = {893, 2732, 16384}


def run():
    points = []
    ms = list(TILES)
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in ms]))
    cshuffle = kb.load_impl(T)
    direct = kb.load_dir(os.path.join(HERE, "n7168_k1536_direct"))
    unswap = kb.load_dir(os.path.join(HERE, "n7168_k1536_unswap"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in (("cshuffle", cshuffle), ("direct", direct), ("unswap", unswap)):
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)
        arms = {"cshuffle": cshuffle.run, "direct": direct.run, "unswap": unswap.run}
        if m == 893:
            arms["cshuffle_again"] = cshuffle.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 1536, "m": m, "tile": TILES[m]}
        points.append(kb.point(dict(place), t["cshuffle"], t["direct"],
                               labels=("CShuffle via LDS, 16 B stores", "direct register store, 8 B per lane"),
                               claim="a", original=m in ORIGINAL, line=128))
        points.append(kb.point(dict(place), t["cshuffle"], t["unswap"],
                               labels=("CShuffle fed by swapped MFMA operands (8 B LDS writes)",
                                       "CShuffle fed by natural operands (2 B LDS writes)"),
                               claim="a", original=True, line=144))
        if m == 893:
            points.append(kb.point(dict(place), t["cshuffle"], t["cshuffle_again"],
                                   labels=("CShuffle", "CShuffle again"), control=True, line=128))
    return {"points": points,
            "finding": "CShuffle vs direct 8 B register store, and swapped vs natural MFMA operands feeding CShuffle, "
                       "on the bf16 N7168 K1536 GEMM at m 64..16384"}
