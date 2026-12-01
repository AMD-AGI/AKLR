"""gemm/epilogue.md section 3, line 128 (E38 part): "Register-direct versus LDS-staged C stores ... were different
comparisons on these bf16 kernels at m 256-4096. On grids whose B fill permuted rows so each lane held adjacent
columns: at N=7168, K=512 (m <= 2048) ... +0.87% over five m (... m 1024-2048 +0.1-0.3%) ... It did not win on the
two-round m=4096 of the N=7168 kernel ... At N=3584, K=512 it was mixed on tiles up to 128 wide: it won at m=256 on
32x112 tiles (...; on the 64x64 tile that later replaced it, it lost 0.10 us, and the kept 64x64 row stages C through
LDS) and at m=1024 on 128x128 (-0.09 us, kept), lost at m=512 on 64x112 ..."

The kernels of E38 are delivered here with the store as a builder knob:
  gemm_n7168_k512/869d8015 : C_DIRECT on its pipelined rows (m 1024, 2048: register-direct; m 4096: LDS-staged).
  gemm_n3584_k512/ecae7e3c : CDIR (m 1024: register-direct with CDOV overlap; m 256 64x64 and m 512 64x128: staged).
Arm "flip" (folders n7168_k512_flip, n3584_k512_flip) is the delivered source with only that knob flipped per row
(at N=3584 m=1024 CDOV goes with CDIR, as the builder requires). Not flippable: N=7168 m=2048 (the staged path
needs 180224 B of LDS at that tile, over the 163840 B limit) and N=3584 m=512 (the builder asserts CDIR off with ROT). Claims as the page reports them: N=7168 m=1024
+0.1-0.3% (under the 1% floor: tie), m=4096 "did not win" (tie); N=3584 m=256 64x64 direct lost 0.10 us of ~5 (b),
m=1024 direct -0.09 us (tie).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "gemm__epilogue__03_3_store_classes_from_free_to_expensive", "page": "gemm/epilogue.md",
        "statements": [128]}
HERE = os.path.dirname(os.path.abspath(__file__))
K7168 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k512/869d8015b4aaff53.json"
K3584 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3584_k512/ecae7e3c4af063b2.json"
# (template, flip folder, n, m, delivered is direct?, tile, claim on (direct, staged))
PLACES = [
    (K7168, "n7168_k512_flip", 7168, 1024, True, "TILE_M=128 pipelined", "tie"),
    (K7168, "n7168_k512_flip", 7168, 4096, False, "TILE_M=256 pipelined", "tie"),
    (K3584, "n3584_k512_flip", 3584, 256, False, "64x64", "b"),
    (K3584, "n3584_k512_flip", 3584, 1024, True, "128x128 (direct with CDOV overlap)", "tie"),
]


def run():
    points = []
    loaded = {}
    for tpl, folder, n, m, deliv_direct, tile, claim in PLACES:
        task = kb.Task(kb.schema_text(tpl, workloads=[{"m": m}]))
        case = task.cases[0]
        if tpl not in loaded:
            loaded[tpl] = (kb.load_impl(tpl), kb.load_dir(os.path.join(HERE, folder)))
        deliv, flip = loaded[tpl]
        for label, k in (("delivered", deliv), ("flip", flip)):
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 40, (n, m, label, acc)
        direct, staged = (deliv, flip) if deliv_direct else (flip, deliv)
        arms = {"direct": direct.run, "staged": staged.run}
        control = n == 7168 and m == 1024
        if control:
            arms["direct_again"] = direct.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "dtype": "bf16", "n": n, "k": 512, "m": m, "tile": tile, "C_bytes": m * n * 2}
        points.append(kb.point(dict(place), t["direct"], t["staged"],
                               labels=("register-direct C store from row-permuted B fill", "C staged through LDS"),
                               claim=claim, original=True, line=128))
        if control:
            points.append(kb.point(dict(place), t["direct"], t["direct_again"],
                                   labels=("register-direct", "register-direct again"), control=True, line=128))
    return {"points": points, "finding": "register-direct vs LDS-staged C store on the delivered N7168/N3584 K512 "
                                         "kernels' own knob"}
