"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", line 160 (E17), and the relation
of line 154 (E8: a one-launch split with the fold beats the unsplit kernel, and the placement of tiles and splits on
XCDs decides it):
160 "- *(field, E17)* N=384, K=7168, m=256 (split 4, 32x64 tiles, each XCD a block of tiles with all their splits):
    8.48-8.50 us against 9.44-9.47 for the kernel's whole-K path. The XCD grouping set the size of the gain: with
    1 x 6 tiles per XCD the split read 11.17 us. ..."

Arms from the delivered N=384 K=7168 kernel (n384_arms/ = gemm_n384_k7168/f6d4b839f507a44f with a factory added;
the builders are unchanged at mode "full"):
  split 4, per-element tagged slots, 32x64 tiles, XG=4 (2 M-tiles x 3 N-tiles per XCD): the delivered m-256 config
  split 4 as above, XG=8 (1 x 6 tiles per XCD)
  whole K in one workgroup (4 waves split K), 16x16 tiles, the delivered m 98-154 config (XG 0)
Places: m=256 (the evidence's), m=64 (split on 16x64 tiles, 96 workgroups; the whole-K arm is the delivered m-56/70
config with 8-row tiles), m=140 and 196 (the 8 x 6 grid of 32-row tiles, rows past m not stored, as the delivered
kernel runs m 168-224), m=512 (16 x 6 tiles, 384 workgroups, against 768 whole-K workgroups).
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n384_k7168/f6d4b839f507a44f.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [154, 160]}
SNR_MIN = 45.0

WHOLE_CFG = (4, 16, 4, 16, None, 27)
PLACES = {  # m -> (split XG=4 cfg, split XG=8 cfg or None, whole-K cfg)
    64: ((4, 16, 64, 4, 2, 5, 4, 4), None, (4, 16, 6, 16, 8, 1)),
    140: ((4, 32, 64, 4, 2, 5, 4, 8), None, WHOLE_CFG),
    196: ((4, 32, 64, 4, 2, 5, 4, 8), None, WHOLE_CFG),
    256: ((4, 32, 64, 4, 2, 5, 4, 8), (4, 32, 64, 4, 2, 5, 8, 8), WHOLE_CFG),
    512: ((4, 32, 64, 4, 2, 5, 4, 16), (4, 32, 64, 4, 2, 5, 8, 16), WHOLE_CFG),
}


def per_xcd(cfg):
    W, TM, TN, S, R, ROT, XG, MT = cfg
    return f"{MT // XG} x {384 // TN * XG // 8} tiles per XCD"


def run():
    mod = kb.load_dir(os.path.join(HERE, "n384_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        sk4, sk8, wk = PLACES[m]
        SPLIT = f"split 4, tagged slots, {sk4[1]}x{sk4[2]} tiles, {per_xcd(sk4)}"
        WHOLE = f"whole K in the workgroup, {wk[3] if wk[4] is None else wk[4]}x{wk[1]} tiles"
        arms = {"split": mod.make_run(m, "split", sk4), "whole": mod.make_run(m, "whole", wk)}
        if sk8:
            arms["split xg8"] = mod.make_run(m, "split", sk8)
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            assert snr >= SNR_MIN, (case, label, snr)
        if m == 256:
            arms["split (copy)"] = arms["split"]
        t = kb.time_kernels(task, case, arms)
        MT = sk4[7]
        place = {"op": "gemm", "n": 384, "k": 7168, "m": m, "split_tiles": MT * 384 // sk4[2],
                 "split_workgroups": MT * 384 // sk4[2] * sk4[3]}
        points.append(kb.point(place, t["split"], t["whole"], labels=(SPLIT, WHOLE),
                               claim="a" if m == 256 else None, original=m == 256, line=160))
        if sk8:
            points.append(kb.point(place, t["split"], t["split xg8"],
                                   labels=(SPLIT, f"split 4, tagged slots, 32x64 tiles, {per_xcd(sk8)}"),
                                   claim="a" if m == 256 else None, original=m == 256, line=160))
        if m == 256:
            points.append(kb.point(place, t["split"], t["split (copy)"], labels=(SPLIT, SPLIT + " (copy)"),
                                   control=True, line=160))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "one-launch split 4 with per-element tagged slots against the whole-K path and against 1x6 XCD grouping, N=384 K=7168"}
