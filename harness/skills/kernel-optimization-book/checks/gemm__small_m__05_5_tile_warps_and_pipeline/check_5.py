"""gemm/small_m.md section 5, lines 245 (E116), 254 (E58 part) and 260 (E117).

line 245: "Against torch.matmul ..., one such launch [a narrow output tile whose workgroup reduces the whole K, split
over its waves, split-K 1], as the first kept change, gained on the mean over each run's cases on all 14 bf16 shapes
measured (N 64-28672, K 512-7168, m 1-128) ... two lost to it at their largest m: N=512, K=4096, m=64 by 7.7%;
N=6144, K=4096, m=128 by 3.8%."  The first-kept-change kernels are not on this machine; the runs' delivered final
kernels are, at their own shapes: those are raced against torch.matmul here (the relation, on the kernels that
exist).

line 254 (E59): "at K=35840 (N=7168), cross-block split-K 8 on 256-wide tiles beat it by 3-8% at M=8 and M=24 with
each split folding its share in the launch after polling its peers' flags". The split-K 8 arm is the delivered
n7168_k35840 kernel (32x256x64 tiles, split 8, flag-polling fold: E59's own arm); the run's narrow-tile kernel is
not here, so two whole-K narrow tiles that are (skw at 16x16, aiter's HGEMM at 32x32) stand in for it.

line 254 (E58): "on an N=6144 decode GEMM, tile_n 16 and 32 added to aiter's own FlyDSL catalog read 42.39 and
38.45 us against 30.10 for its tile_n 64 with split-K 2" (M and K not recorded: M=8, K 4096 and 16384 here).

line 260 (E117): "At N=6144, K=6144, with L2 cold, it beat a 4-way cross-workgroup split-K with a fold launch at
m=32 (16.49 against 18.40 us ...). At m=64 it lost to torch.matmul (21.78-22.15 against 20.81-20.85 us) while the
split-K beat torch.matmul by 7.3%; at m=128 the split-K beat torch.matmul by 27.4% and the narrow tile was not
timed."  Both arms are in the delivered n6144_k6144 kernel (n6144k6144/kernel.py: delivered source plus make_run).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md",
        "statements": [245, 254, 260]}
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl"
TORCH = "torch.matmul"


def torch_matmul(*, a, b, trans_b, bias, out_dtype, out):
    import torch
    torch.matmul(a, b.t(), out=out)


def run():
    points, notes = [], []

    # ---- line 260: strip (one launch) / split-K 4 + fold launch / torch.matmul at n6144 k6144 ----------------------
    v = kb.load_dir(os.path.join(c.HERE, "n6144k6144"))
    strip, split = "strip, 8 waves split K, one launch", "split-K 4 across workgroups + fold launch"
    # the builder's split-K needs m % 64 == 0: at m=32 the cross-workgroup split-K arm is aiter's (split-K 4, partials
    # reduced by atomics in the same launch, no fold launch), named as such
    aiter_split = "aiter split-K 4, atomics in the launch (t32x96x128 x3)"
    for m, strip_cfg, split_cfg in ((32, (256, 4), None), (64, (256, 3), (128, 3, "launch")),
                                    (128, (256, 2), (64, 5, "launch"))):
        runs = {strip: v.make_run("strip", strip_cfg), TORCH: torch_matmul}
        if split_cfg:
            runs[split] = v.make_run("splitk", split_cfg)
        else:
            runs[aiter_split] = c.hgemm(32, 96, 128, 3, 4, 1, 2, 1)
        if m == 32:
            runs[strip + " (again)"] = runs[strip]
        times, snr = c.race(6144, 6144, m, runs)
        notes.append(f"n6144 k6144 m={m} snr {snr}")
        place = {"op": "gemm", "n": 6144, "k": 6144, "m": m}
        other = split if split_cfg else aiter_split
        if strip in times and other in times:
            points.append(kb.point({**place, "strip": strip_cfg, "split": (split_cfg or (128, 3))[:2]}, times[strip],
                                   times[other], labels=(strip, other), claim="a" if m == 32 else None,
                                   original=m == 32, line=260))
        if strip in times:
            points.append(kb.point(place, times[strip], times[TORCH], labels=(strip, TORCH),
                                   claim="b" if m == 64 else None, original=m == 64, line=260))
        if other in times:
            points.append(kb.point(place, times[other], times[TORCH], labels=(other, TORCH),
                                   claim="a" if m >= 64 else None, original=m >= 64, line=260))
        if strip + " (again)" in times:
            points.append(kb.point(place, times[strip], times[strip + " (again)"], labels=(strip, strip + " (again)"),
                                   control=True, line=260))

    # ---- line 245: the runs' delivered small-m kernels against torch.matmul ----------------------------------------
    delivered = [
        ("gemm_n512_k4096/2b317e922d5da7e6.json", 512, 4096, (8, 64), "waves split K, packed rows, fixed-order fold"),
        ("gemm_n6144_k4096/c735728bd507cf29.json", 6144, 4096, (8, 128), "a strip a CU, waves split K"),
        ("gemm_n1024_k7168/339a1e8f35d37e20.json", 1024, 7168, (8, 128), "skw: waves split K, private LDS rings"),
        ("gemm_n4096_k2048/1e5f6ad3b4de2f6f.json", 4096, 2048, (8, 128), "band a workgroup, waves split K"),
        ("gemm_n28672_k512/9849ffb29977d6f1.json", 28672, 512, (8, 64), "LDS ring of K chunks, one launch"),
        ("gemm_n2048_k2048/340a6d0c546989bc.json", 2048, 2048, (8, 128), "in-workgroup split-K, private LDS"),
    ]
    for path, n, k, ms, what in delivered:
        kern = kb.load_impl(os.path.join(IMPLS, path))
        label = f"delivered {path.split('/')[0]} ({what})"
        for m in ms:
            times, snr = c.race(n, k, m, {label: kern.run, TORCH: torch_matmul})
            notes.append(f"n{n} k{k} m={m} snr {snr}")
            orig = (n, k, m) in ((512, 4096, 64), (6144, 4096, 128))
            points.append(kb.point({"op": "gemm", "n": n, "k": k, "m": m}, times[label], times[TORCH],
                                   labels=(label, TORCH), claim="a", original=orig, line=245))

    # ---- line 254 (E59): N=7168, K=35840: the delivered kernel (32x256x64 tiles, split-K 8, each tile's splits folded
    # in the same launch by the owner after polling its peers' flags) against two whole-K narrow tiles
    k35 = kb.load_impl(os.path.join(IMPLS, "gemm_n7168_k35840/7a3e4369839c9930.json"))
    sk8 = "delivered: 32x256x64 tiles, split-K 8, fold in the launch after polling flags"
    for m in (8, 24):
        runs = {sk8: k35.run,
                "skw: 16x16 tile, 4 waves split the whole K, private rings (448 workgroups)": c.skw().make_run((4, 16, 6)),
                "aiter t32x32x256 x3, whole K a workgroup, 2 N-waves (224 workgroups)": c.hgemm(32, 32, 256, 3, 1, 1, 2, 1)}
        times, snr = c.race(7168, 35840, m, runs)
        notes.append(f"E59 n7168 k35840 m={m} snr {snr}")
        for other in list(runs)[1:]:
            if other in times:
                points.append(kb.point({"op": "gemm", "n": 7168, "k": 35840, "m": m}, times[sk8], times[other],
                                       labels=(sk8, other), claim="a", original=True, line=254))

    # ---- line 254 (E58): aiter catalog, tile_n 16 / 32 split-K 1 against tile_n 64 split-K 2, N=6144 M=8 --------------
    for k in (4096, 16384):
        n64 = "aiter t16x64x128 x3, split-K 2 (192 workgroups)"
        runs = {n64: c.hgemm(16, 64, 128, 3, 2, 1, 2, 1),
                "aiter t16x32x128 x3, split-K 1 (192 workgroups)": c.hgemm(16, 32, 128, 3, 1, 1, 2, 1),
                "aiter t16x16x128 x3, split-K 1 (384 workgroups)": c.hgemm(16, 16, 128, 3, 1, 1, 1, 1)}
        times, snr = c.race(6144, k, 8, runs)
        notes.append(f"E58 n6144 k{k} m=8 snr {snr}")
        for other in list(runs)[1:]:
            if other in times:
                points.append(kb.point({"op": "gemm", "n": 6144, "k": k, "m": 8}, times[n64], times[other],
                                       labels=(n64, other), claim="a", original=False, line=254))
    return {"points": points, "notes": notes,
            "finding": "delivered narrow-tile kernels against torch.matmul; strip vs split-K+fold at n6144 k6144"}
