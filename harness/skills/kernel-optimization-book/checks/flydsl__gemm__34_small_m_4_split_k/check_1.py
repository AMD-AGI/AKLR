"""flydsl/gemm.md, small_m §4 Split-K, line 390 (unmarked, no evidence):

  "Split-K must divide K, each split must be whole `tile_k` steps and hold at least `stages` of them; the catalog
   offers 1–13 (`gemm_kernels.py:80-81, 216-226`; the `stages` floor is asserted in `splitk_hgemm.py:155`)."

The statement describes code. This check runs that code: aiter's FlyDSL HGEMM builder at dbd8bf5bd (the file the
page cites, carried verbatim by the delivered kernel gemm_n3584_k512/243648f4674e3d98, copied to carried_splitk/)
is asked to build each configuration on either side of each constraint, and every one it builds is checked for
accuracy. The same constraints are probed on the aiter this stack imports (aiter.ops.flydsl.gemm_kernels
.flydsl_hgemm, gfx950 FT policy). Value points: measured = [1.0] if the builder builds it (carried builder: and its
output is within 40 dB SNR of the baseline; served aiter: it runs, SNR recorded), [0.0] if it refuses; `statement_says` gives what the page predicts.
Then split-K depth at small m is timed on the carried builder (the decision the rule constrains), with a control.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "flydsl__gemm__34_small_m_4_split_k", "page": "flydsl/gemm.md", "statements": [390]}
HERE = os.path.dirname(os.path.abspath(__file__))
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3584_k512/243648f4674e3d98.json"
SMALL = dict(TILE_M=16, TILE_N=32, BLOCK_M_WARPS=1, BLOCK_N_WARPS=1)
MIN_SNR = 40.0  # the delivered kernel reads 47.5 dB at n=1024,k=7168,m=16; split-K adds fp32 partial rounding


def _snr(task, run, case):
    return kb.accuracy(task, run, case)["out"]["snr_db"]


def run():
    points, notes = [], []
    mod = kb.load_dir(os.path.join(HERE, "carried_splitk"))
    n, k = 1024, 7168
    task = kb.Task(kb.schema_text(DELIVERED, axes={"n": n, "k": k}, workloads=[{"m": 16}]))
    case = task.cases[0]
    m = int(case.split("=")[1])

    # ---- carried builder (dbd8bf5bd): what each constraint does
    probes = [  # split_k, tile_k, stages, b_to_lds, what the statement says, which rule it probes
        (7, 256, 2, False, 1, "divides K, 4 whole steps >= stages"),
        (3, 256, 2, False, 0, "does not divide K"),
        (8, 256, 2, False, 0, "divides K, 896 is not whole 256-steps"),
        (14, 256, 2, False, 1, "2 steps == stages (floor met); outside the 1-13 catalog"),
        (14, 256, 3, True, 0, "2 steps < stages=3"),
        (7, 256, 4, True, 1, "4 steps == stages=4"),
        (7, 256, 5, True, 0, "4 steps < stages=5"),
        (28, 256, 2, False, 0, "1 step < stages=2"),
        (28, 128, 2, False, 1, "2 steps of 128 == stages"),
        (7, 256, 4, False, 1, "stages=4 without B_TO_LDS (not in the statement)"),
    ]
    for sk, tk, st, blds, says, why in probes:
        cfg = dict(SMALL, SPLIT_K=sk, TILE_K=tk, STAGES=st, B_TO_LDS=blds)
        built, snr = 0.0, None
        try:
            fn = mod.make(**cfg)
            snr = _snr(task, fn, case)
            built = 1.0 if snr >= MIN_SNR else 0.0
        except AssertionError:
            pass
        points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "builder": "aiter dbd8bf5bd splitk_hgemm",
                                "split_k": sk, "tile_k": tk, "stages": st, "b_to_lds": blds},
                               [built], what=f"builds and matches baseline: {why}", unit="count", line=390,
                               statement_says=says, snr_db=snr, original=True))
        notes.append(f"carried sk={sk} tk={tk} st={st} blds={blds}: built={int(built)} says={says} snr={snr}")

    # ---- the aiter this stack imports (flydsl_hgemm, gfx950 FT)
    import torch
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm
    call = task.kernel_call(case)
    head_probes = [  # split_k, block_k, stages, what the dbd8bf5bd rule would say
        (3, 64, 2, 0, "does not divide K"),
        (8, 256, 2, 0, "896 is not whole 256-steps"),
        (112, 64, 2, 0, "1 step per split < stages=2 (>= stages-1)"),
        (112, 64, 3, 0, "1 step per split < stages-1=2"),
        (56, 64, 3, 0, "2 steps per split < stages=3 (== stages-1)"),
        (7, 256, 2, 1, "divides K, 4 whole steps"),
    ]
    for sk, bk, st, says, why in head_probes:
        fn = (lambda sk=sk, bk=bk, st=st: lambda *, a, b, trans_b, bias, out_dtype, out: flydsl_hgemm(
            a, b, out=out, block_m=16, block_n=64, block_k=bk, stages=st, split_k=sk, m_waves=1, n_waves=2))()
        built, snr = 0.0, None
        try:
            snr = _snr(task, fn, case)
            built = 1.0  # built and ran; its SNR is recorded beside (deep splits lose accuracy)
        except (AssertionError, ValueError, RuntimeError):
            pass
        points.append(kb.value({"op": "gemm", "n": n, "k": k, "m": m, "builder": "aiter served (flydsl_hgemm ft)",
                                "split_k": sk, "tile_k": bk, "stages": st},
                               [built], what=f"builds and runs: {why}", unit="count", line=390,
                               statement_says=says, snr_db=snr))
        notes.append(f"served sk={sk} bk={bk} st={st}: built={int(built)} old-rule-says={says} snr={snr}")

    # ---- split-K depth at small m, carried builder
    timed = [
        # (n, k, m, (label_a, cfg_a), (label_b, cfg_b))
        (n, k, 16, ("split-K 7, tile_k 256", dict(SMALL, SPLIT_K=7, TILE_K=256)),
         ("no split, tile_k 256", dict(SMALL, SPLIT_K=1, TILE_K=256))),
        (n, k, 16, ("split-K 14 (floor, outside catalog), tile_k 256", dict(SMALL, SPLIT_K=14, TILE_K=256)),
         ("split-K 7, tile_k 256", dict(SMALL, SPLIT_K=7, TILE_K=256))),
        (3584, 512, 32, ("split-K 2, tile_k 128", dict(TILE_M=32, TILE_N=32, TILE_K=128, BLOCK_M_WARPS=1,
                                                       BLOCK_N_WARPS=2, SPLIT_K=2)),
         ("no split, tile_k 256 (delivered config)", dict(TILE_M=32, TILE_N=32, TILE_K=256, BLOCK_M_WARPS=1,
                                                          BLOCK_N_WARPS=2))),
        (n, k, 16, ("split-K 28 (floor), tile_k 128", dict(SMALL, SPLIT_K=28, TILE_K=128)),
         ("split-K 14 (floor), tile_k 256", dict(SMALL, SPLIT_K=14, TILE_K=256))),
    ]
    for tn, tk_, tm, (la, ca), (lb, cb) in timed:
        t = kb.Task(kb.schema_text(DELIVERED, axes={"n": tn, "k": tk_}, workloads=[{"m": tm}]))
        c = t.cases[0]
        mm = int(c.split("=")[1])
        fa, fb = mod.make(**ca), mod.make(**cb)
        for label, f in ((la, fa), (lb, fb)):
            s = _snr(t, f, c)
            assert s >= MIN_SNR, (label, c, s)
        times = kb.time_kernels(t, c, {la: fa, lb: fb})
        points.append(kb.point({"op": "gemm", "n": tn, "k": tk_, "m": mm}, times[la], times[lb],
                               labels=(la, lb), claim=None, line=390, original=(tn == 3584)))
    # control: the same arm under two labels
    f7 = mod.make(**dict(SMALL, SPLIT_K=7, TILE_K=256))
    times = kb.time_kernels(task, case, {"split7 x": f7, "split7 y": f7})
    points.append(kb.point({"op": "gemm", "n": n, "k": k, "m": m}, times["split7 x"], times["split7 y"],
                           labels=("split-K 7 (copy 1)", "split-K 7 (copy 2)"), control=True, line=390))

    return {"points": points, "notes": notes,
            "finding": "dbd8bf5bd's builder enforces k % split_k == 0, whole tile_k steps and >= stages steps "
                       "per split (and stages > 2 only with B_TO_LDS); the served aiter lifts the first two for FT "
                       "and lowers the floor to stages-1; split-K timing at small m in points."}
