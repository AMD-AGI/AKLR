"""flydsl/gemm.md, small_m §3 Grid size at small M, line 384: the section's premise that reaching one M-block (a
tile_m >= M) matters at small M, behind "aiter's tuner `tile_m` filter reaches one M-block only when M <= 16 or M
is itself a catalog `tile_m` ... M=24 keeps only 16 and M=72 only 16-64".

Arms (aiter's FlyDSL a16w16 gfx950 kernel, aiter.ops.flydsl.gemm_kernels.flydsl_hgemm, policy ft, split_k 1 unless named,
block_n 128, block_k 64, stages 4, n_waves 2, k_waves 1, group_m 0; m_waves as the tuner's catalog pairs it):
  "ft tile_m 16 (ceil(M/16) M-blocks)"  against  "ft tile_m one block (smallest catalog tile_m >= M)".
Both configurations are in the installed tuner's catalog at every place (check_1 runs that catalog).
A third arm splits the one-block tile along K by ceil(M/16) (capped at 8), so its grid equals tile_m 16's:
  "ft tile_m <one block>, split_k <s>". All three are in the installed tuner's catalog at every place.
Places: N=6144, K=4096 (the shape kernels/flydsl_knob_space.md measured) at M=24, 40, 72, 104, and N=1024, K=4096
(8 N-tiles: few tiles against 256 CUs) at M=24, 72.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__33_small_m_3_grid_size_at_small_m", "page": "flydsl/gemm.md", "statements": [384]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
COMMON = dict(block_n=128, block_k=64, stages=4, n_waves=2, k_waves=1, group_m=0, policy="ft")
ONE_BLOCK = {24: (32, 2), 40: (48, 1), 72: (96, 2), 104: (128, 4)}   # M: (tile_m, m_waves) of the catalog's pair


def arm(block_m, m_waves, split_k=1):
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    def run(a, b, out, **_):
        flydsl_hgemm(a, b, out=out, block_m=block_m, m_waves=m_waves, split_k=split_k, **COMMON)
        return out
    return run


def run():
    points, snr = [], {}
    for n, ms in ((6144, (24, 40, 72, 104)), (1024, (24, 72))):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": 4096}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(float(case.split("=")[1]))
            tile, waves = ONE_BLOCK[m]
            split = min(-(-m // 16), 8)   # the one-block tile split so its grid matches tile_m 16's
            one, one_split = f"ft tile_m {tile} one block", f"ft tile_m {tile} one block, split_k {split}"
            arms = {"ft tile_m 16": arm(16, 1), one: arm(tile, waves), one_split: arm(tile, waves, split)}
            for label, fn in arms.items():
                acc = kb.accuracy(task, fn, case)["out"]
                snr[f"n={n},{case},{label}"] = round(acc["snr_db"], 1)
                if not acc["snr_db"] > 40:
                    raise RuntimeError(f"{label} at n={n} {case} is wrong: {acc}")
            arms["ft tile_m 16 again"] = arms["ft tile_m 16"]
            times = kb.time_kernels(task, case, arms, baseline=True)
            place = {"op": "gemm", "m": m, "n": n, "k": 4096}
            points.append(kb.point(place, times[one], times["ft tile_m 16"], labels=(one, "ft tile_m 16"),
                                   original=(n == 6144 and m in (24, 72)), line=384))
            points.append(kb.point({**place, "grid": "equal"}, times[one_split], times["ft tile_m 16"],
                                   labels=(one_split, "ft tile_m 16"), line=384))
            points.append(kb.point({**place, "vs": "baseline"}, times[one], times["baseline"],
                                   labels=(one, "aiter baseline"), line=384))
            if n == 6144 and m == 24:
                points.append(kb.point(place, times["ft tile_m 16"], times["ft tile_m 16 again"],
                                       labels=("ft tile_m 16", "ft tile_m 16 again"), control=True, line=384))
    return {"points": points, "snr_db": snr,
            "finding": "tile_m 16 (ceil(M/16) M-blocks) against the one-block tile_m, at split_k 1 and at an equal grid"}
