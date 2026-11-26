"""gemm/small_m.md §3 "Grid size at small M", line 137:
"On short K, race two XCD-paired M-blocks against one. (E27, E28) At M 80-112, K=768, both M-blocks of an N strip on
one XCD at doubled tile_n (same grid) won 6.7-6.9% at M 96-112 (1.7% at M=80) on one kernel and lost up to ~14% on
another."

Arms: the band builder (_band_build) of the delivered gemm_n7168_k768 kernel 76a583d5b80142e9, whose msplit knob gives
each bn-column band two workgroups one XCD round apart, each owning half the rows. One M-block: msplit 0, bn 32
(224 compute workgroups); two XCD-paired M-blocks: msplit 1, bn 64 (224). Both with 8 waves, bk 128, 4 A / 5 B
stages, the delivered prefetch (from K tile 5, 32 prefetch workgroups) and stagger 3; (wm, wn, wk) chosen per arm so
the tile divides.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__03_3_grid_size_at_small_m", "page": "gemm/small_m.md", "statements": [137]}
_BAND = None


def band():
    global _BAND
    if _BAND is None:
        _BAND = kb.load_dir(os.path.join(c.HERE, "band"))
    return _BAND


ONE = "1 M-block, bn 32, 224 WGs"
TWO = "2 XCD-paired M-blocks, bn 64, 224 WGs"
# m -> (one M-block args, two M-block args)
CFG = {
    48: ((32, 128, 8, 4, 5, 3, 0, (1, 2, 4), 5), (64, 128, 8, 4, 5, 3, 1, (2, 2, 2), 5)),
    64: ((32, 128, 8, 4, 5, 3, 0, (2, 2, 2), 5), (64, 128, 8, 4, 5, 3, 1, (2, 2, 2), 5)),
    80: ((32, 128, 8, 4, 5, 3, 0, (1, 2, 4), 5), (64, 128, 8, 4, 5, 3, 1, (1, 4, 2), 5)),
    96: ((32, 128, 8, 4, 5, 3, 0, (2, 2, 2), 5), (64, 128, 8, 4, 5, 3, 1, (1, 4, 2), 5)),
    112: ((32, 128, 8, 3, 5, 3, 0, (1, 2, 4), 5), (64, 128, 8, 4, 5, 3, 1, (2, 2, 2), 5)),
    128: ((32, 128, 8, 3, 5, 3, 0, (2, 2, 2), 5), (64, 128, 8, 4, 5, 3, 1, (2, 2, 2), 5)),
}


def run():
    points = []

    def race(k, m, claim, original, control=False):
        one, two = CFG[m]
        t = c.task(7168, k, m)
        case = f"m={m}"
        runs = {ONE: band().make_run(one), TWO: band().make_run(two)}
        if control:
            runs[ONE + " (again)"] = runs[ONE]
        for label in (ONE, TWO):
            acc = kb.accuracy(t, runs[label], case)["out"]
            assert acc.get("snr_db", 0) >= 80.0, (label, k, m, acc)  # both read ~93 dB
        r = kb.time_kernels(t, case, runs)
        place = {"op": "gemm", "n": 7168, "k": k, "m": m}
        points.append(kb.point(place, r[TWO], r[ONE], labels=(TWO, ONE), claim=claim, original=original, line=137))
        if control:
            points.append(kb.point(place, r[ONE], r[ONE + " (again)"], labels=(ONE, ONE + " (again)"), control=True,
                                   line=137))

    race(768, 96, "a", True, control=True)
    race(768, 112, "a", True)
    race(768, 80, "a", True)
    race(768, 64, None, False)
    race(768, 48, None, False)
    race(768, 128, None, False)
    race(1536, 96, None, False)
    return {"points": points, "finding": "see verdict lines: two XCD-paired M-blocks at doubled bn against one M-block"}
