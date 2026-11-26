"""gemm/small_m.md §3 "Grid size at small M", line 130:
"On a narrow N, race several small M-blocks against fewer, larger ones, keeping the grid at one dispatch round.
(E125) At N=1024, K=7168, m=16, two 8-row M-blocks with 8-column tiles took 6.54 us against 7.61 for one 16-row
M-block with 4-column tiles (256 workgroups both); at m=32, four 8-row M-blocks with 16-column tiles read 8.21
against 8.17 for two 16-row M-blocks with 8-column tiles (256 workgroups both). At m=8, 8-column tiles with a K-start
rotation (one M-block, 128 workgroups) lost to 4-column tiles on 256 workgroups (6.64 against 5.79). (E126) At N=512,
K=4096 (warm L2, the run's own timer) four M-blocks on 256 workgroups beat two on 128: m=64 5.43 against 7.97 us,
m=32 4.00 against 5.27."

Arms: configurations (W, TN, R, TM, TME, ROT) of the delivered n1024_k7168 builder (_build_skw), the kernel E125 was
measured on; grid = ceil(m / TME) * N / TN. E126's kernel (8 waves) is not here: its places are raced with this
4-wave builder at the same M-block counts and tile widths.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__03_3_grid_size_at_small_m", "page": "gemm/small_m.md", "statements": [130]}


def run():
    points = []

    def race(n, k, m, a, b, claim, original, control=False, **extra):
        (la, ca), (lb, cb) = a, b
        arms = {la: (ca, None), lb: (cb, None)}
        if control:
            arms[la + " (again)"] = (ca, None)
        t = c.race(n, k, m, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m, **extra}
        points.append(kb.point(place, t[la], t[lb], labels=(la, lb), claim=claim, original=original, line=130))
        if control:
            points.append(kb.point(place, t[la], t[la + " (again)"], labels=(la, la + " (again)"), control=True,
                                   line=130))

    # E125, original places
    race(1024, 7168, 16, ("2 M-blocks of 8 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, 8, 1)),
         ("1 M-block of 16 rows, 4-col tiles, 256 WGs", (4, 4, 8)), "a", True, control=True)
    race(1024, 7168, 32, ("4 M-blocks of 8 rows, 16-col tiles, 256 WGs", (4, 16, 6, 16, 8, 1)),
         ("2 M-blocks of 16 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, None, 1)), "tie", True)
    race(1024, 7168, 8, ("1 M-block, 4-col tiles, 256 WGs", (4, 4, 6)),
         ("1 M-block, 8-col tiles, K-start rotation, 128 WGs", (4, 8, 6, 16, 8, 1)), "a", True)
    # E126 places (other kernel, warm L2 there; here this builder, cold)
    race(512, 4096, 64, ("4 M-blocks of 16 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, None, 1)),
         ("2 M-blocks of 32 rows, 8-col tiles, 128 WGs", (4, 8, 6, 32, None, 1)), "a", True)
    race(512, 4096, 32, ("4 M-blocks of 8 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, 8, 1)),
         ("2 M-blocks of 16 rows, 8-col tiles, 128 WGs", (4, 8, 6, 16, None, 1)), "a", True)
    # other places: larger m at N=1024, a short K, a wider N (both arms at 256 WGs)
    race(1024, 7168, 64, ("4 M-blocks of 16 rows, 16-col tiles, 256 WGs", (4, 16, 6, 16, None, 1)),
         ("2 M-blocks of 32 rows, 8-col tiles, 256 WGs", (4, 8, 6, 32, None, 1)), None, False)
    race(1024, 2048, 16, ("2 M-blocks of 8 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, 8, 1)),
         ("1 M-block of 16 rows, 4-col tiles, 256 WGs", (4, 4, 8)), None, False)
    race(2048, 7168, 16, ("2 M-blocks of 8 rows, 16-col tiles, 256 WGs", (4, 16, 6, 16, 8, 1)),
         ("1 M-block of 16 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, None, 1)), None, False)
    race(4096, 7168, 16, ("2 M-blocks of 8 rows, 16-col tiles, 512 WGs", (4, 16, 6, 16, 8, 1)),
         ("1 M-block of 16 rows, 16-col tiles, 256 WGs", (4, 16, 6, 16, None, 1)), None, False)
    return {"points": points, "finding": "see verdict lines: several small M-blocks against fewer larger ones"}
