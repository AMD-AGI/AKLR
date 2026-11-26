"""gemm/small_m.md §3 "Grid size at small M", line 144:
"Wider tiles lose at small M even when they move fewer bytes. (E30) A tile chosen as line-cost-optimal by a traffic
model was the slowest by 40% on a latency-bound row. Do not prune candidates with a traffic model."

E30's kernel (an MoE router GEMM (64, 256, 6144) of a tuning run) is not here. The relation is raced on the delivered
n1024_k7168 builder (_build_skw, 4 waves split K over one TM x TN tile): a wide tile that moves fewer bytes (A is
re-read once per N-tile, B once per M-block) against a narrow one on more workgroups, at the router's shape and across
m, N and the 256-CU round.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__03_3_grid_size_at_small_m", "page": "gemm/small_m.md", "statements": [144]}


def mb(n, k, m, tm, tn):
    """MB moved: A once per N-tile, B once per M-block (bf16)."""
    return round(2 * ((n // tn) * m * k + -(-m // tm) * n * k) / 1e6, 1)


def run():
    points = []

    def race(n, k, m, wide, narrow, claim, control=False):
        (tmw, tnw, rw), (tmn, tnn, rn) = wide, narrow
        gw, gn = -(-m // tmw) * (n // tnw), -(-m // tmn) * (n // tnn)
        la = f"wide {tmw}x{tnw} tile, {gw} WGs, {mb(n, k, m, tmw, tnw)} MB"
        lb = f"narrow {tmn}x{tnn} tile, {gn} WGs, {mb(n, k, m, tmn, tnn)} MB"
        arms = {la: ((4, tnw, rw, tmw, None, 1), None), lb: ((4, tnn, rn, tmn, None, 1), None)}
        if control:
            arms[lb + " (again)"] = arms[lb]
        t = c.race(n, k, m, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        points.append(kb.point(place, t[lb], t[la], labels=(lb, la), claim=claim, line=144))
        if control:
            points.append(kb.point(place, t[lb], t[lb + " (again)"], labels=(lb, lb + " (again)"), control=True,
                                   line=144))

    race(256, 6144, 64, (32, 16, 6), (16, 4, 6), "a", control=True)   # E30's shape
    race(256, 6144, 64, (64, 16, 4), (16, 8, 6), "a")
    race(256, 6144, 16, (16, 16, 6), (16, 4, 6), "a")
    race(1024, 7168, 64, (32, 16, 6), (16, 4, 6), None)
    race(256, 6144, 256, (64, 16, 4), (16, 4, 6), None)
    race(3328, 7168, 32, (32, 16, 6), (16, 8, 6), None)
    return {"points": points, "finding": "see verdict lines: a wide tile moving fewer bytes against a narrow one"}
