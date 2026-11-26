"""Statement 4 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on the
page): "At m 512-2048 the best kernel reads 6.8-13.6 us against a compute bound of 2.2-8.7 us (32-64% of it): what
the time above the bound is (tiles fewer than CUs, the launch, the A ring, the store) and which change removes most
of it." No evidence ids.

The best kernel at these m is p3A (check_1). Its time at N 3072, K 1024, m 512 / 1024 / 2048, and the same
kernel (same knobs, same tile, so the same 256 workgroups, one a CU) at K 512, 2048, 4096: time against K is a line
whose intercept is the cost that does not scale with K (the launch ramp, the ring's first fills from HBM, the
epilogue's store) and whose slope is the main loop's time per K. Compute bounds: 2 m N K / 2.5 PFLOP/s (the
vendor's dense bf16 peak); the statement's 2.2-8.7 us correspond to 1.47 PFLOP/s."""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

kb = c.kb
META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [4]}
CLAIMED = {512: 6.8, 2048: 13.6}
KS = (512, 1024, 2048, 4096)


def run():
    points, notes = [], []
    for m in (512, 1024, 2048):
        label = "p3A four-wave %dx%d" % (c.A_CFG[m]["BM"], c.A_CFG[m]["BN"])
        med = {}
        for k in KS:
            t = c.task(3072, k, m)
            arm = c.a_run(c.A_CFG[m])
            snr = c.checked(t, {label: arm})
            times = kb.time_kernels(t, t.cases[0], {label: arm})[label]
            med[k] = statistics.median(times)
            place = {"op": "gemm", "n": 3072, "k": k, "m": m, "kernel": label}
            points.append(kb.value(place, times, what="kernel time", claimed=CLAIMED.get(m) if k == 1024 else None,
                                   original=(k == 1024), line=4, snr_db=snr))
        xs = list(KS)
        ys = [med[k] for k in xs]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        icpt = my - slope * mx
        bound = 2 * m * 3072 * 1024 / 2.5e15 * 1e6
        loop = slope * 1024
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "kernel": label}
        points.append(kb.value(place, [icpt], what="time that does not scale with K (intercept, K 512-4096)",
                               line=4))
        points.append(kb.value(place, [loop], what="main-loop time at K 1024 (slope x 1024)", line=4,
                               claimed=bound))
        notes.append(f"m={m}: {med[1024]:.2f} us at K 1024 = {icpt:.2f} fixed + {loop:.2f} loop; bound "
                     f"{bound:.2f} us at 2.5 PF ({100 * bound / med[1024]:.0f}%), loop at {100 * bound / loop:.0f}% "
                     f"of peak")
    ctl = c.a_run(c.A_CFG[1024])
    c.compare(points, {"op": "gemm", "n": 3072, "k": 1024, "m": 1024}, {"p3A": ctl, "p3A (again)": ctl},
              labels=("p3A", "p3A (again)"), claim=None, line=4, control=True)
    return {"points": points, "finding": "; ".join(notes)}
