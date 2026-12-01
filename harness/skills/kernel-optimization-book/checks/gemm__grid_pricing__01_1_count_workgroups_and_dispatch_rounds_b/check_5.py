"""gemm/grid_pricing.md, section 1, line 93 (evidence E35), with occupancy held apart from the workgroup count:

  L93 "... Leaving the round lost both ways (E35): two rounds of narrower tiles (N=2048, m=4096: 37.13 against
       30.35 us; N=3584, m=4096: 19.60 against 16.32; N=64, m=2048 on 512 workgroups: 9.68 against 8.61) ..."

check_3 found aiter's FlyDSL HGEMM 128x128 tiles (2 stages: 64 KiB LDS, two workgroups per CU by the page's own
formula, which check_1 confirmed for LDS) on 512 workgroups beating 256x128 tiles on 256. 512 workgroups at two
per CU is ONE round of 512 slots, not two. Here the same 128x128 tile also runs at 3 stages (96 KiB LDS: one
workgroup per CU), so 512 workgroups take two real rounds. Arms, all 4 waves 2x2, BK 64:
  one round, 256x128 st2 (96 KiB, 1/CU, 256 WG)
  one round of 2/CU, 128x128 st2 (64 KiB, 2/CU, 512 WG)
  two rounds, 128x128 st3 (96 KiB, 1/CU, 512 WG)
At N=7168 K=512 m=2048 the delivered kernel (gemm_n7168_k512, 256x256 persistent pipe, E34/E37's kernel family)
is timed against aiter's 256x224 and 256x256 tiles, for scale only (no claim).
"""
import sys; sys.path.insert(0, "/exp")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import common as c

META = {"order": "gemm__grid_pricing__01_1_count_workgroups_and_dispatch_rounds_b", "page": "gemm/grid_pricing.md",
        "statements": [93, 107]}
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k512/869d8015b4aaff53.json"


def t(bm, bn, st):
    return dict(block_m=bm, block_n=bn, block_k=64, stages=st, split_k=1, m_waves=2, n_waves=2, k_waves=1,
                group_m=0, policy="ft")


ONE = "one round: 256x128 st2, 1/CU (256 WG)"
TWO_PER_CU = "one round of 2/CU: 128x128 st2 (512 WG)"
TWO_ROUNDS = "two rounds: 128x128 st3, 1/CU (512 WG)"
PLACES = [(2048, 2048, 4096, True), (4096, 4096, 2048, False), (2048, 7168, 4096, False), (2048, 512, 4096, False)]


def run():
    points, notes = [], []
    for n, k, m, original in PLACES:
        times, snr = c.race(n, k, m, {ONE: t(256, 128, 2), TWO_PER_CU: t(128, 128, 2), TWO_ROUNDS: t(128, 128, 3)})
        place = {"op": "gemm", "m": m, "n": n, "k": k}
        p1 = kb.point(place, times[ONE], times[TWO_ROUNDS], labels=(ONE, TWO_ROUNDS), claim="a", original=original,
                      line=93, snr_db=snr)
        p2 = kb.point(place, times[ONE], times[TWO_PER_CU], labels=(ONE, TWO_PER_CU), claim=None, line=93,
                      snr_db=snr)
        p3 = kb.point(place, times[TWO_PER_CU], times[TWO_ROUNDS], labels=(TWO_PER_CU, TWO_ROUNDS), claim=None,
                      line=93, snr_db=snr)
        points += [p1, p2, p3]
        notes.append(f"n{n} k{k} m{m}: 256 WG {p1['a_median']:.2f}, 512 WG 2/CU {p2['b_median']:.2f}, "
                     f"512 WG 1/CU {p1['b_median']:.2f} us")
        if original:
            points.append(kb.point(place, times[ONE], times[ONE], labels=(ONE, ONE + " (again)"), control=True,
                                   line=93))
    # scale: the delivered N=7168 K=512 kernel against aiter's tiles at E37's m=2048
    n, k, m = 7168, 512, 2048
    task = c.task(n, k, m)
    delivered = kb.load_impl(DELIVERED)
    acc = kb.accuracy(task, delivered.run, f"m={m}")["out"]
    assert acc["snr_db"] >= c.SNR_MIN, acc
    arms = {"delivered 256x256 persistent pipe (224 WG)": delivered.run,
            "aiter 256x224 st2 (256 WG)": c.hgemm(t(256, 224, 2)),
            "aiter 256x256 st2 (224 WG)": c.hgemm(t(256, 256, 2))}
    times = kb.time_kernels(task, f"m={m}", arms)
    place = {"op": "gemm", "m": m, "n": n, "k": k}
    names = list(arms)
    for other in names[1:]:
        points.append(kb.point(place, times[names[0]], times[other], labels=(names[0], other), claim=None,
                               line=107))
    notes.append("n7168 k512 m2048: " + ", ".join(f"{x} {sorted(times[x])[8]:.2f} us" for x in names))
    return {"points": points, "finding": "; ".join(notes)}
