"""pitfalls/speedup_from_another_ruler.md, section "Fix or workaround" (unmarked statements):
 l.74 "Report speedups per size, from the ruler that judges the kernel, against the faster of the kernel in use at
       that size and aiter."
 l.76 "After a tuning run moves to another machine, read its candidates by the same-card comparison it keeps on, not
       by "vs best", and re-measure the best there before quoting any ratio."
The relation behind l.74: one kernel's speedup over aiter changes size by size (even its sign), so a single number or
a mean over sizes misstates it. Measured on the page's own kernels (E1/E2 places): the FlyDSL blockwise fp8 GEMMs
N512xK4096 (b preshuffled, a_scale row-major) and N4096xK1024 and N4096xK512 (b preshuffled), against aiter's baseline, per m.
Behind l.76 (one card only here): the unpaired absolute time of an arm, as a stored "best" is, recorded per run as a
value so the three fresh processes show how far it moves while the paired ratio stays put."""
import sys; sys.path.insert(0, "/exp")
import statistics
import kbcheck as kb

META = {"order": "pitfalls__speedup_from_another_ruler__03_fix_or_workaround",
        "page": "pitfalls/speedup_from_another_ruler.md", "statements": [74, 76]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = [
    ("n512_k4096_rowmajor_ascale",
     IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_row_major_a_scale_n512_k4096/28f1ec94b60ce6b4.json",
     {"n": 512, "k": 4096}, [1, 32, 1024, 4096]),
    ("n4096_k1024",
     IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k1024/ad38f325b185a922.json",
     {"n": 4096, "k": 1024}, [1, 16, 128, 4096]),
    ("n4096_k512",
     IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k512/a3a340bda94329c4.json",
     {"n": 4096, "k": 512}, [1, 256, 2048]),
]
# the page's per-size lower-bound speedups at these places (E1, E2)
PAGE = {("n512_k4096_rowmajor_ascale", 1): 4.374, ("n512_k4096_rowmajor_ascale", 32): 5.400,
        ("n512_k4096_rowmajor_ascale", 1024): 2.577, ("n512_k4096_rowmajor_ascale", 4096): 1.492,
        ("n4096_k1024", 1): 0.980, ("n4096_k1024", 16): 1.044, ("n4096_k1024", 128): 0.807,
        ("n4096_k1024", 4096): 1.113, ("n4096_k512", 1): 1.019, ("n4096_k512", 256): 0.995,
        ("n4096_k512", 2048): 1.508}


def run():
    points, notes = [], []
    for name, path, axes, ms in KERNELS:
        task = kb.Task(kb.schema_text(path, workloads=[{"m": m} for m in ms]))
        kernel = kb.load_impl(path)
        ratios = []
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            acc = kb.accuracy(task, kernel.run, case)
            notes.append(f"{name} m={m} accuracy {acc}")
            labels = {"delivered": kernel.run}
            if m == ms[0] and name == KERNELS[0][0]:
                labels["delivered_again"] = kernel.run
            t = kb.time_kernels(task, case, labels, baseline=True)
            place = {"op": "gemm_a8w8_blockwise_scaled", "kernel": name, **axes, "m": m}
            claim_page = PAGE.get((name, m))
            # arm a = delivered FlyDSL kernel, arm b = aiter baseline: ratio = baseline / delivered = speedup
            points.append(kb.point(place, t["delivered"], t["baseline"],
                                   labels=("delivered FlyDSL blockwise kernel", "aiter gemm_a8w8_blockwise baseline"),
                                   claim=None if claim_page is None else ("a" if claim_page > 1.02 else "b" if claim_page < 0.98 else "tie"),
                                   original=True, line=74, page_lower_bound_speedup=claim_page))
            if "delivered_again" in t:
                points.append(kb.point(place, t["delivered"], t["delivered_again"],
                                       labels=("delivered", "delivered again"), control=True, line=74))
            points.append(kb.value(place, t["delivered"], what="delivered kernel time, unpaired (a stored 'best')",
                                   line=76))
            points.append(kb.value(place, t["baseline"], what="aiter baseline time, unpaired", line=76))
            ratios.append(statistics.median(t["baseline"]) / statistics.median(t["delivered"]))
        notes.append(f"{name}: per-size speedups {['%.3f' % r for r in ratios]}, mean {statistics.mean(ratios):.3f}")
    return {"points": points, "finding": "; ".join(n for n in notes if "per-size" in n), "notes": notes}
