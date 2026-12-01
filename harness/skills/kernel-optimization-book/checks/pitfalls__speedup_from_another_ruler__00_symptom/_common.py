"""Shared by check_1..3: a delivered FlyDSL blockwise-scaled fp8 GEMM against aiter's baseline at each of its 13
sizes, on AKLR's flushed CUDA-graph ruler, beside the per-size lower-bound speedups the page gives (E1, E2)."""
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl"
SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def claim_of(speedup):
    return "a" if speedup >= 1.02 else "b" if speedup <= 0.98 else "tie"


def measure(path, layout, n, k, claimed, line, originals, control_m=32, mean_claimed=None):
    """claimed: {m: lower-bound speedup the evidence gives}. originals: the sizes the page's table names."""
    task = kb.Task(open(path).read())
    kernel = kb.load_impl(path)
    label = f"delivered FlyDSL blockscale GEMM ({layout})"
    points, ratios, lows = [], {}, {}
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        acc = kb.accuracy(task, kernel.run, case)
        snr = min(v.get("snr_db", -1e9) for v in acc.values())
        assert snr > 30, f"{case}: kernel output off the baseline: {acc}"
        arms = {label: kernel.run}
        if m == control_m:
            arms[label + " (again)"] = kernel.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        place = {"op": "gemm_a8w8_blockwise_scaled", "layout": layout, "n": n, "k": k, "m": m}
        pt = kb.point(place, t[label], t["baseline"], labels=(label, "aiter gemm_a8w8_blockscale_bpreshuffle"),
                      claim=claim_of(claimed[m]), original=m in originals, line=line,
                      claimed_lower_bound_speedup=claimed[m], snr_db=snr)
        points.append(pt)
        ratios[m], lows[m] = pt["ratio"], pt["ratio_low"]
        if m == control_m:
            points.append(kb.point(place, t[label], t[label + " (again)"], labels=(label, label + " (again)"),
                                   control=True, line=line))
    mean = statistics.fmean(ratios.values())
    points.append(kb.value({"op": "gemm_a8w8_blockwise_scaled", "layout": layout, "n": n, "k": k,
                            "stat": "mean over 13 sizes of per-size speedup"}, list(ratios.values()),
                           what="per-size speedup (baseline/kernel), its spread over the 13 sizes", unit="x",
                           claimed=mean_claimed, line=line))
    finding = (f"n={n} k={k} {layout}: speedup per size (geomean of rounds, lower bound) "
               + ", ".join(f"m={m} {ratios[m]:.3f} ({lows[m]:.3f}; page {claimed[m]})" for m in sorted(ratios))
               + f"; mean over sizes {mean:.3f}")
    return {"points": points, "finding": finding}
