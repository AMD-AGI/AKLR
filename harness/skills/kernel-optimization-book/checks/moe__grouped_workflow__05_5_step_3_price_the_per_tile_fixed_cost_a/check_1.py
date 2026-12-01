"""moe/grouped_workflow.md line 141 (E3): "State whether an MFMA utilization is wall or steady state. One MXFP8
grouped NT kernel read 60% over the wall (M=2048, 4096x7168), and on another build and shape an estimated 87% in
the steady-state window (measured utilization / the share of time outside the per-tile fixed cost); the first
misreads 'tiles too short' as 'the loop is 40% idle'."

The kernel of E3 (Primus-Turbo kernel_grouped_mxfp8_nt) is not on this machine, and MfmaUtil is a rocprofv3
counter. What is measured here is the relation the statement rests on, on this ruler: fit t(K) = F + K * P over a
K sweep (512-4096; 7168 held out as a test of the fit) at fixed M, N (aiter's bf16 GEMM and fp8 blockwise-scaled GEMM baselines, M=2048, N=4096, as E3), then
the wall-averaged rate is (t - F) / t of the steady-state rate. The share outside F at K=7168 is what decides
whether a 60% wall reading can be an 87% steady-state one (it needs F to be ~31% of t).
"""
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_workflow__05_5_step_3_price_the_per_tile_fixed_cost_a",
        "page": "moe/grouped_workflow.md", "statements": [141]}

BF16 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
FP8 = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k4096/"
       + "SEARCH")
KS = (512, 1024, 2048, 4096, 7168)
N = 4096


def _fp8_template():
    import glob
    return sorted(glob.glob(FP8.replace("SEARCH", "*.json")))[0]


def _fit(ks, ts):
    mk, mt = statistics.mean(ks), statistics.mean(ts)
    p = sum((k - mk) * (t - mt) for k, t in zip(ks, ts)) / sum((k - mk) ** 2 for k in ks)
    return mt - p * mk, p


def run():
    points, notes = [], []
    sweeps = [("bf16 gemm (aiter baseline)", BF16, 2048, lambda k: {"n": N, "k": k}),
              ("bf16 gemm (aiter baseline)", BF16, 256, lambda k: {"n": N, "k": k}),
              ("fp8 blockwise gemm (aiter baseline)", _fp8_template(), 2048,
               lambda k: {"n": N, "k": k, "scale_rows": N // 128, "scale_columns": k // 128})]
    for label, template, m, axes in sweeps:
        medians, readings = [], {}
        for k in KS:
            task = kb.Task(kb.schema_text(template, axes=axes(k), workloads=[{"m": m}]))
            case = task.cases[0]
            if label.startswith("bf16") and m == 2048 and k == 7168:
                call = task.api_call(case)
                fn = task.contract.baseline.baseline
                t = kb.time_arms(task, {"baseline": lambda: fn(**call), "baseline again": lambda: fn(**call)})
                points.append(kb.point({"op": "gemm", "dtype": "bf16", "m": m, "n": N, "k": k}, t["baseline"],
                                       t["baseline again"], labels=("aiter baseline", "aiter baseline"),
                                       control=True, line=141))
                r = t["baseline"]
            else:
                r = kb.time_baseline(task, case, readings=16)
            readings[k] = r
            medians.append(statistics.median(r))
        f, p = _fit(KS[:-1], medians[:-1])  # K=7168 kept out: a check that the fit predicts it
        pred = f + p * KS[-1]
        dtype = label.split()[0]
        for k, t in zip(KS, medians):
            place = {"op": "gemm", "dtype": dtype, "m": m, "n": N, "k": k}
            points.append(kb.value(place, readings[k], what=f"{label} time", line=141))
            share = (t - f) / t
            points.append(kb.value(dict(place, derived="steady_share"), [share], unit="fraction",
                                   what=f"{label}: share of wall time outside the fitted fixed cost F "
                                        f"(F={f:.2f} us, P={p * 1000:.3f} ns per K element) = wall rate / "
                                        "steady-state rate",
                                   claimed=0.69 if k == 7168 and m == 2048 else None, line=141))
            notes.append(f"{dtype} m={m} k={k}: t={t:.1f}us share={share:.2f}")
        tflops_steady = 2 * m * N / (p * 1e-6) / 1e12
        notes.append(f"{dtype} m={m}: fit on k<=4096 predicts k=7168 at {pred:.1f}us, read {medians[-1]:.1f}us")
        notes.append(f"{dtype} m={m}: F={f:.2f}us P={p*1000:.3f}ns/K steady={tflops_steady:.0f} TFLOP/s")
    return {"points": points, "finding": "; ".join(notes)}
