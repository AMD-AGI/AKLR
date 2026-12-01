"""gemm/mainloop.md, section 9 "Throughput arithmetic" (no evidence ids: both statements unmarked).

line 348: "The ridge is `peak / 8 TB/s`: about 312 FLOP/B for bf16 and 625 for fp8 (vendor theoretical dense peaks
at MI355X clocks ...). With N and K much larger than M, a GEMM's intensity is about M FLOP/B (bf16) or 2M (fp8).
Compare against the best kernel on the same box, never against the datasheet peak."
line 354: "... the rule of thumb "M <= 512 is memory-bound" (§8.3). The ridge above puts the crossover nearer
M ~ 300 on gfx950 for both bf16 and fp8, and only when N and K are much larger than M; compute the intensity for
your shape rather than using either number."

What is measured: the op's baseline (aiter's tuned GEMM, the best kernel on this box for these shapes) over a
sweep of M at fixed N, K, all M in one time_arms call (paired rounds, AKLR's graph ruler, cache flushed: B comes
from HBM). Per round: achieved TB/s = bytes / t, achieved TFLOP/s = 2MNK / t; the box's ridge = best TFLOP/s over
the sweep / best TB/s over the sweep; the crossover M = the M at which the shape's intensity equals that ridge.
The direct knee is also given: t(M) / t(smallest M) (1 while the weight read dominates).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__mainloop__10_9_throughput_arithmetic", "page": "gemm/mainloop.md", "statements": [348, 354]}

BF16 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n4096_k8192/2e78c2ee72697c18.json"
FP8 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/2d5f180c8ce22cf3.json"

# (template, dtype, n, k, a_bytes, b_bytes, c_bytes, ridge the page gives)
SHAPES = [
    (BF16, "bf16", 8192, 8192, 2, 2, 2, 312.0),
    # fp8 (FP8, "fp8", 8192, 8192, 1, 1, 2, 625.0) left out: its baseline needs aiter to JIT-build module_gemm_a8w8_bpreshuffle_cktile (140 objects, >30 min here)
]
MS = [64, 256, 512, 2048, 8192]


def nbytes(m, n, k, a, b, c):
    return m * k * a + n * k * b + m * n * c


def intensity(m, n, k, a, b, c):
    return 2.0 * m * n * k / nbytes(m, n, k, a, b, c)


def crossover(ridge, n, k, a, b, c):
    lo, hi = 1.0, 1e6
    if intensity(hi, n, k, a, b, c) < ridge:
        return float("inf")
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if intensity(mid, n, k, a, b, c) < ridge else (lo, mid)
    return (lo + hi) / 2


def run():
    points = []
    notes = []
    for template, dt, n, k, ab, bb, cb, ridge_claim in SHAPES:
        task = kb.Task(kb.schema_text(template, axes={"n": n, "k": k}, workloads=[{"m": m} for m in MS]))
        base = task.contract.baseline.baseline
        calls = {m: task.api_call(f"m={m}") for m in MS}
        arms = {f"m={m}": (lambda c=calls[m]: base(**c)) for m in MS}
        if dt == "bf16" and n == 8192:
            arms["m=256 again"] = lambda c=task.api_call("m=256"): base(**c)
        t = kb.time_arms(task, arms, rounds=8)
        R = len(t[f"m={MS[0]}"])
        tbs = {m: [nbytes(m, n, k, ab, bb, cb) / (x * 1e-6) / 1e12 for x in t[f"m={m}"]] for m in MS}
        tfs = {m: [2.0 * m * n * k / (x * 1e-6) / 1e12 for x in t[f"m={m}"]] for m in MS}
        bw = [max(tbs[m][i] for m in MS) for i in range(R)]
        fl = [max(tfs[m][i] for m in MS) for i in range(R)]
        ridge = [fl[i] * 1e12 / (bw[i] * 1e12) for i in range(R)]
        xover = [crossover(r, n, k, ab, bb, cb) for r in ridge]
        place = {"op": "gemm", "dtype": dt, "n": n, "k": k}
        for m in MS:
            p = {**place, "m": m, "intensity_flop_per_byte": round(intensity(m, n, k, ab, bb, cb), 1)}
            points.append(kb.value(p, t[f"m={m}"], what="baseline time", line=348))
            points.append(kb.value(p, tbs[m], what="achieved TB/s", unit="TB/s", line=348))
            points.append(kb.value(p, tfs[m], what="achieved TFLOP/s", unit="TFLOP/s", line=348))
            points.append(kb.value(p, [a / b for a, b in zip(t[f"m={m}"], t[f"m={MS[0]}"])],
                                   what=f"t(m) / t(m={MS[0]})", unit="x", line=354))
        points.append(kb.value(place, bw, what="best achieved TB/s over the M sweep", unit="TB/s", claimed=8.0,
                               line=348))
        points.append(kb.value(place, fl, what="best achieved TFLOP/s over the M sweep", unit="TFLOP/s",
                               claimed=2500.0 if dt == "bf16" else 5000.0, line=348))
        points.append(kb.value(place, ridge, what="measured ridge (best FLOP/s / best B/s)", unit="FLOP/B",
                               claimed=ridge_claim, line=348))
        points.append(kb.value(place, xover, what="crossover M (intensity = measured ridge)", unit="rows",
                               claimed=300.0, tolerance_pct=25.0, line=354))
        if "m=256 again" in t:
            points.append(kb.point({**place, "m": 256}, t["m=256"], t["m=256 again"],
                                   labels=("baseline", "baseline again"), control=True, line=348))
        notes.append(f"{dt} n={n} k={k}: bw {sorted(bw)[R//2]:.2f} TB/s, {sorted(fl)[R//2]:.0f} TFLOP/s, "
                     f"ridge {sorted(ridge)[R//2]:.0f}, crossover m {sorted(xover)[R//2]:.0f}")
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    out = run()
    print(out["finding"])
    for line in kb.verdict_lines(out["points"]):
        print(line)
