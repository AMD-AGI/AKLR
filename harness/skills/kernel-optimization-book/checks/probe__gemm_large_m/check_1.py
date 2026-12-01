"""Order probe__gemm_large_m (bf16 GEMM out = a @ b.T, N 3072 x K 1024): what bounds a call at m 512, 2048, 16384.

Statements under test (the probes' first readings, /shared/maps/probe__gemm_large_m.jsonl):
  1. "The call's MFMAs alone, on register operands loaded from a, run faster than the best real kernel (p3A) at every
     m: the gap between p3A and the compute probe is headroom of the kernel, not of the hardware."
  2. "The compute probe runs above the book's 1490 TF/s at m 16384 (about 1760 TF/s)."
  3. "Storing the output alone (write probe, 1024 workgroups) is faster than p3A at every m."
  4. "p3A with its A/B loads dropped is faster than p3A: the loads cost time at every m."
  5. "A second kernel in the call costs about as much as the first on this ruler (an empty launch about 4 us, two
     about 7.7 us)."
The probes are copied into probes/ next to this file (from /shared/probes/probe__gemm_large_m)."""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "probe__gemm_large_m", "page": "probe", "statements": [1, 2, 3, 4, 5]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
P3A = "/shared/ab_kernels/p3A"
TILE = {512: (64, 96), 2048: (128, 192), 16384: (256, 256)}
N, K = 3072, 1024


def run():
    points = []
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": m} for m in TILE]))
    mods = {name: kb.load_dir(os.path.join(HERE, "probes", name))
            for name in ("launch", "write", "compute", "readcompute", "p3A_noload")}
    p3a = kb.load_dir(P3A)
    notes = []
    for case, m in zip(task.cases, TILE):
        BM, BN = TILE[m]
        tiles = (m // BM) * (-(-N // BN))
        place = {"op": "gemm", "n": N, "k": K, "m": m}
        snr = kb.accuracy(task, p3a.run, case)["out"]["snr_db"]
        assert snr > 60, f"p3A wrong at {case}: {snr} dB"
        notes.append(f"m={m}: p3A SNR {snr:.1f} dB")
        call = task.kernel_call(case)
        runs = {
            "launch, one store a workgroup, tile grid": mods["launch"].runner(G=tiles),
            "launch x2 kernels, tile grid": mods["launch"].runner(G=tiles, kernels=2),
            "write probe, out stored by 1024 workgroups": mods["write"].runner(G=1024),
            "compute probe, call's MFMAs on register operands, 256 workgroups": mods["compute"].runner(
                G=256, D=16, even=True),
            f"read+compute probe, register-only main loop, {BM}x{BN} tiles": mods["readcompute"].runner(BM=BM, BN=BN),
            "p3A, A/B loads dropped": mods["p3A_noload"].run,
            "p3A, four-wave LDS-DMA ring": p3a.run,
        }
        arms = {label: (lambda r=r: r(**call)) for label, r in runs.items()}
        api_call, fn = task.api_call(case), task.contract.baseline.baseline
        arms["aiter baseline"] = lambda: fn(**api_call)
        arms["aiter baseline, second label"] = arms["aiter baseline"]
        t = kb.time_arms(task, arms, rounds=16)
        real = t["p3A, four-wave LDS-DMA ring"]
        comp = t["compute probe, call's MFMAs on register operands, 256 workgroups"]
        points.append(kb.point(place, comp, real, labels=("compute probe, call's MFMAs on register operands",
                                                          "p3A, four-wave LDS-DMA ring"), claim="a", original=True))
        points.append(kb.value(place, [2 * m * N * K / (x * 1e-6) / 1e12 for x in comp], unit="TF/s",
                               what="compute probe rate (call's MFMAs, register operands from a)",
                               claimed=1490.0 if m == 16384 else None, original=m == 16384))
        points.append(kb.point(place, t["write probe, out stored by 1024 workgroups"], real,
                               labels=("write probe, out stored by 1024 workgroups", "p3A, four-wave LDS-DMA ring"),
                               claim="a"))
        points.append(kb.point(place, t["p3A, A/B loads dropped"], real,
                               labels=("p3A, A/B loads dropped", "p3A, four-wave LDS-DMA ring"), claim="a"))
        points.append(kb.point(place, t[f"read+compute probe, register-only main loop, {BM}x{BN} tiles"], real,
                               labels=(f"read+compute probe, register-only main loop, {BM}x{BN} tiles",
                                       "p3A, four-wave LDS-DMA ring"), claim=None))
        points.append(kb.point(place, t["launch, one store a workgroup, tile grid"], t["launch x2 kernels, tile grid"],
                               labels=("launch, one kernel", "launch, two kernels"), claim="a"))
        points.append(kb.value(place, t["launch, one store a workgroup, tile grid"], what="empty launch, tile grid",
                               claimed=4.0, original=m == 512))
        points.append(kb.value(place, t["launch x2 kernels, tile grid"], what="two empty launches, tile grid",
                               claimed=7.7, original=m == 512))
        points.append(kb.point(place, t["aiter baseline"], t["aiter baseline, second label"],
                               labels=("aiter baseline", "aiter baseline, second label"), control=True))
    return {"points": points, "notes": notes,
            "finding": "see the verdict lines: compute probe vs p3A, write probe vs p3A, p3A without loads, launch costs"}
