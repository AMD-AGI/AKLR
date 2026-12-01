"""gemm/epilogue.md § 8, line 330 (E30): "Measure how much VALU the main loop can absorb before moving work into it.
Insert N dependent FMAs in the K-loop gaps with a side-effect sink. At occupancy 1, the first 8 FMAs were 65% absorbed
and the next 8 only 25%." and line 327 (E29): "A static VALU instruction count is not a bottleneck diagnosis ...
deleting 192 VALU (2.7% of the kernel) changed nothing."

The A6W4 / Flux kernels of E29-E30 are not on this machine. The relation is measured on a delivered-style FlyDSL bf16
GEMM that is here: p3A (/shared/ab_kernels/p3A, N 3072, K 1024, one tile per workgroup, 16 K steps of 64), with N
dependent v_fma_f32 per K step spread over the MFMA slots as side-effect inline asm (fma<N>/, written by
make_variants.py; fma0 is p3A), and the same chains as plain llvm.fma ops the compiler places freely (free<N>/, v_fmac_f32).
Places: m 512 (64x96 tiles, 1 round), 2048 (128x192, 1 round), 8192 (256x192, 2 rounds), 16384 (256x256, 3 rounds).
"""
import os
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__epilogue__08_8_fused_epilogues_activation_glu_quantiz", "page": "gemm/epilogue.md",
        "statements": [327, 330]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))
MS = [8192, 512, 2048, 16384]
NS = [0, 2, 8, 16, 32]
FREE = [8, 32]
TILES = {512: 64 * 96, 1024: 128 * 96, 2048: 128 * 192, 8192: 256 * 192, 16384: 256 * 256}
CLOCK_GHZ = 2.4  # gfx950 peak engine clock: converts a time difference into cycles
K_STEPS = 1024 // 64


def run():
    points = []
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in MS]))
    arms = {n: kb.load_dir(f"{HERE}/fma{n}") for n in NS}
    free = {n: kb.load_dir(f"{HERE}/free{n}") for n in FREE}
    notes = []
    for case in task.cases:
        m = int(case.split("=")[1])
        ref = None
        for n, k in [*arms.items(), *((f"free{n}", k) for n, k in free.items())]:
            acc = kb.accuracy(task, k.run, case)["out"]
            assert acc["snr_db"] > 60, (case, n, acc)
            ref = acc["snr_db"] if ref is None else ref
            assert acc["snr_db"] == ref, (case, n, acc, ref)  # the FMAs touch no output: bit-identical to fma0
        labels = {n: (f"p3A ring, no added VALU" if n == 0 else f"p3A ring + {n} dependent FMAs per K step") for n in NS}
        kernels = {labels[n]: arms[n].run for n in NS}
        kernels["p3A ring, no added VALU (copy)"] = arms[0].run
        flabels = {n: f"p3A ring + {n} dependent FMAs per K step, compiler-placed" for n in FREE}
        kernels.update({flabels[n]: free[n].run for n in FREE})
        t = kb.time_kernels(task, case, kernels, rounds=16)
        tiles = (m * 3072) // TILES[m]
        rounds = tiles / 256  # one 4-wave workgroup per CU (LDS and registers of every config allow one)
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "tiles": tiles, "kernel": "p3A bf16 one tile per WG"}
        t0 = t[labels[0]]
        points.append(kb.point(place, t0, t["p3A ring, no added VALU (copy)"], control=True, line=330,
                               labels=(labels[0], "p3A ring, no added VALU (copy)")))
        # 327: a small VALU change (2 per K step, 2.1% of the k-loop's MFMAs at 256x192) shows no time
        points.append(kb.point(place, t0, t[labels[2]], labels=(labels[0], labels[2]), claim="tie", line=327))
        for n in NS[2:]:
            points.append(kb.point(place, t0, t[labels[n]], labels=(labels[0], labels[n]), line=330))
        for n in FREE:
            points.append(kb.point(place, t0, t[flabels[n]], labels=(labels[0], flabels[n]), line=330))
            cyc = [(b - a) * 1e-6 * CLOCK_GHZ * 1e9 / (n * K_STEPS * rounds) for a, b in zip(t0, t[flabels[n]])]
            points.append(kb.value({**place, "fma_from": 0, "fma_to": n, "placement": "compiler"}, cyc, unit="cycles",
                                   what=f"cycles per added compiler-placed FMA, FMAs 1-{n} per K step (2.4 GHz)",
                                   line=330))
        # cycles per added FMA on a wave's path: per round, (t_N - t_prev) * clock / (added FMAs a wave issues)
        prev = 0
        for n in NS[1:]:
            fmas = (n - prev) * K_STEPS * rounds
            cyc = [(b - a) * 1e-6 * CLOCK_GHZ * 1e9 / fmas for a, b in zip(t[labels[prev]], t[labels[n]])]
            points.append(kb.value({**place, "fma_from": prev, "fma_to": n}, cyc, unit="cycles",
                                   what=f"cycles per added dependent FMA, FMAs {prev + 1}-{n} per K step (2.4 GHz)",
                                   claimed={8: 1.53, 16: 3.23}.get(n) if prev in (0, 8) else None,
                                   tolerance_pct=50.0, line=330))
            prev = n
        notes.append(f"m={m}: " + ", ".join(f"N={n} {statistics.median(t[labels[n]]):.2f}" for n in NS)
                     + ", " + ", ".join(f"free N={n} {statistics.median(t[flabels[n]]):.2f}" for n in FREE))
    return {"points": points, "finding": "; ".join(notes)}
