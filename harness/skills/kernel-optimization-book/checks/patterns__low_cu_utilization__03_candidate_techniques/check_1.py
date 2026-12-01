"""patterns/low_cu_utilization.md, section "Candidate techniques":
line 52: "Split-K ... gated on wave quantization (S22), with s = 1 kept in the race (S23); no split wins when the reduce
costs more than the idle time it recovers (S24). Atomic split-K is not bitwise reproducible (S25): where two runs must
give the same bytes, reduce in a fixed order (S26)."
line 58 (E1, E2): "Small M ... split-K where narrow N leaves a single N-block (S31), not on a row whose split-1 kernel
already reads B near HBM bandwidth (S32); on short K, race it with the zeroing or reduction launch counted."

Arms: one Triton bf16 split-K GEMM (splitk/kernel.py, the E2 structure), tile 16x64x128 at m <= 16, 64x64x64 above.
split 1 writes bf16 in one launch; 'fixed' = fp32 partials + a fold launch in split order; 'atomic' = torch.zeros of
an fp32 buffer + atomic adds + a cast launch."""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "patterns__low_cu_utilization__03_candidate_techniques", "page": "patterns/low_cu_utilization.md",
        "statements": [52, 58]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))

# (m, n, k, split, claims): claim is for (split s, fixed fold) against split 1, and (split s, atomic + zeroing)
PLACES = [
    (8, 64, 8192, 16, "a", "a", 58, "single N-block (E2)"),
    (8, 1024, 1536, 4, "a", "a", 58, "latency-bound, 16 N-blocks (E2)"),
    (8, 6144, 16384, 2, "b", "b", 58, "96 tiles, split 1 near HBM BW (E1 split 2)"),
    (8, 6144, 16384, 4, "tie", "tie", 58, "96 tiles, split 1 near HBM BW (E1 split 4)"),
    (64, 512, 512, 4, "a", "b", 58, "short K, 8 tiles (E2)"),
    (64, 3584, 512, 2, "b", "b", 58, "short K, 56 tiles (E2)"),
    (128, 4096, 4096, 2, "a", "a", 52, "128 tiles: half the 256-CU round idle (E3-like)"),
    (256, 4096, 4096, 2, "b", "b", 52, "256 tiles: one full round, no idle CUs"),
]


def tiles(m, n):
    bm, bn = (16, 64) if m <= 16 else (64, 64)
    return -(-m // bm) * -(-n // bn)


def run():
    mod = kb.load_dir(os.path.join(HERE, "splitk"))
    points, notes = [], []
    tasks = {}
    for m, n, k, s, claim_f, claim_at, line, why in PLACES:
        key = (m, n, k)
        if key not in tasks:
            tasks[key] = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        task = tasks[key]
        case = task.cases[0]
        assert kb._case_axes(case)["m"] == m
        arms = {"split 1, one launch": mod.make_run(1), f"split {s}, fixed-order fold launch": mod.make_run(s, "fixed"),
                f"split {s}, zeroing + fp32 atomics + cast": mod.make_run(s, "atomic")}
        for label, r in arms.items():
            acc = kb.accuracy(task, r, case)["out"]
            assert acc["snr_db"] > 40, (case, label, acc)  # bf16 output rounding alone reads ~50 dB at k 4096
        control = (m, n, k, s) == (8, 64, 8192, 16)
        if control:
            arms["split 1, one launch (again)"] = arms["split 1, one launch"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "split_k": s, "tiles_split1": tiles(m, n),
                 "b_mib": round(n * k * 2 / 2**20, 1), "k_steps_per_split": -(-k // s) // (128 if m <= 16 else 64)}
        one = t["split 1, one launch"]
        points.append(kb.point(place, t[f"split {s}, fixed-order fold launch"], one,
                               labels=(f"split {s}, fixed-order fold launch", "split 1, one launch"),
                               claim=claim_f, original=line == 58 and "E" in why, line=line))
        points.append(kb.point(dict(place, reduce="atomic+zero"), t[f"split {s}, zeroing + fp32 atomics + cast"], one,
                               labels=(f"split {s}, zeroing + fp32 atomics + cast", "split 1, one launch"),
                               claim=claim_at, original=False, line=line))
        if control:
            points.append(kb.point(dict(place, control="split1"), one, t["split 1, one launch (again)"],
                                   labels=("split 1, one launch", "split 1, one launch (again)"), control=True, line=58))
        if s == 2 and m == 8:   # how near HBM bandwidth split 1 reads B at the E1 row
            gbs = [n * k * 2 / (us * 1e-6) / 1e12 for us in one]
            points.append(kb.value(dict(place, what="B read rate"), kb._at_case(gbs, case),
                                   what="split-1 B read rate, TB/s", unit="TB/s", line=58))
    # S25 / S26: two runs, same inputs, same bytes?
    task = tasks[(8, 6144, 16384)]
    call = task.kernel_call(task.cases[0])
    diffs = {}
    with kb.card():
        for mode in ("atomic", "fixed"):
            r = mod.make_run(4, mode)
            outs = []
            for _ in range(5):
                r(**call); torch.cuda.synchronize(); outs.append(call["out"].clone())
            diffs[mode] = max((o != outs[0]).float().mean().item() for o in outs[1:])
    for mode, d in diffs.items():
        points.append(kb.value({"op": "gemm", "m": 8, "n": 6144, "k": 16384, "split_k": 4, "reduce": mode,
                                "what": "bitwise"}, [d], what=f"fraction of bf16 outputs differing between runs, {mode}",
                               unit="fraction", line=52))
    return {"points": points,
            "finding": f"split-K vs split 1 across 8 places; run-to-run differing output fraction {diffs}"}
