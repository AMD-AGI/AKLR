"""gemm/schedule_and_locality.md, "Route here when", line 41 (unmarked, no evidence):
"- A change that should be neutral (re-labelling waves, a new swizzle, a relaxed fence) moved wall time."

The relation inside the routing line: a change that leaves the math, instructions and bytes alone (output
bit-identical) can still move kernel time. Measured for the swizzle case on a minimal bf16 Triton GEMM
(grouped.py, 128x128x64 tiles, 8 warps, one tile per workgroup, GROUP_M = 2 band order) whose arms differ ONLY in a
bid -> tile permutation table (outputs checked bit-identical with torch.equal, SNR vs fp32 reference > 40 dB).
Arms: identity (GROUP_M=2 band order, hardware bid % 8 round-robin over XCDs), "8 contiguous XCD slices" (the basic
XCD swizzle: a contiguous run of tiles lands on one XCD), and a random bijection (seeded).
Axes: tiles against 256 CUs (one round vs many), bytes of B against the 4 MiB per-XCD L2, one GEMM vs 32 groups.
Re-labelling waves and relaxed fences are not built here (no delivered builder exposes them as a knob).
"""
import sys; sys.path.insert(0, "/exp")
import random
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__00_route_here_when",
        "page": "gemm/schedule_and_locality.md", "statements": [41]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (groups, tokens per group, N, K)
PLACES = [(1, 8192, 4096, 4096),    # 2048 tiles (8 rounds), B 32 MiB > L2
          (1, 8192, 1024, 4096),    # 512 tiles (2 rounds), B 8 MiB, panel of A shared by 8 column tiles
          (1, 4096, 1024, 1024),    # 256 tiles (1 round), B 2 MiB < L2
          (1, 1024, 2048, 4096),    # 128 tiles < 256 CUs, B 16 MiB
          (32, 2048, 2048, 2048)]   # grouped: 32 x 256 tiles, 8 MiB B slab per group


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for G, per, N, K in PLACES:
        prob = gr.MSplit([per] * G, N, K, seed=G + per + N)
        order = list(range(prob.T))
        rnd = list(order); random.Random(7).shuffle(rnd)
        arms = {"identity order (GROUP_M=2 bands, bid%8 round-robin)": gr.identity(order),
                "8 contiguous XCD slices (XCD swizzle)": gr.slices8(order),
                "random bijection bid->tile": rnd}
        control = (G, per, N, K) == PLACES[0]
        if control:
            arms["identity order (control copy)"] = gr.identity(order)
        calls = {k: prob.arm(p) for k, p in arms.items()}
        ident = "identity order (GROUP_M=2 bands, bid%8 round-robin)"
        ref = calls[ident]().clone()
        snr = gr.snr_db(prob.reference(), ref)
        assert snr > 40, (G, per, N, K, snr)
        for k, c in calls.items():
            assert torch.equal(c(), ref), k
        notes.append(f"G={G} M/group={per} N={N} K={K}: T={prob.T} tiles, snr={snr:.1f} dB, arms bit-identical")
        times = kb.time_arms(task, calls)
        place = {"op": "gemm_bf16_triton_128x128", "groups": G, "m": per, "n": N, "k": K, "tiles": prob.T,
                 "b_mib": G * N * K * 2 // 2**20}
        for k in ("8 contiguous XCD slices (XCD swizzle)", "random bijection bid->tile"):
            points.append(kb.point({**place, "change": k}, times[ident], times[k], labels=(ident, k),
                                   claim=None, original=False, line=41))
        if control:
            points.append(kb.point({**place, "change": "control"}, times[ident],
                                   times["identity order (control copy)"],
                                   labels=(ident, "identity order (control copy)"), control=True, line=41))
        del prob, calls
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"])
