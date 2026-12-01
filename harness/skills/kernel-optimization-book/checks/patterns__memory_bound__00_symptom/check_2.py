"""patterns/memory_bound.md, section "Symptom", line 26 (evidence E3; E1 is check_3.py):

  "On MI355X a read-only HIP kernel read expert bytes scattered the same way at 6.2-6.5 TB/s with ordinary loads
   and 6.8-7.0 TB/s with non-temporal loads (field, E3): against the non-temporal roof those kernels had an
   estimated 7-12% left, more than a roof from ordinary loads shows."

E3's microbenchmark is not here; stream.py rebuilds it: a read-only kernel with 16 B loads over the whole
contiguous bytes of every expert that random top-16 routes touch (sorted expert ids, flattened grid-stride over
expert x chunk), pools laid out as E1's: TP, 896 experts x 2,193,408 B (fp4 w1+w2 and E8M0 scales at inter 384),
and EP8, 112 local experts x 17,547,264 B (inter 3072), routes drawn over 896 and kept where local. Arms: the same
kernel with ordinary and with non-temporal loads. Ruler: AKLR's graph timer, cache flushed before each call (E3:
hipEvent with a 1 GiB flush). Two grids: flat (expert x chunk flattened, one load per
iteration) and expert-major (blockIdx.y = expert, 4 loads in flight per thread). Axes: tokens (touched experts and so bytes: 8 to 384 tokens), pool layout (TP/EP8).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "patterns__memory_bound__00_symptom", "page": "patterns/memory_bound.md", "statements": [26]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
POOLS = {"TP": (896, 2193408), "EP8": (112, 17547264)}
PLACES = [("TP", 8), ("TP", 32), ("TP", 112), ("TP", 384), ("EP8", 112)]
BLOCKS = 2048
ORD, NT = "read touched experts, flat grid, 16 B loads", "read touched experts, flat grid, 16 B non-temporal loads"
ORD2 = "read touched experts, expert-major grid, 4 x 16 B loads in flight"
NT2 = "read touched experts, expert-major grid, 4 x 16 B non-temporal loads in flight"


def run():
    import torch
    sys.path.insert(0, str(HERE))
    import stream
    mod = stream.build()
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    sink = torch.zeros(4, dtype=torch.int32, device="cuda")
    points, notes = [], []
    gen = torch.Generator().manual_seed(7)
    for layout in ("TP", "EP8"):
        n_local, expert_bytes = POOLS[layout]
        pool = torch.randint(-2**31, 2**31 - 1, (n_local * expert_bytes // 4,), dtype=torch.int32, device="cuda")
        for lay, tokens in PLACES:
            if lay != layout:
                continue
            routes = torch.stack([torch.randperm(896, generator=gen)[:16] for _ in range(tokens)])
            touched = torch.unique(routes[routes < n_local])
            eids = touched.to(torch.int64).cuda()
            nbytes = len(touched) * expert_bytes
            arms = {ORD: lambda: mod.read_experts(pool, eids, expert_bytes, sink, 0, BLOCKS),
                    NT: lambda: mod.read_experts(pool, eids, expert_bytes, sink, 1, BLOCKS),
                    ORD2: lambda: mod.read_experts2(pool, eids, expert_bytes, sink, 0, BLOCKS),
                    NT2: lambda: mod.read_experts2(pool, eids, expert_bytes, sink, 1, BLOCKS)}
            if (layout, tokens) == ("TP", 32):
                arms[ORD + " (control copy)"] = arms[ORD]
            t = kb.time_arms(task, arms, rounds=16)
            assert int(sink[0]) == 0
            place = {"op": "expert_read", "layout": layout, "n_tokens": tokens, "topk": 16,
                     "experts_touched": len(touched), "mbytes": round(nbytes / 1e6, 1)}
            original = 32 <= tokens <= 112
            points.append(kb.point(place, t[NT], t[ORD], labels=(NT, ORD), claim="a", line=26, original=original))
            points.append(kb.point(place, t[NT2], t[ORD2], labels=(NT2, ORD2), claim="a", line=26, original=original))
            for name, claimed in ((ORD, 6.32), (NT, 6.9), (ORD2, 6.32), (NT2, 6.9)):
                tbs = [nbytes / (us * 1e-6) / 1e12 for us in t[name]]
                points.append(kb.value(place, tbs, what=f"bandwidth TB/s, {name}", unit="TB/s",
                                       claimed=claimed if original else None, tolerance_pct=5.0, line=26,
                                       original=original))
            if ORD + " (control copy)" in t:
                points.append(kb.point(place, t[ORD], t[ORD + " (control copy)"],
                                       labels=(ORD, ORD + " (control copy)"), control=True, line=26))
            notes.append(f"{layout} {tokens} tok: {len(touched)} experts, {nbytes / 1e6:.0f} MB")
        del pool
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}
