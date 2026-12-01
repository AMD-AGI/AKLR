"""Work order probe__logits_32_heads: the measured floor of fp8 paged MQA logits (32 heads, page 64, n_pages 50264,
max_blocks 4845, max_seq_len 310080) at batch 1, 12, 48, against the best A/B kernels /shared/ab_kernels/p2A, p2B.

Statements under test (from this order's probe map, /shared/maps/probe__logits_32_heads.jsonl):
  S1 "The floor probe (every distinct page read once, each page's exact share of the references computed, 8 MFMAs
     and the logit epilogue each, every logit stored, one launch) is faster than the best real kernel at batch
     12 and 48 and the same as it at batch 1."
  S2 "Reading each distinct page once is faster than reading every block-table reference (once per request) from
     batch 12 up; at batch 1 the two are the same."
  S3 "A second kernel in the call costs a launch: two empty launches read slower than one."
The probes are copies of /shared/probes/probe__logits_32_heads/*/probe_core.py, in ./probes."""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "probe__logits_32_heads", "page": "cases/fp8_paged_mqa_logits.md", "statements": ["S1", "S2", "S3"]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/2abcc1688769e0b3.json"
SHAPE = {"n_pages": 50264, "max_blocks": 4845, "max_seq_len": 310080}
BATCHES = (1, 12, 48)
SNR_MIN_DB = 30.0
# the floor probe of each batch: (G, W, D, nt), the fastest 'full' (read + compute + write) arm of the map
FLOOR = {1: (2048, 1, 1, 2), 12: (2048, 1, 1, 2), 48: (1024, 4, 1, 0)}


def run():
    core = kb.load_dir(os.path.join(HERE, "probes")).core
    p2a, p2b = kb.load_dir("/shared/ab_kernels/p2A"), kb.load_dir("/shared/ab_kernels/p2B")
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"batch": b, **SHAPE} for b in BATCHES]))
    points, notes = [], []
    for case, b in zip(task.cases, BATCHES):
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 32, "batch": b, **SHAPE}
        for name, mod in (("p2A", p2a), ("p2B", p2b)):
            acc = kb.accuracy(task, mod.run, case)["logits"]
            notes.append(f"batch {b} {name} snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] >= SNR_MIN_DB and acc["nonfinite_match"], (b, name, acc)
        call = task.kernel_call(case)
        g, w, d, nt = FLOOR[b]
        arms = {
            "floor": core.runner("full", g, w, d, 1, "distinct", 0, nt),
            "read_distinct": core.runner("read", 1024, 4, 2, 1, "distinct", 1, 0),
            "read_refs": core.runner("read", 256, 4, 2, 1, "refs", 1, 0),
            "launch": core.runner("launch", 1024, 4, 1, 1),
            "launch_x2": core.runner("launch", 1024, 4, 1, 2),
        }
        fns = {k: (lambda f=f: f(**call)) for k, f in arms.items()}
        rcall = task.kernel_call(case)
        fns["p2A"] = lambda: p2a.run(**rcall)
        fns["p2B"] = lambda: p2b.run(**rcall)
        fns["p2B_copy"] = fns["p2B"]
        t = kb.time_arms(task, fns, rounds=12)
        fl = f"floor probe: distinct pages once, refs computed and stored (G{g} W{w} D{d}{' nt' if nt else ''})"
        points.append(kb.point(place, t["floor"], t["p2B"], labels=(fl, "p2B (A/B kernel)"), claim="tie" if b == 1 else "a",
                               original=b == 48))
        points.append(kb.point(place, t["floor"], t["p2A"], labels=(fl, "p2A (A/B kernel)"), claim="tie" if b == 1 else "a"))
        points.append(kb.point(place, t["read_distinct"], t["read_refs"],
                               labels=("read only, distinct pages once (G1024 W4 D2)",
                                       "read only, every block-table reference (G256 W4 D2)"),
                               claim="tie" if b == 1 else "a"))
        points.append(kb.point(place, t["launch"], t["launch_x2"],
                               labels=("one empty launch (G1024)", "two empty launches (G1024 each)"), claim="a"))
        points.append(kb.point(place, t["p2B"], t["p2B_copy"], labels=("p2B", "p2B (same arm)"), control=True))
        points.append(kb.value(place, t["launch"], what="one empty launch (G1024 x 4 waves, one store each)"))
    return {"points": points, "finding": "; ".join(notes)}
