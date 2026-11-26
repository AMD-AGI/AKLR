"""Candidate text for cases/fp8_paged_mqa_logits.md, "Structure: request-major or page-major grid" (order
structure__logits_request_or_page_major), statement 2 (no evidence ids):

 2. "The crossover moves with the sharing ratio (page references / distinct pages of the call), not with the batch
    itself: vary n_pages at a fixed batch to move the ratio and find where it flips."

Page-major (p2B's path forced) against request-major (p2B's small-batch path forced; at batch 24 also p2A as
delivered, whose request-band workgroups catch cross-request re-reads in L2) at
fixed batches with the pool size (and at two places the table width) moved so that the expected references per
distinct page go from ~1 to ~6. AKLR draws tables uniform over the pool with replacement, so the ratio is
batch * max_blocks / (n_pages * (1 - exp(-batch * max_blocks / n_pages))). Pools under 256 MiB (the MALL) are
marked by pool_MiB in the place: a re-read there need not reach HBM even for request-major.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "structure__logits_request_or_page_major", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [2]}

PM = "page-major, a workgroup per page range, queries in LDS (p2B path)"
RM = "request-major, a wave per page, query in registers (p2B small-batch path)"
A = "p2A as delivered (request-major slices / request-band L2 reuse; sort + band from 36)"

# (batch, n_pages, max_blocks)
PLACES = [
    (1, 1200, 4845),
    (4, 4845, 4845), (4, 250000, 4845),
    (8, 10000, 4845), (8, 250000, 4845),
    (24, 20000, 4845), (24, 250000, 4845), (24, 250000, 1024),
    (48, 12000, 1024), (48, 250000, 4845),
]


def run():
    points, snrs = [], {}
    for batch, n_pages, max_blocks in PLACES:
        t = c.task(batch, n_pages, max_blocks)
        arms = {"pm": c.page_major(), "rm": c.request_major()}
        if batch == 24:  # p2A's request-band path (L2 reuse of shared keys) is the stronger request-major arm here
            arms["a"] = c.p2A()
        try:
            case, snrs[case] = c.checked(t, arms)
        except Exception as error:  # p2A builds only the shapes it was written for (asserts on band widths)
            if "a" not in arms:
                raise
            arms.pop("a")
            snrs[t.cases[0] + " p2A"] = f"{type(error).__name__}: {error}"
            case, snrs[case] = c.checked(t, arms)
        times = kb.time_kernels(t, case, {k: m.run for k, m in arms.items()})
        where = c.place(batch, n_pages, max_blocks)
        ratio = where["refs_per_distinct_page"]
        claim = "a" if ratio >= 2 else None  # the statement names no threshold: only high sharing is claimed for PM
        points.append(kb.point(where, times["pm"], times["rm"], labels=(PM, RM), claim=claim, line=2))
        if "a" in arms:
            points.append(kb.point(where, times["pm"], times["a"], labels=(PM, A), claim=claim, line=2))
        if (batch, n_pages) == (4, 4845):
            ctl = kb.time_kernels(t, case, {"x": arms["rm"].run, "y": arms["rm"].run})
            points.append(kb.point(where, ctl["x"], ctl["y"], labels=(RM, RM + " (again)"), control=True, line=2))
    return {"points": points, "accuracy_snr_db": snrs,
            "finding": "page-major against request-major at fixed batch with the sharing ratio moved by the pool"}
