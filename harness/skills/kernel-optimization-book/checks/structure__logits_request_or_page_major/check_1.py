"""Candidate text for cases/fp8_paged_mqa_logits.md, "Structure: request-major or page-major grid" (order
structure__logits_request_or_page_major), statements 1 and 4 (no evidence ids: lane readings only):

 1. "When requests share KV pages, a page-major grid (a workgroup owns a set of pages and serves every request that
    references them) reads each page from HBM once, a request-major grid once per request. At 32 heads, page size
    64, 50264 pages and 4845 blocks a request, the page-major kernel /shared/ab_kernels/p2B is faster than the
    request-major /shared/ab_kernels/p2A from batch 8 up (lane readings: batch 24 88.8 against 98.4 us, batch 36
    99.8 against 117.3 us); request-major is as fast or faster at batch 1-4."
 4. "The case page's mechanism (one page a wave, the request's query and weights in registers for the workgroup's
    life) is the request-major design: it is the right one only while pages are not shared, or at batch <= 4."

Along the batch axis at the lanes' pool (50264 pages, 4845-page tables, uniform tables: batch * 4845 references
over the pool), three arms:
  - page-major (p2B with its page-major path forced at every batch: LDS-staged queries, bucket launch from 24)
  - request-major, p2B's own (its batch <= 4 path forced at every batch: a single-wave workgroup a run of one
    request's pages, query in registers, keys nt up to batch 2)
  - p2A as delivered (request-major page slices at 1-8, (request, band) workgroups for L2 reuse at 12-24, a sort
    then band workgroups at 36, 48)
and p2B as delivered against p2A as delivered at batch 24 and 36 (the lanes' readings).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "structure__logits_request_or_page_major", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [1, 4]}

PM = "page-major, a workgroup per page range, queries in LDS (p2B path)"
RM = "request-major, a wave per page, query in registers (p2B small-batch path)"
A = "p2A as delivered (request-major slices / request-band L2 reuse; sort + band from 36)"
B = "p2B as delivered (request-major <= 4, page-major >= 8)"


def run():
    points, snrs = [], {}
    for batch in (1, 2, 4, 8, 12, 24, 36, 48, 64):
        t = c.task(batch, 50264)
        arms = {"pm": c.page_major(), "rm": c.request_major(), "a": c.p2A()}
        case, snrs[batch] = c.checked(t, arms)
        times = kb.time_kernels(t, case, {k: m.run for k, m in arms.items()})
        where = c.place(batch, 50264)
        served = batch <= 48
        claim_pm = ("a" if batch >= 8 else "b") if served else None
        points.append(kb.point(where, times["pm"], times["rm"], labels=(PM, RM), claim=claim_pm, line=1))
        points.append(kb.point(where, times["pm"], times["a"], labels=(PM, A), claim=claim_pm, line=1,
                               original=batch in (24, 36)))
        # statement 4: the case page's design (request-major) is right only at batch <= 4 here
        points.append(kb.point(where, times["rm"], times["pm"], labels=(RM, PM),
                               claim=("a" if batch <= 4 else "b") if served else None, line=4))
        if batch == 24:
            ctl = kb.time_kernels(t, case, {"x": arms["pm"].run, "y": arms["pm"].run})
            points.append(kb.point(where, ctl["x"], ctl["y"], labels=(PM, PM + " (again)"), control=True, line=1))
    return {"points": points, "accuracy_snr_db": snrs,
            "finding": "page-major against two request-major arms along batch at the lanes' 50264-page pool"}
