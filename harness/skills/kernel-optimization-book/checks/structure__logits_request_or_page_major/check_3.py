"""Candidate text for cases/fp8_paged_mqa_logits.md, "Structure: request-major or page-major grid" (order
structure__logits_request_or_page_major), statement 3 (no evidence ids):

 3. "Page-major needs the queries of every request a workgroup serves: staged in LDS (p2B at batch 8-48) it is
    faster than loading each query from global memory per page (p2A at batch 36, 48). How many requests' queries
    fit in LDS (32 heads x 128 fp8 a request) and what the kernel must do beyond that (p2B stages 35 of 48 at
    batch 48)."

One page-major kernel (p2B's), two query sources: as built (LDS-staged: early up to 24 requests, late up to 36,
hybrid 35 of 48 at 48) against the same kernel compiled with LDS_BYTES = 0 so that every reference loads its
query from global memory (list cap 1536 instead of 3072 references a workgroup; no workgroup overflows at these
places, the mean being batch * 4845 / 256). Plus p2B against p2A at 36 and 48 as the statement names them.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "structure__logits_request_or_page_major", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [3]}

LDS = "page-major, queries staged in LDS (p2B: early <= 24, late <= 36, hybrid above)"
GLB = "page-major, each reference's query from global memory (p2B, LDS staging off)"
A = "p2A as delivered (sort + band workgroups, queries from global, at 36, 48)"


def run():
    points, snrs = [], {}
    for batch, n_pages in ((4, 4845), (8, 50264), (24, 50264), (36, 50264), (48, 50264), (48, 250000)):
        t = c.task(batch, n_pages)
        arms = {"lds": c.page_major(), "glb": c.page_major_global_q()}
        if batch >= 36 and n_pages == 50264:
            arms["a"] = c.p2A()
        case, snrs[case] = c.checked(t, arms)
        times = kb.time_kernels(t, case, {k: m.run for k, m in arms.items()})
        where = c.place(batch, n_pages)
        points.append(kb.point(where, times["lds"], times["glb"], labels=(LDS, GLB), claim="a", line=3))
        if "a" in arms:
            points.append(kb.point(where, times["lds"], times["a"], labels=(LDS, A), claim="a", line=3,
                                   original=True))
        if batch == 36:
            ctl = kb.time_kernels(t, case, {"x": arms["glb"].run, "y": arms["glb"].run})
            points.append(kb.point(where, ctl["x"], ctl["y"], labels=(GLB, GLB + " (again)"), control=True, line=3))
    return {"points": points, "accuracy_snr_db": snrs,
            "finding": "LDS-staged against global-memory queries in one page-major kernel"}
