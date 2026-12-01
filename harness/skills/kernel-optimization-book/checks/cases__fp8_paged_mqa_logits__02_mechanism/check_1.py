"""cases/fp8_paged_mqa_logits.md, section Mechanism (order cases__fp8_paged_mqa_logits__02_mechanism).

Line 167 (unmarked): "The batch <= 4 body keeps two pages in flight through its whole loop at 2 workgroups per CU
(512 on 256 CUs); ../attention/schedule_sync.md §10 found a prologue depth of 2 paying on some grids and losing on
others ... so the depth is a per-kernel result."

Arms, both the delivered n_heads 64 kernel (db2a94175bd6e1d0) at batch 1, 2, 4 (its small_kernel body):
  "small body, 2 pages in flight (delivered)"  -- look-ahead of the next page's nine loads before this page's MFMAs
  "small body, 1 page in flight"               -- depth1/kernel.py: the same source, loop issues and computes its own page
Axes: batch (grid 512/256/128 slices x batch), pages per wave (max_blocks: 1024 -> ~1 page a wave at batch 1,
4097 -> ~2-3, 16384 -> ~8; at batch 4 4097 -> ~8, 16384 -> ~16). Context is full (context_lens = max_seq_len).
Line 165 is a description of the band body's code: checked by reading the source (see the report), not timed here.
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "cases__fp8_paged_mqa_logits__02_mechanism", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [167]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
N_PAGES = 111670
# (batch, max_blocks, original place?)
PLACES = [(1, 4097, True), (2, 4097, True), (4, 4097, True), (1, 1024, False), (1, 16384, False),
          (4, 1024, False), (4, 16384, False)]
L2 = "small body, 2 pages in flight (delivered)"
L1 = "small body, 1 page in flight"


def _split(b, mb):
    """The delivered kernel's slice count for its small-batch body (its _build, batch <= 4)."""
    split = max(1, min({1: 512, 2: 256, 4: 128}[b], -(-mb // 4)))
    return max(split, -(-mb // 64))


def run():
    points = []
    notes = []
    workloads = [{"batch": b, "n_pages": N_PAGES, "max_blocks": mb, "max_seq_len": mb * 64} for b, mb, _ in PLACES]
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=workloads))
    deep = kb.load_impl(TEMPLATE)
    shallow = kb.load_dir(os.path.join(HERE, "depth1"))
    for b, mb, orig in PLACES:
        case = next(c for c in task.cases if f"batch={b}," in c and f"max_blocks={mb}," in c)
        for label, k in ((L2, deep), (L1, shallow)):
            acc = kb.accuracy(task, k.run, case)
            notes.append(f"{case} {label}: {acc}")
            print(case, label, acc, flush=True)
        arms = {L2: deep.run, L1: shallow.run}
        if (b, mb) == (1, 4097):
            arms[L2 + " (control copy)"] = deep.run
        times = kb.time_kernels(task, case, arms)
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "batch": b, "n_pages": N_PAGES, "max_blocks": mb,
                 "max_seq_len": mb * 64, "pages_per_wave": round(mb / _split(b, mb) / 4, 2)}
        points.append(kb.point(place, times[L2], times[L1], labels=(L2, L1), claim="a", original=orig, line=167))
        if (b, mb) == (1, 4097):
            points.append(kb.point(place, times[L2], times[L2 + " (control copy)"], labels=(L2, L2 + " copy"),
                                   control=True, line=167))
    return {"points": points, "notes": notes,
            "finding": "depth-2 look-ahead vs depth-1 in the delivered small-batch body across batch and pages per wave"}
