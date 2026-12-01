"""attention/INDEX.md, "Route by symptom", line 63 (unmarked, no evidence):
  "| A delta under ~1%, a noisy cell, or two rulers that disagree | `measurement.md` §1–§4, §6 |"
The row implies that ~1% is where a delta stops being trustworthy. This check measures, on AKLR's ruler (CUDA graph,
cache flushed), the floor of one delivered attention kernel at three batches: the same kernel on the same tensors
under two labels (in-process control), and the same kernel on a second allocation of the same inputs placed after a
4 GiB filler (placement), all arms paired by round in one time_arms call.
Line 61 is a pointer only (see the report)."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "attention__INDEX__01_route_by_symptom", "page": "attention/INDEX.md", "statements": [63]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/"
        "unified_attention_max_q8_window2047_0_kv_split_pages_n_heads16_n_kv_heads2_head_dim64_block_size16/"
        "1516b0eb9622786d.json")
BATCHES = (1, 16, 64)



def run():
    points = []
    # the delivered schema itself (its workloads carry softmax_scale, which schema_text would drop)
    task0 = kb.Task.of_file(IMPL)
    kernel = kb.load_impl(IMPL)
    cases = [c for c in task0.cases if int(kb._case_axes(c)["batch"]) in BATCHES]
    calls0 = {case: task0.kernel_call(case) for case in cases}
    filler = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
    task1 = kb.Task.of_file(IMPL)
    calls1 = {case: task1.kernel_call(case) for case in cases}
    acc = {}
    for case in cases:
        acc[case] = (kb.accuracy(task0, kernel.run, case), kb.accuracy(task1, kernel.run, case))
        print(case, acc[case])
        c0, c1 = calls0[case], calls1[case]
        t = kb.time_arms(task0, {
            "first": lambda: kernel.run(**c0),
            "first_again": lambda: kernel.run(**c0),
            "after_filler": lambda: kernel.run(**c1),
        })
        t = {k: kb._at_case(v, case) for k, v in t.items()}
        batch = int(kb._case_axes(case)["batch"])
        place = {"op": "unified_attention", "batch": batch, "total_q": 8 * batch, "n_blocks": 65536,
                 "max_blocks": 2048, "window": 2047}
        points.append(kb.point(place, t["first"], t["first_again"], line=63, control=True,
                               labels=("split-KV GQA-packed triton, tensors A", "same kernel, same tensors A")))
        points.append(kb.point(place, t["first"], t["after_filler"], line=63, claim=None,
                               labels=("split-KV GQA-packed triton, inputs allocated first",
                                       "same kernel, inputs re-allocated after a 4 GiB filler")))
        points.append(kb.value(place, t["first"], what="kernel time, tensors A", line=63))
    del filler
    return {"points": points,
            "finding": "same-kernel floor of a delivered paged attention kernel: in-process control and placement gap per batch"}
