"""moe/grouped_variable_k.md, section 11 "Empty groups", line 223 (unmarked, no evidence id):
"As a GEMM tile body the zero store has no MFMA to hide under; Turbo's note puts that burst at ~0.27 us/MB against
a 0.17 us/MB write roofline (FP8:3996-4000)."

Turbo's FP8 grouped wgrad kernel (and its _zero_fill) is not on this machine. What is measured here is the general
number the sentence leans on: how fast a flat zero store (torch's fill kernel, Tensor.zero_) writes on MI355X, in
us per MB of output, across the 4 MiB L2 and 256 MiB MALL boundaries, on AKLR's ruler (CUDA graph, cache flushed
before each call). Reference arm: a device copy of the same output size (read + write)."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__11_11_empty_groups", "page": "moe/grouped_variable_k.md",
        "statements": [223]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
SIZES_MB = [1, 4, 16, 64, 256, 1024]


def run():
    import torch
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 4096}, workloads=[{"m": 16}]))
    points = []
    summary = {}
    for mb in SIZES_MB:
        n = mb * (1 << 20) // 4
        out = torch.empty(n, dtype=torch.float32, device="cuda")
        src = torch.randn(n, dtype=torch.float32, device="cuda")
        dst = torch.empty_like(src)
        out.fill_(1.0); out.zero_(); torch.cuda.synchronize()
        assert bool((out == 0).all())
        arms = {"flat zero store (zero_)": out.zero_,
                "flat copy (copy_)": lambda: dst.copy_(src)}
        if mb == 64:
            arms["flat zero store (zero_) again"] = out.zero_
        t = kb.time_arms(task, arms, rounds=16)
        z = t["flat zero store (zero_)"]
        per_mb = [x / mb for x in z]
        place = {"op": "zero_store", "mb": mb, "dtype": "fp32"}
        points.append(kb.value(place, per_mb, what="zero store us/MB (claimed write roofline 0.17)",
                               claimed=0.17, unit="us/MB", line=223, original=False))
        points.append(kb.point({"op": "zero_store_vs_copy", "mb": mb}, z, t["flat copy (copy_)"],
                               labels=("flat zero store", "flat copy"), claim="a", line=223, original=False))
        if mb == 64:
            points.append(kb.point({"op": "zero_store", "mb": mb, "control": True}, z,
                                   t["flat zero store (zero_) again"],
                                   labels=("zero_", "zero_ again"), control=True, line=223))
        import statistics
        summary[mb] = round(statistics.median(per_mb), 4)
        del out, src, dst
        torch.cuda.empty_cache()
    return {"points": points, "finding": f"zero_ us/MB by size MB: {summary}"}
