"""pitfalls/degenerate_points.md, section "Root cause", line 29 (unmarked, no evidence id):
"Every benchmark size gives every request exactly 8 rows. Each workload sets the page table's width to 8 x batch,
and the per-request lengths (cu_seqlens_k) are drawn with a minimum of the query length (8) and a total of the
table's width. The sampler gives each request the minimum and spreads only the spare rows, total - requests *
minimum, which is 0 here. So the benchmark times only the fast path, and accuracy holds because the slow path is
right too."

What is measured:
 1. per benchmark size (the delivered schema's 11 workloads), from AKLR's own timing inputs (kb.Task): the fraction
    of requests that pass the kernel's fast-path test (start == 8 b and length == 8, kernel.py line 114);
 2. the same at sizes with spare rows (table width > 8 batch);
 3. the kernel against aiter's baseline at batch 4 and 8, spare 0 (benchmark) and spare > 0 (1 spare row, 64 and
    4096 rows per request on average), with the kernel's SNR against the baseline at each;
 4. the kernel at spare 0 against the kernel at spare 1 on the same batch: the price of the slow path.
"""
import glob
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__degenerate_points__01_root_cause", "page": "pitfalls/degenerate_points.md",
        "statements": [29]}
LINE = 29
IMPL = glob.glob("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_causal_bf16_lse_has_block_"
                 "table_has_cu_seqlens_k_kv_cache_bfloat16_query_length8_n_heads96_page_size1/f6f727be6a8dd6e8.json")[0]
CH = 8


def _axes(case):
    return {k: int(float(v)) for k, v in kb._case_axes(case).items()}


def _fast_fraction(call, batch):
    cu = call["cu_seqlens_k"].view(-1).cpu().tolist()
    fast = sum(1 for b in range(batch) if cu[b] == CH * b and cu[b + 1] - cu[b] == CH)
    lens = [cu[b + 1] - cu[b] for b in range(batch)]
    return fast / batch, lens


def _place(a, spare_label):
    return {"op": "mla", "query_length": 8, "n_heads": 96, "page_size": 1, "batch": a["batch"],
            "n_pages": a["n_pages"], "table_width": a["table_width"], "rows_per_request": spare_label}


def _schema(workloads):
    """kb.schema_text with the workloads' scalars kept: this op's call needs head_dim_v, sm_scale and kv_scale,
    the same at every delivered workload, and schema_text writes the axes only."""
    import json
    raw = json.load(open(IMPL))
    scalars = raw["workloads"][0]["scalars"]
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(scalars)} for w in workloads]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    points = []
    notes = []
    # 1. the benchmark sizes, as the delivered schema lists them
    bench = kb.Task.of_file(IMPL)
    for case in bench.cases:
        a = _axes(case)
        frac, lens = _fast_fraction(bench.api_call(case), a["batch"])
        points.append(kb.value(_place(a, "benchmark (spare 0)"), [frac], what="fraction of requests on the fast "
                               "path (start 8b, length 8)", claimed=1.0, unit="fraction", tolerance_pct=0.0,
                               original=True, line=LINE, spare=a["table_width"] - CH * a["batch"],
                               max_len=max(lens), min_len=min(lens)))
    # 2.-4. the same batches with spare rows
    widths = {"8 per request (spare 0)": lambda b: CH * b, "one spare row": lambda b: CH * b + 1,
              "64 per request on average": lambda b: 64 * b, "4096 per request on average": lambda b: 4096 * b}
    workloads = [{"batch": b, "n_pages": w(b), "table_width": w(b), "n_offsets": b + 1}
                 for b in (4, 8) for w in widths.values()]
    task = kb.Task(_schema(workloads))
    kernel = kb.load_impl(IMPL)
    calls = {}
    for case in task.cases:
        a = _axes(case)
        label = next(k for k, w in widths.items() if w(a["batch"]) == a["table_width"])
        place = _place(a, label)
        frac, lens = _fast_fraction(task.api_call(case), a["batch"])
        points.append(kb.value(place, [frac], what="fraction of requests on the fast path (start 8b, length 8)",
                               claimed=1.0 if a["table_width"] == CH * a["batch"] else None, unit="fraction",
                               tolerance_pct=0.0, line=LINE, spare=a["table_width"] - CH * a["batch"],
                               max_len=max(lens), min_len=min(lens)))
        acc = kb.accuracy(task, kernel.run, case)
        for out, r in acc.items():
            points.append(kb.value(place, [r.get("snr_db", float("nan"))], what=f"kernel SNR against the baseline, "
                                   f"{out}", unit="dB", line=LINE, max_abs_diff=r.get("max_abs_diff")))
        arms = {"FlashMLA fixed-8-row kernel": kernel.run}
        if a["batch"] == 8 and a["table_width"] == 64:
            arms["FlashMLA fixed-8-row kernel (again)"] = kernel.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        spare0 = a["table_width"] == CH * a["batch"]
        points.append(kb.point(place, t["FlashMLA fixed-8-row kernel"], t["baseline"],
                               labels=("FlashMLA fixed-8-row kernel", "aiter mla_gluon (baseline)"),
                               claim="a" if spare0 else None, original=spare0, line=LINE))
        if "FlashMLA fixed-8-row kernel (again)" in t:
            points.append(kb.point(place, t["FlashMLA fixed-8-row kernel"], t["FlashMLA fixed-8-row kernel (again)"],
                                   labels=("FlashMLA fixed-8-row kernel", "FlashMLA fixed-8-row kernel (again)"),
                                   control=True, line=LINE))
        calls[(a["batch"], a["table_width"])] = task.kernel_call(case)
    # 4. spare 0 against spare 1, same batch, same kernel: does one spare row push the batch onto the slow path?
    for b in (4, 8):
        c0, c1 = calls[(b, CH * b)], calls[(b, CH * b + 1)]
        t = kb.time_arms(task, {"spare 0": lambda c=c0: kernel.run(**c), "spare 1": lambda c=c1: kernel.run(**c)})
        points.append(kb.point({"op": "mla", "query_length": 8, "n_heads": 96, "page_size": 1, "batch": b,
                                "compare": "table width 8b vs 8b+1"}, t["spare 0"], t["spare 1"],
                               labels=("kernel, all requests 8 rows at 8b (fast path)",
                                       "kernel, one spare row (slow path)"), claim="a", line=LINE))
    return {"points": points, "finding": "see points: fast-path fraction per benchmark size, kernel vs baseline "
            "at spare 0 and spare > 0, and the slow path's price at one spare row"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str)[:20000])
