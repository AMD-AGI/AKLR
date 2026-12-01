"""flydsl/debug-flydsl-kernel.md, section "Locate it from the host" (no evidence cited, both unmarked):

line 129: "Do not guess which buffer went bad — print them. Probes like these are temporary: put them in the kernel
or in a scratch script, and remove them before you hand the kernel back. A submitted kernel carries no `print`, and
a probe left behind reads to the next session as something the operator is supposed to emit"
line 141: "The first buffer in the chain that contains NaN is where to look. A NaN in `max_logits` and a NaN in
`temp_out` are different bugs. When the bug is found, the fix goes into the kernel and the probes do not."

What is measured:
- 129: how many delivered kernels (every impl in /shared/kernels_index.tsv, i.e. under /exp/aklr/aklr/**/impls) call
  print/printf; and what a host probe (synchronize + print) left in a delivered kernel's run() does on AKLR's ruler
  (CUDA-graph capture). Timing control: the clean kernel under two labels.
- 141: the page's probe applied to aiter's FlyDSL split-KV paged-attention decode (aiter.ops.flydsl.pa_decode, the
  kernel whose buffers the snippet names), with one fault injected per place: NaN in Q, NaN in K, +inf in K, NaN in
  V, NaN in K past the context end, and NaN in K with max_partitions=1 (direct-write plan). NaN counts per buffer.
"""
import csv
import os
import re
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__06_locate_it_from_the_host",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [129, 141]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PRINT = re.compile(r"^\s*print\s*\(|fx\.printf|\bprintf\s*\(", re.M)


def _impl_paths():
    index = "/shared/kernels_index.tsv"
    if os.path.exists(index):
        return [r["path"] for r in csv.DictReader(open(index), delimiter="\t")]
    import glob
    return glob.glob("/exp/aklr/aklr/**/impls/**/*.json", recursive=True)


def _print_scan(points):
    scanned = with_print = 0
    for path in _impl_paths():
        try:
            sources = kb.impl_sources(path)
        except Exception:
            continue
        scanned += 1
        with_print += any(PRINT.search(s) for s in sources.values())
    points.append(kb.value({"op": "all delivered impls", "what": "sources scanned"}, [float(scanned)],
                           what="delivered impls scanned", unit="count", line=129))
    points.append(kb.value({"op": "all delivered impls", "what": "print/printf in source"}, [float(with_print)],
                           what="delivered impls whose sources call print/printf", unit="count", line=129,
                           original=True))
    return scanned, with_print


def _probe_left_in(points):
    import torch
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    kernel = kb.load_impl(GEMM)

    def probed(*args, **kwargs):
        out = kernel.run(*args, **kwargs)
        torch.cuda.synchronize()
        tensors = [x for x in list(args) + list(kwargs.values()) if torch.is_tensor(x)]
        print(f"probe out nan={int(tensors[-1].isnan().sum())}", file=sys.stderr)
        return out

    case = task.cases[0]
    acc = kb.accuracy(task, probed, case)
    place = {"op": "gemm", "n": 1024, "k": 7168, "m": 64}
    # the control first: a failed capture leaves the process's stream unusable
    times = kb.time_kernels(task, case, {"clean": kernel.run, "clean again": kernel.run})
    points.append(kb.point(place, times["clean"], times["clean again"], labels=("delivered ring", "delivered ring"),
                           control=True, line=129))
    try:
        kb.time_kernels(task, case, {"probed": probed}, rounds=2)
        captured, err = 1.0, ""
    except Exception as e:  # a host synchronize inside graph capture
        captured, err = 0.0, f"{type(e).__name__}: {e}"[:200]
    points.append(kb.value({**place, "arm": "delivered ring + host probe in run()"}, [captured],
                           what="AKLR graph-timed run succeeds (1) or fails (0)", unit="count", line=129,
                           error=err, snr_db=acc["out"]["snr_db"] if "out" in acc else None))
    return captured, err


def _faults(points):
    import torch
    import pa_faults as P
    inp = P.make(4, [4096, 3000, 2048, 1024])
    base = {"op": "pa_decode flydsl bf16", "batch": 4, "n_heads": 16, "n_kv_heads": 2, "head_dim": 128,
            "block_size": 16, "ctx": "4096,3000,2048,1024"}
    probe, out = P.run(inp)
    err = float((out.float() - P.reference(inp)).abs().max())
    points.append(kb.value({**base, "fault": "none"}, [err], what="max abs error vs fp32 reference", unit="abs",
                           line=141))
    page = int(inp["table"][0, 3])
    past = int(inp["table"][1, 3000 // 16])

    def with_(name, idx, val, **kw):
        t = inp[name].clone()
        t[idx] = val
        return P.run(dict(inp, **{name: t}), **kw)[0]

    cases = {
        "none": probe,
        "NaN in Q": with_("q", (0, 0, 7), float("nan")),
        "NaN in K": with_("k", (page, 0, 5, 7), float("nan")),
        "+inf in K": with_("k", (page, 0, 5, 7), float("inf")),
        "NaN in V": with_("v", (page, 0, 5, 7), float("nan")),
        "NaN in K past context end": with_("k", (past, 0, 3000 % 16 + 2, 7), float("nan")),
        "NaN in K, max_partitions=1": with_("k", (page, 0, 5, 7), float("nan"), max_partitions=1),
    }
    for fault, pr in cases.items():
        plan = "max_partitions=1 (direct write)" if "max_partitions=1" in fault else "max_partitions=64 (reducer)"
        for buf in ("max_logits", "exp_sums", "temporary_output", "output"):
            points.append(kb.value({**base, "plan": plan, "fault": fault, "buffer": buf}, [float(pr[buf])],
                                   what=f"NaN count in {buf}", unit="count", line=141,
                                   original=(fault in ("NaN in K", "NaN in V"))))
        points.append(kb.value({**base, "plan": plan, "fault": fault, "buffer": "temporary_output written"},
                               [float(pr["temp_written"])], what="temporary_output elements written (not sentinel)",
                               unit="count", line=141))
    return cases, err


def run():
    points = []
    scanned, with_print = _print_scan(points)
    with kb.card():
        cases, err = _faults(points)
    captured, cap_err = _probe_left_in(points)
    nk, nv, nq = cases["NaN in K"], cases["NaN in V"], cases["NaN in Q"]
    finding = (f"{with_print} of {scanned} delivered impls call print; a host probe left in run() "
               f"{'breaks' if not captured else 'does not break'} AKLR graph timing ({cap_err[:40]}). "
               f"pa_decode faults: K NaN -> max_logits {nk['max_logits']}, exp_sums {nk['exp_sums']}, "
               f"temp_out {nk['temporary_output']}; Q NaN -> max_logits {nq['max_logits']}, exp_sums {nq['exp_sums']}; "
               f"V NaN -> exp_sums {nv['exp_sums']}, temp_out {nv['temporary_output']}; max_logits never carries a "
               f"NaN (the max drops it); with max_partitions=1 the intermediates are not written "
               f"({cases['NaN in K, max_partitions=1']['temp_written']} elements), only output shows the NaN.")
    return {"points": points, "finding": finding}
