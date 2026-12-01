"""moe/few_tokens.md, Counter-signals.

line 144 (E6): "1 and 2 tokens. The kernel is not built there. The kernel of the same shape for those counts runs two
launches with no sort at all, one set of workgroups per route, and measured 2.472 and 1.990 over aiter in one run of
2026-10, its ruler not stated in the record"
line 162 (no evidence): "Output that must be bitwise reproducible. The atomic stage 2 adds a token's 9 rows in arrival
order. Use a fixed-order stage 2 there, for example one wave per route and an LDS sum in route order, as the kernel of
the same shape does at 1-2 tokens"

Kernels (delivered, 257 experts, top-9, model dim 6144, inter 256):
  all-m   f13fecf15dbe0a9d, 1..4096 tokens; at 1-2 tokens two launches, no sort, one wave per route in stage 2
  fold    5d5b47d0fbd5c2ba, 8..64 tokens; the page's kernel: sort folded into stage 1, bf16x2 atomic stage 2
"""
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__few_tokens__05_counter_signals", "page": "moe/few_tokens.md", "statements": [144, 162]}
BASE = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/"
ALLM = BASE + "f13fecf15dbe0a9d.json"
FOLD = BASE + "5d5b47d0fbd5c2ba.json"
CLAIMED = {1: 2.472, 2: 1.990}
REPEATS = 8


def mismatches(task, run, case):
    """Elements of ``out`` that differ bitwise from the first of REPEATS calls on the same inputs."""
    import torch
    call = task.kernel_call(case)
    outs = []
    with kb.card():
        for _ in range(REPEATS):
            c = dict(call)
            c["out"] = torch.empty_like(call["out"])
            r = run(**c)
            outs.append((r if isinstance(r, torch.Tensor) else c["out"]).clone())
        torch.cuda.synchronize()
    ref = outs[0].view(torch.int16)
    return max(int((o.view(torch.int16) != ref).sum().item()) for o in outs[1:]), ref.numel()


def run():
    allm, fold = kb.load_impl(ALLM), kb.load_impl(FOLD)
    task = kb.Task(kb.schema_text(ALLM, workloads=[{"n_tokens": t} for t in (1, 2, 4, 8, 16)]))
    points, notes = [], []
    for case in task.cases:
        t = int(case.split("=")[1])
        place = {"op": "fused_moe", "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256, "n_tokens": t}
        acc = kb.accuracy(task, allm.run, case)["out"]["snr_db"]
        notes.append(f"{case} all-m SNR {acc:.1f} dB")
        arms = {"all-m kernel (no sort, route-parallel at 1-2)": allm.run}
        if t >= 8:
            facc = kb.accuracy(task, fold.run, case)["out"]["snr_db"]
            notes.append(f"{case} fold SNR {facc:.1f} dB")
            arms["fold kernel (sort in stage 1, atomic stage 2)"] = fold.run
        times = kb.time_kernels(task, case, arms, baseline=True)
        for label in arms:
            speed = [b / a for a, b in zip(times[label], times["baseline"])]
            points.append(kb.point(place, times[label], times["baseline"], labels=(label, "aiter baseline"),
                                   claim="a" if (t <= 2 and label.startswith("all-m")) else None,
                                   original=(t <= 2 and label.startswith("all-m")), line=144))
            points.append(kb.value(place, kb._at_case(speed, case), what=f"speedup of {label} over aiter",
                                   claimed=CLAIMED.get(t) if label.startswith("all-m") else None, unit="x",
                                   original=t <= 2, line=144))
        if t == 1:
            c = kb.time_kernels(task, case, {"all-m": allm.run, "all-m again": allm.run})
            points.append(kb.point(place, c["all-m"], c["all-m again"], labels=("all-m", "all-m again"),
                                   control=True, line=144))
        for label, k in arms.items():
            n, total = mismatches(task, k, case)
            notes.append(f"{case} {label}: {n} of {total} elements differ over {REPEATS} repeats")
            points.append(kb.value(place, kb._at_case([float(n)], case), unit="elements",
                                   what=f"elements of out differing bitwise over {REPEATS} repeats, {label}",
                                   claimed=None, original=False, line=162))
    return {"points": points, "finding": "; ".join(notes)}
