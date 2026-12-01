"""moe/grouped_workflow.md, section 1, line 74 (E1, E2):
"*(field, E1)* With an fp8 per-tensor kernel set, forward and dgrad stayed close to their balanced throughput under
skew; only wgrad lost a large share of it. *(field, E2)* The long tails of forward and dgrad calls in a training
trace came from overlap with collectives, not from skew."

E1's kernels (Primus-Turbo fork, training fp8 grouped GEMMs, wgrad) are not on this machine. The general relation
the forward half states -- an M-split expert GEMM forward keeps its balanced throughput under routing skew -- is
measured here on a delivered forward MoE kernel (AKLR fused_moe, FlyDSL, a4w4 per_1x32, model_dim 6144,
32 routable experts (n_experts 33), topk 9, inter_dim 2048): the same kernel on the same tensors, only topk_ids changed:
  balanced: token t routes to experts (t*9 + j) mod 32, every expert gets T*9/32 routes;
  hot:      every token routes to experts 0..8, 9 experts take everything, 23 are empty (the one-hot extreme).
Same FLOPs in both arms, so the time ratio hot/balanced is the inverse throughput ratio E1 reports.
"""
import sys; sys.path.insert(0, "/exp")
import math
import statistics
import kbcheck as kb

META = {"order": "moe__grouped_workflow__01_1_what_the_group_dimension_changes", "page": "moe/grouped_workflow.md",
        "statements": [74]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
            "topk9_inter_dim2048/fa7e6f02d24a4982.json")
TOKENS = [16, 256, 1024, 4096]
ROUTABLE = 32


def _ids(torch, like, pattern):
    t, k = like.shape
    if pattern == "balanced":
        ids = (torch.arange(t, device=like.device)[:, None] * k + torch.arange(k, device=like.device)[None, :]) % ROUTABLE
    else:
        ids = torch.arange(k, device=like.device)[None, :].expand(t, k)
    return ids.to(like.dtype).contiguous()


def _snr(got, ref):
    a, b = got.double().flatten(), ref.double().flatten()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    kernel = kb.load_impl(TEMPLATE)
    baseline = task.contract.baseline.baseline
    notes = []
    for case in task.cases:
        tokens = int(kb._case_axes(case)["n_tokens"])
        api = task.api_call(case)
        base_call = task.kernel_call(case)
        calls, snrs = {}, {}
        for pattern in ("balanced", "hot"):
            ids = _ids(torch, base_call["topk_ids"], pattern)
            call = dict(base_call)
            call["topk_ids"] = ids
            call["out"] = torch.empty_like(base_call["out"])
            api_p = dict(api)
            api_p["topk_ids"] = ids.clone()
            with kb.card():
                ref = baseline(**api_p)
                ref = ref["out"] if hasattr(ref, "keys") else ref
                kernel.run(**call)
                torch.cuda.synchronize()
            snrs[pattern] = _snr(call["out"], ref)
            calls[pattern] = call
        # the delivered kernel's SNR on AKLR's own (random-routing) inputs is the bound
        own = kb.accuracy(task, kernel.run, case)["out"]["snr_db"]
        notes.append(f"T={tokens}: snr balanced {snrs['balanced']:.1f} dB, hot {snrs['hot']:.1f} dB, own {own:.1f} dB")
        assert min(snrs.values()) >= min(own, 30.0) - 3.0, notes[-1]
        arms = {
            "balanced routing": lambda c=calls["balanced"]: kernel.run(**c),
            "balanced routing (again)": lambda c=calls["balanced"]: kernel.run(**c),
            "hot routing, 9 of 32 experts": lambda c=calls["hot"]: kernel.run(**c),
        }
        times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
        place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 6144, "n_experts": 33, "topk": 9,
                 "inter_dim": 2048, "routes_per_expert_balanced": round(tokens * 9 / ROUTABLE, 1)}
        bal, hot = times["balanced routing"], times["hot routing, 9 of 32 experts"]
        points.append(kb.point(place, bal, hot, labels=("balanced routing", "hot routing, 9 of 32 experts"),
                               claim=None, original=False, line=74))
        ratio = kb._at_case([h / b for h, b in zip(hot, bal)], case)
        points.append(kb.value(place, ratio, what="hot / balanced time (inverse throughput ratio)", claimed=1.0,
                               unit="ratio", tolerance_pct=10.0, original=False, line=74))
        if tokens == 1024:
            points.append(kb.point(place, bal, times["balanced routing (again)"],
                                   labels=("balanced routing", "balanced routing (again)"), control=True, line=74))
    return {"points": points, "finding": "; ".join(notes)}
