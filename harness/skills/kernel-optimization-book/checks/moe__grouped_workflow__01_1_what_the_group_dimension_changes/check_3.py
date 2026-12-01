"""moe/grouped_workflow.md, section 1, line 74 (E1): "forward and dgrad stayed close to their balanced throughput
under skew; only wgrad lost a large share of it."  Second kernel for the forward half (see check_1.py for the
first): AKLR fused_moe, FlyDSL, a4w4, model_dim 6144, 257 experts (256 routable), topk 9, inter_dim 256 -- many small
experts. Same tensors in every arm, only topk_ids changed:
  balanced: token t -> experts (t*9 + j) mod 256;
  zipf:     each token draws 9 distinct experts with probability ~ 1/(rank+1) (seeded): a realistic long tail;
  hot:      every token -> experts 0..8 (the one-hot extreme).
"""
import sys; sys.path.insert(0, "/exp")
import math
import kbcheck as kb

META = {"order": "moe__grouped_workflow__01_1_what_the_group_dimension_changes", "page": "moe/grouped_workflow.md",
        "statements": [74]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts257_"
            "topk9_inter_dim256/e33e2bc97ec165f1.json")
TOKENS = [512, 1024, 4096]
ROUTABLE = 256


def _ids(torch, like, pattern):
    t, k = like.shape
    dev = like.device
    if pattern == "balanced":
        ids = (torch.arange(t, device=dev)[:, None] * k + torch.arange(k, device=dev)[None, :]) % ROUTABLE
    elif pattern == "zipf":
        g = torch.Generator(device="cpu").manual_seed(1234)
        p = 1.0 / torch.arange(1, ROUTABLE + 1, dtype=torch.float64)
        ids = torch.multinomial(p.expand(t, ROUTABLE), k, replacement=False, generator=g).to(dev)
    else:
        ids = torch.arange(k, device=dev)[None, :].expand(t, k)
    return ids.to(like.dtype).contiguous()


def _snr(got, ref):
    a, b = got.double().flatten(), ref.double().flatten()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def run():
    import torch
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    kernel = kb.load_impl(TEMPLATE)
    baseline = task.contract.baseline.baseline
    for case in task.cases:
        tokens = int(kb._case_axes(case)["n_tokens"])
        api, base_call = task.api_call(case), task.kernel_call(case)
        own = kb.accuracy(task, kernel.run, case)["out"]["snr_db"]
        calls = {}
        for pattern in ("balanced", "zipf", "hot"):
            ids = _ids(torch, base_call["topk_ids"], pattern)
            call = dict(base_call, topk_ids=ids, out=torch.empty_like(base_call["out"]))
            with kb.card():
                ref = baseline(**dict(api, topk_ids=ids.clone()))
                ref = ref["out"] if hasattr(ref, "keys") else ref
                kernel.run(**call)
                torch.cuda.synchronize()
            snr = _snr(call["out"], ref)
            top = int(torch.bincount(ids.flatten().long(), minlength=ROUTABLE).max())
            notes.append(f"T={tokens} {pattern}: snr {snr:.1f} dB (own {own:.1f}), busiest expert {top} routes")
            assert snr >= min(own, 30.0) - 3.0, notes[-1]
            calls[pattern] = call
        arms = {f"{p} routing": (lambda c=calls[p]: kernel.run(**c)) for p in calls}
        if tokens == 1024:
            arms["balanced routing (again)"] = lambda c=calls["balanced"]: kernel.run(**c)
        times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
        place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 6144, "n_experts": 257, "topk": 9,
                 "inter_dim": 256, "routes_per_expert_balanced": round(tokens * 9 / ROUTABLE, 1)}
        bal = times["balanced routing"]
        for p in ("zipf", "hot"):
            sk = times[f"{p} routing"]
            pl = dict(place, skew=p)
            points.append(kb.point(pl, bal, sk, labels=("balanced routing", f"{p} routing"), line=74))
            points.append(kb.value(pl, kb._at_case([s / b for s, b in zip(sk, bal)], case),
                                   what=f"{p} / balanced time (inverse throughput ratio)", claimed=1.0, unit="ratio",
                                   tolerance_pct=10.0, line=74))
        if "balanced routing (again)" in times:
            points.append(kb.point(dict(place, skew="none"), bal, times["balanced routing (again)"],
                                   labels=("balanced routing", "balanced routing (again)"), control=True, line=74))
    return {"points": points, "finding": "; ".join(notes)}
