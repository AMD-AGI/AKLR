"""moe/few_tokens.md, Cost and risk, line 182 (E9) at its original place: "on the 896-expert fold above, running the
sort chain twice added 0.5-1.5%" -- E9: +0.64/+0.94/+0.39/+1.60/+1.09 us over 49.86/67.78/83.09/109.90/135.88 us
at 8/12/16/24/32 tokens (fp8 x MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584).

Arm a: the delivered kernel (b170772dab5a90d6, served at exactly 8/12/16/24/32 tokens, its stage 1 runs
_fold_sort: mask clear to placement barrier). Arm b: k896_sort2/, the same sources with _fold_sort called twice in
every stage-1 workgroup (the first result discarded, identical output).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb
import torch

META = {"order": "moe__few_tokens__08_cost_and_risk", "page": "moe/few_tokens.md", "statements": [182]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
            "b170772dab5a90d6.json")
TOKENS = (8, 12, 16, 24, 32)
E9_BASE = {8: 49.86, 12: 67.78, 16: 83.09, 24: 109.90, 32: 135.88}
E9_ADD = {8: 0.64, 12: 0.94, 16: 0.39, 24: 1.60, 32: 1.09}


def _snr(ref, x):
    return (10 * torch.log10((ref * ref).sum() / ((ref - x) ** 2).sum().clamp_min(1e-30))).item()


def _schema():
    """kb.schema_text keeps only workload axes; this op's workloads also carry the SiTUv2 scalars (beta 4,
    linear_beta 25), so the template's own workloads (8/12/16/24/32 tokens) are kept whole."""
    import json
    from pathlib import Path
    raw = json.loads(Path(TEMPLATE).read_text())
    assert sorted(w["axes"]["n_tokens"] for w in raw["workloads"]) == list(TOKENS)
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def run():
    points = []
    task = kb.Task(_schema())
    once = kb.load_impl(TEMPLATE)
    twice = kb.load_dir(os.path.join(HERE, "k896_sort2"))
    for case in task.cases:
        m = kb._case_axes(case)["n_tokens"]
        # kb.accuracy reads about -3 dB for the delivered kernel itself against aiter on this task (the task's
        # beta/linear_beta are 1.0, both arms alike), so the variant is held to the delivered kernel's output:
        # its SNR against the delivered output must reach the delivered kernel's own run-to-run SNR minus 3 dB
        call = task.kernel_call(case)
        outs = []
        for k in (once, once, twice):
            r = k.run(**call)
            outs.append((r if torch.is_tensor(r) else call["out"]).float().clone())
        own, var = _snr(outs[0], outs[1]), _snr(outs[0], outs[2])
        print(case, f"delivered run-to-run {own:.1f} dB, twice vs delivered {var:.1f} dB", flush=True)
        if var < own - 3.0:
            raise AssertionError(f"{case}: sort-twice variant {var:.1f} dB against delivered {own:.1f} dB")
        arms = {"fold, sort chain once (delivered)": once.run, "fold, sort chain twice": twice.run}
        if m == 16:
            arms["fold, sort chain once (delivered), control"] = once.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "fused_moe", "n_tokens": m, "n_experts": 896, "topk": 16, "model_dim": 3584,
                 "inter_dim": 384, "routes": 16 * m}
        a, b = t["fold, sort chain once (delivered)"], t["fold, sort chain twice"]
        points.append(kb.point(place, a, b, labels=("fold, sort chain once (delivered)", "fold, sort chain twice"),
                               claim="tie", original=True, line=182))
        diffs = kb._at_case([y - x for x, y in zip(a, b)], case)
        points.append(kb.value(place, diffs, what="added time of a second sort chain per stage-1 workgroup",
                               claimed=E9_ADD[m], original=True, line=182))
        points.append(kb.value(place, a, what="call time of the delivered fold", claimed=E9_BASE[m],
                               original=True, line=182))
        if m == 16:
            points.append(kb.point(place, a, t["fold, sort chain once (delivered), control"],
                                   labels=("fold, sort chain once (delivered)", "same, second label"),
                                   control=True, line=182))
    return {"points": points,
            "finding": "cost of running the 896-expert fold's _fold_sort twice per stage-1 workgroup, 8-32 tokens"}
