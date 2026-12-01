"""moe/grouped_measurement.md, "Route here when", l.31 (no evidence cited, unmarked):

  "- A delta sits near 1% on skewed cells, or two runs of identical code disagree."

A routing bullet. The relation it leans on is the page's §5 ("The floor belongs to the cell", E12: a code-identical
control arm read -0.02% on the balanced cell and +1.39% on the skewed one; E13/E14: identical code moved +-2.5% /
-1.8% run to run), measured on Primus-Turbo's grouped GEMMs, which are not on this machine. What is measured here is
the same relation on delivered sorted-token FlyDSL fused_moe kernels: the A-vs-A floor (one kernel under two labels,
same tensors, paired rounds) on the balanced cell against skewed cells of the same shape (half the tokens on one
expert; every token on the first experts), and the absolute time of each cell, which `kbcheck verdict` compares
across the three fresh processes (run-to-run agreement of identical code). Routing is rewritten in place in the
kernel's topk_ids before timing; each rewritten cell's output is checked against aiter's baseline on the same ids.
"""
import math
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__00_route_here_when", "page": "moe/grouped_measurement.md",
        "statements": [31]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
K256 = IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1_inter_dim512/0406d4dde7c767c3.json"
K513 = IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"


def _route(ids, routing):
    """Rewrite topk_ids in place: 'balanced' keeps AKLR's random routing; 'heavy' puts every other token on
    experts 0..k-1; 'onehot' puts every token there."""
    import torch
    T, k = ids.shape
    first = torch.arange(k, device=ids.device, dtype=ids.dtype).repeat(T, 1)
    if routing == "heavy":
        ids[0::2].copy_(first[0::2])
    elif routing == "onehot":
        ids.copy_(first)


def _snr(task, kernel, case, routing):
    import torch
    from aklr.core.contract import semantics
    with kb.card():
        ref_call = task.api_call(case)
        _route(ref_call["topk_ids"], routing)
        ref = task.contract.baseline.baseline(**ref_call)
        name = task.output_names()[0]
        ref = ref[name] if hasattr(ref, "keys") else (ref[0] if isinstance(ref, (tuple, list)) else ref)
        request = task.requests[case]
        call = {key: ref_call[key] for key in task.schema.kernel_call_keys if key in ref_call}
        for out_name in task.contract.allocated_outputs:
            call[out_name] = torch.empty(task.contract.storage_shape_of(out_name, request.point),
                                         dtype=semantics.torch_dtypes(request.point.dtypes[out_name])[0],
                                         device=task.device)
        got = kernel.run(**call)
        torch.cuda.synchronize()
    out = call.get(name)
    if out is None:
        out = got[name] if isinstance(got, dict) else (got[0] if isinstance(got, (tuple, list)) else got)
    r, o = ref.float(), out.float()
    if not torch.isfinite(o).all():
        return float("nan")
    noise = (o - r).pow(2).sum().item()
    return math.inf if noise == 0 else 10 * math.log10(r.pow(2).sum().item() / noise)


def run():
    points, rows = [], []
    plan = [(K256, [512, 4096], ["balanced", "heavy", "onehot"]),
            (K513, [160], ["balanced", "onehot"])]
    for path, tokens, routings in plan:
        task = kb.Task(kb.schema_text(path, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(path)
        for case in task.cases:
            n_tok = int(kb._case_axes(case)["n_tokens"])
            for routing in routings:
                snr = _snr(task, kernel, case, routing)
                call = task.kernel_call(case)
                _route(call["topk_ids"], routing)
                n_exp = call["w1"].shape[0]
                arms = {"A": lambda: kernel.run(**call), "B": lambda: kernel.run(**call)}
                t = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
                place = {"op": "fused_moe", "n_experts": n_exp, "topk": call["topk_ids"].shape[1],
                         "n_tokens": n_tok, "routing": routing}
                points.append(kb.value(dict(place, what="snr"), [snr], what="SNR dB vs aiter baseline, same ids",
                                       unit="dB", line=31, case=case))
                points.append(kb.point(place, t["A"], t["B"], labels=("delivered fused_moe", "same kernel again"),
                                       control=True, line=31))
                points.append(kb.value(dict(place, what="time"), t["A"], what="delivered fused_moe time, identical code",
                                       line=31, case=case))
                ratios = [a / b for a, b in zip(t["A"], t["B"])]
                rows.append(f"E={n_exp} T={n_tok} {routing}: snr={snr:.1f}dB t={statistics.median(t['A']):.2f}us "
                            f"A/A median={statistics.median(ratios):.4f} spread={min(ratios):.4f}-{max(ratios):.4f}")
                print(rows[-1], flush=True)
    return {"points": points, "finding": "; ".join(rows)}
