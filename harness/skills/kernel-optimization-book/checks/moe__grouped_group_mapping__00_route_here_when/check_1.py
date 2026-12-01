"""moe/grouped_group_mapping.md, "Route here when" (no evidence cited, both unmarked):

  l.47 "A grouped kernel issues the same MFMAs as a reference but runs slower, worst on narrow-N or high-G shapes."
  l.48 "A grouped kernel faults or returns garbage only when a group is empty, or only at large G."

Both are symptoms that route a reader to this page; neither states a relation a measurement decides. What this
check does measure is the premise an author would lean on at l.48: does a delivered grouped (fused MoE, sorted-token)
kernel stay correct when most groups are empty, when one group holds every token (the empty groups before it, after
it, or around it), and at large G (E = 256, 513, 896)? Each place is the delivered kernel's output against aiter's
baseline on the same inputs, as SNR in dB, with AKLR's timing inputs re-routed in place (topk_ids rewritten before
both calls). Plus the ruler control: the delivered kernel against itself at one place.
"""
import math
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__00_route_here_when", "page": "moe/grouped_group_mapping.md",
        "statements": [47, 48]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
K256 = IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts256_topk1_inter_dim512/0406d4dde7c767c3.json"
K513 = IMPLS + "fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"
K896 = IMPLS + "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/cd34c815d08c302d.json"


def _snr(task, kernel, case, routing):
    """SNR (dB) of the kernel's output against the baseline's, both on the case's inputs with topk_ids rewritten."""
    import torch
    from aklr.core.contract import semantics

    with kb.card():
        ref_call = task.api_call(case)
        ids = ref_call["topk_ids"]
        T, k = ids.shape
        n_exp = ref_call["w1"].shape[0]
        if routing == "first":
            new = torch.arange(k, device=ids.device).repeat(T, 1)
        elif routing == "last":
            new = torch.arange(n_exp - k, n_exp, device=ids.device).repeat(T, 1)
        elif routing == "middle":
            new = torch.arange(n_exp // 2, n_exp // 2 + k, device=ids.device).repeat(T, 1)
        else:
            new = ids
        ids.copy_(new.to(ids.dtype))
        live = int(torch.unique(ids).numel())
        ref = task.contract.baseline.baseline(**ref_call)
        name = task.output_names()[0]
        ref = ref[name] if hasattr(ref, "keys") else (ref[0] if isinstance(ref, (tuple, list)) else ref)
        request = task.requests[case]
        call = {key: ref_call[key] for key in task.schema.kernel_call_keys if key in ref_call}
        for name in task.contract.allocated_outputs:
            call[name] = torch.empty(task.contract.storage_shape_of(name, request.point),
                                     dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device=task.device)
        got = kernel.run(**call)
        torch.cuda.synchronize()
    out = call.get(name)
    if out is None:
        out = got[name] if isinstance(got, dict) else (got[0] if isinstance(got, (tuple, list)) else got)
    r, o = ref.float(), out.float()
    if not torch.isfinite(o).all():
        return float("nan"), live, n_exp
    noise = (o - r).pow(2).sum().item()
    sig = r.pow(2).sum().item()
    return (math.inf if noise == 0 else 10 * math.log10(sig / noise)), live, n_exp


def run():
    points = []
    plan = [
        (K256, None, [8, 4096], ["random", "first", "middle", "last"]),
        (K513, None, [4, 160], ["random", "first", "last"]),
        (K896, "own", [9397], ["random", "first", "last"]),
    ]
    rows = []
    for path, mode, tokens, routings in plan:
        if mode == "own":
            task = kb.Task.of_file(path)
        else:
            task = kb.Task(kb.schema_text(path, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(path)
        for case in task.cases:
            n_tok = int(kb._case_axes(case)["n_tokens"])
            if n_tok not in tokens:
                continue
            for routing in routings:
                snr, live, n_exp = _snr(task, kernel, case, routing)
                place = {"op": "fused_moe", "n_experts": n_exp, "n_tokens": n_tok, "routing": routing,
                         "empty_groups": n_exp - live}
                pt = kb.value(place, [snr], what="SNR dB of delivered kernel vs aiter baseline", unit="dB",
                              line=48, case=case)
                points.append(pt)
                rows.append(f"E={n_exp} T={n_tok} {routing}: empty={n_exp - live} snr={snr:.1f}")
                print(rows[-1], flush=True)
    # ruler control: the delivered kernel against itself
    task = kb.Task(kb.schema_text(K256, workloads=[{"n_tokens": 8}]))
    kernel = kb.load_impl(K256)
    case = task.cases[0]
    t = kb.time_kernels(task, case, {"delivered A": kernel.run, "delivered B": kernel.run})
    points.append(kb.point({"op": "fused_moe", "n_experts": 256, "n_tokens": 8}, t["delivered A"], t["delivered B"],
                           labels=("delivered fused_moe", "same kernel again"), control=True, line=48))
    return {"points": points,
            "finding": "Delivered sorted-token fused_moe kernels at E=256/513/896 with 1-99% of experts empty and "
                       "all tokens on the first/middle/last experts: " + "; ".join(rows)}
