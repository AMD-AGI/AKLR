"""moe/grouped_sorted_tokens.md §7 "The small kernels around the GEMMs".

line 264: "Price sorting and quantization kernels by launching them again ... One sorting phase cost 2.3-2.4 us per
extra launch under graph replay ... Removing a whole kernel pays most ... a graph node cost ~4 us" (E15, E16, E17,
E20, E32).
line 276: "Or fold the per-token kernels into the sort launch ... removed two nodes: 6.9-8.0 us per call at 8-32
tokens" (E24) -- read here as the price of two extra small nodes in the call.

The fork kernels of the evidence are not on this machine. The relation is measured on a delivered a4w4 FlyDSL fused
MoE (GLM-like: model dim 6144, 257 experts, top-9, inter 256, the E15 family) and on a 513-expert top-11 one:
arm "delivered" is the kernel's call; arm "+1 sort launch" is the same call followed by one more launch of aiter's
moe_sorting on the same topk ids (the sorting phase launched again, as E15 priced it); arm "+1 empty node" is the
call followed by one near-empty kernel (a 1-element add); aiter's moe_sorting on this stack is the multi-phase sort: 2 kernels at 1-128 tokens (more at 1024+, counted here with
torch.profiler outside the readings), so its arm is "2 more sort-phase nodes" -- the two nodes of E24 -- and the
price of one phase node is its difference over the counted kernels. Prices are paired per-round differences.
"""
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__07_7_the_small_kernels_around_the_gemms",
        "page": "moe/grouped_sorted_tokens.md", "statements": [264, 276]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
GLM = ROOT + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json"
E513 = ROOT + "fused_moe_shuffled_16x16_model_dim4096_n_experts513_topk11_inter_dim512/657d1f53cca5f5d9.json"
PLACES = [  # (template, experts, topk, model_dim, inter, tokens)
    (GLM, 257, 9, 6144, 256, 64),     # the place of E15 (64 and 128 tokens)
    (GLM, 257, 9, 6144, 256, 128),
    (GLM, 257, 9, 6144, 256, 8),      # E24's range, 8-32 tokens
    (GLM, 257, 9, 6144, 256, 1),
    (GLM, 257, 9, 6144, 256, 1024),   # call long enough that a node is under 1%
    (GLM, 257, 9, 6144, 256, 4096),
    (E513, 513, 11, 4096, 512, 64),   # more experts: a larger sort
]


def run():
    import torch
    from aiter.fused_moe import moe_sorting

    points, findings = [], []
    kernels = {}
    for template, experts, topk, dim, inter, tokens in PLACES:
        if template not in kernels:
            kernels[template] = kb.load_impl(template)
        kernel = kernels[template]
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": tokens}]))
        case = task.cases[0]
        acc = kb.accuracy(task, kernel.run, case)
        print(case, experts, acc, flush=True)
        call = task.kernel_call(case)
        tiny = torch.zeros(1, device="cuda")

        def sort():
            moe_sorting(call["topk_ids"], call["topk_weights"], experts, dim, torch.bfloat16)

        def empty():
            tiny.add_(1.0)

        arms = {
            "delivered": lambda: kernel.run(**call),
            "delivered again": lambda: kernel.run(**call),
            "+1 sort launch": lambda: (kernel.run(**call), sort()),
            "+1 empty node": lambda: (kernel.run(**call), empty()),
        }
        sort(); torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            sort(); torch.cuda.synchronize()
        nsort = sum(1 for e in prof.events() if e.device_type.name == "CUDA")  # a count, not a time
        t = kb.time_arms(task, arms)
        place = {"op": "fused_moe", "n_tokens": tokens, "n_experts": experts, "topk": topk,
                 "model_dim": dim, "inter_dim": inter, "quant": "a4w4 per_1x32"}
        original = experts == 257 and tokens in (64, 128)
        if tokens == 64 and experts == 257:
            points.append(kb.point(place, t["delivered"], t["delivered again"],
                                   labels=("delivered", "delivered again"), control=True, line=264))
        diff = lambda arm: [b - a for a, b in zip(t["delivered"], t[arm])]
        points.append(kb.point(place, t["delivered"], t["+1 sort launch"],
                               labels=("delivered fused MoE", f"same + aiter moe_sorting again ({nsort} sort-phase kernels)"),
                               claim="a", original=original, line=264))
        points.append(kb.value(place, [d / nsort for d in diff("+1 sort launch")],
                               what="price of one sort-phase kernel launched again in the graph",
                               claimed=2.35, tolerance_pct=25.0, original=original, line=264, kernels=nsort))
        points.append(kb.value(place, diff("+1 empty node"), what="price of one more near-empty kernel node",
                               claimed=4.0, tolerance_pct=25.0, original=False, line=264))
        if nsort == 2:
            points.append(kb.value(place, diff("+1 sort launch"), what="price of two more small nodes (2 sort phases)",
                                   claimed=7.45, tolerance_pct=10.0, original=False, line=276))
        med = {k: statistics.median(v) for k, v in t.items()}
        findings.append(f"t={tokens} E={experts}: call {med['delivered']:.1f} us, +sort "
                        f"{statistics.median(diff('+1 sort launch')):.2f}, +empty "
                        f"{statistics.median(diff('+1 empty node')):.2f} ({nsort} sort kernels)")
        print(findings[-1], flush=True)
    return {"points": points, "finding": "; ".join(findings)}
