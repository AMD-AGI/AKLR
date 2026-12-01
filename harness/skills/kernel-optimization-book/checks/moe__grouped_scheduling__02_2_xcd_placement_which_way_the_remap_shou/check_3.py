"""moe/grouped_scheduling.md line 96 (evidence E6, E7, E8; E8 is also cited at line 106):
"Variable-K wgrad reads a shared slice. Both operands are token-major slices of the group, shared by all of its
output tiles, so XCD clustering fragments the sharing. (E6, E7) fp8 wgrad: identity order with GROUP_M = 2 beat
XCD-affine rectangles and wide bands by 0.8-1.0%; GROUP_M = 1 lost 5.1% (co-resident workgroups no longer share
rows). (E8) A contiguous remap applied inside each group, keeping the group order, still lost 0.6% overall and 2-3
points on two configs: round-robin keeps all eight XCDs on the same band. That measurement (G = 32, 144 tiles per
group, ~18 rounds) is at the depth where Turbo's tuner leads with the affine rectangle; race both on the deployed shape."

Turbo's fp8 grouped wgrad is not on this machine (nor is any variable-K grouped GEMM with an order knob: aiter's
Triton moe_wgrad splits the contraction into 64-token chunks with atomics). The relation is measured on a minimal
bf16 Triton kernel of the same structure (wgrad/kernel.py: one workgroup an output tile, the group's whole
contraction in its loop). Arms: identity order with GROUP_M 2 and 1; 8 contiguous XCD slices of the whole launch
(GROUP_M 2); a contiguous remap inside each group, group order kept (GROUP_M 2).
Places: G (groups), T (tokens a group: the contraction), N = K (output tiles a group with 128 x 128 tiles), skew.
The timing task is only the ruler's holder (AKLR's graph timer with the cache flushed); the arms are called on the
check's own tensors, all on the same ones.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou",
        "page": "moe/grouped_scheduling.md", "statements": [96]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
ARMS = {"identity order, GROUP_M 2": (0, 2), "identity order, GROUP_M 1": (0, 1),
        "8 contiguous XCD slices of the launch, GROUP_M 2": (1, 2),
        "contiguous remap inside each group, GROUP_M 2": (2, 2)}
# (groups, tokens a group or 'geo1.3' over 131072 tokens, N = K)
PLACES = [(32, 4096, 1536), (32, 512, 1536), (4, 4096, 1536), (32, 1024, 4096), (32, "geo1.3", 1536)]


def sizes(groups, tokens):
    if tokens != "geo1.3":
        return [tokens] * groups
    w = [1.3 ** -i for i in range(groups)]
    out = [max(64, int(131072 * x / sum(w)) // 64 * 64) for x in w]
    return out


def run():
    import torch
    kernel = kb.load_dir(HERE / "wgrad")
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 8}]))
    points, notes = [], []
    for index, (groups, tokens, n) in enumerate(PLACES):
        with kb.card():
            rows = sizes(groups, tokens)
            offs = torch.tensor([0] + list(torch.tensor(rows).cumsum(0)), device="cuda", dtype=torch.int32)
            gen = torch.Generator(device="cuda").manual_seed(index)
            total = int(offs[-1])
            grad = torch.randn(total, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            x = torch.randn(total, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            dw = torch.empty(groups, n, n, device="cuda", dtype=torch.bfloat16)
            for name, (order, gm) in ARMS.items():
                dw.zero_()
                kernel.run(grad, x, offs, dw, order, gm)
                torch.cuda.synchronize()
                worst = 0.0
                for g in range(groups):
                    a, b = int(offs[g]), int(offs[g + 1])
                    ref = grad[a:b].float().T @ x[a:b].float()
                    worst = max(worst, ((dw[g].float() - ref).norm() / ref.norm()).item())
                assert worst < 1e-2, (name, worst)
                notes.append(f"G={groups} T={tokens} N=K={n} {name}: worst relative error {worst:.2e}")
        arms = {name: (lambda o=o, gm=gm: kernel.run(grad, x, offs, dw, o, gm)) for name, (o, gm) in ARMS.items()}
        control = index == 0
        if control:
            arms["identity order, GROUP_M 2 again"] = arms["identity order, GROUP_M 2"]
        t = kb.time_arms(task, arms, rounds=16)
        tiles = (n // 128) ** 2
        place = {"op": "grouped_wgrad_variable_k", "groups": groups, "tokens_per_group": tokens, "n": n, "k": n,
                 "tiles_per_group": tiles, "rounds_of_256": round(groups * tiles / 256, 2), "dtype": "bf16",
                 "max_tokens": max(rows)}
        a = "identity order, GROUP_M 2"
        for b in ("8 contiguous XCD slices of the launch, GROUP_M 2", "identity order, GROUP_M 1",
                  "contiguous remap inside each group, GROUP_M 2"):
            points.append(kb.point(place, t[a], t[b], labels=(a, b), claim="a", line=96))
        if control:
            points.append(kb.point(place, t[a], t[a + " again"], labels=(a, a + " again"), control=True, line=96))
    return {"points": points, "notes": notes,
            "finding": "identity order with GROUP_M 2 against XCD slices, GROUP_M 1 and an in-group contiguous remap "
                       "on a variable-K grouped wgrad (see points)"}
