"""moe/grouped_variable_k.md §5 "Dispatch order: variable-K tiles are not equivalent".
line 104: "Never slice the tile list contiguously across XCDs. That hands whole groups to one XCD."
line 106: "Keep the hardware round-robin (bid % 8, num_xcd = 1) ... (field, E6) On a tensorwise wgrad at G=32,
  num_xcd=2 was 6.94% faster on a balanced load and 22.07% slower under skew; num_xcd=8 +3.72% and -42.84%."
line 112: "Group-major order is longest-first only if the token histogram decreases with the group index."
line 117: "Do not copy NT dispatch parameters or defaults to the variable-K path" (the NT forward default it
  warns about is 8 contiguous XCD slices, grouped_scheduling.md §1 E1: that is the num_xcd = 8 arm here).

Turbo's fp8 tensorwise grouped wgrad (E6's kernel) is not on this machine, nor is any delivered variable-K grouped
GEMM. The relations are measured on a minimal bf16 Triton variable-K wgrad (wgrad/kernel.py: one 128x128 output
tile per workgroup, the group's whole contraction in its loop) with a Turbo-style num_xcd remap knob and a reverse
group walk. The timing task is only the ruler's holder (AKLR's graph timer, cache flushed); every arm is called on
the check's own tensors, all arms on the same ones.
Axes: groups G, tokens per group (contraction), output tiles per group (N x K / 128^2) and with it dispatch rounds
of 256 CUs, and the token histogram (balanced, geometric 1.3 decreasing / increasing with the group index).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__05_5_dispatch_order_variable_k_tiles_are_no",
        "page": "moe/grouped_variable_k.md", "statements": [104, 106, 112, 117]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
RR = "hardware round-robin (num_xcd 1), GROUP_M 2"
ARMS = {RR: (1, 0),
        "num_xcd 2 (two contiguous halves, round-robin over 4 XCDs each), GROUP_M 2": (2, 0),
        "num_xcd 4 (four contiguous quarters), GROUP_M 2": (4, 0),
        "num_xcd 8 (eight contiguous slices of the tile list), GROUP_M 2": (8, 0),
        "hardware round-robin, reverse group walk, GROUP_M 2": (1, 1)}
# (groups, tokens per group or histogram over groups*4096 tokens, N, K, original)
PLACES = [(32, 4096, 2816, 5760, True), (32, "geo1.3 desc", 2816, 5760, True),
          (32, 4096, 1536, 1536, False), (32, "geo1.3 desc", 1536, 1536, False),
          (32, "geo1.3 asc", 1536, 1536, False), (4, 4096, 1536, 1536, False), (32, 512, 1536, 1536, False)]


def sizes(groups, tokens):
    if isinstance(tokens, int):
        return [tokens] * groups
    w = [1.3 ** -i for i in range(groups)]
    out = [max(64, int(groups * 4096 * x / sum(w)) // 64 * 64) for x in w]
    return out[::-1] if tokens.endswith("asc") else out


def run():
    import torch
    kernel = kb.load_dir(HERE / "wgrad")
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 8}]))
    points, notes = [], []
    for index, (groups, tokens, n, k, original) in enumerate(PLACES):
        with kb.card():
            rows = sizes(groups, tokens)
            offs = torch.tensor([0] + list(torch.tensor(rows).cumsum(0)), device="cuda", dtype=torch.int32)
            gen = torch.Generator(device="cuda").manual_seed(index)
            total = int(offs[-1])
            grad = torch.randn(total, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            x = torch.randn(total, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            dw = torch.empty(groups, n, k, device="cuda", dtype=torch.bfloat16)
            ref = [grad[int(offs[g]):int(offs[g + 1])].float().T @ x[int(offs[g]):int(offs[g + 1])].float()
                   for g in range(groups)]
            first = None
            for name, (nx, rev) in ARMS.items():
                dw.zero_()
                kernel.run(grad, x, offs, dw, nx, 2, rev)
                torch.cuda.synchronize()
                worst = max(((dw[g].float() - ref[g]).norm() / ref[g].norm()).item() for g in range(groups))
                assert worst < 1e-2, (name, worst)
                if first is None:
                    first = dw.clone()
                else:
                    assert torch.equal(first, dw), name   # every order writes the same bits
                notes.append(f"G={groups} T={tokens} N={n} K={k} {name}: worst relative error {worst:.2e}")
            del ref, first
        arms = {name: (lambda nx=nx, rev=rev: kernel.run(grad, x, offs, dw, nx, 2, rev))
                for name, (nx, rev) in ARMS.items()}
        control = index == 0
        if control:
            arms[RR + " again"] = arms[RR]
        t = kb.time_arms(task, arms, rounds=16)
        tiles = (n // 128) * (k // 128)
        hist = "balanced" if isinstance(tokens, int) else tokens
        place = {"op": "grouped_wgrad_variable_k", "groups": groups, "histogram": hist,
                 "mean_tokens_per_group": total // groups, "max_over_min_tokens": round(max(rows) / min(rows), 1),
                 "n": n, "k": k, "tiles_per_group": tiles, "rounds_of_256": round(groups * tiles / 256, 2),
                 "dtype": "bf16"}
        for label, (nx, rev) in ARMS.items():
            if label == RR or rev:
                continue
            if original and hist == "balanced" and nx in (2, 8):
                claim = "b"          # E6: num_xcd 2 / 8 faster on the balanced load
            else:
                claim = "a"          # the page's rule: keep num_xcd 1
            line = 104 if nx == 8 else 106
            points.append(kb.point(place, t[RR], t[label], labels=(RR, label), claim=claim,
                                   original=original, line=line))
        rev = "hardware round-robin, reverse group walk, GROUP_M 2"
        claim = {"balanced": "tie", "geo1.3 desc": "a", "geo1.3 asc": "b"}[hist]
        points.append(kb.point(place, t[RR], t[rev], labels=("group-major walk (" + RR + ")", rev),
                               claim=claim, line=112))
        if control:
            points.append(kb.point(place, t[RR], t[RR + " again"], labels=(RR, RR + " again"), control=True,
                                   line=106))
        del grad, x, dw
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "num_xcd 1/2/4/8 remaps and the walk direction on a bf16 variable-K grouped wgrad, "
                       "balanced and geometric-skew histograms (see points)"}
