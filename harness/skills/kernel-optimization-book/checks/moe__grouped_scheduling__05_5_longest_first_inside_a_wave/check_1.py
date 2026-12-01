"""moe/grouped_scheduling.md §5 "Longest-first inside a wave", lines 199 and 201 (evidence E23):

199: "Pick one of the two walk directions from two half-sums of the offsets: reverse the group-major stream when
the second half of the groups holds more tokens (MX4:1866-1876)."
201: "(field, E23) MXFP4 wgrad: the direction choice gained 1.65% and 2.3% on the two cells of a 10x skew, others
bit-identical. An unconditional reverse gained 3.4-6.0% there but was 7% and 19.8% slower on the configs whose
histogram already descended, where group-major was already longest-first."

Turbo's MXFP4 grouped wgrad is not on this machine (nor any variable-K grouped GEMM with an order knob). The
relation (walk direction of a group-major variable-K wgrad against the token histogram) is measured on a minimal
bf16 Triton kernel of the same structure (wgrad/kernel.py: one workgroup an output tile, the group's whole
contraction in its loop, group-major order, GROUP_M 2). Arms: group-major; unconditional reverse; direction chosen
on the device from two half-sums of the offsets; full descending rank (host permutation, the ideal list order).
Axes: histogram shape (balanced, ascending / descending 10x linear, descending / ascending geometric 1.3^-g
(~3400x), 10x shuffled), dispatch rounds (output tiles per group x groups / 256 CUs: 18 at N = K = 1536, 2 at
N = K = 512). G = 32 groups, 4096 tokens a group on average (E23's regime). The timing task is only the ruler's
holder (graph timer with the cache flushed); all arms are called on the check's own tensors, the same ones.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__05_5_longest_first_inside_a_wave",
        "page": "moe/grouped_scheduling.md", "statements": [199, 201]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
GM, REV, CHOICE, RANK = "group-major walk", "unconditional reverse walk", \
    "walk direction from two half-sums", "full descending rank of groups"
ARMS = {GM: 0, REV: 1, CHOICE: 2, RANK: 3}
G, MEAN = 32, 4096
# (histogram, N = K)
PLACES = [("balanced", 1536), ("ascending 10x linear", 1536), ("descending 10x linear", 1536),
          ("descending geometric 1.3", 1536), ("ascending geometric 1.3", 1536), ("shuffled 10x linear", 1536),
          ("ascending 10x linear", 512), ("descending 10x linear", 512)]


def sizes(hist):
    import random
    if hist == "balanced":
        w = [1.0] * G
    elif "10x" in hist:
        w = [1 + 9 * i / (G - 1) for i in range(G)]
    else:
        w = [1.3 ** i for i in range(G)]
    if hist.startswith("descending"):
        w = w[::-1]
    if hist.startswith("shuffled"):
        random.Random(5).shuffle(w)
    return [max(64, int(G * MEAN * x / sum(w)) // 64 * 64) for x in w]


def run():
    import torch
    kernel = kb.load_dir(HERE / "wgrad")
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 8}]))
    points, notes = [], []
    for index, (hist, n) in enumerate(PLACES):
        rows = sizes(hist)
        with kb.card():
            offs = torch.tensor([0] + list(torch.tensor(rows).cumsum(0)), device="cuda", dtype=torch.int32)
            perm = torch.tensor(sorted(range(G), key=lambda g: -rows[g]), device="cuda", dtype=torch.int32)
            gen = torch.Generator(device="cuda").manual_seed(index)
            total = int(offs[-1])
            grad = torch.randn(total, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            x = torch.randn(total, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            dw = torch.empty(G, n, n, device="cuda", dtype=torch.bfloat16)
            for name, d in ARMS.items():
                dw.zero_()
                kernel.run(grad, x, offs, perm, dw, d)
                torch.cuda.synchronize()
                worst = 0.0
                for g in range(G):
                    a, b = int(offs[g]), int(offs[g + 1])
                    ref = grad[a:b].float().T @ x[a:b].float()
                    worst = max(worst, ((dw[g].float() - ref).norm() / ref.norm()).item())
                assert worst < 1e-2, (name, worst)
                notes.append(f"{hist} N=K={n} {name}: worst relative error {worst:.2e}")
        arms = {name: (lambda d=d: kernel.run(grad, x, offs, perm, dw, d)) for name, d in ARMS.items()}
        control = index == 0
        if control:
            arms[GM + " again"] = arms[GM]
        t = kb.time_arms(task, arms, rounds=16)
        tiles = (n // 128) ** 2
        half2 = sum(rows[G // 2:]) > sum(rows[:G // 2])
        place = {"op": "grouped_wgrad_variable_k", "histogram": hist, "groups": G, "mean_tokens_per_group": MEAN,
                 "max_over_min_tokens": round(max(rows) / min(rows), 1), "n": n, "k": n, "tiles_per_group": tiles,
                 "rounds_of_256": round(G * tiles / 256, 2), "dtype": "bf16",
                 "second_half_heavier": half2}
        # 199/201: the direction choice against group-major (claimed faster where the 2nd half is heavier, else same)
        points.append(kb.point(place, t[CHOICE], t[GM], labels=(CHOICE, GM),
                               claim="a" if half2 else "tie", line=199))
        # 201: unconditional reverse against group-major: faster on ascending, slower on descending
        claim = "a" if half2 else ("b" if hist.startswith("descending") else "tie")
        points.append(kb.point(place, t[REV], t[GM], labels=(REV, GM), claim=claim, line=201))
        # how far the half-sum rule is from the full rank (not claimed by the page)
        points.append(kb.point(place, t[RANK], t[CHOICE], labels=(RANK, CHOICE), claim="tie", line=199))
        if control:
            points.append(kb.point(place, t[GM], t[GM + " again"], labels=(GM, GM + " again"), control=True,
                                   line=201))
        del grad, x, dw
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "walk direction of a group-major variable-K wgrad against the token histogram (see points)"}
