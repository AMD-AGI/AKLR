"""gemm/schedule_and_locality.md §2, line 87 (E5, E39):

"All tiles read a shared slice: the winning order depends on the kernel. (E5) On a grouped fp8 wgrad (TN), 8-XCD
clustering did not beat the hardware round-robin with a narrow group-major band (GROUP_M = 2); (E39) on a bf16 grouped
GEMM in Triton with the same access, clustering was up to 2.4% faster at equal GROUP_M, the best of each order within
1%. Sweep both orders and the band width."

E5's fp8 wgrad is not here. Measured on a minimal bf16 Triton grouped wgrad of E39's access (wgrad/kernel.py, copied
from order moe__grouped_scheduling__02_2: dW[g] = grad[g]^T x[g], both token-major, one workgroup a 128x128 output
tile, the group's whole contraction in its loop): identity order (hardware round-robin) against 8 contiguous XCD
slices of the launch, each at GROUP_M 1, 2, 4, 8. Places: groups G, tokens a group T (the contraction), N = K.
The timing task only holds the ruler; the arms run on the check's own tensors, all on the same ones.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [87]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GMS = (1, 2, 4, 8)
PLACES = [(8, 1024, 2048), (8, 4096, 2048), (4, 4096, 1536)]


def lab(order, gm):
    return (f"round-robin (identity order), GROUP_M {gm}" if order == 0
            else f"8 contiguous XCD slices of the launch, GROUP_M {gm}")


def run():
    import torch
    kernel = kb.load_dir(HERE / "wgrad")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes, every = [], [], {}
    for index, (groups, tokens, n) in enumerate(PLACES):
        with kb.card():
            offs = torch.arange(groups + 1, device="cuda", dtype=torch.int32) * tokens
            gen = torch.Generator(device="cuda").manual_seed(index)
            grad = torch.randn(groups * tokens, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            x = torch.randn(groups * tokens, n, device="cuda", dtype=torch.bfloat16, generator=gen)
            dw = torch.empty(groups, n, n, device="cuda", dtype=torch.bfloat16)
            ref = None
            for order in (0, 1):
                for gm in GMS:
                    dw.zero_()
                    kernel.run(grad, x, offs, dw, order, gm)
                    torch.cuda.synchronize()
                    if ref is None:
                        g = 0
                        want = grad[:tokens].float().T @ x[:tokens].float()
                        err = ((dw[g].float() - want).norm() / want.norm()).item()
                        assert err < 1e-2, err
                        notes.append(f"G={groups} T={tokens} N=K={n}: relative error of group 0 {err:.2e}")
                        ref = dw.clone()
                    else:
                        assert torch.equal(dw, ref), (groups, tokens, n, order, gm)  # same sums, any order
        key = f"G{groups} T{tokens} N{n}"
        for o in (0, 1):
            for gm in GMS:
                every[f"{key} | {lab(o, gm)}"] = (lambda g=grad, xx=x, of=offs, d=dw, o=o, gm=gm:
                                                  kernel.run(g, xx, of, d, o, gm))
        if index == 0:
            every[f"{key} | {lab(0, 2)} again"] = every[f"{key} | {lab(0, 2)}"]
    # one timing call: every round reads every arm of every place, each place on its own tensors
    readings = kb.time_arms(task, every, rounds=16)
    for index, (groups, tokens, n) in enumerate(PLACES):
        key = f"G{groups} T{tokens} N{n}"
        t = {label.split(" | ", 1)[1]: v for label, v in readings.items() if label.startswith(key + " | ")}
        tiles = (n // 128) ** 2
        place = {"op": "grouped_wgrad", "groups": groups, "tokens_per_group": tokens, "n": n, "k": n,
                 "tiles_per_group": tiles, "rounds_of_256": round(groups * tiles / 256, 2), "dtype": "bf16",
                 "kernel": "triton wgrad 128x128"}
        for gm in GMS:
            points.append(kb.point(place, t[lab(0, gm)], t[lab(1, gm)], labels=(lab(0, gm), lab(1, gm)), line=87))
        best = {o: min(GMS, key=lambda gm: sorted(t[lab(o, gm)])[len(t[lab(o, gm)]) // 2]) for o in (0, 1)}
        notes.append(f"G={groups} T={tokens} N={n}: best GROUP_M round-robin {best[0]}, clustered {best[1]} "
                     "(by median, this run)")
        for gm in (1, 4, 8):
            for o in (0, 1):
                points.append(kb.point(place, t[lab(o, 2)], t[lab(o, gm)], labels=(lab(o, 2), lab(o, gm)), line=87))
        if index == 0:
            a = lab(0, 2)
            points.append(kb.point(place, t[a], t[a + " again"], labels=(a, a + " again"), control=True, line=87))
    return {"points": points, "notes": notes,
            "finding": "round-robin against 8 contiguous XCD slices at GROUP_M 1-8 on a bf16 grouped wgrad (see points)"}
