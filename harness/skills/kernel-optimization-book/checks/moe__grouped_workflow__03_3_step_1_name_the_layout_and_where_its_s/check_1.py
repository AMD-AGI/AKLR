"""moe/grouped_workflow.md §3 "Step 1 — name the layout and where its skew lives".

Line 94 (E10): "In the tile count (NT/NN), the penalty measured came from contiguous XCD slices, which stack the
small groups' tiles on one XCD ... on a Triton bf16 NT kernel the hardware round-robin and short bands kept it
under 1% as well" (E10: bf16 M-split grouped NT, G=32, M=131072, N=3072, K=4096, 32:1 skew: contiguous eighth
per XCD +1.7%/+2.6%; round-robin, 2- or 32-tile bands -1.4%..+0.9%).
Line 101 (unmarked): "Equal (NT/NN): once every dispatch round is full, the order of the groups does not change
the time".

Turbo's kernel is not on this machine; the arms are one minimal Triton grouped NT GEMM (grouped_nt.py, 256x256x64
tiles, one tile per workgroup) that differs only in the program-id -> tile map. Penalty = skewed / balanced, paired
by round. Skew: 32 log-uniform group sizes rounded to the 256-row tile (equal tile count to balanced), largest:smallest = 32, small groups first (ascending)."""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kbcheck as kb
from grouped_nt import Grouped, skew_sizes, reference

META = {"order": "moe__grouped_workflow__03_3_step_1_name_the_layout_and_where_its_s",
        "page": "moe/grouped_workflow.md", "statements": [94, 101]}

CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n2624_k6144/0e3be159d29b3f28.json"
PLACES = [  # (G, M, N, K)
    (32, 131072, 3072, 4096),   # E10, ~6200 tiles = 24 rounds of 256 CUs, B per group 24 MiB > L2
    (32, 16384, 3072, 4096),    # ~800 tiles: 3 rounds
    (8, 131072, 3072, 4096),    # few groups
    (32, 65536, 512, 2048),     # B per group 2 MiB < 4 MiB L2, ~512 tiles
]
MAPS = {"hardware round-robin": (0, 1), "contiguous eighth per XCD": (1, 1),
        "2-tile bands": (2, 2), "32-tile bands": (2, 32)}


def run():
    task = kb.Task(kb.schema_text(CLOCK, workloads=[{"m": 16}]))  # only its clock is used
    points = []
    for G, M, N, K in PLACES:
        torch.manual_seed(0)
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16)
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        dists = {"balanced": Grouped(skew_sizes(M, G, 1), N, K),
                 "skew": Grouped(skew_sizes(M, G, 32, align=256), N, K),
                 "skew_desc": Grouped(skew_sizes(M, G, 32, align=256, descending=True), N, K)}
        for dname, gr in dists.items():   # every arm's output against fp32 torch
            ref = reference(a, b, gr.sizes)
            for mname, (mode, band) in MAPS.items():
                if dname == "skew_desc" and mode != 0:
                    continue
                c.zero_(); gr(a, b, c, mode, band); torch.cuda.synchronize()
                err = (c.float() - ref).abs().max().item() / ref.abs().max().item()
                assert err < 1e-2, (G, M, N, K, dname, mname, err)
            del ref
        arms = {}
        for mname, (mode, band) in MAPS.items():
            for dname in ("balanced", "skew"):
                arms[f"{mname}|{dname}"] = (lambda gr=dists[dname], m=mode, bd=band: gr(a, b, c, m, bd))
        arms["hardware round-robin|skew_desc"] = lambda: dists["skew_desc"](a, b, c, 0, 1)
        arms["control"] = lambda: dists["skew"](a, b, c, 0, 1)
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "grouped_gemm_nt_bf16", "G": G, "M": M, "N": N, "K": K,
                 "tiles": dists["balanced"].T, "skew": "32:1 log-uniform, sizes 256-aligned"}
        orig = (G, M, N, K) == PLACES[0]
        for mname in MAPS:
            points.append(kb.point(dict(place, mapping=mname), t[f"{mname}|balanced"], t[f"{mname}|skew"],
                                   labels=(f"{mname}, balanced", f"{mname}, 32:1 skew ascending"),
                                   claim="a" if mname.startswith("contiguous") else "tie",
                                   original=orig, line=94))
        points.append(kb.point(place, t["hardware round-robin|skew"], t["contiguous eighth per XCD|skew"],
                               labels=("hardware round-robin, skewed", "contiguous eighth per XCD, skewed"),
                               claim="a", original=orig, line=94))
        points.append(kb.point(place, t["hardware round-robin|skew"], t["hardware round-robin|skew_desc"],
                               labels=("groups small-first", "groups large-first"),
                               claim="tie", original=False, line=101))
        points.append(kb.point(place, t["hardware round-robin|skew"], t["control"],
                               labels=("round-robin skewed", "round-robin skewed (again)"),
                               control=True, line=94))
        del a, b, c, dists
        torch.cuda.empty_cache()
    return {"points": points,
            "finding": "skew penalty per program-id->XCD map on a Triton bf16 grouped NT GEMM, and group order"}
