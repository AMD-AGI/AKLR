"""moe/grouped_workflow.md, section 1, line 47 (E9):
"The M-split grid is an upper bound. ... `(ceil(M_total / BM) + G) · n_blocks` workgroups cover any distribution
... The fp8 grid exits the surplus on the device; the bf16 grouped NT runs it as zero-row tiles through the whole K
loop, each about half a live tile's time (field, E9)."

E9's kernel (Turbo bf16 `kernel_grouped_nt`) is not on this machine. The delivered AKLR fused_moe kernel here
(FlyDSL, a4w4, model_dim 6144, 33 experts, topk 9, inter_dim 2048) launches exactly that upper-bound grid,
max_tiles = ceil(R/BM) + E (R = tokens*topk routes), and exits the surplus on the device (`if tile < total`). The
check measures what that upper bound costs against the exact grid: arm 'exact grid' is the same kernel with
max_tiles = sum_e ceil(count_e/BM), counted on the host from the routing it will run (exact_grid/kernel.py, one
changed line; a measurement arm only -- serving it would need a host read of the counts).
Routings: balanced ((t*9+j) mod 32) and hot (every token to experts 0..8).
"""
import sys; sys.path.insert(0, "/exp")
import math
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_workflow__01_1_what_the_group_dimension_changes", "page": "moe/grouped_workflow.md",
        "statements": [47]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim6144_n_experts33_"
            "topk9_inter_dim2048/fa7e6f02d24a4982.json")
TOKENS = [16, 256, 1024, 4096]
ROUTABLE = 32
HERE = Path(__file__).resolve().parent


def _ids(torch, like, pattern):
    t, k = like.shape
    if pattern == "balanced":
        ids = (torch.arange(t, device=like.device)[:, None] * k + torch.arange(k, device=like.device)[None, :]) % ROUTABLE
    else:
        ids = torch.arange(k, device=like.device)[None, :].expand(t, k)
    return ids.to(like.dtype).contiguous()


def _snr(got, ref):
    a, b = got.double().flatten(), ref.double().flatten()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def run():
    import torch
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    delivered = kb.load_impl(TEMPLATE)
    baseline = task.contract.baseline.baseline
    exact = {p: kb.load_dir(HERE / "exact_grid") for p in ("balanced", "hot")}  # one module (and build cache) each
    for case in task.cases:
        tokens = int(kb._case_axes(case)["n_tokens"])
        api, base_call = task.api_call(case), task.kernel_call(case)
        n_experts = int(base_call["w1"].shape[0])
        for pattern in ("balanced", "hot"):
            ids = _ids(torch, base_call["topk_ids"], pattern)
            call = dict(base_call, topk_ids=ids, out=torch.empty_like(base_call["out"]))
            call_x = dict(call, out=torch.empty_like(base_call["out"]))
            module = exact[pattern]
            module.EXPERT_COUNTS = [int(c) for c in torch.bincount(ids.flatten().long(), minlength=n_experts).tolist()]
            with kb.card():
                ref = baseline(**dict(api, topk_ids=ids.clone()))
                ref = ref["out"] if hasattr(ref, "keys") else ref
                delivered.run(**call)
                module.run(**call_x)
                torch.cuda.synchronize()
            grid = module.GRIDS.get(tokens, {})
            s_d, s_x = _snr(call["out"], ref), _snr(call_x["out"], ref)
            notes.append(f"T={tokens} {pattern}: grid {grid}, snr delivered {s_d:.1f} dB, exact {s_x:.1f} dB")
            assert s_x >= s_d - 1.0 and s_d > 20, notes[-1]
            if grid.get("direct"):
                continue  # DIRECT body launches R tiles in both arms: no surplus to price
            arms = {"upper-bound grid, device exit": lambda c=call: delivered.run(**c),
                    "exact grid (host-counted)": lambda c=call_x: module.run(**c)}
            if pattern == "balanced" and tokens == 1024:
                arms["upper-bound grid, device exit (again)"] = lambda c=call: delivered.run(**c)
            times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
            place = {"op": "fused_moe", "n_tokens": tokens, "model_dim": 6144, "n_experts": 33, "topk": 9,
                     "inter_dim": 2048, "routing": pattern, "BM": grid.get("BM"),
                     "surplus_tiles": grid.get("upper_bound_tiles", 0) - grid.get("exact_tiles", 0),
                     "live_tiles": grid.get("exact_tiles")}
            points.append(kb.point(place, times["exact grid (host-counted)"], times["upper-bound grid, device exit"],
                                   labels=("exact grid (host-counted)", "upper-bound grid, device exit"),
                                   claim="tie", line=47))
            if "upper-bound grid, device exit (again)" in times:
                points.append(kb.point(place, times["upper-bound grid, device exit"],
                                       times["upper-bound grid, device exit (again)"],
                                       labels=("upper-bound grid, device exit", "upper-bound grid, device exit (again)"),
                                       control=True, line=47))
    return {"points": points, "finding": "; ".join(notes)}
