"""moe/grouped_sorted_tokens.md § Verify, line 304 (unmarked): "The grid is N-fastest, exits on the raw id before any
XCD rotation, and bounds its work on the device."  This file: "N-fastest", on stage 1 alone (check_1 times the whole
call, where stage 2 dilutes it).

Arms (stage 1 of the delivered Kimi-K3 fused MoE cd34c815, fp8 x MXFP4 SiTUv2, called on the buffers of one sort, see
moe_common.py): 'N-fastest': the delivered builder at xcd_swizzle 0 (hardware order: dispatch id L = m * grid_x + n);
'M-fastest': the same package patched (moe_common.mfast) so that at xcd_swizzle -2 L is re-read as n * grid_y + m.
Places: TP8 (896 local experts, inter 384: 6 N tiles of 128) at 112 / 893 / 2732 tokens; EP8 (112 of 896 local,
inter 3072: 48 N tiles, ~10% of the padded M-blocks valid) at 112 / 2732 tokens.
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__09_verify", "page": "moe/grouped_sorted_tokens.md", "statements": [304]}

PLACES = [("tp8", 112), ("tp8", 893), ("tp8", 2732), ("ep8", 112), ("ep8", 2732)]


def run():
    import torch

    points, notes = [], []
    D, M = mc.delivered(), mc.mfast()
    tasks = {"tp8": mc.tp_task(sorted({t for k, t in PLACES if k == "tp8"})),
             "ep8": mc.ep_task(sorted({t for k, t in PLACES if k == "ep8"}))}
    nf, mf = "stage-1 grid N-fastest (hardware order)", "stage-1 grid M-fastest"
    for kind, tokens in PLACES:
        task = tasks[kind]
        call = task.kernel_call(f"n_tokens={tokens}")
        sd, sm = mc.Staged(D, call), mc.Staged(M, call)
        nv = int(sd.num_valid_ids[0])
        rows = ((sd.sorted_ids[:nv] & 0xFFFFFF) < tokens).nonzero().flatten()
        ref = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8).clone()
        again = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8)
        floor = int((again != ref).any(1).sum())
        out = sm.stage1(xcd_swizzle=-2)[0][rows].view(torch.uint8)
        torch.cuda.synchronize()
        bad = int((out != ref).any(1).sum())
        notes.append(f"{kind} {tokens}: N-fastest repeated: {floor}, M-fastest: {bad} of {rows.numel()} routes differ")
        assert bad <= 2 * floor + max(1, rows.numel() // 10000), (kind, tokens, bad, floor)
        arms = {nf: lambda: sd.stage1(xcd_swizzle=0), nf + " (2)": lambda: sd.stage1(xcd_swizzle=0),
                mf: lambda: sm.stage1(xcd_swizzle=-2)}
        times = kb.time_arms(task, arms, rounds=16)
        place = {"op": "fused_moe", "stage": "stage1", "n_tokens": tokens, "n_experts": 112 if kind == "ep8" else 896,
                 "global_experts": 896, "inter_dim": 3072 if kind == "ep8" else 384, "topk": 16, "model_dim": 3584,
                 "tile": f"{sd.plan[0]}x{sd.s1['tile_n']}x{sd.s1['tile_k']}", "valid_m_blocks": nv // sd.plan[0],
                 "padded_m_blocks": sd.sorted_expert_ids.numel()}
        if tokens == 112:
            points.append(kb.point(place, times[nf], times[nf + " (2)"], labels=(nf, nf + " (2)"), control=True,
                                   line=304))
        points.append(kb.point(place, times[nf], times[mf], labels=(nf, mf), claim="a", line=304, original=False))
        del sd, sm, call, ref, arms
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "stage-1 time, grid N-fastest vs M-fastest, TP8 and EP8, 112..2732 tokens"}
