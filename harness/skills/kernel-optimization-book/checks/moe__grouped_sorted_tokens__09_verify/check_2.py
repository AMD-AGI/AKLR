"""moe/grouped_sorted_tokens.md § Verify, line 304 (unmarked): "The grid is N-fastest, exits on the raw id before any
XCD rotation, and bounds its work on the device."  This file: the second and third clauses, on stage 1 alone.

Arms (stage 1 of the delivered Kimi-K3 fused MoE cd34c815, fp8 x MXFP4 SiTUv2, called on the buffers of one sort,
see moe_common.py): 'exit on raw id, then XCD bijection': the delivered builder at xcd_swizzle 4, which reads
num_valid_ids on the device, exits ids >= grid_x * valid M-blocks, and only then remaps (mixed_moe_gemm_2stage_common
.py, the bijection block); 'XCD remap before exit': aiter's installed form patched back in, which remaps every id over
the padded bound (grid_x * grid_y, num_workgroups // 8 per XCD) and tests validity on the remapped id; 'no remap':
hardware order, exit on raw id. Places: TP8 (896 local experts, inter 384) at 112 and 9397 tokens (E22's place,
tile 64x128x256), EP8 (112 of 896 local, inter 3072, ~10% of the padded M-blocks valid) at 112 and 2732 tokens.
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__09_verify", "page": "moe/grouped_sorted_tokens.md", "statements": [304]}

PLACES = [("tp8", 112, {}), ("tp8", 9397, {"tile_n": 128, "tile_k": 256}), ("ep8", 112, {}), ("ep8", 2732, {})]


def run():
    import torch

    points, notes = [], []
    D, P = mc.delivered(), mc.padded_remap()
    tasks = {"tp8": mc.tp_task(sorted({t for k, t, _ in PLACES if k == "tp8"})),
             "ep8": mc.ep_task(sorted({t for k, t, _ in PLACES if k == "ep8"}))}
    nr, ex, pad = ("no remap (hardware order, exit on raw id)", "exit on raw id, then XCD bijection, group 4",
                   "XCD remap over padded bound before exit, group 4 (aiter)")
    for kind, tokens, over in PLACES:
        task = tasks[kind]
        call = task.kernel_call(f"n_tokens={tokens}")
        sd, sp = mc.Staged(D, call), mc.Staged(P, call)
        sd.s1.update(over)
        sp.s1.update(over)
        nv = int(sd.num_valid_ids[0])
        rows = ((sd.sorted_ids[:nv] & 0xFFFFFF) < tokens).nonzero().flatten()
        ref = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8).clone()
        again = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8)
        floor = int((again != ref).any(1).sum())
        notes.append(f"{kind} {tokens}: no remap repeated: {floor} of {rows.numel()} routes differ")
        arms = {nr: lambda: sd.stage1(xcd_swizzle=0), nr + " (2)": lambda: sd.stage1(xcd_swizzle=0),
                ex: lambda: sd.stage1(xcd_swizzle=4), pad: lambda: sp.stage1(xcd_swizzle=4)}
        for label in (ex, pad):
            out = arms[label]()[0][rows].view(torch.uint8)
            torch.cuda.synchronize()
            bad = int((out != ref).any(1).sum())
            notes.append(f"{kind} {tokens}: {label}: {bad} of {rows.numel()} routes differ from no remap")
            assert bad <= 2 * floor + max(1, rows.numel() // 10000), (kind, tokens, label, bad, floor)
        times = kb.time_arms(task, arms, rounds=16)
        place = {"op": "fused_moe", "stage": "stage1", "n_tokens": tokens, "n_experts": 112 if kind == "ep8" else 896,
                 "global_experts": 896, "inter_dim": 3072 if kind == "ep8" else 384, "topk": 16, "model_dim": 3584,
                 "tile": f"{sd.plan[0]}x{sd.s1['tile_n']}x{sd.s1['tile_k']}", "valid_m_blocks": nv // sd.plan[0],
                 "padded_m_blocks": sd.sorted_expert_ids.numel()}
        if tokens == 112:
            points.append(kb.point(place, times[nr], times[nr + " (2)"], labels=(nr, nr + " (2)"), control=True,
                                   line=304))
        points.append(kb.point(place, times[ex], times[pad], labels=(ex, pad), claim="a", line=304,
                               original=False))
        points.append(kb.point(place, times[nr], times[pad], labels=(nr, pad), claim="a", line=304,
                               original=False))
        points.append(kb.point(place, times[nr], times[ex], labels=(nr, ex), claim=None, line=304))
        del sd, sp, call, ref, arms
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "stage-1 time: exit on raw id then remap vs remap before exit vs no remap, TP8 and EP8"}
