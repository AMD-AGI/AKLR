"""moe/grouped_sorted_tokens.md section 2, stage-1 XCD remap.

line 120: "aiter's mixed builders remap tiles across XCDs before the validity test, and not one-to-one. The remap runs
over the padded bound, not num_valid_ids ... *(field, E27)* Stage-1 xcd_swizzle 2-8 ran 1.3-3.4x slower; *(field,
E22)* a bijection over the valid count instead took 6-12% off stage 1 at 9-16k tokens."
line 113: "Exit on the raw id, then remap ... race the remap against the hardware order."

Arms, all stage 1 alone (fp8 x MXFP4, SiTUv2, v2 output layout) on the buffers of one sort, in the delivered Kimi-K3
kernel's package (cd34c815): no remap (hardware order, xcd_swizzle 0); the delivered bijection over the M-blocks the
sort filled, xcd_swizzle 4; aiter's remap over the padded bound (the installed aiter's form, patched in),
xcd_swizzle 4. Places: TP8 (896 local experts, inter 384) at 16 .. 16384 tokens; EP8 (112 of 896 local, inter 3072)
at 112 .. 9397 tokens, where the padded bound is mostly dead M-blocks.
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped", "page": "moe/grouped_sorted_tokens.md",
        "statements": [120, 113]}

# (task kind, tokens, stage-1 overrides): E22 was measured with a 64x128x256 stage-1 tile at 9397 / 16384 tokens
PLACES = [("tp8", 16, {}), ("tp8", 112, {}), ("tp8", 893, {}), ("tp8", 2732, {}),
          ("tp8", 9397, {"tile_n": 128, "tile_k": 256}), ("tp8", 16384, {"tile_n": 128, "tile_k": 256}),
          ("ep8", 112, {}), ("ep8", 2732, {}), ("ep8", 9397, {})]


def run():
    import torch

    points, notes = [], []
    D, P = mc.delivered(), mc.padded_remap()
    tasks = {"tp8": mc.tp_task(sorted({t for k, t, _ in PLACES if k == "tp8"})),
             "ep8": mc.ep_task(sorted({t for k, t, _ in PLACES if k == "ep8"}))}
    for kind, tokens, over in PLACES:
        task = tasks[kind]
        case = f"n_tokens={tokens}"
        call = task.kernel_call(case)
        sd, sp = mc.Staged(D, call), mc.Staged(P, call)
        sd.s1.update(over)
        sp.s1.update(over)
        nv = int(sd.num_valid_ids[0])
        rows = ((sd.sorted_ids[:nv] & 0xFFFFFF) < tokens).nonzero().flatten()
        ref = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8).clone()
        again = sd.stage1(xcd_swizzle=0)[0][rows].view(torch.uint8)
        # the stage-1 config of some places (893 tokens: tile 32x128x256, 4 waves per EU) is not deterministic:
        # a variant passes when no more routes differ from the reference than a repeat of the reference itself
        floor = int((again != ref).any(1).sum())
        notes.append(f"{kind} {tokens}: no remap, repeated: {floor} of {rows.numel()} routes differ")
        arms = {"no remap": lambda: sd.stage1(xcd_swizzle=0),
                "no remap (2)": lambda: sd.stage1(xcd_swizzle=0),
                "bijection over valid M-blocks, group 4": lambda: sd.stage1(xcd_swizzle=4),
                "remap over padded bound, group 4 (aiter)": lambda: sp.stage1(xcd_swizzle=4)}
        for label in list(arms)[2:]:
            out = arms[label]()[0][rows].view(torch.uint8)
            torch.cuda.synchronize()
            bad = int((out != ref).any(1).sum())
            notes.append(f"{kind} {tokens}: {label}: {bad} of {rows.numel()} routes differ from no remap")
            # stage 1 differs sporadically from its own repeat (4 of 262144 routes at 16384 tokens, 16 of 18797 at
            # EP 9397 in runs whose repeat read none): allow 0.1% of the routes beyond twice the repeat's count
            assert bad <= 2 * floor + max(1, rows.numel() // 1000), (kind, tokens, label, bad, floor)
        times = kb.time_arms(task, arms, rounds=16)
        experts = 112 if kind == "ep8" else 896
        place = {"op": "fused_moe", "stage": "stage1", "n_tokens": tokens, "n_experts": experts,
                 "global_experts": 896, "inter_dim": 3072 if kind == "ep8" else 384, "topk": 16, "model_dim": 3584,
                 "tile": f"{sd.plan[0]}x{sd.s1['tile_n']}x{sd.s1['tile_k']}", "valid_m_blocks": nv // sd.plan[0],
                 "padded_m_blocks": sd.sorted_expert_ids.numel()}
        nr, bij, pad = "no remap", "bijection over valid M-blocks, group 4", "remap over padded bound, group 4 (aiter)"
        original = kind == "tp8" and tokens in (9397, 16384)
        points.append(kb.point(place, times[nr], times["no remap (2)"], labels=(nr, "no remap (2)"), control=True,
                               line=120))
        points.append(kb.point(place, times[nr], times[pad], labels=(nr, pad), claim="a", line=120,
                               original=False))
        points.append(kb.point(place, times[bij], times[pad], labels=(bij, pad), claim="a", line=120,
                               original=original))
        points.append(kb.point(place, times[nr], times[bij], labels=(nr, bij), claim=None, line=113))
        del sd, sp, call, ref, arms
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "stage-1 time of no remap / bijection over the valid M-blocks / aiter's remap over the padded "
                       "bound, group 4, per place"}


if __name__ == "__main__":
    import json

    result = run()
    for line in kb.verdict_lines(result["points"]):
        print(line)
    print(json.dumps(result["notes"], indent=1))
