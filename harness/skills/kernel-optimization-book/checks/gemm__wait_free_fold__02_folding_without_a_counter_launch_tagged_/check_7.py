"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", line 104:
"- A matching tag must mean this call's partial: a word left in the scratch that equals this launch's tag passes
the check (Cost and risk)."

On the delivered per-wave tag-slot fold (N=2048 K=7168, split 4; n2048_arms/), three arms, correctness only:
  launch tag, scratch of 0xFF bytes      the delivered build; leftover words never equal the launch's tag
  fixed tag 0xFF..FF, scratch of zeros   a tag that repeats, but no leftover word equals it
  fixed tag 0xFF..FF, scratch of 0xFF    every leftover word equals this launch's tag (planes NaN)
Each arm also counts, with one atomic add per wave past the workspace, the waves that pass the tag check (and so
fold): per (tile, wave) slot group it is 1 when only the last split to publish sees all tags, up to S=4 when every
split passes. 200 calls per arm and m, output NaN-filled before each; a call is wrong if any element differs bitwise
from the delivered build's output (the fold adds in split order, so the bytes are fixed).
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [104]}
PLACES = {16: (1, 16, 32, 4, 6), 64: (2, 64, 32, 4, 3)}
CALLS = 200


def run():
    import torch

    mod = kb.load_dir(os.path.join(HERE, "n2048_arms"))
    kb.take_gpu()
    points = []
    for m, cfg in PLACES.items():
        W, TM, TN, S, R = cfg
        groups = ((m + TM - 1) // TM) * (2048 // TN) * W  # (tile, wave) slot groups
        g = torch.Generator(device="cuda").manual_seed(m)
        a = torch.randn(m, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        b = torch.randn(2048, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        ref = torch.empty(m, 2048, device="cuda", dtype=torch.bfloat16)
        mod.make_run(m, cfg)(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=ref)
        torch.cuda.synchronize()
        exact = float((ref.float() - (a.float() @ b.float().T)).abs().max())
        assert exact < 4.0, exact
        arms = {"launch tag, scratch of 0xFF bytes": mod.make_run(m, cfg, mode="count", ws_fill=0xFF),
                "fixed tag 0xFF..FF, scratch of zeros": mod.make_run(m, cfg, mode="fixedtag_count", ws_fill=0x00),
                "fixed tag 0xFF..FF, scratch of 0xFF bytes (leftover = this launch's tag)":
                    mod.make_run(m, cfg, mode="fixedtag_count", ws_fill=0xFF)}
        for label, fn in arms.items():
            bad, folds = 0, []
            for _ in range(CALLS):
                out = torch.full_like(ref, float("nan"))
                fn(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                torch.cuda.synchronize()
                bad += int(not torch.equal(out.view(torch.int16), ref.view(torch.int16)))
                folds.append(int(fn.ws[-64:-56].view(torch.int64).item()) / groups)
            place = {"op": "gemm", "n": 2048, "k": 7168, "m": m, "split": S, "form": "per-wave tag slots",
                     "arm": label}
            points.append(kb.value(place, [bad], what=f"wrong calls of {CALLS} (bitwise)", unit="calls", line=104))
            points.append(kb.value(place, folds, what="waves passing the tag check per (tile, wave) slot group",
                                   unit="waves", line=104))
    return {"points": points,
            "finding": "a leftover scratch word equal to the launch's tag passes the check: count of folding waves"}
