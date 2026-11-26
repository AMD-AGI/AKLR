"""moe/grouped_sorted_tokens.md section 2, line 93:

"Under expert parallelism, sort and size by the local experts. aiter pads the sort buffers, and so stage 1's grid, for
every global expert ... With 112 of 896 experts local, 9% of 45,696 stage-1 workgroups had work at 112 tokens, and a
local sort cut the sort 24.5 -> 9.5 us and stage 1 174.4 -> 160.6 us (E30); at 893 / 2732 tokens local sizing cut a
call 2.0-3.7% and a local-only sort 3.0-3.4% more (E33). The saving depends on the sort kernel (E43): on aiter dbd8bf5
at 112 tokens local sizing took the FlyDSL sort 22.3 -> 8.8 us but aiter's default Opus sort only 10.6 -> 8.9 us,
and at 40 tokens aiter switched to a slower one-kernel sort (10.5 -> 12.3 us)."

Arms, on the same inputs (fp8 x MXFP4, SiTUv2, model 3584, inter 3072, top-16, `local` of 896 experts on this rank):
- sized by the global experts: topk_ids global, expert_mask of 897 (aiter's extra slot), as the op is called;
- sized by the local experts: topk_ids remapped to local ids with one discard slot for other ranks' routes, mask of
  local + 1 (the remap is a table lookup done outside the timed window, as in E30/E43).
Each pair is read three ways: the whole call of the delivered FlyDSL kernel (cd34c815: FlyDSL sort, stage 1, stage 2),
the FlyDSL sort alone, and the whole call of aiter's fused_moe (the baseline, aiter's own sort choice).
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import moe_common as mc  # noqa: E402

META = {"order": "moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped", "page": "moe/grouped_sorted_tokens.md",
        "statements": [93]}

PLACES = [(112, 40), (112, 112), (112, 893), (112, 2732), (112, 9397), (448, 112)]


def _sort_only(pkg, call, block_m):
    import torch

    mask = call["expert_mask"]
    n_experts = mask.shape[0]
    topk_ids = call["topk_ids"]
    padded = topk_ids.numel() + n_experts * block_m - topk_ids.shape[1]
    dev = topk_ids.device
    bufs = (torch.empty(padded, dtype=torch.int32, device=dev), torch.empty(padded, dtype=torch.float32, device=dev),
            torch.empty(-(-padded // block_m), dtype=torch.int32, device=dev),
            torch.empty(2, dtype=torch.int32, device=dev))
    x = call["hidden_states"]
    k = pkg["kernel"]
    q, token_scale = k._token_quant_buffers(x)
    a1 = k._sorted_scale_buffer(x, padded)

    def go():
        return pkg["sorting"].flydsl_moe_sorting_fwd(topk_ids, call["topk_weights"], *bufs, call["out"], n_experts,
                                                     block_m, mask, None, quant=(x, q, token_scale, a1))
    return go


def _aiter_sort(call, block_m):
    """aiter's own moe_sorting as fused_moe calls it under a mask (num_experts = the mask's length)."""
    import torch
    from aiter.fused_moe import moe_sorting

    mask = call["expert_mask"]
    return lambda: moe_sorting(call["topk_ids"], call["topk_weights"], mask.numel(), call["hidden_states"].shape[1],
                               torch.bfloat16, block_m, mask)


def run():
    import torch

    points, notes = [], []
    D = mc.delivered()
    kernel = D["kernel"]
    tasks = {}
    for local in sorted({l for l, _ in PLACES}):
        tasks[local] = mc.ep_task(sorted({t for l, t in PLACES if l == local}), local=local)
    for local, tokens in PLACES:
        task = tasks[local]
        case = f"n_tokens={tokens}"
        call = task.kernel_call(case)
        lcall = mc.localize(call)
        lcall["out"] = torch.empty_like(call["out"])
        api = task.api_call(case)
        lapi = mc.localize(api)
        base = task.contract.baseline.baseline
        # outputs: local sizing against global sizing, and both against aiter's where aiter has a kernel (at 448 of
        # 896 local experts it has no tuned row and its default CK stage fails to build on this stack)
        kernel.run(**call)
        kernel.run(**lcall)
        try:
            ref = base(**api)["out"].clone()
            loc_base = base(**lapi)["out"]
            aiter_ok = True
        except Exception as error:  # noqa: BLE001
            notes.append(f"EP {local}/896 {tokens} tokens: aiter fused_moe fails: {str(error)[:160]}")
            ref, loc_base, aiter_ok = lcall["out"].clone(), None, False
        torch.cuda.synchronize()
        ok = {}
        pairs = [("flydsl global", call["out"])] + ([("flydsl local", lcall["out"]), ("aiter local", loc_base)]
                                                     if aiter_ok else [])
        for name, got in pairs:
            acc = mc.same(ref.float(), got.float())
            ok[name] = acc["snr_db"] > 20
            notes.append(f"EP {local}/896 {tokens} tokens: {name} vs {'aiter global' if aiter_ok else 'flydsl local'}"
                         f": SNR {acc['snr_db']:.1f} dB, {int(torch.isnan(got).sum())} NaN")
        assert ok.get("aiter local", True), (local, tokens)
        # the delivered kernel's EP path (inter 3072, served by no schema) returns NaN rows at 4096+ tokens: its
        # whole call is then not an arm
        fly_ok = ok["flydsl global"] and ok.get("flydsl local", True) and not bool(torch.isnan(lcall["out"]).any())
        block_m = kernel._plan(tokens, call["w1"].shape[1] // 2)[0]
        arms = {
            "flydsl sort alone, sized by 896 global experts": _sort_only(D, call, block_m),
            "flydsl sort alone, sized by local experts": _sort_only(D, lcall, block_m),
            "aiter sort alone, sized by 896 global experts": _aiter_sort(call, block_m),
            "aiter sort alone, sized by local experts": _aiter_sort(lcall, block_m),
        }
        if aiter_ok:
            arms["aiter fused_moe, sized by 896 global experts"] = lambda: base(**api)
            arms["aiter fused_moe, sized by local experts"] = lambda: base(**lapi)
            arms["aiter fused_moe, sized by 896 global experts (2)"] = lambda: base(**api)
        else:
            arms["flydsl sort alone, sized by 896 global experts (2)"] = arms["flydsl sort alone, sized by 896 global experts"]
        if fly_ok:
            arms["flydsl call, sized by 896 global experts"] = lambda: kernel.run(**call)
            arms["flydsl call, sized by local experts"] = lambda: kernel.run(**lcall)
        times = kb.time_arms(task, arms, rounds=16)
        place = {"op": "fused_moe", "n_tokens": tokens, "n_experts": local, "global_experts": 896, "topk": 16,
                 "inter_dim": 3072, "model_dim": 3584, "sort_block_m": block_m}
        original = local == 112 and tokens in (40, 112, 893, 2732)
        for what in (("flydsl call",) if fly_ok else ()) + ("flydsl sort alone", "aiter sort alone") + (("aiter fused_moe",) if aiter_ok else ()):
            g, l_ = f"{what}, sized by 896 global experts", f"{what}, sized by local experts"
            claim = "a"
            if what == "aiter sort alone" and tokens == 40 and local == 112:
                claim = "b"  # E43: at 40 tokens aiter's Opus sort sized locally fell to a slower one-kernel sort
            if what == "aiter fused_moe" and tokens == 40:
                claim = None  # E43: at 40 tokens aiter's sort got slower sized locally; the call is not given
            points.append(kb.point(place, times[l_], times[g], labels=(l_, g), claim=claim, original=original,
                                   line=93))
        ctl = "aiter fused_moe" if aiter_ok else "flydsl sort alone"
        points.append(kb.point(place, times[f"{ctl}, sized by 896 global experts"],
                               times[f"{ctl}, sized by 896 global experts (2)"],
                               labels=(f"{ctl}, sized by 896 global experts",
                                       f"{ctl}, sized by 896 global experts (2)"), control=True, line=93))
        del call, lcall, api, lapi, ref, loc_base, arms
        gc.collect()
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "whole call and sort time, sort sized by local against global experts under EP"}


if __name__ == "__main__":
    import json

    result = run()
    for line in kb.verdict_lines(result["points"]):
        print(line)
    print(json.dumps(result["notes"], indent=1))
