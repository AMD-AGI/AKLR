"""moe/grouped_sorted_tokens.md §3 "Grid shape when the tokens fill only a few M-blocks", line 163 (E21):

"Keep an M-block's N tiles on one XCD, dealing M-blocks round-robin over XCDs. On a fused-MoE stage 1 this cut the call
511 -> 475 us against the hardware order; aiter's contiguous-chunk + GROUP_M remap (xcd_swizzle 4-16) took 574-582 us."

Arms: the delivered Kimi-K3 SiTUv2 fused MoE a4476f79 (MXFP8 activations x MXFP4 weights, 896 experts, top-16, model
3584, inter 384 gate/up interleaved: stage 1 has 6 N tiles of 128), its plan's stage-1 `xcd_swizzle` set to -1 (the
XCD-local order of the statement: m-block 8s+x takes every N tile on XCD x), 0 (hardware order) or 8 (aiter's
contiguous chunk per XCD + GROUP_M 8). Everything else is the delivered plan (stage 1 t64x128x256 above 1024 tokens,
t32x128x256 at or below). The whole call is timed, as E21 did. E21's place is n_tokens 2732.
"""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a",
        "page": "moe/grouped_sorted_tokens.md", "statements": [163]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "a4476f79f5fc47c8.json")
TOKENS = (16, 128, 893, 1536, 2732)
ORDERS = {-1: "XCD-local (m-block's N tiles on one XCD)", 0: "hardware order", 8: "aiter xcd_swizzle 8 (GROUP_M)"}
SNR_FLOOR_DB = 40.0  # against the delivered kernel's own output (the order of bf16 atomics varies)


def variant(xcd):
    mod = kb.load_dir(kb.unpack_impl(IMPL))  # a module whose knobs can be set (kb.load_impl gives a runnable only)
    plan = mod._plan

    def patched(tokens, inter):
        block_m, stage1, stage2 = plan(tokens, inter)
        return block_m, {**stage1, "xcd_swizzle": xcd}, stage2

    mod._plan = patched
    return mod


def schema(tokens):
    """The template's schema at these token counts with the workloads' SiTUv2 scalars: kb.schema_text keeps a
    workload's axes only, so this is its body with the scalars (beta 4, linear_beta 25, the delivered values) kept."""
    import json
    raw = json.loads(open(IMPL).read())
    raw["workloads"] = [{"axes": {"n_tokens": n}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for n in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def snr_vs_delivered(task, delivered, run, case):
    """The variant's out against the delivered kernel's on the same call, in dB. kb.accuracy is not usable here:
    on kbcheck's inputs the delivered kernel itself reads -2.96 dB against aiter's baseline, at every case."""
    import math
    import torch

    with kb.card():
        call = task.kernel_call(case)
        delivered(**call)
        torch.cuda.synchronize()
        ref = call["out"].double().clone()
        call["out"].zero_()
        run(**call)
        torch.cuda.synchronize()
        got = call["out"].double()
    if not bool(torch.isfinite(got).all()):
        return -math.inf
    noise = float(((got - ref) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((ref * ref).sum()) / noise)


def run():
    task = kb.Task(schema(TOKENS))
    delivered = kb.load_impl(IMPL)
    mods = {x: variant(x) for x in ORDERS}
    points, notes = [], []
    for case in task.cases:
        n = int(case.split("=")[1])
        runs = {}
        ok = True
        for x, mod in mods.items():
            snr = snr_vs_delivered(task, delivered.run, mod.run, case)
            notes.append(f"{case} xcd_swizzle {x}: SNR {snr:.1f} dB against the delivered kernel")
            ok = ok and snr > SNR_FLOOR_DB
            runs[ORDERS[x]] = mod.run
        if not ok:
            notes.append(f"{case}: skipped, an arm is not within {SNR_FLOOR_DB} dB of the delivered kernel")
            continue
        if n == 2732:
            runs["XCD-local (again)"] = mods[-1].run
        times = kb.time_kernels(task, case, runs)
        tile_m = 64 if n > 1024 else 32
        place = {"op": "fused_moe", "stage": 1, "model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384,
                 "n_tokens": n, "routes_per_expert": round(n * 16 / 896, 1), "stage1_tile": f"{tile_m}x128x256"}
        local, hw, grp = ORDERS[-1], ORDERS[0], ORDERS[8]
        points.append(kb.point(place, times[local], times[hw], labels=(local, hw), claim="a",
                               original=n == 2732, line=163))
        points.append(kb.point(place, times[local], times[grp], labels=(local, grp), claim="a",
                               original=n == 2732, line=163))
        if n == 2732:
            points.append(kb.point(place, times[local], times["XCD-local (again)"],
                                   labels=(local, local + " (again)"), control=True, line=163))
    return {"points": points, "notes": notes,
            "finding": "stage-1 tile order (XCD-local vs hardware vs GROUP_M 8) on the delivered Kimi-K3 fused MoE"}
