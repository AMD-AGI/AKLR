"""moe/grouped_sorted_tokens.md §3 "Grid shape when the tokens fill only a few M-blocks", line 159 (E6):

"Keep the grid N-fastest. Swapping to M-fastest cost 2.4% on stage 1 and 1.5% on stage 2 ... N-fastest keeps the
N-blocks that share one A tile running together, so the A tile stays in L2 and MALL."

E6's kernel (GLM-5.2 a4w4) is not on this machine. Arms here: stage 1 of the delivered Kimi-K3 SiTUv2 fused MoE
a4476f79 (MXFP8 x MXFP4, 896 experts, top-16, model 3584, inter 384: 6 N tiles of 128), kept as a copy in
`stage1_mfast/` whose builder gains one branch, `xcd_swizzle == -2`: the dispatch id L = m * grid_x + n is re-read as
L = n * grid_y + m (M-fastest). N-fastest is the same copy at `xcd_swizzle = 0` (the hardware order, no remap). Every
other knob is the delivered plan's. The whole call is timed (stage 2 identical in both arms).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a",
        "page": "moe/grouped_sorted_tokens.md", "statements": [159]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "a4476f79f5fc47c8.json")
VARIANT = Path(__file__).resolve().parent / "stage1_mfast"
TOKENS = (16, 128, 893, 1536, 2732)
SNR_FLOOR_DB = 40.0  # against the delivered kernel's own output (the order of bf16 atomics varies)


def variant(xcd):
    mod = kb.load_dir(VARIANT)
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
    nfast, mfast = variant(0), variant(-2)
    a_lab, b_lab = "stage-1 grid N-fastest (hardware order)", "stage-1 grid M-fastest"
    points, notes = [], []
    for case in task.cases:
        n = int(case.split("=")[1])
        ok = True
        for name, mod in ((a_lab, nfast), (b_lab, mfast)):
            snr = snr_vs_delivered(task, delivered.run, mod.run, case)
            notes.append(f"{case} {name}: SNR {snr:.1f} dB against the delivered kernel")
            ok = ok and snr > SNR_FLOOR_DB
        if not ok:
            notes.append(f"{case}: skipped, an arm is not within {SNR_FLOOR_DB} dB of the delivered kernel")
            continue
        runs = {a_lab: nfast.run, b_lab: mfast.run}
        if n == 128:
            runs["again"] = nfast.run
        times = kb.time_kernels(task, case, runs)
        tile_m = 64 if n > 1024 else 32
        place = {"op": "fused_moe", "stage": 1, "model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384,
                 "n_tokens": n, "routes_per_expert": round(n * 16 / 896, 1), "stage1_tile": f"{tile_m}x128x256",
                 "n_tiles": 6}
        points.append(kb.point(place, times[a_lab], times[b_lab], labels=(a_lab, b_lab), claim="a", line=159))
        if n == 128:
            points.append(kb.point(place, times[a_lab], times["again"], labels=(a_lab, a_lab + " (again)"),
                                   control=True, line=159))
    return {"points": points, "notes": notes,
            "finding": "stage-1 grid N-fastest vs M-fastest on a delivered fused MoE (896 experts), 16..8192 tokens"}
