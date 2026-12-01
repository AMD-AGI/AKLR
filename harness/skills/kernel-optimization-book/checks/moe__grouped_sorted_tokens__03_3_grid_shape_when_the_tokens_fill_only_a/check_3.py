"""moe/grouped_sorted_tokens.md §3 "Grid shape when the tokens fill only a few M-blocks", line 154 (E5, E44):

"An in-block K split did not pay, at stage-2 K or at long K. Splitting K across the waves of a stage-2 block, where K
is the intermediate size (2048), was neutral to negative at tile_k 256 ... On a bf16 weight-streaming kernel with a
full grid, a 2-way split was 8.6% slower at K = 2048 and 2.0% at K = 32768; a grid too small to fill the CUs was not
measured."

E5's kernel (a GLM-5.2 a4w4 stage 2 with `k_wave`) and E44's (a HIP bf16 weight-streaming kernel) are not on this
machine, and no delivered stage 2 here has an in-block K split. The relation is measured where the knob exists: the
stage 1 of the delivered Kimi-K3 SiTUv2 fused MoE a4476f79 (MXFP8 x MXFP4, 896 experts, top-16, model 3584 = stage-1
K, inter 384: 6 N tiles of 128), whose builder takes `k_wave` (K split across waves of one block, partials summed in
LDS; k_wave 2 doubles the block's waves, the tile stays). Arms: the delivered plan, and the same plan with k_wave 2.
The whole call is timed. k_wave 2 builds but is wrong on the plan used at <= 1024 tokens (stage 1 t32x128x256,
b_nt 2: non-finite output at 16 tokens against the delivered kernel), so the places are those of the > 1024-token plan
(t64x128x256), where its output equals the delivered kernel's bit for bit (stage 1 re-quantizes to MXFP8). Every place
has a full grid (>= ~800 M-blocks x 6 N tiles): the small-grid place E44 did not measure stays unmeasured here.
"""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a",
        "page": "moe/grouped_sorted_tokens.md", "statements": [154]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
        "a4476f79f5fc47c8.json")
TOKENS = (1536, 2048, 2732)
SNR_FLOOR_DB = 40.0  # against the delivered kernel's own output (the order of bf16 atomics varies)


def variant(k_wave):
    mod = kb.load_dir(kb.unpack_impl(IMPL))  # a module whose knobs can be set (kb.load_impl gives a runnable only)
    plan = mod._plan

    def patched(tokens, inter):
        block_m, stage1, stage2 = plan(tokens, inter)
        return block_m, ({**stage1, "k_wave": k_wave} if k_wave > 1 else stage1), stage2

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
    whole, split = variant(1), variant(2)
    points, notes = [], []
    for case in task.cases:
        n = int(case.split("=")[1])
        ok = True
        for name, mod in (("k_wave 1", whole), ("k_wave 2", split)):
            snr = snr_vs_delivered(task, delivered.run, mod.run, case)
            notes.append(f"{case} {name}: SNR {snr:.1f} dB against the delivered kernel")
            ok = ok and snr > SNR_FLOOR_DB
        if not ok:
            notes.append(f"{case}: skipped, an arm is not within {SNR_FLOOR_DB} dB of the delivered kernel")
            continue
        a_lab, b_lab = "stage 1 whole K per block (k_wave 1)", "stage 1 K split 2-way across a block's waves (k_wave 2)"
        runs = {a_lab: whole.run, b_lab: split.run}
        if n == 2732:
            runs["again"] = whole.run
        times = kb.time_kernels(task, case, runs)
        tile_m = 64 if n > 1024 else 32
        place = {"op": "fused_moe", "stage": 1, "model_dim": 3584, "n_experts": 896, "topk": 16, "inter_dim": 384,
                 "n_tokens": n, "k": 3584, "stage1_tile": f"{tile_m}x128x256", "routes_per_expert": round(n * 16 / 896, 1)}
        points.append(kb.point(place, times[a_lab], times[b_lab], labels=(a_lab, b_lab), claim="a", line=154))
        if n == 2732:
            points.append(kb.point(place, times[a_lab], times["again"], labels=(a_lab, a_lab + " (again)"),
                                   control=True, line=154))
    return {"points": points, "notes": notes,
            "finding": "in-block K split (k_wave 2) vs whole K on a delivered fused-MoE stage 1, 1536..8192 tokens (full grid)"}
