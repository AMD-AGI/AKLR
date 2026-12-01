"""moe/grouped_sorted_tokens.md §3 "Grid shape when the tokens fill only a few M-blocks", line 167 (E26, E31):

"Send padding rows' A loads out of range where each reads a distinct row. Out-of-range buffer reads return zero ...
A stage 2 that reads A by sorted row gained: +1.0%, 0.9-1.0 us at 8 and 12 tokens (E26); 58.7 -> 57.0 us at 40
tokens (E31). A stage 1 that maps padding to token 0 gained nothing: every padding row already hits one cached row."

E26/E31's kernels (Kimi-K3 EP8 stage 2 reading A by sorted row) are not on this machine. The delivered a4w4 fused MoE
b92ebdd4 (model 6144, 65 experts, top-9, inter 2048; stage 2 tile-M 32 x tile-N 64, atomic) maps every padding row's
A to route row 0, the 'one cached row' case of the statement's last sentence. Arms: the delivered kernel, and its copy
in `stage2_pad_oob/` whose stage 2 sends a padding row's A loads to row tokens*topk, past the A buffer (bounded loads
return zero). Only stage 2 is timed (the recorded stage-2 launch replayed). At 4-128 tokens most rows of each tile-M
32 block are padding (0.55-17.7 routes per expert).
"""
import functools
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a",
        "page": "moe/grouped_sorted_tokens.md", "statements": [167]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/b92ebdd46e149aa2.json")
VARIANT = Path(__file__).resolve().parent / "stage2_pad_oob"
TOKENS = (4, 16, 64, 128)
SNR_FLOOR_DB = 25.0  # the delivered kernel's own SNR against aiter's baseline is 27.8-43 dB at these cases


def recorded(mod):
    real, rec = mod._flydsl_moe_stage2_impl, {}

    def recording(*args, **kwargs):
        rec["stage2"] = functools.partial(real, *args, **kwargs)
        return real(*args, **kwargs)

    mod._flydsl_moe_stage2_impl = recording
    return mod, rec


def run():
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": n} for n in TOKENS]))
    arms_src = {"padding A -> route row 0 (delivered)": recorded(kb.load_dir(kb.unpack_impl(IMPL))),
                "padding A -> out of range (reads zero)": recorded(kb.load_dir(VARIANT))}
    points, notes = [], []
    for case in task.cases:
        n = int(case.split("=")[1])
        call = task.kernel_call(case)
        arms, ok = {}, True
        for label, (mod, rec) in arms_src.items():
            snr = kb.accuracy(task, mod.run, case)["out"]["snr_db"]
            notes.append(f"{case} {label}: SNR {snr:.1f} dB against aiter's baseline")
            ok = ok and snr > SNR_FLOOR_DB
            mod.run(**call)
            arms[label] = rec["stage2"]
        if not ok:
            notes.append(f"{case}: skipped, an arm is below {SNR_FLOOR_DB} dB")
            continue
        a_lab, b_lab = list(arms)
        if n == 16:
            arms["again"] = arms[a_lab]
        times = kb.time_arms(task, arms)
        place = {"op": "fused_moe", "stage": 2, "model_dim": 6144, "n_experts": 65, "topk": 9, "inter_dim": 2048,
                 "n_tokens": n, "routes_per_expert": round(n * 9 / 65, 2), "tile_m": 32, "tile_n": 64}
        # the statement: padding mapped to one cached row gains nothing from out-of-range loads
        points.append(kb.point(place, times[b_lab], times[a_lab], labels=(b_lab, a_lab), claim="tie", line=167))
        if n == 16:
            points.append(kb.point(place, times[a_lab], times["again"], labels=(a_lab, a_lab + " (again)"),
                                   control=True, line=167))
    return {"points": points, "notes": notes,
            "finding": "padding rows' A loads out of range vs mapped to route row 0, a4w4 stage 2, 4..128 tokens"}
