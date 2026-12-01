"""Candidate text for moe/grouped_sorted_tokens.md, 'Launches around the two GEMM stages, 513 experts, inter dim 512'
(order structure__fused_moe_launch_count, statement 3; no evidence ids):

3. "Splitting K two ways inside the workgroup in stage 1 (p4B) against no K split (p4A): which is faster at these
   token counts, with the launch count held equal."

p4A's and p4B's stage 1 differ in more than the K split (16x256 against 32x64 tiles, the sort folded in), so the
comparison with everything else held equal is p4B's own builder knob ``k_wave`` (``_DEFAULT_CFG['s1_kw']``): 2 as
delivered (two wave groups each take half of K, 4 waves a workgroup at tile_n 64), 1 (no K split, 2 waves) and 4
(8 waves). The copies differ from p4B/kernel.py in that one value only. Timed on AKLR's ruler (kernel time): stage 1
alone on buffers the prologue filled, and the whole three-launch call. Token counts beyond the lanes' 88-320 down to
16 and up to 512 (the prologue's limit) move the routes per expert (0.3 to 11) and with them the live m-blocks.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb  # noqa: E402

META = {"order": "structure__fused_moe_launch_count", "page": "moe/grouped_sorted_tokens.md", "statements": [3, 1]}
MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_"
       "topk11_inter_dim512/657d1f53cca5f5d9.json")
TOKENS = (16, 88, 176, 256, 320, 512)
# the delivered p4B (kw2) reads 45-48 dB at 88-320 tokens and 39 dB at 16 (outside the range it was built for);
# a variant must reach 40 dB or, where kw2 itself is below, kw2's own SNR less 1.5 dB, and kw2 at least 35 dB
SNR_FLOOR_DB = 40.0
VARIANTS = {"kw2": "p4B", "kw1": "p4B_kw1", "kw4": "p4B_kw4"}
NAMES = {"kw2": "stage 1 K split 2 waves-groups (4 waves)", "kw1": "stage 1 no K split (2 waves)",
         "kw4": "stage 1 K split 4 wave-groups (8 waves)"}


def run():
    import stages

    points, notes = [], []
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": t} for t in TOKENS]))
    mods = {key: kb.load_dir(HERE / folder) for key, folder in VARIANTS.items()}
    for case in task.cases:
        t = int(case.split("=")[1])
        place = {"op": "fused_moe", "n_experts": 513, "topk": 11, "model_dim": 4096, "inter_dim": 512,
                 "n_tokens": t, "ruler": "kernel time (AKLR)"}
        snr = {}
        for key, mod in mods.items():
            acc = kb.accuracy(task, mod.run, case)["out"]
            snr[key] = acc["snr_db"]
            notes.append(f"{case} {key} snr {acc['snr_db']:.1f} dB, max abs diff {acc['max_abs_diff']}")
        assert snr["kw2"] >= 35.0, (case, snr)
        for key in mods:
            assert snr[key] >= min(SNR_FLOOR_DB, snr["kw2"] - 1.5), (case, key, snr)
        call = task.kernel_call(case)
        st_ = {key: stages.p4b_stages(mod, call) for key, mod in mods.items()}
        arms = {f"s1 {key}": st_[key]["stage1"] for key in mods}
        arms["prologue"] = st_["kw2"]["prologue"]
        arms.update({f"call {key}": (lambda mod=mods[key]: mod.run(**call)) for key in ("kw2", "kw1")})
        if t == 256:
            arms["s1 kw2 again"] = arms["s1 kw2"]
        k = kb.time_arms(task, arms)
        in_range = 88 <= t <= 320
        for other in ("kw1", "kw4"):
            points.append(kb.point({**place, "part": "stage 1"}, k["s1 kw2"], k[f"s1 {other}"],
                                   labels=(NAMES["kw2"], NAMES[other]), original=t == 256, line=3))
            if f"call {other}" in k:
                points.append(kb.point({**place, "part": "whole call, 3 launches"}, k["call kw2"],
                                       k[f"call {other}"], labels=("p4B, " + NAMES["kw2"], "p4B, " + NAMES[other]),
                                       original=t == 256, line=3))
        # what folding the prologue into stage 1 could save at most, at token counts p4A does not serve
        points.append(kb.value(place, k["prologue"], what="p4B prologue (sort, quant, zero) alone", line=1))
        points.append(kb.value(place, [p / c * 100 for p, c in zip(k["prologue"], k["call kw2"])],
                               what="p4B prologue share of the call", unit="%", line=1))
        if t == 256:
            points.append(kb.point({**place, "part": "stage 1"}, k["s1 kw2"], k["s1 kw2 again"],
                                   labels=(NAMES["kw2"], NAMES["kw2"] + " (same arm)"), control=True, line=3))
        del st_
    return {"points": points, "notes": notes,
            "finding": "p4B stage 1 with k_wave 2 (delivered) against k_wave 1 and 4, all else equal, 16-512 tokens"}
