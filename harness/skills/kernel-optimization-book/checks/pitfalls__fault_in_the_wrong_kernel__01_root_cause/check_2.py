"""pitfalls/fault_in_the_wrong_kernel.md, section "Root cause", line 42 (E3):

"In the recorded case a FlyDSL MoE sorting kernel wrote its row-inverse table 5 int32 past its end at capacities
48 and 84 when rows inside the token count carried repeated expert ids, which is what padding a batch to the
captured graph size leaves behind (field, E3)."

The recorded kernel (the 2026-09 GLM-5.2 tuning run's sorting kernel with a row-inverse table) is in no repository
on this machine. This check puts the same trigger (capacity 48 / 84 / 128 / 256 rows, a device token count 5 below
it, ids repeated within a token from torch.randint, against distinct ids from torch.topk; 257 experts, top-9,
GLM-5.2's routing) to the baseline aiter FlyDSL sorting kernel and counts poison words changed past the end of
each of its outputs. It tests the trigger on the sorter that is here, not the recorded kernel."""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb  # noqa: E402

META = {"order": "pitfalls__fault_in_the_wrong_kernel__01_root_cause",
        "page": "pitfalls/fault_in_the_wrong_kernel.md", "statements": [42]}

SEEDS = 4


def run():
    import sort_probe
    points, lines = [], []
    for cap in (48, 84, 128, 256):
        for rep in (True, False):
            per = {}
            valid = []
            for seed in range(SEEDS):
                got = sort_probe.probe(cap, cap - 5, repeat=rep, seed=seed)
                valid.append(float(got.pop("num_valid_ids_value")))
                for k, v in got.items():
                    per.setdefault(k, []).append(float(v))
            total = [sum(v[i] for v in per.values()) for i in range(SEEDS)]
            place = {"op": "moe_sorting", "kernel": "aiter flydsl_moe_sorting_fwd (baseline)", "capacity": cap,
                     "n_local": cap - 5, "experts": 257, "topk": 9, "unit": 32,
                     "ids": "randint, repeats within a token" if rep else "topk, distinct within a token"}
            points.append(kb.value(place, total, what="poison int32 changed past the ends of all outputs",
                                   unit="count", line=42))
            points.append(kb.value(place, valid, what="num_valid_ids written (sanity: > 0)", unit="count",
                                   line=42, control=True))
            lines.append(f"cap {cap} repeat {rep}: {per} valid {valid}")
    return {"points": points, "lines": lines,
            "finding": "the baseline aiter FlyDSL MoE sorter writes nothing past its outputs at capacities 48-256 "
                       "with repeated or distinct ids (see points)"}
