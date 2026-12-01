"""Candidate text for moe/grouped_sorted_tokens.md, 'Launches around the two GEMM stages, 513 experts, inter dim 512'
(order structure__fused_moe_launch_count, statements 1 and 2; no evidence ids, the lanes' single readings):

1. "On the fused MoE with 513 experts, top-k 11, model dim 4096, inter dim 512 at 88-320 tokens, two launches (stage 1
   doing the route sort and the quantization of its rows in every workgroup and zeroing the output in its last
   workgroups, then stage 2; /shared/ab_kernels/p4A) are faster than three (a prologue for sort, quantization and
   zeroing, then the two stages; /shared/ab_kernels/p4B) by about the prologue's time: 257.7 against 269.3 us at
   256 tokens."
2. "Both stages already read each weight byte once at the measured HBM rate (the call's bytes, about 1.7 GB at 256
   tokens, at 6.5 TB/s are 263 us): the only headroom is the small launches and anything that delays the first
   weight load."

Arms (copies of the lanes' kernels in this folder): p4A whole, p4B whole, each of their launches alone on buffers
the previous launches filled (stages.py), p4A with an empty kernel launched between its two stages, and a read-only
Triton kernel over w1 (hbm_read.py) for the HBM rate. Two rulers: AKLR's (sum of the call's kernel durations,
kbcheck.time_arms) and wall time of the call in a graph (wall.py), because AKLR's leaves out the time between
launches, which is what a launch count changes.
"""
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb  # noqa: E402

META = {"order": "structure__fused_moe_launch_count", "page": "moe/grouped_sorted_tokens.md", "statements": [1, 2]}
MOE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_shuffled_16x16_model_dim4096_n_experts513_"
       "topk11_inter_dim512/657d1f53cca5f5d9.json")
TOKENS = (88, 176, 256, 320)  # p4A serves 88, 176-256 in steps of 16, 288, 320 and raises elsewhere
A_LABEL = "2 launches: sort+quant+zero folded into stage 1 (p4A)"
B_LABEL = "3 launches: prologue, stage 1, stage 2 (p4B)"
SNR_FLOOR_DB = 40.0  # both lanes' kernels read 45-48 dB against the baseline at 256 tokens


def _bytes_read(call):
    """Weight and scale bytes of the experts the routes touch: what each stage must read from HBM once."""
    touched = call["topk_ids"].unique().numel()
    per_expert = {name: call[name].numel() * call[name].element_size() // call[name].shape[0]
                  for name in ("w1", "w1_scale", "w2", "w2_scale")}
    s1 = touched * (per_expert["w1"] + per_expert["w1_scale"])
    s2 = touched * (per_expert["w2"] + per_expert["w2_scale"])
    return touched, s1, s2


def run():
    import stages
    import wall
    import hbm_read

    points, notes = [], []
    task = kb.Task(kb.schema_text(MOE, workloads=[{"n_tokens": t} for t in TOKENS]))
    A = kb.load_dir(HERE / "p4A")
    B = kb.load_dir(HERE / "p4B")
    empty = wall.empty_launch()
    for case in task.cases:
        t = int(case.split("=")[1])
        place = {"op": "fused_moe", "n_experts": 513, "topk": 11, "model_dim": 4096, "inter_dim": 512,
                 "n_tokens": t}
        for label, mod in (("p4A", A), ("p4B", B)):
            acc = kb.accuracy(task, mod.run, case)["out"]
            notes.append(f"{case} {label} snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] >= SNR_FLOOR_DB, (case, label, acc)
        call = task.kernel_call(case)
        sa, sb = stages.p4a_stages(A, call), stages.p4b_stages(B, call)
        touched, s1_bytes, s2_bytes = _bytes_read(call)

        def a_with_gap(sa=sa):
            sa["stage1"]()
            empty()
            sa["stage2"]()

        arms = {"A": lambda: A.run(**call), "B": lambda: B.run(**call),
                "A1": sa["stage1"], "A2": sa["stage2"], "Bp": sb["prologue"], "B1": sb["stage1"], "B2": sb["stage2"], "A+empty": a_with_gap}
        if t == 256:
            arms["A again"] = arms["A"]
            arms["read"] = hbm_read.reader(call["w1"], 32768, 2048, 4)
            arms["read w2"] = hbm_read.reader(call["w2"], 32768, 2048, 4)
        k = kb.time_arms(task, arms)
        w = wall.time_wall({"A": arms["A"], "B": arms["B"], "A+empty": a_with_gap,
                            **({"A again": arms["A"]} if t == 256 else {})})
        orig = t == 256
        # statement 1: two launches faster than three, on both rulers
        points.append(kb.point({**place, "ruler": "kernel time (AKLR)"}, k["A"], k["B"], labels=(A_LABEL, B_LABEL),
                               claim="a", original=orig, line=1))
        points.append(kb.point({**place, "ruler": "wall time in graph"}, w["A"], w["B"], labels=(A_LABEL, B_LABEL),
                               claim="a", original=orig, line=1))
        # 'by about the prologue's time': B - A per round against the prologue's own kernel time
        gap = [b - a for a, b in zip(k["A"], k["B"])]
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, gap, what="p4B minus p4A (us)",
                               claimed=st.median(k["Bp"]), tolerance_pct=50.0, line=1, original=orig))
        wgap = [b - a for a, b in zip(w["A"], w["B"])]
        points.append(kb.value({**place, "ruler": "wall time in graph"}, wgap, what="p4B minus p4A (us)",
                               claimed=st.median(k["Bp"]), tolerance_pct=50.0, line=1, original=orig))
        for name, what in (("Bp", "p4B prologue alone"), ("B1", "p4B stage 1 alone"), ("B2", "p4B stage 2 alone"),
                           ("A1", "p4A stage 1 (with sort, quant, zero) alone"), ("A2", "p4A stage 2 alone")):
            points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, k[name], what=what, line=1))
        # the stages compared like for like: the work stage 1 of p4A absorbs, against p4B's prologue + stage 1
        points.append(kb.point({**place, "ruler": "kernel time (AKLR)", "part": "stage 1"}, k["A1"],
                               [p + s for p, s in zip(k["Bp"], k["B1"])],
                               labels=("p4A stage 1, sort+quant folded", "p4B prologue + stage 1, summed"),
                               line=1))
        points.append(kb.point({**place, "ruler": "kernel time (AKLR)", "part": "stage 2"}, k["A2"], k["B2"],
                               labels=("p4A stage 2, 16x256 tiles", "p4B stage 2, aiter 32x128 tiles"), line=1))
        # the cost of one more launch boundary: p4A with an empty kernel between its stages, wall clock
        points.append(kb.point({**place, "ruler": "wall time in graph"}, w["A"], w["A+empty"],
                               labels=("p4A, 2 launches", "p4A + an empty launch between the stages"), line=1))
        points.append(kb.point({**place, "ruler": "kernel time (AKLR)"}, k["A"], k["A+empty"],
                               labels=("p4A, 2 launches", "p4A + an empty launch between the stages"), line=1))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"},
                               [y - x for x, y in zip(k["A"], k["A+empty"])],
                               what="an empty launch added between p4A's stages (us)", line=1))
        points.append(kb.value({**place, "ruler": "wall time in graph"},
                               [y - x for x, y in zip(w["A"], w["A+empty"])],
                               what="an empty launch added between p4A's stages (us)", line=1))
        points.append(kb.value({**place, "ruler": "wall minus kernel time"},
                               [x - y for x, y in zip(w["A"], k["A"])], what="p4A wall - kernel time (us)", line=1))
        points.append(kb.value({**place, "ruler": "wall minus kernel time"},
                               [x - y for x, y in zip(w["B"], k["B"])], what="p4B wall - kernel time (us)", line=1))
        # statement 2: bytes and rates
        total = s1_bytes + s2_bytes
        points.append(kb.value(place, [total / 1e9], what=f"weight+scale bytes of the {touched} touched experts",
                               unit="GB", claimed=1.7 if orig else None, line=2, original=orig))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, [total / x / 1e6 for x in k["A"]],
                               what="p4A whole call, bytes / time", unit="TB/s", claimed=6.5, line=2, original=orig))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, [s1_bytes / x / 1e6 for x in k["A1"]],
                               what="p4A stage 1, bytes / time", unit="TB/s", claimed=6.5, line=2))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, [s2_bytes / x / 1e6 for x in k["A2"]],
                               what="p4A stage 2, bytes / time", unit="TB/s", claimed=6.5, line=2))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, [s1_bytes / x / 1e6 for x in k["B1"]],
                               what="p4B stage 1, bytes / time", unit="TB/s", claimed=6.5, line=2))
        points.append(kb.value({**place, "ruler": "kernel time (AKLR)"}, [s2_bytes / x / 1e6 for x in k["B2"]],
                               what="p4B stage 2, bytes / time", unit="TB/s", claimed=6.5, line=2))
        if t == 256:
            wbytes = call["w1"].numel() * call["w1"].element_size()
            points.append(kb.value({"op": "hbm_read", "bytes": wbytes, "ruler": "kernel time (AKLR)"},
                                   [wbytes / x / 1e6 for x in k["read"]],
                                   what="read-only Triton kernel over w1, bytes / time", unit="TB/s", claimed=6.5,
                                   line=2))
            wbytes = call["w2"].numel() * call["w2"].element_size()
            points.append(kb.value({"op": "hbm_read", "bytes": wbytes, "ruler": "kernel time (AKLR)"},
                                   [wbytes / x / 1e6 for x in k["read w2"]],
                                   what="read-only Triton kernel over w2, bytes / time", unit="TB/s", claimed=6.5,
                                   line=2))
            points.append(kb.point({**place, "ruler": "kernel time (AKLR)"}, k["A"], k["A again"],
                                   labels=("p4A", "p4A (same arm)"), control=True, line=1))
            points.append(kb.point({**place, "ruler": "wall time in graph"}, w["A"], w["A again"],
                                   labels=("p4A", "p4A (same arm)"), control=True, line=1))
        del sa, sb
    return {"points": points, "notes": notes,
            "finding": "p4A (2 launches) vs p4B (3) on kernel-time and wall-time rulers at 88-320 tokens, with each "
                       "launch timed alone and the achieved weight-read rate against a read-only kernel"}
