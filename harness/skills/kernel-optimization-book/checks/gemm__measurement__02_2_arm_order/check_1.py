"""gemm/measurement.md, section "2. Arm order", lines 79, 85, 87 (evidence E5, E6, E8).

  79: "One process, three or more arms: shuffle the arm order randomly every rep. On a power-capped card the slot
       an arm runs in changes its clock: (E5) on a grouped GEMM the last slot read +1.3% ... reversing the order
       moved the 'gain' onto the unmodified arm. ... Never park the candidate last by habit, and discard the first
       pass."
  85: "Shuffling (... the A-vs-A pair read +2.2% / -1.9% with stable signs until the order was shuffled (E6))
       removes it."
  87: "Add an inert arm ... (E8) an identical pair read +1.11% in the same batch where a candidate read +0.78%."

The E5/E6/E8 kernels (gpt-oss-20b grouped FP8 / MXFP4 training GEMMs) are not on this machine. The relation is a
general one (does the slot of an arm in a fixed per-round order move its reading?), measured here on delivered
kernels: three arms that are the SAME kernel on the same tensors, so any gap between them is the order's.

Rulers: 'shuffled' is kb.time_arms (AKLR graph timer, order shuffled per round). 'fixed' / 'reversed' is the same
timer and the same round structure (one quiet block per round, the first round discarded, 3 warmup calls) with the
order held fixed every round: A B C, or C B A. Places: a fused MoE (FP8 blockscale, FlyDSL) at 2048 and 1 tokens,
an FP8 per-tensor GEMM n=6288 k=7168 at m=8192 and m=320 (compute-bound and power-heavy against latency-bound).
"""
import gc
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__02_2_arm_order", "page": "gemm/measurement.md", "statements": [79, 85, 87]}

ROOT = "/exp/aklr/aklr/plugins/aiter"
MOE = ROOT + "/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_num_local_tokens_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/bf632f3d14712f5c.json"
MOE_SMALL = ROOT + "/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/b0d4e3a0da5b11ef.json"
GEMM = ROOT + "/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"

PLACES = [  # (template, workload, place without the varying axis)
    (MOE, {"n_tokens": 2048}, {"op": "fused_moe", "model_dim": 4096, "n_experts": 32, "topk": 6, "inter_dim": 2048}),
    (MOE_SMALL, {"n_tokens": 1}, {"op": "fused_moe", "model_dim": 4096, "n_experts": 32, "topk": 6, "inter_dim": 2048}),
    (GEMM, {"m": 8192}, {"op": "gemm", "n": 6288, "k": 7168, "dtype": "fp8_per_tensor"}),
    (GEMM, {"m": 320}, {"op": "gemm", "n": 6288, "k": 7168, "dtype": "fp8_per_tensor"}),
]


def fixed_order(task, arms, order, rounds=16, warmup=3):
    """kb.time_arms with the order held fixed every round instead of shuffled (same timer, same blocks)."""
    out = {name: [] for name in arms}
    with kb.card():
        clock = task.clock()
        for name in arms:
            for _ in range(warmup):
                arms[name]()
        clock.synchronize()
        gc.disable()
        try:
            with kb.quiet():
                clock.graph_reading(arms[order[0]])
            for index in range(-1, rounds):
                with kb.quiet():
                    for name in order:
                        ms = clock.graph_reading(arms[name])
                        if index >= 0:
                            out[name].append(ms * 1000.0)
        finally:
            gc.enable()
    return out


def run():
    points = []
    notes = []
    for template, workload, base in PLACES:
        task = kb.Task(kb.schema_text(template, workloads=[workload]))
        case = task.cases[0]
        kernel = kb.load_impl(template)
        acc = kb.accuracy(task, kernel.run, case)
        notes.append(f"{case}: {acc}")
        place = {**base, **kb._case_axes(case)}
        place = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in place.items()}
        call = task.kernel_call(case)
        arms = {n: (lambda: kernel.run(**call)) for n in ("A", "B", "C")}

        fwd = {k: kb._at_case(v, case) for k, v in fixed_order(task, arms, ["A", "B", "C"]).items()}
        rev = {k: kb._at_case(v, case) for k, v in fixed_order(task, arms, ["C", "B", "A"]).items()}
        shf = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
        shf = {k: kb._at_case(v, case) for k, v in shf.items()}

        lab = ("same kernel, slot 1 of fixed order", "same kernel, slot 3 (last) of fixed order")
        points.append(kb.point({**place, "order": "fixed A B C"}, fwd["A"], fwd["C"], labels=lab,
                               claim="a", line=79))
        points.append(kb.point({**place, "order": "fixed C B A"}, rev["C"], rev["A"], labels=lab,
                               claim="a", line=79))
        points.append(kb.point({**place, "order": "fixed A B C"}, fwd["A"], fwd["B"],
                               labels=("same kernel, slot 1 of fixed order", "same kernel, slot 2 of fixed order"),
                               claim=None, line=87))
        points.append(kb.point({**place, "order": "shuffled"}, shf["A"], shf["C"],
                               labels=("same kernel, arm A, shuffled", "same kernel, arm C, shuffled"),
                               claim="tie", line=85))
        points.append(kb.point({**place, "order": "shuffled"}, shf["A"], shf["B"],
                               labels=("same kernel, arm A, shuffled", "same kernel, arm B, shuffled"),
                               claim="tie", line=87, control=True))
    return {"points": points, "accuracy": notes,
            "finding": "gaps between three copies of one kernel under a fixed per-round order (slot 1 vs last) "
                       "against the same copies shuffled"}
