"""gemm/measurement.md, section "2. Arm order", lines 79, 85, 87 (evidence E5, E6, E8), on the ruler of the evidence.

E5/E6/E8 were read with a bench harness, not AKLR's graph timer: one process, three arms, each arm per rep run
6 warmup calls then 9 timed calls, the reading the median of the 9, the order fixed every rep. check_1 measures the
slot term on AKLR's graph timer; this check builds the bench ruler: per call a torch.cuda.Event pair around one
eager launch, no cache flush, the median of 9 after 6 warmup calls, all arms of a rep inside one kbcheck quiet
block (the pad and the background worker are stopped: the card is ours). Three arms are the SAME kernel on the same
tensors, so a gap between them is the order's. Orders: fixed A B C, fixed C B A, shuffled per rep.
This ruler is the statement's own and is built here only for that; it is not AKLR's ruler.
"""
import gc
import random
import statistics
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__02_2_arm_order", "page": "gemm/measurement.md", "statements": [79, 85, 87]}

ROOT = "/exp/aklr/aklr/plugins/aiter"
MOE = ROOT + "/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_num_local_tokens_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/bf632f3d14712f5c.json"
GEMM = ROOT + "/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"

PLACES = [
    (MOE, {"n_tokens": 2048}, {"op": "fused_moe", "model_dim": 4096, "n_experts": 32, "topk": 6, "inter_dim": 2048}),
    (GEMM, {"m": 8192}, {"op": "gemm", "n": 6288, "k": 7168, "dtype": "fp8_per_tensor"}),
    (GEMM, {"m": 320}, {"op": "gemm", "n": 6288, "k": 7168, "dtype": "fp8_per_tensor"}),
]


def bench(task, arms, order, reps=16, warmup=6, iters=9):
    """order: a list of labels, or None for a shuffle per rep. Rep -1 is discarded (the first pass)."""
    import torch
    out = {name: [] for name in arms}
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    with kb.card():
        for name in arms:
            arms[name]()
        torch.cuda.synchronize()
        gc.disable()
        try:
            for rep in range(-1, reps):
                seq = order or random.Random(f"bench:{rep}").sample(list(arms), k=len(arms))
                with kb.quiet():
                    for name in seq:
                        for _ in range(warmup):
                            arms[name]()
                        for start, end in events:
                            start.record(); arms[name](); end.record()
                        torch.cuda.synchronize()
                        if rep >= 0:
                            out[name].append(1000.0 * statistics.median(s.elapsed_time(e) for s, e in events))
        finally:
            gc.enable()
    return out


def run():
    points = []
    for template, workload, base in PLACES:
        task = kb.Task(kb.schema_text(template, workloads=[workload]))
        case = task.cases[0]
        kernel = kb.load_impl(template)
        place = {**base, **{k: int(v) for k, v in kb._case_axes(case).items()}, "ruler": "bench 6+9 median, events"}
        call = task.kernel_call(case)
        arms = {n: (lambda: kernel.run(**call)) for n in ("A", "B", "C")}
        res = {}
        for tag, order in (("fixed A B C", ["A", "B", "C"]), ("fixed C B A", ["C", "B", "A"]), ("shuffled", None)):
            res[tag] = {k: kb._at_case(v, case) for k, v in bench(task, arms, order).items()}
        lab = ("same kernel, slot 1 of fixed order", "same kernel, slot 3 (last) of fixed order")
        r = res["fixed A B C"]
        points.append(kb.point({**place, "order": "fixed A B C"}, r["A"], r["C"], labels=lab, claim="a", line=79))
        points.append(kb.point({**place, "order": "fixed A B C"}, r["A"], r["B"],
                               labels=("same kernel, slot 1 of fixed order", "same kernel, slot 2 of fixed order"),
                               claim=None, line=87))
        r = res["fixed C B A"]
        points.append(kb.point({**place, "order": "fixed C B A"}, r["C"], r["A"], labels=lab, claim="a", line=79))
        r = res["shuffled"]
        points.append(kb.point({**place, "order": "shuffled"}, r["A"], r["C"],
                               labels=("same kernel, arm A, shuffled", "same kernel, arm C, shuffled"),
                               claim="tie", line=85))
        points.append(kb.point({**place, "order": "shuffled"}, r["A"], r["B"],
                               labels=("same kernel, arm A, shuffled", "same kernel, arm B, shuffled"),
                               claim="tie", line=87, control=True))
    return {"points": points,
            "finding": "on the bench ruler of E5 (6 warmup + 9 event-timed eager calls, median, no flush), the slot "
                       "of three copies of one kernel in a fixed order against the same copies shuffled"}
