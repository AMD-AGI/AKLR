"""moe/grouped_tile_pricing.md line 160 (E29, E30, E31), the part a measurement here can decide:
"(field, E31) on the per-kernel CUDA-graph timer ... a second launch after a dense GEMM cost ~4 us"
(E31: bf16 dense GEMM N=3584, K=7168, a one-workgroup second kernel took 4.12 us and m=7 from 10.48 to 14.43 us).

The GEMM is aiter's (the baseline at that shape; E31's own kernel is not on this machine). Arms: the GEMM alone;
the GEMM then a one-workgroup Triton kernel that stores one word; the GEMM then a 256-workgroup Triton kernel
(one word each), the size of a "second launch of smaller tiles" grid. The added time is read per round as the
paired difference. The ruler sums the kernel durations of the call's kernels (AKLR's graph timer), so what a
second launch costs on it is that kernel's own duration, not a gap between kernels.
E29/E30 (moving / peeling boundary tiles of Turbo's grouped GEMMs) need those kernels: not measured here.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha",
        "page": "moe/grouped_tile_pricing.md", "statements": [160]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = [  # (n, k, [m...]); the first is E31's place
    (3584, 7168, [7, 256, 4096]),
    (1024, 512, [1]),
]


def _kernels():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _one_word(p):
        tl.store(p + tl.program_id(0), 1.0)

    buf = torch.zeros(1024, dtype=torch.float32, device="cuda")
    return (lambda: _one_word[(1,)](buf)), (lambda: _one_word[(256,)](buf))


def run():
    points = []
    one, wide = _kernels()
    for n, k, ms in SHAPES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        fn = task.contract.baseline.baseline
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            call = task.api_call(case)
            arms = {
                "gemm alone": lambda: fn(**call),
                "gemm alone (control)": lambda: fn(**call),
                "gemm + 1-workgroup kernel": lambda: (fn(**call), one()),
                "gemm + 256-workgroup kernel": lambda: (fn(**call), wide()),
            }
            t = kb.time_arms(task, arms, rounds=16)
            t = {name: kb._at_case(v, case) for name, v in t.items()}
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            orig = (n, k, m) == (3584, 7168, 7)
            points.append(kb.point(place, t["gemm alone"], t["gemm alone (control)"],
                                   labels=("gemm alone", "gemm alone (control)"), control=True, line=160))
            for name, wg in (("gemm + 1-workgroup kernel", 1), ("gemm + 256-workgroup kernel", 256)):
                points.append(kb.point(place, t["gemm alone"], t[name], labels=("gemm alone", name),
                                       claim="a", original=orig and wg == 1, line=160))
                diff = kb._at_case([b - a for a, b in zip(t["gemm alone"], t[name])], case)
                points.append(kb.value({**place, "second_kernel_workgroups": wg}, diff,
                                       what=f"us added by a second {wg}-workgroup kernel after the GEMM",
                                       claimed=4.12 if wg == 1 else None, original=orig and wg == 1, line=160))
    return {"points": points,
            "finding": "a second tiny launch after a dense GEMM adds its own kernel duration on the per-kernel "
                       "graph ruler; see the value points for the microseconds"}
