"""moe/grouped_tile_pricing.md §2 "Waves per SIMD: decide per layout", line 89 (E10, E11, E37):
"The 8-wave NT barriers that look removable are load-bearing for speed. On MXFP8 NT the pre-MFMA rendezvous added no
ordering the gates could see (the barrier after the MFMAs guards LDS reuse), but it kept the waves' MFMA bursts in
phase; without it they drift and contend for issue and LDS. ... removing the pre-MFMA rendezvous barriers was 3.3%
slower overall (2.6-6.9% on all 8 NT configs), removing a steady-state barrier 6.1% ..."

The Turbo MXFP8 NT kernel of E10/E11 is not on this machine. The general relation (in an 8-wave fp8 NT main loop, a
rendezvous that orders nothing the output can see still pays for speed) is measured on the 8-wave ping-pong kernel of
the delivered gemm_a8w8 c8b27d9562fb0f36 (512 threads, 2 waves per SIMD, s_setprio around each of the 4 MFMA clusters
of a K step, 8 s_barrier per K step: one before each cluster, after its LDS reads and fill issue, and one after each
cluster). w8/ is the delivered 8-wave kernel at every m; w8nobar/ is the same with the s_barrier after each MFMA
cluster removed (8 -> 4 per K step, the s_setprio kept); w8nopre/ has instead the two bare s_barrier before the
second and third MFMA cluster of a steady-state K step removed (8 -> 6; the two that also wait on lgkmcnt / vmcnt
kept). A variant's output must equal w8's bit for bit on 4 repeated calls at a place before it is timed there; a
variant that fails is recorded as a value (calls of 4 that differ) and not timed. That is the only ordering gate.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__02_2_waves_per_simd_decide_per_layout",
        "page": "moe/grouped_tile_pricing.md", "statements": [89]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
SHAPES = {(6288, 7168): [2048, 4096, 8192], (6144, 1024): [4096], (2048, 7168): [16384]}
LB = "8-wave ping-pong, 8 s_barrier per K step (rendezvous before and after each MFMA cluster)"
VARIANTS = {"w8nobar": "8-wave ping-pong, 4 s_barrier per K step (post-MFMA rendezvous removed)",
            "w8nopre": "8-wave ping-pong, 6 s_barrier per K step (2 bare pre-MFMA rendezvous removed)"}


def run():
    import torch
    points, gate = [], {}
    w8 = kb.load_dir(os.path.join(HERE, "w8"))
    var = {name: kb.load_dir(os.path.join(HERE, name)) for name in VARIANTS}
    for (n, k), ms in SHAPES.items():
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m}
            print(n, k, case, "w8", kb.accuracy(task, w8.run, case), flush=True)
            call = task.kernel_call(case)
            out_name = task.output_names()[0]
            arms = {"w8": w8.run}
            for name, kern in var.items():
                with kb.card():
                    w8.run(**call)
                    torch.cuda.synchronize()
                    ref = call[out_name].clone()
                    diffs = []
                    for _ in range(4):
                        call[out_name].zero_()
                        kern.run(**call)
                        torch.cuda.synchronize()
                        diffs.append(float((call[out_name].float() - ref.float()).abs().max()))
                gate[f"n{n},k{k},{case},{name}"] = diffs
                print(n, k, case, name, "max |out - w8 out| per call:", diffs, flush=True)
                if any(d != 0.0 for d in diffs):
                    points.append(kb.value(place, [float(sum(d != 0.0 for d in diffs))], unit="count", line=89,
                                           what=f"{VARIANTS[name]}: calls of 4 whose output differs from the 8-barrier kernel's"))
                else:
                    arms[name] = kern.run
            control = (n, k, m) == (6288, 7168, 4096)
            if control:
                arms["w8_again"] = w8.run
            if len(arms) > 1:
                t = kb.time_kernels(task, case, arms)
                for name in VARIANTS:
                    if name in t:
                        points.append(kb.point(place, t["w8"], t[name], labels=(LB, VARIANTS[name]), claim="a",
                                               original=False, line=89))
                if control:
                    points.append(kb.point(place, t["w8"], t["w8_again"], labels=(LB, LB + " (again)"),
                                           control=True, line=89))
    return {"points": points, "bitwise_gate_max_abs_diff": gate,
            "finding": "rendezvous barriers of a delivered 8-wave fp8 NT ping-pong GEMM, removed, against kept"}
