"""gemm/measurement.md §6 "Apparatus traps", line 151 (E20, E37):
"Operands made outside the real path change GEMM time. All-zero operands ran 155 us against 205 us on real data,
same build and shape. Values alone can make a gap that size on a power-capped card: on hipBLASLt 4096x4096x32768
GEMMs, zeros or a constant in place of randn cut time 28% in fp8 and 14% in bf16 as board power fell below the cap
and sclk rose, while five allocation histories moved the bf16 GEMM by at most 0.5%."

Arms at each place, all on one time_arms call (paired rounds): the GEMM on AKLR's timing inputs ("real data"), on a
clone of them (same values, another allocation: the placement control), on all-zero operands of the same shapes,
and (bf16 hipBLASLt place) on a constant 1.0. Scales of the fp8 kernels are kept real; only a and b are replaced.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__06_6_apparatus_traps", "page": "gemm/measurement.md", "statements": [151]}
LINE = 151
BF16_T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json"
BF16_SMALL_T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
FP8_T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k8192/d9ecfacca235649e.json"


def _variants(call, names=("a", "b"), const=False):
    import torch
    clone = dict(call); zero = dict(call)
    for n in names:
        clone[n] = call[n].clone()
        zero[n] = torch.zeros_like(call[n])
        for attr in ("is_shuffled",):
            if hasattr(call[n], attr):
                setattr(clone[n], attr, getattr(call[n], attr)); setattr(zero[n], attr, getattr(call[n], attr))
    out = {"real": call, "real_clone": clone, "zeros": zero}
    if const:
        c = dict(call)
        for n in names:
            c[n] = torch.full_like(call[n], 1.0)
        out["const1"] = c
    return out


def _points(place, times, original, extra_claims=()):
    pts = [kb.point(place, times["real"], times["zeros"], labels=("real data", "all-zero a,b"), claim="b",
                    original=original, line=LINE),
           kb.point(place, times["real"], times["real_clone"], labels=("real data", "real data, cloned (other allocation)"),
                    claim="tie", original=original, line=LINE)]
    if "const1" in times:
        pts.append(kb.point(place, times["real"], times["const1"], labels=("real data", "constant 1.0 a,b"),
                            claim="b", original=original, line=LINE))
    return pts


def run():
    import torch
    points = []
    # 1) hipBLASLt torch.mm bf16 and torch._scaled_mm fp8 at 4096x4096x32768 (E37's place), on own tensors
    task = kb.Task(kb.schema_text(BF16_T, workloads=[{"m": 256}]))
    M = N = 4096; K = 32768
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
    sets = {"real": (a, b), "real_clone": (a.clone(), b.clone()), "zeros": (torch.zeros_like(a), torch.zeros_like(b)),
            "const1": (torch.full_like(a, 1.0), torch.full_like(b, 1.0))}
    outb = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    arms = {k: (lambda x=x, y=y: torch.mm(x, y.t(), out=outb)) for k, (x, y) in sets.items()}
    times = kb.time_arms(task, arms)
    place = {"op": "gemm", "m": M, "n": N, "k": K, "dtype": "bf16", "kernel": "hipBLASLt torch.mm"}
    points += _points(place, times, True)
    points.append(kb.point(place, times["real"], times["real"], labels=("real data", "real data (same arm)"),
                           control=True, line=LINE))
    f8 = torch.float8_e4m3fn
    sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
    a8, b8 = (a * 0.5).to(f8), (b * 0.5).to(f8)
    sets8 = {"real": (a8, b8), "real_clone": (a8.clone(), b8.clone()), "zeros": (torch.zeros_like(a8), torch.zeros_like(b8)),
             "const1": (torch.full_like(a, 1.0).to(f8), torch.full_like(b, 1.0).to(f8))}
    arms8 = {k: (lambda x=x, y=y: torch._scaled_mm(x, y.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
             for k, (x, y) in sets8.items()}
    times = kb.time_arms(task, arms8)
    points += _points({"op": "gemm", "m": M, "n": N, "k": K, "dtype": "fp8", "kernel": "hipBLASLt torch._scaled_mm"},
                      times, True)
    del a, b, sets, a8, b8, sets8
    torch.cuda.empty_cache()

    # 2) delivered FlyDSL bf16 GEMM n6144 k16384 at m=4096 (compute-bound) and m=512; m=16 (memory-bound) kernel
    for tmpl, ms in ((BF16_T, (512, 4096)), (BF16_SMALL_T, (16,))):
        kern = kb.load_impl(tmpl)
        task = kb.Task(kb.schema_text(tmpl, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            call = task.kernel_call(case)
            var = _variants(call)
            acc = kb.accuracy(task, kern.run, case)["out"]["snr_db"]
            assert acc > 30, acc
            arms = {k: (lambda c=c: kern.run(**c)) for k, c in var.items()}
            times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
            points += _points({"op": "gemm", "m": m, "n": 6144, "k": 16384, "dtype": "bf16",
                               "kernel": "FlyDSL delivered " + tmpl.split("/")[-1][:8]}, times, False)
        del kern
    torch.cuda.empty_cache()

    # 3) delivered FlyDSL fp8 blockwise-scaled GEMM n4096 k8192 at m=4096
    kern = kb.load_impl(FP8_T)
    task = kb.Task(kb.schema_text(FP8_T, workloads=[{"m": 4096}]))
    case = task.cases[0]
    acc = kb.accuracy(task, kern.run, case)["out"]["snr_db"]
    assert acc > 20, acc
    call = task.kernel_call(case)
    var = _variants(call)
    arms = {k: (lambda c=c: kern.run(**c)) for k, c in var.items()}
    times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
    points += _points({"op": "gemm", "m": 4096, "n": 4096, "k": 8192, "dtype": "fp8 blockscale",
                       "kernel": "FlyDSL delivered d9ecfacc"}, times, False)
    return {"points": points, "finding": "zeros/constant vs real-data operands, with a cloned-allocation control, "
                                         "on hipBLASLt bf16/fp8 4096x4096x32768 and delivered FlyDSL GEMMs"}
