"""gemm/mainloop.md section 2, "The 8-wave pipeline (FP8 `_compile_dense_nt`)": correctness side, a bitwise
repetition gate.

line 124: "Every barrier is load-bearing. The kernel docstring says 'each guards a compiler-reorder race'. (E4)
... One barrier per phase can be enough if every refill still comes after all waves' reads of its slot and every read
after all waves' DMAs into it (E39)."
line 127: "N=3 gave bitwise-repeatable output ..., N>=4 raced (E5) ... the race was rare and tile-dependent (3 in
8000 repeats at BLOCK_M=128, none at BLOCK_M=256 even with no drain) (E48)."
line 159: "The prologue primes k=0 and k=1. When `K_ITERS == 2` the main loop is skipped, so the prologue's own wait
must drain what the epilogue reads." Checked at K = 256 and 384 (K_ITERS 2 and 3): SNR against the baseline and the
same repetition gate (the reference: fp32 torch on B un-shuffled).
line 132: "sweep the drain with a bitwise repetition gate, never with SNR alone."

On aiter's port of Turbo's 8-wave fp8 loop (w8/): each variant runs REPEATS times on the same inputs; a value per
variant counts outputs differing bitwise from the shipped kernel's output (wrong or nondeterministic), and the SNR of
the worst one is recorded beside it.
"""
import sys; sys.path.insert(0, "/exp")
import math
from pathlib import Path

import torch

import kbcheck as kb

META = {"order": "gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_", "page": "gemm/mainloop.md",
        "statements": [124, 127, 132, 159]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
HERE = Path(__file__).resolve().parent
REPEATS = 1000


def _snr(out, ref):
    a, b = out.double(), ref.double()
    noise = float(((a - b) ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(float((b * b).sum()) / noise)


def _gate(task, case, run, ref):
    call = task.kernel_call(case)
    bad, worst = 0, math.inf
    with kb.card():
        for _ in range(REPEATS):
            call["out"].fill_(float("nan"))
            run(**call)
            if not torch.equal(call["out"], ref):
                bad += 1
                worst = min(worst, _snr(call["out"], ref))
        torch.cuda.synchronize()
    return bad, worst


def run():
    w8 = kb.load_dir(HERE / "w8")
    points = []
    variants = []
    for n, k, m, bm in ((4096, 2048, 4096, 256), (4096, 2048, 4096, 128), (3072, 1536, 8192, 256)):
        loop_wait = 2 * (bm // 128) + 2
        for drain in (None, 0, 3, 4, 5, 6):
            variants.append(((n, k, m, bm), dict(drain=drain), 127))
        if (n, k, m, bm) == (4096, 2048, 4096, 256):
            for cut in ("s2r0", "s2r1", "s2r2", "mfma", "loop_end"):
                variants.append(((n, k, m, bm), dict(cut=cut), 124))
    tasks = {}
    for (n, k, m, bm), knobs, line in variants:
        if (n, k, m) not in tasks:
            task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
            call = task.kernel_call(task.cases[0])
            with kb.card():
                w8.run(**call)
                torch.cuda.synchronize()
            tasks[(n, k, m)] = (task, call["out"].clone())
        task, ref = tasks[(n, k, m)]
        bad, worst = _gate(task, task.cases[0], w8.make_run(block_m=bm, **knobs), ref)
        knob = (f"end-of-iteration drain vmcnt({knobs['drain']})" if "drain" in knobs and knobs["drain"] is not None
                else "no end-of-iteration drain (aiter 8-wave)" if "drain" in knobs
                else f"main-loop barrier '{knobs['cut']}' removed")
        place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m, "tile": f"{bm}x256", "variant": knob,
                 "loop_wait_vmcnt": 2 * (bm // 128) + 2}
        points.append(kb.value(place, [bad], what=f"outputs of {REPEATS} differing bitwise from the shipped kernel's",
                               unit="count", line=line, worst_snr_db=worst))
    # K_ITERS == 2 and 3: the main loop is skipped or runs once. The baseline has no tuned config at these K and
    # would JIT-build a CK module for many minutes, so the reference is fp32 torch on B un-shuffled (the inverse of
    # aiter's shuffle_weight (16, 16) for 1-byte types).
    for n, k, m in ((4096, 256, 2048), (4096, 384, 2048)):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        call = task.kernel_call(case)
        with kb.card():
            w8.run(**call)
            torch.cuda.synchronize()
        b = call["b"].view(torch.uint8).reshape(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)
        b = b.view(torch.float8_e4m3fn).float() * call["b_scale"].float().reshape(n, 1)
        a = call["a"].float() * call["a_scale"].float().reshape(m, 1)
        snr = _snr(call["out"].float(), a @ b.T)
        bad, worst = _gate(task, case, w8.run, call["out"].clone())
        place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m, "tile": "256x256", "k_iters": k // 128}
        points.append(kb.value(place, [snr], what="SNR against an fp32 torch reference (dB)", unit="dB", line=159))
        points.append(kb.value(place, [bad], what=f"outputs of {REPEATS} differing bitwise from the first",
                               unit="count", line=159))
    return {"points": points, "finding": "bitwise repetition gate per drain depth and per removed barrier"}
