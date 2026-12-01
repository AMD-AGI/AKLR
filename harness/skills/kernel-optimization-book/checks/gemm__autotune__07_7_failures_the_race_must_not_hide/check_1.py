"""gemm/autotune.md, section 7, line 195 (unmarked, no evidence id):
"Check a configuration's LDS bytes against 160 KiB before timing it. Depending on the toolchain, one over the
limit may fail only at launch, without an exception, and leave the output unwritten (the signature: LLVM's
`local memory (N) exceeds limit` on stderr, `hipErrorIllegalState` at launch)."

Kernel: the delivered FlyDSL bf16 GEMM aiter gemm_n1024_k7168/339a1e8f35d37e20 (K-split wave ring), m=64. Its
m=64 configuration (W=4 waves, TN=16, R=6 ring slots) takes 96 KiB of LDS. lds_ring/kernel.py is a copy with the
builder's own `assert W * WAVE_BYTES <= LDS_BYTES` lifted, so W and R can be set to 160 KiB exactly (8,16,5),
168 KiB (7,16,6) and 192 KiB (8,16,6). Per configuration the check reads: the LDS bytes, the device limit, whether
run() raised, whether the C++ stderr carried 'exceeds limit', hipGetLastError right after the call, the fraction
of a NaN-prefilled output left unwritten, the SNR against the baseline on AKLR's own (torch.empty) output, and
what AKLR's graph ruler reads for it beside the delivered configuration."""
import ctypes
import math
import os
import sys
import tempfile
from pathlib import Path

# a fresh FlyDSL compile cache, so the over-limit build runs (and prints LLVM's message) in every run
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb_lds_flydsl_")
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__autotune__07_7_failures_the_race_must_not_hide", "page": "gemm/autotune.md",
        "statements": [195]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
CONFIGS = {"ring W4 R6 (96 KiB LDS)": (4, 16, 6), "ring W8 R5 (160 KiB LDS)": (8, 16, 5),
           "ring W7 R6 (168 KiB LDS)": (7, 16, 6), "ring W8 R6 (192 KiB LDS)": (8, 16, 6)}


def _hip():
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            lib = ctypes.CDLL(name)
            lib.hipGetLastError.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    import torch
    lib = ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "libamdhip64.so"))
    lib.hipGetLastError.restype = ctypes.c_int
    return lib


def _call_capturing_stderr(fn):
    """Run fn with fd 2 redirected to a file: returns (exception repr or None, stderr text)."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as f:
        os.dup2(f.fileno(), 2)
        err = None
        try:
            fn()
        except Exception as e:  # what a race's `except Exception` would see
            err = repr(e)[:200]
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
        f.seek(0)
        return err, f.read().decode(errors="replace")


def run():
    import torch
    hip = _hip()
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    case = task.cases[0]
    m = int(kb._case_axes(case)["m"])
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block
    points, notes = [], []
    base = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "dtype": "bf16", "kernel": "flydsl K-split wave ring",
            "flydsl": __import__("flydsl").__version__}
    points.append(kb.value(dict(base, what="device"), kb._at_case([float(limit)], case),
                           what="LDS bytes per workgroup the device allows", claimed=160 * 1024, unit="bytes",
                           tolerance_pct=0.0, line=195))
    mods = {}
    for label, (W, TN, R) in CONFIGS.items():
        mod = kb.load_dir(HERE / "lds_ring")
        mod._SKW_CONFIG[64] = (W, TN, R, 16, None, 1)
        mods[label] = mod
        lds = mod.lds_bytes(64, W, TN, R)
        place = dict(base, config=label, lds_bytes=lds, over_limit=lds > limit)
        torch.cuda.synchronize()
        hip.hipGetLastError()  # start clean
        call = task.kernel_call(case)
        out_name = task.output_names()[0]
        call[out_name].fill_(float("nan"))
        torch.cuda.synchronize()
        err, text = _call_capturing_stderr(lambda: (mod.run(**call), torch.cuda.synchronize()))
        last = hip.hipGetLastError()
        unwritten = call[out_name].isnan().float().mean().item()
        try:  # AKLR's accuracy path: its first torch op after the failed launch is where the error surfaces
            acc = kb.accuracy(task, mod.run, case)[out_name]
            acc_raised = 0
        except Exception:
            acc, acc_raised = {}, 1
        hip.hipGetLastError()
        torch.cuda.synchronize()
        snr = acc.get("snr_db", float("nan"))
        snr = 999.0 if snr == math.inf else snr
        at = lambda v: kb._at_case([float(v)], case)
        points += [
            kb.value(place, at(lds), what="LDS bytes of the configuration", unit="bytes", line=195),
            kb.value(place, at(err is not None), what="run() raised an exception (1/0)", unit="flag", line=195),
            kb.value(place, at("exceeds limit" in text), what="stderr carried 'local memory (N) exceeds limit' (1/0)",
                     unit="flag", line=195),
            kb.value(place, at(last), what="hipGetLastError right after the call (0 = success, 401 = IllegalState)",
                     unit="code", line=195),
            kb.value(place, at(unwritten), what="fraction of a NaN-prefilled output left unwritten", unit="fraction",
                     line=195),
            kb.value(place, at(acc_raised), what="the next torch op after the call (in kb.accuracy) raised (1/0)",
                     unit="flag", line=195),
            kb.value(place, at(snr), what="SNR dB against the baseline on AKLR's torch.empty output (999 = exact)",
                     unit="dB", line=195),
        ]
        notes.append(f"{label}: raised={err} stderr={'exceeds limit' in text} hip={last} unwritten={unwritten:.3f} snr={snr:.1f} next_op_raised={acc_raised}")
    # the ruler on a configuration that never launches: does the race see it as fast?
    call = task.kernel_call(case)
    good, bad = mods["ring W4 R6 (96 KiB LDS)"], mods["ring W8 R6 (192 KiB LDS)"]
    ok160 = mods["ring W8 R5 (160 KiB LDS)"]

    def bad_arm():
        bad.run(**call)
        hip.hipGetLastError()  # keep the sticky launch error from landing on the next arm

    times = kb.time_kernels(task, case, {"W4 R6": good.run, "W4 R6 again": good.run, "W8 R5": ok160.run})
    points.append(kb.point(dict(base, config="ring W4 R6"), times["W4 R6"], times["W4 R6 again"],
                           labels=("ring W4 R6 (96 KiB)", "ring W4 R6 (96 KiB), same arm"), control=True, line=195))
    points.append(kb.point(dict(base, config="ring W8 R5 160 KiB vs W4 R6 96 KiB", over_limit=False),
                           times["W8 R5"], times["W4 R6"],
                           labels=("ring W8 R5, 160 KiB LDS", "ring W4 R6, 96 KiB LDS"), line=195))
    # AKLR's graph ruler on the configuration that never launches (last: it may leave the process unusable)
    bad_place = dict(base, config="ring W8 R6 (192 KiB LDS)", lds_bytes=bad.lds_bytes(64, 8, 16, 6), over_limit=True)
    try:
        t_bad = kb.time_arms(task, {"bad": lambda: bad.run(**call), "good": lambda: good.run(**call)}, rounds=4)
        ruler_raised, why = 0, f"read {kb.statistics.median(t_bad['bad']):.2f} us vs {kb.statistics.median(t_bad['good']):.2f} us"
    except Exception as e:
        ruler_raised, why = 1, repr(e)[:160]
    hip.hipGetLastError()
    points.append(kb.value(bad_place, kb._at_case([float(ruler_raised)], case),
                           what="AKLR's graph ruler raised when timing it (1/0)", unit="flag", line=195))
    finding = "; ".join(notes) + f"; graph ruler on the 192 KiB configuration: {why}"
    return {"points": points, "finding": finding}
