"""flydsl/gemm.md line 457, autotune §3 Staged searches, evidence E2:
"The epilogue-variant stage does not run at `7615a5a2`. It looks the swizzle winner up under a 13-field key
(FP4:3294-3296), the swizzle stage stores its entries under 15 fields (FP4:3215-3231), and the `KeyError` is
swallowed (`except Exception: pass`, FP4:3374-3375), so every shape keeps `(taccw, coop) = (False, False)`
(FP4:3289). With the key fixed, none of the 18 shapes of a dense MXFP4 table picked a variant."

FP4 is Primus-Turbo's primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py (_autotune_mxfp4_config, _MXFP4_AT_CACHE).
Neither the code claim nor the tuning outcome can be read without that file, and no kernel here has TACCW/COOP
epilogue twins. This check takes no GPU readings: it records whether the source is present on the machine
(the count of importable primus_turbo packages and of files defining _autotune_mxfp4_config). A count of 0 is
what makes the statement untestable here; a count > 0 means a maintainer can read FP4:3170-3377 and run the
tuner with and without the key fixed.
"""
import importlib.util
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__39_autotune_3_staged_searches", "page": "flydsl/gemm.md", "statements": [457]}

ROOTS = ["/opt", "/exp", "/shared", "/usr/lib", "/usr/local/lib", "/root", "/home", "/workspace"]


def _files_defining(name):
    hits = []
    for root in ROOTS:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules")]
            for f in filenames:
                if f == "gemm_mxfp4_kernel.py" or (f.endswith(".py") and "mxfp4" in f):
                    p = os.path.join(dirpath, f)
                    try:
                        if name in open(p, errors="ignore").read():
                            hits.append(p)
                    except OSError:
                        pass
    return hits


def run():
    pkg = 1.0 if importlib.util.find_spec("primus_turbo") is not None else 0.0
    hits = _files_defining("_autotune_mxfp4_config")
    place = {"op": "gemm", "dtype": "mxfp4", "kernel": "primus_turbo gemm_mxfp4_kernel @7615a5a2"}
    points = [
        kb.value(place, [pkg], what="primus_turbo importable (1/0)", unit="count", line=457, original=True),
        kb.value(place, [float(len(hits))], what="files defining _autotune_mxfp4_config", unit="count",
                 line=457, original=True),
    ]
    found = "present: " + ", ".join(hits) if (pkg or hits) else "absent"
    return {"points": points,
            "finding": f"Primus-Turbo MXFP4 source is {found} on this machine; no GPU readings taken."}
