"""gemm/wait_free_fold.md line 226 (§ How to confirm it took effect), evidence E3:
"On streams limited to 16 and 64 CUs (`hipExtStreamCreateWithCUMask`), and beside a second call of its own on
another stream, every workload's output is bit for bit its output alone. That is the stress test this page refers
to. A fold that waits failed it with millions of NaN at m=256 and 512 (field, E3)."

The stress test, rebuilt: each delivered one-launch split-K kernel with a wait-free fold (all five fold forms of the
page) runs at a split-K workload on CU-masked streams (16 and 64 CUs, made with hipExtStreamCreateWithCUMask
through ctypes) and with a second call of its own on different inputs on another stream at the same time; every
output is compared bit for bit with the same call alone on the full GPU. A point per (kernel, m, condition) is a
kb.value of the count of differing or non-finite elements, claimed 0. The waiting arm of E3 (the N 6144 x K 16384
owner-per-slice spin fold) is in no repository here; it is not run (an unbounded spin under a CU mask can hang
the shared card). Not a timing: the ruler is bitwise equality, the readings use the card held by kbcheck.
"""
import json
import os
import subprocess
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__05_how_to_confirm_it_took_effect", "page": "gemm/wait_free_fold.md",
        "statements": [226]}


def run():
    kb.take_gpu()
    # not inside kb.quiet: this is no timing, and the pad's work beside the calls only adds to the stress
    if True:
        proc = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress.py")],
                              capture_output=True, text=True, timeout=800,
                              env={**os.environ, "KBCHECK_NO_TRACER": "1"})
    sys.stderr.write(proc.stderr[-3000:])
    line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and line, proc.stdout[-2000:] + proc.stderr[-2000:]
    return json.loads(line[-1][7:])
