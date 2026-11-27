"""Race counter for the ring builder of gemm_n4096_k8192 (m <= 8 rows): wrong and bit-differing calls of a build.

    python3 race.py <build folder> <m> <calls> <contend 0|1> [n k]   -> one line "RACE {json}"

Each call: a fresh `a` (m, k) bf16, the kernel run twice back to back on it (eager), both outputs compared bit for
bit, the first against fp32 a @ b.T (wrong: non-finite or relative max error > 2e-2), as in the book's E37.
contend=1 starts a second process (contend.py) that runs back-to-back bf16 8192^3 matmuls on its own stream on the
same GPU for the whole loop, and stops it by its PID afterwards. contend=0 runs the calls in kbcheck quiet blocks of 50
(the background pad issues no GPU work inside them): the kernel alone on the card.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/exp")
os.environ.setdefault("KBCHECK_NO_TRACER", "1")
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402


def main():
    folder, m, calls, contend = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
    n, k = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (4096, 8192)
    kb.take_gpu()
    mod = kb.load_dir(HERE / folder)
    g = torch.Generator(device="cuda").manual_seed(1234 + m)
    b = (torch.randn(n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    bt = b.float().t().contiguous()
    o1 = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    o2 = torch.empty_like(o1)
    call = dict(b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16)
    a = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    mod.run(a=a, out=o1, **call)  # compile outside the loop
    torch.cuda.synchronize()
    proc = None
    if contend:
        proc = subprocess.Popen([sys.executable, str(HERE / "contend.py")], stdout=subprocess.PIPE)
        assert proc.stdout.readline().strip() == b"READY"
    wrong = differ = 0
    worst = 0.0
    t0 = time.time()
    try:
        for i in range(calls):
            if not contend and i % 50 == 0:
                if i:
                    torch.cuda.synchronize()
                    q.__exit__(None, None, None)
                q = kb.quiet()
                q.__enter__()
            a = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
            mod.run(a=a, out=o1, **call)
            mod.run(a=a, out=o2, **call)
            ref = a.float() @ bt
            got = o1.float()
            rel = float((got - ref).abs().max() / ref.abs().max())
            bad = (not bool(torch.isfinite(got).all())) or rel > 2e-2
            wrong += bad
            worst = max(worst, rel if rel == rel else float("inf"))
            differ += not torch.equal(o1.view(torch.int16), o2.view(torch.int16))
        torch.cuda.synchronize()
        if not contend:
            q.__exit__(None, None, None)
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()
    print("RACE " + json.dumps({"folder": folder, "m": m, "n": n, "k": k, "calls": calls, "contend": contend, "wrong": wrong,
                                "differ": differ, "worst_rel": worst, "seconds": round(time.time() - t0, 1)}),
          flush=True)


if __name__ == "__main__":
    main()
