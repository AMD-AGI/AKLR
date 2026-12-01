"""pitfalls/state_kept_across_calls.md, section "How to detect", line 72 (evidence E4):

"Time on inputs that change. Write new values into the input buffers between timed calls (in place, as a weight
reload does) and, separately, pass fresh buffers. On a ruler that flushes the caches before each call, a kernel
without kept state read within 1% with fresh buffers; without the flush, fresh buffers read cold (a memory-bound
GEMM 20% slower) and an in-place write cost about as much with the old values as with new ones (field, E4):
compare against the same protocol fed the old values."

Kernel without kept state: torch.mm bf16 (hipBLASLt), A[m,k] @ B[k,n]. Arms, all timed by AKLR's graph timer:
  reused       : the same A, B, C every call
  fresh        : every call (also every captured graph call) uses the next of R distinct (A, B, C) sets, R chosen
                 so the sets hold >= 1 GiB, more than L2 (4 MiB) + MALL (256 MiB)
  in-place new : A and B overwritten (copy_) from a source with other values, alternating between two sources, then mm
  in-place old : A and B overwritten from a source holding the values they already hold (alternating between two
                 such sources, so both in-place arms touch the same bytes), then mm
The in-place arms' readings include the copy kernels (the timer sums every kernel of the call).
Ruler 1 is AKLR's (1 GiB flush before every call). Ruler 2 is the same graph timer with the flush made a no-op
(aklr.core.utils.testing.flush_l2_cache replaced for that time_arms call): repeated calls then read warm.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__state_kept_across_calls__02_how_to_detect",
        "page": "pitfalls/state_kept_across_calls.md", "statements": [72]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
SHAPES = [(16, 2048, 2048), (16, 8192, 8192), (4096, 4096, 4096), (16, 16384, 16384)]  # (m, n, k)
ORIGINAL = {(16, 8192, 8192), (4096, 4096, 4096), (16, 2048, 2048)}
ROUNDS = 10


def arms_for(m, n, k):
    import torch
    g = torch.Generator(device="cuda").manual_seed(m * 7 + n * 3 + k)
    mk = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16, generator=g)
    set_bytes = 2 * (m * k + k * n + m * n)
    R = max(2, -(-(1 << 30) // set_bytes))
    sets = [(mk(m, k), mk(k, n), torch.empty(m, n, device="cuda", dtype=torch.bfloat16)) for _ in range(R)]
    A, B, C = sets[0]
    newsrc = [(mk(m, k), mk(k, n)), (A.clone(), B.clone())]  # alternate: other values, then the first ones back
    oldsrc = [(A.clone(), B.clone()), (A.clone(), B.clone())]  # two sources too: the same bytes in flight
    state = {"i": 0, "j": 0}

    def reused():
        torch.mm(A, B, out=C)

    def fresh():
        a, b, c = sets[state["i"] % R]; state["i"] += 1
        torch.mm(a, b, out=c)

    def inplace_new():
        sa, sb = newsrc[state["j"] % 2]; state["j"] += 1
        A.copy_(sa); B.copy_(sb)
        torch.mm(A, B, out=C)

    def inplace_old():
        sa, sb = oldsrc[state["j"] % 2]; state["j"] += 1
        A.copy_(sa); B.copy_(sb)
        torch.mm(A, B, out=C)

    return {"reused": reused, "reused (again)": reused, "fresh": fresh,
            "in-place new values": inplace_new, "in-place old values": inplace_old}, (sets, newsrc, oldsrc)


def run():
    import torch
    from aklr.core.utils import testing
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 16}]))
    real_flush = testing.flush_l2_cache
    points = []
    findings = []
    for (m, n, k) in SHAPES:
        for ruler in ("flush 1 GiB", "no flush"):
            arms, keep = arms_for(m, n, k)
            if ruler == "no flush":
                testing.flush_l2_cache = lambda: None
            try:
                t = kb.time_arms(task, arms, rounds=ROUNDS)
            finally:
                testing.flush_l2_cache = real_flush
            del keep, arms
            torch.cuda.empty_cache()
            place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "kernel": "torch.mm (hipBLASLt)",
                     "ruler": ruler, "b_mib": round(2 * k * n / 2**20, 1)}
            orig = (m, n, k) in ORIGINAL
            memory_bound_cold = ruler == "no flush" and 2 * k * n <= (200 << 20) and m <= 64
            points.append(kb.point(place, t["reused"], t["fresh"], labels=("same buffers every call", "fresh buffers every call"),
                                   claim=("tie" if ruler == "flush 1 GiB" else ("a" if memory_bound_cold else None)),
                                   original=orig, line=72))
            points.append(kb.point(place, t["in-place old values"], t["in-place new values"],
                                   labels=("in-place copy of the old values + mm", "in-place copy of new values + mm"),
                                   claim="tie", original=orig, line=72))
            points.append(kb.point(place, t["reused"], t["in-place old values"],
                                   labels=("same buffers every call", "in-place copy of the old values + mm"),
                                   claim=None, original=False, line=72))
            if (m, n, k) == (16, 8192, 8192):
                points.append(kb.point(place, t["reused"], t["reused (again)"],
                                       labels=("same buffers every call", "same buffers every call (again)"),
                                       control=True, line=72))
            med = {a: sorted(v)[len(v) // 2] for a, v in t.items()}
            findings.append(f"{m}x{n}x{k} {ruler}: " + ", ".join(f"{a} {x:.1f}us" for a, x in med.items()))
    return {"points": points, "finding": "; ".join(findings)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"]))
