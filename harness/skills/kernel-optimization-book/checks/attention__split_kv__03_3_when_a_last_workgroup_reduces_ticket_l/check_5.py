"""attention/split_kv.md line 138 (E54): "An agent-scope release writes back the XCD's dirty L2 lines and waits for
them; the acquire invalidates, in L2, only non-coherently cached lines, so L2 reuse of hipMalloc memory survives it.
What the fences cost is their own latency, microseconds each (E54)."
E54: "256 workgroups re-read 64 KiB another CU of their XCD had just read into L2: no fence 2.96 us, after an
agent-scope acquire 2.64 us, after evicting it from L2 5.84 us" (a HIP microbenchmark, s_memrealtime ruler).

E54's HIP source is not here; l2probe.py rebuilds the relation in Triton (see its docstring): 256 workgroups x 4
waves read the same 64 KiB, an atomic with the given order at agent scope, then REPS re-reads. The ruler is kbcheck's
(kernel time in a graph, cache flushed before each call), not s_memrealtime: the arms differ only by the fence (ISA
checked: acquire adds `buffer_inv sc1`, release `buffer_wbl2 sc1`), and relaxed_cv re-reads with sc0 sc1 (not
served by L2), the cost of losing the lines."""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402
import l2probe  # noqa: E402

META = {"order": "attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l", "page": "attention/split_kv.md",
        "statements": [138]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
L = {"relaxed": "re-read after a relaxed atomic (no fence)",
     "acquire": "re-read after an agent-scope acquire (buffer_inv sc1)",
     "release": "re-read after an agent-scope release (buffer_wbl2 sc1)",
     "relaxed_cv": "re-read bypassing L2 (sc0 sc1 loads), no fence"}


def run():
    clock = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    probe = l2probe.Probe()
    points, notes = [], []
    for reps in (1, 4):
        arms = {m: probe.arm(m, reps) for m in L}
        with kb.card():
            want = probe.expected(reps)
            for m, call in arms.items():
                probe.out.zero_()
                call()
                torch.cuda.synchronize()
                err = float((probe.out.view(-1, l2probe.BLOCK) - want).abs().max())
                assert err < 1e-2, (m, reps, err)
        if reps == 1:
            arms["relaxed_again"] = arms["relaxed"]
        t = kb.time_arms(clock, arms)
        place = {"op": "l2_reuse_probe", "workgroups": 256, "waves": 1024, "bytes": 65536, "rereads": reps}
        points.append(kb.point(place, t["relaxed"], t["acquire"], labels=(L["relaxed"], L["acquire"]), claim=None,
                               original=reps == 1, line=138))
        points.append(kb.point(place, t["acquire"], t["relaxed_cv"], labels=(L["acquire"], L["relaxed_cv"]),
                               claim="a", original=reps == 1, line=138))
        points.append(kb.point(place, t["relaxed"], t["release"], labels=(L["relaxed"], L["release"]), claim=None,
                               line=138))
        for m in ("acquire", "release", "relaxed_cv"):
            points.append(kb.value(dict(place, what=m), [b - a for a, b in zip(t["relaxed"], t[m])],
                                   what=f"{m} minus relaxed, us", line=138))
        if reps == 1:
            points.append(kb.point(place, t["relaxed"], t["relaxed_again"], labels=(L["relaxed"], L["relaxed"] + " again"),
                                   control=True, line=138))
    notes.append(f"ISA per compiled arm (counts): {probe.asm()}")
    return {"points": points, "finding": "; ".join(notes)}
