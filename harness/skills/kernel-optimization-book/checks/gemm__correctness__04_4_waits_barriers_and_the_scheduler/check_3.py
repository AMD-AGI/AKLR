"""gemm/correctness.md, section "4. Waits, barriers and the scheduler".

line 153 (E32, E28, E9): "Reading a kernel that polls (aiter's generic split-K kernel spins): when the body has no
  `s_sleep` or `s_waitcnt`, LLVM moves the flag load out of the poll loop, `sc` bits notwithstanding, so the loop
  spins on one value or is deleted (E32). The volatile aux bit (bit 31) does not keep the load in the loop either; it
  only makes each load wait `vmcnt(0)` (E28) (10.3-15.1 us against 5.15-9.41 us at M = 8-112, a reducer whose poll
  loop also had an `s_sleep` (E9)). An `s_sleep` in the body keeps the loop, and so does a monotonic, agent-scope
  atomic load, as one `global_load ... sc1` per pass (E28)."

E32/E28 were HIP and FlyDSL 0.3.2 probes; here hipcc (AMD clang 23) -O3 only (FlyDSL is 0.5.0 on this stack).
poll_*: block 1 raises a flag 20 us (2000 s_memrealtime ticks) after it starts; block 0 polls it with
raw_buffer_load (aux as named) at most 2^20 times. Readings: launches (of 10) whose loop ended before its cap (it saw
the flag), and buffer/global loads inside a loop of the final ISA. line_*: 8 straight-line buffer loads, with and
without bit 31: vmcnt(0) waits between them in the ISA.
E9 (the price): the delivered bf16 GEMM N 144 x K 7168 (f8ab3dbed316f795; its reducer polls flags with a monotonic
agent-scope atomic load, then reads the splits' partials with sc1 buffer loads) against the same kernel with bit 31
added to those partial loads (n144_bit31/, one constant changed), timed at m 8-112 (small path, 14 K splits) and
m 893 (large path, 8 splits).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import child

META = {"order": "gemm__correctness__04_4_waits_barriers_and_the_scheduler", "page": "gemm/correctness.md",
        "statements": [153]}
HERE = os.path.dirname(os.path.abspath(__file__))
TPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n144_k7168/f8ab3dbed316f795.json"
AUX = {"aux0": "aux 0, empty body", "sc0": "sc0, empty body", "nt": "nt, empty body", "sc1": "sc1, empty body",
       "sc0sc1": "sc0 sc1, empty body", "sc0ntsc1": "sc0 nt sc1, empty body", "bit31": "bit 31, empty body",
       "bit31_sc0sc1": "bit 31 + sc0 sc1, empty body", "sleep1": "sc0 sc1, s_sleep 1 in body",
       "sleep0": "sc0 sc1, s_sleep 0 in body", "waitcnt0": "sc0 sc1, s_waitcnt 0 in body",
       "atomic": "monotonic agent-scope atomic load, empty body"}
HOISTED = ("aux0", "sc0", "nt", "sc1", "sc0sc1", "sc0ntsc1", "bit31", "bit31_sc0sc1")


def run():
    res = child("probe.py", {"poll": {"launches": 10, "delay_ticks": 2000}})
    points = []
    for r in res["poll"]["polls"]:
        place = {"op": "flag poll probe (HIP, hipcc -O3)", "poll": AUX[r["variant"]]}
        points.append(kb.value(place, [r["seen"]], what=f"launches of {r['launches']} whose poll saw the flag "
                               f"(statement: {'0' if r['variant'] in HOISTED else 'all'})", unit="launches", line=153,
                               original=True, polls=r["polls"]))
        points.append(kb.value(place, [r["loads_in_loop"]], what="loads inside a loop of the final ISA "
                               f"(statement: {'0' if r['variant'] in HOISTED else '>0'})", unit="instructions", line=153,
                               original=True))
    for name, r in res["poll"]["straight_line"].items():
        points.append(kb.value({"op": "8 straight-line buffer loads (HIP, hipcc -O3)",
                                "aux": "sc0 sc1 + bit 31" if "bit31" in name else "sc0 sc1"},
                               [r["vmcnt0_between_loads"]], what="vmcnt(0) waits between the loads in the final ISA "
                               f"(statement: {'7' if 'bit31' in name else 'none needed'})", unit="waits", line=153, original=True))
    ms = [8, 24, 64, 112, 893]
    task = kb.Task(kb.schema_text(TPL, workloads=[{"m": m} for m in ms]))
    delivered = kb.load_impl(TPL)
    bit31 = kb.load_dir(os.path.join(HERE, "n144_bit31"))
    acc = {}
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        acc[m] = (kb.accuracy(task, delivered.run, case)["out"]["snr_db"], kb.accuracy(task, bit31.run, case)["out"]["snr_db"])
        assert acc[m][1] >= acc[m][0] - 1.0, f"bit-31 variant less accurate at m={m}: {acc[m]}"
        t = kb.time_kernels(task, case, {"bit31": bit31.run, "plain": delivered.run})
        place = {"op": "gemm", "n": 144, "k": 7168, "m": m}
        points.append(kb.point(place, t["plain"], t["bit31"],
                               labels=("reducer partial loads sc1 (delivered)", "reducer partial loads sc1 + bit 31"),
                               claim="a", original=m <= 112, line=153, snr_db=acc[m]))
        if m == 64:
            c = kb.time_kernels(task, case, {"x": delivered.run, "y": delivered.run})
            points.append(kb.point(place, c["x"], c["y"], labels=("delivered n144 GEMM", "delivered n144 GEMM (again)"),
                                   control=True, line=153))
    return {"points": points, "log": res["log"], "snr_db": acc,
            "finding": "polls: " + "; ".join(f"{r['variant']} seen {r['seen']}/10 loop-loads {r['loads_in_loop']}"
                                             for r in res["poll"]["polls"])}
