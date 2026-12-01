"""hardware/gfx950/memory_and_sync.md, section 4.2 Banks and conflicts, line 197 (evidence E4):

"**Measured on gfx950:** `ds_read_b32` and `ds_write_b32` conflict as 32 banks, bank = dword address mod 32, with
lanes 0-31 and 32-63 in separate passes, so a lane stride of 32 dwords costs as much as one of 64; derive b32
swizzles from 32 banks, not 64. `ds_read_b64` matched 64 banks x 4 B with 32 lanes per pass, `ds_write_b64` 32
banks with 16 lanes per pass (field, E4)."

E4 (rocprofv3 SQ_LDS_BANK_CONFLICT, one wave): conflict cycles per instruction, lane l at dword l / 2l / 32l / 64l /
32l+(l>>1) / 32l+(l&31): ds_read_b32 and ds_write_b32 0/2/62/62/2/0; ds_read_b64 at 2l/4l/32l/64l 0/2/30/62,
ds_write_b64 0/4/60/60.

Ruler: kbcheck's graph timer on a microkernel (lds_bank.hip): 1024 blocks x 256 threads, every wave issues
256 x 8 back-to-back ds_* instructions of one lane-address pattern (inline asm, s_waitcnt after each 8). The kernel
is LDS-throughput bound, so its time is proportional to the cycles an instruction holds the LDS; a pattern's time
over the conflict-free pattern's time is (base + conflict cycles) / base. Statement relations tested as pairs of
patterns: 32l vs 64l (equal under 32 banks/32-lane passes; 64l twice as slow under 64 banks), 32l+(l&31) vs l
(equal only if the halves are separate passes of 32 banks), 2l vs l and 32l+(l>>1) vs l (2-way), and for b64
32l vs 64l (read: 64l ~2x slower; write: equal), 2l vs 4l.
Two occupancies: 16 waves/CU (LDS-throughput bound) and 1 wave/CU (256 x 64 threads, latency bound, E4's one wave).
"""
import importlib.util
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__11_4_2_banks_and_conflicts",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [197]}
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("lds_bank", HERE / "lds_bank.py")
lds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lds)

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (op, patterns timed together in one time_arms call)
GROUPS = {
    "ds_read_b32": ["l", "2l", "16l", "32l", "64l", "32l+(l>>1)", "32l+(l&31)"],
    "ds_write_b32": ["l", "2l", "32l", "64l", "32l+(l>>1)", "32l+(l&31)"],
    "ds_read_b64": ["2l", "4l", "32l", "64l", "l"],
    "ds_write_b64": ["2l", "4l", "32l", "64l"],
}
# (a, b, claim): the statement / E4 says which is faster (a = fewer conflict cycles), 'tie' = equal cost
PAIRS = {
    "ds_read_b32": [("32l", "64l", "tie"), ("l", "32l+(l&31)", "tie"), ("l", "2l", "a"), ("l", "32l+(l>>1)", "a"),
                    ("l", "32l", "a"), ("2l", "16l", "a")],
    "ds_write_b32": [("32l", "64l", "tie"), ("l", "32l+(l&31)", "tie"), ("l", "2l", "a"), ("l", "32l+(l>>1)", "a"),
                     ("l", "32l", "a")],
    "ds_read_b64": [("32l", "64l", "a"), ("2l", "4l", "a"), ("2l", "32l", "a")],
    "ds_write_b64": [("32l", "64l", "tie"), ("2l", "4l", "a"), ("2l", "32l", "a")],
}


# one wave per CU (256 blocks x 64 threads, E4's one-wave setting): latency bound, not LDS-throughput bound
LOW = {"ds_read_b32": ["l", "2l", "32l", "64l", "32l+(l>>1)"],
       "ds_write_b32": ["l", "2l", "32l+(l>>1)", "32l"]}


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for op, pats in GROUPS.items():
        arms = {p: lds.launcher(op, p) for p in pats}
        if op == "ds_read_b32":
            arms["l (again)"] = lds.launcher(op, "l")
        t = kb.time_arms(task, arms, rounds=16)
        base = statistics.median(t[pats[0]])
        notes.append(op + ": " + ", ".join(f"{p}={statistics.median(t[p]):.1f}us(x{statistics.median(t[p]) / base:.2f})"
                                           for p in pats))
        for a, b, claim in PAIRS[op]:
            place = {"op": "lds_bank_conflict", "instr": op, "pattern_a": a, "pattern_b": b, "waves": 4096}
            points.append(kb.point(place, t[a], t[b], labels=(f"{op} lane l at dword {a}", f"{op} lane l at dword {b}"),
                                   claim=claim, original=True, line=197))
        for p in pats:
            points.append(kb.value({"op": "lds_bank_conflict", "instr": op, "pattern": p, "waves": 4096}, t[p],
                                   what=f"time of 1024x256 threads x 2048 {op} at dword {p}", line=197))
        if op == "ds_read_b32":
            points.append(kb.point({"op": "lds_bank_conflict", "instr": op, "pattern_a": "l", "pattern_b": "l",
                                    "waves": 4096}, t["l"], t["l (again)"], labels=("lane l at dword l",
                                    "lane l at dword l (second label)"), control=True, line=197))
    for op, pats in LOW.items():
        arms = {p: lds.launcher(op, p, iters=64, blocks=256, threads=64) for p in pats}
        t = kb.time_arms(task, arms, rounds=16)
        base = statistics.median(t[pats[0]])
        notes.append(op + " 1 wave/CU: " + ", ".join(f"{p}={statistics.median(t[p]):.2f}us(x{statistics.median(t[p]) / base:.2f})"
                                                   for p in pats))
        for a, b, claim in PAIRS[op]:
            if a in t and b in t:
                place = {"op": "lds_bank_conflict", "instr": op, "pattern_a": a, "pattern_b": b, "waves": 256}
                points.append(kb.point(place, t[a], t[b], labels=(f"{op} lane l at dword {a}",
                                       f"{op} lane l at dword {b}"), claim=claim, original=False, line=197))
    return {"points": points, "finding": " | ".join(notes)}
