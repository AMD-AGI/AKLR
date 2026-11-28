"""pitfalls/fault_in_the_wrong_kernel.md, section "Fix or workaround", line 69 (E3, E5):

"Prove the bound works before trusting it: feed an input known to go out of bounds and see the write land before
the change and get dropped after it. A bound you have not seen stop a write looks the same as no bound. In the
recorded case the canary probe went from out of bounds on every repeated-id case to clean on 350 of 350, and two
server runs went 342 decode batches each without a fault (field, E3, E5)."

The recorded kernel (the GLM-5.2 tuning run's sorter) and the TP4 server are not on this machine. Measured here is
the relation the instruction rests on, on a minimal FlyDSL probe kernel (bound_probe.py): per descriptor arm
(aiter create_buffer_resource unbounded / bounded by a constant / bounded by a runtime argument) and store
pattern (scalar past the end, a 4 x i32 vector straddling the end, far past the end, in bounds, a masked store),
how many int32 words land inside and outside the n=1024 view. Not a timing: kb.value counts, 3 calls per place."""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb  # noqa: E402

META = {"order": "pitfalls__fault_in_the_wrong_kernel__03_fix_or_workaround",
        "page": "pitfalls/fault_in_the_wrong_kernel.md", "statements": [69]}

CALLS = 3
N = 1024
ARMS = {
    "unbounded": "aiter create_buffer_resource(max_size=False), no num_records_bytes (0xFFFFFFFF)",
    "bounded_const": "aiter create_buffer_resource(num_records_bytes=n*4 constant)",
    "bounded_rt": "aiter create_buffer_resource(num_records_bytes=runtime i32 argument)",
    "wheel_max": "wheel make_buffer_tensor(max_size=True) + ptr_store",
    "wheel_bounded": "wheel make_buffer_tensor(max_size=False) + ptr_store",
}
PATTERNS = {  # pattern -> (description, words outside the view if nothing bounds it, words inside)
    "past_end": ("6 scalar stores at n..n+5", 6, 0),
    "straddle": ("one 4 x i32 vector store at n-2 (2 in, 2 out)", 2, 2),
    "far": ("6 scalar stores at n+2^20..", 6, 0),
    "inbounds": ("6 scalar stores at n-6..n-1", 0, 6),
    "masked": ("6 buffer_store(mask=False): aiter sets the byte offset to 0x7FFFFFFF", 6, 0),
    "sentinel": ("6 ptr_store at element 0x7FFFFFFF (the baseline sorter's drop idiom)", 6, 0),
}
EXPECT_OUT = {  # what line 69 + the fix predict: unbounded lands, bounded drops
    "unbounded": lambda p: PATTERNS[p][1] > 0,
    "bounded_const": lambda p: False, "bounded_rt": lambda p: False,
}


def run():
    import bound_probe
    points, lines = [], []
    combos = [(a, p) for a in ("unbounded", "bounded_const", "bounded_rt") for p in PATTERNS if p != "sentinel"]
    combos += [("wheel_max", "sentinel"), ("wheel_bounded", "sentinel")]
    for arm, pat in combos:
        ins, outs = [], []
        for _ in range(CALLS):
            got = bound_probe.probe(arm, pat, N)
            ins.append(float(got["in"]))
            outs.append(float(got["out"]))
        place = {"op": "buffer_descriptor_bound", "descriptor": ARMS[arm], "store": PATTERNS[pat][0], "n_int32": N}
        control = arm == "bounded_const" and pat == "inbounds"
        points.append(kb.value(place, outs, what="words written outside the view", unit="count", line=69,
                               original=pat == "past_end"))
        points.append(kb.value(place, ins, what="words written inside the view", unit="count", line=69,
                               control=control))
        lines.append(f"{arm} {pat}: inside {ins} outside {outs}")
    return {"points": points, "lines": lines,
            "finding": "a before/after probe separates unbounded from bounded descriptors only on stores that leave "
                       "the buffer: in bounds both arms write the same 6 words; past the end, far, straddling and "
                       "masked stores land unbounded and drop with num_records_bytes (constant or runtime); a "
                       "straddling vector keeps its in-bounds half (per-dword check); aiter's masked buffer_store "
                       "lands 2 GiB past the base without a bound"}
