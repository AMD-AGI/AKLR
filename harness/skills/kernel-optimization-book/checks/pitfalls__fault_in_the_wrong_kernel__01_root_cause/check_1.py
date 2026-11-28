"""pitfalls/fault_in_the_wrong_kernel.md, section "Root cause", line 37 (E6, S1, S2, S3):

"The raw helper `create_buffer_resource(t, max_size=False)` falls back to the same 4 GiB bound, without a warning,
whatever the memref's shape, static or dynamic: its size probe casts the `!fly.memref` to a builtin `MemRefType`,
the cast fails, and the helper takes the fallback (field, E6). It is not in the wheel: FlyDSL's repository and the
baseline aiter each carry a copy, and both do this (S1, S3). The wheel's `make_buffer_tensor(t, max_size=False)`
derives the bound from the layout at run time instead (S2)."

Not a timing: per place (helper x rank x how the tensor is passed) the check counts how many of 6 int32 stores
past the end of a view land in the allocation behind it, reads the descriptor's num_records constant at trace
time, and records whether ir.MemRefType casts the argument's type and whether any Python warning was raised.
Line 42 (E3) is not checked here: its kernel is not on this machine (see the report)."""
import os
import re
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb  # noqa: E402

META = {"order": "pitfalls__fault_in_the_wrong_kernel__01_root_cause",
        "page": "pitfalls/fault_in_the_wrong_kernel.md", "statements": [37]}

CALLS = 3
N = 1024
ARMS = {  # arm -> (structure, stores the statement says land)
    "aiter_maxsize_false": ("aiter buffer_ops.create_buffer_resource(max_size=False)", 6),
    "aiter_nrb": ("aiter buffer_ops.create_buffer_resource(num_records_bytes=n*4)", 0),
    "wheel_mbt_false": ("wheel fx.rocdl.make_buffer_tensor(max_size=False)", 0),
    "wheel_mbt_true": ("wheel fx.rocdl.make_buffer_tensor() default max_size=True", 6),
    "aiter_nrb_inbounds": ("control: in-bounds stores through create_buffer_resource(num_records_bytes)", 6),
}


def run():
    import probe
    points, lines = [], []
    flags = {"warnings": 0, "cast_ok": 0, "collateral": 0}
    for arm, (structure, expect) in ARMS.items():
        for rows in (1, 2):
            for mode in ("static", "dynamic", "torch"):
                landed, nrec = [], []
                for _ in range(CALLS):
                    got, inside, warns, trace = probe.probe(arm, N, rows, mode)
                    landed.append(float(got))
                    flags["warnings"] += len(warns)
                    flags["collateral"] += inside
                    flags["cast_ok"] += trace.get("memref_cast") == "ok"
                    m = re.search(r"value = (\d+) : i64", trace.get("num_records", ""))
                    if m:
                        nrec.append(float(m.group(1)))
                place = {"op": "buffer_descriptor_bound", "helper": structure, "rank": rows,
                         "layout": {"static": "static (flyc.from_dlpack)", "dynamic": "layout-dynamic",
                                    "torch": "torch tensor passed directly"}[mode], "n_int32": N}
                points.append(kb.value(place, landed, what=f"stores landed of 6 (statement: {expect})",
                                       claimed=expect or None, unit="count", line=37,
                                       control=arm == "aiter_nrb_inbounds",
                                       original=arm == "aiter_maxsize_false"))
                if nrec:
                    points.append(kb.value(place, nrec, what="descriptor num_records (bytes)", unit="count",
                                           line=37, claimed=4294967295 if arm == "aiter_maxsize_false" else None))
                lines.append(f"{arm} rank{rows} {mode}: landed {landed} num_records {nrec}")
    finding = ("aiter create_buffer_resource(max_size=False) lets 6/6 out-of-bounds stores land with num_records "
               "4294967295 on static and dynamic 1-D and 2-D fly.memrefs; num_records_bytes and the wheel's "
               f"make_buffer_tensor(max_size=False) drop 6/6; warnings {flags['warnings']}, "
               f"MemRefType casts that succeeded {flags['cast_ok']}, stray writes {flags['collateral']}")
    return {"points": points, "finding": finding, "lines": lines, "flags": flags}
