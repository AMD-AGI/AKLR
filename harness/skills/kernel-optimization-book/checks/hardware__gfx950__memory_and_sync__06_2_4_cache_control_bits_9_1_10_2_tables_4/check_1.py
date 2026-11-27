"""hardware/gfx950/memory_and_sync.md, section 2.4 "Cache-control bits", line 117 (evidence E2):

"ch10 §10.3.1 says FLAT/global float atomics "must set SC[0]=0 (no return value)", but the §12.15 entries return
the pre-op value "iff the SC0 bit is set", and on gfx950 the returning forms (global and flat `add_f32`, `add_f64`,
`pk_add_f16`, `pk_add_bf16`; global `min_f64`, `max_f64`) returned the pre-op values with exact results (field, E2)."

This is a correctness statement, not a timing one, so there is no paired timing. atomics.hip (beside this file)
issues each atomic as inline asm and checks on the host, for every cell, that the returned values are the pre-op
values (one address: the returns of n adds of 1 are exactly 0..n-1; min/max: every return is the init or an
operand applied earlier; distinct addresses: the return is the address's init) and that the final values are exact.
Axes: instruction x segment (global, flat; flat min/max_f64 added) x modifiers (sc0; sc0 with sc1 and/or nt; the
non-returning form with none, sc1, nt) x memory (hipMalloc coarse-grained, hipExtMallocWithFlags fine-grained,
hipHostMalloc coherent host memory) x contention (one wave on one address, 4 work-groups on one address, 1024
distinct addresses, 1024x256 threads on one address; pk_* one-address cells only up to 256 threads, where bf16
integers stay exact; host memory only up to 4 work-groups). A value is the number of wrong values summed over the
cells of the place (claimed 0). The control (control=True) is a kernel that adds without return and stores 0 as
its "return": the validator must flag it.
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__06_2_4_cache_control_bits_9_1_10_2_tables_4",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [117]}

HERE = Path(__file__).resolve().parent


def _rows():
    out = Path(tempfile.mkdtemp(prefix="kbatom_")) / "atomics"
    subprocess.run(["hipcc", "-O2", "--offload-arch=gfx950", str(HERE / "atomics.hip"), "-o", str(out)],
                   check=True, capture_output=True, text=True)
    kb.take_gpu()
    text = subprocess.run([str(out)], check=True, capture_output=True, text=True, timeout=600).stdout
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def _form(row):
    if row["mods"].startswith("control"):
        return "control: add without return, 0 stored as return"
    if not row["ret"]:
        return "non-returning (none / sc1 / nt)"
    return "returning, sc0" if row["mods"] == "sc0" else "returning, sc0 with sc1 and/or nt"


def run():
    rows = _rows()
    groups = defaultdict(list)
    for row in rows:
        groups[(row["op"], row["seg"], row["mem"], _form(row))].append(row)
    points, failed, errors = [], 0, []
    for (op, seg, mem, form), cells in sorted(groups.items()):
        control = form.startswith("control")
        errors += [c for c in cells if c["bad"] < 0]
        bad = sum(max(c["bad"], 0) for c in cells)
        if not control and bad:
            failed += 1
        original = (form == "returning, sc0" and mem == "coarse"
                    and not (seg == "flat" and op in ("min_f64", "max_f64")))
        place = {"op": "atomic", "insn": op, "segment": seg, "memory": mem, "form": form,
                 "patterns": ",".join(sorted({c["pattern"] for c in cells}))}
        points.append(kb.value(place, [float(bad)], what=f"wrong returned/final values over {len(cells)} cells",
                               claimed=None, unit="count", original=original, line=117, control=control,
                               cells=len(cells)))
    ctrl = [p for p in points if p.get("control")]
    finding = (f"{len(rows)} cells; {failed} non-control places with a wrong value; "
               f"{len(errors)} cells that could not run; the validator control flagged "
               f"{sum(p['median'] > 0 for p in ctrl)}/{len(ctrl)} of its places")
    return {"points": points, "finding": finding}
