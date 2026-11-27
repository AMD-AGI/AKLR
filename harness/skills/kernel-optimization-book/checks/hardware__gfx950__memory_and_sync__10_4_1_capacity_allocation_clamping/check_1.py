"""hardware/gfx950/memory_and_sync.md, section 4.1, line 182 (evidence E3):
"On gfx950 M0 does not clamp plain DS reads, writes or `ds_add`; reads past the allocation returned 0 and writes
there were dropped, and `ds_read/write_addtid_b32` take M0 as a base, not a limit *(field, E3)*."
E3: 12 plain DS read, write and ds_add forms with M0 = 0, 0x400 or 0x800 behaved as with M0 = 0xFFFFFFFF; add-TID
forms used M0 as their base; past the allocation reads returned 0 and writes were dropped (one wave, 4096 B LDS).

Functional, not timed: m0probe.hip runs one wave with dynamic LDS filled with F(d) = 0xA0000000|d at dword d, sets
M0 in the same asm block as the access, and reads the LDS back with M0 = -1. Each point is the number of lanes (of
64) that show one outcome, one reading per launch, 3 launches."""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import numpy as np
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__10_4_1_capacity_allocation_clamping",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [182]}
HERE = Path(__file__).resolve().parent
LINE = 182
FORMS = ["ds_read_b32", "ds_read_b64", "ds_read_b128", "ds_read2_b32", "ds_read_u8", "ds_write_b32", "ds_write_b64",
         "ds_write_b128", "ds_write2_b32", "ds_write_b8", "ds_add_u32", "ds_add_rtn_u32", "ds_read_addtid_b32",
         "ds_write_addtid_b32"]
M0S = [0x0, 0x400, 0x800, 0xFFFFFFFF]
LANES = np.arange(64, dtype=np.uint32)


def F(d):
    return np.uint32(0xA0000000) | d.astype(np.uint32)


def outcomes(form, r, back, base, m0):
    """{outcome: lanes} for one launch. r, back: [lane, dword]."""
    d = (base + 16 * LANES) // 4
    W = np.uint32(0x50000000) | (LANES << 4)
    stored = np.stack([F(d + j) for j in range(4)], 1)
    zero = lambda x: (x == 0).all(1)
    name = FORMS[form]
    if form in (0, 1, 2, 3):
        n = {0: 1, 1: 2, 2: 4, 3: 2}[form]
        return {"returned the stored value": (r[:, :n] == stored[:, :n]).all(1), "returned 0": zero(r[:, :n])}
    if form == 4:
        return {"returned the stored value": r[:, 0] == (stored[:, 0] & 0xFF), "returned 0": r[:, 0] == 0}
    if form in (5, 6, 7, 8, 9):
        if form == 9:
            want = (stored[:, :1] & ~np.uint32(0xFF)) | np.uint32(0x77)
        else:
            n = {5: 1, 6: 2, 7: 4, 8: 2}[form]
            want = np.stack([W + j for j in range(n)], 1)
        n = want.shape[1]
        return {"write landed": (back[:, :n] == want).all(1), "location unchanged": (back[:, :n] == stored[:, :n]).all(1),
                "read back 0": zero(back[:, :n])}
    if form == 10:
        return {"write landed": back[:, 0] == stored[:, 0] + 1, "location unchanged": back[:, 0] == stored[:, 0],
                "read back 0": back[:, 0] == 0}
    if form == 11:
        return {"write landed": back[:, 0] == stored[:, 0] + 1, "returned the stored value": r[:, 0] == stored[:, 0],
                "returned 0": r[:, 0] == 0}
    at = F((np.uint32(m0 % 2**32) // 4 + LANES) % 2**30)  # dword M0/4 + lane: M0 taken as the base
    if form == 12:
        return {"read M0 + 4*lane (M0 as base)": r[:, 0] == at, "read addr 16*lane+base": r[:, 0] == stored[:, 0],
                "returned 0": r[:, 0] == 0}
    return {"wrote M0 + 4*lane (M0 as base)": back[:, 0] == W}  # form 13: read back at M0 + 4*lane


def measure(probe, form, m0, base, alloc, region, claims, original, launches=3, fill=None):
    counts = {}
    for _ in range(launches):
        r, back = probe(form, m0, base, alloc, fill or alloc)
        for what, mask in outcomes(form, r[0], back[0], base, m0).items():
            counts.setdefault(what, []).append(float(mask.sum()))
    place = {"op": "lds_m0", "form": FORMS[form], "m0": hex(m0), "lds_bytes": alloc,
             "addr_bytes": f"{hex(base)}-{hex(base + 1023)}", "region": region}
    pts = [kb.value(place, v, what=f"lanes: {what}", claimed=claims.get(what), unit="lanes", tolerance_pct=0.0,
                    original=original, line=LINE) for what, v in counts.items()]
    return pts, {w: v[0] for w, v in counts.items()}


def run():
    sys.path.insert(0, str(HERE))
    from hipmod import Probe
    kb.take_gpu()
    probe = Probe(HERE / "m0probe.hip")
    points, table = [], []
    # 1. inside the 4096 B allocation, at addresses past every M0 tested (0xC00-0xFFF): M0 = 0, 0x400, 0x800, -1
    for form in range(12):
        for m0 in M0S:
            claim = ({"returned the stored value": 64} if form < 5 else {"write landed": 64}) if form != 11 else \
                {"write landed": 64, "returned the stored value": 64}
            p, c = measure(probe, form, m0, 0xC00, 4096, "inside the allocation, past M0", claim, m0 != 0xFFFFFFFF)
            points += p; table.append((FORMS[form], hex(m0), "in", c))
    # 2. add-TID forms: M0 = 0, 0x400, 0x800 (base 0 for the read: the address operand is absent)
    for form in (12, 13):
        for m0 in M0S[:3]:
            p, c = measure(probe, form, m0, m0, 4096, "add-TID, M0 as base", {
                "read M0 + 4*lane (M0 as base)": 64, "wrote M0 + 4*lane (M0 as base)": 64}, True)
            points += p; table.append((FORMS[form], hex(m0), "addtid", c))
    # 3. past the 4096 B allocation: just past it (0x1000-0x13FF, inside a 5120 B granule if it is rounded up to
    # 1280 B blocks) and far past it (0x2000-0x23FF); M0 = -1 and 0x800
    # The fill writes up to 5120 B with plain C++ stores (M0 untouched), so 0x1000-0x13FF holds F if it is LDS.
    for base, region in ((0x1000, "past the 4096 B request, inside its 1280 B-granule round-up"),
                         (0x1400, "past the 5120 B round-up"), (0x2000, "past the allocation")):
        for form in (0, 2, 5, 7, 10, 11):
            for m0 in (0xFFFFFFFF, 0x800):
                claim = {"returned 0": 64, "read back 0": 64} if base >= 0x1400 else \
                    {"returned the stored value": 64, "write landed": 64}
                p, c = measure(probe, form, m0, base, 4096, region, claim, base == 0x2000, fill=5120)
                points += p; table.append((FORMS[form], hex(m0), hex(base), c))
    # 4. dropped, or landed in a neighbour's LDS: 2048 co-resident workgroups of 4096 B (8 a CU, all past a global
    # barrier) fill their 5120 B with their own tag, each writes 1 KiB (ds_write_b128, M0 = -1) at an offset past
    # its allocation, and each counts the dwords of its own LDS that lost its tag. 0x1000 is the control that the
    # count sees a write: it lands in the workgroup's own round-up (256 dwords each).
    from hipmod import Neighbours
    neighbours, grid = Neighbours(probe), 2048
    for base, write, region, claimed in ((0x2000, 0, "no write: barrier and fill only", None),
                                         (0x1000, 1, "own round-up (control that a landed write is counted)", None),
                                         (0x1400, 1, "just past the 5120 B round-up", 0.0),
                                         (0x2000, 1, "past the allocation", 0.0),
                                         (0xF000, 1, "60 KiB past the base", 0.0)):
        hit = [float((neighbours(base, write, grid) > 0).sum()) for _ in range(3)]
        place = {"op": "lds_m0", "form": "ds_write_b128" if write else "none", "m0": "0xffffffff", "lds_bytes": 4096,
                 "addr_bytes": f"{hex(base)}-{hex(base + 1023)}", "region": region, "workgroups": grid}
        points.append(kb.value(place, hit, what="workgroups whose own LDS lost its tag" + ("" if claimed is None else " (the statement: 0)"),
                               unit="workgroups", tolerance_pct=0.0, original=base == 0x2000 and write, line=LINE))
        table.append(("neighbours", "0xffffffff", hex(base) + f" write={write}", {"workgroups hit": hit[0]}))
    # control: the same launch twice must agree
    a = measure(probe, 0, 0x400, 0xC00, 4096, "control", {}, False)[1]
    b = measure(probe, 0, 0x400, 0xC00, 4096, "control", {}, False)[1]
    points.append(kb.value({"op": "lds_m0", "form": "ds_read_b32", "m0": "0x400", "region": "control: two runs differ"},
                           [float(sum(abs(a[k] - b[k]) for k in a))], what="lanes that differ", unit="lanes",
                           claimed=None, control=True, line=LINE))
    summary = "; ".join(f"{f} m0={m} {reg}: " + ",".join(f"{k}={int(v)}" for k, v in c.items()) for f, m, reg, c in table)
    return {"points": points, "finding": summary}
