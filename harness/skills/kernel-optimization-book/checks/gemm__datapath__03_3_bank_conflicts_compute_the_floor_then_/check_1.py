"""gemm/datapath.md, section "3. Bank conflicts: compute the floor, then measure".

line 92 (E31): "gfx950 LDS has 64 banks of 4 bytes; wide reads see bank = (byte_addr / 4) mod 64. A read is served in
  phases ...: b64 two phases of 32 consecutive lanes, b128 four phases of 16 lanes in a non-consecutive pattern
  ({T0-3, T12-15, T20-23, T24-27}, {T32-35, ...}, {T4-7, T8-11, T16-19, T28-31}, ...). A ds_read_b32 conflicts as two
  32-lane passes over 32 banks: a lane stride of s dwords is a gcd(s, 32)-way conflict, so s = 32 and every multiple
  (64, 96, 128) cost the same 32-way conflict (124 cycles per read against 60 conflict-free, one wave). For b64/b128,
  count the stride in 8- or 16-byte units: with one row per lane, an odd stride keeps every phase on distinct banks."
line 100: "... (32 banks for ds_read_b32 and ds_write_b32/b64/b128, 64 for b64/b128 reads ...)"
line 106: "Padding must keep the 8- or 16-byte alignment a ds_read_b64/b128 needs. +1 element on fp16 breaks it; pad by
  whole 16-byte slots, or swizzle."
line 108: "Declare 16-byte alignment on a 16-byte LDS read where LLVM cannot prove it; otherwise the read splits into
  ds_read2_b32 or ds_read2_b64 and conflicts more."

Probe: lds_pat.hip. Every lane of a wave issues one LDS instruction at a per-lane byte offset (a table, so any
pattern is one arm), 8 instructions then s_waitcnt lgkmcnt(0), ITERS times; 256 workgroups of one wave (one per CU).
Ruler: kbcheck's graph timer (time_arms) of the whole probe launch, paired rounds. It is a throughput ruler (8 reads
in flight), not E31's s_memtime latency of one dependent read; lat_b32 (wait after every read) is the latency arm.
Every pattern's data is checked first with a DUMP kernel that returns what each lane read (lds[i] = i).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import numpy as np
import torch

from hipmod import Module

META = {"order": "gemm__datapath__03_3_bank_conflicts_compute_the_floor_then_", "page": "gemm/datapath.md",
        "statements": [92, 100, 106, 108]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 512
LDS_BYTES = 65536

CLAIMED_B128_PHASES = [
    [*range(0, 4), *range(12, 16), *range(20, 24), *range(24, 28)],
    [*range(32, 36), *range(44, 48), *range(52, 56), *range(56, 60)],
    [*range(4, 8), *range(8, 12), *range(16, 20), *range(28, 32)],
    [*range(36, 40), *range(40, 44), *range(48, 52), *range(60, 64)],
]


def stride(bytes_):
    return [l * bytes_ for l in range(64)]


def phase_aware():
    """b128, lane l in its own 256 B row; 16-byte slot = position in its CLAIMED phase: distinct banks within every
    claimed phase, but lanes 0-3/12-15 and 4-7/8-11 collide inside a phase of 16 consecutive lanes."""
    slot = {}
    for ph in CLAIMED_B128_PHASES:
        for i, l in enumerate(ph):
            slot[l] = i
    return [l * 256 + slot[l] * 16 for l in range(64)]


def rotated():
    """slot = (l + 4 * (l // 16)) % 16: distinct within every 16 consecutive lanes, but in the claimed phase
    {T0-3, T12-15, T20-23, T24-27} lanes 24-27 land on the slots of 12-15 (2-way)."""
    return [l * 256 + ((l + 4 * (l // 16)) % 16) * 16 for l in range(64)]


def modulo16():
    """slot = l % 16: distinct under both groupings."""
    return [l * 256 + (l % 16) * 16 for l in range(64)]


def by_claimed_phase():
    """slot = the lane's claimed phase (0-3): 16-way within a claimed phase, 8-way within 16 consecutive lanes."""
    ph = {l: i for i, p in enumerate(CLAIMED_B128_PHASES) for l in p}
    return [l * 256 + ph[l] * 16 for l in range(64)]


def by_consecutive16():
    """slot = l // 16: 16-way within 16 consecutive lanes, 8-way within a claimed phase."""
    return [l * 256 + (l // 16) * 16 for l in range(64)]


def ways(offs, width, phases):
    """max over phases of the most lanes on one bank group (width-byte accesses, 64 banks of 4 B)."""
    worst = 1
    for ph in phases:
        banks = {}
        for l in ph:
            for b in range(width // 4):
                banks.setdefault(((offs[l] // 4) + b) % 64, set()).add(offs[l] // 4 + b)
        worst = max(worst, max(len(v) for v in banks.values()))
    return worst


def run():
    points = []
    mod = Module(HERE / "lds_pat.hip")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    out = torch.zeros(256 * 64 * 4, dtype=torch.int32, device="cuda")
    ref = np.arange(LDS_BYTES // 4, dtype=np.uint32).view(np.uint8)
    tables = {}

    def arm(kernel, offs, iters=ITERS):
        key = tuple(offs)
        if key not in tables:
            tables[key] = torch.tensor(offs, dtype=torch.int32, device="cuda")
        return mod.launcher(kernel, 256, 64, out, tables[key], iters)

    def checked(dump, width, offs):
        """run the DUMP kernel and compare every lane's bytes with lds at its offset"""
        t = torch.tensor(offs, dtype=torch.int32, device="cuda")
        out.zero_()
        with kb.card():
            mod.launcher(dump, 1, 64, out, t, 1)()
            torch.cuda.synchronize()
        got = out[:64 * 4].cpu().numpy().astype(np.uint32).reshape(64, 4)[:, :width // 4].copy().view(np.uint8)
        want = np.stack([ref[o:o + width] for o in offs])
        return int((got.reshape(64, width) != want).any(axis=1).sum())  # lanes that read wrong bytes

    # ---- group 1: ds_read_b32, lane stride s dwords (line 92, E31) -----------------------------------------
    S = [1, 3, 2, 4, 8, 16, 32, 64, 96, 128]
    for s in S:
        assert checked("dump_b32", 4, stride(4 * s)) == 0, s
    lab = {s: f"ds_read_b32, lane stride {s} dwords" for s in S}
    arms = {lab[s]: arm("rd_b32", stride(4 * s)) for s in S}
    arms[lab[32] + " (copy)"] = arms[lab[32]]
    t = kb.time_arms(task, arms, rounds=16)
    place = {"op": "lds_probe", "instr": "ds_read_b32", "waves_per_cu": 1, "mode": "throughput, 8 in flight"}
    points.append(kb.point({**place, "stride_dw": 32}, t[lab[32]], t[lab[32] + " (copy)"],
                           labels=(lab[32], lab[32] + " (copy)"), control=True, line=92))
    for s in (64, 96, 128):  # the original claim: multiples of 32 dwords cost the same
        points.append(kb.point({**place, "stride_dw": s}, t[lab[32]], t[lab[s]], labels=(lab[32], lab[s]),
                               claim="tie", line=92, original=True,
                               what="s=32 vs a multiple of 32: same gcd(s,32)=32-way conflict"))
    points.append(kb.point({**place, "stride_dw": 3}, t[lab[1]], t[lab[3]], labels=(lab[1], lab[3]), claim="tie",
                           line=92, what="odd strides are conflict-free (gcd 1)"))
    for s in (2, 4, 8, 16, 32):  # gcd ladder: each doubling of gcd is slower
        prev = s // 2 if s > 2 else 1
        points.append(kb.point({**place, "stride_dw": s}, t[lab[prev]], t[lab[s]], labels=(lab[prev], lab[s]),
                               claim="a", line=92, what=f"gcd {prev} vs gcd {s}: more ways, slower"))
    base = t[lab[1]]
    for s in (2, 4, 8, 16, 32):
        # excess time per extra conflict way, normalised to the 32-way excess: linear in gcd-1 if rule holds
        points.append(kb.value({**place, "stride_dw": s},
                               [(x - b) / (y - b) for x, y, b in zip(t[lab[s]], t[lab[32]], base)],
                               what="(t_s - t_1)/(t_32 - t_1): gcd(s,32)-way rule predicts (gcd-1)/31",
                               claimed=round((math.gcd(s, 32) - 1) / 31, 4), unit="x", line=92,
                               tolerance_pct=25.0))

    # ---- group 2: ds_read_b64 / ds_read_b128 strides in 8/16-byte units, b128 phase grouping (line 92, 100) ----
    pats = {}
    for u in (1, 3, 2, 4, 16, 32):
        pats[f"ds_read_b64, lane stride {u} x 8 B"] = ("rd_b64", "dump_b64", 8, stride(8 * u))
    for u in (1, 3, 5, 2, 4, 8):
        pats[f"ds_read_b128, lane stride {u} x 16 B"] = ("rd_b128", "dump_b128", 16, stride(16 * u))
    pats["ds_read_b128, slot = index in claimed phase"] = ("rd_b128", "dump_b128", 16, phase_aware())
    pats["ds_read_b128, slot = lane % 16"] = ("rd_b128", "dump_b128", 16, modulo16())
    pats["ds_read_b128, slot = (lane + 4*(lane//16)) % 16"] = ("rd_b128", "dump_b128", 16, rotated())
    pats["ds_read_b128, slot = claimed phase"] = ("rd_b128", "dump_b128", 16, by_claimed_phase())
    pats["ds_read_b128, slot = lane // 16"] = ("rd_b128", "dump_b128", 16, by_consecutive16())
    for k, (_, dump, w, offs) in pats.items():
        assert checked(dump, w, offs) == 0, k
    t = kb.time_arms(task, {k: arm(v[0], v[3]) for k, v in pats.items()}, rounds=16)
    for w, units, odd in ((64, (1, 3), (2, 4)), (128, (1, 3, 5), (2, 4))):
        name = f"ds_read_b{w}, lane stride {{}} x {w // 8} B"
        place = {"op": "lds_probe", "instr": f"ds_read_b{w}", "waves_per_cu": 1, "mode": "throughput, 8 in flight"}
        for u in units[1:]:
            points.append(kb.point({**place, "stride_units": u}, t[name.format(1)], t[name.format(u)],
                                   labels=(name.format(1), name.format(u)), claim="tie", line=92,
                                   what="odd stride in access-width units: conflict-free like contiguous"))
        for u in odd:
            points.append(kb.point({**place, "stride_units": u}, t[name.format(1)], t[name.format(u)],
                                   labels=(name.format(1), name.format(u)), claim="a", line=92,
                                   what="even stride in access-width units: conflicts"))
    # 64 banks for b64 reads: stride 16 x 8 B (128 B) is 2 bank groups per 32-lane phase -> 16-way; 32 x 8 B 32-way
    place = {"op": "lds_probe", "instr": "ds_read_b64", "waves_per_cu": 1, "mode": "throughput, 8 in flight"}
    a, b = "ds_read_b64, lane stride 16 x 8 B", "ds_read_b64, lane stride 32 x 8 B"
    points.append(kb.point({**place, "stride_bytes": "128 vs 256"}, t[a], t[b], labels=(a, b), claim="a", line=100,
                           what="64 banks: 128 B stride is half the conflict of 256 B; 32 banks would tie"))
    place = {"op": "lds_probe", "instr": "ds_read_b128", "waves_per_cu": 1, "mode": "throughput, 8 in flight",
             "pattern": "one 256 B row per lane"}
    A, B, C = ("ds_read_b128, slot = index in claimed phase", "ds_read_b128, slot = lane % 16",
               "ds_read_b128, slot = (lane + 4*(lane//16)) % 16")
    consecutive = [list(range(i, i + 16)) for i in range(0, 64, 16)]
    X, Y = "ds_read_b128, slot = claimed phase", "ds_read_b128, slot = lane // 16"
    for x in (A, C, X, Y):
        offs = pats[x][3]
        print(x, "ways claimed", ways(offs, 16, CLAIMED_B128_PHASES), "ways consecutive", ways(offs, 16, consecutive))
    points.append(kb.point({**place, "slots": "phase-aware"}, t[B], t[A], labels=(B, A), claim="tie", line=92,
                           what="claimed phases: phase-aware slots are conflict-free (consecutive-16 phases: 2-way)"))
    points.append(kb.point({**place, "slots": "rotated"}, t[B], t[C], labels=(B, C), claim="a", line=92,
                           what="claimed phases: rotated slots 2-way (consecutive-16 phases: conflict-free)"))
    points.append(kb.point({**place, "slots": "same slot per claimed phase vs per 16 consecutive lanes"}, t[Y], t[X],
                           labels=(Y, X), claim="a", line=92,
                           what="claimed phases: X is 16-way, Y 8-way (consecutive-16 phases: X 8-way, Y 16-way)"))

    # ---- group 3: alignment and splitting of a 16-byte read (lines 106, 108) ---------------------------------
    al = {}
    for sb, note in ((128, "128 B rows (64 fp16, unpadded)"), (144, "144 B rows (pad 16 B)"),
                     (130, "130 B rows (pad 1 fp16, misaligned)"), (132, "132 B rows (pad 1 dword)")):
        bad = checked("dump_b128", 16, stride(sb))
        points.append(kb.value({"op": "lds_probe", "instr": "ds_read_b128", "row_bytes": sb}, [float(bad)],
                               what="lanes of 64 whose ds_read_b128 returned other bytes than lds at its address",
                               claimed=None, unit="lanes", line=106))
        al[f"ds_read_b128, {note}"] = arm("rd_b128", stride(sb))
    for sb in (16, 128, 144):
        assert checked("dump2_b64", 16, stride(sb)) == 0, sb
        al[f"ds_read2_b64, {sb} B rows"] = arm("rd2_b64", stride(sb))
        al[f"2 x ds_read2_b32, {sb} B rows"] = arm("rd2x2_b32", stride(sb), 2 * ITERS)  # same bytes as the others
    al["ds_read_b128, 16 B rows"] = arm("rd_b128", stride(16))
    t = kb.time_arms(task, al, rounds=16)
    place = {"op": "lds_probe", "instr": "ds_read_b128", "waves_per_cu": 1, "mode": "throughput, 8 in flight"}
    p128, p144 = "ds_read_b128, 128 B rows (64 fp16, unpadded)", "ds_read_b128, 144 B rows (pad 16 B)"
    for x in ("ds_read_b128, 130 B rows (pad 1 fp16, misaligned)", "ds_read_b128, 132 B rows (pad 1 dword)"):
        points.append(kb.point({**place, "padding": x.split("(")[1][:-1]}, t[p144], t[x], labels=(p144, x),
                               claim="a", line=106, what="pad by a 16 B slot vs a misaligning pad"))
    points.append(kb.point({**place, "padding": "16 B vs none"}, t[p144], t[p128], labels=(p144, p128), claim="a",
                           line=106, what="the 16 B pad removes the unpadded row conflict"))
    for sb in (16, 128, 144):
        b128 = "ds_read_b128, 16 B rows" if sb == 16 else (p128 if sb == 128 else p144)
        for split in (f"ds_read2_b64, {sb} B rows", f"2 x ds_read2_b32, {sb} B rows"):
            points.append(kb.point({**place, "row_bytes": sb, "split": split.split(",")[0]}, t[b128], t[split],
                                   labels=(b128, split), claim="a", line=108,
                                   what="16 B per lane as one ds_read_b128 vs split into read2 (same bytes)"))

    # ---- group 4: writes (line 100) and the dependent-read latency (line 92's cycle numbers) -----------------
    wl = {}
    for ins, k in (("ds_write_b32", "wr_b32"), ("ds_write_b128", "wr_b128")):
        for s in (32, 64):
            wl[f"{ins}, lane stride {s} dwords"] = arm(k, stride(4 * s))
    for s in (1, 2, 4, 32, 64):
        wl[f"ds_read_b32 dependent, lane stride {s} dwords"] = arm("lat_b32", stride(4 * s))
    t = kb.time_arms(task, wl, rounds=16)
    for ins in ("ds_write_b32", "ds_write_b128"):
        a, b = f"{ins}, lane stride 32 dwords", f"{ins}, lane stride 64 dwords"
        points.append(kb.point({"op": "lds_probe", "instr": ins, "waves_per_cu": 1}, t[a], t[b], labels=(a, b),
                               claim="tie", line=100, what="32 banks for writes: stride 32 and 64 dwords tie"))
    place = {"op": "lds_probe", "instr": "ds_read_b32", "waves_per_cu": 1, "mode": "dependent (wait each read)"}
    l1, l32, l64 = (f"ds_read_b32 dependent, lane stride {s} dwords" for s in (1, 32, 64))
    points.append(kb.point({**place, "stride_dw": 64}, t[l32], t[l64], labels=(l32, l64), claim="tie", line=92,
                           original=True, what="E31's ruler shape: s=32 vs 64 dependent reads"))
    l2, l4 = (f"ds_read_b32 dependent, lane stride {s} dwords" for s in (2, 4))
    points.append(kb.point({**place, "stride_dw": 2}, t[l1], t[l2], labels=(l1, l2), claim="a", line=92,
                           what="gcd(2,32) = 2-way by the rule: slower than conflict-free?"))
    points.append(kb.point({**place, "stride_dw": 4}, t[l1], t[l4], labels=(l1, l4), claim="a", line=92,
                           what="gcd(4,32) = 4-way by the rule"))
    points.append(kb.value({**place, "stride_dw": 32}, [y / x for x, y in zip(t[l1], t[l32])],
                           what="time ratio s=32 / s=1, dependent reads (E31: 124.02/60.05 cycles = 2.065)",
                           claimed=2.065, unit="x", line=92))
    return {"points": points,
            "finding": "LDS bank probe: b32 stride ladder, b64/b128 unit strides, b128 phase grouping, padding "
                       "alignment, read2 splits, write banks, dependent-read latency"}


if __name__ == "__main__":
    for p in run()["points"]:
        print(p)
