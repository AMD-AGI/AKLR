"""gemm/correctness.md §6 "Bounds", line 193 (E16, E19) and the load half of line 188 (E13):

193: "A store masked by swapping in a sentinel byte offset (0x7FFFFFFF) is dropped only when `num_records` really
bounds it. Under a maximal `num_records` (`0xFFFFFFFF`) that offset is in range, so a "masked" lane writes 2 GiB past
the base (E16); in a fused MoE sort kernel such a store faulted, and an out-of-range index in its place ran correct
(E19)."
188: "Bound ragged edges with the descriptor's `num_records`: out-of-range loads return zero and stores are dropped"

Not a timing: a semantic probe (sentinel/kernel.py), the E16 probe on this stack (FlyDSL 0.5.0, aiter's
buffer_ops). One wave of 64 lanes uses a 64-byte view at the start of a 3 GiB uint8 tensor (zeroed, with byte
0x7FFFFFFF + l set to 0x11 for the load probes). Read after each probe: the bytes of the tensor that changed and
whether byte 0x7FFFFFFF changed (stores), or how many lanes loaded a nonzero byte (loads; in range they would get
0x11 or byte l of the view, which is 0x22). The E19 fault (a sentinel store landing on an unmapped or read-only
page) is not provoked: it depends on what lies 2 GiB past the base, and a fault would take the process down.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__06_6_bounds", "page": "gemm/correctness.md", "statements": [193, 188]}
HERE = Path(__file__).resolve().parent
SENT = 0x7FFFFFFF
VIEW = 64
READS = 3


def run():
    import torch
    import flydsl.expr as fx
    sys.path.insert(0, str(HERE / "sentinel"))
    import kernel as K

    kb.take_gpu()
    big = torch.zeros(3 << 30, dtype=torch.uint8, device="cuda")
    out = torch.zeros(64, dtype=torch.int32, device="cuda")
    points = []
    readings = {}
    for _ in range(READS):
        for kind in ("store", "load"):
            for desc in ("max", "real"):
                for how in ("mask", "oob"):
                    big.zero_()
                    if kind == "load":
                        big[:VIEW] = 0x22
                        big[SENT:SENT + 64] = 0x11
                        big[VIEW:2 * VIEW] = 0x33
                    out.fill_(0)
                    torch.cuda.synchronize()
                    with kb.quiet():
                        K.build(kind, desc, how)(big.data_ptr(), out.data_ptr(), VIEW,
                                                 fx.Stream(torch.cuda.current_stream()))
                        torch.cuda.synchronize()
                    if kind == "store":
                        r = {"bytes written": float(int((big != 0).sum())),
                             "byte at base+0x7FFFFFFF written": float(int(big[SENT] != 0))}
                    else:
                        r = {"lanes that read a nonzero byte": float(int((out != 0).sum()))}
                    for what, v in r.items():
                        readings.setdefault((kind, desc, how, what), []).append(v)
    # the statement's numbers: under max, the masked store writes base+0x7FFFFFFF (each of the 64 lanes the same
    # byte: 1 byte changed) and a masked load reads from there; under the real bound nothing is written and loads
    # read 0; an out-of-range index is dropped / reads 0 under the real bound
    claims = {("store", "max", "mask", "byte at base+0x7FFFFFFF written"): 1,
              ("store", "real", "mask", "bytes written"): 0, ("store", "real", "oob", "bytes written"): 0,
              ("load", "real", "mask", "lanes that read a nonzero byte"): 0,
              ("load", "real", "oob", "lanes that read a nonzero byte"): 0,
              ("load", "max", "mask", "lanes that read a nonzero byte"): 64}
    for (kind, desc, how, what), vals in readings.items():
        place = {"op": "buffer_bound_probe", "access": kind, "num_records": "0xFFFFFFFF" if desc == "max" else
                 "64 (view size)", "guard": "mask -> offset 0x7FFFFFFF" if how == "mask" else "index past bound"}
        line = 193 if (kind == "store" and how == "mask") or desc == "max" else 188
        c = claims.get((kind, desc, how, what))
        points.append(kb.value(place, vals, what=what, claimed=c if c else None, unit=None, tolerance_pct=0.0,
                               original=(kind == "store" and how == "mask"), line=line,
                               **({"claimed_zero": True} if c == 0 else {})))
    ctl = readings[("store", "real", "mask", "bytes written")]
    points.append(kb.value({"op": "buffer_bound_probe", "access": "store", "num_records": "64 (view size)",
                            "guard": "mask -> offset 0x7FFFFFFF", "copy": "control"}, ctl, what="bytes written",
                           unit=None, control=True, line=193))
    s = {k: v[0] for k, v in readings.items()}
    return {"points": points, "finding": "; ".join(f"{k[0]} {k[1]} {k[2]}: {k[3]} = {v:g}" for k, v in s.items())}
