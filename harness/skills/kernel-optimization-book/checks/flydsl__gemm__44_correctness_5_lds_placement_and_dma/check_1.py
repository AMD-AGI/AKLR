"""flydsl/gemm.md, correctness §5 LDS placement and DMA.

line 507: "Reordering `@fx.struct` fields moves only fields of equal size. With `SharedAllocator(static=True)` every
leaf is its own `@__shared_alloc_<n>` symbol, numbered in declaration order and placed by the backend
(`expr/gpu.py:157`): equal-size fields (A/B tiles, ping/pong slots) swap offsets when their declarations are
swapped (field, E18)."
E18: two 4096 B fields declared x, y: x at 0, y at 4096; declared y, x: y at 0, x at 4096; fields of 4, 16 and
8 KiB in either declaration order: the 16 KiB field at 0, 8 KiB at 16384, 4 KiB at 24576.

line 511: "The default static allocator places fields by size, largest first, and equal sizes by symbol name
(declared a4k, b16k, c8k, d256, e1k land as b16k, c8k, a4k, e1k, d256). SharedAllocator(static=False) keeps
declaration order."

Ruler: the LDS byte address of every field (fx.ptrtoint of its pointer) written by a 1-block probe kernel and read
back on the host (probe/lds_probe.py). No timing. Each layout is one place; a value point per layout is 1 when the
read-back placement equals the one the statement (or E18) gives, 0 when it does not.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__44_correctness_5_lds_placement_and_dma", "page": "flydsl/gemm.md",
        "statements": [507, 511]}

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("lds_probe", HERE / "probe" / "lds_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _set_aligns(aligns):
    """Make the probe build fields with per-field alignments (default 16 B)."""
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32

    def st(name, fields):
        ann = {f: fx.Array[Int32, n // 4, aligns.get(f, 16)] for f, n in fields}
        return fx.struct(type(name, (), {"__annotations__": ann, "__qualname__": name, "__module__": "lds_probe"}))
    probe._struct = st


def _pack(order, sizes):
    """Offsets of fields placed back to back in `order` (all sizes multiples of the alignment)."""
    out, at = {}, 0
    for f in order:
        out[f] = at
        at += sizes[f]
    return out


# (line, name, fields (name, bytes) in declaration order, static, expected placement order, aligns, original)
K = 1024
F12 = [("f%02d" % i, K) for i in range(12)]
CASES = [
    (507, "two 4 KiB, declared x,y", [("x", 4 * K), ("y", 4 * K)], True, ["x", "y"], {}, True),
    (507, "two 4 KiB, declared y,x", [("y", 4 * K), ("x", 4 * K)], True, ["y", "x"], {}, True),
    (507, "4/16/8 KiB, declared a4,b16,c8", [("a", 4 * K), ("b", 16 * K), ("c", 8 * K)], True, ["b", "c", "a"], {}, True),
    (507, "4/16/8 KiB, declared c8,b16,a4", [("c", 8 * K), ("b", 16 * K), ("a", 4 * K)], True, ["b", "c", "a"], {}, True),
    (507, "4/16/4 KiB, declared p4,q16,r4", [("p", 4 * K), ("q", 16 * K), ("r", 4 * K)], True, ["q", "p", "r"], {}, False),
    (507, "4/16/4 KiB, declared r4,q16,p4", [("r", 4 * K), ("q", 16 * K), ("p", 4 * K)], True, ["q", "r", "p"], {}, False),
    # 12 equal leaves: the statement (declaration order) says f00..f11 back to back
    (507, "12 x 1 KiB, declared f00..f11", F12, True, [f for f, _ in F12], {}, False),
    (507, "12 x 1 KiB, declared f11..f00", F12[::-1], True, [f for f, _ in F12[::-1]], {}, False),
    (511, "a4k,b16k,c8k,d256,e1k static", [("a", 4 * K), ("b", 16 * K), ("c", 8 * K), ("d", 256), ("e", K)], True,
     ["b", "c", "a", "e", "d"], {}, True),
    (511, "e1k,d256,c8k,b16k,a4k static", [("e", K), ("d", 256), ("c", 8 * K), ("b", 16 * K), ("a", 4 * K)], True,
     ["b", "c", "a", "e", "d"], {}, False),
    (511, "a4k,b16k,c8k,d256,e1k dynamic", [("a", 4 * K), ("b", 16 * K), ("c", 8 * K), ("d", 256), ("e", K)], False,
     ["a", "b", "c", "d", "e"], {}, True),
    (511, "4/16/8 KiB dynamic, declared c8,b16,a4", [("c", 8 * K), ("b", 16 * K), ("a", 4 * K)], False,
     ["c", "b", "a"], {}, False),
    # 'by size, largest first' with one field of a larger alignment: x 1 KiB, y 512 B aligned to 1 KiB, z 2 KiB
    (511, "x1k,y512(align 1024),z2k static", [("x", K), ("y", 512), ("z", 2 * K)], True, ["z", "x", "y"],
     {"y": 1024}, False),
]


def run():
    points = []
    kb.take_gpu()
    seen = []
    for line, name, fields, static, order, aligns, original in CASES:
        _set_aligns(aligns)
        got = probe.offsets(fields, static=static)
        sizes = dict(fields)
        want = _pack(order, sizes)
        placed = sorted(got, key=got.get)
        seen.append(f"{name}: {placed} {got}")
        place = {"op": "lds_placement", "layout": name, "allocator": "static" if static else "dynamic"}
        points.append(kb.value(place, [1.0 if got == want else 0.0], what="placement as the statement gives",
                               claimed=1.0, unit="match", tolerance_pct=0.0, original=original, line=line,
                               offsets=got, expected=want, placed_order=placed))
    # control: the first layout probed again in the same process reads the same offsets
    _set_aligns({})
    a = probe.offsets(CASES[0][2]); b = probe.offsets(CASES[0][2])
    points.append(kb.value({"op": "lds_placement", "layout": "control: x,y probed twice", "allocator": "static"},
                           [1.0 if a == b else 0.0], what="same offsets twice", claimed=1.0, unit="match",
                           tolerance_pct=0.0, control=True, line=507))
    return {"points": points, "finding": " | ".join(seen)}
