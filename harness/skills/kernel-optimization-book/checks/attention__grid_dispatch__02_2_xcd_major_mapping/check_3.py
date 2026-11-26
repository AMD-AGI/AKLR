"""attention/grid_dispatch.md, section 2 "XCD-major mapping", lines 49, 60 and 66: the arithmetic and the placement fact.

  49: "Workgroups whose ids are equal mod 8 run on the same XCD, and each XCD has its own 4 MB L2; which physical XCD
       gets id 0 changes with the stream, so key work to i % 8 as a group, not to an absolute XCD number."
  60: "x*(G//8) + min(x, G%8) + bid//8 with x = bid % 8 is a bijection for any grid size G, so the
       num_kv_heads % 8 == 0 gate goes away."
  66: "A head-fast grid (Hq, n_q, B) with Hq % 8 == 0 gives flat_id % 8 == h % 8; with h_kv = h % Hkv and Hkv == 8,
       every XCD already owns one kv head and any XCD remap is the identity."

Line 49 is read on the card: a Triton probe stores each workgroup's hardware XCC_ID (s_getreg_b32
HW_REG_XCC_ID) by flat id, on the default stream and on fresh streams, several launches each. Per launch it gives
the share of workgroups with XCC_ID == (id + c) % 8 for the best c, and the c's seen; grids of 8, 13, 1001, 4096,
3, 1000 workgroups follow each other, so a launch after one not a multiple of 8 is among them. Lines 60 and 66 are
arithmetic, enumerated here exhaustively (no timing: kb.value points with the count found).
"""
import sys; sys.path.insert(0, "/exp")

import kbcheck as kb

META = {"order": "attention__grid_dispatch__02_2_xcd_major_mapping", "page": "attention/grid_dispatch.md",
        "statements": [49, 60, 66]}


def spread(bid, G):
    x = bid % 8
    return x * (G // 8) + min(x, G % 8) + bid // 8


def spread_np(bid, G):
    import numpy as np

    x = bid % 8
    return x * (G // 8) + np.minimum(x, G % 8) + bid // 8


def plain_modulo(bid, G):
    return (bid % 8) * (G // 8) + bid // 8


def probe_ids(n, stream):
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _xcc(out_ptr):
        pid = tl.program_id(0)
        x = tl.inline_asm_elementwise("s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)", "=s,s", [pid],
                                      dtype=tl.int32, is_pure=False, pack=1)
        tl.store(out_ptr + pid, x)

    out = torch.full((n,), -1, dtype=torch.int32, device="cuda")
    with torch.cuda.stream(stream):
        _xcc[(n,)](out, num_warps=1)
    stream.synchronize()
    return out.cpu().tolist()


def run():
    import torch

    points = []
    # line 49 on the card
    with kb.card(), kb.quiet():
        launches = []
        streams = [("default", torch.cuda.current_stream())] + [(f"new stream {i}", torch.cuda.Stream())
                                                               for i in range(3)]
        for name, stream in streams:
            # grids not a multiple of 8 in between: the next launch's id 0 could start where the last one ended
            for n in (8, 13, 8, 1001, 4096, 3, 1000):
                for rep in range(3):
                    ids = probe_ids(n, stream)
                    best = max(range(8), key=lambda c: sum(x == (i + c) % 8 for i, x in enumerate(ids)))
                    share = sum(x == (i + best) % 8 for i, x in enumerate(ids)) / n
                    launches.append((name, n, rep, best, share))
    shares = [s for *_, s in launches]
    offsets = sorted({c for *_, c, _ in launches})
    per_stream = {name: sorted({c for nm, _, _, c, _ in launches if nm == name}) for name, _ in streams}
    points.append(kb.value({"op": "probe", "what": "XCC_ID of each workgroup", "launches": len(launches)}, shares,
                           what="share of workgroups with XCC_ID == (id + c) % 8, best c per launch", unit="share",
                           claimed=1.0, tolerance_pct=0.5, line=49,
                           offsets_seen=offsets, offsets_per_stream=per_stream))
    points.append(kb.value({"op": "probe", "what": "offset c of XCC_ID against id % 8"}, [float(len(offsets))],
                           what="distinct offsets c over all launches and streams", unit="count", line=49,
                           offsets_seen=offsets, offsets_per_stream=per_stream))
    # line 60: bijection of the remainder-spreading form, and of the plain modulo form, for every G up to 1 << 15
    import numpy as np

    def bijective(form, G):
        bid = np.arange(G)
        return np.array_equal(np.sort(form(bid, G)), bid)

    bad_spread = [G for G in range(1, 1 << 15) if not bijective(spread_np, G)]
    bad_plain = [G for G in range(1, 1 << 15) if not bijective(plain_modulo, G)]
    points.append(kb.value({"op": "arithmetic", "form": "x*(G//8) + min(x, G%8) + bid//8", "G": "1..32767"},
                           [float(len(bad_spread))], what="grid sizes where the map is not a bijection",
                           unit="count", line=60))
    points.append(kb.value({"op": "arithmetic", "form": "x*(G//8) + bid//8 (plain modulo)", "G": "1..32767"},
                           [float(len(bad_plain))], what="grid sizes where the map is not a bijection",
                           unit="count", line=60, first_bad=bad_plain[:4],
                           bad_with_G_mod_8_zero=sum(1 for G in bad_plain if G % 8 == 0)))
    # line 66: on a head-fast grid (Hq, n_q, B), which kv heads each XCD (flat id % 8) holds
    for hq, hkv, rule in ((64, 8, "h % Hkv"), (64, 8, "h // (Hq / Hkv)"), (32, 8, "h % Hkv"), (48, 8, "h % Hkv"),
                          (64, 4, "h % Hkv")):
        owners = {}
        for b in range(3):
            for q in range(5):
                for h in range(hq):
                    flat = h + hq * (q + 5 * b)
                    kv = h % hkv if rule == "h % Hkv" else h // (hq // hkv)
                    owners.setdefault(flat % 8, set()).add(kv)
        one = sum(1 for s in owners.values() if len(s) == 1)
        points.append(kb.value({"op": "arithmetic", "grid": "(Hq, n_q, B) head fastest", "Hq": hq, "Hkv": hkv,
                                "kv_head_of_h": rule}, [float(one)],
                               what="XCDs (of 8) that hold exactly one kv head", unit="count", line=66,
                               kv_heads_per_xcd=max(len(s) for s in owners.values())))
    return {"points": points, "finding": f"XCC_ID offsets seen {offsets} per stream {per_stream}; spread form "
            f"non-bijective at {len(bad_spread)} sizes, plain modulo at {len(bad_plain)}"}
