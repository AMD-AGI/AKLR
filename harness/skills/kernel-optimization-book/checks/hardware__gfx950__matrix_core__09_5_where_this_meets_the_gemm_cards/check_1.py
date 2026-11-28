"""hardware/gfx950/matrix_core.md §5 "Where this meets the GEMM cards" (no evidence ids cited by the rows; §2 E1).

line 242: "mainloop §2 8-wave pipeline, §3 4-wave whole loop | §3: K chains need no padding; the peeled first
  phase's `src2=0` is the inline constant; an epilogue scheduled between the closing MFMAs must still cover
  8 / 12 / 20"
line 244: "`../../gemm/correctness.md` §6 Bounds (MFMA ignores EXEC) | §2 "forces it to 1 for all threads"; on
  gfx950 the two F32-input MFMAs tested in §2 (`16x16x4`, `32x32x2`) do not ignore it"

Not timings: a one-wave inline-asm HIP probe (mfma_probe.py, built with hipcc for gfx950) reads what the matrix
core writes. Every reading below is a count over the 64 lanes, one reading per launch (3 launches per variant).
  - EXEC: D pre-filled with a sentinel, EXEC set by s_mov_b64 right before `mfma D, A, B, 0`; per mask, lanes
    whose D is still the sentinel ("unwritten") and lanes whose D differs from the full-EXEC launch.
  - Wait states: `mfma D, A, B, 0`, then w wait states of s_nop, then a v_mov_b32 of every D dword (a VALU read of
    the accumulator, the epilogue's first instruction). "fewest waits" = the smallest w from which D dword 0 is
    the finished result at that w and every larger w tested. Stale reads return the sentinel (the old value).
  - K chain: the same atom again on the same D with src2 = D after w waits; D must be 2x the single product.
  - src2 = 0: the full-EXEC bf16 16x16x32 result against a host A.B with the §2 lane map.
"""
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import mfma_probe as mp  # noqa: E402

META = {"order": "hardware__gfx950__matrix_core__09_5_where_this_meets_the_gemm_cards",
        "page": "hardware/gfx950/matrix_core.md", "statements": [242, 244]}

SPEC_WAIT = {"bf16_16x16x32": 8, "bf16_32x32x16": 12, "fp8_16x16x128": 12, "fp8_32x32x64": 20,
             "f32_16x16x4": 10, "f32_32x32x2": 18}  # f32: the SGEMM VALU row (8 / 16 passes), §3 table
PASSES = {"bf16_16x16x32": 4, "bf16_32x32x16": 8, "fp8_16x16x128": 8, "fp8_32x32x64": 16,
          "f32_16x16x4": 8, "f32_32x32x2": 16}


def f(u):
    return struct.unpack("f", struct.pack("I", u))[0]


def bf(u16):
    return f(u16 << 16)


def host_bf16_16x16x32(A, B):
    """D = A.B for v_mfma_f32_16x16x32_bf16 with the lane map of §2 (A row l%16, k = 8*(l/16)..+7)."""
    a = [[0.0] * 32 for _ in range(16)]
    b = [[0.0] * 16 for _ in range(32)]
    for l in range(64):
        for e in range(8):
            wa, wb = A[l * 8 + e // 2], B[l * 8 + e // 2]
            k = 8 * (l // 16) + e
            a[l % 16][k] = bf((wa >> (16 * (e % 2))) & 0xFFFF)
            b[k][l % 16] = bf((wb >> (16 * (e % 2))) & 0xFFFF)
    out = {}
    for l in range(64):
        for r in range(4):
            i, j = 4 * (l // 16) + r, l % 16
            out[(l, r)] = sum(a[i][k] * b[k][j] for k in range(32))
    return out


def inputs():
    A, B = [0] * 512, [0] * 512
    for l in range(64):
        for i in range(8):
            fa, fb = float((l * 3 + i) % 7 + 1), float((l * 5 + i) % 5 + 1)
            ha, hb = (l + 2 * i) % 7 + 1, (l + 3 * i) % 5 + 1
            u = lambda x: struct.unpack("I", struct.pack("f", float(x)))[0]
            bfa = (u(ha) >> 16) | ((u(ha % 3 + 1) >> 16) << 16)
            bfb = (u(hb) >> 16) | ((u(hb % 4 + 1) >> 16) << 16)
            A[l * 8 + i] = u(fa) if i == 0 else bfa
            B[l * 8 + i] = u(fb) if i == 0 else bfb
    return A, B


def run():
    kb.take_gpu()
    recs = mp.build_and_run(tempfile.mkdtemp(prefix="mfma_probe_"))
    d = {}
    for x in recs:
        d.setdefault(x["name"], []).append(x["d"])
    nd = {k: v[2] for k, v in mp.ATOMS.items()}
    points = []
    notes = []

    # control: the same variant launched twice reads the same
    full = d["exec_bf16_16x16x32_full"]
    points.append(kb.value({"op": "mfma_probe", "atom": "bf16_16x16x32", "what": "repeat launch"},
                           [sum(any(rep[l * 16 + r] != full[0][l * 16 + r] for r in range(4)) for l in range(64))
                            for rep in full],
                           what="lanes whose D differs between launches", claimed=None, unit="lanes",
                           control=True, line=244))

    # line 244: EXEC
    claims = {("f32_32x32x2", "lo16", "unwritten"): 32}  # E1; kb.value takes no claim of 0
    for an in mp.ATOMS:
        ref = d[f"exec_{an}_full"][0]
        for mn in mp.MASKS:
            if mn == "full":
                continue
            uw, df = [], []
            for rep in d[f"exec_{an}_{mn}"]:
                uw.append(sum(any(rep[l * 16 + r] == mp.SENT for r in range(nd[an])) for l in range(64)))
                df.append(sum(any(rep[l * 16 + r] != ref[l * 16 + r] for r in range(nd[an])) for l in range(64)))
            place = {"op": "mfma_probe", "atom": an, "exec": mn}
            original = an.startswith("f32") and mn == "lo16"
            points.append(kb.value(place, uw, what="lanes with D unwritten", unit="lanes",
                                   claimed=claims.get((an, mn, "unwritten")), original=original, line=244))
            points.append(kb.value(place, df, what="lanes whose D differs from full EXEC", unit="lanes",
                                   original=original, line=244))

    # line 242: src2 = 0 inline constant gives exactly A.B
    A, B = inputs()
    host = host_bf16_16x16x32(A, B)
    wrong = [sum(f(rep[l * 16 + r]) != host[(l, r)] for l in range(64) for r in range(4)) for rep in full]
    points.append(kb.value({"op": "mfma_probe", "atom": "bf16_16x16x32", "src2": "inline 0"}, wrong,
                           what="D dwords different from host A.B", unit="dwords", line=242))

    # line 242: wait states before a VALU read of D; K chain with no padding
    for an in mp.ATOMS:
        ref = d[f"haz_{an}_64"][0]
        stale0 = {w: [int(rep[0 * 16 + 0] != ref[0] or any(rep[l * 16] != ref[l * 16] for l in range(64)))
                      for rep in d[f"haz_{an}_{w}"]] for w in mp.WAITS}
        fewest = []
        for k in range(3):
            ok = None
            for w in sorted(mp.WAITS, reverse=True):
                if stale0[w][k]:
                    break
                ok = w
            fewest.append(ok)
        place = {"op": "mfma_probe", "atom": an, "passes": PASSES[an], "read": "VALU v_mov of D[0]"}
        points.append(kb.value(place, fewest, what="fewest s_nop waits before D[0] reads the result",
                               unit="waits", claimed=SPEC_WAIT[an], tolerance_pct=0.0,
                               original=an.startswith("bf16"), line=242))
        stale_all = {w: [int(any(rep[i] != ref[i] for l in range(64) for i in range(l * 16, l * 16 + nd[an])))
                         for rep in d[f"haz_{an}_{w}"]] for w in mp.WAITS}
        fewest_all = []
        for k in range(3):
            ok = None
            for w in sorted(mp.WAITS, reverse=True):
                if stale_all[w][k]:
                    break
                ok = w
            fewest_all.append(ok)
        points.append(kb.value({**place, "read": "VALU v_mov of every D dword in order"}, fewest_all,
                               what="fewest s_nop waits before reading all of D in order reads the result",
                               unit="waits", claimed=SPEC_WAIT[an], tolerance_pct=0.0,
                               original=an.startswith("bf16"), line=242))
        points.append(kb.value({**place, "read": "VALU v_mov of every D dword, w=0"},
                               [sum(rep[i] != ref[i] for l in range(64) for i in range(l * 16, l * 16 + nd[an]))
                                for rep in d[f"haz_{an}_0"]],
                               what="stale D dwords with 0 waits", unit="dwords", line=242))
        if nd[an] == 4:
            stale_q = {w: [int(any(rep[i] != ref[i] for l in range(64) for i in range(l * 16, l * 16 + 4)))
                           for rep in d[f"queue_{an}_{w}"]] for w in mp.WAITS}
            fewest_q = []
            for k in range(3):
                ok = None
                for w in sorted(mp.WAITS, reverse=True):
                    if stale_q[w][k]:
                        break
                    ok = w
                fewest_q.append(ok)
            points.append(kb.value({**place, "read": "VALU v_mov of every D dword, 3 MFMAs queued ahead"},
                                   fewest_q, what="fewest s_nop waits after the last MFMA before reading its D",
                                   unit="waits", claimed=SPEC_WAIT[an], tolerance_pct=0.0, line=242))
        chain = [sum(f(rep[l * 16 + r]) != 2 * f(ref[l * 16 + r]) for l in range(64) for r in range(nd[an]))
                 for rep in d[f"chain_{an}_0"]]
        points.append(kb.value({"op": "mfma_probe", "atom": an, "chain": "src2=D, 0 waits"}, chain,
                               what="wrong D dwords after a K chain with no padding", unit="dwords", line=242))
    return {"points": points, "finding": "F32-input MFMAs honour EXEC (16x16x4 treats inactive lanes' A/B as 0, "
            "32x32x2 leaves lanes unwritten); bf16/fp8 atoms ignore EXEC; a VALU read of D before ~7 waits returns "
            "the old value on bf16/fp8 atoms, the spec's 8/12/20 are enough; K chains with 0 waits are exact."}
